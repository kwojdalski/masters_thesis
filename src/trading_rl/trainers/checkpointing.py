"""Checkpoint data model and persistence policy for trainers."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from logger import get_logger

logger = get_logger(__name__)


# Anchored on the checkpoint part: run names such as resumed_step_N also contain "_step_".
_STEP_IN_NAME = re.compile(r"checkpoint_(?:interrupt_)?step_(\d+)")


def _read_checkpoint(path: Path) -> dict[str, Any]:
    """Load a checkpoint for inspection; an unreadable file counts as empty."""
    try:
        return torch.load(path, weights_only=True, map_location="cpu")
    except Exception as exc:
        logger.warning("cannot read checkpoint path={} err={}", path, exc)
        return {}


def checkpoint_algorithm_matches(stored: Any, algorithm: str | None) -> bool:
    """Whether a checkpoint's stored ``algorithm`` agrees with *algorithm*.

    Trainers store lower-case labels (``"td3"``) while configs use the upper-case
    enum values (``"TD3"``). A missing value on either side is not a conflict.
    """
    if algorithm is None or stored is None:
        return True
    return str(stored).upper() == str(algorithm).upper()


def experiment_checkpoints(
    directory: Path, experiment_name: str, algorithm: str | None = None
) -> list[Path]:
    """Checkpoints of one experiment under *directory*.

    Periodic files carry the experiment name. Final ones are named after the
    MLflow run, so the experiment is read from inside them; the directory may be
    shared with other experiments.

    Args:
        directory: Directory searched recursively.
        experiment_name: Experiment the checkpoints must belong to.
        algorithm: If given, drop checkpoints trained with another algorithm.
            The experiment name does not include the algorithm, so a run made
            with ``training.algorithm=LINEAR`` on a TD3 scenario lands in the
            same directory under the same name (#1841).

    Returns:
        Matching checkpoint paths.
    """
    matches = []
    for path in directory.rglob("*_checkpoint*.pt"):
        raw: dict[str, Any] | None = None
        if not path.name.startswith(f"{experiment_name}_checkpoint"):
            raw = _read_checkpoint(path)
            if raw.get("mlflow_experiment_name") != experiment_name:
                continue
        if algorithm is not None:
            if raw is None:
                raw = _read_checkpoint(path)
            if not checkpoint_algorithm_matches(raw.get("algorithm"), algorithm):
                continue
        matches.append(path)
    return matches


def latest_run_checkpoint(candidates: list[Path]) -> Path:
    """The most-trained checkpoint of the run that was active last.

    Step counts are only comparable within a run. A directory may also hold an
    older finished run, or other seeds of a sweep, with more steps than the run
    that was just interrupted.
    """
    # Skip unreadable files (e.g. truncated by a failed save): they carry no
    # run id, which would disable the same-run filter below (#1738).
    by_mtime = sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)
    newest, newest_raw = by_mtime[0], {}
    for path in by_mtime:
        raw = _read_checkpoint(path)
        if raw:
            newest, newest_raw = path, raw
            break
    run_id = newest_raw.get("mlflow_run_id")
    same_run = [
        path
        for path in candidates
        if path.parent == newest.parent
        and (run_id is None or _read_checkpoint(path).get("mlflow_run_id") == run_id)
    ]
    return max(same_run, key=checkpoint_progress)


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    """Write *obj* with ``torch.save`` so *path* is either complete or absent.

    A save that dies part-way (disk full, process killed) used to leave a
    truncated ``.pt`` that resume then picked as the newest checkpoint (#1738).
    The temporary name does not end in ``.pt``, so checkpoint globs ignore it.

    Args:
        obj: Object to serialize.
        path: Final checkpoint path.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


_EVALUATED_FILE = "evaluated_checkpoint.json"


def record_evaluated_checkpoint(
    output_dir: Path,
    checkpoint: Path | None,
    trained_steps: int | None,
    identity: dict | None = None,
) -> None:
    """Note which policy the results.json in *output_dir* describes.

    ``identity`` carries what tells checkpoint-less policies (RANDOM) apart,
    e.g. experiment name and seed. The checkpoint's content hash is stored as
    well: periodic checkpoint names are reused by every run in a log dir, so
    path and step count alone do not identify the weights (#1880).
    """
    payload = {
        **(identity or {}),
        # Absolute: a path relative to evaluate's cwd is unreadable from the
        # export's cwd, which silently disabled its stale-results guard (#1951).
        "checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
        "trained_steps": trained_steps,
        "checkpoint_sha256": checkpoint_fingerprint(checkpoint),
    }
    (output_dir / _EVALUATED_FILE).write_text(json.dumps(payload, indent=2) + "\n")


def checkpoint_fingerprint(checkpoint: Path | None) -> str | None:
    """SHA-256 of a checkpoint file's bytes, or None if there is no such file.

    Parameters
    ----------
    checkpoint : Path or None
        Checkpoint file to hash.

    Returns
    -------
    str or None
        Hex digest of the file contents; None when *checkpoint* is None or
        cannot be read.
    """
    if checkpoint is None:
        return None
    digest = hashlib.sha256()
    try:
        with Path(checkpoint).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


_CONFIGURED_HYPERPARAMS = ("lr", "weight_decay")


def load_optimizer_state(
    optimizer: torch.optim.Optimizer, state: dict[str, Any], name: str
) -> None:
    """Restore an optimizer's moments while keeping its configured hyperparameters.

    ``Optimizer.load_state_dict`` replaces ``param_groups`` wholesale, so a
    resume would silently keep the checkpoint's learning rate and weight decay
    while the run logs and records the configured ones (#1881). The optimizer
    was built from the current config, so its values are written back after
    the load.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer constructed from the current config.
    state : dict
        Optimizer state dict stored in the checkpoint.
    name : str
        Label used in log messages, e.g. ``"actor"``.
    """
    configured = [
        {k: group[k] for k in _CONFIGURED_HYPERPARAMS if k in group}
        for group in optimizer.param_groups
    ]
    optimizer.load_state_dict(state)
    for idx, (group, wanted) in enumerate(
        zip(optimizer.param_groups, configured, strict=True)
    ):
        stored = {k: group.get(k) for k in wanted}
        if stored != wanted:
            logger.warning(
                "restore optimizer hyperparams differ from checkpoint, using config "
                "optimizer={} group={} checkpoint={} config={}",
                name,
                idx,
                stored,
                wanted,
            )
        group.update(wanted)
    logger.info(
        "restore optimizer hyperparams from config optimizer={} groups={}",
        name,
        configured,
    )


_RUNTIME_POSITION_FEATURE = "feature_position"
# Marks checkpoints whose feature_columns are in observation order (#1967).
FEATURE_COLUMNS_ORDER = "observation"


def observes_in_frame_order(env_config: Any) -> bool:
    """Whether the backend observes the selected columns in dataframe order.

    gym_trading_env observes every column whose name contains 'feature', in the
    order of the frame; ``env.feature_columns`` only selects which of them are
    kept (#1407). The other backends observe the configured list in its order.
    """
    return str(getattr(env_config, "backend", "")).startswith("gym_trading_env.")


def observed_feature_columns(
    env_config: Any,
    frame_columns: Sequence[Any] | None = None,
) -> list[str] | None:
    """Columns the observation is built from, in order, for an env config.

    Parameters
    ----------
    env_config : Any
        The ``env`` section of an experiment config.
    frame_columns : sequence, optional
        Columns of the frame the environment is built from. On gym_trading_env
        backends the observation follows the frame order, so the selected
        columns are returned in that order. Without it the configured order is
        returned, which on those backends is only correct as a set.

    Returns
    -------
    list of str or None
        The observed columns, with the runtime position feature appended when
        ``include_position_feature`` is set, as the tradingenv wrapper does.
        None when the config lists no columns (every feature column is used).
    """
    columns = getattr(env_config, "feature_columns", None)
    if columns is None:
        return None
    if frame_columns is not None and observes_in_frame_order(env_config):
        selection = {str(c) for c in columns}
        return [
            str(c) for c in frame_columns if "feature" in str(c) and str(c) in selection
        ]
    observed = [str(c) for c in columns]
    if (
        getattr(env_config, "include_position_feature", False)
        and _RUNTIME_POSITION_FEATURE not in observed
    ):
        observed.append(_RUNTIME_POSITION_FEATURE)
    return observed


def policy_observed_columns(
    checkpoint_meta: Mapping[str, Any], env_config: Any
) -> list[str] | None:
    """Columns the checkpoint's policy observes, for feature-state checks.

    The checkpoint's own ``feature_columns`` when stored, else the current
    config's selection; None when neither lists columns (every feature column
    is observed). Feature-state checks compare only these (#1973).
    """
    stored = checkpoint_meta.get("feature_columns")
    if stored is not None:
        return [str(c) for c in stored]
    return observed_feature_columns(env_config)


def stored_columns_in_observation_order(
    checkpoint_meta: Mapping[str, Any], env_config: Any
) -> bool:
    """Whether the checkpoint's ``feature_columns`` are in observation order.

    Checkpoints written before #1967 stored the configured order, which on
    gym_trading_env is not the order the policy observed.
    """
    if not observes_in_frame_order(env_config):
        return True
    return checkpoint_meta.get("feature_columns_order") == FEATURE_COLUMNS_ORDER


def check_feature_columns_match(
    stored: list[str] | None,
    current: list[str] | None,
    checkpoint: str | Path,
    *,
    ordered: bool = True,
) -> None:
    """Refuse a config whose observed columns differ from the checkpoint's.

    A same-length list in another order or with other columns passes the
    ``n_obs`` shape check, and the policy is then fed inputs it was never
    trained on (#1882).

    Parameters
    ----------
    stored : list of str or None
        ``feature_columns`` saved in the checkpoint; None for older files.
    current : list of str or None
        Columns the current config observes (``observed_feature_columns``).
    checkpoint : str or Path
        Checkpoint path, for messages.
    ordered : bool, default True
        Compare order-sensitively. False compares the column sets only, for
        lists whose order is not the observation order (gym_trading_env before
        the frame is known, or checkpoints written before #1967).

    Raises
    ------
    ValueError
        If both lists are known and differ.
    """
    if stored is None:
        logger.warning(
            "checkpoint records no feature_columns, observation columns not checked "
            "path={}",
            checkpoint,
        )
        return
    if current is None:
        logger.warning(
            "config lists no env.feature_columns, observation columns not checked "
            "path={} checkpoint_columns={}",
            checkpoint,
            stored,
        )
        return
    if ordered:
        if list(stored) == list(current):
            return
    elif set(stored) == set(current):
        return
    raise ValueError(
        f"Checkpoint {checkpoint} was trained on observation columns "
        f"{list(stored)}, but the current config observes {list(current)}. "
        "The order matters. Set env.feature_columns (and "
        "env.include_position_feature) to the trained columns, e.g. with "
        "--config-override env.feature_columns=[...]; on gym_trading_env "
        "backends the observation follows the feature file's column order."
    )


def check_frame_feature_order(
    checkpoint_meta: Mapping[str, Any],
    env_config: Any,
    frame_columns: Sequence[Any],
    checkpoint: str | Path,
) -> None:
    """Check the frame-order observation of gym_trading_env against a checkpoint.

    On gym_trading_env a reordered feature file permutes the observation while
    ``env.feature_columns`` stays the same, so the column check has to use the
    prepared frame (#1967). No-op for the other backends, whose order is the
    configured one and is checked without the frame.

    Parameters
    ----------
    checkpoint_meta : Mapping
        The checkpoint's stored fields.
    env_config : Any
        The ``env`` section of the current config.
    frame_columns : sequence
        Columns of a prepared frame the environment will be built from.
    checkpoint : str or Path
        Checkpoint path, for messages.

    Raises
    ------
    ValueError
        If the frame's observed columns differ from the stored ones.
    """
    if not observes_in_frame_order(env_config):
        return
    stored = checkpoint_meta.get("feature_columns")
    current = observed_feature_columns(env_config, frame_columns)
    ordered = stored_columns_in_observation_order(checkpoint_meta, env_config)
    if not ordered and stored is not None and current is not None:
        logger.warning(
            "checkpoint predates observation-order feature_columns, column order "
            "of the gym_trading_env observation not checked path={}",
            checkpoint,
        )
    check_feature_columns_match(stored, current, checkpoint, ordered=ordered)


def action_mapping(env_config: Any) -> dict[str, list[float]] | None:
    """Action-to-position mapping the env builds for an env config.

    Parameters
    ----------
    env_config : Any
        The ``env`` section of an experiment config.

    Returns
    -------
    dict or None
        ``{"positions": [...]}`` for gym_trading_env backends, where action
        index i means ``positions[i]``, plus ``"thresholds"`` on the continuous
        backend, which buckets the action into those positions. None for
        backends whose actions do not go through these settings.
    """
    backend = str(getattr(env_config, "backend", ""))
    if not backend.startswith("gym_trading_env."):
        return None
    mapping = {"positions": [float(p) for p in env_config.positions]}
    if backend == "gym_trading_env.continuous":
        mapping["thresholds"] = [
            float(t) for t in env_config.continuous_action_thresholds
        ]
    return mapping


def check_action_mapping_match(
    stored: dict[str, list[float]] | None,
    current: dict[str, list[float]] | None,
    checkpoint: str | Path,
) -> None:
    """Refuse a config that maps the policy's actions to other positions.

    The checkpoint's ``n_act`` accepts any positions list of the same length,
    so a reordered or edited ``env.positions`` made the same policy trade
    differently, e.g. reversing [-1, 0, 1] turns every long into a short
    (#1972).

    Parameters
    ----------
    stored : dict or None
        ``action_mapping`` saved in the checkpoint; None for older files.
    current : dict or None
        ``action_mapping(config.env)`` of the current config.
    checkpoint : str or Path
        Checkpoint path, for messages.

    Raises
    ------
    ValueError
        If both mappings are known and differ.
    """
    if current is None:
        return
    if stored is None:
        logger.warning(
            "checkpoint records no action mapping, env.positions not checked "
            "path={} positions={}",
            checkpoint,
            current.get("positions"),
        )
        return
    if dict(stored) != dict(current):
        raise ValueError(
            f"Checkpoint {checkpoint} was trained with the action mapping "
            f"{dict(stored)}, but the current config maps actions with "
            f"{dict(current)}. The order matters: action i means positions[i]. "
            "Set env.positions (and env.continuous_action_thresholds) to the "
            "trained values, e.g. with --config-override env.positions=[...]."
        )


def evaluated_steps(output_dir: Path) -> int | None:
    """Training steps of the evaluated policy, or None for older results."""
    path = output_dir / _EVALUATED_FILE
    return json.loads(path.read_text())["trained_steps"] if path.exists() else None


def checkpoint_progress(path: Path) -> tuple[int, float]:
    """Sort key placing the most-trained checkpoint last.

    Modification time is only a tiebreak: copying, restoring or resuming can make
    an early checkpoint the newest file. Final checkpoints carry no step in their
    name, so theirs is read from the file.
    """
    match = _STEP_IN_NAME.search(path.name)
    if match:
        step = int(match.group(1))
    else:
        step = int(_read_checkpoint(path).get("total_count") or 0)
    return step, path.stat().st_mtime


@dataclass
class TrainingCheckpoint:
    """All state needed to resume or evaluate a training run."""

    algorithm: str
    total_count: int
    total_episodes: int
    logs: dict
    # algorithm-specific: actor/value params, optimizer states — stored flat in the file
    network_state: dict
    n_obs: int | None = None
    n_act: int | None = None
    obs_ndim: int | None = None  # dims of one observation; 2 for [window, feature]
    actor_hidden_dims: list[int] | None = None
    value_hidden_dims: list[int] | None = None
    action_low: list | None = None
    action_high: list | None = None
    actor_state_dict: dict = field(default_factory=dict)
    value_net_state_dict: dict = field(default_factory=dict)
    episode_log_count: int = 0
    mlflow_run_id: str | None = None
    mlflow_run_name: str | None = None
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_id: str | None = None
    mlflow_experiment_name: str | None = None
    feature_pipeline_state: dict | None = None
    replay_buffer_path: str | None = None
    buffer_metadata: dict | None = None
    replay_buffer_max_step_count: int = 0
    last_optimization_step: int | None = None
    # Completed critic updates; keys TD3's delayed-actor phase across a resume.
    critic_updates: int = 0
    # Rolling windows of the runtime guardrails, so a resume keeps their history.
    health_monitor_state: dict | None = None
    # Last fire steps of the periodic checkpoint/eval/explainability schedules.
    schedule_state: dict | None = None
    # Cross-episode reward moments of the training env (streaming DSR A_t/B_t).
    env_reward_state: dict | None = None
    # Experiment seed of the run, so evaluate/resume can use it (#1845).
    seed: int | None = None
    # Observed columns in observation order; n_obs alone accepts a reordered or
    # swapped list of the same length (#1882).
    feature_columns: list[str] | None = None
    # FEATURE_COLUMNS_ORDER when feature_columns is in observation order; older
    # files stored the configured order, which gym_trading_env does not follow.
    feature_columns_order: str | None = None
    # Positions (and continuous thresholds) the policy's actions map to (#1972).
    action_mapping: dict | None = None
    # Fingerprint of each feature's definition by output name (#1974).
    feature_definitions: dict | None = None


# All fields except `network_state`, which is merged flat into the on-disk dict for
# backward-compat with existing checkpoint files and the PolicyLoader.
_COMMON_CHECKPOINT_KEYS: frozenset[str] = frozenset(
    f.name for f in dataclasses.fields(TrainingCheckpoint) if f.name != "network_state"
)


class CheckpointManager:
    """Encapsulate checkpoint persistence policy and I/O."""

    def __init__(
        self,
        checkpoint_dir: str | Path | None,
        checkpoint_prefix: str | None,
        interval: int,
        save_buffer: bool = False,
    ) -> None:
        self._dir = Path(checkpoint_dir) if checkpoint_dir else None
        self._prefix = checkpoint_prefix
        self._interval = interval
        self.save_buffer = save_buffer
        self._last_checkpoint_step = 0
        self._last_periodic_path: Path | None = None

    # --- I/O -----------------------------------------------------------------

    def save(self, path: str, checkpoint: TrainingCheckpoint) -> None:
        """Serialize checkpoint to disk as a flat dict compatible with weights_only=True."""
        from trading_rl.evaluation.asset_meta import write_asset_meta

        raw: dict[str, Any] = {
            k: getattr(checkpoint, k) for k in _COMMON_CHECKPOINT_KEYS
        }
        raw.update(checkpoint.network_state)  # merge algorithm-specific state flat
        atomic_torch_save(raw, path)
        write_asset_meta(path, generator="trainers/checkpointing.py")
        logger.info("save checkpoint path={}", path)

    def load(self, path: str) -> TrainingCheckpoint:
        """Deserialize and validate a checkpoint from disk."""
        raw: dict = torch.load(path, weights_only=True)
        logger.trace("checkpoint keys={}", sorted(raw.keys()))

        if "actor_params_state" not in raw or "value_params_state" not in raw:
            raise KeyError(
                "Checkpoint is missing required parameter states "
                "(actor_params_state / value_params_state). "
                "Legacy module-only checkpoints are no longer supported."
            )

        network_state = {
            k: v for k, v in raw.items() if k not in _COMMON_CHECKPOINT_KEYS
        }
        common = {k: raw.get(k) for k in _COMMON_CHECKPOINT_KEYS}

        if common.get("algorithm") is None:
            raise KeyError("Checkpoint missing required 'algorithm' key")

        if common.get("critic_updates") is None:
            # Files written before #1344 have no counter, and 0 restarted TD3's
            # policy_delay phase on resume. Every critic update logs one value
            # loss, so the count is recoverable from the stored logs (#1968).
            # The longer list: a run resumed from a file older than the step
            # lists (#1104) has fewer step entries than value losses.
            logs = common.get("logs") or {}
            common["critic_updates"] = max(
                len(logs.get("loss_value_step") or []),
                len(logs.get("loss_value") or []),
            )

        # Fill safe defaults for optional counters absent in older files.
        # `raw.get(k)` above already inserted None for every missing key, so
        # setdefault() would be a no-op: replace None explicitly.
        defaults = {
            "total_count": 0,
            "total_episodes": 0,
            "logs": {},
            "actor_state_dict": {},
            "value_net_state_dict": {},
            "episode_log_count": 0,
            "replay_buffer_max_step_count": 0,
            "critic_updates": 0,
        }
        for key, default in defaults.items():
            if common.get(key) is None:
                common[key] = default

        return TrainingCheckpoint(**common, network_state=network_state)

    # --- Policy --------------------------------------------------------------

    @property
    def prefix(self) -> str | None:
        return self._prefix

    @property
    def directory(self) -> Path | None:
        """Directory periodic and interrupt checkpoints are written to."""
        return self._dir

    def forget_last_periodic(self) -> None:
        """Stop treating the last periodic checkpoint as this run's own.

        Used when a resume branches into a new run: the next periodic save
        would otherwise drop the original run's replay buffer.
        """
        self._last_periodic_path = None

    @prefix.setter
    def prefix(self, value: str | None) -> None:
        self._prefix = value

    def continue_from(self, path: str | Path) -> None:
        """Treat a periodic checkpoint of this run as the latest one after a resume.

        Its replay buffer is then dropped once a newer checkpoint exists, as it
        would have been without the interruption.
        """
        path = Path(path)
        # Resolved: an absolute --from-checkpoint and a relative log_dir name the
        # same directory but never compare equal as written.
        if self._dir is None or path.resolve().parent != self._dir.resolve():
            return
        prefix = f"{self._prefix}_checkpoint_step_"
        if path.name.startswith(prefix):
            self._last_periodic_path = path
            return
        # Resumed from a final or interrupt file: find its run's last periodic one.
        run_id = _read_checkpoint(path).get("mlflow_run_id")
        periodic = [
            other
            for other in path.parent.glob(f"{prefix}*.pt")
            if self.buffer_dir(other).exists()
            and run_id is not None
            and _read_checkpoint(other).get("mlflow_run_id") == run_id
        ]
        if periodic:
            self._last_periodic_path = max(periodic, key=checkpoint_progress)

    @staticmethod
    def buffer_dir(path: str | Path) -> Path:
        """Directory holding the replay buffer of the checkpoint at *path*."""
        path = Path(path)
        return path.with_name(f"{path.stem}_buffer")

    def maybe_save(self, step: int, save_fn: Callable[[str], None]) -> None:
        """Save a periodic checkpoint when the configured interval is reached.

        ``save_fn`` writes a complete checkpoint to the path it is given. Only
        the newest periodic checkpoint keeps its replay buffer: one buffer per
        interval would fill the disk, and resuming starts from the newest.
        """
        if not self._should_save(step):
            return
        path = self._build_path(f"step_{step}")
        # Set before saving so the snapshot records this fire, not the previous.
        previous_step = self._last_checkpoint_step
        self._last_checkpoint_step = step
        try:
            save_fn(path)
        except BaseException:
            self._last_checkpoint_step = previous_step
            raise
        if (
            self.save_buffer
            and self._last_periodic_path is not None
            and self.buffer_dir(self._last_periodic_path).exists()
            and not self.buffer_dir(path).exists()
        ):
            # The new buffer dump failed: keep the previous checkpoint's buffer,
            # the last complete one, so resume can still restore a buffer; the
            # next successful save cleans it up (#1741).
            logger.warning(
                "checkpoint saved without replay buffer; keeping previous buffer "
                "path={} previous={}",
                path,
                self._last_periodic_path,
            )
            self._last_checkpoint_step = step
            return
        if self._last_periodic_path is not None:
            shutil.rmtree(self.buffer_dir(self._last_periodic_path), ignore_errors=True)
        self._last_periodic_path = Path(path)
        self._last_checkpoint_step = step
        logger.trace("checkpoint saved path={} step={}", path, step)

    def save_interrupt(self, step: int, save_fn: Callable[[str], None]) -> str | None:
        """Save an emergency checkpoint when training is interrupted."""
        if self._dir is None or self._prefix is None:
            logger.warning(
                "Interrupted but checkpoint_dir/checkpoint_prefix not configured."
            )
            return None
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = self._build_path(f"interrupt_step_{step}_{ts}")
        save_fn(path)
        logger.trace("interrupt checkpoint saved path={} step={}", path, step)
        return path

    def _should_save(self, step: int) -> bool:
        return (
            self._interval > 0
            and self._dir is not None
            and self._prefix is not None
            and (step - self._last_checkpoint_step) >= self._interval
        )

    def _build_path(self, suffix: str) -> str:
        assert self._dir is not None and self._prefix is not None
        p = self._dir / f"{self._prefix}_checkpoint_{suffix}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        return str(p)
