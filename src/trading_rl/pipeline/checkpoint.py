"""Checkpoint resumption logic for RL training experiments."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from logger import get_logger
from trading_rl.callbacks import MLflowTrainingCallback
from trading_rl.config import REPO_ROOT, ExperimentConfig, absolute_tracking_uri
from trading_rl.data.loading import feature_pipeline_state_mismatches
from trading_rl.trainers.checkpointing import (
    _read_checkpoint,
    action_mapping,
    check_action_mapping_match,
    check_feature_columns_match,
    observed_feature_columns,
    observes_in_frame_order,
    policy_observed_columns,
    stored_columns_in_observation_order,
)

_log = get_logger(__name__)


@dataclass
class CheckpointResumptionResult:
    """Result from checkpoint resumption setup."""

    mlflow_callback: MLflowTrainingCallback
    effective_experiment_name: str
    original_steps: int


def _setup_mlflow_tracking_from_checkpoint(trainer: Any) -> str | None:
    """Extract and setup MLflow tracking URI from checkpoint.

    Checkpoints written before #1947 hold a cwd-relative URI such as
    ``sqlite:///mlflow.db``; it is resolved against the repo root (the
    documented place to run train from) rather than the resume's cwd.
    """
    tracking_uri = getattr(trainer, "mlflow_tracking_uri", None)
    if tracking_uri:
        tracking_uri = absolute_tracking_uri(tracking_uri, REPO_ROOT)
        mlflow.set_tracking_uri(tracking_uri)
    return tracking_uri


def _resolve_experiment_name_from_checkpoint(
    trainer: Any,
    config: ExperimentConfig,
    effective_experiment_name: str,
    logger: Any,
) -> str:
    """Resolve experiment name from checkpoint metadata, updating config if needed."""
    resume_experiment_name = getattr(trainer, "mlflow_experiment_name", None)

    if not resume_experiment_name:
        experiment_id = getattr(trainer, "mlflow_experiment_id", None)
        if experiment_id:
            experiment = mlflow.get_experiment(experiment_id)
            resume_experiment_name = experiment.name if experiment else None

    if resume_experiment_name:
        if resume_experiment_name != config.experiment_name:
            logger.info("resume experiment name={}", resume_experiment_name)
        config.experiment_name = resume_experiment_name
        effective_experiment_name = resume_experiment_name
        if hasattr(trainer, "checkpoint_prefix"):
            trainer.checkpoint_prefix = resume_experiment_name

    return effective_experiment_name


# Tags linking a branch run to the run whose earlier checkpoint it resumed, and
# naming the prefix its periodic checkpoints use so a later resume of the
# branch keeps writing under it.
RESUMED_FROM_RUN_TAG = "resumed_from_run_id"
RESUMED_FROM_STEP_TAG = "resumed_from_step"
CHECKPOINT_PREFIX_TAG = "checkpoint_prefix"


def _run_progressed_past(run: Any, step: int, trainer: Any) -> bool:
    """Whether the MLflow run trained past *step*, the checkpoint's step.

    A finished segment logs its final ``total_env_steps``. A later segment
    that died before logging it may still have left later periodic
    checkpoints of its own, so a metric at or below *step* is not conclusive:
    it can be stale from an earlier segment (#1938).
    """
    final_steps = run.data.metrics.get("total_env_steps")
    if final_steps is not None and float(final_steps) > step:
        return True

    manager = getattr(trainer, "checkpoint_manager", None)
    directory = getattr(manager, "directory", None)
    prefix = getattr(trainer, "checkpoint_prefix", None)
    if directory is None or prefix is None or not Path(directory).is_dir():
        return False
    from trading_rl.trainers.checkpointing import _read_checkpoint

    head = f"{prefix}_checkpoint_step_"
    for path in Path(directory).glob(f"{head}*.pt"):
        later = path.stem[len(head) :]
        if (
            later.isdigit()
            and int(later) > step
            and _read_checkpoint(path).get("mlflow_run_id") == run.info.run_id
        ):
            return True
    return False


def _start_branch_run(
    trainer: Any, resume_run_id: str, original_steps: int, run_name: str
) -> Any:
    """Start a new MLflow run that continues another run's checkpoint.

    The new run is linked to ``resume_run_id`` by tags and writes its periodic
    checkpoints under a prefix of its own, so it never overwrites files that
    belong to the run it was resumed from.

    Parameters
    ----------
    trainer : Any
        Trainer whose checkpoint prefix, manager and run id are updated.
    resume_run_id : str
        Run id stored in the resumed checkpoint.
    original_steps : int
        Step of the resumed checkpoint.
    run_name : str
        Base MLflow run name of the new run; a unique suffix is appended.

    Returns
    -------
    Any
        The started MLflow run.
    """
    # Two resumes of the same checkpoint share the resume step, so a random
    # suffix keeps one branch from overwriting the other's files (#1846). It
    # is chosen before the run starts because the final checkpoint is named
    # after the active run's cached name.
    suffix = uuid.uuid4().hex[:8]
    tags = {
        RESUMED_FROM_RUN_TAG: resume_run_id,
        RESUMED_FROM_STEP_TAG: str(original_steps),
    }
    prefix = getattr(trainer, "checkpoint_prefix", None)
    if prefix is not None:
        branch_prefix = f"{prefix}_from_step_{original_steps}_{suffix}"
        trainer.checkpoint_prefix = branch_prefix
        tags[CHECKPOINT_PREFIX_TAG] = branch_prefix
    manager = getattr(trainer, "checkpoint_manager", None)
    if manager is not None and hasattr(manager, "forget_last_periodic"):
        # The loaded file belongs to the original run; its replay buffer must
        # survive the branch's first periodic save.
        manager.forget_last_periodic()

    new_run = mlflow.start_run(run_name=f"{run_name}_{suffix}", tags=tags)
    trainer.mlflow_run_id = new_run.info.run_id
    return new_run


def _start_mlflow_run_for_resumption(
    trainer: Any,
    original_steps: int,
    logger: Any,
    checkpoint_path: str | Path | None = None,
) -> None:
    """Start or resume the MLflow run for checkpoint resumption.

    The checkpoint's own run is reopened only when the checkpoint is that run's
    latest state. Reopening it from an earlier periodic checkpoint would replace
    its final metrics with the branch's and overwrite its later periodic files
    (#1732), so such a resume starts a new run linked to the original by tags
    and writes its periodic checkpoints under a prefix of its own.

    ``checkpoint_path`` is the file being resumed; on a reopen of a branch run
    it becomes the run's last periodic checkpoint under the restored prefix.
    """
    resume_run_id = getattr(trainer, "mlflow_run_id", None)
    if not resume_run_id:
        logger.info("create mlflow run from_step={}", original_steps)
        mlflow.start_run(run_name=f"resumed_step_{original_steps}")
        return

    try:
        run = mlflow.tracking.MlflowClient().get_run(resume_run_id)
    except Exception as exc:
        logger.warning("cannot read mlflow run run_id={} err={}", resume_run_id, exc)
        run = None

    if run is None or run.info.lifecycle_stage != "active":
        # start_run(run_id=...) refuses a missing or deleted run (removed by
        # `experiment remove`/`prune`, or a checkpoint moved to another store),
        # so the resume continues in a new run linked to the old one by tags.
        # Its checkpoint files may still be on disk, so the new run gets a
        # prefix of its own like any other branch (#1847).
        new_run = _start_branch_run(
            trainer, resume_run_id, original_steps, f"resumed_step_{original_steps}"
        )
        logger.warning(
            "mlflow run missing or deleted; create mlflow run run_id={} "
            "resumed_from_run_id={} from_step={}",
            new_run.info.run_id,
            resume_run_id,
            original_steps,
        )
        return

    # A branch run keeps its own checkpoint names across resumes.
    branch_prefix = run.data.tags.get(CHECKPOINT_PREFIX_TAG)
    if branch_prefix and hasattr(trainer, "checkpoint_prefix"):
        trainer.checkpoint_prefix = branch_prefix

    if not _run_progressed_past(run, int(original_steps), trainer):
        manager = getattr(trainer, "checkpoint_manager", None)
        if branch_prefix and checkpoint_path is not None and manager is not None:
            # load_checkpoint matched the file against the experiment-name
            # prefix, which a branch run's files never carry; without this the
            # resumed-from checkpoint's buffer is never dropped (#1840).
            manager.continue_from(checkpoint_path)
        logger.info("resume mlflow run run_id={}", resume_run_id)
        mlflow.start_run(run_id=resume_run_id)
        return

    base_name = run.data.tags.get("mlflow.runName") or run.info.run_name or "run"
    new_run = _start_branch_run(
        trainer,
        resume_run_id,
        original_steps,
        f"{base_name}_from_step_{original_steps}",
    )
    logger.info(
        "run trained past checkpoint; create branch mlflow run run_id={} "
        "resumed_from_run_id={} from_step={}",
        new_run.info.run_id,
        resume_run_id,
        original_steps,
    )


def _get_episode_count_from_trainer(trainer: Any) -> int:
    """Extract current episode count from trainer state."""
    logged = trainer.logs.get("episode_log_count") if hasattr(trainer, "logs") else None
    if logged:
        return int(logged[-1])
    total = trainer.total_episodes
    if hasattr(total, "item"):
        return int(total.item())
    return int(total)


def _create_resumption_callback(
    trainer: Any,
    config: ExperimentConfig,
    train_df: pd.DataFrame,
    effective_experiment_name: str,
    tracking_uri: str | None,
) -> MLflowTrainingCallback:
    """Create MLflow callback for resumed training with proper state."""
    configured_price_column = getattr(config.env, "price_column", None)
    if (
        isinstance(configured_price_column, str)
        and configured_price_column in train_df.columns
    ):
        price_series = train_df[configured_price_column]
    elif "close" in train_df.columns:
        price_series = train_df["close"]
    elif "price" in train_df.columns:
        price_series = train_df["price"]
    else:
        price_series = None

    fallback_uri = getattr(getattr(config, "tracking", None), "tracking_uri", None)
    mlflow_callback = MLflowTrainingCallback(
        effective_experiment_name,
        tracking_uri=tracking_uri or fallback_uri,
        price_series=price_series,
        start_run=False,
        # Without these the callback assumes an unscaled log-return reward and
        # reports exp(sum of DSR rewards) as the portfolio value.
        initial_portfolio_value=config.env.initial_portfolio_value,
        reward_type=config.env.reward_type,
        reward_scale=config.env.reward_scale,
        action_positions=config.env.positions,
        action_backend=config.env.backend,
        action_thresholds=list(config.env.continuous_action_thresholds),
    )
    mlflow_callback._episode_count = _get_episode_count_from_trainer(trainer)
    # Whole-run summaries (episode_avg_reward, total_position_changes, ...) are
    # computed from the callback, so seed it with the earlier segment's episodes.
    logs = getattr(trainer, "logs", None) or {}
    rewards = list(logs.get("cb_episode_reward", []))
    changes = list(logs.get("cb_position_changes", []))
    prior_actions: int | None = int(sum(logs.get("cb_n_actions", [])))
    if not (rewards and len(rewards) == len(changes)):
        rewards, changes, prior_actions = [], [], 0
        n_episodes = int(mlflow_callback._episode_count)
        if n_episodes > 0:
            # Checkpoints written before #1395 have no cb_* lists; the earlier
            # episodes are in the run's per-episode metrics instead (#1971).
            history = _episode_history_from_mlflow(n_episodes)
            if history is None:
                # Segment-only values would replace the run's whole-run
                # summaries while total_episodes counts every episode.
                mlflow_callback.whole_run_summaries_available = False
                _log.warning(
                    "checkpoint has no episode summaries and no MLflow run "
                    "history covers its episodes; whole-run episode summaries "
                    "will not be logged n_episodes={}",
                    n_episodes,
                )
            else:
                rewards, changes, prior_actions = history
    if rewards:
        mlflow_callback.training_stats["episode_rewards"].extend(rewards)
        mlflow_callback.training_stats["position_change_counts"].extend(changes)
        mlflow_callback.position_change_counts.extend(changes)
        mlflow_callback.prior_action_count = prior_actions
    return mlflow_callback


def _episode_history_from_mlflow(
    n_episodes: int,
) -> tuple[list[float], list[int], int | None] | None:
    """Earlier episodes' rewards, position changes and action count from MLflow.

    The callback logs one ``episode_reward`` and ``episode_position_changes``
    per episode at step = episode number. The active run is read first; a
    branch run starts without the earlier history, so the run it was resumed
    from is tried next.

    Args:
        n_episodes: Episodes completed before the resume.

    Returns:
        ``(rewards, position_changes, n_actions)`` for episodes 1..n_episodes,
        with ``n_actions`` None when an episode's length cannot be recovered,
        or None when no run's history covers every episode.
    """
    active = mlflow.active_run()
    if active is None:
        return None
    candidates = [active.info.run_id]
    resumed_from = active.data.tags.get(RESUMED_FROM_RUN_TAG)
    if resumed_from:
        candidates.append(resumed_from)
    client = mlflow.tracking.MlflowClient()
    for run_id in candidates:
        try:
            series = {
                key: _metric_by_episode(client, run_id, key, n_episodes)
                for key in (
                    "episode_reward",
                    "episode_position_changes",
                    "episode_position_change_ratio",
                )
            }
        except Exception as exc:
            # A deleted or moved run has no history to offer.
            _log.debug("no episode history run_id={} err={}", run_id, exc)
            continue
        rewards = series["episode_reward"]
        changes = series["episode_position_changes"]
        if rewards is None or changes is None:
            continue
        # changes / (length - 1) was logged as the ratio, so the length is
        # recoverable unless the episode had no position change.
        ratios = series["episode_position_change_ratio"]
        lengths = (
            [
                round(c / r) + 1 if r > 0 else None
                for c, r in zip(changes, ratios, strict=True)
            ]
            if ratios is not None
            else [None]
        )
        n_actions = None if None in lengths else int(sum(lengths))
        return [float(r) for r in rewards], [int(c) for c in changes], n_actions
    return None


def _metric_by_episode(
    client: Any, run_id: str, key: str, n_episodes: int
) -> list[float] | None:
    """Values of a per-episode metric for episodes 1..n_episodes, or None."""
    latest: dict[int, Any] = {}
    for m in sorted(client.get_metric_history(run_id, key), key=lambda m: m.timestamp):
        if 1 <= m.step <= n_episodes:
            latest[m.step] = m.value
    if len(latest) != n_episodes:
        return None
    return [latest[step] for step in range(1, n_episodes + 1)]


def _resume_seed(seed: int, step: int) -> int:
    """Seed for a segment resumed at *step*: same run, different stream."""
    import numpy as np

    return int(np.random.SeedSequence([seed, step]).generate_state(1)[0] % 2**31)


def _reseed_env_rng(env: Any, seed: int) -> bool:
    """Replace the private symbol/offset/latency RNG of a streaming env.

    StreamingTradingEnvXY draws symbol order, episode offsets and latency from
    its own np.random.Generator, which set_seed() cannot reach. The env sits
    under TorchRL wrappers, so walk down until the attribute appears.
    """
    import numpy as np

    obj = env
    for _ in range(10):
        if obj is None:
            break
        # Ownership, not hasattr: TorchRL wrappers forward unknown attributes to
        # the wrapped env, so hasattr() is True on the outermost wrapper and the
        # assignment would shadow the inner generator instead of replacing it.
        if "_symbol_rng" in vars(obj):
            obj._symbol_rng = np.random.default_rng(seed)
            if "_symbol_queue" in vars(obj):
                obj._symbol_queue = []
            return True
        obj = (
            getattr(obj, "base_env", None)
            or getattr(obj, "_env", None)
            or getattr(obj, "env", None)
        )
    return False


def _reseed_for_resume(
    config: ExperimentConfig,
    step: int,
    logger: Any,
    env: Any = None,
    collector: Any = None,
) -> None:
    """Move the global RNGs off the stream the run started with.

    The process is seeded with config.seed before the checkpoint loads and the
    checkpoint stores no RNG state, so a resumed segment replayed the first
    segment's exploration noise, replay indices and episode offsets.

    Args:
        config: Experiment configuration holding the base seed.
        step: Training step the run resumes from.
        logger: Logger instance.
        env: Optional env whose private streaming RNG is replaced.
        collector: Optional data collector to reset after the env reseed.
    """
    if config.seed is None or step <= 0:
        return
    from trading_rl.pipeline.training import set_seed

    seed = _resume_seed(int(config.seed), int(step))
    set_seed(seed)
    env_reseeded = env is not None and _reseed_env_rng(env, seed)
    if env_reseeded and collector is not None and hasattr(collector, "reset"):
        # The collector reset the env when it was built, so the episode it holds
        # was drawn from the pre-resume RNG; redraw it from the new stream or the
        # first resumed episode replays the original run's first window (#1572).
        collector.reset()
    logger.info(
        "reseed resumed run seed={} step={} resume_seed={} env_rng={}",
        config.seed,
        step,
        seed,
        env_reseeded,
    )


def check_resume_feature_state(
    stored: dict[str, Any] | None,
    refit: dict[str, Any] | None,
    checkpoint_path: str | Path,
    logger: Any,
    observed: list[str] | None = None,
) -> None:
    """Refuse to resume on features normalized unlike the checkpoint's.

    The pipeline is refit from the current feature file on resume. An edited
    transform, window or normalization keeps the column names, so the policy
    would continue training on other inputs, and the next checkpoint would
    store the new state, hiding the switch from evaluate's check (#1969).

    Args:
        stored: ``feature_pipeline_state`` saved in the checkpoint.
        refit: State of the pipeline fitted for this resume.
        checkpoint_path: Checkpoint path, for messages.
        logger: Logger instance.
        observed: Columns the policy observes; other features of the file are
            not compared (#1973). None compares all of them.

    Raises:
        ValueError: If the two states differ.
    """
    if not stored:
        # Checkpoints without normalized features, or written before the state
        # was stored, have nothing to compare.
        logger.info(
            "checkpoint stores no feature pipeline state, normalization not "
            "checked path={}",
            checkpoint_path,
        )
        return
    problems = feature_pipeline_state_mismatches(stored, refit, observed=observed)
    if problems:
        raise ValueError(
            f"Feature normalization of this run differs from the state stored in "
            f"{checkpoint_path}; resuming would continue training the policy on "
            "inputs it was not trained on. Has the feature file or the data "
            "changed since training? Start a new run instead. Differences:\n  - "
            + "\n  - ".join(problems)
        )


def setup_checkpoint_resumption(
    checkpoint_path: str,
    trainer: Any,
    config: ExperimentConfig,
    train_df: pd.DataFrame,
    effective_experiment_name: str,
    additional_steps: int | None,
    logger: Any,
    setup_mlflow_experiment_fn: Any,
    *,
    feature_pipeline_state: dict[str, Any] | None,
) -> CheckpointResumptionResult:
    """Load checkpoint, setup MLflow tracking, and create callback for resumed training.

    Args:
        checkpoint_path: Path to checkpoint file.
        trainer: Trainer instance to load checkpoint into.
        config: Experiment configuration (modified in place).
        train_df: Training dataframe for price series.
        effective_experiment_name: Initial experiment name (may be updated).
        additional_steps: Optional additional training steps.
        logger: Any instance.
        setup_mlflow_experiment_fn: Callable matching setup_mlflow_experiment's signature.
        feature_pipeline_state: Scaler state of the pipeline refit for this
            resume; compared with the checkpoint's before anything is loaded.

    Returns:
        CheckpointResumptionResult with callback, experiment name, and original steps.
    """
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info("resume training from checkpoint path={}", checkpoint_path)

    # Checked before any state is loaded: resuming on another column list would
    # continue training a policy on inputs it was not trained on (#1882).
    checkpoint_meta = _read_checkpoint(Path(checkpoint_path))
    frame_order = observes_in_frame_order(config.env)
    # gym_trading_env observes the selection in the frame's order, which a
    # reordered feature file changes without touching the config (#1967).
    check_feature_columns_match(
        checkpoint_meta.get("feature_columns"),
        observed_feature_columns(config.env, train_df.columns if frame_order else None),
        checkpoint_path,
        ordered=stored_columns_in_observation_order(checkpoint_meta, config.env),
    )
    check_action_mapping_match(
        checkpoint_meta.get("action_mapping"),
        action_mapping(config.env),
        checkpoint_path,
    )
    check_resume_feature_state(
        checkpoint_meta.get("feature_pipeline_state"),
        feature_pipeline_state,
        checkpoint_path,
        logger,
        observed=policy_observed_columns(checkpoint_meta, config.env),
    )
    trainer.load_checkpoint(str(checkpoint_path))
    original_steps = trainer.total_count
    logger.info("load checkpoint step={}", original_steps)
    _reseed_for_resume(
        config,
        original_steps,
        logger,
        env=getattr(trainer, "env", None),
        collector=getattr(trainer, "collector", None),
    )

    if additional_steps is not None:
        trainer.config.max_steps = original_steps + additional_steps
        logger.info(
            "extend training additional_steps={} target_steps={}",
            additional_steps,
            trainer.config.max_steps,
        )

    tracking_uri = _setup_mlflow_tracking_from_checkpoint(trainer)
    effective_experiment_name = _resolve_experiment_name_from_checkpoint(
        trainer, config, effective_experiment_name, logger
    )
    # The run to continue lives in the store the checkpoint came from.
    setup_mlflow_experiment_fn(
        effective_experiment_name, tracking_uri or config.tracking.tracking_uri
    )
    _start_mlflow_run_for_resumption(
        trainer, original_steps, logger, checkpoint_path=checkpoint_path
    )

    mlflow_callback = _create_resumption_callback(
        trainer, config, train_df, effective_experiment_name, tracking_uri
    )

    if mlflow.active_run():
        MLflowTrainingCallback.log_parameter_faq_artifact()
        MLflowTrainingCallback.log_training_parameters(config)
        if additional_steps is not None:
            # The param keeps the original budget (MLflow forbids changing it).
            mlflow.set_tag("training_max_steps_resumed", str(trainer.config.max_steps))
        MLflowTrainingCallback.log_config_artifact(config)
        if getattr(getattr(config, "logging", None), "log_data_overviews", False):
            MLflowTrainingCallback.log_raw_data_overview(train_df, config)
            MLflowTrainingCallback.log_transformed_data_overview(train_df, config)

    return CheckpointResumptionResult(
        mlflow_callback=mlflow_callback,
        effective_experiment_name=effective_experiment_name,
        original_steps=original_steps,
    )
