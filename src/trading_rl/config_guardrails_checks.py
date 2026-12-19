"""Pre-flight config sanity check functions.

Each ``_check_*`` function is a pure function ``(ExperimentConfig) -> Finding | None``.
``check_config_guardrails`` runs all of them and returns a sorted list of findings.
The interactive prompt/reporting layer lives in ``config_guardrails_runner.py``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from logger import get_logger

if TYPE_CHECKING:
    from trading_rl.config import ExperimentConfig

logger = get_logger(__name__)


class Severity(StrEnum):
    FATAL = "FATAL"
    WARN = "WARN"


@dataclass
class Finding:
    severity: Severity
    parameter: str  # dotted config key(s) involved
    message: str  # what is wrong
    suggestion: str  # what to change


# ---------------------------------------------------------------------------
# Algorithm helpers
# ---------------------------------------------------------------------------


def _is_off_policy(algorithm: str) -> bool:
    return algorithm.upper() in {"DDPG", "TD3", "SAC"}


def _is_ppo(algorithm: str) -> bool:
    """Whether the algorithm consumes the training.ppo.* sub-config.

    Both PPO and RECURRENT_PPO read clip_epsilon/entropy_bonus/epochs/vf_coef,
    so checks on those fields apply to both.
    """
    return algorithm.upper() in {"PPO", "RECURRENT_PPO"}


def _uses_additive_exploration_noise(algorithm: str) -> bool:
    """Whether the algorithm explores via AdditiveGaussianModule noise.

    Only DDPG and TD3 build one from training.td3.exploration_noise_std. SAC
    is off-policy too but explores through its stochastic policy and entropy
    term and never reads that field, so noise-based exploration checks would
    report on a value SAC ignores (see the false positive noted after #486).
    """
    return algorithm.upper() in {"DDPG", "TD3"}


def _uses_ppo_minibatching(algorithm: str) -> bool:
    """Whether the algorithm splits each rollout into sample_size minibatches.

    Only plain PPO does. RecurrentPPOTrainer fully overrides _optimization_step
    and does one full-rollout update per epoch, never reading sample_size --
    so minibatch-vs-rollout and updates-per-rollout checks must not treat it
    as PPO (see the FATAL false positive noted after #488).
    """
    return algorithm.upper() == "PPO"


def _trains_neural_networks(algorithm: str) -> bool:
    """Whether the algorithm fits Adam-optimized actor/value networks.

    RANDOM does no training at all, and LINEAR is a closed-form ridge fit with
    no hidden layers, optimiser or loss logging, so learning-rate, network
    shape and log-cadence checks describe settings they never read (#1896).
    """
    return algorithm.upper() not in {"RANDOM", "LINEAR"}


def _effective_eval_steps(
    config: ExperimentConfig, *, cap_to_split: bool = True
) -> int | None:
    """Return the eval step count actually used at runtime, or None if unknown.

    EvaluationConfig.resolve_eval_steps ignores the raw eval_steps field
    entirely whenever eval_fraction is set, deriving the real value from
    val_len instead. Guardrails must compare against this effective value,
    not the raw field, or they silently never fire once eval_fraction is
    configured (see #487). config.data.validation_size is used as the
    val_len proxy available at guardrail-check time; if it is unset (e.g.
    per-day/unbounded mode) the effective value cannot be resolved here.

    Args:
        config: The experiment configuration.
        cap_to_split: Apply the evaluator's ``len(val) - 1`` cap
            (``pipeline.evaluation``), as the runtime does (#1900). Pass False
            to get the uncapped request, e.g. to report the shortfall itself.

    Returns:
        The eval step count, or None when it cannot be resolved from config.
    """
    vs = config.data.validation_size
    if config.evaluation.eval_fraction is None:
        steps = config.evaluation.eval_steps
    elif vs is None:
        # Under eval_fraction the true length is int(val_len * fraction), and
        # val_len is only knowable by loading the data -- which guardrails,
        # being config-only checks, must not do. Skipping is correct here;
        # comparing against the raw eval_steps field (the pre-#487 behavior)
        # would silently compare a value the runtime never uses. Note this
        # means these checks stay inert on the 16 of 21 shipped eval_fraction
        # scenarios that leave validation_size unset; catching those needs a
        # data-aware check in the CLI validation service, not here.
        return None
    else:
        steps = config.evaluation.resolve_eval_steps(vs)
    if cap_to_split and vs is not None:
        # n rows give n - 1 transitions; the evaluator never runs more.
        steps = min(steps, max(0, vs - 1))
    return steps


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def _buffer_fill_at_first_update(config: ExperimentConfig) -> int:
    """Transitions in the replay buffer when the first gradient step runs.

    The loop extends the buffer with the whole collected batch before it
    optimizes, and optimizes only once the cumulative count exceeds
    init_rand_steps, so the first update sees every frame up to the end of
    batch ``_first_trained_batch``, capped by the buffer capacity.
    """
    fpb = max(1, config.training.frames_per_batch)
    filled = (_first_trained_batch(config) + 1) * fpb
    return min(config.training.buffer_size, filled)


def _check_sample_size_vs_init_rand(config: ExperimentConfig) -> Finding | None:
    """WARN (off-policy): sample_size > buffer fill at the first update.

    The replay buffer samples with replacement, so an undersized buffer does not
    crash; the first updates just reuse the same few transitions. The fill is
    measured at the first update, not as init_rand_steps: the whole batch that
    crosses init_rand_steps is already in the buffer by then (#1899).
    """
    if not _is_off_policy(config.training.algorithm):
        return None
    s = config.training.sample_size
    r = config.training.init_rand_steps
    first_fill = _buffer_fill_at_first_update(config)
    if s > first_fill:
        return Finding(
            severity=Severity.WARN,
            parameter="training.sample_size / training.init_rand_steps",
            message=(
                f"sample_size={s} > {first_fill:_} transitions in the buffer at the "
                f"first update (init_rand_steps={r:_}): the first updates draw "
                f"batches of {s} with replacement from fewer than {s} transitions, "
                "so early gradients repeat the same few rows."
            ),
            suggestion=f"Set init_rand_steps >= sample_size (e.g. {max(s, 1000):_}).",
        )
    return None


def _check_sample_size_vs_buffer(config: ExperimentConfig) -> Finding | None:
    """WARN: sample_size > buffer_size → every batch repeats rows.

    Sampling is with replacement, so this trains, but each batch holds duplicates.
    """
    # PPO and RECURRENT_PPO build no replay buffer, so buffer_size is unused.
    if not _is_off_policy(config.training.algorithm):
        return None
    s = config.training.sample_size
    b = config.training.buffer_size
    if s > b:
        return Finding(
            severity=Severity.WARN,
            parameter="training.sample_size / training.buffer_size",
            message=(
                f"sample_size={s} > buffer_size={b}: batches are drawn with "
                f"replacement from at most {b} transitions, so every batch "
                "contains duplicates."
            ),
            suggestion=f"Set buffer_size >= sample_size (e.g. {s * 10:_}).",
        )
    return None


def _check_ppo_minibatch_vs_batch(config: ExperimentConfig) -> Finding | None:
    """WARN (PPO): sample_size > frames_per_batch → one minibatch per epoch.

    SamplerWithoutReplacement returns the whole rollout, so this trains, but
    minibatching is effectively off.
    """
    if not _uses_ppo_minibatching(config.training.algorithm):
        return None
    s = config.training.sample_size
    f = config.training.frames_per_batch
    if s > f:
        return Finding(
            severity=Severity.WARN,
            parameter="training.sample_size / training.frames_per_batch",
            message=(
                f"sample_size={s} > frames_per_batch={f}: PPO uses one minibatch "
                "holding the whole rollout per epoch, so minibatching is off."
            ),
            suggestion=f"Set sample_size <= frames_per_batch (e.g. {max(1, f // 4):_}).",
        )
    return None


def _check_streaming_episode_vs_train_size(config: ExperimentConfig) -> Finding | None:
    """FATAL (streaming): episode_length > train_size → environment runs out of data."""
    if not getattr(config.data, "memmap_dir", None):
        return None
    # Per-day mode streams every day file in full; train_size only truncates the
    # in-memory train-eval sample, so it says nothing about episode capacity.
    if getattr(config.data, "val_data_paths", None):
        return None
    ep = config.env.streaming_episode_length
    ts = config.data.train_size
    if ts is None:  # train_size: null means "use every row" — no ratio to check
        return None
    # The memmap holds train_size - warmup_rows rows (data_loading.memmap_limits).
    ts = max(0, ts - (getattr(config.data, "warmup_rows", 0) or 0))
    if ep > ts:
        return Finding(
            severity=Severity.FATAL,
            parameter="env.streaming_episode_length / data.train_size",
            message=(
                f"streaming_episode_length={ep:_} > train_size={ts:_}: the streaming "
                "environment will attempt to load more rows than the training split "
                "contains, causing an index error on reset."
            ),
            suggestion=f"Set streaming_episode_length <= train_size (e.g. {ts // 2:_}).",
        )
    return None


_ORACLE_FEATURE_TYPES = frozenset({"mid_price_future_velocity"})
_ORACLE_FEATURE_OUTPUTS = frozenset({"feature_future_close_vel"})


# Shipped scenarios name feature sets with repo-root-relative paths. The
# guardrail CLI finds scenarios from any cwd (#1655), so these paths must be
# anchored to the repo root too, or the checks silently see no features (#1897).
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_feature_file(path: str) -> Path | None:
    """Locate a feature-set YAML, preferring the repo root over the cwd.

    Args:
        path: The ``data.feature_config`` / ``data.feature_groups`` value.

    Returns:
        The existing file, or None when it is found neither under the repo
        root nor relative to the cwd.
    """
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate if candidate.exists() else None
    for base in (_REPO_ROOT, Path.cwd()):
        if (base / candidate).exists():
            return base / candidate
    return None


def _pipeline_feature_specs(config: ExperimentConfig) -> list[tuple[str, str]] | None:
    """(output_name, feature_type) for every feature the run's pipeline builds.

    Mirrors ``data.preparation.resolve_feature_pipeline``: ``data.feature_groups``
    wins when set and ``data.feature_config`` is only the fallback, so checks
    that inspect the feature set must read the same source the run uses.

    Returns:
        The feature specs, ``[]`` when no feature set is configured, or None
        when one is configured but its file cannot be found. Callers must not
        treat None as "no features": the ``guardrail check`` CLI never prepares
        data, so nothing else reports the missing file (#1897).
    """
    feature_groups = getattr(config.data, "feature_groups", None)
    if feature_groups:
        groups_path = _resolve_feature_file(feature_groups)
        if groups_path is None:
            logger.warning("feature groups file not found path={}", feature_groups)
            return None
        from trading_rl.features.groups import FeatureGroupResolver

        resolver = FeatureGroupResolver.from_yaml(groups_path)
        return [
            (f.get_output_name(), str(f.feature_type))
            for f in resolver.resolve(resolver.list_groups())
        ]

    feature_config = getattr(config.data, "feature_config", None)
    if not feature_config:
        return []
    config_path = _resolve_feature_file(feature_config)
    if config_path is None:
        logger.warning("feature config file not found path={}", feature_config)
        return None
    data = yaml.safe_load(config_path.read_text()) or {}
    return [
        (
            str(f.get("output_name") or f"feature_{f.get('name', '')}"),
            str(f.get("feature_type", "")),
        )
        for f in data.get("features", []) or []
        if isinstance(f, dict)
    ]


def _configured_oracle_features(config: ExperimentConfig) -> list[str]:
    """Return the oracle feature names the agent actually observes.

    Every backend builds the observation from ``env.feature_columns`` when it
    is set and drops the other columns, so an oracle output that the feature
    set builds but the column list leaves out never reaches the agent (#1901).
    Only when ``feature_columns`` is null (observe every ``feature_*`` column)
    do the pipeline outputs decide, as in ``_has_microstructure_feature``.
    """
    pipeline_oracles = {
        output_name or feature_type
        for output_name, feature_type in _pipeline_feature_specs(config) or []
        if feature_type in _ORACLE_FEATURE_TYPES
        or output_name in _ORACLE_FEATURE_OUTPUTS
    }

    columns = getattr(config.env, "feature_columns", None)
    if columns:
        oracle_names = pipeline_oracles | _ORACLE_FEATURE_OUTPUTS
        return sorted({str(c) for c in columns if str(c) in oracle_names})
    return sorted(pipeline_oracles)


def _check_oracle_features_require_opt_in(config: ExperimentConfig) -> Finding | None:
    """FATAL: future-price oracle features must be explicitly marked as sanity checks."""
    if getattr(config.data, "allow_oracle_features", False):
        return None

    oracle_features = _configured_oracle_features(config)
    if not oracle_features:
        if _pipeline_feature_specs(config) is None:
            # An unreadable feature set must not pass as "no oracle" (#1897).
            return Finding(
                severity=Severity.WARN,
                parameter="data.feature_groups / data.feature_config",
                message=(
                    "The configured feature set file was not found (relative "
                    "paths are resolved against the repo root, then the cwd), "
                    "so the oracle-feature check could not run."
                ),
                suggestion=(
                    "Point data.feature_groups / data.feature_config at an "
                    "existing YAML file."
                ),
            )
        return None

    return Finding(
        severity=Severity.FATAL,
        parameter=(
            "data.allow_oracle_features / data.feature_groups / "
            "data.feature_config / env.feature_columns"
        ),
        message=(
            "Oracle feature(s) configured without explicit opt-in: "
            f"{oracle_features}. These features encode future market movement and "
            "make training/evaluation results unusable as real trading performance."
        ),
        suggestion=(
            "Remove the oracle feature(s), or set data.allow_oracle_features=true "
            "only for isolated sanity-check scenarios that will not be reported as "
            "production or thesis experiment results."
        ),
    )


def _check_init_rand_overflows_buffer(config: ExperimentConfig) -> Finding | None:
    """WARN (off-policy): init_rand_steps > buffer_size → early transitions evicted."""
    if not _is_off_policy(config.training.algorithm):
        return None
    r = config.training.init_rand_steps
    b = config.training.buffer_size
    if r > b:
        overflow = r - b
        return Finding(
            severity=Severity.WARN,
            parameter="training.init_rand_steps / training.buffer_size",
            message=(
                f"init_rand_steps={r:_} > buffer_size={b:_}: the random warm-up phase "
                f"produces {overflow:_} more transitions than the buffer can hold. "
                "Those early transitions are evicted before any gradient update sees them — "
                "wasted collection time, and the buffer is entirely overwritten by the end "
                "of the warm-up."
            ),
            suggestion=(
                f"Set init_rand_steps <= buffer_size (e.g. {b:_}), or increase "
                f"buffer_size to {r:_}."
            ),
        )
    return None


def _check_init_rand_too_small(config: ExperimentConfig) -> Finding | None:
    """WARN (off-policy): init_rand_steps < 5 % of buffer_size → very sparse warm-up."""
    if not _is_off_policy(config.training.algorithm):
        return None
    r = config.training.init_rand_steps
    b = config.training.buffer_size
    # The sample_size case is _check_sample_size_vs_init_rand's (#1383).
    threshold = int(b * 0.05)
    # The trainer rounds the random phase up to whole batches and first updates
    # after the crossing batch is buffered, so the raw init_rand_steps
    # understates the pool the first gradient step draws from (#1906).
    fill = _buffer_fill_at_first_update(config)
    if fill < threshold:
        pct = fill / b * 100
        return Finding(
            severity=Severity.WARN,
            parameter="training.init_rand_steps / training.buffer_size",
            message=(
                f"init_rand_steps={r:_} leaves {fill:_} transitions in the buffer at "
                f"the first update, only {pct:.1f}% of buffer_size={b:_}. "
                "Early gradient updates draw from a tiny, highly correlated pool of "
                "random transitions, which can bias the critic and slow convergence."
            ),
            suggestion=(
                f"Set init_rand_steps >= buffer_size * 0.05 = {int(b * 0.05):_}, "
                f"or reduce buffer_size to {fill * 20:_}."
            ),
        )
    return None


def _check_frames_per_batch_vs_buffer(config: ExperimentConfig) -> Finding | None:
    """WARN (off-policy): frames_per_batch > 25 % of buffer → high temporal correlation."""
    if not _is_off_policy(config.training.algorithm):
        return None
    f = config.training.frames_per_batch
    b = config.training.buffer_size
    if f > b * 0.25:
        pct = f / b * 100
        return Finding(
            severity=Severity.WARN,
            parameter="training.frames_per_batch / training.buffer_size",
            message=(
                f"frames_per_batch={f:_} is {pct:.0f}% of buffer_size={b:_}. "
                "Each collection step replaces a large fraction of the buffer, so "
                "sampled mini-batches are temporally correlated, reducing the variance "
                "reduction benefit of experience replay."
            ),
            suggestion=(
                f"Increase buffer_size to at least frames_per_batch * 4 = {f * 4:_}, "
                f"or reduce frames_per_batch to {b // 10:_}."
            ),
        )
    return None


def _n_collected_batches(config: ExperimentConfig) -> int:
    """Batches the training loop collects: ceil(max_steps / frames_per_batch).

    The collector is unbounded and the loop stops after the batch whose
    cumulative frame count first reaches max_steps, so a partial last batch
    is still collected (and trained on) in full.
    """
    fpb = max(1, config.training.frames_per_batch)
    return -(-config.training.max_steps // fpb)


def _first_trained_batch(config: ExperimentConfig) -> int:
    """Index of the first off-policy batch that runs optimisation steps.

    The loop optimises batch ``i`` once ``(i + 1) * frames_per_batch >
    init_rand_steps``, i.e. from ``floor(init_rand_steps / frames_per_batch)``.
    """
    fpb = max(1, config.training.frames_per_batch)
    return config.training.init_rand_steps // fpb


def _interval_hits(config: ExperimentConfig, interval: int) -> int | None:
    """How often ``step % interval == 0`` fires over the run's optimisation steps.

    The trainers test the global optimisation-step index (batch_idx *
    steps_per_batch + j), not env frames. Off-policy trainers start that index
    after the init_rand_steps warm-up batches. None for RANDOM/LINEAR, which never
    evaluate or log on it.
    """
    t = config.training
    algo = t.algorithm.upper()
    fpb = max(1, t.frames_per_batch)
    n_batches = _n_collected_batches(config)
    if _is_off_policy(algo):
        per_batch = t.optim_steps_per_batch
        first_batch = _first_trained_batch(config)
    elif algo == "PPO":
        per_batch = t.ppo.epochs * math.ceil(fpb / max(1, t.sample_size))
        first_batch = 0
    elif algo == "RECURRENT_PPO":
        per_batch = t.ppo.epochs
        first_batch = 0
    else:
        return None
    start, end = first_batch * per_batch, n_batches * per_batch
    if end <= start or interval <= 0:
        return 0
    # Multiples of interval in [start, end).
    return (
        (end - 1) // interval - (start - 1) // interval
        if start > 0
        else ((end - 1) // interval + 1)
    )


def _check_eval_interval(config: ExperimentConfig) -> Finding | None:
    """WARN: fewer than 4 evaluation checkpoints during the full run."""
    ei = config.training.eval_interval
    ms = config.training.max_steps
    n = _interval_hits(config, ei)
    if n is None:
        return None
    if ei > 0 and n < 4:
        return Finding(
            severity=Severity.WARN,
            parameter="training.eval_interval / training.max_steps",
            message=(
                f"eval_interval={ei:_} against max_steps={ms:_} (counted in optimisation steps) produces only "
                f"{n} evaluation checkpoint{'s' if n != 1 else ''} — too coarse "
                "to observe a learning curve."
            ),
            suggestion="Lower eval_interval: it counts optimisation steps, not env frames.",
        )
    return None


def _check_dsr_reward_scale(config: ExperimentConfig) -> Finding | None:
    """WARN: DSR + high reward_scale → large reward magnitudes; advice depends on grad clipping."""
    from trading_rl.constants import RewardType

    if config.env.reward_type != RewardType.DIFFERENTIAL_SHARPE:
        return None
    scale = config.env.reward_scale
    if scale <= 100:
        return None

    clip = 10.0  # default clip in DifferentialSharpeRatio
    max_reward = clip * scale
    grad_norm = getattr(config.training, "max_grad_norm", 0.0)
    clipping_active = grad_norm > 0

    if clipping_active:
        return Finding(
            severity=Severity.WARN,
            parameter="env.reward_scale / training.max_grad_norm",
            message=(
                f"reward_scale={scale} with DSR clip=±{clip} produces rewards up to "
                f"±{max_reward:,.0f}. Gradient clipping (max_grad_norm={grad_norm}) is "
                "active and will prevent explosions, but if the norm is clipped on most "
                "steps the effective learning rate is reduced and convergence may be slow."
            ),
            suggestion=(
                f"Monitor the fraction of steps where gradients are clipped. "
                f"If it exceeds ~50%, consider reducing reward_scale or increasing "
                f"max_grad_norm (currently {grad_norm})."
            ),
        )
    else:
        return Finding(
            severity=Severity.WARN,
            parameter="env.reward_scale / training.actor_lr",
            message=(
                f"reward_scale={scale} with DSR clip=±{clip} produces rewards up to "
                f"±{max_reward:,.0f}. Gradient clipping is disabled (max_grad_norm=0), "
                "so large reward magnitudes flow directly into parameter updates and "
                f"may cause divergence. Current actor_lr={config.training.actor_lr}."
            ),
            suggestion=(
                f"Enable gradient clipping (e.g. training.max_grad_norm=1.0), or "
                f"scale learning rates down proportionally: "
                f"actor_lr={config.training.actor_lr / scale:.2e}, "
                f"value_lr={config.training.value_lr / scale:.2e}. "
                "Or reduce reward_scale."
            ),
        )


def _check_ppo_updates_per_rollout(config: ExperimentConfig) -> Finding | None:
    """WARN (PPO): too many gradient updates per rollout risks policy collapse."""
    if not _is_ppo(config.training.algorithm):
        return None
    f = config.training.frames_per_batch
    s = config.training.sample_size
    epochs = config.training.ppo.epochs
    steps_per_batch = config.training.optim_steps_per_batch
    # RecurrentPPO does one full-rollout update per epoch (it overrides
    # _optimization_step and never minibatches), so multiplying by the
    # minibatch count would overstate its update count by ceil(f/s).
    updates = (
        epochs * math.ceil(f / max(s, 1))
        if _uses_ppo_minibatching(config.training.algorithm)
        else epochs
    )
    limit = 100
    if updates > limit:
        return Finding(
            severity=Severity.WARN,
            parameter="training.ppo.epochs / training.frames_per_batch / training.sample_size",
            message=(
                f"PPO performs {updates} gradient updates per rollout "
                f"({epochs} epochs × ⌈{f}/{s}⌉ mini-batches). "
                "Repeatedly updating on the same rollout erodes the PPO clipping "
                "guarantee and can cause policy collapse, especially on short episodes."
            ),
            suggestion=(
                f"Reduce training.ppo.epochs (currently {epochs}) or increase frames_per_batch "
                f"(currently {f:_}) so that updates per rollout <= {limit}."
            ),
        )
    _ = steps_per_batch  # used for future checks
    return None


def _check_warmup_rows(config: ExperimentConfig) -> Finding | None:
    """WARN: warmup_rows discards a large fraction of the training split."""
    # Per-day mode strips warmup_rows from every day file before train_size
    # truncates the train-eval sample, so train_size says nothing about how
    # many post-warm-up rows each day keeps (same skip as the streaming checks).
    if getattr(config.data, "val_data_paths", None):
        return None
    w = config.data.warmup_rows
    ts = config.data.train_size
    if ts is None:  # train_size: null means "use every row" — no ratio to check
        return None
    if ts > 0 and w / ts >= 0.20:
        pct = w / ts * 100
        return Finding(
            severity=Severity.WARN,
            parameter="data.warmup_rows / data.train_size",
            message=(
                f"warmup_rows={w:_} discards {pct:.0f}% of train_size={ts:_} rows "
                "after feature engineering. The effective training set may be too small."
            ),
            suggestion=(
                f"Increase train_size to at least warmup_rows * 5 = {w * 5:_}, "
                f"or reduce warmup_rows (currently {w:_})."
            ),
        )
    return None


def _anytrading_window_size(backend: str) -> int:
    """Observation window gym_anytrading skips at the start of every episode.

    The builder relies on the registered default (24 for forex-v0, 30 for
    stocks-v0), so read it from the gymnasium spec rather than hard-coding it.
    Returns 0 for every other backend.
    """
    from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder

    env_id = AlgorithmicEnvironmentBuilder._ANYTRADING_ENV_IDS.get(backend)
    if env_id is None:
        return 0
    import gym_anytrading  # noqa: F401 -- registers forex-v0 / stocks-v0
    import gymnasium as gym

    return int(gym.spec(env_id).kwargs["window_size"])


def _check_frames_per_batch_vs_train_size(config: ExperimentConfig) -> Finding | None:
    """WARN: frames_per_batch > episode length → env resets multiple times per batch.

    The episode is measured in steps, the unit the collector counts. Its row
    count is ``env.streaming_episode_length`` in streaming mode
    (``data.memmap_dir``) and ``train_size - warmup_rows`` in memory, because
    ``_finalize_splits`` drops the warm-up rows from the training split before
    the env is built (in per-day mode it is ``train_size``). An n-row episode has n - 1 steps, and gym_anytrading
    starts after its observation window, so it has ``window_size`` fewer (#1902).
    """
    f = config.training.frames_per_batch
    if getattr(config.data, "memmap_dir", None):
        rows = config.env.streaming_episode_length
        source = f"streaming_episode_length={rows:_}"
        parameter = "training.frames_per_batch / env.streaming_episode_length"
    else:
        ts = config.data.train_size
        if ts is None:  # train_size: null means "use every row" — no ratio to check
            return None
        w = getattr(config.data, "warmup_rows", 0) or 0
        if getattr(config.data, "val_data_paths", None):
            # Per-day mode strips warmup_rows from each day file before
            # train_size caps the training frame, so the episode keeps all
            # train_size rows (or the whole day, if shorter) (#1904).
            rows = ts
            source = f"train_size={ts:_} (per-day mode, warm-up already removed)"
            parameter = "training.frames_per_batch / data.train_size"
        else:
            rows = ts - w
            source = f"train_size - warmup_rows = {ts:_} - {w:_} = {rows:_}"
            parameter = "training.frames_per_batch / data.train_size / data.warmup_rows"
    if rows <= 0:
        # An empty split is reported FATAL by _check_train_size_vs_warmup_rows.
        return None
    window = _anytrading_window_size(str(config.env.backend))
    ep = rows - 1 - window
    if window:
        source += f" rows, minus 1 and the window_size={window}"
    else:
        source += " rows, minus 1"
    if ep <= 0:
        return None
    if f > ep:
        resets = math.ceil(f / ep)
        return Finding(
            severity=Severity.WARN,
            parameter=parameter,
            message=(
                f"frames_per_batch={f:_} > episode length of {ep:_} steps "
                f"({source}): the "
                f"collector will reset the environment ~{resets}× per batch. Each "
                "reset replays the same data from the beginning, increasing temporal "
                "correlation within the batch and reducing effective data diversity."
            ),
            suggestion=(
                f"Set frames_per_batch <= the episode length (e.g. {max(1, ep // 4):_})."
            ),
        )
    return None


def _check_train_size_vs_warmup_rows(config: ExperimentConfig) -> Finding | None:
    """FATAL: train_size <= warmup_rows → zero effective training rows after warmup."""
    # Per-day mode strips warmup_rows from every day file before train_size
    # truncates the train-eval sample, so train_size says nothing about how
    # many post-warm-up rows each day keeps (same skip as the streaming checks).
    if getattr(config.data, "val_data_paths", None):
        return None
    w = config.data.warmup_rows
    ts = config.data.train_size
    if ts is None:  # train_size: null means "use every row" — no ratio to check
        return None
    if w > 0 and ts <= w:
        return Finding(
            severity=Severity.FATAL,
            parameter="data.train_size / data.warmup_rows",
            message=(
                f"train_size={ts:_} <= warmup_rows={w:_}: after discarding warmup rows "
                "the effective training split is empty — the environment will have no "
                "data to step through."
            ),
            suggestion=(
                f"Increase train_size to at least warmup_rows + frames_per_batch = "
                f"{w + config.training.frames_per_batch:_}, or reduce warmup_rows."
            ),
        )
    return None


def _check_optim_steps_replay_reuse(config: ExperimentConfig) -> Finding | None:
    """WARN (off-policy): optim_steps × sample_size > buffer_size → excessive replay reuse."""
    if not _is_off_policy(config.training.algorithm):
        return None
    total_samples = config.training.optim_steps_per_batch * config.training.sample_size
    b = config.training.buffer_size
    if total_samples > b:
        ratio = total_samples / b
        return Finding(
            severity=Severity.WARN,
            parameter="training.optim_steps_per_batch * training.sample_size / training.buffer_size",
            message=(
                f"optim_steps_per_batch={config.training.optim_steps_per_batch} × "
                f"sample_size={config.training.sample_size} = {total_samples:_} samples "
                f"drawn per collection step, but buffer_size={b:_}. Each transition is "
                f"reused {ratio:.1f}× per batch on average, increasing overfitting risk."
            ),
            suggestion=(
                f"Reduce optim_steps_per_batch (currently {config.training.optim_steps_per_batch}) "
                f"or increase buffer_size to at least {total_samples:_}."
            ),
        )
    return None


def _check_td3_noise_vs_clip(config: ExperimentConfig) -> Finding | None:
    """WARN (TD3): policy_noise > noise_clip → clip is always active; noise setting has no effect."""
    if config.training.algorithm.upper() != "TD3":
        return None
    pn = config.training.td3.policy_noise
    nc = config.training.td3.noise_clip
    if pn > nc:
        return Finding(
            severity=Severity.WARN,
            parameter="training.td3.policy_noise / training.td3.noise_clip",
            message=(
                f"policy_noise={pn} > noise_clip={nc}: TD3 clamps target policy noise "
                f"to [-{nc}, {nc}] before adding it, so the actual noise standard "
                f"deviation is always capped at {nc}. policy_noise={pn} is ignored."
            ),
            suggestion=(
                f"Set policy_noise <= noise_clip (e.g. {nc * 0.5:.2f}), "
                f"or increase noise_clip to {pn}."
            ),
        )
    return None


def _check_ppo_clip_epsilon(config: ExperimentConfig) -> Finding | None:
    """WARN (PPO): clip_epsilon > 0.5 → near-unconstrained policy updates."""
    if not _is_ppo(config.training.algorithm):
        return None
    ce = config.training.ppo.clip_epsilon
    if ce > 0.5:
        return Finding(
            severity=Severity.WARN,
            parameter="training.ppo.clip_epsilon",
            message=(
                f"clip_epsilon={ce} is unusually large. PPO clips the probability ratio "
                "to [1-ε, 1+ε]; above 0.5 the constraint is so loose that updates can "
                "be as large as unconstrained gradient steps, defeating the purpose of "
                "the clipping objective."
            ),
            suggestion="Typical values are 0.1–0.3. Consider clip_epsilon=0.2.",
        )
    return None


def _check_tau_too_large(config: ExperimentConfig) -> Finding | None:
    """WARN (DDPG/TD3): tau > 0.1 → target network updates nearly as fast as online network."""
    if not _is_off_policy(config.training.algorithm):
        return None
    tau = config.training.tau
    if tau > 0.1:
        return Finding(
            severity=Severity.WARN,
            parameter="training.tau",
            message=(
                f"tau={tau} is high. The target network soft-update θ' ← (1-τ)θ' + τθ "
                "converges to the online network in ~{:.0f} steps. The stabilising "
                "effect of a slowly-changing target is largely lost above τ≈0.1.".format(
                    1 / tau
                )
            ),
            suggestion="Typical values are 0.001–0.01. Consider tau=0.005.",
        )
    return None


def _check_dsr_eta_range(config: ExperimentConfig) -> Finding | None:
    """WARN (DSR): reward_eta outside [1e-4, 0.5] → EMA either barely adapts or forgets instantly."""
    from trading_rl.constants import RewardType

    if config.env.reward_type != RewardType.DIFFERENTIAL_SHARPE:
        return None
    eta = config.env.reward_eta
    if eta > 0.5:
        return Finding(
            severity=Severity.WARN,
            parameter="env.reward_eta",
            message=(
                f"reward_eta={eta}: with η > 0.5 the DSR EMA discards more than half "
                "its history at every step. The resulting signal reflects only the most "
                "recent 1–2 returns and has very high variance."
            ),
            suggestion="Typical DSR values are 0.001–0.1. Consider reward_eta=0.01.",
        )
    if eta < 1e-4:
        half_life = math.log(0.5) / math.log(1 - eta)
        return Finding(
            severity=Severity.WARN,
            parameter="env.reward_eta",
            message=(
                f"reward_eta={eta}: the DSR EMA half-life is ~{half_life:,.0f} steps. "
                "The signal barely moves within a typical episode and will be nearly "
                "constant at the start of training when A_t and B_t are cold."
            ),
            suggestion="Typical DSR values are 0.001–0.1. Consider reward_eta=0.01.",
        )
    return None


def _check_obs_clip_none(config: ExperimentConfig) -> Finding | None:
    """WARN: obs_clip=None → no clipping during running-normalizer cold start."""
    if config.env.obs_clip is not None:
        return None
    return Finding(
        severity=Severity.WARN,
        parameter="env.obs_clip",
        message=(
            "obs_clip=None: observations are not clipped. Running normalizers "
            "(RunningMeanStd) produce extreme values for the first ~warmup_rows steps "
            "before their statistics converge. Without clipping, those spikes pass "
            "directly into the network and can cause gradient explosions early in training."
        ),
        suggestion=(
            "Set obs_clip to a finite value such as 5.0 or 10.0. "
            "Alternatively, ensure warmup_rows is large enough to cover the cold-start period."
        ),
    )


def _check_trading_fees(config: ExperimentConfig) -> Finding | None:
    """WARN: trading_fees > 0.1% per trade — at typical HFT turnover this dominates returns."""
    fee = config.env.trading_fees
    if fee > 0.001:
        pct = fee * 100
        return Finding(
            severity=Severity.WARN,
            parameter="env.trading_fees",
            message=(
                f"trading_fees={fee} ({pct:.3f}% per trade). At high-frequency turnover "
                "fees accumulate rapidly and can easily exceed total gross returns, "
                "making profitability nearly impossible regardless of signal quality."
            ),
            suggestion=(
                f"Verify the fee is intentional. Typical HFT fees are 0.0–0.0002 "
                f"(0.0–0.02%). Current value is {pct / 0.02:.0f}× the typical upper bound."
            ),
        )
    return None


_MICROSTRUCTURE_FEATURE_HINTS = ("microprice", "ofi", "imbalance", "book_pressure")


def _has_microstructure_feature(config: ExperimentConfig) -> bool:
    cols = getattr(config.env, "feature_columns", None)
    if not cols:
        # None means the env observes every feature_* column (#1381), i.e.
        # every output of the pipeline the run actually builds.
        cols = [name for name, _ in _pipeline_feature_specs(config) or []]
    return any(
        any(hint in str(col).lower() for hint in _MICROSTRUCTURE_FEATURE_HINTS)
        for col in cols
    )


def _check_frictionless_microstructure(config: ExperimentConfig) -> Finding | None:
    """WARN: zero fees + mid-price fills + zero total latency on a microstructure
    feature set. Each choice is defensible alone, but together the agent can
    harvest the bid-ask half-spread it is never charged — the predictive content
    of these features is bounded by the half-spread, so the reported edge is of
    the same order as the omitted execution cost and will not survive realistic
    bid/ask fills. Opt out with env.allow_frictionless=true when the frictionless
    run is a deliberate signal-ceiling ablation (experiment-audit 2026-08-31 #18).
    """
    env = config.env
    if getattr(env, "allow_frictionless", False):
        return None
    # Both env paths apply one combined shift of obs + exec latency between the
    # feature row and the fill row, so any of the four creates the same delay.
    zero_latency = all(
        not getattr(env, key, 0)
        for key in (
            "obs_latency_ticks",
            "exec_latency_ticks",
            "obs_latency_us",
            "exec_latency_us",
        )
    )
    frictionless = (
        env.trading_fees == 0
        and getattr(env, "execution_price", "mid") == "mid"
        and zero_latency
    )
    if not frictionless or not _has_microstructure_feature(config):
        return None
    return Finding(
        severity=Severity.WARN,
        parameter=(
            "env.trading_fees / env.execution_price / "
            "env.obs_latency_ticks / env.exec_latency_ticks"
        ),
        message=(
            "Frictionless execution (trading_fees=0, execution_price='mid', "
            "zero obs and exec latency) with order-book microstructure features "
            "(microprice / OFI / imbalance / book-pressure). Together on this "
            "feature set the agent can harvest the bid-ask half-spread it is "
            "never charged: the predictive content of these features is bounded "
            "by the half-spread, so the reported edge is of the same order as "
            "the execution cost it omits and will not survive realistic bid/ask "
            "fills."
        ),
        suggestion=(
            "Set execution_price='bid_ask' with a realistic trading_fees and "
            "obs/exec latency of at least one tick, or set env.allow_frictionless=true if this "
            "is a deliberate signal-ceiling ablation reported as such."
        ),
    )


def _check_learning_rates(config: ExperimentConfig) -> Finding | None:
    """WARN: actor_lr or value_lr > 1e-2 → likely to diverge with Adam."""
    if not _trains_neural_networks(config.training.algorithm):
        return None
    findings_parts = []
    if config.training.actor_lr > 1e-2:
        findings_parts.append(f"actor_lr={config.training.actor_lr:.2e}")
    if config.training.value_lr > 1e-2:
        findings_parts.append(f"value_lr={config.training.value_lr:.2e}")
    if not findings_parts:
        return None
    return Finding(
        severity=Severity.WARN,
        parameter="training.actor_lr / training.value_lr",
        message=(
            f"{', '.join(findings_parts)} exceed 1e-2. Adam learning rates above 1e-2 "
            "frequently cause divergence on RL objectives, especially when reward "
            "magnitudes are large or observations are not well-normalised."
        ),
        suggestion="Typical Adam LRs for RL are 1e-4–3e-4 (actor) and 1e-3–3e-3 (critic).",
    )


def _check_seed_none(config: ExperimentConfig) -> Finding | None:
    """WARN: seed=None → non-reproducible run."""
    if config.seed is not None:
        return None
    return Finding(
        severity=Severity.WARN,
        parameter="seed",
        message=(
            "seed=None: this run is not reproducible. Network initialisation, data "
            "shuffling, and random baselines will differ across runs, making it "
            "impossible to attribute result differences to config changes."
        ),
        suggestion="Set seed to a fixed integer (e.g. seed=42).",
    )


def _check_validation_size_vs_eval_steps(config: ExperimentConfig) -> Finding | None:
    """WARN: validation_size - 1 < eval_steps → eval runs fewer steps than requested.

    n rows give n - 1 transitions, so the evaluator caps the rollout at
    ``len(val) - 1`` steps; ``validation_size == eval_steps`` is already short.
    Under ``eval_fraction`` the request is relative to the split (1.0 means
    "the whole split"), so that one-step cap is what was asked for.
    """
    if config.evaluation.eval_fraction is not None:
        return None
    vs = config.data.validation_size
    es = _effective_eval_steps(config, cap_to_split=False)
    if vs is not None and es is not None and vs - 1 < es:
        cap = max(0, vs - 1)
        return Finding(
            severity=Severity.WARN,
            parameter="data.validation_size / evaluation.eval_steps",
            message=(
                f"validation_size={vs:_} rows give at most {cap:_} transitions, "
                f"fewer than eval_steps={es:_}: the evaluator will run for at most "
                f"{cap:_} steps (capped by available data) without raising an "
                "error, so eval metrics represent a shorter horizon than intended."
            ),
            suggestion=(
                f"Set eval_steps <= validation_size - 1 (e.g. {cap:_}), "
                f"or increase validation_size to at least {es + 1:_}."
            ),
        )
    return None


def _check_no_checkpoints_long_run(config: ExperimentConfig) -> Finding | None:
    """WARN: no checkpointing on a long run → a crash loses all progress."""
    if config.training.checkpoint_interval != 0:
        return None
    # LINEAR's train() is a rollout plus a closed-form fit and writes only the
    # final checkpoint; RANDOM's train() returns at once. Neither has progress
    # that periodic checkpoints could save.
    if config.training.algorithm.upper() in {"LINEAR", "RANDOM"}:
        return None
    threshold = 100_000
    if config.training.max_steps > threshold:
        hours_estimate = config.training.max_steps / 10_000
        return Finding(
            severity=Severity.WARN,
            parameter="training.checkpoint_interval / training.max_steps",
            message=(
                f"checkpoint_interval=0 (disabled) with max_steps={config.training.max_steps:_}. "
                f"A crash or OOM error loses all training progress "
                f"(estimated run time: ~{hours_estimate:.0f}+ minutes)."
            ),
            suggestion=(
                f"Set checkpoint_interval to e.g. {config.training.max_steps // 5:_} "
                "(save 5 checkpoints over the run)."
            ),
        )
    return None


def _check_log_interval_vs_eval_interval(config: ExperimentConfig) -> Finding | None:
    """WARN: log_interval > eval_interval → loss logs are coarser than eval cadence."""
    if not _trains_neural_networks(config.training.algorithm):
        return None
    li = config.training.log_interval
    ei = config.training.eval_interval
    if ei > 0 and li > ei:
        return Finding(
            severity=Severity.WARN,
            parameter="training.log_interval / training.eval_interval",
            message=(
                f"log_interval={li:_} > eval_interval={ei:_}: evaluation fires more "
                "frequently than loss logging. You will see eval snapshots without "
                "any loss metrics between them, making it hard to diagnose whether "
                "a drop in eval performance corresponds to a loss spike."
            ),
            suggestion=f"Set log_interval <= eval_interval (e.g. {ei:_}).",
        )
    return None


def _check_single_position(config: ExperimentConfig) -> Finding | None:
    """WARN: only one position available → agent has no meaningful choice to learn."""
    if not _backend_reads_positions(config):
        return None
    positions = config.env.positions
    if positions is not None and len(set(positions)) == 1:
        return Finding(
            severity=Severity.WARN,
            parameter="env.positions",
            message=(
                f"env.positions={positions} contains only one unique value. "
                "The agent has no choice to make at each step — every action produces "
                "the same outcome. No policy can be learned."
            ),
            suggestion="Add at least two distinct positions, e.g. positions=[-1, 1].",
        )
    return None


def _check_no_exploration(config: ExperimentConfig) -> Finding | None:
    """WARN (DDPG/TD3): exploration_noise_std=0 and init_rand_steps=0 → no exploration at all."""
    if not _uses_additive_exploration_noise(config.training.algorithm):
        return None
    noise = config.training.td3.exploration_noise_std
    rand_steps = config.training.init_rand_steps
    if noise == 0.0 and rand_steps == 0:
        return Finding(
            severity=Severity.WARN,
            parameter="training.td3.exploration_noise_std / training.init_rand_steps",
            message=(
                "exploration_noise_std=0 and init_rand_steps=0: the agent performs "
                "no exploration whatsoever from step one. The critic is trained "
                "entirely on deterministic trajectories, severely limiting the "
                "state-action coverage in the replay buffer."
            ),
            suggestion=(
                "Set init_rand_steps >= sample_size to seed the buffer with random "
                "transitions, and/or set exploration_noise_std > 0 (e.g. 0.1)."
            ),
        )
    return None


def _check_ppo_entropy_bonus(config: ExperimentConfig) -> Finding | None:
    """WARN (PPO): entropy_bonus > 0.1 → entropy term dominates, policy stays near-uniform."""
    if not _is_ppo(config.training.algorithm):
        return None
    eb = config.training.ppo.entropy_bonus
    if eb > 0.1:
        return Finding(
            severity=Severity.WARN,
            parameter="training.ppo.entropy_bonus",
            message=(
                f"entropy_bonus={eb}: the entropy regularisation term is unusually "
                "large. Above ~0.1 it dominates the policy gradient loss, pushing the "
                "policy toward a uniform distribution and preventing it from committing "
                "to high-reward actions."
            ),
            suggestion="Typical values are 0.0–0.05. Consider entropy_bonus=0.01.",
        )
    return None


def _check_ppo_vf_coef(config: ExperimentConfig) -> Finding | None:
    """WARN (PPO): vf_coef > 1.0 → value loss dominates, actor barely trained."""
    if not _is_ppo(config.training.algorithm):
        return None
    vc = config.training.ppo.vf_coef
    if vc > 1.0:
        return Finding(
            severity=Severity.WARN,
            parameter="training.ppo.vf_coef",
            message=(
                f"vf_coef={vc}: the value function loss is weighted {vc}× relative "
                "to the policy gradient. Above 1.0 the value loss dominates the "
                "combined objective and the actor receives proportionally smaller "
                "gradient signal, slowing policy improvement."
            ),
            suggestion="Typical values are 0.25–1.0. Consider vf_coef=0.5.",
        )
    return None


def _check_buffer_never_full(config: ExperimentConfig) -> Finding | None:
    """WARN (off-policy): buffer_size > total transitions collected → buffer always partially empty."""
    if not _is_off_policy(config.training.algorithm):
        return None
    ms = config.training.max_steps
    # Whole batches are collected until max_steps is reached, so the run
    # stores ceil(max_steps / fpb) * fpb transitions, not max_steps (#1898).
    total = _n_collected_batches(config) * max(1, config.training.frames_per_batch)
    b = config.training.buffer_size
    if b > total:
        fill_pct = total / b * 100
        return Finding(
            severity=Severity.WARN,
            parameter="training.buffer_size / training.max_steps",
            message=(
                f"buffer_size={b:_} > {total:_} transitions collected over "
                f"max_steps={ms:_}: the replay buffer can never "
                f"be filled — training ends with only {fill_pct:.0f}% utilisation. "
                "Sampling from a partially filled buffer skews the replay distribution "
                "toward earlier, less-trained transitions and wastes memory."
            ),
            suggestion=(
                f"Reduce buffer_size to at most {total:_}, "
                f"or increase max_steps to {b:_}."
            ),
        )
    return None


def _check_grad_norm_too_tight(config: ExperimentConfig) -> Finding | None:
    """WARN: max_grad_norm enabled but < 0.01 → gradients nearly zeroed; network stalls."""
    if not _trains_neural_networks(config.training.algorithm):
        return None
    gn = getattr(config.training, "max_grad_norm", 0.0)
    if gn <= 0:
        return None
    if gn < 0.01:
        return Finding(
            severity=Severity.WARN,
            parameter="training.max_grad_norm",
            message=(
                f"max_grad_norm={gn}: gradient clipping is so aggressive that nearly "
                "all parameter updates are scaled to near-zero. The network can receive "
                "gradients orders of magnitude smaller than needed for any meaningful "
                "weight update, causing training to stall."
            ),
            suggestion=(
                "Typical values are 0.5–10.0. A value < 0.01 suggests a misconfiguration. "
                "Consider max_grad_norm=1.0, or set max_grad_norm=0 to disable clipping."
            ),
        )
    return None


def _check_exploration_noise_too_large(config: ExperimentConfig) -> Finding | None:
    """WARN (DDPG/TD3): exploration_noise_std > 1.0 → noise overwhelms policy output."""
    if not _uses_additive_exploration_noise(config.training.algorithm):
        return None
    noise = config.training.td3.exploration_noise_std
    if noise > 1.0:
        return Finding(
            severity=Severity.WARN,
            parameter="training.td3.exploration_noise_std",
            message=(
                f"exploration_noise_std={noise}: the actor output is bounded to [-1, 1] "
                "(via tanh), but the exploration noise standard deviation exceeds that "
                "range. Actions are dominated by noise rather than policy, making the "
                "exploration essentially random regardless of what the network learns."
            ),
            suggestion=(
                "Typical values are 0.05–0.3. With std > 1.0 the effective policy signal "
                "is buried under noise. Consider exploration_noise_std=0.1."
            ),
        )
    return None


def _check_actor_lr_dominates_value_lr(config: ExperimentConfig) -> Finding | None:
    """WARN: actor_lr > value_lr × 10 → unusually large actor step relative to critic."""
    if not _trains_neural_networks(config.training.algorithm):
        return None
    alr = config.training.actor_lr
    vlr = config.training.value_lr
    if alr > vlr * 10:
        ratio = alr / vlr
        return Finding(
            severity=Severity.WARN,
            parameter="training.actor_lr / training.value_lr",
            message=(
                f"actor_lr={alr:.2e} is {ratio:.0f}× value_lr={vlr:.2e}. "
                "In actor-critic methods the critic is the bootstrap target for policy "
                "updates. When the actor learns faster than the critic, the policy "
                "updates chase a rapidly-changing, noisy baseline and training destabilises."
            ),
            suggestion=(
                "Typical practice is value_lr >= actor_lr. Consider "
                f"actor_lr={vlr:.2e} or value_lr={alr:.2e}."
            ),
        )
    return None


def _check_streaming_episode_too_long(config: ExperimentConfig) -> Finding | None:
    """WARN (streaming): episode_length > 50% of train_size → very few distinct episodes."""
    if not getattr(config.data, "memmap_dir", None):
        return None
    # Per-day mode streams every day file in full; train_size only truncates the
    # in-memory train-eval sample, so it says nothing about episode capacity.
    if getattr(config.data, "val_data_paths", None):
        return None
    ep = config.env.streaming_episode_length
    ts = config.data.train_size
    if ts is None:  # train_size: null means "use every row" — no ratio to check
        return None
    ts = max(1, ts - (getattr(config.data, "warmup_rows", 0) or 0))
    half = ts // 2
    if ep > half:
        episodes_per_pass = ts / ep
        return Finding(
            severity=Severity.WARN,
            parameter="env.streaming_episode_length / data.train_size",
            message=(
                f"streaming_episode_length={ep:_} is more than half of "
                f"train_size={ts:_} ({ep / ts * 100:.0f}%). Each pass through the "
                f"training data produces only ~{episodes_per_pass:.1f} episodes, giving "
                "the agent very few episode resets and limiting its exposure to diverse "
                "starting conditions within the training window."
            ),
            suggestion=(
                f"Set streaming_episode_length <= train_size // 4 = {ts // 4:_} "
                "for at least 4 starting positions per data pass."
            ),
        )
    return None


def _backend_reads_positions(config: ExperimentConfig) -> bool:
    """Only the gym_trading_env backends build their action space from env.positions.

    tradingenv always uses a [-1, 1] box and gym_anytrading a fixed Sell/Buy pair,
    so position checks on those backends would judge a value that is ignored (#1382).
    """
    return str(config.env.backend).startswith("gym_trading_env")


def _check_positions_one_sided(config: ExperimentConfig) -> Finding | None:
    """WARN: all positions non-negative or non-positive → agent cannot take the other side."""
    if not _backend_reads_positions(config):
        return None
    positions = config.env.positions
    if not positions or len(set(positions)) < 2:
        return None
    all_non_neg = all(p >= 0 for p in positions)
    all_non_pos = all(p <= 0 for p in positions)
    if all_non_neg:
        return Finding(
            severity=Severity.WARN,
            parameter="env.positions",
            message=(
                f"env.positions={list(positions)} contains no negative values. "
                "The agent cannot short the asset. In trending or mean-reverting markets "
                "this limits returns to only one market direction."
            ),
            suggestion="Add at least one negative position (e.g. -1) to enable shorting.",
        )
    if all_non_pos:
        return Finding(
            severity=Severity.WARN,
            parameter="env.positions",
            message=(
                f"env.positions={list(positions)} contains no positive values. "
                "The agent cannot go long. Returns are limited to short positions only."
            ),
            suggestion="Add at least one positive position (e.g. 1) to enable going long.",
        )
    return None


def _check_effective_training_steps(config: ExperimentConfig) -> Finding | None:
    """WARN: max_steps - init_rand_steps < 1000 → almost no gradient updates will occur."""
    # Only replay-buffer trainers gate updates on init_rand_steps
    # (training_loop warmup_steps); PPO/RANDOM train on every collected step.
    if not _is_off_policy(config.training.algorithm):
        return None
    # Count the whole batches the loop trains on (from the batch that crosses
    # init_rand_steps to the one that reaches max_steps), not raw frames (#1898).
    approx_updates = max(0, _n_collected_batches(config) - _first_trained_batch(config))
    effective = approx_updates * max(1, config.training.frames_per_batch)
    if effective < 1000:
        return Finding(
            severity=Severity.WARN,
            parameter="training.max_steps - training.init_rand_steps",
            message=(
                f"After the random warm-up (init_rand_steps={config.training.init_rand_steps:_}), "
                f"only {effective:_} collected steps are trained on "
                f"(~{approx_updates} collection iterations). This is unlikely to be "
                "sufficient for any meaningful policy learning."
            ),
            suggestion=(
                f"Increase max_steps to at least init_rand_steps + 10_000 = "
                f"{config.training.init_rand_steps + 10_000:_}."
            ),
        )
    return None


def _check_val_size_much_smaller_than_train(config: ExperimentConfig) -> Finding | None:
    """WARN: validation_size < train_size // 10 → model selection signal is very noisy."""
    vs = config.data.validation_size
    ts = config.data.train_size
    if vs is None or ts is None:
        return None
    threshold = ts // 10
    if vs < threshold:
        ratio = ts / vs if vs > 0 else float("inf")
        return Finding(
            severity=Severity.WARN,
            parameter="data.validation_size / data.train_size",
            message=(
                f"validation_size={vs:_} is only {vs / ts * 100:.1f}% of "
                f"train_size={ts:_} (ratio {ratio:.0f}:1). Validation metrics computed "
                "on a very small set have high variance, making it unreliable for "
                "checkpoint selection and early stopping."
            ),
            suggestion=(
                f"Set validation_size >= train_size // 10 = {threshold:_} for a "
                "reasonably stable evaluation signal."
            ),
        )
    return None


def _check_log_interval_too_coarse(config: ExperimentConfig) -> Finding | None:
    """WARN: fewer than 4 log entries over the entire run → nearly blind training."""
    li = config.training.log_interval
    ms = config.training.max_steps
    n = _interval_hits(config, li)
    if n is None:
        return None
    if li > 0 and n < 4:
        return Finding(
            severity=Severity.WARN,
            parameter="training.log_interval / training.max_steps",
            message=(
                f"log_interval={li:_} against max_steps={ms:_} (counted in optimisation steps) produces only "
                f"{n} log entr{'ies' if n != 1 else 'y'} for the entire run. "
                "Without frequent loss logging it is nearly impossible to detect "
                "divergence, instability, or a flat loss early enough to intervene."
            ),
            suggestion="Lower log_interval: it counts optimisation steps, not env frames.",
        )
    return None


def _uses_continuous_action_thresholds(config: ExperimentConfig) -> bool:
    """Only gym_trading_env.continuous maps actor outputs through the thresholds."""
    return str(config.env.backend) == "gym_trading_env.continuous"


def _check_action_thresholds_invalid(config: ExperimentConfig) -> Finding | None:
    """WARN: continuous_action_thresholds unsorted, outside (-1, 1) or miscounted.

    ``ContinuousToDiscreteAction`` needs ``len(positions) - 1`` thresholds, so
    every entry is validated, not just the first two: a single threshold for
    ``[-1, 1]`` or the last of three for four positions can be unreachable too.
    """
    if not _uses_continuous_action_thresholds(config):
        return None
    thresholds = list(config.env.continuous_action_thresholds or [])
    positions = list(config.env.positions or [])
    if not thresholds:
        return None
    if positions and len(thresholds) != len(positions) - 1:
        # The action wrapper raises on this at env build time; flag it before
        # data preparation and training setup are spent on a doomed run.
        return Finding(
            severity=Severity.FATAL,
            parameter="env.continuous_action_thresholds / env.positions",
            message=(
                f"continuous_action_thresholds={thresholds} has {len(thresholds)} "
                f"entries but env.positions={positions} needs "
                f"{len(positions) - 1}: one boundary between each pair of "
                "adjacent positions. The continuous action wrapper rejects this."
            ),
            suggestion=(
                f"Give exactly {len(positions) - 1} increasing thresholds in (-1, 1)."
            ),
        )
    unsorted = [(a, b) for a, b in itertools.pairwise(thresholds) if a >= b]
    if unsorted:
        a, b = unsorted[0]
        return Finding(
            severity=Severity.WARN,
            parameter="env.continuous_action_thresholds",
            message=(
                f"continuous_action_thresholds={thresholds} are not strictly "
                f"increasing ({a} >= {b}). The bucket between those thresholds has "
                "zero width or is inverted, so its position can never be selected "
                "regardless of what the network outputs."
            ),
            suggestion=(
                "Thresholds must be strictly increasing. "
                "Typical values for three positions: [-0.33, 0.33]."
            ),
        )
    unreachable = [t for t in thresholds if t <= -1.0 or t >= 1.0]
    if unreachable:
        return Finding(
            severity=Severity.WARN,
            parameter="env.continuous_action_thresholds",
            message=(
                f"continuous_action_thresholds={thresholds} contain {unreachable}, "
                "outside the open interval (-1, 1). The actor output passes through "
                "tanh and is bounded to (-1, 1), so a threshold at or beyond +-1 is "
                "never crossed and the outermost position bucket on that side can "
                "never be selected."
            ),
            suggestion="Keep every threshold strictly inside (-1, 1), e.g. [-0.33, 0.33].",
        )
    return None


def _check_reward_scale_zero(config: ExperimentConfig) -> Finding | None:
    """FATAL: reward_scale=0 → all rewards are identically zero; no learning signal."""
    if config.env.reward_scale == 0.0:
        return Finding(
            severity=Severity.FATAL,
            parameter="env.reward_scale",
            message=(
                "reward_scale=0: every reward produced by the environment is multiplied "
                "by zero, making the learning signal exactly zero at every step. The "
                "policy gradient / TD error will always be zero and no learning can occur."
            ),
            suggestion="Set reward_scale to a non-zero value (default: 1.0).",
        )
    return None


def _check_eval_steps_too_small(config: ExperimentConfig) -> Finding | None:
    """WARN: eval_steps < 10 → evaluation metrics computed on fewer than 10 steps are noise."""
    es = _effective_eval_steps(config)
    if es is not None and es < 10:
        return Finding(
            severity=Severity.WARN,
            parameter="evaluation.eval_steps",
            message=(
                f"eval_steps={es}: evaluation metrics (Sharpe, drawdown, win-rate, etc.) "
                "computed over fewer than 10 steps have very high variance and are "
                "essentially random. They cannot reliably distinguish good policies from "
                "bad ones."
            ),
            suggestion="Set eval_steps >= 50 for minimally useful metrics.",
        )
    return None


def _check_ppo_frames_too_small(config: ExperimentConfig) -> Finding | None:
    """WARN (PPO): frames_per_batch < 32 → advantage estimates across too few steps are very noisy."""
    if not _is_ppo(config.training.algorithm):
        return None
    f = config.training.frames_per_batch
    if f < 32:
        return Finding(
            severity=Severity.WARN,
            parameter="training.frames_per_batch",
            message=(
                f"frames_per_batch={f} for PPO: advantage estimates computed over "
                f"only {f} steps have very high variance. PPO's clipped objective "
                "assumes a reasonably large batch to form stable advantage baselines; "
                "with so few steps the update direction is dominated by noise."
            ),
            suggestion="Set frames_per_batch >= 64, ideally 256–2048 for PPO.",
        )
    return None


def _check_actor_network_bottleneck(config: ExperimentConfig) -> Finding | None:
    """WARN: narrowest actor layer < 8 → almost certainly too small to learn non-trivial policies."""
    if not _trains_neural_networks(config.training.algorithm):
        return None
    min_dim = min(config.network.actor_hidden_dims)
    if min_dim < 8:
        return Finding(
            severity=Severity.WARN,
            parameter="network.actor_hidden_dims",
            message=(
                f"network.actor_hidden_dims={config.network.actor_hidden_dims}: "
                f"the narrowest layer has only {min_dim} units. "
                "With fewer than 8 neurons in a layer the actor almost certainly lacks "
                "the representational capacity to learn non-trivial trading policies, "
                "regardless of how long training runs."
            ),
            suggestion=(
                "Use at least 16 units in every hidden layer. "
                "A common baseline for trading is [64, 32] or [128, 64]."
            ),
        )
    return None


def _check_no_neutral_position(config: ExperimentConfig) -> Finding | None:
    """WARN: 0 not in positions → agent is always invested; cannot go flat."""
    if not _backend_reads_positions(config):
        return None
    positions = config.env.positions
    if positions is None or len(positions) < 2:
        return None
    if 0 not in positions:
        return Finding(
            severity=Severity.WARN,
            parameter="env.positions",
            message=(
                f"env.positions={list(positions)}: the neutral (flat) position 0 is "
                "absent. The agent is always invested and can never exit the market. "
                "This forces the agent to choose between Long and Short at every step, "
                "which may be intentional but eliminates one important degree of freedom "
                "and increases exposure during adverse conditions."
            ),
            suggestion=(
                "Add 0 to positions if a flat position is meaningful for this strategy, "
                "e.g. positions=[-1, 0, 1]."
            ),
        )
    return None


def _check_temp_eval_shorter_than_final(config: ExperimentConfig) -> Finding | None:
    """WARN: temp_eval.max_steps < eval_steps → periodic eval runs fewer steps than final eval."""
    # Without a positive interval no periodic eval runs (experiment_runner),
    # so its step cap cannot matter.
    interval = config.training.temp_eval.interval
    if interval is None or interval <= 0:
        return None
    temp_max = config.training.temp_eval.max_steps
    final_steps = _effective_eval_steps(config)
    # Both evaluations are capped at len(val) - 1 steps, so a temp_eval cap
    # above that runs exactly as long as the final evaluation (#1900).
    vs = config.data.validation_size
    temp_steps = temp_max if vs is None else min(temp_max, max(0, vs - 1))
    if final_steps is not None and temp_steps < final_steps:
        return Finding(
            severity=Severity.WARN,
            parameter="training.temp_eval.max_steps / evaluation.eval_steps",
            message=(
                f"temp_eval.max_steps={temp_max:_} < eval_steps={final_steps:_}: "
                "periodic evaluation during training is capped at fewer steps than the "
                "final post-training evaluation. The best-checkpoint selection signal "
                "(from periodic eval) is noisier than the evaluation it is supposed to "
                "predict, making checkpoint selection less reliable."
            ),
            suggestion=(
                f"Set temp_eval.max_steps >= eval_steps={final_steps:_}, "
                "or reduce eval_steps."
            ),
        )
    return None


def _check_value_network_underpowered_ppo(config: ExperimentConfig) -> Finding | None:
    """WARN (PPO): value network narrower than actor → critic can't accurately evaluate what actor learns."""
    if not _is_ppo(config.training.algorithm):
        return None
    min_actor = min(config.network.actor_hidden_dims)
    min_value = min(config.network.value_hidden_dims)
    if min_value < min_actor:
        return Finding(
            severity=Severity.WARN,
            parameter="network.value_hidden_dims / network.actor_hidden_dims",
            message=(
                f"PPO value network bottleneck ({min_value} units) is narrower than "
                f"actor bottleneck ({min_actor} units). "
                "In PPO the value function is the baseline used to compute advantages. "
                "An underpowered critic produces high-variance advantage estimates, "
                "making actor updates noisy even when the actor has sufficient capacity."
            ),
            suggestion=(
                "Set value_hidden_dims so its narrowest layer >= actor's narrowest layer. "
                f"Consider value_hidden_dims with min >= {min_actor}."
            ),
        )
    return None


def _check_val_test_imbalance(config: ExperimentConfig) -> Finding | None:
    """WARN: val_size and test_size both set but differ by more than 5×."""
    vs = config.data.validation_size
    ts = config.data.test_size
    if vs is None or ts is None or vs == 0 or ts == 0:
        return None
    ratio = max(vs, ts) / min(vs, ts)
    if ratio > 5:
        bigger, bigger_val, smaller, smaller_val = (
            ("validation_size", vs, "test_size", ts)
            if vs > ts
            else ("test_size", ts, "validation_size", vs)
        )
        return Finding(
            severity=Severity.WARN,
            parameter="data.validation_size / data.test_size",
            message=(
                f"{bigger}={bigger_val:_} is {ratio:.0f}× {smaller}={smaller_val:_}. "
                "A strongly imbalanced val/test split means that either model selection "
                "signal is noisier than holdout evaluation, or the final out-of-sample "
                "estimate is less reliable than the validation score. "
                "Either way, the split does not represent the real deployment scenario."
            ),
            suggestion=(
                "Keep validation_size and test_size within 2–3× of each other. "
                f"Consider {smaller}={bigger_val:_} or {bigger}={smaller_val:_}."
            ),
        )
    return None


def _check_positions_high_leverage(config: ExperimentConfig) -> Finding | None:
    """WARN: any position magnitude > 2 → more than 2× leverage, high bankruptcy risk."""
    if not _backend_reads_positions(config):
        return None
    positions = config.env.positions
    if not positions:
        return None
    max_lev = max(abs(p) for p in positions)
    if max_lev > 2:
        large = [p for p in positions if abs(p) > 2]
        return Finding(
            severity=Severity.WARN,
            parameter="env.positions",
            message=(
                f"env.positions contains values with |position| > 2: {large}. "
                f"At {max_lev}× leverage an adverse move of {1 / max_lev * 100:.0f}% "
                "is sufficient to wipe the entire portfolio. Combined with trading fees "
                "and realistic market volatility, the agent is at high risk of broker "
                "bankruptcy during evaluation, producing -100% return cliffs in the "
                "equity curve."
            ),
            suggestion=(
                "Use position magnitudes of 1 or less unless leverage is explicitly "
                "supported by the environment and your research goal requires it."
            ),
        )
    return None


def _check_es_stale_policy_config(config: ExperimentConfig) -> Finding | None:
    """Stale-policy early stopping misconfigured.

    FATAL when ``es_stale_policy_min_ratio > 1``: the position-change ratio is a
    fraction in [0, 1], so the threshold can never be met and the run is stopped
    as "stale" as soon as the first window fills. WARN when the window is too
    small to be reliable.
    """
    ratio = getattr(config.training, "es_stale_policy_min_ratio", 0.0)
    window = getattr(config.training, "es_stale_policy_window", 20)
    if ratio <= 0.0:
        return None
    if ratio > 1.0:
        return Finding(
            severity=Severity.FATAL,
            parameter="training.es_stale_policy_min_ratio",
            message=(
                f"es_stale_policy_min_ratio={ratio} > 1. The position-change ratio "
                "is a fraction in [0, 1], so no policy can reach this threshold: "
                "stale-policy early stopping would end the run as soon as the first "
                f"{window}-episode window fills, even if the agent changes position "
                "on every step."
            ),
            suggestion=(
                f"Use a fraction in (0, 1] (did you mean {ratio / 100:g}?), "
                "or 0 to disable stale-policy early stopping."
            ),
        )
    if window < 5:
        return Finding(
            severity=Severity.WARN,
            parameter="training.es_stale_policy_window",
            message=(
                f"es_stale_policy_window={window} with es_stale_policy_min_ratio={ratio}: "
                "a window smaller than 5 episodes is too noisy — early stopping may fire "
                "spuriously during the random warm-up or after a single degenerate episode."
            ),
            suggestion="Set es_stale_policy_window >= 10 for a stable signal.",
        )
    return None


def _check_es_saturation_config(config: ExperimentConfig) -> Finding | None:
    """WARN: saturation early stopping enabled but window too small or threshold implausible.

    A threshold of 1 or more can never be exceeded, so it disables the stop.
    """
    rate = getattr(config.training, "es_saturation_max_rate", 0.0)
    window = getattr(config.training, "es_saturation_window", 20)
    if rate <= 0.0:
        return None
    if str(config.env.backend).startswith("gym_anytrading"):
        # Short/Long only: every step is at full exposure for any policy (#1660).
        return Finding(
            severity=Severity.WARN,
            parameter="training.es_saturation_max_rate",
            message=(
                f"es_saturation_max_rate={rate} with backend={config.env.backend}: "
                "gym_anytrading has no flat position, so every step counts as "
                "full exposure and the saturation guardrail is skipped at runtime."
            ),
            suggestion="Set es_saturation_max_rate=0 for gym_anytrading backends.",
        )
    positions = getattr(config.env, "positions", None)
    if (
        str(config.env.backend).startswith("gym_trading_env")
        and positions
        and not any(float(p) == 0.0 for p in positions)
    ):
        # Executed positions come from env.positions: without a 0 every step
        # is at full exposure for any policy (#1745).
        return Finding(
            severity=Severity.WARN,
            parameter="training.es_saturation_max_rate",
            message=(
                f"es_saturation_max_rate={rate} with backend={config.env.backend} "
                f"and env.positions={list(positions)}: there is no flat position, "
                "so every step counts as full exposure and the saturation "
                "guardrail is skipped at runtime."
            ),
            suggestion=("Set es_saturation_max_rate=0, or add 0 to env.positions."),
        )
    if window < 5:
        return Finding(
            severity=Severity.WARN,
            parameter="training.es_saturation_window",
            message=(
                f"es_saturation_window={window} with es_saturation_max_rate={rate}: "
                "a window smaller than 5 episodes is too noisy — saturation early stopping "
                "may fire spuriously during warm-up."
            ),
            suggestion="Set es_saturation_window >= 10 for a stable signal.",
        )
    if rate >= 1.0:
        # The monitor fires on mean_rate > max_rate and the rate is at most 1,
        # so a threshold of 1 or more silently disables the stop.
        return Finding(
            severity=Severity.WARN,
            parameter="training.es_saturation_max_rate",
            message=(
                f"es_saturation_max_rate={rate} >= 1. The saturation rate is the "
                "fraction of steps at an extreme position, at most 1.0, and the "
                "early stop fires only when it exceeds the threshold, so saturation "
                "early stopping can never fire even though it is configured as on."
            ),
            suggestion=(
                f"Use a fraction in (0, 1) (did you mean {rate / 100:g}?), "
                "or 0 to disable saturation early stopping explicitly."
            ),
        )
    if rate < 0.5:
        return Finding(
            severity=Severity.WARN,
            parameter="training.es_saturation_max_rate",
            message=(
                f"es_saturation_max_rate={rate} is very low. The saturation rate measures "
                "the fraction of steps at non-neutral positions. A threshold below 0.5 "
                "would fire even when the agent spends less than half its time invested, "
                "which is probably not the intent."
            ),
            suggestion="Typical values are 0.85–0.99 (fire when agent is almost always invested).",
        )
    return None


def _check_off_policy_too_few_total_updates(config: ExperimentConfig) -> Finding | None:
    """WARN (off-policy): total gradient updates < 500 → too few weight updates for convergence."""
    if not _is_off_policy(config.training.algorithm):
        return None
    effective_steps = config.training.max_steps - config.training.init_rand_steps
    if effective_steps <= 0:
        return None
    batches = max(0, _n_collected_batches(config) - _first_trained_batch(config))
    total_updates = batches * config.training.optim_steps_per_batch
    if total_updates < 500:
        return Finding(
            severity=Severity.WARN,
            parameter=(
                "(training.max_steps - training.init_rand_steps) "
                "/ training.frames_per_batch * training.optim_steps_per_batch"
            ),
            message=(
                f"Total gradient updates = {total_updates} "
                f"({batches} batches × {config.training.optim_steps_per_batch} optim steps). "
                "Fewer than 500 weight updates is generally not enough for an off-policy "
                "algorithm to converge on any meaningful signal, even in simple environments."
            ),
            suggestion=(
                f"Increase max_steps or reduce frames_per_batch so that "
                f"(max_steps - init_rand_steps) / frames_per_batch × optim_steps_per_batch >= 500. "
                f"E.g. max_steps >= {config.training.init_rand_steps + 500 * config.training.frames_per_batch // max(config.training.optim_steps_per_batch, 1):_}."
            ),
        )
    return None


def _is_sac(algorithm: str) -> bool:
    """Check if algorithm is SAC (Soft Actor-Critic)."""
    return algorithm.upper() == "SAC"


def _is_td3(algorithm: str) -> bool:
    """Check if algorithm is TD3 (Twin Delayed DDPG)."""
    return algorithm.upper() == "TD3"


# ---------------------------------------------------------------------------
# SAC-specific guardrails
# ---------------------------------------------------------------------------


def _check_sac_initial_alpha_too_large(config: ExperimentConfig) -> Finding | None:
    """WARN (SAC): initial_alpha > 1.0 → entropy term dominates; policy commits to random actions."""
    if not _is_sac(config.training.algorithm):
        return None
    alpha = config.training.sac.initial_alpha
    if alpha > 1.0:
        return Finding(
            severity=Severity.WARN,
            parameter="training.sac.initial_alpha",
            message=(
                f"initial_alpha={alpha}: the entropy coefficient is very large. "
                "In SAC the objective is J = Q(s,a) - α log π(a|s). With α > 1, "
                "the entropy term dominates and the policy is pushed toward maximum "
                "entropy (uniform) regardless of value estimates. The agent effectively "
                "learns to act randomly."
            ),
            suggestion="Typical values are 0.1–0.5. Consider initial_alpha=0.2.",
        )
    return None


def _check_sac_initial_alpha_too_small(config: ExperimentConfig) -> Finding | None:
    """WARN (SAC): initial_alpha < 0.01 → almost no exploration; policy may commit prematurely."""
    if not _is_sac(config.training.algorithm):
        return None
    alpha = config.training.sac.initial_alpha
    if alpha < 0.01:
        return Finding(
            severity=Severity.WARN,
            parameter="training.sac.initial_alpha",
            message=(
                f"initial_alpha={alpha}: the entropy coefficient is near-zero. "
                "SAC relies on entropy regularization for exploration; with such a low "
                "initial value the policy is almost deterministic from the start. "
                "This can cause premature convergence to suboptimal deterministic policies."
            ),
            suggestion="Typical values are 0.1–0.5. Consider initial_alpha=0.2.",
        )
    return None


def _check_sac_target_entropy_implausible(config: ExperimentConfig) -> Finding | None:
    """WARN (SAC): target_entropy outside plausible range for action dimension."""
    if not _is_sac(config.training.algorithm):
        return None
    target = config.training.sac.target_entropy
    if target is None or target == "auto":
        return None  # Auto-set to -dim, which is correct

    # For continuous actions with TanhNormal, max entropy is -dim (uniform distribution)
    # Minimal plausible entropy depends on action space, but -0.1 * dim is a reasonable lower bound
    # We need n_act which depends on env, but we can infer from action bounds if available
    # or just use a generic warning for extreme values
    if target > 0:
        return Finding(
            severity=Severity.WARN,
            parameter="training.sac.target_entropy",
            message=(
                f"target_entropy={target} > 0: target entropy is positive. "
                "Entropy is always ≤ 0 for continuous distributions; a positive target "
                "is meaningless and may cause the alpha optimizer to diverge."
            ),
            suggestion="Set target_entropy to a negative value (e.g. -dim(actions)), or None for auto.",
        )
    if target < -10:
        return Finding(
            severity=Severity.WARN,
            parameter="training.sac.target_entropy",
            message=(
                f"target_entropy={target}: very negative target entropy. "
                "This asks the policy to be extremely deterministic, which may limit "
                "exploration and cause premature convergence. A continuous action's "
                "maximum entropy is approximately -dim(actions)."
            ),
            suggestion="Typical values are in [-dim(actions), -0.5*dim(actions)]. Consider None for auto (-dim).",
        )
    return None


def _check_sac_alpha_lr_imbalance(config: ExperimentConfig) -> Finding | None:
    """WARN (SAC): alpha_lr >> actor_lr → temperature adapts faster than policy, causing instability."""
    if not _is_sac(config.training.algorithm):
        return None
    alpha_lr = config.training.sac.alpha_lr
    actor_lr = config.training.actor_lr
    if alpha_lr > actor_lr * 10:
        ratio = alpha_lr / actor_lr
        return Finding(
            severity=Severity.WARN,
            parameter="training.sac.alpha_lr / training.actor_lr",
            message=(
                f"alpha_lr={alpha_lr:.2e} is {ratio:.0f}× actor_lr={actor_lr:.2e}. "
                "The temperature parameter α will adapt much faster than the policy, "
                "causing the entropy regularization strength to fluctuate wildly during "
                "training. This destabilizes the policy objective J = Q - α log π."
            ),
            suggestion="Keep alpha_lr within 1–10× of actor_lr. Typical: both in [1e-4, 3e-4].",
        )
    if alpha_lr < actor_lr / 10:
        ratio = actor_lr / alpha_lr
        return Finding(
            severity=Severity.WARN,
            parameter="training.sac.alpha_lr / training.actor_lr",
            message=(
                f"alpha_lr={alpha_lr:.2e} is {ratio:.0f}× smaller than actor_lr={actor_lr:.2e}. "
                "The temperature parameter adapts so slowly that α essentially never adjusts "
                "from its initial value. You might as well use a fixed_alpha SAC variant."
            ),
            suggestion="Increase alpha_lr to be within 0.1–1× of actor_lr. Typical: both in [1e-4, 3e-4].",
        )
    return None


# ---------------------------------------------------------------------------
# TD3-specific guardrails
# ---------------------------------------------------------------------------


def _check_td3_policy_delay_too_small(config: ExperimentConfig) -> Finding | None:
    """WARN (TD3): policy_delay < 2 → eliminates TD3's key advantage over DDPG."""
    if not _is_td3(config.training.algorithm):
        return None
    delay = config.training.td3.policy_delay
    if delay < 1:
        return Finding(
            severity=Severity.FATAL,
            parameter="training.td3.policy_delay",
            message=(
                f"policy_delay={delay}: the trainer computes step % policy_delay, "
                "which raises ZeroDivisionError (or never updates the actor)."
            ),
            suggestion="Set policy_delay >= 1 (the TD3 paper uses 2).",
        )
    if delay < 2:
        return Finding(
            severity=Severity.WARN,
            parameter="training.td3.policy_delay",
            message=(
                f"policy_delay={delay}: TD3 updates the actor every {delay} critic steps, "
                f"but TD3's key innovation is delayed actor updates (typically 2 or more). "
                "With delay < 2, the actor updates every step, which eliminates the "
                "variance reduction benefit and makes TD3 essentially DDPG with twin critics."
            ),
            suggestion="Set policy_delay >= 2. The original TD3 paper uses policy_delay=2.",
        )
    if delay > 10:
        return Finding(
            severity=Severity.WARN,
            parameter="training.td3.policy_delay",
            message=(
                f"policy_delay={delay}: actor updates only every {delay} critic steps. "
                "Such a large delay can slow policy improvement significantly, especially "
                "in the early stages of training when the critic is still learning."
            ),
            suggestion="Typical values are 1–3. Consider policy_delay=2.",
        )
    return None


# ---------------------------------------------------------------------------
# General learning rate guardrails
# ---------------------------------------------------------------------------


def _check_actor_lr_too_small(config: ExperimentConfig) -> Finding | None:
    """WARN: actor_lr < 1e-5 → policy essentially never updates."""
    if not _trains_neural_networks(config.training.algorithm):
        return None
    lr = config.training.actor_lr
    if lr < 1e-5:
        return Finding(
            severity=Severity.WARN,
            parameter="training.actor_lr",
            message=(
                f"actor_lr={lr:.2e} is extremely small. With Adam, a learning rate "
                "below 1e-5 means parameter updates are so tiny that the policy "
                "effectively never changes, even after many gradient steps. Training "
                "will appear to run but the agent will not learn."
            ),
            suggestion="Typical actor LRs are 1e-4–3e-4. Consider actor_lr=1e-4.",
        )
    return None


def _check_value_lr_too_small(config: ExperimentConfig) -> Finding | None:
    """WARN: value_lr < 1e-5 → critic essentially never learns."""
    if not _trains_neural_networks(config.training.algorithm):
        return None
    lr = config.training.value_lr
    if lr < 1e-5:
        return Finding(
            severity=Severity.WARN,
            parameter="training.value_lr",
            message=(
                f"value_lr={lr:.2e} is extremely small. The critic updates so slowly "
                "that value estimates remain near their initialisation throughout training. "
                "This produces noisy or flat advantages, making policy updates ineffective."
            ),
            suggestion="Typical value LRs are 1e-3–3e-3 (10× actor). Consider value_lr=1e-3.",
        )
    return None


def _check_weight_decay_imbalance(config: ExperimentConfig) -> Finding | None:
    """WARN: actor_weight_decay and value_weight_decay differ by > 100×."""
    if not _trains_neural_networks(config.training.algorithm):
        return None
    awd = config.training.actor_weight_decay
    vwd = config.training.value_weight_decay
    if awd == 0 and vwd == 0:
        return None
    if awd > 0 and vwd > 0:
        ratio = max(awd, vwd) / min(awd, vwd)
        if ratio > 100:
            larger = "actor" if awd > vwd else "value"
            return Finding(
                severity=Severity.WARN,
                parameter="training.actor_weight_decay / training.value_weight_decay",
                message=(
                    f"{larger}_weight_decay is {ratio:.0f}× the other. Such asymmetric "
                    f"L2 regularization heavily penalises one network relative to the other, "
                    "biasing the learning dynamics. The heavily regularized network may "
                    "underfit while the other overfits."
                ),
                suggestion="Keep weight decay ratios within 10–100×. Typical: actor=1e-4, value=1e-2.",
            )
    return None


def _check_sample_size_too_small(config: ExperimentConfig) -> Finding | None:
    """WARN: sample_size < 16 → gradient estimates are very noisy."""
    # RECURRENT_PPO never reads sample_size; RANDOM/LINEAR take no gradient steps.
    algo = config.training.algorithm
    if not (_is_off_policy(algo) or _uses_ppo_minibatching(algo)):
        return None
    s = config.training.sample_size
    if s < 16:
        return Finding(
            severity=Severity.WARN,
            parameter="training.sample_size",
            message=(
                f"sample_size={s}: mini-batches smaller than 16 produce very noisy "
                "gradient estimates. High variance updates can cause training instability "
                "and slow convergence, especially for value-based methods."
            ),
            suggestion="Set sample_size >= 32, ideally 64–256 for stable gradients.",
        )
    return None


def _check_optim_steps_excessive(config: ExperimentConfig) -> Finding | None:
    """WARN: optim_steps_per_batch > 100 → risk of overfitting to a single batch."""
    # Only the off-policy loop reads optim_steps_per_batch.
    if not _is_off_policy(config.training.algorithm):
        return None
    steps = config.training.optim_steps_per_batch
    if steps > 100:
        return Finding(
            severity=Severity.WARN,
            parameter="training.optim_steps_per_batch",
            message=(
                f"optim_steps_per_batch={steps}: performing many gradient updates on "
                "the same collected batch before collecting new data. This risks "
                "overfitting to the current batch, especially early in training when "
                "the replay buffer has high temporal correlation."
            ),
            suggestion="Typical values are 1–10. Consider optim_steps_per_batch <= 10.",
        )
    return None


def _check_frames_per_batch_vs_max_steps(config: ExperimentConfig) -> Finding | None:
    """WARN: fewer than 2 collection iterations before max_steps is reached.

    The loop collects whole batches until the cumulative count reaches
    max_steps, i.e. ceil(max_steps / frames_per_batch) of them, so
    max_steps // frames_per_batch undercounts (#1898).
    """
    f = config.training.frames_per_batch
    ms = config.training.max_steps
    updates = _n_collected_batches(config)
    if updates < 2:
        return Finding(
            severity=Severity.WARN,
            parameter="training.frames_per_batch / training.max_steps",
            message=(
                f"frames_per_batch={f:_} allows only ~{updates} collection iteration(s) "
                f"before max_steps={ms:_} is reached. With so few gradient updates, "
                "meaningful learning is unlikely."
            ),
            suggestion=f"Set frames_per_batch <= max_steps // 10 = {ms // 10:_} for ~10 updates.",
        )
    return None


def _check_buffer_size_vs_sample_size(config: ExperimentConfig) -> Finding | None:
    """WARN (off-policy): buffer_size < 10 × sample_size → samples are highly correlated."""
    if not _is_off_policy(config.training.algorithm):
        return None
    b = config.training.buffer_size
    s = config.training.sample_size
    if b < s * 10:
        return Finding(
            severity=Severity.WARN,
            parameter="training.buffer_size / training.sample_size",
            message=(
                f"buffer_size={b:_} is only {b / s:.1f}× sample_size={s}. "
                "With such a small buffer, sampled mini-batches have high temporal "
                "correlation, reducing the variance-reduction benefit of experience replay."
            ),
            suggestion=f"Set buffer_size >= sample_size × 50 = {s * 50:_}.",
        )
    return None


def _check_first_layer_bottleneck(config: ExperimentConfig) -> Finding | None:
    """WARN: first hidden layer narrower than observation dim → input information bottleneck."""
    if not _trains_neural_networks(config.training.algorithm):
        return None
    if not config.network.actor_hidden_dims:
        return None
    first_layer = config.network.actor_hidden_dims[0]
    # Observation dimension varies; we can't get it directly from config
    # But we can warn if it's suspiciously small (less than 16)
    if first_layer < 16:
        return Finding(
            severity=Severity.WARN,
            parameter="network.actor_hidden_dims",
            message=(
                f"actor_hidden_dims first layer={first_layer} is very narrow. "
                "If this is smaller than the observation dimension, it creates an "
                "information bottleneck at the input that prevents the network from "
                "learning useful representations."
            ),
            suggestion="Use at least 32 units in the first layer, ideally 64–128.",
        )
    return None


def _check_network_depth_mismatch(config: ExperimentConfig) -> Finding | None:
    """WARN: actor and value networks have vastly different depths."""
    if not _trains_neural_networks(config.training.algorithm):
        return None
    actor_depth = len(config.network.actor_hidden_dims)
    value_depth = len(config.network.value_hidden_dims)
    if abs(actor_depth - value_depth) >= 3:
        return Finding(
            severity=Severity.WARN,
            parameter="network.actor_hidden_dims / network.value_hidden_dims",
            message=(
                f"Actor has {actor_depth} hidden layers, value has {value_depth}. "
                "Large depth differences mean the two networks have very different "
                "representational capacities and learning speeds. This can cause "
                "training instability, especially when the value function is used "
                "as the bootstrap target."
            ),
            suggestion="Keep layer counts within 1–2 of each other. Typical: both 2–3 layers.",
        )
    return None


def _check_action_bounds_asymmetry(config: ExperimentConfig) -> Finding | None:
    """WARN (continuous): action bounds highly asymmetric → bias toward one side of action space."""
    # This only applies to continuous action environments with custom bounds
    if not _uses_continuous_action_thresholds(config):
        return None
    thresholds = config.env.continuous_action_thresholds
    if not thresholds:
        return None
    # The outermost thresholds bound the extreme buckets; inner ones (for four
    # or more positions) do not decide how easy the extremes are to reach.
    # With two positions the single threshold is both bounds (#1903).
    lo, hi = thresholds[0], thresholds[-1]
    if abs(lo + hi) > 0.3:  # Not symmetric around 0
        mid = (lo + hi) / 2
        return Finding(
            severity=Severity.WARN,
            parameter="env.continuous_action_thresholds",
            message=(
                f"continuous_action_thresholds={list(thresholds)} are asymmetric around 0 "
                f"(midpoint={mid:.2f}). The tanh output is symmetric, so asymmetric "
                "thresholds create a bias where one extreme position is easier to reach "
                "than the other. The agent may learn to favor one side."
            ),
            suggestion=(
                "Use symmetric thresholds around 0, e.g. "
                f"{'[0.0]' if len(thresholds) == 1 else '[-0.33, 0.33]'}."
            ),
        )
    return None


# ---------------------------------------------------------------------------
# Registry and public entry point
# ---------------------------------------------------------------------------

_ALL_CHECKS = [
    # FATAL first
    _check_reward_scale_zero,
    _check_streaming_episode_vs_train_size,
    _check_oracle_features_require_opt_in,
    _check_train_size_vs_warmup_rows,
    # WARN
    _check_sample_size_vs_init_rand,
    _check_sample_size_vs_buffer,
    _check_ppo_minibatch_vs_batch,
    _check_frames_per_batch_vs_train_size,
    _check_init_rand_overflows_buffer,
    _check_init_rand_too_small,
    _check_frames_per_batch_vs_buffer,
    _check_optim_steps_replay_reuse,
    _check_eval_interval,
    _check_dsr_reward_scale,
    _check_dsr_eta_range,
    _check_ppo_updates_per_rollout,
    _check_ppo_clip_epsilon,
    _check_ppo_entropy_bonus,
    _check_ppo_vf_coef,
    _check_td3_noise_vs_clip,
    _check_tau_too_large,
    _check_obs_clip_none,
    _check_trading_fees,
    _check_frictionless_microstructure,
    _check_learning_rates,
    _check_warmup_rows,
    _check_validation_size_vs_eval_steps,
    _check_no_checkpoints_long_run,
    _check_log_interval_vs_eval_interval,
    _check_single_position,
    _check_no_exploration,
    _check_seed_none,
    _check_buffer_never_full,
    _check_grad_norm_too_tight,
    _check_exploration_noise_too_large,
    _check_actor_lr_dominates_value_lr,
    _check_streaming_episode_too_long,
    _check_positions_one_sided,
    _check_effective_training_steps,
    _check_val_size_much_smaller_than_train,
    _check_log_interval_too_coarse,
    _check_action_thresholds_invalid,
    _check_eval_steps_too_small,
    _check_ppo_frames_too_small,
    _check_actor_network_bottleneck,
    _check_no_neutral_position,
    _check_temp_eval_shorter_than_final,
    _check_value_network_underpowered_ppo,
    _check_val_test_imbalance,
    _check_positions_high_leverage,
    _check_off_policy_too_few_total_updates,
    _check_es_stale_policy_config,
    _check_es_saturation_config,
    # New guardrails
    _check_sac_initial_alpha_too_large,
    _check_sac_initial_alpha_too_small,
    _check_sac_target_entropy_implausible,
    _check_sac_alpha_lr_imbalance,
    _check_td3_policy_delay_too_small,
    _check_actor_lr_too_small,
    _check_value_lr_too_small,
    _check_weight_decay_imbalance,
    _check_sample_size_too_small,
    _check_optim_steps_excessive,
    _check_frames_per_batch_vs_max_steps,
    _check_buffer_size_vs_sample_size,
    _check_first_layer_bottleneck,
    _check_network_depth_mismatch,
    _check_action_bounds_asymmetry,
]


def check_config_guardrails(config: ExperimentConfig) -> list[Finding]:
    """Run all guardrail checks; return every finding, sorted FATAL first.

    Checks listed in ``config.disabled_guardrails`` are skipped.  Each entry
    is matched against the check function name with or without the leading
    underscore, so both ``"_check_td3_policy_delay_too_small"`` and
    ``"check_td3_policy_delay_too_small"`` are accepted. Entries that name no
    check are reported as a WARN, so a typo cannot leave a check silently on.
    """
    disabled = getattr(config, "disabled_guardrails", None) or []
    if isinstance(disabled, str):  # list("_check_x") would split it into characters
        disabled = [disabled]
    skip = {str(n).lstrip("_") for n in disabled}

    findings: list[Finding] = []
    unknown = sorted(skip - {check.__name__.lstrip("_") for check in _ALL_CHECKS})
    if unknown:
        findings.append(
            Finding(
                severity=Severity.WARN,
                parameter="disabled_guardrails",
                message=(
                    f"disabled_guardrails entries {unknown} match no guardrail check, "
                    "so they disable nothing."
                ),
                suggestion=(
                    "Use check function names such as "
                    "'check_td3_policy_delay_too_small' (leading underscore optional)."
                ),
            )
        )
    for check in _ALL_CHECKS:
        if check.__name__.lstrip("_") in skip:
            continue
        try:
            result = check(config)
            if result is not None:
                findings.append(result)
        except Exception as exc:  # never let a guardrail crash the run
            logger.warning(
                "guardrail check {} failed unexpectedly: {}", check.__name__, exc
            )
            # Surface the crash as a WARN finding too, so a swallowed exception
            # cannot hide behind the "Guardrails passed" banner (a check that
            # raises has silently stopped protecting the config).
            findings.append(
                Finding(
                    severity=Severity.WARN,
                    parameter=f"guardrail:{check.__name__}",
                    message=(
                        f"guardrail check {check.__name__} raised "
                        f"{type(exc).__name__}: {exc} and did not run. This "
                        "configuration is not fully checked."
                    ),
                    suggestion=(
                        "Report this — a guardrail crashing on a valid config "
                        "is a bug in the check, not in the config."
                    ),
                )
            )
    findings.sort(key=lambda f: 0 if f.severity == Severity.FATAL else 1)
    return findings
