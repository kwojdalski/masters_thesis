"""Configuration for trading RL experiments."""

import dataclasses
import datetime
import math
import os
import typing
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import find_dotenv, load_dotenv

try:
    from omegaconf import OmegaConf
except ImportError:  # pragma: no cover - optional dependency
    OmegaConf = None

from trading_rl.constants import (
    RUN_MODES,
    ActionPenaltyType,
    Algorithm,
    BenchmarkName,
    EnvBackend,
    EnvMode,
    EvalSymbolSelection,
    ExecutionPrice,
    ExplainabilityMethod,
    LossFunction,
    MetricName,
    RewardType,
    SplitName,
    StatisticalTest,
    TradePosition,
)

# Load .env before any env-backed default below is evaluated. No-op if no
# .env file exists (e.g. CI, or a machine that only sets real env vars).
load_dotenv(find_dotenv())

_COMMAND_STEMS = {"train", "evaluate", "experiment"}

# Root directory for per-run experiment artifacts (checkpoints, results.json,
# benchmark tables, plots) written by train/evaluate. Distinct from the
# `logger` package's RL_LOG_DIR, which is for rotating text logs only.
EXPERIMENT_OUTPUT_DIR = Path(
    os.environ.get("EXPERIMENT_OUTPUT_DIR", "output/experiments")
)

# Default MLflow store for train/evaluate (.env.example documents this knob).
# Read once here, like EXPERIMENT_OUTPUT_DIR: mlflow.set_tracking_uri rewrites
# the env var later in the process.
DEFAULT_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"

# Repository checkout root (src/trading_rl/config.py -> repo). Anchors paths
# that must not depend on the working directory a command is started from.
REPO_ROOT = Path(__file__).resolve().parents[2]

_SQLITE_PREFIX = "sqlite:///"


def absolute_tracking_uri(uri: str, base: Path | None = None) -> str:
    """Return ``uri`` with a relative local store path made absolute.

    MLflow resolves ``sqlite:///mlflow.db`` and bare paths against the current
    working directory, so a URI saved verbatim points at a different store
    when it is reused from another directory.

    Parameters
    ----------
    uri : str
        MLflow tracking URI.
    base : Path or None
        Directory a relative path is resolved against; defaults to the cwd.

    Returns
    -------
    str
        The URI with an absolute path for relative ``sqlite:///`` and bare
        path stores; every other URI (http, databricks, absolute paths, ...)
        unchanged.
    """
    anchor = Path.cwd() if base is None else Path(base)
    if uri.startswith(_SQLITE_PREFIX):
        db_path = uri[len(_SQLITE_PREFIX) :]
        if not db_path or db_path.startswith("/") or db_path.startswith(":memory:"):
            return uri
        return f"{_SQLITE_PREFIX}{(anchor / db_path).resolve()}"
    # A bare path is a local file store; "databricks" is a scheme-less URI.
    is_bare_path = (
        uri
        and ":" not in uri
        and not uri.startswith("databricks")
        and not Path(uri).is_absolute()
    )
    if is_bare_path:
        return str((anchor / uri).resolve())
    return uri


def sqlite_store_path(uri: str | None = None, base: Path | None = None) -> Path | None:
    """Return the database file of a ``sqlite:///`` tracking URI.

    Thesis readers and export stages use this so they open the same store as
    train/evaluate, which honor ``MLFLOW_TRACKING_URI`` (#1949).

    Parameters
    ----------
    uri : str or None
        Tracking URI; defaults to ``DEFAULT_TRACKING_URI`` (``MLFLOW_TRACKING_URI``
        or ``sqlite:///mlflow.db``).
    base : Path or None
        Directory a relative database path is anchored at; defaults to the
        repo root, so the result does not depend on the cwd.

    Returns
    -------
    Path or None
        The absolute database path, or None when the URI is not a sqlite store.
    """
    uri = DEFAULT_TRACKING_URI if uri is None else uri
    if not uri.startswith(_SQLITE_PREFIX):
        return None
    anchor = REPO_ROOT if base is None else base
    return Path(absolute_tracking_uri(uri, anchor)[len(_SQLITE_PREFIX) :])


def _derive_experiment_name(path: Path) -> str:
    """Derive a unique experiment name from a config file or scenario path.

    Walks up to the 'scenarios/' segment so that, e.g.
    ``src/configs/scenarios/btc/td3_tradingenv/train.yaml`` becomes
    ``btc_td3_tradingenv``.

    The path is made absolute first, so a relative form (``.``, ``train.yaml``
    or ``../foo`` from inside a scenario directory) gets the same name as the
    path from the repo root (#1668).

    Raises:
        ValueError: If no name can be derived (e.g. the filesystem root).
    """
    # abspath, not resolve(): normalize "." and ".." without following
    # symlinks, which could move a scenario out of its "scenarios" tree.
    path = Path(os.path.abspath(path))
    name = _derive_experiment_name_from_parts(path)
    if not name:
        raise ValueError(f"Cannot derive an experiment name from path {str(path)!r}")
    return name


def _derive_experiment_name_from_parts(path: Path) -> str:
    """Name for an absolute ``path``; see :func:`_derive_experiment_name`."""
    parts = list(path.parts)
    is_yaml = path.suffix in (".yaml", ".yml")
    if "scenarios" not in parts:
        # Outside the repo tree: name the scenario directory, never the command
        # file, so train and evaluate of one scenario share a log_dir.
        if is_yaml:
            return path.parent.name if path.stem in _COMMAND_STEMS else path.stem
        return path.name
    # Last occurrence: a checkout may itself live under a "scenarios" directory.
    scenarios_idx = len(parts) - 1 - parts[::-1].index("scenarios")
    rel_parts = parts[scenarios_idx + 1 :]
    if rel_parts and is_yaml:
        if Path(rel_parts[-1]).stem in _COMMAND_STEMS:
            rel_parts = rel_parts[:-1]
        else:
            rel_parts[-1] = Path(rel_parts[-1]).stem
    # No with_suffix(): a directory such as "td3_fee_0.5bp" must keep its dot.
    return "_".join(rel_parts) if rel_parts else path.stem


def scenario_experiment_name(scenario: str) -> str:
    """Experiment name for a scenario given as a name or as a path.

    ``pooled/foo``, ``pooled/foo/train.yaml`` and
    ``src/configs/scenarios/pooled/foo/`` (or its ``train.yaml``) all map to
    ``pooled_foo``, the directory the thesis reads. An existing path outside
    the scenarios tree gets the name training gives it (its directory name).
    """
    path = Path(scenario)
    if "scenarios" in path.parts or path.is_absolute() or path.exists():
        return _derive_experiment_name(path)
    # Shorthand relative to the scenarios root: route it through the same
    # derivation so a trailing command file is dropped like at load (#1671).
    return _derive_experiment_name(Path("scenarios") / path)


def _apply_derived_defaults(config_dict: dict, derived_name: str) -> None:
    """Fill in experiment_name, env.name, and log_dir if not already set."""
    if "experiment_name" not in config_dict:
        config_dict["experiment_name"] = derived_name

    env_dict = config_dict.setdefault("env", {})
    if isinstance(env_dict, dict) and not env_dict.get("name"):
        env_dict["name"] = derived_name.upper()

    log_dict = config_dict.get("logging")
    if log_dict is None:
        config_dict["logging"] = {"log_dir": str(EXPERIMENT_OUTPUT_DIR / derived_name)}
    elif isinstance(log_dict, dict) and "log_dir" not in log_dict:
        log_dict["log_dir"] = str(EXPERIMENT_OUTPUT_DIR / derived_name)


# HFT-appropriate metric set: excludes CAGR and Calmar, which annualise
# intra-session tick returns and produce misleading values on sub-day horizons.
_HFT_DEFAULT_METRICS: list[MetricName] = [
    MetricName.TOTAL_RETURN,
    MetricName.ANNUALIZED_VOLATILITY,
    MetricName.SHARPE_RATIO,
    MetricName.SORTINO_RATIO,
    MetricName.OMEGA_RATIO,
    MetricName.MAX_DRAWDOWN,
    MetricName.AVERAGE_DRAWDOWN,
    MetricName.MAX_DRAWDOWN_DURATION,
    MetricName.RECOVERY_TIME_FROM_MAX_DRAWDOWN,
    MetricName.VAR_95,
    MetricName.CVAR_95,
    MetricName.DOWNSIDE_DEVIATION,
    MetricName.RETURN_SKEWNESS,
    MetricName.RETURN_KURTOSIS,
    MetricName.WIN_RATE,
    MetricName.LOSE_RATE,
    MetricName.PROFIT_FACTOR,
    MetricName.PAYOFF_RATIO,
    MetricName.EXPECTANCY_PER_PERIOD,
    MetricName.TURNOVER,
    MetricName.AVERAGE_HOLDING_PERIOD,
    MetricName.PCT_LONG,
    MetricName.PCT_SHORT,
    MetricName.BETA,
    MetricName.ALPHA,
    MetricName.INFORMATION_RATIO,
    MetricName.TRACKING_ERROR,
    # Trade counts and the sample-length flags are what readers need to
    # interpret the ratios above (e.g. why an annualized Sharpe is missing).
    MetricName.N_BARS,
    MetricName.SAMPLE_TOO_SHORT_TO_ANNUALIZE,
    MetricName.DOWNSIDE_BARS,
    MetricName.N_TRADES,
    MetricName.PCT_NEUTRAL,
]


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""

    data_path: str = "data/bitfinex2-BTCUSDT-1m.pkl"
    download_data: bool = True
    exchange_names: list[str] = field(default_factory=lambda: ["bitfinex2"])
    symbols: list[str] = field(default_factory=lambda: ["BTC/USDT"])
    timeframe: str = "1m"
    data_dir: str = "data"
    download_since: datetime.datetime = field(
        default_factory=lambda: (
            datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)
        )
    )
    train_size: int | None = 1000
    validation_size: int | None = None
    test_size: int | None = None
    feature_config: str | None = None  # Path to feature config YAML
    feature_groups: str | None = None  # Path to feature groups YAML
    # Multi-symbol pooled training: list of parquet paths processed independently
    # (per-symbol normalization) then concatenated. When set, data_path is ignored.
    data_paths: list[str] | None = None
    # Lazy loading: use LazyDataFrame instead of in-memory DataFrames
    # to reduce memory usage. Set prepared_data_dir to enable caching.
    lazy_load: bool = False
    prepared_data_dir: str | None = None  # Directory for cached prepared splits
    # Memmap streaming: save per-symbol numpy memmap files so the training
    # environment loads only one episode window at a time. Set this directory
    # to enable; StreamingTradingEnv is used automatically when files are found.
    memmap_dir: str | None = None
    # Feature transformation cache: stores per-symbol train/val/test parquets
    # keyed by a content hash. Acts as a per-symbol checkpoint — completed symbols
    # are skipped on restart. Set to None to disable.
    feature_cache_dir: str | None = ".cache/feature_transformation"
    # Per-day validation split: when set, each path in data_paths is used in
    # full as a training unit (no internal train/val split).  These paths supply
    # the validation (first half) and test (second half) data instead.
    # Expected convention: one val file per symbol, e.g. the last trading day.
    val_data_paths: list[str] | None = None
    # Optional per-file row cap for fast, representative pipeline runs.  The
    # cap is applied immediately after loading, before filtering/features.
    max_rows_per_file: int | None = None
    # Drop rows where none of the first N LOB levels changed. Set to e.g. 5 for
    # MBP-10 data when features only consume levels 0-4, eliminating deep-book-only
    # update events that carry no signal for the configured feature set.
    filter_lob_levels: int | None = None
    # Exempt trade prints from filter_lob_levels. Without it the filter drops most
    # of the tape, because a trade is often recorded before the book update it
    # causes (#850). Off by default: it changes the rows a policy is trained and
    # evaluated on, so existing checkpoints must keep the setting they were
    # trained with. Turn it on for new runs that use trade-flow features.
    filter_lob_keep_trades: bool = False
    # When True, feature_selection.yaml in the scenario dir overrides feature_columns.
    automated_selection: bool = False
    # Which symbol to use as the representative sample in streaming/memmap mode.
    # "first"   — always index 0 (deterministic, default)
    # "random"  — uniform random pick each run
    # "rotated" — cycles 0, 1, 2, … across runs (counter stored in memmap_dir)
    eval_symbol_selection: EvalSymbolSelection = EvalSymbolSelection.FIRST
    # Number of parallel worker processes for per-symbol feature engineering.
    # 0 = auto (min(n_symbols, cpu_count)), 1 = sequential (useful for debugging).
    n_workers: int = 0
    # Drop first N rows from the training split after feature engineering.
    # Running scalers (RunningMeanStd) produce valid-but-extreme values for the
    # first N ticks before their statistics converge; discarding those rows
    # prevents gradient spikes during early training episodes.
    warmup_rows: int = 300
    # Explicit opt-in for oracle/sanity-check features that use future market
    # information. Keep false for real experiments and thesis results.
    allow_oracle_features: bool = False


DEFAULT_INITIAL_PORTFOLIO_VALUE: float = 10000.0


@dataclass
class EnvConfig:
    """Trading environment configuration."""

    name: str = ""
    mode: str = (
        EnvMode.MFT
    )  # Feature regime mode: "mft" (medium-frequency) or "hft" (high-frequency)
    positions: list[int] = field(default_factory=lambda: list(TradePosition))
    trading_fees: float = 0.0  # 0.01% = 0.0001
    borrow_interest_rate: float = 0.0  # 0.0003% = 0.000003
    initial_portfolio_value: float = (
        DEFAULT_INITIAL_PORTFOLIO_VALUE  # Starting portfolio value for logging
    )
    # The default positions [-1, 0, 1] are three-way, which gym_anytrading
    # rejects in validate_actions, so the default config must not select it
    # (#1069). Every shipped train.yaml sets its backend explicitly.
    backend: str = EnvBackend.GYM_TRADING_DISCRETE  # Backend type: gym_trading_env.discrete, gym_trading_env.continuous, gym_anytrading.forex, gym_anytrading.stocks, tradingenv

    # TradingEnv-specific configuration (optional)
    price_column: str | None = (
        None  # Column to use as asset price (for tradingenv backend)
    )
    feature_columns: list[str] | None = (
        None  # Columns to use as features/observations (for tradingenv backend)
    )
    include_position_feature: bool = (
        False  # Append runtime feature_position from TradingEnv broker state
    )
    # gym_anytrading backends only. True feeds the engineered feature_* columns
    # (env.feature_columns, else every feature_* column) into the observation
    # window; False keeps the library's own (Close, diff(Close)) window. The
    # two give different observation shapes, so a checkpoint trained with one
    # cannot run under the other: configs of existing runs pin False (#981).
    anytrading_use_features: bool = True

    # Streaming episode length: rows per episode when StreamingTradingEnv is used.
    # Each reset() loads exactly this many rows from a random position in a random
    # per-symbol memmap file, so peak memory is episode_length × features × 4 bytes.
    streaming_episode_length: int = 10_000

    # Thresholds for ContinuousToDiscreteAction (gym_trading_env.continuous backend).
    # The actor's continuous output is bucketed into positions[0/1/2] based on these
    # two boundaries: output < lower → positions[0], lower..upper → positions[1],
    # output > upper → positions[2].
    continuous_action_thresholds: list[float] = field(
        default_factory=lambda: [-0.33, 0.33]
    )

    # Observation clipping: clip normalized features to [-obs_clip, obs_clip] before
    # passing to the network. Eliminates gradient spikes from session-open cold-start
    # periods where running normalization stats haven't converged yet.
    obs_clip: float | None = 5.0

    # Reward function configuration (all backends)
    reward_type: str = (
        RewardType.LOG_RETURN
    )  # Reward type: "log_return" or "differential_sharpe"
    reward_eta: float = 0.01  # Learning rate for DSR exponential moving averages (only used when reward_type="differential_sharpe")
    # Scale applied to the reward: final reward = raw_reward * reward_scale,
    # for every reward_type (e.g. 1000.0 amplifies DSR signals; 10000.0
    # amplifies raw tick-level log returns ~10000x). RewardRegistry inverts
    # this internally for "log_return" so the field's semantics stay
    # multiplicative regardless of tradingenv.LogReturn's own divide-by-scale
    # convention -- switching reward_type no longer silently flips what a
    # leftover reward_scale value does.
    reward_scale: float = 1.0

    # Terminal reward on bankruptcy. Corrected default is the floor of the
    # reward's own range times reward_scale (log(1e-12) for log_return, the DSR
    # clip for differential_sharpe), so ruin is never milder than a surviving
    # loss (#1469). True restores the old
    # fixed -1.0, which a single losing bp already matched once reward_scale
    # is ~1e4; shipped configs with reward_scale != 1 pin it to keep their
    # training dynamics.
    legacy_bankruptcy_reward: bool = False

    # gym_trading_env with a HOLD-less positions list (no 0): the corrected
    # default starts every episode flat, so the first entry pays the fee on
    # either side and the position features read 0 (#1534). True restores the
    # old start already holding positions[0] for free; shipped configs
    # with such a list pin it to keep their observations.
    legacy_initial_position: bool = False

    # Action penalty: subtracted from the reward at each step to discourage bang-bang (±1) behavior.
    # Off by default (lambda=0). Penalty types:
    #   "quadratic"        → lambda * action^2
    #   "absolute"         → lambda * abs(action)
    #   "change_quadratic" → lambda * (action_t - action_{t-1})^2  (models transaction costs)
    action_penalty_lambda: float = 0.0
    action_penalty_type: str = ActionPenaltyType.QUADRATIC

    # Execution price model: "mid" (default) fills at the mid-price column;
    # "bid_ask" fills buys at ask_px_00 and sells at bid_px_00 (spread cost).
    # Override the column names only if your data uses non-standard names.
    execution_price: str = "mid"
    bid_column: str = "bid_px_00"
    ask_column: str = "ask_px_00"

    # Latency simulation (streaming/memmap environments only).
    # Both default to 0 (disabled).  The two are additive: at each episode
    # reset the combined tick offset = obs_latency_ticks + exec_latency_ticks
    # is applied between the feature rows and the execution price rows.
    # Use obs_latency_ticks to model stale market-data feed latency and
    # exec_latency_ticks to model order-submission / fill delay.
    # For stochastic (distribution-based) latency inject LatencyModel instances
    # directly into StreamingTradingEnvXY instead of using these integer fields.
    obs_latency_ticks: int = 0
    exec_latency_ticks: int = 0
    obs_latency_us: float = 0.0
    exec_latency_us: float = 0.0
    # Minimum interval between decisions, in rows (1 = decide on every tick).
    # A round trip spanning several order-book events makes a per-tick decision
    # rate physically impossible; the position is held between decisions.
    action_every_n_steps: int = 1

    # Opt-in acknowledgement that a zero-fee / mid-price / zero-latency run on a
    # microstructure feature set is deliberate (e.g. a signal-ceiling ablation).
    # Silences the _check_frictionless_microstructure guardrail; see that check.
    allow_frictionless: bool = False


@dataclass
class NetworkConfig:
    """Neural network architecture configuration."""

    # Actor network
    actor_hidden_dims: list[int] = field(default_factory=lambda: [64, 32])

    # Value network
    value_hidden_dims: list[int] = field(default_factory=lambda: [64, 32, 16])

    # Recurrent policy (RecurrentPPO): number of GRU layers stacked on top of each other.
    # actor_hidden_dims[0] is used as the GRU hidden size.
    gru_num_layers: int = 1


@dataclass
class TD3Config:
    """TD3-specific hyperparameters."""

    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    exploration_noise_std: float = 0.2
    delay_actor: bool = True
    delay_qvalue: bool = True


@dataclass
class PPOConfig:
    """PPO-specific hyperparameters."""

    clip_epsilon: float = 0.2
    entropy_bonus: float = 0.01
    vf_coef: float = 0.5
    epochs: int = 4


@dataclass
class SACConfig:
    """SAC-specific hyperparameters."""

    alpha_lr: float = 3e-4
    initial_alpha: float = 0.2
    target_entropy: float | str | None = None  # null, 'auto' or a number


@dataclass
class LinearConfig:
    """Hyperparameters of the non-RL ridge-regression baseline (LINEAR)."""

    # L2 penalty of the closed-form ridge fit on standardised features.
    ridge_alpha: float = 1.0
    # Forward target: log return of the instrument over this many steps.
    horizon: int = 1


@dataclass
class TempEvalConfig:
    """Mid-training periodic evaluation configuration."""

    interval: int | None = None  # Run every N training steps (None = disabled)
    splits: list[SplitName] = field(
        default_factory=lambda: [SplitName.TRAIN, SplitName.VAL]
    )
    max_steps: int = 200000  # Cap rollout length for each periodic eval pass
    log_data: bool = False  # Log per-step rollout parquet artifact

    # Dense mode — shorten cadence when training metrics show sustained improvement
    dense_enabled: bool = False
    dense_min_evals: int = 4  # Evaluations before density adaptation activates; must be >= dense_window + 1 (the vote compares two windows)
    dense_window: int = 3  # Comparison window (evaluations per side)
    dense_improvement_threshold: float = (
        0.05  # Min relative improvement to enter dense mode
    )
    dense_interval: int | None = None  # Cadence in dense mode (None → interval // 2)


@dataclass
class TrainingConfig:
    """Training hyperparameters configuration."""

    # Algorithm selection
    algorithm: str = Algorithm.PPO  # "PPO", "DDPG", "TD3", or "SAC"

    # Optimization
    actor_lr: float = 1e-4
    value_lr: float = 1e-3
    value_weight_decay: float = 1e-2
    actor_weight_decay: float = 1e-4
    max_grad_norm: float = 1.0  # Gradient clipping threshold; set to 0 to disable

    # Training loop
    max_steps: int = 10_000
    max_train_seconds: int | None = (
        None  # wall-clock budget in seconds; None = unlimited
    )
    init_rand_steps: int = 5000
    frames_per_batch: int = 200
    optim_steps_per_batch: int = 50
    sample_size: int = 50
    checkpoint_interval: int = 0

    # Replay buffer
    buffer_size: int = 100_000
    save_buffer: bool = (
        False  # Save replay buffer in checkpoint (increases file size significantly)
    )

    # Soft target-network update rate — used by DDPG, TD3, SAC
    tau: float = 0.001

    # RL discount factor, threaded into TD3Loss/DDPGLoss/PPOLoss construction.
    gamma: float = 0.99

    # Algorithm-specific sub-configs
    td3: TD3Config = field(default_factory=TD3Config)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    linear: LinearConfig = field(default_factory=LinearConfig)

    # Pre-flight guardrail checks
    skip_guardrails: bool = False
    skip_guardrail_prompts: bool = (
        False  # suppress the y/N prompt; warnings still logged
    )

    # Live introspection: expose a read-only IPC socket (see trading_rl/ipc.py)
    # for `thesis-experiments ps` / `attach`. Each instance gets its own
    # randomly generated run_id (see IpcServer), so concurrent trainers in
    # one process don't collide; TrainerRuntimeHooks.teardown() stops the
    # socket deterministically at end of trial, keeping sequential
    # in-process trials clean too.
    ipc_enabled: bool = True

    # Loss function
    loss_function: LossFunction = LossFunction.L2

    # Evaluation cadence (training-loop concerns)
    eval_interval: int = 1000
    log_interval: int = 1000
    temp_eval: TempEvalConfig = field(default_factory=TempEvalConfig)

    max_plot_points: int | None = (
        50_000  # Cap the number of plotted points per series; None = plot all
    )
    show_allocation_ma: bool = (
        True  # Overlay moving-average line on Portfolio Allocation plot
    )
    allocation_ma_window: int = 500  # Rolling window size for the allocation MA

    # Runtime early stopping
    es_stale_policy_min_ratio: float = (
        0.0  # Min mean position-change ratio; 0 = disabled
    )
    es_stale_policy_window: int = 20  # Rolling window in completed episodes
    es_saturation_max_rate: float = 0.0  # Max mean extreme-position rate; 0 = disabled
    es_saturation_window: int = 20  # Rolling window in completed episodes


@dataclass
class EvaluationConfig:
    """Evaluation configuration shared by training and the evaluate CLI."""

    eval_steps: int = 500
    eval_fraction: float | None = (
        None  # Fraction of val data; overrides eval_steps when set
    )
    # Budget for the periodic in-training _evaluate() rollout. Deliberately a
    # fixed step count, never scaled by eval_fraction: eval_fraction sizes the
    # final evaluation (1.0 = "score the whole split"), and feeding that to the
    # mid-training pulse-check made it roll out the entire val split on every
    # firing -- 21x more env stepping on eval than on training (#515).
    periodic_eval_steps: int = 2000
    log_data: bool = (
        True  # Log per-step rollout parquet (action, returns) as an MLflow artifact
    )
    eval_plots: list[str] = field(
        default_factory=lambda: ["rewards", "positions", "portfolio_value"]
    )  # Which plots to generate: any subset of "rewards", "positions", "portfolio_value"
    per_symbol_eval: bool = False  # After pooled evaluation, run evaluate_split per symbol using val_data_paths with the pooled-fitted pipeline
    skip_final_eval: bool = False  # Skip the unconditional post-training evaluate_all_splits() pass (train, val, test); for exploratory/multi-trial runs (e.g. H4) that run their own separate `evaluate` step and don't need it duplicated on every `train` invocation

    def resolve_eval_steps(self, val_len: int) -> int:
        """Return the number of eval steps, honouring eval_fraction when set."""
        if self.eval_fraction is not None:
            return max(1, int(val_len * self.eval_fraction))
        return self.eval_steps


@dataclass
class LoggingConfig:
    """Logging configuration."""

    # Factories, not literals, so the module-level defaults are read at
    # instantiation (tests redirect them to a tmp dir).
    log_dir: str = field(default_factory=lambda: str(EXPERIMENT_OUTPUT_DIR))
    log_file: str = "trading_env_debug.log"
    log_level: str = "INFO"
    log_to_file: bool = False  # Write logs to log_dir/log_file (disabled by default)
    save_plots: bool = False  # Save training plots to disk in addition to MLflow
    log_oracle_alignment_plot: bool = (
        False  # Scatter plot of feature_future_close_vel vs next-step log return
    )
    debug_plots: bool = False  # Stamp build hash, date, size, and font in bottom-right corner of every evaluation plot
    log_data_overviews: bool = (
        False  # Log raw_data_overview and transformed_data_overview artifacts to MLflow
    )


@dataclass
class TrackingConfig:
    """MLflow tracking backend configuration."""

    tracking_uri: str = field(default_factory=lambda: DEFAULT_TRACKING_URI)


@dataclass
class ExplainabilityConfig:
    """Post-training explainability configuration."""

    enabled: bool = False
    n_steps: int = 500
    methods: list[ExplainabilityMethod] = field(
        default_factory=lambda: [
            ExplainabilityMethod.PERMUTATION,
            ExplainabilityMethod.INTEGRATED_GRADIENTS,
        ]
    )
    temp_explainability_interval: int | None = (
        None  # Run temporary explainability every N steps (None = disabled)
    )


@dataclass
class ProfilingConfig:
    """Wall-clock profiling of pipeline stages, printed as a table at experiment end.

    level 0: disabled
    level 1: coarse stages (runtime_build, training, evaluation per split)
    level 2: fine-grained stages within each coarse stage (data load, env build, rollout, plots, etc.)
    """

    level: int = 2


@dataclass
class BenchmarksConfig:
    """Which baseline strategies to compute returns for during evaluation.

    Use ``enabled`` to list the strategies by name.  Random-action baseline
    parameters (``n_random_trials``, ``random_seed``) remain separate because
    they control how the random baseline is computed, not just whether it runs.
    """

    enabled: list[BenchmarkName] = field(
        default_factory=lambda: [
            BenchmarkName.BUY_AND_HOLD,
            BenchmarkName.RANDOM_ACTIONS,
        ]
    )
    n_random_trials: int = 10
    random_seed: int | None = None

    @property
    def enabled_set(self) -> frozenset[BenchmarkName]:
        """Frozenset of enabled BenchmarkName values for fast membership tests."""
        return frozenset(self.enabled)

    @property
    def is_random(self) -> bool:
        """True when RANDOM_ACTIONS is in the enabled list."""
        return BenchmarkName.RANDOM_ACTIONS in self.enabled_set


@dataclass
class MetricsConfig:
    """Controls which financial metrics are included in evaluation reports.

    The default set omits annualised-return metrics (CAGR, Calmar) because
    this project evaluates HFT strategies on intra-session tick data where
    annualisation produces misleading values.  Set ``enabled`` to
    ``list(MetricName)`` if you need every MetricReport field.
    """

    enabled: list[MetricName] = field(
        default_factory=lambda: list(_HFT_DEFAULT_METRICS)
    )

    @property
    def enabled_set(self) -> frozenset[str]:
        """Return enabled metric names as a frozenset of strings for fast lookup."""
        return frozenset(self.enabled)


@dataclass
class StatisticalTestingConfig:
    """Statistical significance testing configuration for equity curves."""

    enabled: bool = False
    log_to_research_artifacts: bool = False
    research_artifact_subdir: str = "research_artifacts/statistical_tests"

    # Statistical tests to perform
    tests: list[StatisticalTest] = field(
        default_factory=lambda: [
            StatisticalTest.T_TEST,
            StatisticalTest.SHARPE_BOOTSTRAP,
            StatisticalTest.SORTINO_BOOTSTRAP,
            StatisticalTest.MANN_WHITNEY,
            StatisticalTest.PERMUTATION_TEST,
        ]
    )

    # Test parameters
    n_bootstrap_samples: int = 10000
    n_permutations: int = 10000
    confidence_level: float = 0.95
    # Seed of the bootstrap and permutation resampling, so that reported p-values
    # reproduce. None draws a fresh one on every run.
    random_seed: int | None = 42


# Largest seed np.random.seed accepts.
MAX_SEED = 2**32 - 1

# Level names setup_logging accepts (case-insensitive); TRACE and SUCCESS are
# loguru levels.
_LOG_LEVELS = ("TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL")


def _is_int(value: Any) -> bool:
    """Return True for an int that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """Return True for an int or float that is not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_latency_fits_windows(cfg: "ExperimentConfig", errors: list[str]) -> None:
    """Reject tick latencies that leave fewer than two rows in an env window.

    ``split_for_latency`` raises once the combined offset ``k`` reaches
    ``n - 1`` for an ``n``-row window, but only when the env is reset, i.e.
    after the dataset has been prepared (#1887). Only ``*_latency_ticks`` can
    be checked here: microsecond latencies resolve to rows per window.

    Parameters
    ----------
    cfg : ExperimentConfig
        Config to check.
    errors : list of str
        Validation errors; new messages are appended in place.
    """
    ticks = [getattr(cfg.env, f"{part}_latency_ticks", 0) for part in ("obs", "exec")]
    # Invalid values (null, negative, non-int) are reported by the caller.
    if not all(_is_int(t) and t >= 0 for t in ticks):
        return
    k = sum(ticks)
    if k == 0:
        return
    windows: list[tuple[str, Any]] = []
    if cfg.data.memmap_dir:
        windows.append(
            ("env.streaming_episode_length", cfg.env.streaming_episode_length)
        )
    temp_eval = cfg.training.temp_eval
    if temp_eval.interval:
        # The periodic eval env is built on max_steps + 1 rows.
        windows.append(("training.temp_eval.max_steps + 1", temp_eval.max_steps + 1))
    if _is_int(cfg.training.eval_interval) and cfg.training.eval_interval > 0:
        # Same +1 slice in pipeline/training.py for the trainer's eval env.
        windows.append(
            (
                "evaluation.periodic_eval_steps + 1",
                cfg.evaluation.periodic_eval_steps + 1,
            )
        )
    for name, n in windows:
        if _is_int(n) and k > n - 2:
            errors.append(
                f"env.obs_latency_ticks + env.exec_latency_ticks = {k} leaves fewer "
                f"than two rows of the {n}-row window ({name}); it must be <= {n - 2}"
            )


# Top-level scenario sections read by other tools, not by ExperimentConfig.
_NON_CONFIG_SECTIONS = frozenset({"data_generator"})


def _validate_experiment_config(
    cfg: "ExperimentConfig", *, check_run_length: bool = True
) -> None:
    """Collect all validation errors for an ExperimentConfig and raise on failure.

    ``check_run_length`` also compares run length with warmup and batch size.
    Loading a scenario skips that: a smoke run with a small step or row count is
    short on purpose, and the guardrails report the same problems for real runs.
    """
    errors: list[str] = []

    # Nothing moves trainers, models or the policy loader off the CPU, so any
    # other value would be accepted and silently ignored.
    if str(cfg.device).lower() != "cpu":
        errors.append(
            f"device={cfg.device!r} is not supported: training and evaluation "
            "always run on CPU"
        )

    # set_seed hands the seed to np.random.seed, which rejects anything
    # outside [0, 2**32 - 1]; catch it here rather than at run start (#1699).
    if cfg.seed is not None and not 0 <= cfg.seed <= MAX_SEED:
        errors.append(f"seed must be between 0 and 2**32 - 1, got {cfg.seed}")

    # An unknown value would silently fall back to symbol 0 for every seed.
    if str(cfg.data.eval_symbol_selection) not in {
        m.value for m in EvalSymbolSelection
    }:
        errors.append(
            f"data.eval_symbol_selection={cfg.data.eval_symbol_selection!r} is not "
            f"one of {sorted(m.value for m in EvalSymbolSelection)}"
        )

    # Unknown names in list-of-enum fields were dropped silently at run time.
    # MERGED is the label of the combined plot made when both methods run,
    # not a method the analysis loop computes; accepting it logged nothing
    # (#1729).
    for path, values, allowed in (
        ("training.temp_eval.splits", cfg.training.temp_eval.splits, SplitName),
        (
            "explainability.methods",
            cfg.explainability.methods,
            [m for m in ExplainabilityMethod if m != ExplainabilityMethod.MERGED],
        ),
        (
            "statistical_testing.tests",
            cfg.statistical_testing.tests,
            StatisticalTest,
        ),
    ):
        valid = {m.value for m in allowed}
        bad = [str(v) for v in values if str(v) not in valid]
        if bad:
            errors.append(f"{path} has unknown value(s) {bad}; allowed {sorted(valid)}")
    # A repeated split builds two eval contexts for it: every periodic eval runs
    # twice and the dense vote compares a step's eval with its own copy (#1922).
    eval_splits = [str(v) for v in cfg.training.temp_eval.splits]
    dup_splits = sorted({v for v in eval_splits if eval_splits.count(v) > 1})
    if dup_splits:
        errors.append(
            f"training.temp_eval.splits has duplicate value(s) {dup_splits}; "
            "list each split once"
        )
    # 0 would leave no LOB columns to compare and drop every row but the first
    # (#1512); null is the way to turn the filter off.
    if cfg.data.filter_lob_levels is not None and cfg.data.filter_lob_levels < 1:
        errors.append(
            f"data.filter_lob_levels={cfg.data.filter_lob_levels!r} must be null "
            "(filter off) or >= 1"
        )
    # A negative cap would slice off the last rows of every per-day file (#1513).
    if cfg.data.max_rows_per_file is not None and cfg.data.max_rows_per_file <= 0:
        errors.append(
            f"data.max_rows_per_file={cfg.data.max_rows_per_file!r} must be null "
            "or greater than zero"
        )
    # Consumers disagree on a negative skip: training treats it as 0, per-symbol
    # evaluation keeps only the last |w| rows, and the cache expects
    # train_size + |w| rows (#1666).
    if cfg.data.warmup_rows is not None and cfg.data.warmup_rows < 0:
        errors.append(f"data.warmup_rows={cfg.data.warmup_rows!r} must be null or >= 0")
    # An out-of-range confidence_level (e.g. 95 for 0.95) makes every verdict
    # "not significant" and the bootstrap percentiles invalid (#1488).
    stat_cfg = cfg.statistical_testing
    if not 0 < stat_cfg.confidence_level < 1:
        errors.append(
            "statistical_testing.confidence_level="
            f"{stat_cfg.confidence_level!r} must be in (0, 1)"
        )
    # The bootstrap and permutation tests pass this to np.random.default_rng,
    # which rejects negative seeds; each test then failed on its own and the
    # run finished without them (#1811).
    if stat_cfg.random_seed is not None and not 0 <= stat_cfg.random_seed <= MAX_SEED:
        errors.append(
            f"statistical_testing.random_seed={stat_cfg.random_seed!r} must be "
            "null or in [0, 2**32 - 1]"
        )
    for name in ("n_bootstrap_samples", "n_permutations"):
        if int(getattr(stat_cfg, name)) < 1:
            errors.append(
                f"statistical_testing.{name}={getattr(stat_cfg, name)!r} must be >= 1"
            )
    # A 0-step rollout gives the attribution methods nothing to stack (#1674),
    # and permutation importance needs at least two rows to shuffle a feature
    # across; one row makes Captum report zero importance everywhere (#1687).
    # n_steps is only read when explainability is enabled.
    n_explain = cfg.explainability.n_steps
    if cfg.explainability.enabled and (
        isinstance(n_explain, bool) or not isinstance(n_explain, int) or n_explain < 2
    ):
        errors.append(f"explainability.n_steps={n_explain!r} must be an integer >= 2")
    # With no trials the enabled random_actions baseline dropped out of every
    # table and its significance test failed on an empty sample (#1670).
    if cfg.benchmarks.is_random and int(cfg.benchmarks.n_random_trials) < 1:
        errors.append(
            f"benchmarks.n_random_trials={cfg.benchmarks.n_random_trials!r} must "
            "be >= 1 when random_actions is enabled"
        )
    # np.random.default_rng rejects negative seeds, so a negative value would
    # only fail later inside the random baseline and drop its rows (#1676).
    if cfg.benchmarks.random_seed is not None and cfg.benchmarks.random_seed < 0:
        errors.append(
            f"benchmarks.random_seed={cfg.benchmarks.random_seed!r} must be null "
            "or >= 0"
        )
    allowed_plots = {"rewards", "positions", "portfolio_value"}
    bad_plots = [str(v) for v in cfg.evaluation.eval_plots if v not in allowed_plots]
    if bad_plots:
        errors.append(
            f"evaluation.eval_plots has unknown value(s) {bad_plots}; "
            f"allowed {sorted(allowed_plots)}"
        )

    temp_eval = cfg.training.temp_eval
    # A 0 window leaves the "earlier" slice empty, so no vote is ever cast and
    # dense mode never engages; a dense_interval below 1 runs a full evaluation
    # on every hook call once it does (#1667).
    if temp_eval.dense_enabled and temp_eval.dense_window < 1:
        errors.append(
            f"training.temp_eval.dense_window={temp_eval.dense_window!r} must be >= 1"
        )
    if (
        temp_eval.dense_enabled
        and temp_eval.dense_interval is not None
        and temp_eval.dense_interval < 1
    ):
        errors.append(
            f"training.temp_eval.dense_interval={temp_eval.dense_interval!r} must "
            "be >= 1 or null (half of interval)"
        )
    # The vote is relative_change > threshold: null raises TypeError mid-run,
    # NaN/inf never vote dense, and a negative value votes dense on a falling
    # signal (#1923).
    threshold = temp_eval.dense_improvement_threshold
    if temp_eval.dense_enabled and not (
        _is_number(threshold) and math.isfinite(threshold) and threshold >= 0
    ):
        errors.append(
            "training.temp_eval.dense_improvement_threshold="
            f"{threshold!r} must be a finite number >= 0 (a fraction, e.g. 0.05 "
            "for 5%)"
        )
    if (
        temp_eval.dense_enabled
        and temp_eval.dense_min_evals < temp_eval.dense_window + 1
    ):
        errors.append(
            f"training.temp_eval.dense_min_evals ({temp_eval.dense_min_evals}) must "
            f"be >= dense_window + 1 ({temp_eval.dense_window + 1}): the first vote "
            "needs an earlier window to compare against"
        )

    if str(cfg.env.execution_price) not in {m.value for m in ExecutionPrice}:
        errors.append(
            f"env.execution_price={cfg.env.execution_price!r} is not one of "
            f"{sorted(m.value for m in ExecutionPrice)}"
        )

    # TorchRL's distance_loss rejects an unknown name only at the first
    # optimization step, after the whole warm-up has been collected (#1673).
    if str(cfg.training.loss_function) not in {m.value for m in LossFunction}:
        errors.append(
            f"training.loss_function={cfg.training.loss_function!r} is not one of "
            f"{sorted(m.value for m in LossFunction)} (use smooth_l1 for Huber)"
        )

    # Training hyperparameters
    # The health monitor does arithmetic on these, so a YAML null passed
    # loading and the guardrails and then crashed training (#1746).
    for name, hint in (
        ("es_stale_policy_min_ratio", "use 0 to disable"),
        ("es_stale_policy_window", "omit it for the default of 20"),
        ("es_saturation_max_rate", "use 0 to disable"),
        ("es_saturation_window", "omit it for the default of 20"),
    ):
        if getattr(cfg.training, name, 0) is None:
            errors.append(f"training.{name} must not be null; {hint}")
    # The action wrapper silently swapped a null list for [-0.33, 0.33] and the
    # MLflow callback and evaluator call list()/tuple() on it, so a null only
    # failed after data preparation, quoting values the user never set (#1788).
    if cfg.env.continuous_action_thresholds is None:
        errors.append(
            "env.continuous_action_thresholds must not be null; give "
            "len(env.positions) - 1 increasing thresholds in (-1, 1)"
        )
    # These are compared or taken modulo at run time, so null or a typo passed
    # loading and only crashed after data preparation and warm-up (#1808).
    # Every trainer reads max_grad_norm <= 0 as "no clipping"; only 0 says so.
    grad_norm = cfg.training.max_grad_norm
    if not _is_number(grad_norm) or grad_norm < 0:
        errors.append(
            f"training.max_grad_norm={grad_norm!r} must be a number >= 0 "
            "(0 disables clipping)"
        )
    eval_interval = cfg.training.eval_interval
    if not _is_int(eval_interval) or eval_interval < 0:
        errors.append(
            f"training.eval_interval={eval_interval!r} must be an integer >= 0 "
            "(0 disables periodic evaluation)"
        )
    log_interval = cfg.training.log_interval
    if not _is_int(log_interval) or log_interval < 1:
        errors.append(f"training.log_interval={log_interval!r} must be an integer >= 1")
    # The allocation plot is drawn in the post-training evaluation, so a bad
    # window discarded a finished run's results (#1812).
    ma_window = cfg.training.allocation_ma_window
    if cfg.training.show_allocation_ma and (not _is_int(ma_window) or ma_window < 1):
        errors.append(
            f"training.allocation_ma_window={ma_window!r} must be an integer >= 1 "
            "(set training.show_allocation_ma: false to hide the line)"
        )
    profiling_level = cfg.profiling.level
    if not _is_int(profiling_level) or not 0 <= profiling_level <= 2:
        errors.append(f"profiling.level={profiling_level!r} must be 0 (off), 1 or 2")
    log_level = cfg.logging.log_level
    if not isinstance(log_level, str) or log_level.upper() not in _LOG_LEVELS:
        errors.append(
            f"logging.log_level={log_level!r} must be one of {list(_LOG_LEVELS)}"
        )
    if cfg.training.actor_lr <= 0:
        errors.append(f"training.actor_lr must be > 0, got {cfg.training.actor_lr}")
    if cfg.training.value_lr <= 0:
        errors.append(f"training.value_lr must be > 0, got {cfg.training.value_lr}")
    if cfg.training.max_steps <= 0:
        errors.append(f"training.max_steps must be > 0, got {cfg.training.max_steps}")
    if cfg.training.init_rand_steps < 0:
        errors.append(
            f"training.init_rand_steps must be >= 0, got {cfg.training.init_rand_steps}"
        )
    if (
        check_run_length
        and cfg.training.algorithm.upper()
        not in (
            Algorithm.RANDOM,
            Algorithm.LINEAR,
            Algorithm.PPO,
            Algorithm.RECURRENT_PPO,
        )
        and cfg.training.max_steps <= cfg.training.init_rand_steps
    ):
        errors.append(
            f"training.max_steps ({cfg.training.max_steps}) must be > "
            f"init_rand_steps ({cfg.training.init_rand_steps})"
        )
    if cfg.training.frames_per_batch <= 0:
        errors.append(
            f"training.frames_per_batch must be > 0, got {cfg.training.frames_per_batch}"
        )
    if cfg.training.buffer_size <= 0:
        errors.append(
            f"training.buffer_size must be > 0, got {cfg.training.buffer_size}"
        )
    if cfg.evaluation.eval_steps <= 0:
        errors.append(
            f"evaluation.eval_steps must be > 0, got {cfg.evaluation.eval_steps}"
        )
    if cfg.evaluation.periodic_eval_steps <= 0:
        errors.append(
            "evaluation.periodic_eval_steps must be > 0, got "
            f"{cfg.evaluation.periodic_eval_steps}"
        )
    if cfg.evaluation.eval_fraction is not None and not (
        0.0 < cfg.evaluation.eval_fraction <= 1.0
    ):
        errors.append(
            f"evaluation.eval_fraction must be in (0, 1], got {cfg.evaluation.eval_fraction}"
        )
    if cfg.training.checkpoint_interval < 0:
        errors.append(
            f"training.checkpoint_interval must be >= 0, got {cfg.training.checkpoint_interval}"
        )
    # null is "unlimited"; 0 or less stopped training after the first batch with
    # no optimizer step, while the experiment runner reads 0 as "no cap" (#1672).
    for name, value in (
        ("training.max_train_seconds", cfg.training.max_train_seconds),
        ("max_total_seconds", cfg.max_total_seconds),
    ):
        if value is not None and value <= 0:
            errors.append(f"{name}={value!r} must be > 0 or null (unlimited)")
    if (
        cfg.max_total_seconds is not None
        and cfg.training.max_train_seconds is not None
        and cfg.max_total_seconds < cfg.training.max_train_seconds
    ):
        errors.append(
            f"max_total_seconds ({cfg.max_total_seconds}) must be >= "
            f"training.max_train_seconds ({cfg.training.max_train_seconds}) — "
            "otherwise the sweep budget would expire before a single trial "
            "could ever complete"
        )

    # Algorithm-specific
    if cfg.training.algorithm.upper() in {Algorithm.PPO, Algorithm.RECURRENT_PPO}:
        if not (0 < cfg.training.ppo.clip_epsilon < 1):
            errors.append(
                f"training.ppo.clip_epsilon must be in (0, 1), got {cfg.training.ppo.clip_epsilon}"
            )
        if cfg.training.ppo.entropy_bonus < 0:
            errors.append(
                f"training.ppo.entropy_bonus must be >= 0, got {cfg.training.ppo.entropy_bonus}"
            )
        if cfg.training.ppo.epochs <= 0:
            errors.append(
                f"training.ppo.epochs must be > 0, got {cfg.training.ppo.epochs}"
            )
        if cfg.training.ppo.vf_coef <= 0:
            # TorchRL builds no critic term at 0, so the trainers' loss_critic
            # lookup raised KeyError; a negative value would maximize value error.
            errors.append(
                f"training.ppo.vf_coef must be > 0, got {cfg.training.ppo.vf_coef}"
            )
    if cfg.training.algorithm.upper() == Algorithm.RECURRENT_PPO:
        # nn.GRU rejects it only after data preparation and env construction.
        if cfg.network.gru_num_layers < 1:
            errors.append(
                "network.gru_num_layers must be >= 1 for RECURRENT_PPO, got "
                f"{cfg.network.gru_num_layers}"
            )
    if not 0.0 <= cfg.training.gamma <= 1.0:
        errors.append(f"training.gamma must be in [0, 1], got {cfg.training.gamma}")
    if cfg.training.sample_size < 1:
        # 0 crashed PPO with ZeroDivisionError and made TD3 sample empty batches
        # whose losses were all NaN.
        errors.append(
            f"training.sample_size must be >= 1, got {cfg.training.sample_size}"
        )
    if cfg.training.algorithm.upper() in {Algorithm.DDPG, Algorithm.TD3, Algorithm.SAC}:
        if not (0 < cfg.training.tau <= 1):
            errors.append(f"training.tau must be in (0, 1], got {cfg.training.tau}")
        if cfg.training.optim_steps_per_batch < 1:
            # The off-policy loop iterates range(optim_steps_per_batch), so a
            # non-positive value silently trains nothing and the random actor
            # is evaluated as if trained.
            errors.append(
                "training.optim_steps_per_batch must be >= 1, got "
                f"{cfg.training.optim_steps_per_batch}"
            )

    if cfg.training.algorithm.upper() == Algorithm.TD3:
        # A negative clip makes clamp(min=c, max=-c) return the constant -c, so
        # target smoothing becomes a fixed offset instead of zero-mean noise.
        if cfg.training.td3.noise_clip < 0:
            errors.append(
                f"training.td3.noise_clip must be >= 0, got {cfg.training.td3.noise_clip}"
            )
        if cfg.training.td3.policy_noise < 0:
            errors.append(
                f"training.td3.policy_noise must be >= 0, got {cfg.training.td3.policy_noise}"
            )

    if cfg.training.algorithm.upper() in {Algorithm.TD3, Algorithm.DDPG}:
        # DDPG has no noise block of its own and reads the TD3 one, so a null
        # or negative value crashed it in AdditiveGaussianModule only after
        # data preparation (#1944).
        noise_std = cfg.training.td3.exploration_noise_std
        if not _is_number(noise_std) or noise_std < 0:
            errors.append(
                f"training.td3.exploration_noise_std={noise_std!r} must be a "
                "number >= 0"
            )

    if cfg.training.algorithm.upper() == Algorithm.SAC:
        if cfg.training.sac.initial_alpha <= 0:
            # SACLoss parameterizes alpha as log(alpha), so it must be positive.
            errors.append(
                f"training.sac.initial_alpha must be > 0, got {cfg.training.sac.initial_alpha}"
            )
        # SACLoss special-cases only the exact string "auto" and calls
        # torch.tensor on anything else at the first critic update, so a
        # string such as 'None' from an untyped override crashed after the
        # whole random warm-up (#1945).
        target_entropy = cfg.training.sac.target_entropy
        if not (
            target_entropy is None
            or target_entropy == "auto"
            or (_is_number(target_entropy) and math.isfinite(target_entropy))
        ):
            errors.append(
                f"training.sac.target_entropy={target_entropy!r} must be null, "
                "'auto' or a finite number"
            )

    if cfg.training.algorithm.upper() == Algorithm.LINEAR:
        # The baseline reads the instrument return from the tradingenv broker;
        # any other backend got through setup and data preparation and only
        # failed at the first call inside train() (#1748).
        if str(cfg.env.backend) != EnvBackend.TRADINGENV:
            errors.append(
                f"training.algorithm=LINEAR requires env.backend="
                f"{EnvBackend.TRADINGENV}, got {cfg.env.backend!r}"
            )
        if cfg.training.linear.ridge_alpha < 0:
            errors.append(
                "training.linear.ridge_alpha must be >= 0, got "
                f"{cfg.training.linear.ridge_alpha}"
            )
        if int(cfg.training.linear.horizon) < 1:
            errors.append(
                f"training.linear.horizon must be >= 1, got {cfg.training.linear.horizon}"
            )

    # Data
    # None means "use the whole file" in per-day scenarios.
    if cfg.data.train_size is not None and cfg.data.train_size <= 0:
        errors.append(f"data.train_size must be > 0, got {cfg.data.train_size}")
    if cfg.data.train_size is None and not cfg.data.val_data_paths:
        # Only the per-day builder reads a null train_size; the single-file and
        # pooled splits crashed with a TypeError deep in preparation (#1759).
        errors.append(
            "data.train_size is required unless data.val_data_paths "
            "(per-day mode) is set"
        )
    # A non-positive size always yields an empty split, yet a prepared-cache
    # hit sliced iloc[:-N] without the empty-split check (#1598).
    if cfg.data.validation_size is not None and cfg.data.validation_size <= 0:
        errors.append(
            f"data.validation_size must be > 0 when provided, got {cfg.data.validation_size}"
        )
    if cfg.data.test_size is not None and cfg.data.test_size <= 0:
        errors.append(
            f"data.test_size must be > 0 when provided, got {cfg.data.test_size}"
        )
    if cfg.data.val_data_paths and not cfg.data.data_paths:
        # Per-day mode is entered through data_paths only; with a single
        # data_path the val files were silently ignored (#1599).
        errors.append(
            "data.val_data_paths requires data.data_paths (per-day mode); "
            "list the training day files in data.data_paths"
        )
    if (
        check_run_length
        and cfg.data.train_size is not None
        and cfg.data.train_size < cfg.training.frames_per_batch
    ):
        errors.append(
            f"data.train_size ({cfg.data.train_size}) must be >= "
            f"frames_per_batch ({cfg.training.frames_per_batch})"
        )

    # Environment
    if cfg.env.trading_fees < 0:
        errors.append(f"env.trading_fees must be >= 0, got {cfg.env.trading_fees}")
    if cfg.env.borrow_interest_rate < 0:
        errors.append(
            f"env.borrow_interest_rate must be >= 0, got {cfg.env.borrow_interest_rate}"
        )
    if cfg.env.initial_portfolio_value <= 0:
        errors.append(
            f"env.initial_portfolio_value must be > 0, got {cfg.env.initial_portfolio_value}"
        )
    if not cfg.env.positions:
        errors.append("env.positions must not be empty")
    # The builder is the only consumer that rejects or resolves the value; a typo
    # failed only after data preparation and null trained a full run before
    # evaluation crashed on it (#1669).
    if str(cfg.env.backend) not in {m.value for m in EnvBackend}:
        errors.append(
            f"env.backend={cfg.env.backend!r} is not one of "
            f"{sorted(m.value for m in EnvBackend)}"
        )
    # 'shared' is a feature domain ("eligible in both modes"), not a run mode;
    # accepting it skipped every domain check and ran as MFT (#1636).
    if str(cfg.env.mode).lower() not in RUN_MODES:
        errors.append(
            f"env.mode must be one of {sorted(RUN_MODES)}, got '{cfg.env.mode}'"
        )
    else:
        # Data handling compares against EnvMode case-sensitively, so 'HFT'
        # would pass validation yet skip the HFT paths (#1429).
        cfg.env.mode = EnvMode(str(cfg.env.mode).lower())
    if cfg.training.td3.policy_delay < 1:
        # The trainer takes ``step % policy_delay`` (#1431).
        errors.append(
            f"training.td3.policy_delay must be >= 1, got {cfg.training.td3.policy_delay}"
        )
    if cfg.env.obs_clip is not None and cfg.env.obs_clip <= 0:
        # 0 zeroes every feature and a negative value turns them into a
        # constant; None is the way to disable clipping (#1430).
        errors.append(
            f"env.obs_clip must be > 0 or null to disable, got {cfg.env.obs_clip}"
        )
    if cfg.env.price_column is not None and (
        not isinstance(cfg.env.price_column, str) or not cfg.env.price_column.strip()
    ):
        errors.append("env.price_column must be a non-empty string when provided.")
    if cfg.env.reward_type not in set(RewardType):
        errors.append(
            f"env.reward_type must be one of {list(RewardType)}, got '{cfg.env.reward_type}'"
        )
    if (
        cfg.env.reward_type == RewardType.DIFFERENTIAL_SHARPE
        and not 0 < cfg.env.reward_eta < 1
    ):
        # eta > 1 gives the EMA a negative weight, so the variance goes negative;
        # eta == 1 leaves no memory, so the variance is always 0 and the reward
        # collapses to minus the sign of the previous return (#1537).
        errors.append(
            f"env.reward_eta must be in (0, 1) when using differential_sharpe, got {cfg.env.reward_eta}"
        )
    if cfg.env.streaming_episode_length < 2:
        # A gym_trading_env episode needs a reset row plus at least one step row;
        # smaller values die with an IndexError inside the first collected step (#1536).
        errors.append(
            "env.streaming_episode_length must be >= 2, "
            f"got {cfg.env.streaming_episode_length}"
        )
    if not (math.isfinite(cfg.env.reward_scale) and cfg.env.reward_scale > 0):
        # 0 zeroes the reward and a negative value makes the agent maximize loss.
        # inf/NaN pass a plain ``<= 0`` check, yet tradingenv divides by
        # 1/inf == 0 and every reward becomes NaN (#1869).
        errors.append(
            f"env.reward_scale must be a finite number > 0, got {cfg.env.reward_scale}"
        )
    # The env builder rejects these backend/reward pairs, but only after the
    # dataset has been prepared; fail here so `config check` catches them (#1871).
    backend = str(cfg.env.backend)
    reward_type = str(cfg.env.reward_type)
    if backend.startswith("gym_trading_env."):
        # An unknown reward_type is already reported above.
        if reward_type != RewardType.LOG_RETURN and reward_type in set(RewardType):
            errors.append(
                f"env.reward_type={reward_type!r} is not supported for gym_trading_env "
                f"backends (only {RewardType.LOG_RETURN.value!r} is). Use the "
                "tradingenv backend for differential_sharpe support."
            )
        elif cfg.env.reward_scale != 1.0:
            errors.append(
                "env.reward_scale is not supported for gym_trading_env backends "
                f"(got {cfg.env.reward_scale}; must be 1.0). Use the tradingenv "
                "backend to scale rewards."
            )
    elif (
        backend.startswith("gym_anytrading.")
        and reward_type == RewardType.LOG_RETURN
        and cfg.env.reward_scale != 1.0
    ):
        errors.append(
            "env.reward_scale is not supported with reward_type='log_return' on "
            f"gym_anytrading backends (got {cfg.env.reward_scale}; must be 1.0). "
            "Use the tradingenv backend to scale rewards."
        )
    if cfg.env.action_penalty_lambda < 0:
        errors.append(
            f"env.action_penalty_lambda must be >= 0, got {cfg.env.action_penalty_lambda}"
        )
    if cfg.env.action_penalty_type not in set(ActionPenaltyType):
        errors.append(
            f"env.action_penalty_type must be one of {[t.value for t in ActionPenaltyType]}, "
            f"got '{cfg.env.action_penalty_type}'"
        )

    # Network
    if not cfg.network.actor_hidden_dims:
        errors.append("network.actor_hidden_dims must not be empty")
    if not cfg.network.value_hidden_dims:
        errors.append("network.value_hidden_dims must not be empty")
    if any(dim <= 0 for dim in cfg.network.actor_hidden_dims):
        errors.append("network.actor_hidden_dims must contain only positive integers")
    if any(dim <= 0 for dim in cfg.network.value_hidden_dims):
        errors.append("network.value_hidden_dims must contain only positive integers")

    # A negative latency was read as "no latency", and a tick value silently
    # overrode a microsecond value set on the same component (#1503).
    for part in ("obs", "exec"):
        ticks = getattr(cfg.env, f"{part}_latency_ticks", 0)
        micros = getattr(cfg.env, f"{part}_latency_us", 0.0)
        # null worked in memory (read as 0) but crashed the streaming env with
        # a TypeError, so the same config behaved differently per path (#1623).
        if ticks is None:
            errors.append(f"env.{part}_latency_ticks must be an integer >= 0, not null")
            ticks = 0
        if micros is None:
            errors.append(f"env.{part}_latency_us must be a number >= 0, not null")
            micros = 0.0
        if ticks < 0:
            errors.append(f"env.{part}_latency_ticks={ticks!r} must be >= 0")
        # NaN fails every comparison, so ``micros < 0`` let it through and the
        # run silently had zero latency; inf crashed later in _us_to_ticks (#1889).
        if not (_is_number(micros) and math.isfinite(micros) and micros >= 0):
            errors.append(
                f"env.{part}_latency_us={micros!r} must be a finite number >= 0"
            )
            micros = 0.0
        if ticks > 0 and micros > 0:
            errors.append(
                f"env.{part}_latency_ticks and env.{part}_latency_us are both "
                "set; use one of them"
            )
    _check_latency_fits_windows(cfg, errors)

    # A repeated column crashed the tradingenv backend with an observation-space
    # error that did not name it, and fed it twice on gym_trading_env (#1955).
    feature_cols = getattr(cfg.env, "feature_columns", None) or []
    dups = sorted({c for c in feature_cols if feature_cols.count(c) > 1})
    if dups:
        errors.append(f"env.feature_columns contains duplicates: {dups}")

    # 0 or null ran unthrottled in memory but crashed the streaming env (#1623);
    # rejecting it also keeps a typo from silently meaning "every tick".
    every_n = getattr(cfg.env, "action_every_n_steps", 1)
    if isinstance(every_n, bool) or not isinstance(every_n, int) or every_n < 1:
        errors.append(f"env.action_every_n_steps={every_n!r} must be an integer >= 1")

    # Settings the trainers or periodic hooks reject (or silently misuse) only
    # after data preparation; caught here so a bad config costs nothing.
    # A non-positive cap runs empty eval rollouts (0) or slices the split from
    # the end and aborts training after three failed evals (< 0) (#1815).
    if temp_eval.interval and temp_eval.max_steps < 1:
        errors.append(
            f"training.temp_eval.max_steps={temp_eval.max_steps!r} must be >= 1 "
            "when training.temp_eval.interval is set"
        )
    # Adam rejects a negative top-level weight_decay only once the off-policy
    # trainer is built, and PPO's per-group value is never checked, so there it
    # inflates the weights instead of shrinking them (#1813).
    for name in ("actor_weight_decay", "value_weight_decay"):
        decay = getattr(cfg.training, name)
        if decay < 0:
            errors.append(f"training.{name} must be >= 0, got {decay}")
    # SAC always tunes alpha: a negative lr crashes Adam after data prep, and 0
    # freezes alpha while the run is reported as auto-tuned (#1814).
    if (
        cfg.training.algorithm.upper() == Algorithm.SAC
        and cfg.training.sac.alpha_lr <= 0
    ):
        errors.append(
            f"training.sac.alpha_lr must be > 0, got {cfg.training.sac.alpha_lr}"
        )
    # TD3Trainer refuses to build without a target network; checking here keeps
    # the error ahead of data preparation (#1818). The trainer check stays.
    if cfg.training.algorithm.upper() == Algorithm.TD3 and not (
        cfg.training.td3.delay_actor or cfg.training.td3.delay_qvalue
    ):
        errors.append(
            "training.td3.delay_actor and training.td3.delay_qvalue cannot both "
            "be false: TD3 needs at least one target network"
        )
    # Same rule as reject_throttled_env in the PPO trainers, which only runs
    # after data preparation (#1819); that check stays as a backstop.
    if (
        cfg.training.algorithm.upper() in {Algorithm.PPO, Algorithm.RECURRENT_PPO}
        and isinstance(every_n, int)
        and not isinstance(every_n, bool)
        and every_n > 1
    ):
        errors.append(
            f"env.action_every_n_steps={every_n} is not supported by PPO trainers: "
            "held actions keep the log-prob of the proposed action. Use 1, or an "
            "off-policy algorithm (TD3, DDPG, SAC)."
        )

    # Algorithm enum
    if cfg.training.algorithm.upper() not in set(Algorithm):
        errors.append(
            f"training.algorithm must be one of {list(Algorithm)}, got '{cfg.training.algorithm}'"
        )

    if errors:
        raise ValueError(
            "Configuration validation failed:\n  - " + "\n  - ".join(errors)
        )


# Pre-existing scenario-YAML keys that don't map to any dataclass field and
# have never been wired to any code path (confirmed via full-repo grep) --
# NOT typos, but genuinely dead config that predates unknown-key validation.
# Exempted here so turning that validation on doesn't retroactively break
# every scenario referencing them. Do not add new entries here without
# opening a matching issue -- this list should shrink, not grow.
_LEGACY_UNKNOWN_KEYS: dict[str, frozenset[str]] = {
    # data.data_config: the generator config path; read only by `data generate`
    # (#1915), never by training.
    "data": frozenset({"data_config"}),
    # logging.tensorboard_dir: removed (#1952); nothing ever wrote TensorBoard
    # logs. Effective configs saved before then carry the default "runs".
    "logging": frozenset({"tensorboard_dir"}),
}


def _apply_dict_to_dataclass(
    target,
    d: dict,
    *,
    path: str = "",
    ignore_keys: frozenset[str] = frozenset(),
) -> list[str]:
    """Apply matching keys from d to a dataclass instance via setattr.

    Recurses into nested dataclass fields when the value is a dict. Returns
    the dotted paths of any keys in ``d`` that did not match a field on
    ``target`` or a nested dataclass field, so callers can surface typo'd or
    unknown YAML keys instead of silently dropping them. ``ignore_keys``
    exempts legacy/migrated keys (e.g. ``price_columns``) that a caller
    handles separately before or after this call.
    """
    unknown: list[str] = []
    for key, value in d.items():
        dotted = f"{path}.{key}" if path else key
        if not hasattr(target, key):
            if key not in ignore_keys:
                unknown.append(dotted)
            continue
        existing = getattr(target, key)
        if value is None and is_dataclass(existing):
            # A header with no children (`td3:`) loads as None; keep the
            # defaults like the top-level case does (#1090).
            continue
        if isinstance(value, dict) and is_dataclass(existing):
            unknown.extend(_apply_dict_to_dataclass(existing, value, path=dotted))
        else:
            setattr(target, key, value)
    return unknown


def _int_annotation_kind(annotation: Any) -> str | None:
    """Classify an annotation as an integer scalar, an integer list, or neither.

    Returns ``"int"`` for ``int`` and ``int | None``, ``"list"`` for
    ``list[int]`` (optionally ``| None``), and ``None`` otherwise.
    """
    args = typing.get_args(annotation)
    if annotation is int:
        return "int"
    if typing.get_origin(annotation) is list:
        return "list" if args == (int,) else None
    if args and type(None) in args:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _int_annotation_kind(non_none[0])
    return None


def _coerce_int_fields(target: Any, path: str = "") -> list[str]:
    """Convert integral floats in int-typed dataclass fields to int, in place.

    YAML reads scientific notation such as ``2e2`` as a float, and range checks
    pass floats, so a float only failed where it reached an indexer or a
    tensor shape, sometimes after the whole training run (#1809). Integral
    floats are converted; non-integral ones are reported.

    Args:
        target: Dataclass instance to walk; nested dataclasses are visited too.
        path: Dotted prefix used in error messages.

    Returns:
        One message per field holding a non-integral float.
    """
    errors: list[str] = []
    hints = typing.get_type_hints(type(target))

    def _convert(value: Any, dotted: str) -> Any:
        if isinstance(value, float):
            if value.is_integer():
                return int(value)
            errors.append(f"{dotted} must be an integer, got {value!r}")
        return value

    for f in dataclasses.fields(target):
        dotted = f"{path}.{f.name}" if path else f.name
        value = getattr(target, f.name)
        if is_dataclass(value):
            errors.extend(_coerce_int_fields(value, dotted))
            continue
        kind = _int_annotation_kind(hints.get(f.name))
        if kind == "int":
            setattr(target, f.name, _convert(value, dotted))
        elif kind == "list" and isinstance(value, list):
            setattr(target, f.name, [_convert(v, dotted) for v in value])
    return errors


def _require_selection_file(selection_path: Path) -> None:
    """Raise when automated selection is on but its selection file is missing.

    Falling back to the unselected columns trained on observation.yaml while
    the run config still claimed automated selection (#1810).

    Raises:
        FileNotFoundError: If ``selection_path`` does not exist.
    """
    if not selection_path.exists():
        raise FileNotFoundError(
            f"data.automated_selection is set but {selection_path} does not "
            "exist; save the selected env.feature_columns there or set "
            "data.automated_selection to false"
        )


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)
    benchmarks: BenchmarksConfig = field(default_factory=BenchmarksConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    statistical_testing: StatisticalTestingConfig = field(
        default_factory=StatisticalTestingConfig
    )
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)

    # Reproducibility
    seed: int | None = None
    device: str = "cpu"  # only "cpu" is supported; validation rejects others

    # Experiment metadata
    experiment_name: str = "ddpg_trading"

    # Wall-clock budget in seconds for a multi-trial sweep (train --trials N).
    # Checked between trials; None = unlimited. Per-trial budget is
    # training.max_train_seconds instead.
    max_total_seconds: int | None = None

    # Per-check guardrail suppression (e.g. ["check_td3_policy_delay_too_small"])
    # Use training.skip_guardrails=true to disable all checks at once.
    disabled_guardrails: list[str] = field(default_factory=list)

    def __post_init__(self):
        """Validate configuration after initialization."""
        _validate_experiment_config(self)

    @classmethod
    def from_yaml(
        cls, yaml_path: str | Path, overrides: list[str] | None = None
    ) -> "ExperimentConfig":
        """Load configuration from YAML file.

        Args:
            yaml_path: Path to YAML configuration file
            overrides: Optional OmegaConf dotlist overrides

        Returns:
            ExperimentConfig instance loaded from YAML
        """
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")

        overrides = overrides or []
        if OmegaConf is not None:
            cfg = OmegaConf.load(str(yaml_path))
            if overrides:
                cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
            config_dict = OmegaConf.to_container(cfg, resolve=True)
        else:
            if overrides:
                raise ImportError(
                    "OmegaConf is required for config overrides. "
                    "Install it or remove overrides."
                )
            with open(yaml_path) as f:
                config_dict = yaml.safe_load(f)

        config_dict = config_dict or {}
        if not isinstance(config_dict, dict):
            raise ValueError(
                f"Expected top-level config mapping in {yaml_path}, got {type(config_dict).__name__}"
            )

        # Build a unique name that includes the group subfolder when present.
        # e.g. src/configs/scenarios/sine_wave/ppo_no_trend.yaml -> sine_wave_ppo_no_trend
        # e.g. src/configs/scenarios/btc/td3_tradingenv/train.yaml -> btc_td3_tradingenv
        # The selection file lives in a scenario directory, which a single
        # file has none of; the flag would be logged but never applied (#1810).
        if (config_dict.get("data") or {}).get("automated_selection"):
            raise ValueError(
                f"data.automated_selection is set in {yaml_path}, but it only "
                "applies to scenario directories (feature_selection.yaml); load "
                "the scenario directory or set it to false"
            )

        derived_name = _derive_experiment_name(yaml_path)
        _apply_derived_defaults(config_dict, derived_name)
        config = cls.from_dict(config_dict)
        # A plain attribute, not a field: it is provenance, not configuration,
        # and must not enter to_dict(). MLflow logs this exact file (#1953).
        config.source_path = yaml_path.resolve()
        return config

    @classmethod
    def from_scenario(
        cls,
        scenario_dir: str | Path,
        command: str = "train",
        overrides: list[str] | None = None,
    ) -> "ExperimentConfig":
        """Load config by merging scenario component files.

        Merge order (later wins):
          1. observation.yaml        — feature pipeline + feature_columns
          2. train.yaml             — base params (always included, even for evaluate)
          3. {command}.yaml         — command-specific overrides (skipped for "train")
          4. feature_selection.yaml — IC-selected columns (only when
                                      data.automated_selection is True)
          5. CLI overrides

        Args:
            scenario_dir: Path to the scenario directory.
            command: Which command file to load ("train" or "evaluate").
            overrides: Optional OmegaConf dotlist overrides.
        """
        scenario_dir = Path(scenario_dir)
        if not scenario_dir.is_dir():
            raise NotADirectoryError(f"Scenario directory not found: {scenario_dir}")

        features_path = scenario_dir / "observation.yaml"
        train_path = scenario_dir / "train.yaml"
        command_path = scenario_dir / f"{command}.yaml"
        selection_path = scenario_dir / "feature_selection.yaml"

        if not train_path.exists():
            raise FileNotFoundError(
                f"train.yaml not found in scenario directory: {scenario_dir}"
            )

        overrides = overrides or []

        if OmegaConf is not None:
            layers = []
            if features_path.exists():
                layers.append(OmegaConf.load(str(features_path)))
            layers.append(OmegaConf.load(str(train_path)))
            # For evaluate, merge evaluate.yaml on top of train.yaml
            if command != "train" and command_path.exists():
                layers.append(OmegaConf.load(str(command_path)))
            cfg = OmegaConf.merge(*layers) if len(layers) > 1 else layers[0]

            # Read the flag after the overrides, so
            # --config-override data.automated_selection=... takes effect; then
            # re-apply them so an explicit env.feature_columns still wins.
            override_cfg = OmegaConf.from_dotlist(overrides) if overrides else None
            flag_cfg = OmegaConf.merge(cfg, override_cfg) if overrides else cfg
            automated = bool(
                OmegaConf.select(flag_cfg, "data.automated_selection", default=False)
            )
            if automated:
                _require_selection_file(selection_path)
                cfg = OmegaConf.merge(cfg, OmegaConf.load(str(selection_path)))

            if overrides:
                cfg = OmegaConf.merge(cfg, override_cfg)
            config_dict = OmegaConf.to_container(cfg, resolve=True)
        else:
            if overrides:
                raise ImportError("OmegaConf is required for config overrides.")

            def _merge(base: dict, override: dict) -> dict:
                out = dict(base)
                for k, v in override.items():
                    if k in out and isinstance(out[k], dict) and isinstance(v, dict):
                        out[k] = _merge(out[k], v)
                    else:
                        out[k] = v
                return out

            paths_to_load = [features_path, train_path]
            if command != "train" and command_path.exists():
                paths_to_load.append(command_path)

            config_dict: dict = {}
            for path in paths_to_load:
                if path.exists():
                    with open(path) as f:
                        config_dict = _merge(config_dict, yaml.safe_load(f) or {})

            if config_dict.get("data", {}).get("automated_selection"):
                _require_selection_file(selection_path)
                with open(selection_path) as f:
                    config_dict = _merge(config_dict, yaml.safe_load(f) or {})

        config_dict = config_dict or {}

        # Derive experiment name from scenario directory (same logic as from_yaml)
        derived_name = _derive_experiment_name(scenario_dir)
        _apply_derived_defaults(config_dict, derived_name)
        config = cls.from_dict(config_dict)
        config.source_path = train_path.resolve()  # see from_yaml (#1953)
        return config

    @classmethod
    def load(
        cls,
        path: str | Path,
        command: str = "train",
        overrides: list[str] | None = None,
    ) -> "ExperimentConfig":
        """Load configuration from a file or scenario directory.

        Dispatches to :meth:`from_scenario` when *path* is a directory and to
        :meth:`from_yaml` when it is a file, so callers never need to branch on
        the path type themselves.

        Args:
            path: Path to a YAML file **or** a scenario directory.
            command: Command-specific overlay to load from the directory
                (e.g. ``"evaluate"`` merges ``evaluate.yaml`` on top of
                ``train.yaml``). A ``train.yaml``/``evaluate.yaml`` path inside
                a scenario directory loads that directory; ``evaluate.yaml``
                implies ``command="evaluate"``. Ignored for other files.
            overrides: Optional OmegaConf dotlist overrides applied last.
        """
        path = Path(path)
        if path.is_dir():
            return cls.from_scenario(path, command=command, overrides=overrides)
        # A command file inside a scenario directory loads like the directory.
        # Read alone it lost observation.yaml (and train.yaml, for evaluate.yaml)
        # while keeping the same derived experiment name and log_dir.
        if path.stem in _COMMAND_STEMS and (path.parent / "train.yaml").is_file():
            file_command = (command or "train") if path.stem == "train" else path.stem
            return cls.from_scenario(
                path.parent, command=file_command, overrides=overrides
            )
        return cls.from_yaml(path, overrides=overrides)

    @classmethod
    def from_dict(cls, config_dict: dict) -> "ExperimentConfig":
        """Create config from dictionary.

        Args:
            config_dict: Dictionary with configuration values

        Returns:
            ExperimentConfig instance
        """
        if "environment" in config_dict:
            # The alias is gone; ignoring the section would silently train with
            # default fees, reward and backend (#1327).
            raise ValueError("Top-level 'environment:' was renamed to 'env:'")
        config = cls()
        unknown_keys: list[str] = []

        # YAML turns a header with no children (`benchmarks:`) into None; treat
        # it as an empty section (defaults) instead of crashing without context.
        _sections = {
            "data", "env", "network", "training", "evaluation", "logging",
            "tracking", "explainability", "statistical_testing", "profiling",
            "benchmarks", "metrics",
        }  # fmt: skip
        config_dict = {
            k: ({} if v is None and k in _sections else v)
            for k, v in config_dict.items()
        }

        if "experiment_name" in config_dict:
            config.experiment_name = config_dict["experiment_name"]
        if "seed" in config_dict and config_dict["seed"] is not None:
            config.seed = config_dict["seed"]
        if "device" in config_dict:
            config.device = config_dict["device"]
        if "disabled_guardrails" in config_dict:
            disabled = config_dict["disabled_guardrails"]
            # A dotlist override such as disabled_guardrails=check_x arrives as a
            # plain string; list() would split it into single characters.
            config.disabled_guardrails = (
                [disabled] if isinstance(disabled, str) else list(disabled or [])
            )
        if "max_total_seconds" in config_dict:
            config.max_total_seconds = config_dict["max_total_seconds"]

        # Data config — needs datetime coercion for download_since
        if "data" in config_dict:
            data_dict = dict(config_dict["data"])
            if "download_since" in data_dict and isinstance(
                data_dict["download_since"], str
            ):
                data_dict["download_since"] = datetime.datetime.fromisoformat(
                    data_dict["download_since"].replace("Z", "+00:00")
                )
            unknown_keys.extend(
                _apply_dict_to_dataclass(
                    config.data,
                    data_dict,
                    path="data",
                    ignore_keys=_LEGACY_UNKNOWN_KEYS.get("data", frozenset()),
                )
            )

        # Simple sub-configs — no special type conversions needed
        for attr_name, key in [
            ("env", "env"),
            ("network", "network"),
            ("training", "training"),
            ("evaluation", "evaluation"),
            ("logging", "logging"),
            ("tracking", "tracking"),
            ("explainability", "explainability"),
            ("statistical_testing", "statistical_testing"),
            ("profiling", "profiling"),
        ]:
            if key in config_dict:
                ignore = frozenset({"price_columns"}) if key == "env" else frozenset()
                ignore = ignore | _LEGACY_UNKNOWN_KEYS.get(key, frozenset())
                unknown_keys.extend(
                    _apply_dict_to_dataclass(
                        getattr(config, attr_name),
                        config_dict[key],
                        path=key,
                        ignore_keys=ignore,
                    )
                )

        # A non-default value expects TensorBoard logs that are never written.
        if (config_dict.get("logging") or {}).get("tensorboard_dir", "runs") != "runs":
            unknown_keys.append("logging.tensorboard_dir")

        # Legacy env key migration: price_columns (list) → price_column (str)
        if "env" in config_dict:
            env_dict = config_dict["env"]
            if "price_columns" in env_dict and not config.env.price_column:
                pc = env_dict["price_columns"]
                config.env.price_column = pc[0] if isinstance(pc, list) and pc else pc

        # Benchmarks — enabled list needs BenchmarkName enum conversion;
        # individual bool keys map to BenchmarkName values for backward compat.
        _BOOL_TO_BENCHMARK = {
            "buy_and_hold": BenchmarkName.BUY_AND_HOLD,
            "short_and_hold": BenchmarkName.SHORT_AND_HOLD,
            "twap": BenchmarkName.TWAP,
            "vwap": BenchmarkName.VWAP,
            "random": BenchmarkName.RANDOM_ACTIONS,
        }
        bench_dict = config_dict.get("benchmarks", {})
        # Legacy bool keys apply on top of an explicit `enabled` list too, so a
        # `--config-override benchmarks.twap=true` is not silently dropped.
        # An empty `enabled:` loads as None and means "keep the defaults".
        has_enabled = bench_dict.get("enabled") is not None
        if has_enabled:
            enabled_list = [BenchmarkName(v) for v in bench_dict["enabled"]]
        else:
            enabled_list = list(config.benchmarks.enabled)
        for old_key, bname in _BOOL_TO_BENCHMARK.items():
            if old_key in bench_dict:
                if bench_dict[old_key]:
                    if bname not in enabled_list:
                        enabled_list.append(bname)
                else:
                    enabled_list = [b for b in enabled_list if b != bname]
        if not has_enabled:
            enabled_list = sorted(
                set(enabled_list), key=lambda b: list(BenchmarkName).index(b)
            )
        config.benchmarks.enabled = enabled_list
        for key, value in bench_dict.items():
            if key in _BOOL_TO_BENCHMARK or key == "enabled":
                continue
            if key in {f.name for f in dataclasses.fields(config.benchmarks)}:
                setattr(config.benchmarks, key, value)
            else:
                unknown_keys.append(f"benchmarks.{key}")

        # Metrics — enabled list needs MetricName enum conversion
        if "metrics" in config_dict:
            metrics_dict = config_dict["metrics"]
            if metrics_dict.get("enabled") is not None:
                config.metrics.enabled = [
                    MetricName(v) for v in metrics_dict["enabled"]
                ]
            unknown_keys.extend(
                f"metrics.{key}" for key in metrics_dict if key != "enabled"
            )

        known = {f.name for f in dataclasses.fields(cls)} | _NON_CONFIG_SECTIONS
        unknown_keys.extend(str(key) for key in config_dict if key not in known)

        if unknown_keys:
            raise ValueError(
                "Unknown configuration key(s) in scenario YAML (check for "
                "typos against the ExperimentConfig dataclass fields): "
                + ", ".join(sorted(unknown_keys))
            )

        int_errors = _coerce_int_fields(config)
        if int_errors:
            raise ValueError(
                "Configuration validation failed:\n  - " + "\n  - ".join(int_errors)
            )

        # __post_init__ only saw the defaults; check the values just applied.
        _validate_experiment_config(config, check_run_length=False)
        return config

    def to_yaml(self, yaml_path: str | Path) -> None:
        """Save configuration to YAML file.

        Args:
            yaml_path: Path where to save the YAML file
        """
        yaml_path = Path(yaml_path)
        yaml_path.parent.mkdir(parents=True, exist_ok=True)

        config_dict = self.to_dict()

        with open(yaml_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    def to_dict(self) -> dict:
        """Convert configuration to dictionary.

        Includes every field from every sub-config dataclass so that
        ``ExperimentConfig.from_dict(config.to_dict())`` round-trips without
        data loss.  Sub-configs are serialised under their canonical field
        names (e.g. ``"env"``); the legacy ``"environment"`` key is rejected.

        Returns:
            Dictionary representation of the config
        """
        import dataclasses as _dc
        import enum

        def _ser(obj):
            if _dc.is_dataclass(obj) and not isinstance(obj, type):
                return {f.name: _ser(getattr(obj, f.name)) for f in _dc.fields(obj)}
            if isinstance(obj, datetime.datetime):
                return obj.isoformat()
            if isinstance(obj, enum.Enum):
                return obj.value
            if isinstance(obj, list):
                return [_ser(v) for v in obj]
            if isinstance(obj, dict):
                return {k: _ser(v) for k, v in obj.items()}
            return obj

        d = _ser(self)
        # Preserve "env" key name — from_dict accepts it directly.
        return d


# ---------------------------------------------------------------------------
# Narrow parameter objects for dependency injection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoggingParams:
    """Logging configuration parameters extracted from ExperimentConfig."""

    log_level: str
    log_dir: str
    log_file: str
    log_to_file: bool

    @classmethod
    def from_config(cls, config: ExperimentConfig) -> "LoggingParams":
        return cls(
            log_level=config.logging.log_level,
            log_dir=config.logging.log_dir,
            log_file=config.logging.log_file,
            log_to_file=config.logging.log_to_file,
        )


@dataclass(frozen=True)
class MLflowCallbackParams:
    """Parameters for MLflowTrainingCallback construction."""

    tracking_uri: str | None
    total_episodes: int
    price_series: Any
    initial_portfolio_value: float
    reward_type: str
    reward_scale: float
    action_positions: list[int]
    # Episode stats map logged actions to the position the backend executed.
    action_backend: str | None = None
    action_thresholds: list[float] | None = None

    @classmethod
    def from_config(
        cls, config: ExperimentConfig, dataset: Any
    ) -> "MLflowCallbackParams":
        from trading_rl.data.loading import PreparedDataset

        episode_length = (
            config.env.streaming_episode_length
            if config.data.memmap_dir
            else config.data.train_size
        )
        # Per-day mode without a memmap leaves train_size null; fall back to
        # the prepared train length so the estimate (logging cadence only)
        # never crashes after expensive data prep.
        if not episode_length and hasattr(dataset, "train_df"):
            episode_length = len(dataset.train_df)
        estimated_episodes = max(1, config.training.max_steps // (episode_length or 1))
        price_series = (
            dataset.train_df[dataset.price_column]
            if isinstance(dataset, PreparedDataset)
            else None
        )
        return cls(
            tracking_uri=getattr(
                getattr(config, "tracking", None), "tracking_uri", None
            ),
            total_episodes=estimated_episodes,
            price_series=price_series,
            initial_portfolio_value=config.env.initial_portfolio_value,
            reward_type=config.env.reward_type,
            reward_scale=config.env.reward_scale,
            action_positions=config.env.positions,
            action_backend=config.env.backend,
            action_thresholds=list(config.env.continuous_action_thresholds),
        )


@dataclass(frozen=True)
class TrainerConstructionParams:
    """Parameters for trainer construction."""

    config: TrainingConfig
    n_obs: int
    n_act: int
    actor_hidden_dims: list[int]
    value_hidden_dims: list[int]
    eval_config: EvaluationConfig
    checkpoint_dir: str
    checkpoint_prefix: str

    @classmethod
    def from_config(
        cls, config: ExperimentConfig, n_obs: int, n_act: int, checkpoint_prefix: str
    ) -> "TrainerConstructionParams":
        return cls(
            config=config.training,
            n_obs=n_obs,
            n_act=n_act,
            actor_hidden_dims=config.network.actor_hidden_dims,
            value_hidden_dims=config.network.value_hidden_dims,
            eval_config=config.evaluation,
            checkpoint_dir=config.logging.log_dir,
            checkpoint_prefix=checkpoint_prefix,
        )


@dataclass(frozen=True)
class EvaluationRunParams:
    """Parameters for one BaseTrainer.evaluate() rollout-and-plot pass.

    Extracted so ``_run_evaluation`` (trainers/base.py) reads a narrow,
    testable contract instead of reaching into ExperimentConfig fields
    inline, mirroring TrainerConstructionParams/MLflowCallbackParams/
    LoggingParams above.
    """

    reward_type: str
    backend: str
    price_column: str
    max_plot_points: int | None
    show_allocation_ma: bool
    allocation_ma_window: int
    eval_plots: tuple[str, ...]
    benchmarks: frozenset[BenchmarkName]
    n_total_symbols: int | None
    env_name: str
    positions: list[int]
    mode: str
    trading_fees: float
    borrow_interest_rate: float
    initial_portfolio_value: float
    continuous_action_thresholds: tuple[float, ...] = (-0.33, 0.33)
    action_every_n_steps: int = 1
    obs_latency_ticks: int = 0
    exec_latency_ticks: int = 0
    obs_latency_us: float = 0.0
    exec_latency_us: float = 0.0

    @classmethod
    def from_config(cls, config: ExperimentConfig) -> "EvaluationRunParams":
        from trading_rl.data.preparation import symbol_from_path
        from trading_rl.evaluation.benchmarks import benchmarks_from_config

        price_column = config.env.price_column or "close"
        data_paths = getattr(config.data, "data_paths", None)
        return cls(
            reward_type=config.env.reward_type,
            backend=config.env.backend,
            price_column=price_column,
            max_plot_points=config.training.max_plot_points,
            show_allocation_ma=config.training.show_allocation_ma,
            allocation_ma_window=config.training.allocation_ma_window,
            eval_plots=tuple(config.evaluation.eval_plots),
            benchmarks=benchmarks_from_config(config.benchmarks),
            # Per-day scenarios list one file per (symbol, day); count symbols
            # by filename prefix, as build_final_metrics does, not files (#1895).
            n_total_symbols=(
                len({symbol_from_path(p) for p in data_paths}) if data_paths else None
            ),
            env_name=config.env.name,
            positions=config.env.positions,
            mode=config.env.mode,
            trading_fees=config.env.trading_fees,
            borrow_interest_rate=config.env.borrow_interest_rate,
            initial_portfolio_value=config.env.initial_portfolio_value,
            continuous_action_thresholds=tuple(
                getattr(config.env, "continuous_action_thresholds", (-0.33, 0.33))
            ),
            action_every_n_steps=getattr(config.env, "action_every_n_steps", 1),
            obs_latency_ticks=int(getattr(config.env, "obs_latency_ticks", 0) or 0),
            exec_latency_ticks=int(getattr(config.env, "exec_latency_ticks", 0) or 0),
            obs_latency_us=float(getattr(config.env, "obs_latency_us", 0.0) or 0.0),
            exec_latency_us=float(getattr(config.env, "exec_latency_us", 0.0) or 0.0),
        )
