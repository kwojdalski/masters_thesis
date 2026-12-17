"""Environment builder abstractions used by training scripts."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import gymnasium as gym
import pandas as pd
from torchrl.data import Composite, Unbounded
from torchrl.envs import GymWrapper, TransformedEnv
from torchrl.envs.transforms import InitTracker, StepCounter, TensorDictPrimer

from logger import get_logger
from trading_rl.config import DEFAULT_INITIAL_PORTFOLIO_VALUE, ExperimentConfig
from trading_rl.constants import Algorithm, EnvBackend, RewardType
from trading_rl.data_loading import MemmapPaths, load_memmap_paths, memmap_limits
from trading_rl.envs.latency import resolve_total_latency_ticks
from trading_rl.models import RECURRENT_STATE_KEY, recurrent_state_shape


def _feature_kwargs(feature_columns: list[str] | None) -> dict:
    return {"feature_columns": feature_columns} if feature_columns else {}


def _restrict_to_feature_columns(
    df: pd.DataFrame, feature_columns: list[str] | None
) -> pd.DataFrame:
    """Drop 'feature*' columns that env.feature_columns does not select.

    gym_trading_env builds its observation from every column whose name contains
    'feature' and has no notion of a selection, so an explicit subset was
    silently ignored while explainability still labelled inputs with it (#1407).
    Without a selection the frame is returned unchanged.

    Raises
    ------
    ValueError
        If a configured column is absent from *df*; a typo used to drop every
        feature and train on position features alone (#1466). This includes
        ``feature_position``: it is a runtime feature of the tradingenv backends
        only, and gym_trading_env observes its position through its own
        dynamic features (#1730).
    """
    if not feature_columns:
        return df
    if "feature_position" in feature_columns and "feature_position" not in df.columns:
        raise ValueError(
            "env.feature_columns lists 'feature_position', the runtime position "
            "feature of the tradingenv backends. gym_trading_env does not supply "
            "it (its dynamic features already carry the position); remove it "
            "from env.feature_columns."
        )
    missing = sorted(c for c in set(feature_columns) if c not in df.columns)
    if missing:
        raise ValueError(
            f"env.feature_columns missing from dataframe: {missing}. "
            f"Available: {[c for c in df.columns if 'feature' in str(c)]}"
        )
    keep = set(feature_columns)
    drop = [c for c in df.columns if "feature" in str(c) and c not in keep]
    return df.drop(columns=drop) if drop else df


def _clip_feature_columns(df: pd.DataFrame, obs_clip: float | None) -> pd.DataFrame:
    """Clip 'feature*' columns to [-obs_clip, obs_clip].

    gym_trading_env has no clipping hook, so env.obs_clip was silently ignored
    on its backends while tradingenv and anytrading honoured it (#1464).
    Without a clip value the frame is returned unchanged.
    """
    if obs_clip is None:
        return df
    cols = [c for c in df.columns if "feature" in str(c)]
    if not cols:
        return df
    df = df.copy()
    df[cols] = df[cols].clip(-obs_clip, obs_clip)
    return df


def _neutral_position(positions: list[float]) -> float:
    """Return the flat/neutral (HOLD == 0) entry of a positions list.

    ``positions`` defaults to ``[SHORT(-1), HOLD(0), LONG(1)]``, so indexing
    ``positions[0]`` yields SHORT — every episode would open short (#437).
    Falls back to the first configured position when there's no explicit
    HOLD entry, since gym_trading_env requires `initial_position` to be a
    member of `positions` — falling back to a bare 0 would violate that for
    a HOLD-less config like `[SHORT, LONG]`.
    """
    # No int() cast: truncating -0.5 to 0 returned a value that is not a member
    # of positions, which gym_trading_env rejects (#1065).
    return next((p for p in positions if p == 0), positions[0])


def _needs_flat_start(positions: list[float], legacy: bool = False) -> bool:
    """Whether the env must be forced flat because ``positions`` has no 0 (#1534).

    ``legacy`` keeps the old behavior of opening already holding
    ``positions[0]`` for free.
    """
    return not legacy and 0 not in positions


@dataclass(frozen=True)
class BackendBuilders:
    """Names of the builder methods that construct one backend's environments.

    ``in_memory`` takes ``(df, params, backend)`` and ``streaming`` takes
    ``(memmap_paths, episode_length, params)``. ``streaming`` is ``None`` for a
    backend that cannot read memmaps.
    """

    in_memory: str
    streaming: str | None = None


@dataclass(frozen=True)
class CommonEnvParams:
    """Environment parameters shared by all backends."""

    env_name: str
    positions: list[int]
    trading_fees: float
    borrow_interest_rate: float
    reward_type: str
    reward_eta: float
    reward_scale: float
    seed: int | None = None
    backend: str | None = None


@dataclass(frozen=True)
class TradingEnvParams:
    """Parameters specific to TradingEnv (TradingEnvXY and StreamingTradingEnvXY)."""

    feature_columns: list[str] | None = None
    price_column: str = "close"
    initial_portfolio_value: float = DEFAULT_INITIAL_PORTFOLIO_VALUE
    include_position_feature: bool = False
    obs_clip: float | None = 5.0
    action_penalty_lambda: float = 0.0
    action_penalty_type: str = "quadratic"
    legacy_bankruptcy_reward: bool = False
    legacy_initial_position: bool = False
    execution_price: str = "mid"
    bid_column: str = "bid_px_00"
    ask_column: str = "ask_px_00"
    anytrading_use_features: bool = True


@dataclass(frozen=True)
class GymTradingEnvParams:
    """Parameters specific to gym_trading_env backends (discrete and continuous)."""

    continuous_action_thresholds: list[float] = field(
        default_factory=lambda: [-0.33, 0.33]
    )
    device: str = "cpu"


@dataclass(frozen=True)
class StreamingEnvParams:
    """Parameters specific to streaming (memmap) environments."""

    memmap_dir: str | None = None
    # Part of memmap_dir that belongs to this config; see memmap_limits().
    memmap_files: int | None = None
    memmap_rows: int | None = None
    streaming_episode_length: int = 10_000
    obs_latency_ticks: int = 0
    exec_latency_ticks: int = 0
    obs_latency_us: float = 0.0
    exec_latency_us: float = 0.0
    # Minimum interval between decisions, in rows. 1 = decide every tick.
    # A round trip spanning several events makes a per-tick decision rate
    # physically impossible; the position is held between decisions.
    action_every_n_steps: int = 1


@dataclass(frozen=True)
class EnvBuildParams:
    """Composite parameter object for environment construction.

    Composed of focused parameter objects by backend. Decouples the builder
    from ExperimentConfig while keeping related parameters grouped by their
    usage domain. Construct via ``EnvBuildParams.from_config(config)`` or
    supply fields directly in tests.
    """

    common: CommonEnvParams
    algorithm: str
    trading_env: TradingEnvParams = field(default_factory=TradingEnvParams)
    gym_trading: GymTradingEnvParams = field(default_factory=GymTradingEnvParams)
    streaming: StreamingEnvParams = field(default_factory=StreamingEnvParams)
    # (layers, width) of the hidden state the env carries for a recurrent policy.
    recurrent_state_shape: tuple[int, int] | None = None

    @classmethod
    def from_config(cls, config: ExperimentConfig) -> EnvBuildParams:
        """Extract environment build parameters from a full ExperimentConfig."""
        env = config.env
        common = CommonEnvParams(
            env_name=env.name,
            positions=env.positions,
            trading_fees=env.trading_fees,
            borrow_interest_rate=env.borrow_interest_rate,
            reward_type=getattr(env, "reward_type", RewardType.LOG_RETURN),
            reward_eta=getattr(env, "reward_eta", 0.01),
            reward_scale=getattr(env, "reward_scale", 1.0),
            seed=getattr(config, "seed", None),
            backend=getattr(env, "backend", None),
        )
        trading_env = TradingEnvParams(
            feature_columns=getattr(env, "feature_columns", None),
            price_column=getattr(env, "price_column", None) or "close",
            initial_portfolio_value=getattr(
                env, "initial_portfolio_value", DEFAULT_INITIAL_PORTFOLIO_VALUE
            ),
            include_position_feature=getattr(env, "include_position_feature", False),
            obs_clip=getattr(env, "obs_clip", 5.0),
            action_penalty_lambda=getattr(env, "action_penalty_lambda", 0.0),
            action_penalty_type=getattr(env, "action_penalty_type", "quadratic"),
            legacy_bankruptcy_reward=bool(
                getattr(env, "legacy_bankruptcy_reward", False)
            ),
            legacy_initial_position=bool(
                getattr(env, "legacy_initial_position", False)
            ),
            execution_price=getattr(env, "execution_price", "mid"),
            bid_column=getattr(env, "bid_column", "bid_px_00"),
            ask_column=getattr(env, "ask_column", "ask_px_00"),
            anytrading_use_features=getattr(env, "anytrading_use_features", True),
        )
        gym_trading = GymTradingEnvParams(
            continuous_action_thresholds=getattr(
                env, "continuous_action_thresholds", [-0.33, 0.33]
            ),
            device=getattr(config.training, "device", "cpu"),
        )
        memmap_files, memmap_rows = memmap_limits(getattr(config, "data", None))
        streaming = StreamingEnvParams(
            memmap_dir=getattr(getattr(config, "data", None), "memmap_dir", None),
            memmap_files=memmap_files,
            memmap_rows=memmap_rows,
            streaming_episode_length=getattr(env, "streaming_episode_length", 10_000),
            # Coerced as the in-memory path does (resolve_total_latency_ticks,
            # TradingEnvXYFactory.make), so both builders see the same numbers
            # for configs that bypass validation (#1623).
            obs_latency_ticks=int(getattr(env, "obs_latency_ticks", 0) or 0),
            exec_latency_ticks=int(getattr(env, "exec_latency_ticks", 0) or 0),
            obs_latency_us=float(getattr(env, "obs_latency_us", 0.0) or 0.0),
            exec_latency_us=float(getattr(env, "exec_latency_us", 0.0) or 0.0),
            action_every_n_steps=int(getattr(env, "action_every_n_steps", 1) or 1),
        )
        algorithm = str(getattr(config.training, "algorithm", Algorithm.PPO))
        state_shape = (
            recurrent_state_shape(
                config.network.actor_hidden_dims, config.network.gru_num_layers
            )
            if algorithm.upper() == Algorithm.RECURRENT_PPO
            else None
        )
        return cls(
            common=common,
            algorithm=getattr(config.training, "algorithm", Algorithm.PPO),
            trading_env=trading_env,
            gym_trading=gym_trading,
            streaming=streaming,
            recurrent_state_shape=state_shape,
        )


@dataclass(frozen=True)
class BackendResolutionPolicy:
    """Resolve environment backend defaults and algorithm backend constraints."""

    default_backend: str = EnvBackend.GYM_TRADING_DISCRETE
    algorithm_defaults: Mapping[str, str] = field(
        default_factory=lambda: {
            Algorithm.TD3: EnvBackend.GYM_TRADING_CONTINUOUS,
            Algorithm.DDPG: EnvBackend.GYM_TRADING_CONTINUOUS,
            Algorithm.SAC: EnvBackend.GYM_TRADING_CONTINUOUS,
            Algorithm.RECURRENT_PPO: EnvBackend.GYM_TRADING_CONTINUOUS,
            Algorithm.LINEAR: EnvBackend.TRADINGENV,
        }
    )
    allowed_backends: Mapping[str, frozenset[str]] = field(
        # These policies output a continuous action. A discrete backend would
        # truncate it to index 0 and execute the first position at every step.
        default_factory=lambda: {
            **dict.fromkeys(
                (Algorithm.TD3, Algorithm.DDPG, Algorithm.SAC, Algorithm.RECURRENT_PPO),
                frozenset({EnvBackend.GYM_TRADING_CONTINUOUS, EnvBackend.TRADINGENV}),
            ),
            # The ridge baseline reads its target from the tradingenv broker.
            Algorithm.LINEAR: frozenset({EnvBackend.TRADINGENV}),
        }
    )

    def resolve(self, params: EnvBuildParams) -> str:
        """Return the backend selected for params."""
        explicit_backend = (
            EnvBackend(params.common.backend) if params.common.backend else None
        )
        algorithm = str(params.algorithm).upper()
        allowed_backends = self.allowed_backends.get(algorithm)

        if explicit_backend is not None:
            if allowed_backends and explicit_backend not in allowed_backends:
                allowed = ", ".join(
                    sorted(str(backend) for backend in allowed_backends)
                )
                raise ValueError(
                    f"{params.algorithm} requires one of these backends: {allowed}; "
                    f"got '{explicit_backend}'."
                )
            return explicit_backend

        backend = self.algorithm_defaults.get(algorithm, self.default_backend)
        return EnvBackend(backend)


@dataclass
class BaseEnvironmentBuilder(ABC):
    """Base class for environment builders."""

    logger: Any = field(
        default_factory=lambda: get_logger(__name__), init=False, repr=False
    )

    @abstractmethod
    def create(
        self, df: pd.DataFrame, params: EnvBuildParams, *, use_memmap: bool = True
    ) -> TransformedEnv:
        """Create environment instance for given data and params."""


class AlgorithmicEnvironmentBuilder(BaseEnvironmentBuilder):
    """Backend-aware environment builder."""

    # Adding a backend means adding an entry and its build methods; the dispatch
    # in _create_non_streaming_env / _create_streaming_env does not change.
    _BACKENDS: ClassVar[MappingProxyType[str, BackendBuilders]] = MappingProxyType(
        {
            EnvBackend.TRADINGENV: BackendBuilders(
                "_create_tradingenv", "_create_streaming_tradingenv"
            ),
            EnvBackend.GYM_TRADING_DISCRETE: BackendBuilders(
                "_create_gym_trading_env", "_create_streaming_gym_trading_env"
            ),
            EnvBackend.GYM_TRADING_CONTINUOUS: BackendBuilders(
                "_create_gym_trading_env", "_create_streaming_gym_trading_env"
            ),
            EnvBackend.GYM_ANYTRADING_FOREX: BackendBuilders("_create_anytrading_env"),
            EnvBackend.GYM_ANYTRADING_STOCKS: BackendBuilders("_create_anytrading_env"),
        }
    )
    _ANYTRADING_ENV_IDS: ClassVar[MappingProxyType[str, str]] = MappingProxyType(
        {
            EnvBackend.GYM_ANYTRADING_FOREX: "forex-v0",
            EnvBackend.GYM_ANYTRADING_STOCKS: "stocks-v0",
        }
    )

    def __init__(
        self,
        default_backend: str = EnvBackend.GYM_TRADING_DISCRETE,
        backend_policy: BackendResolutionPolicy | None = None,
    ):
        super().__init__()
        self.default_backend = EnvBackend(default_backend)
        self.backend_policy = backend_policy or BackendResolutionPolicy(
            default_backend=self.default_backend
        )

    def _resolve_backend(self, params: EnvBuildParams) -> str:
        """Determine backend from explicit params and the configured policy."""
        explicit_backend = params.common.backend
        backend = self.backend_policy.resolve(params)
        self.logger.debug(
            "resolved backend={} explicit_backend={} algorithm={}",
            backend,
            explicit_backend,
            str(params.algorithm).upper(),
        )
        return backend

    def create(
        self,
        df: pd.DataFrame,
        params: EnvBuildParams,
        *,
        use_memmap: bool = True,
    ) -> TransformedEnv:
        """Create environment using resolved backend and provided params."""
        env = self._create_env(df, params, use_memmap=use_memmap)
        if params.recurrent_state_shape is not None:
            env.append_transform(InitTracker())
            env.append_transform(
                TensorDictPrimer(
                    Composite(
                        {RECURRENT_STATE_KEY: Unbounded(params.recurrent_state_shape)}
                    ),
                    default_value=0.0,
                )
            )
        return env

    def _create_env(
        self, df: pd.DataFrame, params: EnvBuildParams, *, use_memmap: bool
    ) -> TransformedEnv:
        memmap_paths = self._resolve_memmap_paths(params) if use_memmap else None
        if memmap_paths:
            env = self._create_streaming_env(memmap_paths, params)
            self.logger.info(
                "created StreamingTradingEnv n_symbols={} episode_length={}",
                len(memmap_paths),
                params.streaming.streaming_episode_length,
            )
            return env

        backend = self._resolve_backend(params)
        env = self._create_non_streaming_env(df, params, backend)
        self.logger.info(
            "created environment backend={} positions={} trading_fees={}",
            backend,
            params.common.positions,
            params.common.trading_fees,
        )
        return env

    def _resolve_history_reward_function(
        self, params: EnvBuildParams
    ) -> Callable[[Any], float]:
        """Resolve the ``(history) -> float`` reward callable for gym_trading_env backends.

        Single source of reward_type dispatch for this backend family, replacing
        two previously-duplicated hardcoded ``reward_function`` imports (one in the
        in-memory builder, one in the streaming builder) that
        silently ignored ``reward_type`` and always used log_return.

        Only log_return is supported here: differential_sharpe cannot reuse the
        ``StatefulRewardWrapper`` pattern used for gym_anytrading in
        ``_create_anytrading_env`` -- ``gym_trading_env.TradingEnv`` already
        invokes ``reward_function(history)`` internally once per step, so
        wrapping it again would call the stateful DSR object twice per step,
        double-updating its EMA state. Use the tradingenv backend for DSR.
        """
        reward_type = str(params.common.reward_type)
        if reward_type == RewardType.LOG_RETURN:
            if params.common.reward_scale != 1.0:
                raise ValueError(
                    "env.reward_scale is not supported for gym_trading_env backends. "
                    "Use the tradingenv backend to scale rewards."
                )
            from trading_rl.rewards import reward_function

            return reward_function
        raise ValueError(
            f"reward_type={reward_type!r} is not supported for gym_trading_env "
            f"backends (only {RewardType.LOG_RETURN!r} is). Use the tradingenv "
            "backend for differential_sharpe support."
        )

    def _resolve_memmap_paths(self, params: EnvBuildParams) -> list[MemmapPaths] | None:
        """Return per-symbol MemmapPaths if memmap_dir is configured and populated."""
        if not params.streaming.memmap_dir:
            return None
        p = Path(params.streaming.memmap_dir)
        if not p.exists():
            return None
        paths = load_memmap_paths(
            p, params.streaming.memmap_files, params.streaming.memmap_rows
        )
        return paths if paths else None

    def _create_non_streaming_env(
        self,
        df: pd.DataFrame,
        params: EnvBuildParams,
        backend: str,
    ) -> TransformedEnv:
        """Create a non-streaming (in-memory DataFrame) environment from params."""
        builders = self._BACKENDS.get(backend)
        if builders is None:
            raise ValueError(f"Unsupported backend: '{backend}'")
        return getattr(self, builders.in_memory)(df, params, backend)

    def _create_tradingenv(
        self,
        df: pd.DataFrame,
        params: EnvBuildParams,
        _backend: str,
    ) -> TransformedEnv:
        """Create an in-memory TradingEnvXY environment."""
        from trading_rl.envs.tradingenvxy_wrapper import (
            TradingEnvXYFactory,
            reject_borrow_interest,
        )

        reject_borrow_interest(params.common.borrow_interest_rate)
        factory = TradingEnvXYFactory()
        return factory.make(
            df=df,
            feature_columns=params.trading_env.feature_columns,
            price_column=params.trading_env.price_column,
            cash=params.trading_env.initial_portfolio_value,
            fee=params.common.trading_fees,
            reward_type=params.common.reward_type,
            reward_eta=params.common.reward_eta,
            reward_scale=params.common.reward_scale,
            include_position_feature=params.trading_env.include_position_feature,
            obs_clip=params.trading_env.obs_clip,
            action_penalty_lambda=params.trading_env.action_penalty_lambda,
            action_penalty_type=params.trading_env.action_penalty_type,
            legacy_bankruptcy_reward=params.trading_env.legacy_bankruptcy_reward,
            execution_price=params.trading_env.execution_price,
            bid_column=params.trading_env.bid_column,
            ask_column=params.trading_env.ask_column,
            # Latency lives on params.streaming but is not streaming-only:
            # the evaluation path is DataFrame-backed and must apply the
            # same information-to-fill shift, or every latency scenario is
            # silently scored at zero delay.
            latency_ticks=resolve_total_latency_ticks(
                params.streaming, df.index, warn_context="in-memory"
            ),
            action_every_n_steps=params.streaming.action_every_n_steps,
        )

    def _create_gym_trading_env(
        self,
        df: pd.DataFrame,
        params: EnvBuildParams,
        backend: str,
    ) -> TransformedEnv:
        """Create an in-memory gym_trading_env environment."""
        _reject_unsupported_execution_params(params, "gym_trading")
        from trading_rl.continuous_action_wrapper import ContinuousToDiscreteAction
        from trading_rl.envs.trading_envs import BankruptcyPenaltyWrapper

        continuous = backend == EnvBackend.GYM_TRADING_CONTINUOUS
        df = _restrict_to_feature_columns(df, params.trading_env.feature_columns)
        df = _clip_feature_columns(df, params.trading_env.obs_clip)
        base_env = gym.make(
            "TradingEnv",
            name=params.common.env_name,
            df=df,
            positions=params.common.positions,
            # Flat/neutral start (TradePosition.HOLD == 0); see streaming branch
            # note on why gym_trading_env's 'random' default is overridden.
            initial_position=_neutral_position(params.common.positions),
            trading_fees=params.common.trading_fees,
            borrow_interest_rate=params.common.borrow_interest_rate,
            reward_function=self._resolve_history_reward_function(params),
        )
        env = GymWrapper(
            BankruptcyPenaltyWrapper(
                base_env,
                flat_start=_needs_flat_start(
                    params.common.positions,
                    params.trading_env.legacy_initial_position,
                ),
            )
        )

        if continuous:
            env = TransformedEnv(
                env,
                ContinuousToDiscreteAction(
                    discrete_actions=params.common.positions,
                    thresholds=params.gym_trading.continuous_action_thresholds,
                    device=params.gym_trading.device,
                ),
            )

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*auto_unwrap_transformed_env.*")
            return TransformedEnv(env, StepCounter())

    def _create_anytrading_env(
        self,
        df: pd.DataFrame,
        params: EnvBuildParams,
        backend: str,
    ) -> TransformedEnv:
        """Create a gym-anytrading (forex-v0 / stocks-v0) environment from params."""
        _reject_unsupported_execution_params(params, "gym_anytrading")
        from trading_rl.envs.tradingenvxy_wrapper import reject_borrow_interest

        reject_borrow_interest(params.common.borrow_interest_rate, "gym_anytrading")
        from trading_rl.envs.trading_envs import (
            DiscreteActionWrapper,
            anytrading_frame,
            apply_anytrading_features,
        )

        rename_map = {
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        from trading_rl.rewards.dsr_wrapper import apply_anytrading_reward

        env_id = self._ANYTRADING_ENV_IDS[backend]
        base_env = gym.make(env_id, df=df, frame_bound=anytrading_frame(env_id, df))
        if params.trading_env.anytrading_use_features:
            feature_columns = apply_anytrading_features(
                base_env,
                df,
                params.trading_env.feature_columns,
                params.trading_env.obs_clip,
            )
        else:
            feature_columns = []
        if not feature_columns:
            # Legacy window: raw (Close, diff(Close)); say so rather than let
            # the run be read as feature-driven.
            ignored = [c for c in df.columns if str(c).startswith("feature_")]
            if ignored:
                self.logger.warning(
                    "{} ignores engineered feature columns {}: observations are "
                    "raw (Close, diff(Close)) windows. Set "
                    "env.anytrading_use_features=true to feed them.",
                    backend,
                    ignored,
                )
        base_env = apply_anytrading_reward(
            base_env,
            str(params.common.reward_type),
            eta=params.common.reward_eta,
            scale=params.common.reward_scale,
            trading_fees=params.common.trading_fees,
            initial_value=params.trading_env.initial_portfolio_value,
        )

        base_env = DiscreteActionWrapper(base_env)
        env = GymWrapper(base_env)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*auto_unwrap_transformed_env.*")
            return TransformedEnv(env, StepCounter())

    def _create_streaming_env(
        self,
        memmap_paths: list[MemmapPaths],
        params: EnvBuildParams,
    ) -> TransformedEnv:
        """Create a memmap-backed environment from params."""
        backend = self._resolve_backend(params)
        builders = self._BACKENDS.get(backend)
        if builders is None or builders.streaming is None:
            supported = sorted(str(k) for k, b in self._BACKENDS.items() if b.streaming)
            raise ValueError(
                f"memmap streaming is not supported for backend '{backend}'. "
                f"Supported: {', '.join(supported)}."
            )
        return getattr(self, builders.streaming)(
            memmap_paths, params.streaming.streaming_episode_length, params
        )

    def _create_streaming_gym_trading_env(
        self,
        memmap_paths: list[MemmapPaths],
        episode_length: int,
        params: EnvBuildParams,
    ) -> TransformedEnv:
        """Create a memmap-backed gym_trading_env environment."""
        from trading_rl.continuous_action_wrapper import ContinuousToDiscreteAction
        from trading_rl.envs.streaming_env import StreamingTradingEnv
        from trading_rl.envs.trading_envs import BankruptcyPenaltyWrapper

        continuous = self._resolve_backend(params) == EnvBackend.GYM_TRADING_CONTINUOUS

        _reject_unsupported_execution_params(params, "gym_trading streaming")

        base_env = StreamingTradingEnv(
            memmap_paths=memmap_paths,
            episode_length=episode_length,
            seed=params.common.seed,
            **_feature_kwargs(params.trading_env.feature_columns),
            obs_clip=params.trading_env.obs_clip,
            name=params.common.env_name,
            positions=params.common.positions,
            # gym_trading_env defaults to 'random', drawn from *global* np.random
            # (not the seeded self.np_random), giving un-chosen opening exposure
            # and breaking seed reproducibility. Start flat/neutral instead.
            initial_position=_neutral_position(params.common.positions),
            trading_fees=params.common.trading_fees,
            borrow_interest_rate=params.common.borrow_interest_rate,
            reward_function=self._resolve_history_reward_function(params),
        )
        env = GymWrapper(
            BankruptcyPenaltyWrapper(
                base_env,
                flat_start=_needs_flat_start(
                    params.common.positions,
                    params.trading_env.legacy_initial_position,
                ),
            )
        )

        if continuous:
            env = TransformedEnv(
                env,
                ContinuousToDiscreteAction(
                    discrete_actions=params.common.positions,
                    thresholds=params.gym_trading.continuous_action_thresholds,
                    device=params.gym_trading.device,
                ),
            )

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*auto_unwrap_transformed_env.*")
            return TransformedEnv(env, StepCounter())

    def _create_streaming_tradingenv(
        self,
        memmap_paths: list[MemmapPaths],
        episode_length: int,
        params: EnvBuildParams,
    ) -> TransformedEnv:
        from trading_rl.envs.latency import make_combined_latency_models
        from trading_rl.envs.tradingenvxy_wrapper import (
            RUNTIME_POSITION_FEATURE,
            SUPPORTED_RUNTIME_FEATURES,
            StreamingTradingEnvXY,
            _with_held_actions,
            reject_borrow_interest,
        )

        reject_borrow_interest(params.common.borrow_interest_rate)

        feature_columns = params.trading_env.feature_columns
        # Only None means "observe every feature": the evaluation factory treats
        # [] as an explicit empty selection, and the two must agree (#1502).
        if feature_columns is None:
            feature_columns = [
                c for c in memmap_paths[0].columns if c.startswith("feature_")
            ]

        # Classify by name, as the in-memory factory does: a feature_position
        # listed without include_position_feature would otherwise be read from
        # the memmap, where it does not exist (#1067).
        runtime_cols = [c for c in feature_columns if c in SUPPORTED_RUNTIME_FEATURES]
        if (
            params.trading_env.include_position_feature
            and RUNTIME_POSITION_FEATURE not in runtime_cols
        ):
            runtime_cols.append(RUNTIME_POSITION_FEATURE)
        # feature_position lives in the env at runtime, not in the memmap data
        static_feature_columns = [c for c in feature_columns if c not in runtime_cols]
        if not static_feature_columns and not runtime_cols:
            raise ValueError(
                "No observation feature columns provided/found. "
                "Configure env.feature_columns with feature_* columns or include "
                "feature pipeline outputs in the dataframe."
            )

        _obs_latency, _exec_latency = make_combined_latency_models(
            params.streaming.obs_latency_ticks,
            params.streaming.obs_latency_us,
            params.streaming.exec_latency_ticks,
            params.streaming.exec_latency_us,
        )
        base_env = StreamingTradingEnvXY(
            memmap_paths=memmap_paths,
            episode_length=episode_length,
            feature_columns=static_feature_columns,
            price_column=params.trading_env.price_column,
            initial_cash=params.trading_env.initial_portfolio_value,
            fee=params.common.trading_fees,
            reward_type=params.common.reward_type,
            reward_eta=params.common.reward_eta,
            reward_scale=params.common.reward_scale,
            runtime_feature_columns=runtime_cols,
            obs_clip=params.trading_env.obs_clip,
            seed=params.common.seed,
            action_penalty_lambda=params.trading_env.action_penalty_lambda,
            action_penalty_type=params.trading_env.action_penalty_type,
            legacy_bankruptcy_reward=params.trading_env.legacy_bankruptcy_reward,
            execution_price=params.trading_env.execution_price,
            bid_column=params.trading_env.bid_column,
            ask_column=params.trading_env.ask_column,
            obs_latency=_obs_latency,
            exec_latency=_exec_latency,
            action_every_n_steps=params.streaming.action_every_n_steps,
        )
        env = GymWrapper(base_env)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*auto_unwrap_transformed_env.*")
            env = TransformedEnv(env, StepCounter())
        return _with_held_actions(env, params.streaming.action_every_n_steps)


def _reject_unsupported_execution_params(params: EnvBuildParams, backend: str) -> None:
    """Fail when an execution setting is set on a backend that ignores it.

    Only the tradingenv builders honour latency, decision throttling, the
    action penalty, bid/ask fills and the position feature. The others ran at
    zero latency, deciding every tick, unpenalised and filled at mid, while the
    run was labelled as the latency / penalised / bid-ask arm. obs_clip is not
    checked: it has a non-None default, so a set value cannot be told from an
    untouched one here.
    """
    p = params.streaming
    latency = {
        "obs_latency_ticks": p.obs_latency_ticks,
        "exec_latency_ticks": p.exec_latency_ticks,
        "obs_latency_us": p.obs_latency_us,
        "exec_latency_us": p.exec_latency_us,
    }
    set_params = {k: v for k, v in latency.items() if v}
    if p.action_every_n_steps != 1:
        set_params["action_every_n_steps"] = p.action_every_n_steps
    te = params.trading_env
    if te.action_penalty_lambda:
        set_params["action_penalty_lambda"] = te.action_penalty_lambda
    if te.execution_price != "mid":
        set_params["execution_price"] = te.execution_price
    if te.include_position_feature:
        set_params["include_position_feature"] = te.include_position_feature
    # These backends fill on a hard-coded close/Close column while benchmarks
    # read env.price_column, so a different column splits the two silently.
    if te.price_column != "close":
        set_params["price_column"] = te.price_column
    if set_params:
        raise ValueError(
            f"{set_params} not supported for {backend} backends. "
            "Use the tradingenv backend for these execution settings."
        )
