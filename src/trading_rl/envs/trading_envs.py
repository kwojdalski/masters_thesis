"""Environment creation helpers for trading experiments."""

import warnings

import gym_anytrading  # noqa: F401  # registers envs if available
import gym_trading_env  # noqa: F401
import gymnasium as gym
import numpy as np
import pandas as pd
from gym_trading_env.utils.portfolio import Portfolio
from torchrl.envs import GymWrapper, TransformedEnv
from torchrl.envs.transforms import StepCounter

from logger import get_logger
from trading_rl.config import DEFAULT_INITIAL_PORTFOLIO_VALUE, ExperimentConfig
from trading_rl.constants import EnvBackend, RewardType
from trading_rl.continuous_action_wrapper import ContinuousToDiscreteAction
from trading_rl.envs.builder import (
    EnvBuildParams,
    _clip_feature_columns,
    _needs_flat_start,
    _neutral_position,
    _reject_unsupported_execution_params,
    _restrict_to_feature_columns,
)
from trading_rl.rewards import _INVALID_VALUATION_PENALTY, reward_function

logger = get_logger(__name__)


# Keep for external callers that imported these names directly.
Backend = EnvBackend
SUPPORTED_BACKENDS = list(EnvBackend)


def validate_backend(backend: str, log_backend: bool = False) -> None:
    """Validate that backend is one of the supported values.

    Args:
        backend: Backend string to validate
        log_backend: Whether to log the backend being used

    Raises:
        ValueError: If backend is not supported
    """
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Invalid backend '{backend}'. Supported backends are: {SUPPORTED_BACKENDS}"
        )
    if log_backend:
        logger.warning("validate backend backend={}", backend)


def validate_actions(backend: Backend, positions: list[int] | None) -> None:
    """Validate action set for a given backend.

    For gym-anytrading (forex/stocks), only two actions are supported: 0 (short), 1 (long).
    """
    if positions is None:
        return

    if backend in {EnvBackend.GYM_ANYTRADING_FOREX, EnvBackend.GYM_ANYTRADING_STOCKS}:
        allowed = [0, 1]
        if positions != allowed:
            raise ValueError(
                f"{backend} supports only two actions {allowed} (short/long), "
                f"but positions={positions}. Please set env.positions to {allowed}."
            )
        logger.debug("validate actions backend={} positions={}", backend, positions)


class _AccruingPortfolio(Portfolio):
    """gym_trading_env portfolio whose borrow interest accrues every step.

    gym_trading_env 0.3.5 ``Portfolio.update_interest`` overwrites the owed
    interest with a single step's worth on every step, so a short held for
    any number of steps owed one step of interest in total (#1853).
    """

    def update_interest(self, borrow_interest_rate: float) -> None:
        self.interest_asset += max(0, -self.asset) * borrow_interest_rate
        self.interest_fiat += max(0, -self.fiat) * borrow_interest_rate

    @classmethod
    def from_portfolio(cls, portfolio: Portfolio) -> "_AccruingPortfolio":
        return cls(
            asset=portfolio.asset,
            fiat=portfolio.fiat,
            interest_asset=portfolio.interest_asset,
            interest_fiat=portfolio.interest_fiat,
        )


class BankruptcyPenaltyWrapper(gym.Wrapper):
    """Give a ruined gym_trading_env step the invalid-valuation penalty.

    The library marks ``done`` when portfolio value falls to zero or below and
    then skips ``reward_function`` for that step, leaving the pre-filled reward
    of 0. Ruin therefore paid more than any losing step (log return < 0) and
    the penalty branch of ``reward_function`` was unreachable for it (#1063).

    It also makes borrow interest accrue on every step a borrow is held,
    which the library charges only once (#1853).
    """

    def __init__(self, env: gym.Env, *, flat_start: bool = False) -> None:
        """Wrap ``env``.

        Parameters
        ----------
        env : gym.Env
            A gym_trading_env ``TradingEnv`` (or subclass).
        flat_start : bool
            Replace the reset portfolio with a flat (position 0) one. Needed
            when ``positions`` has no 0: the library requires
            ``initial_position`` to be a member of ``positions`` and then
            starts already holding it for free, so one side would enter
            without a fee and the other would pay a double one (#1534).
        """
        super().__init__(env)
        self._flat_start = flat_start

    def _make_flat(self) -> np.ndarray:
        """Reset the library state to a flat position and return its observation."""
        from gym_trading_env.utils.portfolio import TargetPortfolio

        u = self.env.unwrapped
        u._position = 0
        u._portfolio = TargetPortfolio(
            position=0, value=u.portfolio_initial_value, price=u._get_price()
        )
        # The first observation reads the last history row, so it must say 0 too.
        u.historical_info["position", -1] = 0
        u.historical_info["real_position", -1] = 0
        return u._get_obs()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self._flat_start:
            obs = self._make_flat()
            info = self.env.unwrapped.historical_info[0]
        # The library builds a fresh portfolio on every reset.
        u = self.env.unwrapped
        u._portfolio = _AccruingPortfolio.from_portfolio(u._portfolio)
        # The library returns a view of its persistent obs array, which the next
        # episode rewrites in place; stored transitions would change (#1535).
        return np.array(obs, copy=True), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated and float(info.get("portfolio_valuation", 1.0)) <= 0:
            reward = _INVALID_VALUATION_PENALTY
        return np.array(obs, copy=True), reward, terminated, truncated, info


class DiscreteActionWrapper(gym.ActionWrapper):
    """Wrapper to ensure actions are discrete scalars for gym-anytrading.

    Handles various input formats from RL agents:
    - Scalar tensors/arrays -> int
    - One-hot vectors -> argmax -> int
    - Probability distributions -> argmax -> int
    """

    def action(self, action):
        # Handle Tensor or NumPy array
        if hasattr(action, "flatten"):
            # Don't flatten immediately if we want to check shape for one-hot
            pass

        # Check if it's a vector (length > 1) which implies OneHot or Probs
        if hasattr(action, "shape") and len(action.shape) >= 1 and action.shape[-1] > 1:
            import torch

            if isinstance(action, torch.Tensor):
                action = action.argmax(dim=-1)
            else:
                import numpy as np

                action = np.argmax(action, axis=-1)

        # Now handle scalar/single-element conversion
        if hasattr(action, "flatten"):
            action = action.flatten()
        elif hasattr(action, "reshape") and hasattr(action, "shape"):
            if len(action.shape) > 0:
                action = action.reshape(-1)

        # If array-like with elements, take first
        if hasattr(action, "__len__"):
            try:
                if len(action) > 0:
                    action = action[0]
            except TypeError:
                pass

        # Convert to int
        if hasattr(action, "item"):
            return int(action.item())
        return int(action)


_ENV_FACTORY_REGISTRY: dict[str, type] = {}


def register_env_factory(*backends: str):
    """Decorator to register a factory class for one or more backend strings.

    Example::

        @register_env_factory("gym_trading_env.discrete", "gym_trading_env.continuous")
        class CustomTradingEnvironmentFactory(BaseTradingEnvironmentFactory): ...
    """

    def decorator(cls: type) -> type:
        for b in backends:
            _ENV_FACTORY_REGISTRY[b] = cls
        return cls

    return decorator


class BaseTradingEnvironmentFactory:
    """Base class for all trading environment factories."""

    def _wrap_with_step_counter(self, env: GymWrapper) -> TransformedEnv:
        """Add step counter transform to environment."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*auto_unwrap_transformed_env.*")
            return TransformedEnv(env, StepCounter())

    def make(self, *args, **kwargs) -> TransformedEnv:
        """Abstract method to be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement make")

    def create(self, *args, **kwargs) -> TransformedEnv:
        """Alias for make() — matches BaseEnvironmentBuilder.create() vocabulary."""
        return self.make(*args, **kwargs)


@register_env_factory(
    EnvBackend.GYM_TRADING_DISCRETE, EnvBackend.GYM_TRADING_CONTINUOUS
)
class CustomTradingEnvironmentFactory(BaseTradingEnvironmentFactory):
    """Factory for custom TradingEnv environments with config-based setup."""

    def __init__(self, config: ExperimentConfig | None = None):
        self.config = config

    def _create_base_environment(
        self, df: pd.DataFrame, config: ExperimentConfig
    ) -> gym.Env:
        """Create the base trading environment.

        NOTE: df should already be split to training size by prepare_data().
        We no longer slice here to avoid data leakage issues.
        """
        reward_type = str(getattr(config.env, "reward_type", RewardType.LOG_RETURN))
        if reward_type != RewardType.LOG_RETURN:
            # Same failure mode fixed in builder.py (_resolve_history_reward_function):
            # never silently fall back to log_return when a different reward was
            # requested -- that would silently invalidate the experiment.
            raise ValueError(
                f"reward_type={reward_type!r} is not supported for gym_trading_env "
                f"backends (only {RewardType.LOG_RETURN!r} is). Use the tradingenv "
                "backend for differential_sharpe support."
            )
        # The public create_environment path used to skip the builder's guards and
        # silently drop settings these backends cannot honour (#982 sibling).
        _reject_unsupported_execution_params(
            EnvBuildParams.from_config(config), "gym_trading"
        )
        if float(getattr(config.env, "reward_scale", 1.0)) != 1.0:
            raise ValueError(
                "env.reward_scale is not supported for gym_trading_env backends. "
                "Use the tradingenv backend to scale rewards."
            )
        # gym_trading_env observes every 'feature*' column; honour the configured
        # subset as the builder does (#1407, #1463).
        df = _restrict_to_feature_columns(
            df, getattr(config.env, "feature_columns", None)
        )
        df = _clip_feature_columns(df, getattr(config.env, "obs_clip", None))
        base_env = gym.make(
            "TradingEnv",
            name=config.env.name,
            df=df,  # Already split in prepare_data()
            positions=config.env.positions,
            # Flat start: 'random' draws from unseeded global np.random (#437).
            initial_position=_neutral_position(config.env.positions),
            trading_fees=config.env.trading_fees,
            borrow_interest_rate=config.env.borrow_interest_rate,
            reward_function=reward_function,
        )
        return BankruptcyPenaltyWrapper(
            base_env,
            flat_start=_needs_flat_start(
                config.env.positions,
                bool(getattr(config.env, "legacy_initial_position", False)),
            ),
        )

    def _build_env(
        self, df: pd.DataFrame, config: ExperimentConfig, *, continuous: bool
    ) -> TransformedEnv:
        """Create base env, wrap for TorchRL, optionally add continuous mapping."""
        base_env = self._create_base_environment(df, config)
        env = GymWrapper(base_env)

        if continuous:
            env = TransformedEnv(
                env,
                ContinuousToDiscreteAction(
                    discrete_actions=config.env.positions,
                    thresholds=getattr(
                        config.env, "continuous_action_thresholds", [-0.33, 0.33]
                    ),
                    device=getattr(config.training, "device", "cpu"),
                ),
            )

        return self._wrap_with_step_counter(env)

    def make(
        self,
        df: pd.DataFrame,
        config: ExperimentConfig | None = None,
        *,
        backend: Backend | None = None,
    ) -> TransformedEnv:
        """Create trading environment; uses backend to toggle continuous mapping."""
        config = config or self.config
        if config is None:
            raise ValueError(
                "Config must be provided either in constructor or method call"
            )

        backend = backend or getattr(
            config.env, "backend", EnvBackend.GYM_TRADING_DISCRETE
        )
        validate_backend(backend, log_backend=False)

        continuous = backend == EnvBackend.GYM_TRADING_CONTINUOUS
        logger.info(
            "creating trading environment backend={} continuous={}", backend, continuous
        )
        logger.debug(
            "env settings positions={} trading_fees={} borrow_interest_rate={}",
            config.env.positions,
            config.env.trading_fees,
            config.env.borrow_interest_rate,
        )

        return self._build_env(df, config, continuous=continuous)


def anytrading_frame(
    env_id: str, df: pd.DataFrame, window_size: int | None = None
) -> tuple[int, int]:
    """Frame covering all of *df*.

    The registered default ends at the length of the library's bundled dataset,
    which silently cut longer inputs to 6,225 (forex) or 2,335 (stocks) rows.
    """
    window = window_size or gym.spec(env_id).kwargs["window_size"]
    return window, len(df)


def apply_anytrading_features(
    base_env: gym.Env,
    df: pd.DataFrame,
    feature_columns: list[str] | None,
    obs_clip: float | None,
) -> list[str]:
    """Replace a gym_anytrading env's (Close, diff(Close)) window with features.

    The library builds ``signal_features`` once in ``_process_data`` from the
    price column only, so the engineered feature_* columns never reached the
    policy (#981). Returns the columns used, or an empty list (env untouched)
    when the frame has none. Raises ``ValueError`` when a configured column is
    absent from *df*.
    """
    missing = [c for c in feature_columns or [] if c not in df.columns]
    if missing:
        # Dropping unknown names fell back to raw (Close, diff) windows without
        # any error when every name was a typo (#1467).
        raise ValueError(f"feature_columns missing from data: {missing}")
    columns = list(feature_columns or []) or [
        c for c in df.columns if str(c).startswith("feature_")
    ]
    if not columns:
        return []
    env = base_env.unwrapped
    start = env.frame_bound[0] - env.window_size
    features = df[columns].to_numpy(dtype="float32")[start : env.frame_bound[1]]
    if obs_clip is not None:
        features = features.clip(-obs_clip, obs_clip)
    if len(features) != len(env.prices):
        raise ValueError(
            f"feature rows ({len(features)}) do not match price rows "
            f"({len(env.prices)}) in the gym_anytrading frame"
        )
    env.signal_features = features
    env.shape = (env.window_size, features.shape[1])
    env.observation_space = gym.spaces.Box(
        low=-float("inf"), high=float("inf"), shape=env.shape, dtype="float32"
    )
    return columns


class _AnyTradingEnvironmentFactory(BaseTradingEnvironmentFactory):
    """Shared factory for gym-anytrading environments (forex-v0, stocks-v0).

    Both environments require identical setup: lowercase-to-capitalised column
    renaming, optional DSR reward wrapping, DiscreteActionWrapper, GymWrapper,
    and StepCounter.  The only variation is the gym environment id.
    Subclasses supply ``_env_id`` and inherit all logic here.
    """

    _env_id: str  # set by concrete subclasses

    def __init__(self, config: ExperimentConfig | None = None):
        self.config = config

    def make(self, df: pd.DataFrame | None = None, **kwargs) -> TransformedEnv:
        """Create the gym-anytrading environment with optional DSR reward."""
        if self.config is not None:
            # Same guard as the builder: latency, throttling, the action penalty
            # and the position feature are not implemented for anytrading, and
            # were silently dropped on this entry point (#1462).
            _reject_unsupported_execution_params(
                EnvBuildParams.from_config(self.config), "gym_anytrading"
            )
            from trading_rl.envs.tradingenvxy_wrapper import reject_borrow_interest

            # No borrow model on anytrading: a set rate would silently short free.
            reject_borrow_interest(
                getattr(self.config.env, "borrow_interest_rate", 0.0), "gym_anytrading"
            )
        env_kwargs = kwargs.copy()
        if df is not None:
            # Map lowercase columns to Capitalised for gym-anytrading
            rename_map = {
                "open": "Open",
                "high": "High",
                "low": "Low",
                "close": "Close",
                "volume": "Volume",
            }
            df = df.rename(columns=rename_map)
            env_kwargs["df"] = df
            env_kwargs.setdefault(
                "frame_bound",
                anytrading_frame(self._env_id, df, env_kwargs.get("window_size")),
            )

        base_env = gym.make(self._env_id, **env_kwargs)

        if self.config is not None:
            from trading_rl.rewards.dsr_wrapper import apply_anytrading_reward

            env_config = self.config.env
            if df is not None and getattr(env_config, "anytrading_use_features", True):
                apply_anytrading_features(
                    base_env,
                    df,
                    getattr(env_config, "feature_columns", None),
                    getattr(env_config, "obs_clip", None),
                )
            base_env = apply_anytrading_reward(
                base_env,
                str(getattr(env_config, "reward_type", RewardType.LOG_RETURN)),
                eta=getattr(env_config, "reward_eta", 0.01),
                scale=getattr(env_config, "reward_scale", 1.0),
                trading_fees=getattr(env_config, "trading_fees", 0.0),
                initial_value=getattr(
                    env_config,
                    "initial_portfolio_value",
                    DEFAULT_INITIAL_PORTFOLIO_VALUE,
                ),
            )

        base_env = DiscreteActionWrapper(base_env)
        env = GymWrapper(base_env)
        env = self._wrap_with_step_counter(env)

        logger.info("create {} environment done", self._env_id)
        return env


@register_env_factory(EnvBackend.GYM_ANYTRADING_FOREX)
class ForexEnvironmentFactory(_AnyTradingEnvironmentFactory):
    """Factory for forex-v0 environments."""

    _env_id = "forex-v0"


@register_env_factory(EnvBackend.GYM_ANYTRADING_STOCKS)
class StocksEnvironmentFactory(_AnyTradingEnvironmentFactory):
    """Factory for stocks-v0 environments."""

    _env_id = "stocks-v0"


def _register_tradingenv_factory() -> None:
    """Register TradingEnvXYFactory lazily to avoid circular import at module load."""
    if EnvBackend.TRADINGENV not in _ENV_FACTORY_REGISTRY:
        from trading_rl.envs.tradingenvxy_wrapper import TradingEnvXYFactory

        _ENV_FACTORY_REGISTRY[EnvBackend.TRADINGENV] = TradingEnvXYFactory


def get_environment_factory(
    backend: Backend, **kwargs
) -> BaseTradingEnvironmentFactory:
    """Return the factory instance for *backend*, looked up from the registry."""
    validate_backend(backend, log_backend=False)
    _register_tradingenv_factory()

    factory_cls = _ENV_FACTORY_REGISTRY.get(str(backend))
    if factory_cls is None:
        raise ValueError(f"Unsupported backend: {backend}")
    return factory_cls(kwargs.get("config"))


# Convenience functions that maintain backward compatibility
def create_continuous_trading_environment(
    df: pd.DataFrame, config: ExperimentConfig
) -> TransformedEnv:
    """Create a continuous-action trading environment (TD3/DDPG)."""
    return create_environment(
        df, config=config, backend=EnvBackend.GYM_TRADING_CONTINUOUS
    )


def create_environment(
    df: pd.DataFrame,
    config: ExperimentConfig | None = None,
    backend: Backend | None = None,
    **kwargs,
) -> TransformedEnv:
    """Create and configure trading environment based on backend and algorithm.

    Args:
        df: DataFrame with trading data
        config: Configuration for gym_trading_env backends (required for gym_trading_env backends)
        backend: Backend type. If None, uses config.env.backend if available, else defaults to "gym_trading_env.discrete"
        **kwargs: Additional arguments passed to the environment factory
    """
    # Determine backend: explicit parameter > config.env.backend > default
    if backend is None:
        if config is not None and hasattr(config.env, "backend"):
            backend = config.env.backend
            logger.warning("backend from config backend={}", backend)
        else:
            backend = EnvBackend.GYM_TRADING_DISCRETE
            logger.warning("backend default backend={}", backend)
    else:
        logger.warning("backend explicit backend={}", backend)

    # Validate backend early (without additional logging)
    validate_backend(backend, log_backend=False)
    positions = (
        getattr(config.env, "positions", None)
        if config is not None
        else kwargs.get("positions")
    )
    validate_actions(backend, positions)
    logger.debug(
        "environment validation passed backend={} positions={}", backend, positions
    )

    if backend in {EnvBackend.GYM_TRADING_DISCRETE, EnvBackend.GYM_TRADING_CONTINUOUS}:
        if config is None:
            raise ValueError("config is required when using gym_trading_env backends")
        factory = get_environment_factory(backend, config=config)
        return factory.make(df, config, backend=backend)
    elif backend == EnvBackend.TRADINGENV:
        # TradingEnv backend - supports continuous portfolio allocation
        if config is None:
            raise ValueError("config is required when using tradingenv backend")
        factory = get_environment_factory(backend, config=config)

        # Extract column specifications from config if available
        price_column = getattr(config.env, "price_column", None)
        feature_columns = getattr(config.env, "feature_columns", None)

        # Pass to factory with column specifications
        return factory.make(
            df=df,
            config=config,
            price_column=price_column,
            feature_columns=feature_columns,
            **kwargs,
        )
    else:
        # gym_anytrading backends (forex, stocks)
        # positions is only an action-set check; gym.make rejects it (#1066).
        kwargs.pop("positions", None)
        factory = get_environment_factory(backend, config=config, **kwargs)
        return factory.make(df, **kwargs)
