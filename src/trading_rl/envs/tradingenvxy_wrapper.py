"""TradingEnv wrapper integrating the tradingenv library with TorchRL.

This module provides a wrapper around the tradingenv.TradingEnv environment
from XAI Asset Management, making it compatible with TorchRL training pipelines.
"""

from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import pandas as pd
from torchrl.envs import GymWrapper, TransformedEnv
from torchrl.envs.libs import utils as torchrl_libs_utils
from torchrl.envs.transforms import RenameTransform, Transform
from tradingenv import TradingEnv
from tradingenv.broker.broker import EndOfEpisodeError
from tradingenv.broker.fees import BrokerFees
from tradingenv.broker.track_record import TrackRecord
from tradingenv.contracts import Stock
from tradingenv.events import EventNBBO
from tradingenv.features import Feature
from tradingenv.spaces import BoxPortfolio
from tradingenv.transmitter import Transmitter

from logger import get_logger
from trading_rl.config import DEFAULT_INITIAL_PORTFOLIO_VALUE, ExperimentConfig
from trading_rl.constants import ActionPenaltyType, RewardType
from trading_rl.data_loading import MemmapPaths, memmap_window_index
from trading_rl.envs.latency import (
    ActionThrottle,
    LatencyModel,
    resolve_total_latency_ticks,
    split_for_latency,
    timed_latency_us,
    warn_if_timed_latency_vanished,
)
from trading_rl.envs.trading_envs import BaseTradingEnvironmentFactory
from trading_rl.rewards import DifferentialSharpeRatio, ruin_reward

logger = get_logger(__name__)

# TorchRL imports this module while building the first env and keeps the error of
# a missing optional package forever. Its traceback then pinned that env with its
# whole trade history (about 5 KB per step) until the process ended.
if (_error := getattr(torchrl_libs_utils, "IMPORT_ERROR", None)) is not None:
    _error.__traceback__ = None

RUNTIME_POSITION_FEATURE = "feature_position"


def _raise_unless_bankrupt(env: Any) -> None:
    """Re-raise an EndOfEpisodeError that does not mean bankruptcy.

    tradingenv raises it both when NLV drops to zero and when step() is called
    on an episode that already ended. The second used to come back as a
    bankruptcy (terminated, reward -1), relabelling a data-exhausted episode.
    """
    broker = getattr(env, "broker", None)
    if broker is None:
        return
    try:
        nlv = broker.net_liquidation_value(raise_if_broke=False)
    except Exception:
        return
    if isinstance(nlv, int | float | np.number) and nlv > 0:
        raise RuntimeError(
            f"step() called after the episode ended (NLV {nlv:.2f} is not bankrupt); "
            "reset the environment first"
        )


class FastTrackRecord(TrackRecord):
    """TrackRecord with O(1) duplicate-timestamp check.

    The upstream implementation scans a Python list (self._time) for duplicates
    on every step, giving O(n) cost per step as the episode grows.  self._rebalancing
    is a dict with the exact same keys, so checking it is semantically identical
    but O(1).  All other behaviour is inherited unchanged.
    """

    def _checkpoint(self, rebalancing: Any) -> None:
        t = rebalancing.time
        if isinstance(t, pd.Timestamp):
            t = t.to_pydatetime()
        if t in self._rebalancing:
            raise ValueError(
                "All RebalancingResponse must have different timestamps. "
                f"Duplicated timestamp found: {t}"
            )
        self._time.append(t)
        self._rebalancing[t] = rebalancing
        self._trading_started = self._trading_started or len(rebalancing.trades) != 0
        if not self._trading_started:
            self._nr_steps_to_burn += 1


class FastTradingEnv(TradingEnv):
    """TradingEnv that uses FastTrackRecord instead of TrackRecord.

    reset() creates a fresh Broker with a standard TrackRecord; we immediately
    replace it with FastTrackRecord.  The swap is safe because the broker's
    track_record is empty at that point (no steps have been taken yet).
    """

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        result = super().reset(*args, **kwargs)
        if self.broker is not None:
            self.broker.track_record = FastTrackRecord()
            # The default epsilon=1e-7 zeroes any position smaller than 1e-7
            # shares while keeping the short-sale cash, so at very high prices
            # a short books free money (#1376). Fractional positions are valid.
            self.broker._epsilon = 0.0
        return result


SUPPORTED_RUNTIME_FEATURES = {RUNTIME_POSITION_FEATURE}


class HeldActionTransform(Transform):
    """Throttle actions on the TorchRL side and record the executed action.

    Throttling inside the gym env swaps the action after TorchRL has already
    stored the policy's proposal, so replay buffers, PPO log-probs and episode
    stats saw actions that never ran. Here the held action is both sent to the
    env and written back into the stored transition.
    """

    def __init__(self, every_n: int, action_key: str = "action") -> None:
        super().__init__(in_keys_inv=[action_key], out_keys_inv=[action_key])
        self._action_key = action_key
        self._throttle = ActionThrottle(every_n)

    def _inv_call(self, tensordict):
        action = tensordict.get(self._action_key)
        executed = self._throttle.filter(action.clone())
        # TransformedEnv hands the inverse transforms a shallow copy, so set()
        # would only change the env's input. Writing into the shared tensor is
        # what makes the collector store the executed action.
        action.copy_(executed)
        return tensordict

    def _reset(self, tensordict, tensordict_reset):
        self._throttle.reset()
        return tensordict_reset


def _with_held_actions(env: TransformedEnv, every_n: int) -> TransformedEnv:
    if every_n <= 1:
        return env
    env.append_transform(HeldActionTransform(every_n))
    return env


class _HoldAwareBoxPortfolio(BoxPortfolio):
    """BoxPortfolio that accepts out-of-bounds weights on a no-trade step.

    A short drifts past -1 as the price rises, so the broker's current weights
    can leave [low, high]; the stock bound check would reject the very action
    that means "do not trade". The flag is set only for held steps, so policy
    actions are still bounds-checked.
    """

    hold_next: bool = False
    # Largest |weight imbalance| treated as numerical noise on a held step. The
    # float32 action dtype alone leaves ~1e-7 relative dust, which tradingenv
    # would otherwise book as a real trade plus fee (#1384).
    HELD_MARGIN: ClassVar[float] = 1e-6

    def set_hold_next(self, held: bool) -> None:
        if not hasattr(self, "_policy_margin"):
            self._policy_margin = self._margin
        self.hold_next = held
        self._margin = self.HELD_MARGIN if held else self._policy_margin

    def contains(self, x):
        if self.hold_next:
            return np.asarray(x).shape == self.shape
        return super().contains(x)


def _set_hold_next(action_space: Any, held: bool) -> None:
    if hasattr(action_space, "set_hold_next"):
        action_space.set_hold_next(held)
    else:
        action_space.hold_next = held


def _no_trade_action(trading_env: Any, like: Any) -> np.ndarray:
    """Target weights equal to the broker's current weights, so nothing is traded.

    A held short drifts away from its target as the price moves; re-sending the
    original target on every held step rebalanced it back and paid the fee each
    tick although the throttle promises to hold the position (#1054).

    The broker values a position at its liquidation price (bid for a long, ask
    for a short), but tradingenv turns a weight back into contracts at the
    acquisition price (ask for a positive weight, bid for a negative one). With
    a spread the plain holdings weight therefore traded a spread/price slice on
    every held step, so the weight is rescaled to the acquisition price (#1246).
    Under mid execution the two prices coincide and the weight is unchanged.
    """
    broker = trading_env.broker
    weights = dict(broker.holdings_weights())
    for contract, quantity in broker.holdings_quantity.items():
        if quantity == 0 or contract not in weights:
            continue
        book = broker.exchange[contract]
        liq_price = book.bid_price if quantity >= 0 else book.ask_price
        acq_price = book.acq_price(quantity)
        if acq_price != liq_price:
            weights[contract] *= acq_price / liq_price
    contracts = trading_env.action_space.contracts
    like = np.asarray(like)
    # float64, not like.dtype: the float32 action dtype rounds the weight and
    # turns it back into a dust-sized trade (#1384).
    return np.array([weights.get(c, 0.0) for c in contracts], dtype=np.float64).reshape(
        like.shape
    )


def _naive_utc_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with a tz-aware DatetimeIndex converted to naive UTC.

    tradingenv mixes the price timestamps with its own naive datetimes, so a
    tz-aware index fails inside ``TradingEnv.__init__`` with "Cannot subtract
    tz-naive and tz-aware" (#1622). Naive UTC matches what the HFT dedup and
    the memmap timestamps already use.

    Args:
        df: Frame whose index is handed to tradingenv.

    Returns:
        The same frame if its index is not tz-aware, else a copy with a naive
        UTC index.
    """
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        return df.tz_convert("UTC").tz_localize(None)
    return df


def reject_borrow_interest(rate: float | None, backend: str = "tradingenv") -> None:
    """Refuse a non-zero borrow rate: the backend has no short-borrow cost model.

    BrokerFees only models proportional and fixed fees, so a borrow-cost
    sensitivity run would silently match the zero-rate one (#1068). The
    gym_anytrading backends have no borrow model either (#1472).
    """
    if rate:
        raise ValueError(
            f"env.borrow_interest_rate={rate} is not supported by the {backend} "
            "backend (shorts carry no borrow cost there). Use 0.0 or a "
            "gym_trading_env backend."
        )


class GymnasiumTradingEnvWrapper(gym.Env):
    """Gymnasium-compatible wrapper for TradingEnv (old Gym API).

    TradingEnv uses the old Gym API where reset() returns only observation.
    This wrapper converts it to the new Gymnasium API where reset() returns (observation, info).
    """

    def __init__(
        self,
        trading_env: TradingEnv,
        obs_clip: float | None = None,
        action_penalty_lambda: float = 0.0,
        action_penalty_type: str | ActionPenaltyType = ActionPenaltyType.QUADRATIC,
        action_every_n_steps: int = 1,
        reward_scale: float = 1.0,
        legacy_bankruptcy_reward: bool = False,
        reward_type: str = RewardType.LOG_RETURN,
    ):
        self._env = trading_env
        self._reward_scale = float(reward_scale)
        self._ruin_reward = ruin_reward(
            reward_type, self._reward_scale, legacy_bankruptcy_reward
        )
        self._throttle = ActionThrottle(action_every_n_steps)
        self.observation_space = trading_env.observation_space
        self.action_space = trading_env.action_space
        self._obs_clip = obs_clip
        self._action_penalty_lambda = float(action_penalty_lambda)
        self._action_penalty_type = ActionPenaltyType(action_penalty_type)
        self._prev_action = 0.0
        # tradingenv raises on the ruinous step before recording it in the
        # broker track record, so the evaluation reads ruin from this flag.
        self.bankrupt = False
        # FIFO of (final_nlv, n_steps) per completed episode, snapshotted in
        # reset() before the broker is replaced. The collector auto-resets on
        # done, so by the time episode stats are logged the live broker already
        # belongs to the next episode (same reason as StreamingTradingEnvXY).
        self._episode_final_nlv_queue: list[tuple[float, int]] = []

    def _compute_action_penalty(self, action: float) -> float:
        # The env reward is already multiplied by reward_scale; the penalty must
        # be too, or its weight against the P&L term shrinks as the scale grows.
        lam = self._action_penalty_lambda * self._reward_scale
        if lam == 0.0:
            return 0.0
        if self._action_penalty_type == ActionPenaltyType.QUADRATIC:
            return lam * action**2
        if self._action_penalty_type == ActionPenaltyType.ABSOLUTE:
            return lam * abs(action)
        return lam * (action - self._prev_action) ** 2

    def _clip_obs(self, obs):
        if self._obs_clip is None:
            return obs
        if isinstance(obs, dict):
            return {
                k: np.clip(v, -self._obs_clip, self._obs_clip) for k, v in obs.items()
            }
        return np.clip(obs, -self._obs_clip, self._obs_clip)

    def reset(self, *, seed=None, options=None):
        """Reset and return (observation, info) tuple."""
        # Only for an episode that took a step: a reset with no steps in between
        # (seeding, spec checks) would otherwise shift every later entry.
        broker = getattr(self._env, "broker", None)
        if broker is not None and getattr(broker, "track_record", None):
            # After a ruin step the broker NLV is negative; book it as 0
            # (-100%), as evaluation does, not as a loss beyond the capital (#1872).
            final_nlv = (
                0.0
                if self.bankrupt
                else float(broker.net_liquidation_value(raise_if_broke=False))
            )
            self._episode_final_nlv_queue.append((final_nlv, len(broker.track_record)))
        obs = self._env.reset()
        self._prev_action = 0.0
        self.bankrupt = False
        self._throttle.reset()
        return self._clip_obs(obs), {}

    def step(self, action):
        """Step and return (observation, reward, terminated, truncated, info) tuple."""
        # Finite decision rate: between decisions the previous position is
        # held rather than re-chosen (see ActionThrottle).
        held = self._throttle.next_is_held
        action = self._throttle.filter(action)
        action_value = float(np.asarray(action).flat[0])
        penalty = self._compute_action_penalty(action_value)
        _set_hold_next(self._env.action_space, held)
        try:
            obs, reward, done, info = self._env.step(
                _no_trade_action(self._env, action) if held else action
            )
        except EndOfEpisodeError:
            _raise_unless_bankrupt(self._env)
            # Portfolio went bankrupt — end the episode with a penalty reward.
            # TradingEnv observation_space is a Dict (shape=None); reconstruct a
            # zero observation in the same format that normal steps return.
            if self.observation_space.shape is not None:
                obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            else:
                obs = {
                    k: np.zeros(v.shape, dtype=np.float32)
                    for k, v in self.observation_space.spaces.items()
                }
            self._prev_action = 0.0
            self.bankrupt = True
            return obs, self._ruin_reward - penalty, True, False, {"bankrupt": True}
        reward = float(reward) - penalty
        self._prev_action = action_value
        # Distinguish bankruptcy (terminated) from data exhaustion (truncated).
        # When done because the transmitter ran out of data, the state is not
        # truly terminal — value should bootstrap from the final observation.
        # Bankruptcy is signaled by EndOfEpisodeError (caught above) or by
        # the broker's net liquidation value dropping to zero or below.
        if done:
            broker = getattr(self._env, "broker", None)
            # raise_if_broke=False: this is a *detection* check — the default
            # raise_if_broke=True would raise EndOfEpisodeError exactly when
            # is_bankrupt should become True, making the check dead code.
            is_bankrupt = (
                broker is not None
                and broker.net_liquidation_value(raise_if_broke=False) <= 0
            )
            terminated = is_bankrupt
            truncated = not is_bankrupt
        else:
            terminated = False
            truncated = False
        return self._clip_obs(obs), reward, terminated, truncated, info

    def render(self):
        """Render the environment."""
        return self._env.render()

    def close(self):
        if hasattr(self._env, "close"):
            self._env.close()


class CustomFeature(Feature):
    """Custom feature that extracts specific columns from the dataframe."""

    def __init__(
        self,
        columns: list[str],
        data: pd.DataFrame,
        runtime_features: list[str] | None = None,
        traded_contracts: list[Stock] | None = None,
        observed_prices: pd.Series | None = None,
        observed_quotes: pd.DataFrame | None = None,
    ):
        import gymnasium as gym
        import numpy as np

        self.columns = columns
        self._data = data
        self.runtime_features = runtime_features or []
        self.traded_contracts = traded_contracts or []
        # Price at the observed row. Under latency the broker is fed the row
        # t+k price on the same timestamp, so the runtime position must be
        # revalued at this price or it leaks the move into the fill row (#1406).
        self._observed_prices = observed_prices
        # Observed-row bid/ask (columns "bid", "ask") under execution_price=
        # bid_ask: the broker values a long at the bid and a short at the ask,
        # so revaluing at the mid would change the feature's definition between
        # latency arms (#1505). Takes precedence over observed_prices.
        self._observed_quotes = observed_quotes

        # Create space for the feature
        n_features = len(columns) + len(self.runtime_features)
        space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_features,), dtype=np.float32
        )

        # Call parent __init__
        super().__init__(space=space, name="CustomFeature")

    def parse(self) -> Any:
        """Parse the current observation.

        This method is called by the Feature base class to get the current observation.
        """
        import numpy as np

        now = self._now()
        if now is None or now not in self._data.index:
            static_values = np.zeros(len(self.columns), dtype=np.float32)
        else:
            static_values = self._data.loc[now, self.columns].values.astype(np.float32)

        if not self.runtime_features:
            return static_values

        runtime_values = [
            self._parse_runtime_feature(feature_name)
            for feature_name in self.runtime_features
        ]
        runtime_array = np.asarray(runtime_values, dtype=np.float32)
        return np.concatenate([static_values, runtime_array]).astype(np.float32)

    def _parse_runtime_feature(self, feature_name: str) -> float:
        if feature_name != RUNTIME_POSITION_FEATURE:
            raise ValueError(f"Unsupported runtime feature requested: {feature_name}")

        if self.broker is None or not self.traded_contracts:
            return 0.0

        holdings = self.broker.holdings_weights()
        contract = self.traded_contracts[0]
        weight = float(holdings.get(contract, 0.0))
        if weight == 0.0 or (
            self._observed_prices is None and self._observed_quotes is None
        ):
            return weight

        now = self._now()
        if now is None:
            return weight
        quantity = self.broker.holdings_quantity.get(contract, 0.0)
        if self._observed_quotes is not None:
            if now not in self._observed_quotes.index:
                return weight
            side = "bid" if quantity >= 0 else "ask"
            observed_price = float(self._observed_quotes.loc[now, side])
        else:
            if now not in self._observed_prices.index:
                return weight
            observed_price = float(self._observed_prices.loc[now])
        # Revalue the position at the observed price: the broker's notional is
        # quantity * fill-row price, so swap only that term in value and NLV.
        notional = self.broker.holdings_values()[contract]
        nlv = self.broker.net_liquidation_value()
        observed_notional = quantity * observed_price
        observed_nlv = nlv - notional + observed_notional
        if observed_nlv <= 0:
            return weight
        return float(observed_notional / observed_nlv)


class TradingEnvXYFactory(BaseTradingEnvironmentFactory):
    """Factory for creating TradingEnv environments compatible with TorchRL.

    This factory creates environments using the tradingenv library and wraps them
    for use with TorchRL training pipelines.

    The environment uses:
    - Stock contracts for defining tradable assets
    - BoxPortfolio for continuous portfolio allocation actions
    - Custom features for observations
    - LogReturn rewards for RL training
    """

    def __init__(self, config: ExperimentConfig | None = None):
        self.config = config

    def make(
        self,
        df: pd.DataFrame,
        config: ExperimentConfig | None = None,
        feature_columns: list[str] | None = None,
        price_column: str | None = None,
        **kwargs: Any,
    ) -> TransformedEnv:
        """Create a TradingEnv environment wrapped for TorchRL.

        Args:
            df: DataFrame with both features and prices
            config: Optional experiment configuration
            feature_columns: List of columns to use as features (observations)
            price_column: Column to use as asset price
            **kwargs: Additional arguments for TradingEnv

        Returns:
            TransformedEnv: TorchRL-compatible environment
        """
        config = config or self.config
        reject_borrow_interest(
            getattr(getattr(config, "env", None), "borrow_interest_rate", 0.0)
        )

        # Observations should come only from feature pipeline outputs.
        if feature_columns is None:
            feature_columns = [
                col for col in df.columns.tolist() if str(col).startswith("feature_")
            ]
        # Pop explicit override kwargs before they leak into TradingEnv(**kwargs).
        include_position_feature_override = kwargs.pop("include_position_feature", None)
        obs_clip_override = kwargs.pop("obs_clip", None)
        # Explicit kwargs win (the builder passes them); otherwise fall back to
        # config.env so the public create_environment(df, config) path does not
        # silently drop them (#1064).
        env_cfg_defaults = getattr(config, "env", None)

        def _from_config(name: str, default: Any) -> Any:
            return (
                kwargs.pop(name)
                if name in kwargs
                else getattr(env_cfg_defaults, name, default)
            )

        action_penalty_lambda = float(_from_config("action_penalty_lambda", 0.0))
        action_penalty_type = _from_config(
            "action_penalty_type", ActionPenaltyType.QUADRATIC
        )
        legacy_bankruptcy_reward = bool(_from_config("legacy_bankruptcy_reward", False))
        execution_price = _from_config("execution_price", "mid")
        # The builder resolves latency from config and passes it explicitly;
        # fall back to resolving from config for direct callers.
        latency_ticks_override = kwargs.pop("latency_ticks", None)
        action_every_n_steps = int(_from_config("action_every_n_steps", 1) or 1)
        bid_column = _from_config("bid_column", "bid_px_00")
        ask_column = _from_config("ask_column", "ask_px_00")

        # Backward compatibility with legacy list-style parameter.
        legacy_price_columns = kwargs.pop("price_columns", None)
        if price_column is None and legacy_price_columns:
            if isinstance(legacy_price_columns, list) and legacy_price_columns:
                price_column = str(legacy_price_columns[0])
            elif isinstance(legacy_price_columns, str):
                price_column = legacy_price_columns

        if price_column is None and config is not None and hasattr(config, "env"):
            price_column = getattr(config.env, "price_column", None)

        if price_column is None:
            if "close" in df.columns:
                price_column = "close"
            elif "price" in df.columns:
                price_column = "price"
            else:
                raise ValueError(
                    "TradingEnv requires env.price_column (single string) or "
                    "a dataframe containing 'close'/'price' for fallback."
                )

        if price_column not in df.columns:
            raise ValueError(
                f"Price column '{price_column}' not found in dataframe columns."
            )
        price_columns = [price_column]

        include_position_feature = False
        if config is not None:
            env_config = getattr(config, "env", None)
            if env_config is not None:
                include_position_feature = bool(
                    getattr(env_config, "include_position_feature", False)
                )
        if include_position_feature_override is not None:
            include_position_feature = bool(include_position_feature_override)

        if include_position_feature and RUNTIME_POSITION_FEATURE not in feature_columns:
            feature_columns = [*feature_columns, RUNTIME_POSITION_FEATURE]

        # Checked after the runtime position feature is appended: an empty static
        # list is valid when the position is the only observation.
        if not feature_columns:
            raise ValueError(
                "No observation feature columns provided/found. "
                "Configure env.feature_columns with feature_* columns or include "
                "feature pipeline outputs in the dataframe."
            )

        non_feature_columns = [
            col for col in feature_columns if not str(col).startswith("feature_")
        ]
        if non_feature_columns:
            raise ValueError(
                "TradingEnv observations must use only feature_* columns. "
                f"Found non-feature columns in env.feature_columns: {non_feature_columns}"
            )

        runtime_feature_columns = [
            col for col in feature_columns if col in SUPPORTED_RUNTIME_FEATURES
        ]
        static_feature_columns = [
            col for col in feature_columns if col not in SUPPORTED_RUNTIME_FEATURES
        ]

        missing_feature_columns = sorted(set(static_feature_columns) - set(df.columns))
        if missing_feature_columns:
            raise ValueError(
                "Observation feature columns missing from dataframe: "
                f"{missing_feature_columns}"
            )

        # Extract environment parameters from config if available
        initial_cash = DEFAULT_INITIAL_PORTFOLIO_VALUE
        fee = 0.0
        reward_type = RewardType.LOG_RETURN
        reward_eta = 0.01
        reward_scale = 1.0
        if config is not None:
            env_config = getattr(config, "env", None)
            if env_config is not None:
                initial_cash = getattr(
                    env_config,
                    "initial_portfolio_value",
                    DEFAULT_INITIAL_PORTFOLIO_VALUE,
                )
                fee = getattr(env_config, "trading_fees", 0.0)
                reward_type = getattr(env_config, "reward_type", RewardType.LOG_RETURN)
                reward_eta = getattr(env_config, "reward_eta", 0.01)
                reward_scale = getattr(env_config, "reward_scale", 1.0)

        # Override with explicit kwargs
        initial_cash = kwargs.pop("cash", initial_cash)
        fee = kwargs.pop("fee", fee)
        reward_type = kwargs.pop("reward_type", reward_type)
        reward_eta = kwargs.pop("reward_eta", reward_eta)
        reward_scale = kwargs.pop("reward_scale", reward_scale)

        from trading_rl.rewards.registry import RewardRegistry

        reward = RewardRegistry.create(reward_type, eta=reward_eta, scale=reward_scale)
        logger.info(
            "reward reward_type={} eta={} scale={}",
            reward_type,
            reward_eta,
            reward_scale,
        )

        # Execution/observation latency. The streaming training env applies the
        # same shift in _build_inner_env; both call split_for_latency so the two
        # paths cannot diverge. Before this, evaluation silently ignored the
        # configured latency and scored every arm at zero delay.
        if latency_ticks_override is not None:
            latency_k = int(latency_ticks_override)
        elif config is not None and getattr(config, "env", None) is not None:
            latency_k = resolve_total_latency_ticks(
                config.env, df.index, warn_context="in-memory"
            )
        else:
            latency_k = 0
        df = _naive_utc_index(df)
        feature_source, price_source = split_for_latency(df, latency_k)
        if latency_k > 0:
            logger.info(
                "latency applied k={} rows: features rows[0..{}] filled at rows[{}..{}]",
                latency_k,
                len(df) - latency_k - 1,
                latency_k,
                len(df) - 1,
            )

        logger.info(
            "creating TradingEnv environment n_rows={} n_static_cols={} n_runtime_cols={} price_column={} fee={} latency_ticks={}",
            len(feature_source),
            len(static_feature_columns),
            len(runtime_feature_columns) if runtime_feature_columns else 0,
            price_column,
            fee,
            latency_k,
        )

        logger.trace("building stock contracts n_price_columns={}", len(price_columns))
        stocks = [Stock(col) for col in price_columns]
        action_space = _HoldAwareBoxPortfolio(stocks, low=-1.0, high=1.0)
        logger.trace("action space built low=-1.0 high=1.0")

        logger.trace("building CustomFeature n_static={}", len(static_feature_columns))
        features = [
            CustomFeature(
                static_feature_columns,
                feature_source[static_feature_columns],
                runtime_features=runtime_feature_columns,
                traded_contracts=stocks,
                observed_prices=(
                    feature_source[price_column] if latency_k > 0 else None
                ),
                observed_quotes=(
                    feature_source[[bid_column, ask_column]].set_axis(
                        ["bid", "ask"], axis=1
                    )
                    if latency_k > 0
                    and execution_price == "bid_ask"
                    and {bid_column, ask_column} <= set(feature_source.columns)
                    else None
                ),
            )
        ]
        logger.trace("CustomFeature built")

        logger.trace(
            "preparing price dataframe n_rows={} n_cols={}", len(df), len(price_columns)
        )
        broker_fees = BrokerFees(proportional=fee, fixed=0.0)

        logger.trace("constructing TradingEnv initial_cash={}", initial_cash)
        env_kwargs = dict(
            action_space=action_space,
            state=features,
            reward=reward,
            initial_cash=initial_cash,
            broker_fees=broker_fees,
            **kwargs,
        )
        if execution_price == "bid_ask":
            missing = [col for col in (bid_column, ask_column) if col not in df.columns]
            if missing:
                raise KeyError(
                    "execution_price='bid_ask' requires columns "
                    f"{bid_column!r} and {ask_column!r}; missing {missing}"
                )
            # Timeline from the observed frame; quotes from the shifted frame.
            transmitter = Transmitter(timesteps=feature_source.index)
            transmitter.add_events(
                [
                    EventNBBO(
                        time=ts,
                        contract=stocks[0],
                        bid_price=float(bid),
                        ask_price=float(ask),
                        bid_size=np.inf,
                        ask_size=np.inf,
                    )
                    for ts, bid, ask in zip(
                        feature_source.index,
                        price_source[bid_column],
                        price_source[ask_column],
                        strict=False,
                    )
                ]
            )
            env = FastTradingEnv(transmitter=transmitter, **env_kwargs)
        elif execution_price == "mid":
            prices = price_source[price_columns].copy()
            prices.columns = stocks
            logger.trace("price dataframe ready")
            env = FastTradingEnv(prices=prices, **env_kwargs)
        else:
            raise ValueError(
                "execution_price must be either 'mid' or 'bid_ask', "
                f"got {execution_price!r}"
            )
        logger.trace("TradingEnv constructed")
        if latency_k > 0:
            # Decision timestamp -> timestamp of the row the order is filled at,
            # so trade logs can report the real fill time (#1410).
            env.latency_fill_times = pd.Series(
                df.index[latency_k:], index=feature_source.index
            )

        obs_clip = None
        if config is not None:
            env_cfg = getattr(config, "env", None)
            if env_cfg is not None:
                obs_clip = getattr(env_cfg, "obs_clip", None)
        if obs_clip_override is not None:
            obs_clip = obs_clip_override

        logger.trace("wrapping with GymnasiumTradingEnvWrapper obs_clip={}", obs_clip)
        gym_env = GymnasiumTradingEnvWrapper(
            env,
            obs_clip=obs_clip,
            action_penalty_lambda=action_penalty_lambda,
            action_penalty_type=action_penalty_type,
            # Same cadence as HeldActionTransform: the env needs it to know which
            # steps are held so it can skip the rebalance.
            action_every_n_steps=action_every_n_steps,
            reward_scale=reward_scale,
            legacy_bankruptcy_reward=legacy_bankruptcy_reward,
            reward_type=reward_type,
        )

        logger.trace("wrapping with GymWrapper and transforms")
        wrapped_env = GymWrapper(gym_env)
        wrapped_env = TransformedEnv(
            wrapped_env,
            RenameTransform(in_keys=["CustomFeature"], out_keys=["observation"]),
        )
        wrapped_env = self._wrap_with_step_counter(wrapped_env)
        wrapped_env = _with_held_actions(wrapped_env, action_every_n_steps)
        logger.trace("env wrapping done")

        logger.info("create TradingEnv environment done")
        return wrapped_env


class StreamingTradingEnvXY(gym.Env):
    """Streaming tradingenv environment that loads episode windows from numpy memmaps.

    Rebuilds the inner ``tradingenv.TradingEnv`` on every ``reset()`` using a
    randomly sampled window so peak memory stays proportional to
    ``episode_length``, not the full dataset.

    Presents stable ``observation_space`` and ``action_space`` to TorchRL
    (determined by feature/price column count, not window size).

    Args:
        memmap_paths: Per-symbol memmap metadata from
            :func:`~trading_rl.data_loading.save_symbol_memmap`.
        episode_length: Rows per episode window.
        feature_columns: Static ``feature_*`` columns used as observations.
        price_column: Column used as the asset price.
        initial_cash: Starting portfolio value.
        fee: Proportional broker fee.
        reward_type: ``"log_return"`` or ``"differential_sharpe"``.
        reward_eta: DSR learning rate (only used when
            ``reward_type="differential_sharpe"``).
        runtime_feature_columns: Runtime-computed feature names (e.g.
            ``"feature_position"``).
    """

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}

    def __init__(
        self,
        memmap_paths: list[MemmapPaths],
        episode_length: int,
        feature_columns: list[str],
        price_column: str,
        initial_cash: float = DEFAULT_INITIAL_PORTFOLIO_VALUE,
        fee: float = 0.0,
        reward_type: str = RewardType.LOG_RETURN,
        reward_eta: float = 0.01,
        reward_scale: float = 1.0,
        runtime_feature_columns: list[str] | None = None,
        obs_clip: float | None = None,
        seed: int | None = None,
        dsr_persist_across_symbols: bool = False,
        action_penalty_lambda: float = 0.0,
        action_penalty_type: str | ActionPenaltyType = ActionPenaltyType.QUADRATIC,
        legacy_bankruptcy_reward: bool = False,
        execution_price: str = "mid",
        bid_column: str = "bid_px_00",
        ask_column: str = "ask_px_00",
        obs_latency: LatencyModel | None = None,
        exec_latency: LatencyModel | None = None,
        action_every_n_steps: int = 1,
    ) -> None:
        if not memmap_paths:
            raise ValueError("memmap_paths must contain at least one entry")

        self._memmap_paths = memmap_paths
        self._episode_length = episode_length
        self._symbol_queue: list[int] = []
        self._symbol_rng = np.random.default_rng(seed)
        self._feature_columns = feature_columns
        self._price_column = price_column
        self._initial_cash = initial_cash
        self._fee = fee
        self._reward_type = reward_type
        self._reward_eta = reward_eta
        self._reward_scale = reward_scale
        self._ruin_reward = ruin_reward(
            reward_type, float(reward_scale), legacy_bankruptcy_reward
        )
        self._runtime_feature_columns = runtime_feature_columns or []
        self._obs_clip = obs_clip
        self._dsr_persist_across_symbols = dsr_persist_across_symbols

        self._action_penalty_lambda = float(action_penalty_lambda)
        self._action_penalty_type = ActionPenaltyType(action_penalty_type)
        self._prev_action: float = 0.0
        # See GymnasiumTradingEnvWrapper.bankrupt.
        self.bankrupt = False
        if str(execution_price) not in ("mid", "bid_ask"):
            raise ValueError(
                "execution_price must be either 'mid' or 'bid_ask', "
                f"got {execution_price!r}"
            )
        self._execution_price = str(execution_price)
        self._bid_column = bid_column
        self._ask_column = ask_column
        self._obs_latency = obs_latency
        self._exec_latency = exec_latency
        self._throttle = ActionThrottle(action_every_n_steps)

        stocks = [Stock(price_column)]
        self.action_space = _HoldAwareBoxPortfolio(stocks, low=-1.0, high=1.0)
        n_obs = len(feature_columns) + len(self._runtime_feature_columns)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )
        self._inner_env: TradingEnv | None = None
        # FIFO queue of (final_nlv, n_steps) snapshotted at the end of each
        # completed episode, before reset() replaces _inner_env. A collector
        # batch can span more than one episode boundary, so this must be a
        # queue (not a single overwritten scalar) — _log_episode_stats pops
        # one entry per completed episode it logs, in completion order.
        self._episode_final_nlv_queue: list[tuple[float, int]] = []
        # FIFO queue of (symbol, start_ts, end_ts) snapshotted at the end of
        # each completed episode, before reset() overwrites
        # _current_episode_symbol/_start_ts/_end_ts with the next episode's
        # window. By the time _log_episode_stats runs (after the collector's
        # auto-reset on done), the live attributes already describe the NEXT
        # episode, not the one being logged -- mirrors _episode_final_nlv_queue
        # above for the same reason (a collector batch can span more than one
        # episode boundary).
        self._episode_context_queue: list[
            tuple[str | None, str | None, str | None]
        ] = []
        # Symbol name and timestamp range of the episode that just started.
        # Snapshotted on reset() so _log_episode_stats can report them.
        self._current_episode_symbol: str | None = None
        self._current_episode_start_ts: str | None = None
        self._current_episode_end_ts: str | None = None
        # Resolved latency row offset (obs + exec, the shift actually applied)
        # of the current episode and a FIFO of the offsets of completed
        # episodes, kept in lockstep with _episode_context_queue. A microsecond
        # latency is resolved against each window's own timestamps, so the
        # applied k varies by episode and can be 0 for a sub-gap delay (#1390);
        # recording it makes that visible in the training log.
        self._current_episode_latency_ticks: int = 0
        self._episode_latency_queue: list[int] = []
        # Warn once per env, not per episode: a sub-gap delay resolves to 0 on
        # nearly every window and would otherwise flood the log.
        self._warned_latency_vanished = False

        # DSR state management.
        # dsr_persist_across_symbols=False (default): one DifferentialSharpeRatio
        #   per symbol so A_t/B_t only accumulate within a single asset's episodes.
        # dsr_persist_across_symbols=True (legacy): a single shared object whose
        #   moments carry over even when the symbol changes between episodes.
        _is_dsr = RewardType(reward_type) == RewardType.DIFFERENTIAL_SHARPE
        if _is_dsr and dsr_persist_across_symbols:
            self._persistent_dsr: DifferentialSharpeRatio | None = (
                DifferentialSharpeRatio(eta=reward_eta, scale=reward_scale)
            )
            self._dsr_per_symbol: dict[str, DifferentialSharpeRatio] = {}
        elif _is_dsr:
            self._persistent_dsr = None
            self._dsr_per_symbol = {}
        else:
            self._persistent_dsr = None
            self._dsr_per_symbol = {}

    # ------------------------------------------------------------------
    # Checkpointing of cross-episode reward state
    # ------------------------------------------------------------------

    def dsr_state_dict(self) -> dict:
        """Return the DSR moments ``(A_t, B_t)`` that persist across episodes.

        The moments are carried between episodes on purpose, so a resumed run
        that starts them at zero re-enters the cold-start regime and emits a
        burst of clipped rewards (#1465). Values are plain floats so the dict
        survives ``torch.load(weights_only=True)``.
        """
        shared = self._persistent_dsr
        return {
            "per_symbol": {
                sym: [float(d.A_t), float(d.B_t)]
                for sym, d in self._dsr_per_symbol.items()
            },
            "shared": (
                [float(shared.A_t), float(shared.B_t)] if shared is not None else None
            ),
        }

    def load_dsr_state_dict(self, state: dict | None) -> None:
        """Restore moments saved by :meth:`dsr_state_dict`."""
        if not state or self._reward_type != RewardType.DIFFERENTIAL_SHARPE:
            return
        for sym, (a_t, b_t) in (state.get("per_symbol") or {}).items():
            dsr = self._dsr_per_symbol.setdefault(
                sym,
                DifferentialSharpeRatio(eta=self._reward_eta, scale=self._reward_scale),
            )
            dsr.A_t, dsr.B_t = float(a_t), float(b_t)
        shared = state.get("shared")
        if shared is not None and self._persistent_dsr is not None:
            self._persistent_dsr.A_t, self._persistent_dsr.B_t = (
                float(shared[0]),
                float(shared[1]),
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_reward(self, symbol: str = ""):
        if self._reward_type == RewardType.DIFFERENTIAL_SHARPE:
            if self._dsr_persist_across_symbols:
                # Legacy: single shared object, moments persist across all symbols.
                return self._persistent_dsr
            # Default: per-symbol object so A_t/B_t only reflect that asset.
            # Created on first encounter; moments cleared only at _prev_nlv reset.
            if symbol not in self._dsr_per_symbol:
                self._dsr_per_symbol[symbol] = DifferentialSharpeRatio(
                    eta=self._reward_eta, scale=self._reward_scale
                )
            return self._dsr_per_symbol[symbol]
        from trading_rl.rewards.registry import RewardRegistry

        return RewardRegistry.create(
            self._reward_type, eta=self._reward_eta, scale=self._reward_scale
        )

    def _load_window(self, file_idx: int, start: int) -> pd.DataFrame:
        mp = self._memmap_paths[file_idx]
        end = start + self._episode_length
        data_mm = np.load(mp.data_path, mmap_mode="r")
        index_mm = np.load(mp.index_path, mmap_mode="r")
        try:
            window_data = np.array(data_mm[start:end], dtype=np.float32)
            window_index = np.array(index_mm[start:end])
        finally:
            del data_mm, index_mm
        try:
            index = memmap_window_index(window_index)
        except (ValueError, OverflowError) as e:
            logger.warning(
                "Could not parse timestamps dtype={} error={}, using RangeIndex",
                window_index.dtype,
                e,
            )
            index = pd.RangeIndex(len(window_data))
        return pd.DataFrame(window_data, columns=mp.columns, index=index)

    def _build_inner_env(
        self,
        window_df: pd.DataFrame,
        symbol: str = "",
        reward: Any = None,
        total_latency_ticks: int = 0,
    ) -> FastTradingEnv:
        # Shared with TradingEnvXYFactory.make so the training and evaluation
        # paths apply an identical shift; see split_for_latency.
        feature_df, price_df = split_for_latency(
            _naive_utc_index(window_df), total_latency_ticks
        )

        stock = Stock(self._price_column)
        stocks = [stock]
        features = [
            CustomFeature(
                self._feature_columns,
                feature_df[self._feature_columns],
                runtime_features=self._runtime_feature_columns,
                traded_contracts=stocks,
                observed_prices=(
                    window_df[self._price_column].iloc[: len(feature_df)]
                    if total_latency_ticks > 0
                    else None
                ),
                observed_quotes=(
                    window_df[[self._bid_column, self._ask_column]]
                    .iloc[: len(feature_df)]
                    .set_axis(["bid", "ask"], axis=1)
                    if total_latency_ticks > 0
                    and self._execution_price == "bid_ask"
                    and {self._bid_column, self._ask_column} <= set(window_df.columns)
                    else None
                ),
            )
        ]
        common_kwargs = {
            "action_space": _HoldAwareBoxPortfolio(stocks, low=-1.0, high=1.0),
            "state": features,
            "reward": reward or self._make_reward(symbol),
            "initial_cash": self._initial_cash,
            "broker_fees": BrokerFees(proportional=self._fee, fixed=0.0),
        }

        use_bidask = self._execution_price == "bid_ask"
        fill_times = (
            pd.Series(window_df.index[total_latency_ticks:], index=feature_df.index)
            if total_latency_ticks > 0
            else None
        )
        if use_bidask and (
            self._bid_column not in price_df.columns
            or self._ask_column not in price_df.columns
        ):
            raise KeyError(
                f"execution_price='bid_ask' requires columns {self._bid_column!r} and "
                f"{self._ask_column!r} in the memmap data; found {list(price_df.columns)}"
            )
        if use_bidask:
            transmitter = Transmitter(timesteps=feature_df.index)
            bid_arr = price_df[self._bid_column].to_numpy(dtype=np.float64)
            ask_arr = price_df[self._ask_column].to_numpy(dtype=np.float64)
            transmitter.add_events(
                [
                    EventNBBO(
                        time=ts,
                        contract=stock,
                        bid_price=float(bid),
                        ask_price=float(ask),
                        bid_size=np.inf,
                        ask_size=np.inf,
                    )
                    for ts, bid, ask in zip(
                        feature_df.index, bid_arr, ask_arr, strict=False
                    )
                ]
            )
            inner = FastTradingEnv(transmitter=transmitter, **common_kwargs)
            inner.latency_fill_times = fill_times
            return inner

        prices = price_df[[self._price_column]].copy()
        prices.columns = pd.Index(stocks)
        inner = FastTradingEnv(prices=prices, **common_kwargs)
        inner.latency_fill_times = fill_times
        return inner

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def _next_symbol_idx(self) -> int:
        if not self._symbol_queue:
            # Only files long enough for a full window are ever queued. Drawing
            # from all files and counting skips made reset() raise "no symbol
            # has enough rows" whenever short files were drawn back to back
            # across a queue refill, although a valid file existed.
            order = [
                i
                for i, mp in enumerate(self._memmap_paths)
                if mp.n_rows >= self._episode_length
            ]
            if not order:
                raise RuntimeError(
                    f"No symbol files have enough rows for episode_length={self._episode_length}. "
                    "Reduce episode_length or provide longer data files."
                )
            self._symbol_rng.shuffle(order)
            self._symbol_queue = order
        idx = self._symbol_queue.pop()
        if self._memmap_paths[idx].n_rows < self._episode_length:
            # Stale entry (queue prefilled before episode_length was known).
            return self._next_symbol_idx()
        return idx

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._symbol_rng = np.random.default_rng(seed)
            self._symbol_queue = []
        # Snapshot the final NLV of the episode that just ended before we
        # replace _inner_env, and queue it. _log_episode_stats pops one
        # entry per completed episode, so episodes are matched to their own
        # NLV even when several complete within one collector batch.
        if self._inner_env is not None:
            # Queue the ending episode's symbol/date-range and final NLV
            # together, and only for an episode that took a step: the trainer
            # pops one entry from each queue per logged episode, so a reset
            # with no steps in between (seeding, spec checks, a resumed
            # collector) used to shift every later episode onto another's
            # symbol and dates.
            broker = self._inner_env.broker
            if (
                broker is not None
                and hasattr(broker, "track_record")
                and broker.track_record
            ):
                self._episode_context_queue.append(
                    (
                        self._current_episode_symbol,
                        self._current_episode_start_ts,
                        self._current_episode_end_ts,
                    )
                )
                self._episode_latency_queue.append(self._current_episode_latency_ticks)
                # The broker's NLV now, after the last step's price move;
                # the last record's context_post stops one move short. A
                # ruined account is booked at 0 (-100%), as evaluation does,
                # not at the broker's negative NLV (#1872).
                final_nlv = (
                    0.0
                    if self.bankrupt
                    else float(broker.net_liquidation_value(raise_if_broke=False))
                )
                self._episode_final_nlv_queue.append(
                    (final_nlv, len(broker.track_record))
                )
        if self._dsr_persist_across_symbols and self._persistent_dsr is not None:
            # Legacy mode: shared object — clear only _prev_nlv.
            self._persistent_dsr.reset(persist_moments=True)
        # New episode: forget the held action so the first step is a decision.
        self._throttle.reset()
        file_idx = self._next_symbol_idx()
        mp = self._memmap_paths[file_idx]
        max_start = mp.n_rows - self._episode_length
        # Use max_start + 1 to include final valid start position (numpy.integers is exclusive)
        start = int(self._symbol_rng.integers(0, max_start + 1))
        window_df = self._load_window(file_idx, start)
        # Snapshot symbol and date range for the new episode.
        self._current_episode_symbol = (
            mp.symbol or Path(mp.data_path).stem.split("_")[0]
        )
        if isinstance(window_df.index, pd.DatetimeIndex) and len(window_df) > 0:
            fmt = "%Y-%m-%dT%H:%M:%S"
            self._current_episode_start_ts = window_df.index[0].strftime(fmt)
            self._current_episode_end_ts = window_df.index[-1].strftime(fmt)
        else:
            self._current_episode_start_ts = None
            self._current_episode_end_ts = None
        # Per-symbol mode: clear _prev_nlv on the symbol's DSR object so the
        # new episode starts with a fresh NLV reference while moments persist.
        _dsr_to_restore: object | None = None
        _saved_moments: tuple[float, float] | None = None
        if (
            not self._dsr_persist_across_symbols
            and self._reward_type == RewardType.DIFFERENTIAL_SHARPE
        ):
            sym = self._current_episode_symbol
            if sym in self._dsr_per_symbol:
                dsr = self._dsr_per_symbol[sym]
                _saved_moments = (dsr.A_t, dsr.B_t)
                dsr.reset(persist_moments=True)  # clear only _prev_nlv
                _dsr_to_restore = dsr
        elif self._dsr_persist_across_symbols and self._persistent_dsr is not None:
            dsr = self._persistent_dsr
            _saved_moments = (dsr.A_t, dsr.B_t)
            dsr.reset(persist_moments=True)  # clear only _prev_nlv
            _dsr_to_restore = dsr
        k_obs = (
            self._obs_latency.resolve(self._symbol_rng, window_df.index)
            if self._obs_latency is not None
            else 0
        )
        k_exec = (
            self._exec_latency.resolve(self._symbol_rng, window_df.index)
            if self._exec_latency is not None
            else 0
        )
        total_k = k_obs + k_exec
        self._current_episode_latency_ticks = int(total_k)
        if not self._warned_latency_vanished:
            context = f"{self._current_episode_symbol} training episode"
            # Checked per model: two timed delays are merged into the obs model
            # by make_combined_latency_models, leaving exec None.
            for model, k_part in (
                (self._obs_latency, k_obs),
                (self._exec_latency, k_exec),
            ):
                if warn_if_timed_latency_vanished(
                    timed_latency_us(model), k_part, context=context, total_k=total_k
                ):
                    self._warned_latency_vanished = True
        self._inner_env = self._build_inner_env(
            window_df,
            symbol=self._current_episode_symbol,
            reward=_dsr_to_restore,
            total_latency_ticks=total_k,
        )
        obs = self._inner_env.reset()
        self.bankrupt = False
        # TradingEnv.reset() calls self._reward.reset() with no arguments, which
        # resets A_t/B_t to 0 regardless of persist_moments. Restore the saved
        # moments explicitly so cross-episode EMA continuity is preserved.
        if _dsr_to_restore is not None and _saved_moments is not None:
            _dsr_to_restore.A_t, _dsr_to_restore.B_t = _saved_moments
        self._prev_action = 0.0
        return self._extract_obs(obs), {}

    def _compute_action_penalty(self, action: float) -> float:
        # Scaled like the reward it is subtracted from (see the in-memory env).
        lam = self._action_penalty_lambda * self._reward_scale
        if lam == 0.0:
            return 0.0
        if self._action_penalty_type == ActionPenaltyType.QUADRATIC:
            return lam * float(action) ** 2
        if self._action_penalty_type == ActionPenaltyType.ABSOLUTE:
            return lam * abs(float(action))
        # CHANGE_QUADRATIC
        return lam * (float(action) - self._prev_action) ** 2

    def step(self, action):
        # Finite decision rate; same ActionThrottle the evaluation wrapper uses.
        held = self._throttle.next_is_held
        action = self._throttle.filter(action)
        action_val = float(np.asarray(action).flat[0])
        _set_hold_next(self._inner_env.action_space, held)
        try:
            obs, reward, done, info = self._inner_env.step(
                _no_trade_action(self._inner_env, action) if held else action
            )
        except EndOfEpisodeError:
            _raise_unless_bankrupt(self._inner_env)
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            penalty = self._compute_action_penalty(action_val)
            self._prev_action = 0.0
            self.bankrupt = True
            return obs, self._ruin_reward - penalty, True, False, {"bankrupt": True}
        penalty = self._compute_action_penalty(action_val)
        reward = float(reward) - penalty
        self._prev_action = action_val
        # Distinguish bankruptcy (terminated) from data exhaustion (truncated).
        if done:
            broker = getattr(self._inner_env, "broker", None)
            # raise_if_broke=False: this is a *detection* check — the default
            # raise_if_broke=True would raise EndOfEpisodeError exactly when
            # is_bankrupt should become True, making the check dead code.
            is_bankrupt = (
                broker is not None
                and broker.net_liquidation_value(raise_if_broke=False) <= 0
            )
            terminated = is_bankrupt
            truncated = not is_bankrupt
        else:
            terminated = False
            truncated = False
        return self._extract_obs(obs), reward, terminated, truncated, info

    def _extract_obs(self, obs) -> np.ndarray:
        # TradingEnv returns {"CustomFeature": array}; unwrap to flat array
        # to match the Box observation_space declared in __init__.
        if isinstance(obs, dict):
            obs = obs["CustomFeature"]
        if self._obs_clip is not None:
            obs = np.clip(obs, -self._obs_clip, self._obs_clip)
        return obs

    @property
    def broker(self):
        if self._inner_env is None:
            return None
        return self._inner_env.broker

    def render(self):
        if self._inner_env is not None:
            return self._inner_env.render()

    def close(self):
        if self._inner_env is not None:
            self._inner_env.close()


# Alias for backward compatibility
TradingEnvXYWrapper = TradingEnvXYFactory
