"""Gymnasium wrapper for stateful reward functions with automatic reset."""

import gymnasium as gym
import numpy as np

from trading_rl.rewards import _RUIN_GROWTH_FLOOR, ruin_reward


def _float64_prices(base: gym.Env) -> np.ndarray:
    """The library's price array, rebuilt in float64.

    gym_anytrading's ``_process_data`` casts Close to float32, whose spacing
    at a price of 60,000 is about a cent, so returns computed from it are off
    by up to 22% per step against the float64 benchmarks (#1854). Sliced the
    same way the library slices it; falls back to its array if that fails.
    """
    library_prices = np.asarray(base.prices, dtype=np.float64)
    try:
        start = base.frame_bound[0] - base.window_size
        prices = base.df.loc[:, "Close"].to_numpy(dtype=np.float64)
        prices = prices[start : base.frame_bound[1]]
    except (AttributeError, KeyError, TypeError, ValueError):
        return library_prices
    if len(prices) != len(library_prices):
        return library_prices
    return prices


class AnyTradingLogReturnWrapper(gym.Wrapper):
    """Mark a gym_anytrading position to market at every step.

    The library pays its own reward only when the position flips, as a price
    difference times 10,000, and its ``total_profit`` ignores one side of the
    market on forex. Neither is a return, yet evaluation compounds log_return
    rewards as if they were. This wrapper returns the per-step log return of a
    portfolio that is fully long or fully short, and publishes its value as
    ``info["portfolio_valuation"]`` for stateful rewards.

    An action is filled at the price it is followed by, as in the library, so
    the position held before the action earns the step's price move.

    The library resets to a short position, but the agent has not chosen it.
    The wrapper therefore starts each episode flat: the first step earns
    nothing and the first entry pays ``fee`` once, whichever side is picked, so
    a long agent no longer pays a flip fee an always-short agent never pays
    (#1468). A later flip pays ``2 * fee``.

    A step that wipes out the account (growth <= 0) ends the episode with
    value 0 and ``info["bankrupt"] = True``, as tradingenv and gym_trading_env
    do; the library itself would keep trading on nothing (#1852).

    Each finished episode's final value, ``initial_value`` times its growth,
    is queued in ``_episode_final_nlv_queue`` as ``(value, n_steps)`` on the
    next reset, as the tradingenv wrappers do. The collector's auto-reset
    clears ``portfolio_values`` before the trainer logs the episode, so without
    the queue the DSR reward had no value to log (#1873).
    """

    def __init__(
        self, env: gym.Env, trading_fees: float = 0.0, initial_value: float = 1.0
    ):
        super().__init__(env)
        self.trading_fees = float(trading_fees)
        self.initial_value = float(initial_value)
        # Built on reset: the library's prices exist once the env is set up.
        self._prices: np.ndarray | None = None
        self._value = 1.0
        self._held = 0.0  # signed exposure carried into the next step
        # Value path of the current episode, read by the evaluation.
        self.portfolio_values = [self._value]
        self._episode_final_nlv_queue: list[tuple[float, int]] = []

    def reset(self, **kwargs):
        # Only for an episode that took a step: a reset with no steps in between
        # (seeding, spec checks) would otherwise shift every later entry.
        if len(self.portfolio_values) > 1:
            self._episode_final_nlv_queue.append(
                (self.initial_value * self._value, len(self.portfolio_values) - 1)
            )
        obs, info = self.env.reset(**kwargs)
        if self._prices is None:
            self._prices = _float64_prices(self.env.unwrapped)
        self._value = 1.0
        self._held = 0.0
        self.portfolio_values = [self._value]
        return obs, {**info, "portfolio_valuation": self._value}

    def step(self, action):
        base = self.env.unwrapped
        held = self._held
        previous_price = float(self._prices[base._current_tick])

        obs, _reward, terminated, truncated, info = self.env.step(action)

        price = float(self._prices[base._current_tick])
        growth = 1.0 + held * (price / previous_price - 1.0)
        new_held = 1.0 if base._position.value == 1 else -1.0
        # Fee on the traded fraction: 1 for the first entry, 2 for a flip.
        growth -= abs(new_held - held) * self.trading_fees
        self._held = new_held
        if growth <= 0.0:
            self._value = 0.0
            self.portfolio_values.append(self._value)
            info = {**info, "portfolio_valuation": self._value, "bankrupt": True}
            return obs, ruin_reward("log_return"), True, False, info
        # Guard the log against a growth that rounds to a tiny positive value.
        growth = max(growth, _RUIN_GROWTH_FLOOR)
        self._value *= growth
        self.portfolio_values.append(self._value)
        info = {**info, "portfolio_valuation": self._value}
        return obs, float(np.log(growth)), terminated, truncated, info


def apply_anytrading_reward(
    base_env: gym.Env,
    reward_type: str,
    *,
    eta: float,
    scale: float,
    trading_fees: float = 0.0,
    initial_value: float = 1.0,
) -> gym.Env:
    """Give a gym_anytrading env the configured reward instead of its own.

    ``initial_value`` is the capital the queued final episode values are
    expressed in; pass ``env.initial_portfolio_value`` so training logs them
    in the same units as the other backends.
    """
    from trading_rl.constants import RewardType
    from trading_rl.rewards.registry import RewardRegistry

    # Validate early: without this a typo like "log-return" would train on DSR.
    RewardRegistry.create(reward_type)
    env = AnyTradingLogReturnWrapper(
        base_env, trading_fees=trading_fees, initial_value=initial_value
    )
    if reward_type == RewardType.LOG_RETURN:
        if scale != 1.0:
            raise ValueError(
                "env.reward_scale is not supported with reward_type='log_return' on "
                "gym_anytrading backends. Use the tradingenv backend to scale rewards."
            )
        return env
    return StatefulRewardWrapper(
        env, reward_fn=DifferentialSharpeRatioAnyTrading(eta=eta, scale=scale)
    )


class StatefulRewardWrapper(gym.Wrapper):
    """Wrapper that manages stateful reward functions and calls reset() on env reset.

    This allows using stateful reward functions (like DSR) with gym_anytrading
    or gym_trading_env, which normally only support simple functions.

    The wrapper:
    1. Intercepts env.reset() calls and resets the reward function
    2. Intercepts env.step() calls and uses the custom reward function
    3. Works with any Gymnasium-compatible environment

    Example:
        >>> dsr_reward = DifferentialSharpeRatioAnyTrading(eta=0.01)
        >>> base_env = gym.make("forex-v0", df=df)
        >>> env = StatefulRewardWrapper(base_env, reward_fn=dsr_reward)
        >>> # Now dsr_reward.reset() is called automatically on env.reset()
    """

    def __init__(self, env: gym.Env, reward_fn):
        """Initialize wrapper with stateful reward function.

        Args:
            env: Base Gymnasium environment
            reward_fn: Callable reward function that:
                - Has a reset() method for state initialization
                - Can be called with history dict to compute reward
                - Example: DifferentialSharpeRatioAnyTrading instance
        """
        super().__init__(env)
        self.reward_fn = reward_fn

        # Validate that reward_fn has reset() method
        if not hasattr(reward_fn, "reset"):
            raise ValueError(
                f"reward_fn must have a reset() method. "
                f"Got {type(reward_fn).__name__} without reset()"
            )

    def reset(self, **kwargs):
        """Reset environment and reward function state."""
        obs, info = self.env.reset(**kwargs)

        # Reset reward function state
        self.reward_fn.reset()

        return obs, info

    def step(self, action):
        """Take step and use custom reward function."""
        obs, _reward, terminated, truncated, info = self.env.step(action)

        # Replace reward with custom reward function
        # gym_anytrading exposes _get_info() method
        if info.get("bankrupt") and isinstance(self.env, AnyTradingLogReturnWrapper):
            # DSR scores a zero valuation as 0.0, so ruin would cost nothing;
            # pay the DSR floor as the other backends do (#1852).
            custom_reward = ruin_reward(
                "differential_sharpe",
                getattr(self.reward_fn, "scale", 1.0),
                clip_reward=getattr(self.reward_fn, "clip_reward", 10.0),
            )
        elif isinstance(self.env, AnyTradingLogReturnWrapper):
            # Two values, so DSR's first call can seed _prev_nlv with the
            # reset value instead of dropping the first step's return.
            custom_reward = float(
                self.reward_fn({"portfolio_valuation": self.env.portfolio_values[-2:]})
            )
        elif hasattr(self.env.unwrapped, "_get_info"):
            # gym_anytrading pattern
            history = self.env.unwrapped._get_info()
            custom_reward = float(self.reward_fn(history))
        elif "history" in info:
            # Direct history in info
            custom_reward = float(self.reward_fn(info["history"]))
        elif hasattr(self.env.unwrapped, "history"):
            # Direct history attribute
            history = self.env.unwrapped.history
            custom_reward = float(self.reward_fn(history))
        else:
            raise RuntimeError(
                f"StatefulRewardWrapper: cannot access trading history from "
                f"{type(self.env.unwrapped).__name__}. DSR reward cannot be computed. "
                "Ensure the environment exposes _get_info(), info['history'], or .history."
            )

        return obs, custom_reward, terminated, truncated, info


class DifferentialSharpeRatioAnyTrading:
    """DSR reward function compatible with gym_anytrading and gym_trading_env.

    This is a callable class that:
    - Maintains state (A_t, B_t, prev_nlv) across steps
    - Has reset() method for automatic reset via StatefulRewardWrapper
    - Computes DSR using the Moody & Saffell (2001) formula

    Usage with StatefulRewardWrapper:
        >>> dsr = DifferentialSharpeRatioAnyTrading(eta=0.01)
        >>> env = gym.make("forex-v0", df=df)
        >>> env = StatefulRewardWrapper(env, reward_fn=dsr)
        >>> # Now dsr.reset() is called automatically on env.reset()
    """

    def __init__(
        self,
        eta: float = 0.01,
        epsilon: float = 1e-20,
        clip_reward: float | None = 10.0,
        persist_moments: bool = False,
        scale: float = 1.0,
    ):
        """Initialize DSR reward function.

        Args:
            eta: EMA learning rate (controls adaptation speed)
            epsilon: Small constant for numerical stability
            clip_reward: Clamp the DSR output to [-clip_reward, clip_reward] before
                scaling. Defaults to 10.0. Early in each episode the variance EMA
                is near zero, so the denominator collapses to epsilon and raw DSR
                can reach O(1e6); clipping prevents gradient explosions. Set to
                None to disable.
            persist_moments: If True, keep A_t and B_t across episode boundaries
                (only _prev_nlv is cleared on reset). Useful for streaming
                training where episodes are short windows of continuous market
                data and zeroing the EMA every reset forces unnecessary re-warmup.
                Mirrors the same parameter on DifferentialSharpeRatio (tradingenv).
            scale: Multiplicative factor applied after clipping (default 1.0).
                Use e.g. 1000.0 to amplify the reward signal for optimisers that
                expect larger gradient magnitudes.
        """
        if not 0 < eta < 1:
            raise ValueError(f"eta must be in (0, 1), got {eta}")
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")

        self.eta = eta
        self.epsilon = epsilon
        self.clip_reward = clip_reward
        self.persist_moments = persist_moments
        self.scale = scale

        # Internal state - reset on each episode
        self.A_t = 0.0  # EMA of returns (mean)
        self.B_t = 0.0  # EMA of squared returns (second moment)
        self._prev_nlv = None

    def reset(
        self, persist_moments: bool | None = None
    ) -> "DifferentialSharpeRatioAnyTrading":
        """Reset state for new episode.

        Args:
            persist_moments: If True, keep A_t and B_t across episode boundaries.
                If None (default), falls back to the value set at construction time.
        """
        keep = self.persist_moments if persist_moments is None else persist_moments
        if not keep:
            self.A_t = 0.0
            self.B_t = 0.0
        self._prev_nlv = None
        return self

    def __call__(self, history: dict) -> float:
        """Calculate DSR reward from trading history.

        Args:
            history: Dictionary with portfolio history
                Must contain 'portfolio_valuation' with current and previous NLV

        Returns:
            Differential Sharpe Ratio for current step
        """
        # Extract current portfolio value.
        # gym_anytrading (stocks/forex) doesn't track portfolio_valuation; it
        # exposes total_profit (a wealth-factor starting at 1.0) which serves
        # as a NLV proxy. Fall back to that before raising.
        try:
            nlv_now = history["portfolio_valuation", -1]
        except (KeyError, TypeError) as err:
            if "portfolio_valuation" in history:
                nlv_now = history["portfolio_valuation"][-1]
            elif "total_profit" in history:
                val = history["total_profit"]
                nlv_now = val[-1] if isinstance(val, list | tuple) else float(val)
            else:
                keys = list(history.keys()) if hasattr(history, "keys") else "N/A"
                raise KeyError(
                    f"DifferentialSharpeRatioAnyTrading: 'portfolio_valuation' not found "
                    f"in history (type={type(history).__name__}, keys={keys}). "
                    "Cannot compute DSR reward. Check environment history format."
                ) from err

        valid_prev = self._prev_nlv is None or (
            np.isfinite(self._prev_nlv) and self._prev_nlv > 0
        )
        valid_now = np.isfinite(nlv_now) and nlv_now > 0

        if not valid_now:
            return 0.0

        # First step: use the valuation before it (gym_trading_env records the
        # reset value), so R_1 and the entry fee reach the EMAs; otherwise
        # just store the current value.
        if self._prev_nlv is None:
            try:
                prev = history["portfolio_valuation", -2]
            except Exception:
                # Plain dict of lists (anytrading) rather than a HistoryTracker.
                try:
                    prev = history["portfolio_valuation"][-2]
                except Exception:
                    prev = None
            if not isinstance(prev, int | float | np.number):
                prev = None
            if prev is None or not (np.isfinite(prev) and prev > 0):
                self._prev_nlv = nlv_now
                return 0.0
            self._prev_nlv = prev
            valid_prev = True

        # Calculate log return
        if valid_prev:
            R_t = float(np.log(nlv_now / self._prev_nlv))
        else:
            self._prev_nlv = nlv_now
            return 0.0

        # Calculate DSR using OLD EMA values (t-1)
        # This matches Moody & Saffell (2001) formula
        delta_A = R_t - self.A_t  # ΔA_t = R_t - A_{t-1}
        delta_B = R_t**2 - self.B_t  # ΔB_t = R_t^2 - B_{t-1}

        # D_t = (B_{t-1} * ΔA_t - A_{t-1} * ΔB_t / 2) / (B_{t-1} - A_{t-1}^2)^(3/2)
        variance = self.B_t - self.A_t**2  # Var = B_{t-1} - A_{t-1}^2
        # Clamp to non-negative: floating-point drift can give slightly negative
        # variance, and Python raises ValueError on negative ** 1.5.
        denominator = max(variance, 0.0) ** 1.5 + self.epsilon
        dsr = (self.B_t * delta_A - self.A_t * delta_B / 2) / denominator

        # NOW update EMAs for next step
        self.A_t = (1 - self.eta) * self.A_t + self.eta * R_t
        self.B_t = (1 - self.eta) * self.B_t + self.eta * (R_t**2)

        # Update prev_nlv for next step
        self._prev_nlv = nlv_now

        if self.clip_reward is not None:
            dsr = float(np.clip(dsr, -self.clip_reward, self.clip_reward))
        return float(dsr * self.scale)
