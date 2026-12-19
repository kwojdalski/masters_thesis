"""Portfolio return extraction helpers for evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from logger import get_logger
from trading_rl.constants import EnvBackend, RewardType

logger = get_logger(__name__)


class ReturnKind(StrEnum):
    """Semantic type for a numeric financial path."""

    SIMPLE = "simple"
    LOG = "log"
    CUMULATIVE_LOG = "cumulative_log"
    EQUITY = "equity"


@dataclass(frozen=True)
class ReturnSeries:
    """A return/equity path with explicit compounding semantics.

    ``includes_initial`` means ``values[0]`` is the pre-first-step baseline.
    It is meaningful for cumulative log and equity paths.
    """

    values: np.ndarray
    kind: ReturnKind
    name: str = "strategy"
    includes_initial: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "values",
            np.asarray(self.values, dtype=float).reshape(-1),
        )
        object.__setattr__(self, "kind", ReturnKind(self.kind))

    def to_simple(self) -> ReturnSeries:
        """Convert to per-step simple returns."""
        if self.kind == ReturnKind.SIMPLE:
            return self
        if self.kind == ReturnKind.LOG:
            return ReturnSeries(np.expm1(self.values), ReturnKind.SIMPLE, self.name)
        if self.kind == ReturnKind.CUMULATIVE_LOG:
            return self.to_log().to_simple()
        if self.kind == ReturnKind.EQUITY:
            if self.values.size < 2:
                return ReturnSeries(
                    np.array([], dtype=float), ReturnKind.SIMPLE, self.name
                )
            if not self.includes_initial:
                raise ValueError(
                    "equity ReturnSeries must include the initial value to convert to returns"
                )
            return ReturnSeries(
                self.values[1:] / self.values[:-1] - 1.0,
                ReturnKind.SIMPLE,
                self.name,
            )
        raise ValueError(f"Unsupported return kind: {self.kind}")

    def to_log(self) -> ReturnSeries:
        """Convert to per-step log returns."""
        if self.kind == ReturnKind.LOG:
            return self
        if self.kind == ReturnKind.CUMULATIVE_LOG:
            cumulative = (
                self.values if self.includes_initial else np.r_[0.0, self.values]
            )
            return ReturnSeries(np.diff(cumulative), ReturnKind.LOG, self.name)
        simple = self.to_simple().values
        return ReturnSeries(np.log1p(simple), ReturnKind.LOG, self.name)

    def to_cumulative_log(self, *, include_initial: bool = False) -> ReturnSeries:
        """Convert to cumulative log returns."""
        if self.kind == ReturnKind.CUMULATIVE_LOG:
            cumulative = self.values
            if self.includes_initial and cumulative.size:
                # Returns are measured from the baseline, which may be nonzero.
                cumulative = cumulative - cumulative[0]
            if include_initial and not self.includes_initial:
                cumulative = np.r_[0.0, cumulative]
            elif not include_initial and self.includes_initial:
                cumulative = cumulative[1:] if cumulative.size else cumulative
            return ReturnSeries(
                cumulative,
                ReturnKind.CUMULATIVE_LOG,
                self.name,
                includes_initial=include_initial,
            )

        cumulative = np.cumsum(self.to_log().values)
        if include_initial:
            cumulative = np.r_[0.0, cumulative]
        return ReturnSeries(
            cumulative,
            ReturnKind.CUMULATIVE_LOG,
            self.name,
            includes_initial=include_initial,
        )

    def to_equity(self, initial_value: float = 1.0) -> ReturnSeries:
        """Convert to an equity/value path including the initial value."""
        if not (np.isfinite(initial_value) and initial_value > 0):
            raise ValueError(
                f"initial_value must be finite and > 0, got {initial_value}"
            )
        if self.kind == ReturnKind.EQUITY:
            if self.includes_initial and self.values.size > 0 and self.values[0] != 0:
                scale = initial_value / self.values[0]
                return ReturnSeries(
                    self.values * scale,
                    ReturnKind.EQUITY,
                    self.name,
                    includes_initial=self.includes_initial,
                )
            return self
        cumulative = self.to_cumulative_log(include_initial=True).values
        return ReturnSeries(
            initial_value * np.exp(cumulative),
            ReturnKind.EQUITY,
            self.name,
            includes_initial=True,
        )


@dataclass(frozen=True)
class RewardSeries:
    """RL reward stream; only log-return rewards can become returns."""

    values: np.ndarray
    reward_type: str
    name: str = "strategy"
    # Per-step bankruptcy flags. Every env here terminates only on ruin, so pass
    # the rollout's ("next", "terminated"). The reward alone cannot tell: the
    # gym_trading_env penalty of -1 is also a valid log return (#1989).
    ruined: Sequence[bool] | np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "values",
            np.asarray(self.values, dtype=float).reshape(-1),
        )

    def to_return_series(self) -> ReturnSeries:
        if self.reward_type != RewardType.LOG_RETURN:
            raise ValueError(
                f"reward_type={self.reward_type!r} is a shaped reward, not a return"
            )
        if self.ruined is not None and np.any(self.ruined):
            # BankruptcyPenaltyWrapper writes the ruin penalty into the reward
            # stream of a gym_trading_env step whose portfolio fell to zero or
            # below. Read as a log return it is only -63%; a ruined account
            # lost everything, so count that step as -100% (#1346).
            simple = np.expm1(self.values)
            simple[np.asarray(self.ruined, dtype=bool).reshape(-1)] = -1.0
            return ReturnSeries(simple, ReturnKind.SIMPLE, self.name)
        return ReturnSeries(self.values, ReturnKind.LOG, self.name)


def is_anytrading_backend(backend: Any) -> bool:
    """Whether this is one of the gym_anytrading backends."""
    return str(backend).lower() in {
        EnvBackend.GYM_ANYTRADING_FOREX,
        EnvBackend.GYM_ANYTRADING_STOCKS,
    }


def discrete_indices_to_positions(
    indices: Any, positions: list[int] | None, backend: Any = None
) -> np.ndarray | None:
    """Positions held for discrete action indices, or None when not mappable.

    gym_anytrading fixes its own encoding (0 = short, 1 = long) whatever
    env.positions lists, so indexing positions would read long as flat for
    [-1, 0, 1] and short as flat for [0, 1]. Other backends index positions.
    """
    idx_f = np.asarray(indices, dtype=float).reshape(-1)
    idx = idx_f.astype(int)
    if idx_f.size == 0 or not np.array_equal(idx_f, idx):
        return None
    if is_anytrading_backend(backend):
        if np.all((idx == 0) | (idx == 1)):
            return np.where(idx == 0, -1.0, 1.0)
        return None
    if positions and np.all((0 <= idx) & (idx < len(positions))):
        return np.asarray(positions, dtype=float)[idx]
    return None


def _find_attribute(env: Any, name: str, max_depth: int = 12) -> Any | None:
    """First non-None attribute *name* down a TorchRL/gymnasium wrapper stack."""
    for _ in range(max_depth):
        value = vars(env).get(name) if hasattr(env, "__dict__") else None
        if value is not None:
            return value
        inner = getattr(env, "_env", None) or getattr(env, "env", None)
        if inner is None or inner is env:
            return None
        env = inner
    return None


def first_traded_row(env: Any) -> int:
    """Rows an environment consumes as its first observation before trading.

    gym_anytrading starts after one observation window. Benchmarks have to start
    there too, or they describe other prices than the agent's.
    """
    return int(_find_attribute(env, "_start_tick") or 0)


def extract_anytrading_return_series(env: Any, n_steps: int) -> ReturnSeries | None:
    """Portfolio value path tracked by AnyTradingLogReturnWrapper."""
    values = _find_attribute(env, "portfolio_values")
    if values is None or len(values) < 2:
        return None
    return ReturnSeries(
        np.asarray(values[: n_steps + 1], dtype=float),
        ReturnKind.EQUITY,
        name="strategy",
        includes_initial=True,
    )


def holds_static_shares(backend: Any) -> bool:
    """Whether a held position on this backend is a fixed share count.

    gym_trading_env trades only when the chosen position changes, so a held
    short keeps its opening share count and its exposure drifts with price.
    tradingenv and gym_anytrading keep a held position at constant exposure.
    """
    return str(backend).lower() in {
        EnvBackend.GYM_TRADING_DISCRETE,
        EnvBackend.GYM_TRADING_CONTINUOUS,
    }


def is_broker_backend(backend: Any) -> bool:
    """Whether strategy returns of this backend come from broker values."""
    return str(backend).lower() == EnvBackend.TRADINGENV


def align_benchmark_to_broker_returns(benchmark_returns: np.ndarray) -> np.ndarray:
    """Shift a benchmark to the step at which the broker records the same move.

    The broker's value is read when it rebalances, so the price move following
    action ``t`` shows up in strategy return ``t + 1`` and return 0 is only the
    entry cost. Pairing that with an unshifted benchmark compares different price
    moves: an always-long agent got a beta near 0 on one-step bars.
    """
    benchmark_returns = np.asarray(benchmark_returns, dtype=float)
    return (
        np.r_[0.0, benchmark_returns[:-1]]
        if benchmark_returns.size
        else (benchmark_returns)
    )


def align_benchmark_to_flat_start(benchmark_returns: np.ndarray) -> np.ndarray:
    """Zero the first benchmark return for an agent that starts flat.

    AnyTradingLogReturnWrapper starts each episode flat, so strategy return 0
    earns no price move and return ``t`` holds move ``t`` only from ``t = 1``.
    A benchmark that keeps move 0 covers one more price move than the agent,
    and an always-long agent would trail buy-and-hold by that bar (#1646).
    """
    benchmark_returns = np.asarray(benchmark_returns, dtype=float)
    return (
        np.r_[0.0, benchmark_returns[1:]]
        if benchmark_returns.size
        else benchmark_returns
    )


def _find_broker(env, max_depth: int = 8):
    """Traverse a TorchRL env stack to find the tradingenv broker.

    Different env topologies use either ._env (TransformedEnv) or .env
    (TorchRL GymWrapper) to reference the next layer, so both are tried.
    Returns the broker object or None if not found.
    """
    obj = env
    for _ in range(max_depth):
        if hasattr(obj, "broker"):
            broker = obj.broker
            if broker is not None:
                return broker
        next_obj = getattr(obj, "_env", None) or getattr(obj, "env", None)
        if next_obj is None or next_obj is obj:
            break
        obj = next_obj
    return None


def _find_env_attr(env, name: str, max_depth: int = 8):
    """Like ``_find_broker`` but for an arbitrary attribute on the env stack."""
    obj = env
    for _ in range(max_depth):
        value = getattr(obj, name, None)
        if value is not None:
            return value
        next_obj = getattr(obj, "_env", None) or getattr(obj, "env", None)
        if next_obj is None or next_obj is obj:
            break
        obj = next_obj
    return None


def extract_tradingenv_return_series(env: Any, n_steps: int) -> ReturnSeries | None:
    """Extract the TradingEnv broker NLV path as an equity ReturnSeries."""
    broker = _find_broker(env)
    if broker is None:
        logger.debug("cannot find tradingenv broker in env stack")
        return None
    if not hasattr(broker, "track_record") or len(broker.track_record) == 0:
        logger.debug("broker has no track_record or it's empty")
        return None

    nlv_values = []
    max_records = min(n_steps, len(broker.track_record))
    for i in range(max_records):
        record = broker.track_record[i]
        if (
            i == 0
            and hasattr(record, "context_pre")
            and hasattr(record.context_pre, "nlv")
        ):
            nlv_values.append(float(record.context_pre.nlv))
        if hasattr(record, "context_post") and hasattr(record.context_post, "nlv"):
            nlv_values.append(float(record.context_post.nlv))
        else:
            logger.warning("track record missing context_post.nlv")
            return None

    # tradingenv raises EndOfEpisodeError on the step that wipes out the
    # account before recording it, so the track record ends at the last
    # solvent mark. Book that step as a -100% move (equity 0), or a ruined
    # agent is scored with the small loss it had before ruin (#1851). Capped
    # at n_steps + 1 values like a normal path: a ruin on the final requested
    # step replaces that step's mark.
    bankrupt = bool(_find_env_attr(env, "bankrupt"))
    if bankrupt and nlv_values:
        nlv_values = [*nlv_values[:n_steps], 0.0]

    if len(nlv_values) < 2:
        logger.debug("insufficient nlv values count={}", len(nlv_values))
        return None

    nlv_array = np.asarray(nlv_values, dtype=float)
    if bankrupt:
        if np.any(nlv_array[:-1] <= 0):
            logger.warning("nlv path contains non-positive values; dropping series")
            return None
    elif np.any(nlv_array <= 0):
        logger.warning("nlv path contains non-positive values; dropping series")
        return None
    if not np.all(np.isfinite(nlv_array)):
        n_inf = int(np.sum(~np.isfinite(nlv_array)))
        logger.warning(
            "nlv path contains {} non-finite value(s) (likely cross-symbol price jump in val_df); dropping series",
            n_inf,
        )
        return None

    logger.trace(
        "nlv extracted n_values={} start={:.4f} end={:.4f}",
        len(nlv_values),
        nlv_values[0],
        nlv_values[-1],
    )
    return ReturnSeries(
        np.asarray(nlv_values, dtype=float),
        ReturnKind.EQUITY,
        name="strategy",
        includes_initial=True,
    )


def cross_validate_nlv(
    rollout,
    broker_nlv: np.ndarray,
    prices: np.ndarray,
    price_column: str = "close",
) -> tuple[float, np.ndarray]:
    """Compare broker NLV against NLV recomputed from rollout actions and prices.

    Uses the formula:
      NLV[0] = NLV[1] = broker_nlv[0]    (initial cash; the entry step has no price move)
      NLV[t+2] = NLV[t+1] * (1 + actions[t] * (prices[t+1] / prices[t] - 1))  for t in [0, n-1)

    The broker NLV path is [pre_0, post_0, post_1, ...] and the broker marks
    the move following action t only at the next rebalance (post_{t+1}), one
    entry later than a naive recomputation (see
    ``align_benchmark_to_broker_returns``).

    Requires prices to have at least n + 1 elements (the caller provides
    benchmark_series.iloc[:max_steps + 1]).

    Returns:
        max_abs_error: max absolute difference between broker and recomputed NLV.
        recomputed: the manually-computed NLV array (length = n_steps + 1).
    """
    import torch

    action_tensor = rollout.get("action", None)
    if not isinstance(action_tensor, torch.Tensor):
        return float("nan"), np.array([])

    actions = action_tensor.detach().cpu().numpy().reshape(-1)  # [n_steps]
    n = len(actions)
    initial_cash = float(broker_nlv[0])

    recomputed = np.empty(n + 1, dtype=float)
    recomputed[0] = initial_cash
    if n:
        recomputed[1] = initial_cash
    for t in range(0, n - 1):
        price_return = prices[t + 1] / prices[t] - 1.0
        recomputed[t + 2] = recomputed[t + 1] * (1.0 + float(actions[t]) * price_return)

    actual = np.asarray(broker_nlv[: n + 1], dtype=float)
    max_err = float(np.max(np.abs(actual - recomputed)))
    return max_err, recomputed


def extract_tradingenv_returns(env, n_steps):
    """Extract cumulative log returns from TradingEnv broker.

    Backward-compatible wrapper. New code should prefer
    :func:`extract_tradingenv_return_series`.
    """
    series = extract_tradingenv_return_series(env, n_steps)
    if series is None:
        return None
    return series.to_cumulative_log(include_initial=True).values


def extract_trade_log(env: Any) -> pd.DataFrame | None:
    """Extract all individual trades from a TradingEnv broker as a DataFrame.

    Walks ``broker.track_record`` and flattens every ``Trade`` object into
    one row, augmented with the NLV before and after the rebalancing that
    contained it.

    Returns ``None`` if no broker is found or the track record is empty.
    """
    broker = _find_broker(env)
    if broker is None:
        logger.debug("cannot find tradingenv broker in env stack")
        return None
    if not hasattr(broker, "track_record") or len(broker.track_record) == 0:
        logger.debug("broker has no track_record or it's empty")
        return None

    # Under latency the trade carries the decision timestamp but the row t+k
    # quotes; expose the real fill timestamp next to it (#1410).
    fill_times = _find_env_attr(env, "latency_fill_times")

    rows = []
    for i in range(len(broker.track_record)):
        rebalancing = broker.track_record[i]
        trades = getattr(rebalancing, "trades", None) or []
        nlv_pre = (
            float(rebalancing.context_pre.nlv)
            if (
                hasattr(rebalancing, "context_pre")
                and hasattr(rebalancing.context_pre, "nlv")
            )
            else float("nan")
        )
        nlv_post = (
            float(rebalancing.context_post.nlv)
            if (
                hasattr(rebalancing, "context_post")
                and hasattr(rebalancing.context_post, "nlv")
            )
            else float("nan")
        )
        for trade in trades:
            rows.append(
                {
                    "rebalancing_index": i,
                    "time": getattr(trade, "time", None),
                    "fill_time": (
                        fill_times.get(getattr(trade, "time", None))
                        if fill_times is not None
                        else getattr(trade, "time", None)
                    ),
                    "contract": str(getattr(trade, "contract", "")),
                    "quantity": float(getattr(trade, "quantity", float("nan"))),
                    "acq_price": float(getattr(trade, "acq_price", float("nan"))),
                    "bid_price": float(getattr(trade, "bid_price", float("nan"))),
                    "ask_price": float(getattr(trade, "ask_price", float("nan"))),
                    "notional": float(getattr(trade, "notional", float("nan"))),
                    "cost_of_cash": float(getattr(trade, "cost_of_cash", float("nan"))),
                    "cost_of_commissions": float(
                        getattr(trade, "cost_of_commissions", float("nan"))
                    ),
                    "cost_of_spread": float(
                        getattr(trade, "cost_of_spread", float("nan"))
                    ),
                    "nlv_pre": nlv_pre,
                    "nlv_post": nlv_post,
                }
            )

    if not rows:
        logger.debug(
            "track_record has {} rebalancings but no trades", len(broker.track_record)
        )
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if "time" in df.columns:
        # Broker times keep their own timezone; forcing UTC would shift them.
        df["time"] = pd.to_datetime(df["time"], errors="coerce")  # timezone kept
    return df
