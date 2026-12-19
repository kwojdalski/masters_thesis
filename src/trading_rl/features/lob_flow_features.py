"""Order-flow and event-timing limit order book features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_rl.constants import MBOAction
from trading_rl.features.lob_common import LOBFeature, best_level_ofi, safe_divide
from trading_rl.features.registry import register_feature


@register_feature("ofi")
class OrderFlowImbalanceFeature(LOBFeature):
    """Best-level order flow imbalance."""

    FORMULA_VERSION = 2  # computed per session (#925)
    SESSION_LOCAL = True

    def required_columns(self) -> list[str]:
        return list(self._best_cols().values())

    def compute(self, df: pd.DataFrame) -> pd.Series:
        c = self._best_cols()
        return best_level_ofi(
            df,
            bid_price_col=c["bid_px"],
            ask_price_col=c["ask_px"],
            bid_size_col=c["bid_sz"],
            ask_size_col=c["ask_sz"],
        )


@register_feature("ofi_rolling")
class RollingOFIFeature(LOBFeature):
    """Rolling signed order-flow imbalance over a fixed tick window."""

    FORMULA_VERSION = 2  # computed per session (#925)
    SESSION_LOCAL = True

    def required_columns(self) -> list[str]:
        self._window_param(50)
        return list(self._best_cols().values())

    def compute(self, df: pd.DataFrame) -> pd.Series:
        c = self._best_cols()
        window = self._window_param(50)
        ofi = best_level_ofi(
            df,
            bid_price_col=c["bid_px"],
            ask_price_col=c["ask_px"],
            bid_size_col=c["bid_sz"],
            ask_size_col=c["ask_sz"],
        )
        return ofi.rolling(window=window, min_periods=1).sum()


@register_feature("queue_depletion")
class QueueDepletionFeature(LOBFeature):
    """Queue depletion rate at the best bid or ask.

    The share of the previous best queue that is gone: the size drop while the
    best price is unchanged, 1 when the price moved away from the mid (the
    queue was emptied), and 0 when it improved (a new queue, nothing depleted).
    ``params.legacy_formula: true`` restores the size-only version, which
    ignored the price and read an emptied queue as 0.
    """

    FORMULA_VERSION = 3  # 3: computed per session (#925)
    SESSION_LOCAL = True

    def _side(self) -> str:
        # A typo such as "asks" used to read the bid columns with the ask-side
        # price rule, silently inverting the feature (#1720).
        side = str(self._p("side", "bid")).strip().lower()
        if side not in ("bid", "ask"):
            raise ValueError(
                f"queue_depletion requires side='bid' or 'ask', got {side!r}"
            )
        return side

    def _sz_col(self) -> str:
        if self._side() == "ask":
            return self._p("ask_size_col", "ask_sz_00")
        return self._p("bid_size_col", "bid_sz_00")

    def _px_col(self) -> str:
        if self._side() == "ask":
            return self._p("ask_price_col", "ask_px_00")
        return self._p("bid_price_col", "bid_px_00")

    def required_columns(self) -> list[str]:
        if self._p("legacy_formula", False):
            return [self._sz_col()]
        return [self._sz_col(), self._px_col()]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        sz = df[self._sz_col()].astype(float)
        prev = sz.shift(1)
        same_level = safe_divide(np.maximum(prev - sz, 0.0), prev).fillna(0.0)
        if self._p("legacy_formula", False):
            return same_level
        px = df[self._px_col()].astype(float)
        move = px.diff()
        is_ask = self._side() == "ask"
        moved_away = move > 0 if is_ask else move < 0
        improved = move < 0 if is_ask else move > 0
        return same_level.mask(moved_away, 1.0).mask(improved, 0.0)


@register_feature("inter_event_time")
class InterEventTimeFeature(LOBFeature):
    """Log inter-event time between consecutive order book updates."""

    FORMULA_VERSION = 3  # 3: exact int64 ns gap, no float64 rounding (#1314)
    SESSION_LOCAL = True

    def required_columns(self) -> list[str]:
        return []

    def compute(self, df: pd.DataFrame) -> pd.Series:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("inter_event_time requires DataFrame with DatetimeIndex")
        # NaT is the minimum int64, so its difference overflows to a huge gap.
        if df.index.hasnans:
            raise ValueError("inter_event_time: index contains missing timestamps")
        # astype(int64) counts in the index's own unit; force nanoseconds.
        index_ns = np.asarray(df.index.as_unit("ns").astype(np.int64))
        if len(index_ns) == 0:
            return pd.Series(index=df.index, dtype=float)
        if self._p("legacy_formula", False):
            gap_ns = (
                pd.Series(index_ns, index=df.index, dtype=float)
                .diff()
                .fillna(0.0)
                .clip(lower=0.0)
            )
        else:
            # Difference in int64 first: epoch ns (~1.8e18) exceeds float64's
            # exact integer range, so casting before diff() rounds to 256 ns.
            gap_ns = (
                pd.Series(np.diff(index_ns, prepend=index_ns[0]), index=df.index)
                .clip(lower=0)
                .astype(float)
            )
        return np.log1p(gap_ns)


@register_feature("cancel_to_trade_ratio")
class CancelToTradeRatioFeature(LOBFeature):
    """Rolling cancel-to-trade ratio.

    A window with cancels but no trades reads as its cancel count (the ratio
    with one trade) rather than 0, which is also the no-cancel value and made
    the feature drop to its minimum exactly where cancellations dominate.
    ``params.legacy_formula: true`` restores the 0.
    """

    FORMULA_VERSION = 3  # 3: computed per session (#925)
    SESSION_LOCAL = True

    def required_columns(self) -> list[str]:
        self._window_param(200)
        return [self._p("action_col", "action")]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        action_col = self._p("action_col", "action")
        window = self._window_param(200)
        action = df[action_col].astype(str)
        cancels = (action == MBOAction.CANCEL).astype(float)
        trades = (action == MBOAction.TRADE).astype(float)
        rolling_cancels = cancels.rolling(window=window, min_periods=1).sum()
        rolling_trades = trades.rolling(window=window, min_periods=1).sum()
        if self._p("legacy_formula", False):
            return safe_divide(rolling_cancels, rolling_trades)
        return rolling_cancels / rolling_trades.clip(lower=1.0)


@register_feature("ofi_multilevel")
class MultiLevelOFIFeature(LOBFeature):
    """Multi-level order flow imbalance."""

    FORMULA_VERSION = 2  # computed per session (#925)
    SESSION_LOCAL = True

    def required_columns(self) -> list[str]:
        n = self._levels("levels", 3)
        bpp = self._p("bid_price_prefix", "bid_px_")
        app = self._p("ask_price_prefix", "ask_px_")
        bsp = self._p("bid_size_prefix", "bid_sz_")
        asp = self._p("ask_size_prefix", "ask_sz_")
        return [
            col
            for i in range(n)
            for col in (
                f"{bpp}{i:02d}",
                f"{app}{i:02d}",
                f"{bsp}{i:02d}",
                f"{asp}{i:02d}",
            )
        ]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        n = self._levels("levels", 3)
        bpp = self._p("bid_price_prefix", "bid_px_")
        app = self._p("ask_price_prefix", "ask_px_")
        bsp = self._p("bid_size_prefix", "bid_sz_")
        asp = self._p("ask_size_prefix", "ask_sz_")

        ofi_total = pd.Series(0.0, index=df.index)
        for i in range(n):
            bid_px = df[f"{bpp}{i:02d}"].astype(float)
            ask_px = df[f"{app}{i:02d}"].astype(float)
            bid_sz = df[f"{bsp}{i:02d}"].astype(float)
            ask_sz = df[f"{asp}{i:02d}"].astype(float)

            prev_bid_px = bid_px.shift(1)
            prev_ask_px = ask_px.shift(1)
            prev_bid_sz = bid_sz.shift(1)
            prev_ask_sz = ask_sz.shift(1)

            bid_up = bid_px > prev_bid_px
            bid_same = bid_px == prev_bid_px
            bid_down = bid_px < prev_bid_px

            bid_event = pd.Series(0.0, index=df.index)
            bid_event[bid_up] = bid_sz[bid_up]
            bid_event[bid_same] = (bid_sz - prev_bid_sz)[bid_same]
            bid_event[bid_down] = -prev_bid_sz[bid_down]

            ask_down = ask_px < prev_ask_px
            ask_same = ask_px == prev_ask_px
            ask_up = ask_px > prev_ask_px

            ask_event = pd.Series(0.0, index=df.index)
            ask_event[ask_down] = ask_sz[ask_down]
            ask_event[ask_same] = (ask_sz - prev_ask_sz)[ask_same]
            ask_event[ask_up] = -prev_ask_sz[ask_up]

            ofi_total += bid_event - ask_event

        ofi_total.iloc[0] = 0.0
        return ofi_total


@register_feature("trade_arrival_rate")
class TradeArrivalRateFeature(LOBFeature):
    """Rolling trade arrival rate."""

    FORMULA_VERSION = 2  # computed per session (#925)
    SESSION_LOCAL = True

    def required_columns(self) -> list[str]:
        self._window_param(100)
        return [self._p("action_col", "action")]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        action_col = self._p("action_col", "action")
        window = self._window_param(100)
        trades = (df[action_col].astype(str) == MBOAction.TRADE).astype(float)
        return trades.rolling(window=window, min_periods=1).sum()


@register_feature("ofi_autocorrelation")
class OFIAutocorrelationFeature(LOBFeature):
    """Rolling autocorrelation of order flow imbalance.

    Reads 0 until the window holds at least ``max(window // 2, 10)``
    observations: a lag-1 correlation of two or three pairs is exactly +-1.
    ``params.window`` must be at least 10 (#1721).
    ``params.legacy_formula: true`` restores the 2-observation warm-up and
    accepts any window.
    """

    FORMULA_VERSION = 3  # 3: no autocorrelation from a handful of pairs (#1162)
    SESSION_LOCAL = True
    MIN_WINDOW = 10

    def _window(self) -> int:
        window = int(self._p("window", 50))
        # A window of 2 has one pair (undefined, filled to 0) and a window of
        # 3 has two (always +-1), so small windows yield a constant or a sign
        # bit for every row, not only in the warm-up (#1721).
        if window < self.MIN_WINDOW and not self._p("legacy_formula", False):
            raise ValueError(
                f"ofi_autocorrelation needs params.window >= {self.MIN_WINDOW}, "
                f"got {window} (a lag-1 correlation of fewer pairs is +-1 or "
                "undefined)"
            )
        return window

    def required_columns(self) -> list[str]:
        self._window()
        return list(self._best_cols().values())

    def compute(self, df: pd.DataFrame) -> pd.Series:
        c = self._best_cols()
        window = self._window()
        ofi = best_level_ofi(
            df,
            bid_price_col=c["bid_px"],
            ask_price_col=c["ask_px"],
            bid_size_col=c["bid_sz"],
            ask_size_col=c["ask_sz"],
        )
        if self._p("legacy_formula", False):
            min_periods = 2
        else:
            min_periods = max(window // 2, self.MIN_WINDOW)
        return (
            ofi.rolling(window=window, min_periods=min_periods)
            .apply(
                lambda x: x.autocorr(lag=1) if len(x) >= 2 else 0.0,
                raw=False,
            )
            .fillna(0.0)
        )
