"""Shared helpers for limit order book feature families."""

from __future__ import annotations

import functools
import itertools
from typing import ClassVar

import pandas as pd

from trading_rl.constants import MBOAction, MBOSide
from trading_rl.features.base import Feature


def safe_divide(
    numerator: pd.Series,
    denominator: pd.Series,
    fill: float = 0.0,
) -> pd.Series:
    """Divide two Series, returning `fill` wherever denominator is zero."""
    result = pd.Series(fill, index=numerator.index, dtype=float)
    mask = denominator.notna() & (denominator != 0)
    result[mask] = numerator[mask] / denominator[mask]
    return result


def _per_session(compute):
    """Run ``compute`` on each trading session separately.

    Diffs, lags and rolling windows computed over a multi-day frame carry the
    previous session into the next: the overnight gap became one tick of
    "velocity" and yesterday's flow stayed in the rolling window.
    ``params.legacy_formula: true`` computes over the whole frame as before.
    """

    @functools.wraps(compute)
    def wrapper(self, df: pd.DataFrame) -> pd.Series:
        if (
            self._p("legacy_formula", False)
            or not isinstance(df.index, pd.DatetimeIndex)
            or len(df) < 2
        ):
            return compute(self, df)
        from trading_rl.features.utils import detect_session_breaks

        threshold = self._session_threshold_hours()
        bounds = [*detect_session_breaks(df.index, threshold), len(df)]
        if len(bounds) <= 2:
            return compute(self, df)
        return pd.concat(
            [
                compute(self, df.iloc[a:b])
                for a, b in itertools.pairwise(bounds)
                if a < b
            ]
        )

    return wrapper


class LOBFeature(Feature):
    """Base class for LOB features with convenience helpers.

    A subclass that sets ``SESSION_LOCAL = True`` has its ``compute`` run per
    trading session (see ``_per_session``).
    """

    SESSION_LOCAL: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("SESSION_LOCAL") and "compute" in cls.__dict__:
            cls.compute = _per_session(cls.__dict__["compute"])

    def _p(self, key: str, default):
        """Shorthand for self.config.params.get(key, default)."""
        return self.config.params.get(key, default)

    def _levels(self, key: str, default: int, minimum: int = 1) -> int:
        """Read an integer level count from params and enforce a minimum.

        Too few levels used to pass column validation and then yield a
        constant 0 or an unrelated AttributeError (#1722).

        Raises
        ------
        ValueError
            If ``params.<key>`` is below *minimum*.
        """
        n = int(self._p(key, default))
        if n < minimum:
            raise ValueError(
                f"{self.config.feature_type}: params.{key} must be >= {minimum}, "
                f"got {n}"
            )
        return n

    def _window_param(self, default: int, minimum: int = 1) -> int:
        """Read ``params.window`` and enforce a minimum.

        A window below 1 passed pipeline construction and then crashed the
        first fit with a pandas error naming neither feature nor parameter
        (#1785).

        Raises
        ------
        ValueError
            If ``params.window`` is below *minimum*.
        """
        return self._levels("window", default, minimum)

    def _session_threshold_hours(self) -> float:
        """Session gap: a feature-level param wins, else the FeatureConfig field.

        The normaliser, trend and cache key all use the config field, so the
        per-session features must agree with them.
        """
        override = self._p("session_break_threshold_hours", None)
        if override is None:
            override = self.config.session_break_threshold_hours
        hours = float(override)
        if not hours > 0:
            raise ValueError(
                f"{self.config.feature_type}: session_break_threshold_hours "
                f"must be > 0, got {hours}"
            )
        return hours

    def _best_cols(self) -> dict[str, str]:
        """Resolve the canonical 4-column best-level names from params."""
        return {
            "bid_px": self._p("bid_price_col", "bid_px_00"),
            "ask_px": self._p("ask_price_col", "ask_px_00"),
            "bid_sz": self._p("bid_size_col", "bid_sz_00"),
            "ask_sz": self._p("ask_size_col", "ask_sz_00"),
        }

    def _trade_cols(self) -> tuple[str, str, str]:
        """Resolve trade-tape column names (action, side, size) from params."""
        return (
            self._p("action_col", "action"),
            self._p("side_col", "side"),
            self._p("size_col", "size"),
        )

    def _mid(self, df: pd.DataFrame, bid_col: str, ask_col: str) -> pd.Series:
        """Compute simple midpoint from bid and ask columns."""
        return (df[bid_col].astype(float) + df[ask_col].astype(float)) / 2.0


def impact_price_side(
    px_cols: list[str],
    sz_cols: list[str],
    df: pd.DataFrame,
    notional: pd.Series,
    *,
    legacy_formula: bool = False,
) -> pd.Series:
    """Walk one side of the order book for each row, consuming up to `notional`."""
    n_levels = len(px_cols)
    remaining = notional.copy()
    wsum = pd.Series(0.0, index=df.index, dtype=float)
    cumvol = pd.Series(0.0, index=df.index, dtype=float)

    for i in range(n_levels):
        px = df[px_cols[i]].astype(float)
        sz = df[sz_cols[i]].astype(float)
        notl = px * sz

        mask = remaining < notl
        clipped_sz = sz.copy()
        clipped_sz[mask] = remaining[mask] / px[mask]

        spent = px * clipped_sz
        if not legacy_formula:
            filled = remaining <= 1e-12
            clipped_sz = clipped_sz.mask(filled, 0.0)
            spent = spent.mask(filled, 0.0)
        wsum += spent
        cumvol += clipped_sz
        remaining -= spent

        if (remaining <= 1e-12).all():
            break

    return safe_divide(wsum, cumvol)


def best_level_ofi(
    df: pd.DataFrame,
    *,
    bid_price_col: str,
    ask_price_col: str,
    bid_size_col: str,
    ask_size_col: str,
) -> pd.Series:
    """Compute best-level order flow imbalance from consecutive snapshots.

    Follows Cont et al. (2014): full queue size for price-change events,
    delta for same-price events, negative prior size for price retreats.
    """
    bid_px = df[bid_price_col].astype(float)
    ask_px = df[ask_price_col].astype(float)
    bid_sz = df[bid_size_col].astype(float)
    ask_sz = df[ask_size_col].astype(float)
    prev_bid_px = bid_px.shift(1)
    prev_ask_px = ask_px.shift(1)
    prev_bid_sz = bid_sz.shift(1)
    prev_ask_sz = ask_sz.shift(1)

    bid_event = pd.Series(0.0, index=df.index)
    bid_event[bid_px > prev_bid_px] = bid_sz[bid_px > prev_bid_px]
    bid_event[bid_px == prev_bid_px] = (bid_sz - prev_bid_sz)[bid_px == prev_bid_px]
    bid_event[bid_px < prev_bid_px] = -prev_bid_sz[bid_px < prev_bid_px]

    ask_event = pd.Series(0.0, index=df.index)
    ask_event[ask_px < prev_ask_px] = ask_sz[ask_px < prev_ask_px]
    ask_event[ask_px == prev_ask_px] = (ask_sz - prev_ask_sz)[ask_px == prev_ask_px]
    ask_event[ask_px > prev_ask_px] = -prev_ask_sz[ask_px > prev_ask_px]

    ofi = (bid_event - ask_event).fillna(0.0)
    ofi.iloc[0] = 0.0
    return ofi


def split_trade_flow(
    df: pd.DataFrame,
    *,
    action_col: str,
    side_col: str,
    size_col: str,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Split trade tape into trade mask plus signed buy/sell volume series."""
    action = df[action_col].astype(str)
    side = df[side_col].astype(str)
    size = df[size_col].astype(float)
    is_trade = action == MBOAction.TRADE

    buy_vol = pd.Series(0.0, index=df.index, dtype=float)
    sell_vol = pd.Series(0.0, index=df.index, dtype=float)
    buy_vol[is_trade & (side == MBOSide.BID)] = size[is_trade & (side == MBOSide.BID)]
    sell_vol[is_trade & (side == MBOSide.ASK)] = size[is_trade & (side == MBOSide.ASK)]
    return is_trade.astype(float), buy_vol, sell_vol
