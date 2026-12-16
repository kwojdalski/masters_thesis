"""Volatility-based features."""

import numpy as np
import pandas as pd

from trading_rl.features.base import Feature
from trading_rl.features.registry import register_feature
from trading_rl.features.utils import session_local


def _log_returns(df: pd.DataFrame, params: dict) -> pd.Series:
    """Log returns whose undefined first value stays NaN (#1494).

    A zero there is a fabricated observation that rolling statistics would
    count; NaN is skipped. ``params.legacy_session_formula: true`` restores the
    zero fill.
    """
    log_returns = np.log(df["close"] / df["close"].shift(1))
    if params.get("legacy_session_formula", False):
        return log_returns.fillna(0.0)
    return log_returns


@register_feature("realized_volatility")
class RealizedVolatilityFeature(Feature):
    """Rolling realized volatility from log returns.

    Parameters:
        window: Lookback window (default: 20)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1493)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        window = int(self.config.params.get("window", 20))
        log_returns = _log_returns(df, self.config.params)
        # Keep realized volatility in per-period units (not annualized).
        return log_returns.rolling(window=window, min_periods=1).std().fillna(0.0)


@register_feature("volatility_ratio")
class VolatilityRatioFeature(Feature):
    """Ratio of short-horizon to long-horizon realized volatility.

    Where the long-horizon volatility is undefined (fewer than two returns in
    the session) or zero (a fully flat window), the ratio is the neutral 1.0.

    Parameters:
        short_window: Short lookback window (default: 5)
        long_window: Long lookback window (default: 60)
        legacy_formula: divide by ``rv_long + 1e-8`` and fill undefined rows
            with 0, the calm extreme, instead of the neutral 1.0
    """

    FORMULA_VERSION = 2  # 2: neutral 1.0 where rv_long is undefined or 0 (#1769)
    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1493)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        short_window = int(self.config.params.get("short_window", 5))
        long_window = int(self.config.params.get("long_window", 60))
        if short_window <= 0 or long_window <= 0:
            raise ValueError("short_window and long_window must be > 0")
        if short_window >= long_window:
            raise ValueError("short_window must be < long_window")

        log_returns = _log_returns(df, self.config.params)
        rv_short = log_returns.rolling(window=short_window, min_periods=1).std()
        rv_long = log_returns.rolling(window=long_window, min_periods=1).std()
        if self.config.params.get("legacy_formula", False):
            return (rv_short / (rv_long + 1e-8)).fillna(0.0)
        # 0 would read as the calmest regime on rows where the ratio is
        # undefined; a flat short window inside a moving long one stays 0.
        return (rv_short / rv_long.where(rv_long > 0)).fillna(1.0)
