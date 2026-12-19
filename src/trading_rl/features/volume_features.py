"""Volume-based features."""

import numpy as np
import pandas as pd

from trading_rl.features.base import Feature
from trading_rl.features.registry import register_feature
from trading_rl.features.utils import session_local


@register_feature("log_volume")
class LogVolumeFeature(Feature):
    """Log-transformed volume: log1p(volume).

    Log transform handles the heavy right tail of volume distribution.
    log1p = log(1 + x) handles zero volumes safely.
    """

    def required_columns(self) -> list[str]:
        return ["volume"]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute log-transformed volume."""
        return np.log1p(df["volume"])


@register_feature("volume_change")
class VolumeChangeFeature(Feature):
    """Volume change: (volume_t / volume_t-1) - 1.

    Captures changes in trading activity.
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1493)

    def required_columns(self) -> list[str]:
        return ["volume"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute volume change; zero prior volume has no defined ratio."""
        volume = df["volume"].astype(float)
        prev = volume.shift(1)
        # Zero prior volume makes the ratio undefined. Substituting 1 for the
        # denominator (the previous behaviour) turned the result into the raw
        # volume level, e.g. 4999 for a 0 -> 5000 step.
        change = pd.Series(0.0, index=volume.index, dtype=float)
        mask = prev.notna() & (prev != 0)
        change[mask] = volume[mask] / prev[mask] - 1.0
        return change


@register_feature("volume_ma_ratio")
class VolumeMAFeature(Feature):
    """Volume relative to moving average.

    Detects unusual trading activity relative to recent history. Where the
    moving average is zero the ratio is undefined and reads the neutral 0.

    Parameters:
        window: Lookback window for the moving average (default: 20)
        legacy_formula: divide by ``volume_ma + 1e-8``, which gives the
            extreme -1 for a zero-volume bar whose average is also zero
    """

    FORMULA_VERSION = 2  # 2: neutral 0 where the moving average is 0 (#1767)
    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1493)

    def required_columns(self) -> list[str]:
        return ["volume"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute volume relative to its moving average."""
        window = self.config.params.get("window", 20)

        volume_ma = df["volume"].rolling(window=window, min_periods=1).mean()
        if self.config.params.get("legacy_formula", False):
            return (df["volume"] / (volume_ma + 1e-8) - 1).fillna(0)
        # 0 / (0 + eps) - 1 = -1 claimed "far below average" for a bar that
        # is exactly at its (zero) average; leave 0/0 undefined, then neutral.
        return (df["volume"] / volume_ma.where(volume_ma > 0) - 1).fillna(0.0)


@register_feature("amihud_illiquidity")
class AmihudIlliquidityFeature(Feature):
    """Amihud Illiquidity: |Return| / Volume.

    Measures price impact per unit of volume (dollar volume proxy).
    High values indicate thin, illiquid markets.

    Parameters:
        window: Rolling window for smoothing (default: 1, i.e., instantaneous)
        legacy_formula: divide by ``volume + 1e-8``, which turns a zero-volume
            bar with any price move into a ~1e8 * |r| outlier; the default
            leaves zero-volume bars out (0.0, or skipped by the rolling mean)
    """

    FORMULA_VERSION = 2

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1493)

    def required_columns(self) -> list[str]:
        return ["close", "volume"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute Amihud illiquidity."""
        window = int(self.config.params.get("window", 1))

        # Absolute log return
        # The undefined first return stays NaN so the rolling mean skips it
        # (#1494); the pin restores the zero observation.
        legacy_session = self.config.params.get("legacy_session_formula", False)
        abs_log_return = np.abs(np.log(df["close"] / df["close"].shift(1)))
        if legacy_session:
            abs_log_return = abs_log_return.fillna(0.0)

        # Basic illiquidity: |r| / Vol
        if self.config.params.get("legacy_formula", False):
            illiquidity = abs_log_return / (df["volume"] + 1e-8)
            if window > 1:
                illiquidity = illiquidity.rolling(window=window, min_periods=1).mean()
            return illiquidity if legacy_session else illiquidity.fillna(0.0)

        # Undefined without volume; NaN lets the rolling mean skip the bar and
        # fillna keeps the row (the pipeline drops NaN rows).
        illiquidity = abs_log_return / df["volume"].where(df["volume"] > 0)
        if window > 1:
            illiquidity = illiquidity.rolling(window=window, min_periods=1).mean()
        return illiquidity.fillna(0.0)


@register_feature("relative_volume")
class RelativeVolumeFeature(Feature):
    """Relative Volume (RVOL): Volume / Average Volume.

    Identifies breakout sessions where activity is significantly higher
    than the recent baseline.

    Where the average volume is zero the ratio is undefined and reads the
    neutral 1.

    Parameters:
        window: Lookback window for average (default: 20)
        legacy_formula: divide by ``avg_volume + 1e-8``, which gives the
            extreme 0 for a zero-volume bar whose average is also zero
    """

    FORMULA_VERSION = 2  # 2: neutral 1 where the average volume is 0 (#1767)
    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1493)

    def required_columns(self) -> list[str]:
        return ["volume"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute relative volume."""
        window = int(self.config.params.get("window", 20))

        avg_volume = df["volume"].rolling(window=window, min_periods=1).mean()
        if self.config.params.get("legacy_formula", False):
            rvol = df["volume"] / (avg_volume + 1e-8)
        else:
            rvol = df["volume"] / avg_volume.where(avg_volume > 0)

        return rvol.fillna(1.0)
