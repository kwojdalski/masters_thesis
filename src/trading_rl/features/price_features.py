"""Price-based features."""

import numpy as np
import pandas as pd

from trading_rl.features.base import Feature
from trading_rl.features.registry import register_feature
from trading_rl.features.utils import session_local


@register_feature("log_return")
class LogReturnFeature(Feature):
    """Log return feature: log(close_t / close_t-1).

    Captures price momentum and direction.
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1493)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute log returns."""
        # The log of a negative ratio is NaN, which fillna would read as no move.
        non_positive = df["close"] <= 0
        if non_positive.any():
            raise ValueError(
                f"log_return: non-positive close at {list(df.index[non_positive][:5])}"
            )
        ret = np.log(df["close"] / df["close"].shift(1))
        # -inf/inf (an infinite close) is a data anomaly,
        # not a "no move": left unguarded, the normalization pipeline's
        # inf-replace silently turns the largest possible price move into a
        # z-score of exactly 0.0, indistinguishable from "at the mean."
        non_finite = ret.notna() & ~np.isfinite(ret)
        if non_finite.any():
            raise ValueError(
                f"log_return: non-finite value(s) (close is infinite at the current "
                f"or previous row) at {list(ret.index[non_finite][:5])}"
            )
        return ret.fillna(0)


@register_feature("high")
class HighFeature(Feature):
    """High relative to close: (high / close) - 1.

    Captures intra-candle volatility to the upside.
    """

    def required_columns(self) -> list[str]:
        return ["high", "close"]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute high relative to close."""
        return (df["high"] / df["close"] - 1).fillna(0)


@register_feature("low")
class LowFeature(Feature):
    """Low relative to close: (low / close) - 1.

    Captures intra-candle volatility to the downside.
    """

    def required_columns(self) -> list[str]:
        return ["low", "close"]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute low relative to close."""
        return (df["low"] / df["close"] - 1).fillna(0)


@register_feature("trend")
class TrendFeature(Feature):
    """Cumulative price trend: close / initial_close.

    Captures long-term trend direction as price relative to episode start.
    Raw value is 1.0 at episode start, >1.0 for uptrend, <1.0 for downtrend.

    Resets at session boundaries (see detect_session_breaks), using the same
    session_break_threshold_hours as session-aware normalization. Without
    this, a single compute() call over a concatenated multi-split frame
    (as prepare_data() does for caching) would anchor every row to the very
    first row of the whole frame -- e.g. validation/test rows would be
    "relative to episode start" of the training split instead of their own.

    Normalization is controlled by FeatureConfig.normalization_method:
    - "none": raw ratio (e.g. 1.05 = +5% from start) — no look-ahead bias
    - "running": z-score via Welford's algorithm; causal (no look-ahead) only
      with reset_on_session_break=True, otherwise stats are frozen on the
      training frame like "global"
    - "rolling": causal rolling window z-score — no look-ahead bias
    - "global": StandardScaler fit on training data — mild look-ahead (train set only)

    Contiguous data has no time gap, so prepare_data() also passes the
    train/val/test start rows in ``df.attrs["episode_starts"]`` and the ratio
    restarts at 1.0 there (#1107). ``params.legacy_formula: true`` restores
    anchoring to the first row of the frame (session breaks only).
    """

    FORMULA_VERSION = 2

    def required_columns(self) -> list[str]:
        return ["close"]

    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute cumulative trend as price ratio relative to each session's start."""
        from trading_rl.features.utils import detect_session_breaks

        close = df["close"]
        session_starts = detect_session_breaks(
            df.index, threshold_hours=self.config.session_break_threshold_hours
        )
        if not self.config.params.get("legacy_formula", False):
            extra = df.attrs.get("episode_starts") or []
            session_starts = sorted(
                {*session_starts, *(int(i) for i in extra if 0 <= int(i) < len(df))}
            )
        result = pd.Series(index=close.index, dtype=float)
        for i, start_idx in enumerate(session_starts):
            end_idx = (
                session_starts[i + 1] if i + 1 < len(session_starts) else len(close)
            )
            session_close = close.iloc[start_idx:end_idx]
            result.iloc[start_idx:end_idx] = session_close / session_close.iloc[0]
        return result


@register_feature("simple_return")
class SimpleReturnFeature(Feature):
    """Simple return: close.pct_change().

    Alternative to log_return for those who prefer percentage changes.
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1493)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute simple returns."""
        return df["close"].pct_change().fillna(0)


@register_feature("rsi")
class RSIFeature(Feature):
    """Relative Strength Index (RSI).

    Momentum oscillator that measures speed and magnitude of price changes.
    Computed as ``100 * avg_gain / (avg_gain + avg_loss)``, which does not
    depend on the price scale. With no price change at all (both averages zero)
    RSI is neutral, 50, not 0 (extreme oversold); with gains but no losses it is
    100. ``params.legacy_formula: true`` restores the original
    ``avg_gain / (avg_loss + 1e-8)`` form, including the 0 for no change.
    """

    # 2: neutral 50 when both averages are zero (#930)
    # 3: no absolute epsilon, so decayed averages keep their ratio (#1770)
    FORMULA_VERSION = 3

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1493)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute RSI with configurable period using Wilder's exponential smoothing."""
        period = self.config.params.get("period", 14)

        # Calculate price changes
        delta = df["close"].diff()

        # Separate gains and losses
        gain = (delta.where(delta > 0, 0)).fillna(0)
        loss = (-delta.where(delta < 0, 0)).fillna(0)

        # Wilder's smoothing: alpha = 1/period
        avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

        if self.config.params.get("legacy_formula", False):
            rs = avg_gain / (avg_loss + 1e-8)
            rsi = 100 - (100 / (1 + rs))
        else:
            # An absolute epsilon outweighs Wilder averages that decay during a
            # flat stretch (or are small for a low-priced series) and drags RSI
            # to 0; the ratio form is scale-free and leaves only 0/0 undefined.
            total = avg_gain + avg_loss
            rsi = (100.0 * avg_gain / total.where(total > 0)).fillna(50.0)

        # Normalize to [-1, 1] range for consistency
        return (rsi - 50) / 50


@register_feature("return_lag")
class ReturnLagFeature(Feature):
    """Lagged return feature.

    Computes simple return for a column and shifts it by a specified lag.
    Useful for building autoregressive signals without leaking future data.
    """

    # 2: a zero previous value reads as 0.0 instead of +inf (#1912)
    FORMULA_VERSION = 2
    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1493)

    def __init__(self, config) -> None:
        """Reject lags that would place a future return on the current row.

        Raises:
            ValueError: If ``params.lag`` is below 1 (#1612) or fractional.
        """
        super().__init__(config)
        raw_lag = config.params.get("lag", 1)
        lag = int(raw_lag)
        if lag != float(raw_lag):
            raise ValueError(f"return_lag requires an integer lag, got {raw_lag}")
        # shift(-1) puts the t -> t+1 return on row t, the quantity the reward
        # pays at that step; look-ahead features must be opted into explicitly.
        if lag < 1:
            raise ValueError(f"return_lag requires lag >= 1, got {lag}")

    def required_columns(self) -> list[str]:
        column = self.config.params.get("column", "close")
        return [column]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute lagged simple return."""
        column = self.config.params.get("column", "close")
        lag = int(self.config.params.get("lag", 1))
        values = df[column].astype(float)
        prev = values.shift(1)
        # A zero previous value (volume, book sizes) has no defined return;
        # pct_change gave +inf there, which reached unnormalized observations,
        # crashed the global scaler and read as 0 under running/rolling. Treat
        # it as undefined like volume_change does.
        returns = (values / prev.where(prev != 0) - 1.0).fillna(0.0)
        return returns.shift(lag).fillna(0.0)
