"""TA-Lib technical analysis features.

This module provides 20 popular technical indicators from TA-Lib library.
All features are automatically normalized using z-score unless specified otherwise.

Categories:
- Trend: SMA, EMA, WMA, DEMA, TEMA
- Momentum: RSI, MACD, MOM, ROC, CMO, WILLR, CCI
- Volatility: ATR, NATR, BBANDS
- Volume: OBV, AD, ADOSC
- Trend Strength: ADX, AROON

Every indicator is computed on each trading session separately, so the first
bars of a session never see the previous session's bars or the overnight gap
(#1611); ``params.legacy_session_formula: true`` restores the whole-frame
computation.
"""

import numpy as np
import pandas as pd
import talib

from trading_rl.features.base import Feature
from trading_rl.features.registry import register_feature
from trading_rl.features.utils import session_local


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    """Column as float64: TA-Lib rejects other dtypes (e.g. int64 volume)."""
    return df[name].to_numpy(dtype=np.float64)


# =============================================================================
# TREND INDICATORS
# =============================================================================


@register_feature("sma")
class SMAFeature(Feature):
    """Simple Moving Average.

    Parameters:
        period: Lookback period (default: 20)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 20)
        sma = talib.SMA(_col(df, "close"), timeperiod=period)
        # Return as ratio to close for stationarity
        return pd.Series(sma / _col(df, "close") - 1, index=df.index).fillna(0)


@register_feature("ema")
class EMAFeature(Feature):
    """Exponential Moving Average.

    Parameters:
        period: Lookback period (default: 20)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 20)
        ema = talib.EMA(_col(df, "close"), timeperiod=period)
        # Return as ratio to close for stationarity
        return pd.Series(ema / _col(df, "close") - 1, index=df.index).fillna(0)


@register_feature("wma")
class WMAFeature(Feature):
    """Weighted Moving Average.

    Parameters:
        period: Lookback period (default: 20)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 20)
        wma = talib.WMA(_col(df, "close"), timeperiod=period)
        return pd.Series(wma / _col(df, "close") - 1, index=df.index).fillna(0)


@register_feature("dema")
class DEMAFeature(Feature):
    """Double Exponential Moving Average.

    Parameters:
        period: Lookback period (default: 20)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 20)
        dema = talib.DEMA(_col(df, "close"), timeperiod=period)
        return pd.Series(dema / _col(df, "close") - 1, index=df.index).fillna(0)


@register_feature("tema")
class TEMAFeature(Feature):
    """Triple Exponential Moving Average.

    Parameters:
        period: Lookback period (default: 20)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 20)
        tema = talib.TEMA(_col(df, "close"), timeperiod=period)
        return pd.Series(tema / _col(df, "close") - 1, index=df.index).fillna(0)


# =============================================================================
# MOMENTUM INDICATORS
# =============================================================================


@register_feature("talib_rsi")
class TALibRSIFeature(Feature):
    """Relative Strength Index (TA-Lib version).

    Parameters:
        period: Lookback period (default: 14)
        legacy_formula: a price that never moved reads 0 (RSI 50 is the neutral
            value; TA-Lib itself returns RSI 0 there, i.e. -1 after scaling)
    """

    FORMULA_VERSION = 2
    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 14)
        close = _col(df, "close")
        rsi = talib.RSI(close, timeperiod=period)
        if not self.config.params.get("legacy_formula", False):
            # TA-Lib emits 0.0 only while smoothed gain and loss are both zero,
            # i.e. no price change since the start of the series.
            never_moved = np.concatenate(
                ([True], np.cumsum(np.abs(np.diff(close))) == 0)
            )
            rsi = np.where(never_moved, 50.0, rsi)
        # Normalize to [-1, 1] range
        return pd.Series((rsi - 50) / 50, index=df.index).fillna(0)


@register_feature("macd")
class MACDFeature(Feature):
    """MACD (Moving Average Convergence Divergence).

    Returns the MACD line (not signal or histogram).

    Parameters:
        fastperiod: Fast EMA period (default: 12)
        slowperiod: Slow EMA period (default: 26)
        signalperiod: Signal line period (default: 9)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        fastperiod = self.config.params.get("fastperiod", 12)
        slowperiod = self.config.params.get("slowperiod", 26)
        signalperiod = self.config.params.get("signalperiod", 9)

        macd, _signal, _hist = talib.MACD(
            _col(df, "close"),
            fastperiod=fastperiod,
            slowperiod=slowperiod,
            signalperiod=signalperiod,
        )
        # Return MACD line normalized by close price
        return pd.Series(macd / _col(df, "close"), index=df.index).fillna(0)


@register_feature("mom")
class MOMFeature(Feature):
    """Momentum.

    Parameters:
        period: Lookback period (default: 10)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 10)
        mom = talib.MOM(_col(df, "close"), timeperiod=period)
        # Normalize by close price
        return pd.Series(mom / _col(df, "close"), index=df.index).fillna(0)


@register_feature("roc")
class ROCFeature(Feature):
    """Rate of Change.

    Parameters:
        period: Lookback period (default: 10)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 10)
        roc = talib.ROC(_col(df, "close"), timeperiod=period)
        # ROC already returns percentage, just convert to ratio
        return pd.Series(roc / 100, index=df.index).fillna(0)


@register_feature("cmo")
class CMOFeature(Feature):
    """Chandra Momentum Oscillator.

    Parameters:
        period: Lookback period (default: 14)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 14)
        cmo = talib.CMO(_col(df, "close"), timeperiod=period)
        # CMO ranges from -100 to +100, normalize to [-1, 1]
        return pd.Series(cmo / 100, index=df.index).fillna(0)


@register_feature("willr")
class WILLRFeature(Feature):
    """Williams %R.

    Parameters:
        period: Lookback period (default: 14)
        legacy_formula: fill warm-up rows and flat windows (highest high ==
            lowest low, which TA-Lib reports as 0) with 0, the overbought
            extreme, instead of the neutral -0.5
    """

    FORMULA_VERSION = 3
    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["high", "low", "close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 14)
        willr = talib.WILLR(
            _col(df, "high"), _col(df, "low"), _col(df, "close"), timeperiod=period
        )
        # WILLR ranges from -100 to 0, normalize to [-1, 0]; 0 is an extreme,
        # so warm-up rows take the neutral midpoint.
        legacy = self.config.params.get("legacy_formula", False)
        result = pd.Series(willr / 100, index=df.index).fillna(0.0 if legacy else -0.5)
        if not legacy:
            flat = df["high"].rolling(period).max() == df["low"].rolling(period).min()
            result = result.mask(flat, -0.5)
        return result


@register_feature("cci")
class CCIFeature(Feature):
    """Commodity Channel Index.

    Parameters:
        period: Lookback period (default: 14)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["high", "low", "close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 14)
        cci = talib.CCI(
            _col(df, "high"), _col(df, "low"), _col(df, "close"), timeperiod=period
        )
        # CCI typically ranges -200 to +200, clip and normalize
        return pd.Series(np.clip(cci, -200, 200) / 200, index=df.index).fillna(0)


# =============================================================================
# VOLATILITY INDICATORS
# =============================================================================


@register_feature("atr")
class ATRFeature(Feature):
    """Average True Range.

    Parameters:
        period: Lookback period (default: 14)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["high", "low", "close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 14)
        atr = talib.ATR(
            _col(df, "high"), _col(df, "low"), _col(df, "close"), timeperiod=period
        )
        # Normalize by close price
        return pd.Series(atr / _col(df, "close"), index=df.index).fillna(0)


@register_feature("natr")
class NATRFeature(Feature):
    """Normalized Average True Range.

    Parameters:
        period: Lookback period (default: 14)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["high", "low", "close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 14)
        natr = talib.NATR(
            _col(df, "high"), _col(df, "low"), _col(df, "close"), timeperiod=period
        )
        # NATR already normalized as percentage
        return pd.Series(natr / 100, index=df.index).fillna(0)


@register_feature("bbands")
class BBANDSFeature(Feature):
    """Bollinger Bands - returns %B (position within bands).

    Parameters:
        period: Lookback period (default: 20)
        nbdevup: Upper band deviation (default: 2)
        nbdevdn: Lower band deviation (default: 2)
        legacy_formula: a flat window (zero-width bands) reads as the lower band
            (-1) instead of the middle (0)
    """

    FORMULA_VERSION = 2
    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 20)
        nbdevup = self.config.params.get("nbdevup", 2)
        nbdevdn = self.config.params.get("nbdevdn", 2)

        upper, _middle, lower = talib.BBANDS(
            _col(df, "close"),
            timeperiod=period,
            nbdevup=nbdevup,
            nbdevdn=nbdevdn,
        )

        # Return %B: position within bands (0 = lower, 1 = upper)
        if self.config.params.get("legacy_formula", False):
            percent_b = (_col(df, "close") - lower) / (upper - lower + 1e-8)
        else:
            # Flat window: bands collapse onto the close, which is mid-band
            # (0.5), not the lower band.
            width = upper - lower
            with np.errstate(divide="ignore", invalid="ignore"):
                percent_b = np.where(
                    width > 0, (_col(df, "close") - lower) / width, 0.5
                )
            # Keep the TA-Lib warm-up NaN so fillna(0) below treats it as before.
            percent_b = np.where(np.isnan(width), np.nan, percent_b)
        # Normalize to [-1, 1] range (0.5 = middle band)
        return pd.Series((percent_b - 0.5) * 2, index=df.index).fillna(0)


# =============================================================================
# VOLUME INDICATORS
# =============================================================================


@register_feature("obv")
class OBVFeature(Feature):
    """On Balance Volume.

    Note: OBV is cumulative and signed, so we return the step-to-step
    change normalized by rolling volume instead of a raw rate of change.
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["close", "volume"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        obv = talib.OBV(_col(df, "close"), _col(df, "volume"))
        obv_series = pd.Series(obv, index=df.index)
        # OBV is cumulative and signed (crosses zero), so pct_change() is not
        # a valid stationary transform: it flips sign whenever the prior
        # value is negative and produces inf when the prior value is exactly
        # zero (undetected by fillna, which only replaces NaN). Normalize the
        # step-to-step change by a strictly-positive rolling volume sum
        # instead, which stays well-defined across zero-crossings.
        obv_change = obv_series.diff()
        volume_norm = df["volume"].rolling(window=20, min_periods=1).sum() + 1e-8
        return (obv_change / volume_norm).fillna(0)


@register_feature("ad")
class ADFeature(Feature):
    """Accumulation/Distribution Line.

    Note: AD is cumulative and signed, so we return the step-to-step
    change normalized by rolling volume instead of a raw rate of change.
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["high", "low", "close", "volume"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        ad = talib.AD(
            _col(df, "high"),
            _col(df, "low"),
            _col(df, "close"),
            _col(df, "volume"),
        )
        ad_series = pd.Series(ad, index=df.index)
        # AD is cumulative and signed (crosses zero); see OBVFeature.compute
        # for why pct_change() is invalid here.
        ad_change = ad_series.diff()
        volume_norm = df["volume"].rolling(window=20, min_periods=1).sum() + 1e-8
        return (ad_change / volume_norm).fillna(0)


@register_feature("adosc")
class ADOSCFeature(Feature):
    """Chaikin A/D Oscillator.

    Parameters:
        fastperiod: Fast period (default: 3)
        slowperiod: Slow period (default: 10)
        legacy_formula: divide by the current bar's volume instead of the
            rolling volume sum
    """

    FORMULA_VERSION = 2
    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["high", "low", "close", "volume"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        fastperiod = self.config.params.get("fastperiod", 3)
        slowperiod = self.config.params.get("slowperiod", 10)

        adosc = talib.ADOSC(
            _col(df, "high"),
            _col(df, "low"),
            _col(df, "close"),
            _col(df, "volume"),
            fastperiod=fastperiod,
            slowperiod=slowperiod,
        )
        if self.config.params.get("legacy_formula", False):
            return pd.Series(
                adosc / (_col(df, "volume") + 1e-8), index=df.index
            ).fillna(0)
        # ADOSC is on a multi-bar volume scale; one bar's volume (possibly 0)
        # as divisor makes it jump, so use the rolling sum like OBV/AD.
        volume_norm = df["volume"].rolling(window=slowperiod, min_periods=1).sum()
        return pd.Series(adosc / (volume_norm.values + 1e-8), index=df.index).fillna(0)


# =============================================================================
# TREND STRENGTH INDICATORS
# =============================================================================


@register_feature("adx")
class ADXFeature(Feature):
    """Average Directional Index.

    Parameters:
        period: Lookback period (default: 14)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["high", "low", "close"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 14)
        adx = talib.ADX(
            _col(df, "high"), _col(df, "low"), _col(df, "close"), timeperiod=period
        )
        # ADX ranges 0-100, normalize to [0, 1]
        return pd.Series(adx / 100, index=df.index).fillna(0)


@register_feature("aroon")
class AROONFeature(Feature):
    """Aroon Oscillator (Aroon Up - Aroon Down).

    Parameters:
        period: Lookback period (default: 14)
    """

    SESSION_FORMULA_VERSION = 1  # 1: computed per session (#1611)

    def required_columns(self) -> list[str]:
        return ["high", "low"]

    @session_local
    def compute(self, df: pd.DataFrame) -> pd.Series:
        period = self.config.params.get("period", 14)
        aroon_down, aroon_up = talib.AROON(
            _col(df, "high"), _col(df, "low"), timeperiod=period
        )
        # Return oscillator: difference normalized to [-1, 1]
        oscillator = (aroon_up - aroon_down) / 100
        return pd.Series(oscillator, index=df.index).fillna(0)
