"""Tests for TA-Lib-derived feature compute() logic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

talib = pytest.importorskip("talib")

from trading_rl.features.base import FeatureConfig  # noqa: E402
from trading_rl.features.talib_features import ADFeature, OBVFeature  # noqa: E402


def _obv_df(n: int = 6) -> pd.DataFrame:
    close = pd.Series(np.arange(n, dtype=float) + 100.0)
    volume = pd.Series(np.full(n, 10.0))
    return pd.DataFrame(
        {"close": close, "high": close + 0.5, "low": close - 0.5, "volume": volume}
    )


class TestOBVFeature:
    """OBV is cumulative and signed; pct_change() is not a valid stationary
    transform for it (issue #456)."""

    def test_stays_finite_across_exact_zero_crossing(self, monkeypatch):
        # Synthetic OBV that ticks through exactly zero at index 4->5, the
        # concrete failure mode from the issue: pct_change().fillna(0) does
        # not catch inf (fillna only replaces NaN).
        synthetic_obv = np.array([100.0, -50.0, 30.0, 30.0, 0.0, 40.0])
        monkeypatch.setattr(
            "trading_rl.features.talib_features.talib.OBV",
            lambda close, volume: synthetic_obv,
        )
        feat = OBVFeature(FeatureConfig(name="obv", feature_type="obv", params={}))

        result = feat.compute(_obv_df())

        assert np.all(np.isfinite(result.values))

    def test_preserves_sign_when_obv_crosses_from_negative_to_positive(
        self, monkeypatch
    ):
        # OBV rising from -50 to 30 is a real increase (bullish); the old
        # pct_change formula reports this as negative because it divides by
        # the negative prior value: (30 - -50) / -50 = -1.6.
        synthetic_obv = np.array([100.0, -50.0, 30.0, 30.0, 0.0, 40.0])
        monkeypatch.setattr(
            "trading_rl.features.talib_features.talib.OBV",
            lambda close, volume: synthetic_obv,
        )
        feat = OBVFeature(FeatureConfig(name="obv", feature_type="obv", params={}))

        result = feat.compute(_obv_df())

        assert result.iloc[2] > 0

    def test_all_finite_on_real_talib_computation(self):
        close = pd.Series([100.0] * 5 + [99.0] * 5 + [101.0] * 20)
        volume = pd.Series(np.random.default_rng(0).uniform(50, 150, len(close)))
        df = pd.DataFrame({"close": close, "volume": volume})
        feat = OBVFeature(FeatureConfig(name="obv", feature_type="obv", params={}))

        result = feat.compute(df)

        assert np.all(np.isfinite(result.values))


class TestADFeature:
    """AD is cumulative and signed, same failure mode as OBV (issue #456)."""

    def test_stays_finite_across_exact_zero_crossing(self, monkeypatch):
        synthetic_ad = np.array([100.0, -50.0, 30.0, 30.0, 0.0, 40.0])
        monkeypatch.setattr(
            "trading_rl.features.talib_features.talib.AD",
            lambda high, low, close, volume: synthetic_ad,
        )
        feat = ADFeature(FeatureConfig(name="ad", feature_type="ad", params={}))

        result = feat.compute(_obv_df())

        assert np.all(np.isfinite(result.values))

    def test_all_finite_on_real_talib_computation(self):
        close = pd.Series([100.0] * 5 + [99.0] * 5 + [101.0] * 20)
        volume = pd.Series(np.random.default_rng(0).uniform(50, 150, len(close)))
        df = pd.DataFrame(
            {"close": close, "high": close + 0.5, "low": close - 0.5, "volume": volume}
        )
        feat = ADFeature(FeatureConfig(name="ad", feature_type="ad", params={}))

        result = feat.compute(df)

        assert np.all(np.isfinite(result.values))


_TALIB_TYPES = [
    "sma",
    "ema",
    "wma",
    "dema",
    "tema",
    "talib_rsi",
    "macd",
    "mom",
    "roc",
    "cmo",
    "willr",
    "cci",
    "atr",
    "natr",
    "bbands",
    "obv",
    "ad",
    "adosc",
    "adx",
    "aroon",
]


def _two_sessions(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    index = pd.date_range("2024-01-02 09:30", periods=n, freq="1min").append(
        pd.date_range("2024-01-03 09:30", periods=n, freq="1min")
    )
    close = np.concatenate(
        [
            100 + np.cumsum(rng.normal(0, 0.1, n)),
            110 + np.cumsum(rng.normal(0, 0.1, n)),
        ]
    )
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": rng.integers(100, 1000, 2 * n).astype(float),
        },
        index=index,
    )


def _talib_feature(feature_type: str, **params):
    from trading_rl.features.registry import FeatureRegistry

    params.setdefault("period", 10)
    return FeatureRegistry.create(
        FeatureConfig(name="f", feature_type=feature_type, params=params)
    )


@pytest.mark.parametrize("feature_type", _TALIB_TYPES)
def test_talib_features_reset_at_session_breaks(feature_type):
    """Issue #1611: day 2 must not see day 1's bars or the overnight gap."""
    df = _two_sessions()
    n = len(df) // 2
    both = _talib_feature(feature_type).compute(df)
    day2 = _talib_feature(feature_type).compute(df.iloc[n:])
    np.testing.assert_array_equal(both.iloc[n:].to_numpy(), day2.to_numpy())


@pytest.mark.parametrize("feature_type", _TALIB_TYPES)
def test_talib_legacy_session_pin_computes_over_whole_frame(feature_type):
    df = _two_sessions()
    pinned = _talib_feature(feature_type, legacy_session_formula=True)
    # Without session breaks the wrapper is a no-op, so the frame with its
    # index replaced by a gapless one gives the old whole-frame values.
    gapless = df.set_index(pd.date_range("2024-01-02", periods=len(df), freq="1min"))
    expected = _talib_feature(feature_type).compute(gapless).to_numpy()
    np.testing.assert_array_equal(pinned.compute(df).to_numpy(), expected)
