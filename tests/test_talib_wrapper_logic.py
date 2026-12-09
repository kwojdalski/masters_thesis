"""TA-Lib wrapper logic tested against a stub ``talib`` so it runs without TA-Lib."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_rl.features.base import FeatureConfig
from trading_rl.features.registry import FeatureRegistry

_SRC = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "trading_rl"
    / "features"
    / "talib_features.py"
)


def _strict(fn):
    def wrapper(*arrays, **kwargs):
        for a in arrays:
            if a.dtype != np.float64:
                raise TypeError("input array type is not double")
        return fn(*arrays, **kwargs)

    return wrapper


@pytest.fixture
def tf(monkeypatch):
    """The real talib_features module, loaded against a dtype-strict fake talib."""
    fake = types.ModuleType("talib")
    n_of = lambda a: np.zeros(len(a))  # noqa: E731
    # Mimics TA-Lib: RSI is 0.0 (not NaN) when nothing has moved.
    fake.RSI = _strict(lambda c, timeperiod: n_of(c))

    def willr(h, low, c, timeperiod):
        out = n_of(c)
        out[: timeperiod - 1] = np.nan  # TA-Lib warm-up
        return out

    fake.WILLR = _strict(willr)
    fake.OBV = _strict(lambda c, v: np.cumsum(v))
    fake.AD = _strict(lambda h, low, c, v: np.cumsum(v))
    fake.ADOSC = _strict(lambda h, low, c, v, fastperiod, slowperiod: np.cumsum(v))
    monkeypatch.setitem(sys.modules, "talib", fake)
    saved = dict(FeatureRegistry._registry)
    spec = importlib.util.spec_from_file_location("_talib_features_stub", _SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    FeatureRegistry._registry.clear()
    FeatureRegistry._registry.update(saved)


def _cfg(feature_type, **params):
    return FeatureConfig(name=feature_type, feature_type=feature_type, params=params)


def _flat(n=30):
    c = np.full(n, 100.0)
    return pd.DataFrame(
        {"high": c, "low": c, "close": c, "volume": np.arange(1, n + 1)}
    )


def test_int64_volume_is_cast_to_float_for_talib(tf):
    """Issue #1108."""
    df = _flat()
    assert df["volume"].dtype == np.int64
    for cls, name in [(tf.OBVFeature, "obv"), (tf.ADFeature, "ad")]:
        assert np.isfinite(cls(_cfg(name)).compute(df)).all()
    assert np.isfinite(tf.ADOSCFeature(_cfg("adosc")).compute(df)).all()


def test_talib_rsi_flat_price_is_neutral(tf):
    """Issue #1122."""
    df = _flat()
    assert (tf.TALibRSIFeature(_cfg("talib_rsi")).compute(df) == 0).all()
    legacy = tf.TALibRSIFeature(_cfg("talib_rsi", legacy_formula=True)).compute(df)
    assert (legacy == -1).all()


def test_willr_flat_window_is_neutral(tf):
    """Issue #1123."""
    df = _flat()
    assert (tf.WILLRFeature(_cfg("willr", period=5)).compute(df) == -0.5).all()
    legacy = tf.WILLRFeature(_cfg("willr", period=5, legacy_formula=True)).compute(df)
    assert (legacy == 0).all()
