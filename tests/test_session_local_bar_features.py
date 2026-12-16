"""Session-local bar features and their legacy pins (#1493, #1494)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import trading_rl.features  # noqa: F401  (registers the features)
from trading_rl.data.cache import _formula_signature
from trading_rl.features.base import FeatureConfig
from trading_rl.features.price_features import RSIFeature
from trading_rl.features.registry import FeatureRegistry

_CONFIGS = Path(__file__).resolve().parents[1] / "src" / "configs"

SESSION_FEATURES = {
    "log_return": {},
    "simple_return": {},
    "return_lag": {"lag": 1},
    "rsi": {"period": 3},
    "realized_volatility": {"window": 3},
    "volatility_ratio": {"short_window": 2, "long_window": 4},
    "volume_change": {},
    "volume_ma_ratio": {"window": 3},
    "relative_volume": {"window": 3},
    "amihud_illiquidity": {"window": 3},
}


def _two_days(n: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    day1 = pd.date_range("2024-01-02 09:30", periods=n, freq="1min")
    day2 = pd.date_range("2024-01-03 09:30", periods=n, freq="1min")
    close = np.concatenate(
        [100 + np.cumsum(rng.normal(0, 0.3, n)), 130 + np.cumsum(rng.normal(0, 0.3, n))]
    )
    volume = rng.integers(100, 1000, 2 * n).astype(float)
    return pd.DataFrame({"close": close, "volume": volume}, index=day1.append(day2))


def _feature(feature_type: str, **params):
    return FeatureRegistry.create(
        FeatureConfig(name="f", feature_type=feature_type, params=params)
    )


@pytest.mark.parametrize("feature_type", list(SESSION_FEATURES))
def test_new_default_resets_at_session_breaks(feature_type):
    df = _two_days()
    n = len(df) // 2
    params = SESSION_FEATURES[feature_type]
    both = _feature(feature_type, **params).compute(df)
    day1 = _feature(feature_type, **params).compute(df.iloc[:n])
    day2 = _feature(feature_type, **params).compute(df.iloc[n:])
    np.testing.assert_array_equal(both.iloc[:n].to_numpy(), day1.to_numpy())
    np.testing.assert_array_equal(both.iloc[n:].to_numpy(), day2.to_numpy())


@pytest.mark.parametrize("feature_type", list(SESSION_FEATURES))
def test_pinned_config_matches_old_whole_frame_values(feature_type):
    """The pin must equal the pre-#1493 formulas computed over the whole frame."""
    df = _two_days()
    params = SESSION_FEATURES[feature_type]
    pinned = _feature(feature_type, legacy_session_formula=True, **params).compute(df)
    close, volume = df["close"], df["volume"]
    log_ret = np.log(close / close.shift(1)).fillna(0.0)
    if feature_type == "log_return":
        expected = np.log(close / close.shift(1)).fillna(0)
    elif feature_type == "simple_return":
        expected = close.pct_change().fillna(0)
    elif feature_type == "return_lag":
        expected = close.pct_change().fillna(0).shift(1).fillna(0)
    elif feature_type == "rsi":
        delta = close.diff()
        gain = delta.where(delta > 0, 0).fillna(0)
        loss = (-delta.where(delta < 0, 0)).fillna(0)
        ag = gain.ewm(alpha=1 / 3, adjust=False).mean()
        al = loss.ewm(alpha=1 / 3, adjust=False).mean()
        rsi = (100 * ag / (ag + al).where(ag + al > 0)).fillna(50.0)
        expected = (rsi - 50) / 50
    elif feature_type == "realized_volatility":
        expected = log_ret.rolling(3, min_periods=1).std().fillna(0.0)
    elif feature_type == "volatility_ratio":
        short = log_ret.rolling(2, min_periods=1).std()
        long = log_ret.rolling(4, min_periods=1).std()
        expected = (short / long.where(long > 0)).fillna(1.0)
    elif feature_type == "volume_change":
        expected = (volume / volume.shift(1) - 1).fillna(0.0)
    elif feature_type == "volume_ma_ratio":
        ma = volume.rolling(3, min_periods=1).mean()
        expected = (volume / ma.where(ma > 0) - 1).fillna(0.0)
    elif feature_type == "relative_volume":
        avg = volume.rolling(3, min_periods=1).mean()
        expected = (volume / avg.where(avg > 0)).fillna(1.0)
    else:  # amihud_illiquidity
        # The old v2 formula kept the zero first return as an observation.
        expected = (
            (
                np.log(close / close.shift(1)).abs().fillna(0.0)
                / volume.where(volume > 0)
            )
            .rolling(3, min_periods=1)
            .mean()
            .fillna(0.0)
        )
    np.testing.assert_array_equal(pinned.to_numpy(), expected.to_numpy())


def test_session_break_follows_config_threshold():
    df = _two_days()
    config = FeatureConfig(
        name="f", feature_type="log_return", session_break_threshold_hours=48.0
    )
    whole = FeatureRegistry.create(config).compute(df)
    assert whole.iloc[len(df) // 2] != 0.0  # the gap is below the threshold


def test_cache_key_separates_new_and_pinned_formulas():
    new = FeatureConfig(name="f", feature_type="log_return")
    pinned = FeatureConfig(
        name="f", feature_type="log_return", params={"legacy_session_formula": True}
    )
    assert _formula_signature(new) == {"session_formula": 1}
    assert _formula_signature(pinned) == {}
    # A feature already corrected earlier keeps its previous key when pinned.
    rsi_pinned = FeatureConfig(
        name="f", feature_type="rsi", params={"legacy_session_formula": True}
    )
    assert _formula_signature(rsi_pinned) == {
        "formula_version": RSIFeature.FORMULA_VERSION
    }


def _walk(node, found):
    if isinstance(node, dict):
        cls = FeatureRegistry._registry.get(node.get("feature_type"))
        if cls is not None and getattr(cls, "SESSION_FORMULA_VERSION", 0):
            found.append(node)
        for value in node.values():
            _walk(value, found)
    elif isinstance(node, list):
        for value in node:
            _walk(value, found)


def test_shipped_configs_pin_the_session_formula():
    found: list[dict] = []
    for path in _CONFIGS.rglob("*.yaml"):
        _walk(yaml.safe_load(path.read_text()), found)
    unpinned = [
        n["name"]
        for n in found
        if not (n.get("params") or {}).get("legacy_session_formula")
    ]
    assert found and unpinned == []


def test_default_pipeline_is_pinned():
    from trading_rl.features.pipeline import create_default_pipeline

    for fc in create_default_pipeline().feature_configs:
        cls = FeatureRegistry._registry[fc.feature_type]
        if getattr(cls, "SESSION_FORMULA_VERSION", 0):
            assert fc.params.get("legacy_session_formula") is True


def _constant_growth(n: int = 10) -> pd.DataFrame:
    index = pd.date_range("2024-01-02 09:30", periods=n, freq="1min")
    return pd.DataFrame(
        {"close": 100.0 * 1.01 ** np.arange(n), "volume": np.full(n, 1000.0)},
        index=index,
    )


def test_first_return_is_not_a_zero_observation_in_rolling_stats():
    """#1494: constant +1% returns have zero volatility and constant Amihud."""
    df = _constant_growth()
    vol = _feature("realized_volatility", window=5).compute(df)
    assert vol.iloc[2:].to_numpy() == pytest.approx(0.0, abs=1e-12)
    assert vol.iloc[0] == 0.0  # the undefined first row is still filled at the end

    amihud = _feature("amihud_illiquidity", window=5).compute(df)
    expected = np.log(1.01) / 1000.0
    assert amihud.iloc[1:].to_numpy() == pytest.approx(expected, rel=1e-12)
    assert amihud.iloc[0] == 0.0

    # Doubling closes give bit-identical returns, so both windows are exactly
    # flat (or undefined) everywhere: the neutral ratio (#1769). A zero-filled
    # first return would make the long window move and the ratio 0.
    doubling = df.assign(close=2.0 ** np.arange(len(df)))
    ratio = _feature("volatility_ratio", short_window=2, long_window=5).compute(
        doubling
    )
    assert ratio.to_numpy() == pytest.approx(1.0)


def test_pinned_first_return_zero_fill_reproduces_old_values():
    df = _constant_growth()
    vol = _feature(
        "realized_volatility", window=5, legacy_session_formula=True
    ).compute(df)
    # Old behavior: the zero first return inflates early windows.
    assert vol.iloc[1] == pytest.approx(np.log(1.01) / np.sqrt(2), rel=1e-9)
    amihud = _feature(
        "amihud_illiquidity", window=5, legacy_session_formula=True
    ).compute(df)
    assert amihud.iloc[1] == pytest.approx(np.log(1.01) / 1000.0 / 2, rel=1e-9)


def test_each_session_start_does_not_fabricate_a_zero_return():
    df = _two_days()
    both = _feature("realized_volatility", window=3).compute(df)
    n = len(df) // 2
    # Second row of day 2 has only one defined return, hence no spread.
    assert both.iloc[n + 1] == 0.0
    assert both.iloc[n + 2] > 0.0
