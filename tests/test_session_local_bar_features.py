"""Session-local bar features and their legacy pins (#1493, #1494)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import trading_rl.features  # noqa: F401  (registers the features)
from trading_rl.data.cache import _formula_signature
from trading_rl.features.base import FeatureConfig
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
        rsi = 100 - 100 / (1 + ag / (al + 1e-8))
        expected = (rsi.mask((ag == 0) & (al == 0), 50.0) - 50) / 50
    elif feature_type == "realized_volatility":
        expected = log_ret.rolling(3, min_periods=1).std().fillna(0.0)
    elif feature_type == "volatility_ratio":
        short = log_ret.rolling(2, min_periods=1).std()
        long = log_ret.rolling(4, min_periods=1).std()
        expected = (short / (long + 1e-8)).fillna(0.0)
    elif feature_type == "volume_change":
        expected = (volume / volume.shift(1) - 1).fillna(0.0)
    elif feature_type == "volume_ma_ratio":
        ma = volume.rolling(3, min_periods=1).mean()
        expected = (volume / (ma + 1e-8) - 1).fillna(0)
    elif feature_type == "relative_volume":
        avg = volume.rolling(3, min_periods=1).mean()
        expected = (volume / (avg + 1e-8)).fillna(1.0)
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
    assert _formula_signature(rsi_pinned) == {"formula_version": 2}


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
