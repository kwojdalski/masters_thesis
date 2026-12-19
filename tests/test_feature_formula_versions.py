"""Corrected feature formulas: per-session computation and config pins."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

import trading_rl.features  # noqa: F401  (registers the features)
from trading_rl.features.base import FeatureConfig
from trading_rl.features.pipeline import FeaturePipeline
from trading_rl.features.registry import FeatureRegistry

_CONFIGS = Path(__file__).resolve().parents[1] / "src" / "configs"


def _two_sessions() -> pd.DataFrame:
    index = pd.DatetimeIndex(
        [
            "2024-01-02 15:59:58",
            "2024-01-02 15:59:59",
            "2024-01-03 09:30:00",
            "2024-01-03 09:30:01",
        ]
    )
    return pd.DataFrame(
        {
            "bid_px_00": [100, 100, 103, 103],
            "ask_px_00": [100.02, 100.02, 103.02, 103.02],
        },
        index=index,
    )


def _feature(feature_type: str, **params):
    return FeatureRegistry.create(
        FeatureConfig(name="f", feature_type=feature_type, params=params)
    )


def test_velocity_does_not_count_the_overnight_gap():
    """Issue #925."""
    df = _two_sessions()
    assert list(_feature("mid_price_velocity").compute(df)) == pytest.approx(
        [0, 0, 0, 0]
    )
    legacy = _feature("mid_price_velocity", legacy_formula=True).compute(df)
    assert list(legacy) == pytest.approx([0, 0, 3, 0])


def _output_unchanged_by_correction(node: dict) -> bool:
    """True where the formula fix cannot change a shipped feature's values.

    return_lag v2 (#1912) only differs from v1 on a zero previous value, which a
    close price never has, so its checkpoints need no pin. hour_sin/hour_cos v2
    (#2069) only differs on an index aware in a zone other than UTC; the loaders
    of the shipped data store naive or UTC timestamps.
    """
    if node.get("feature_type") in ("hour_sin", "hour_cos"):
        return True
    params = node.get("params") or {}
    return node.get("feature_type") == "return_lag" and params.get(
        "column", "close"
    ) in ("close", "open", "high", "low")


def _walk(node, found):
    if isinstance(node, dict):
        feature_class = FeatureRegistry._registry.get(node.get("feature_type"))
        if (
            feature_class is not None
            and getattr(feature_class, "FORMULA_VERSION", 1) > 1
            and not _output_unchanged_by_correction(node)
        ):
            found.append(node)
        for value in node.values():
            _walk(value, found)
    elif isinstance(node, list):
        for value in node:
            _walk(value, found)


def test_shipped_configs_pin_the_formula_their_checkpoints_were_trained_with():
    found: list[dict] = []
    for path in _CONFIGS.rglob("*.yaml"):
        _walk(yaml.safe_load(path.read_text()), found)
    unpinned = [
        n["name"] for n in found if not (n.get("params") or {}).get("legacy_formula")
    ]
    assert found and unpinned == []


def test_column_diff_does_not_diff_across_the_overnight_gap():
    """Issue #964."""
    df = _two_sessions()
    new = _feature("column_diff", column="bid_px_00").compute(df)
    assert list(new) == pytest.approx([0, 0, 0, 0])
    legacy = _feature("column_diff", column="bid_px_00", legacy_formula=True).compute(
        df
    )
    assert list(legacy) == pytest.approx([0, 0, 3, 0])


def test_lob_session_break_follows_the_feature_config_threshold():
    """Issue #1000: top-level session_break_threshold_hours reaches LOB features."""
    index = pd.DatetimeIndex(
        [
            "2024-01-02 09:00:00",
            "2024-01-02 09:00:01",
            "2024-01-02 11:00:00",
            "2024-01-02 11:00:01",
        ]
    )
    df = pd.DataFrame(
        {"bid_px_00": [100, 101, 110, 111], "ask_px_00": [100, 101, 110, 111]},
        index=index,
    )

    def velocity(**kwargs):
        config = FeatureConfig(name="f", feature_type="mid_price_velocity", **kwargs)
        return list(FeatureRegistry.create(config).compute(df))

    assert velocity(session_break_threshold_hours=1.0) == pytest.approx([0, 1, 0, 1])
    assert velocity(session_break_threshold_hours=6.0) == pytest.approx([0, 1, 9, 1])
    # An explicit feature param still wins.
    assert velocity(
        session_break_threshold_hours=6.0,
        params={"session_break_threshold_hours": 1.0},
    ) == pytest.approx([0, 1, 0, 1])


def test_shipped_feature_sets_pin_the_old_session_zscore_warmup():
    """Issue #1056: the corrected default is 10 prior ticks; shipped sets keep 1."""
    paths = sorted((_CONFIGS / "feature_sets").glob("*.yaml"))
    unpinned = [
        p.name
        for p in paths
        if yaml.safe_load(p.read_text()).get("normalization_min_periods") != 1
    ]
    assert paths and unpinned == []
    pipeline = FeaturePipeline.from_yaml(
        str(_CONFIGS / "feature_sets" / "hft_lob_features_causal.yaml")
    )
    assert {fc.normalization_min_periods for fc in pipeline.feature_configs} == {1}


def _prepare_trend(tmp_path, warmup_rows: int = 0, **params):
    import numpy as np

    from trading_rl.data_utils import PrepareDataConfig, prepare_data

    close = 100 * np.exp(0.01 * np.arange(300))
    df = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=pd.date_range("2020-01-01", periods=300, freq="1min"),
    )
    path = str(tmp_path / "d.parquet")
    df.to_parquet(path)
    pipeline = FeaturePipeline(
        [
            FeatureConfig(
                name="trend", feature_type="trend", normalize=False, params=params
            )
        ]
    )
    return prepare_data(
        path,
        PrepareDataConfig(
            train_size=100,
            validation_size=100,
            test_size=100,
            feature_cache_dir=None,
            warmup_rows=warmup_rows,
        ),
        feature_pipeline=pipeline,
    )


def test_trend_restarts_at_each_split_on_contiguous_data(tmp_path):
    """Issue #1107."""
    train, val, test = _prepare_trend(tmp_path)
    assert [d["feature_trend"].iloc[0] for d in (train, val, test)] == pytest.approx(
        [1.0, 1.0, 1.0]
    )
    legacy_val = _prepare_trend(tmp_path, legacy_formula=True)[1]
    assert legacy_val["feature_trend"].iloc[0] > 2.0


def test_trend_restarts_after_the_train_warmup(tmp_path):
    """Issue #1863: the dropped warm-up rows anchored the train episode."""
    train = _prepare_trend(tmp_path, warmup_rows=30)[0]
    # _finalize_splits drops the warm-up rows after prepare_data.
    assert train["feature_trend"].iloc[30] == pytest.approx(1.0)


def test_ofi_autocorrelation_waits_for_enough_pairs():
    """Issue #1162: two pairs gave exactly +-1 on the third tick."""
    n = 40
    index = pd.date_range("2024-01-02 09:30:00", periods=n, freq="1s")
    sizes = [10 + (i * 7) % 13 for i in range(n)]
    df = pd.DataFrame(
        {
            "bid_px_00": 100.0,
            "ask_px_00": 100.01,
            "bid_sz_00": sizes,
            "ask_sz_00": sizes[::-1],
        },
        index=index,
    )
    new = _feature("ofi_autocorrelation", window=20).compute(df)
    legacy = _feature("ofi_autocorrelation", window=20, legacy_formula=True).compute(df)
    assert (new.iloc[:9] == 0).all()
    assert legacy.iloc[:9].abs().gt(0.99).any()


def _depth_frame() -> pd.DataFrame:
    index = pd.date_range("2024-01-02 09:30:00", periods=3, freq="1s")
    frame = {}
    for i in range(2):
        frame[f"bid_px_{i:02d}"] = [100.0 - i] * 3
        frame[f"ask_px_{i:02d}"] = [101.0 + i] * 3
        frame[f"bid_sz_{i:02d}"] = [10.0, 10.0, 0.0]
        frame[f"ask_sz_{i:02d}"] = [10.0, 0.0, 0.0]
    return pd.DataFrame(frame, index=index)


def test_price_vamp_and_vwmp_skew_do_not_return_a_zero_price_for_empty_depth():
    """Issue #1163."""
    df = _depth_frame()
    params = {"levels": 2, "notional": 250}
    vamp = _feature("price_vamp", **params).compute(df)
    # row 1: only the bid side has depth; row 2: no depth at all (mid)
    assert vamp.iloc[0] == pytest.approx(100.5)
    assert vamp.iloc[1] == pytest.approx(100.0)
    assert vamp.iloc[2] == pytest.approx(100.5)
    legacy = _feature("price_vamp", legacy_formula=True, **params).compute(df)
    assert legacy.iloc[2] == pytest.approx(0.0)

    skew = _feature("vwmp_skew", levels=2).compute(df)
    assert skew.iloc[2] == pytest.approx(0.0)
    assert _feature("vwmp_skew", levels=2, legacy_formula=True).compute(df).iloc[
        2
    ] == pytest.approx(-100.5)
