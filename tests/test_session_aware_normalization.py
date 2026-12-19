"""Regression tests for session-aware feature normalization."""

import numpy as np
import pandas as pd
import pytest

from trading_rl.features.base import FeatureConfig
from trading_rl.features.column_features import ColumnValueFeature


def test_running_normalization_resets_and_updates_within_session():
    idx = pd.to_datetime(
        [
            "2024-01-02 09:30:00",
            "2024-01-02 09:31:00",
            "2024-01-02 09:32:00",
            "2024-01-03 09:30:00",
            "2024-01-03 09:31:00",
            "2024-01-03 09:32:00",
        ]
    )
    df = pd.DataFrame({"x": [10.0, 11.0, 12.0, 110.0, 111.0, 112.0]}, index=idx)
    feature = ColumnValueFeature(
        FeatureConfig(
            name="x",
            feature_type="column_value",
            params={"column": "x"},
            normalize=True,
            normalization_method="running",
            normalization_min_periods=1,
            reset_on_session_break=True,
            session_break_threshold_hours=1.0,
        )
    )

    feature.fit(df)
    result = feature.transform(df)

    assert not result.equals(df["x"])
    assert result.iloc[0] == pytest.approx(0.0)
    # One prior observation has no variance (#1394): still warm-up.
    assert result.iloc[1] == pytest.approx(0.0)
    assert result.iloc[2] != pytest.approx(0.0)
    assert result.iloc[3] == pytest.approx(0.0)
    assert result.iloc[4] == pytest.approx(0.0)
    assert result.iloc[5] != pytest.approx(0.0)


@pytest.mark.parametrize(
    ("reset_on_session_break", "expected_session_open"),
    [(True, 0.0), (False, 99.5 / (0.5001**0.5))],
)
def test_rolling_normalization_honors_session_reset(
    reset_on_session_break, expected_session_open
):
    idx = pd.to_datetime(
        [
            "2024-01-02 09:30:00",
            "2024-01-02 09:31:00",
            "2024-01-03 09:30:00",
        ]
    )
    df = pd.DataFrame({"x": [10.0, 11.0, 110.0]}, index=idx)
    feature = ColumnValueFeature(
        FeatureConfig(
            name="x",
            feature_type="column_value",
            params={"column": "x"},
            normalize=True,
            normalization_method="rolling",
            rolling_window=1000,
            normalization_min_periods=1,  # warm-up is not under test here
            reset_on_session_break=reset_on_session_break,
            session_break_threshold_hours=1.0,
        )
    )

    feature.fit(df)
    result = feature.transform(df)

    assert result.iloc[2] == pytest.approx(expected_session_open)


def test_time_weighted_running_normalization_rejects_infinite_values():
    """An inf value must not poison the time-weighted running scaler's state
    for the rest of the session — only the offending row should read 0.0."""
    idx = pd.to_datetime(
        [
            "2024-01-02 09:30:00",
            "2024-01-02 09:31:00",
            "2024-01-02 09:32:00",
            "2024-01-02 09:33:00",
        ]
    )
    df = pd.DataFrame({"x": [float("inf"), 5.0, 6.0, 8.0]}, index=idx)
    feature = ColumnValueFeature(
        FeatureConfig(
            name="x",
            feature_type="column_value",
            params={"column": "x"},
            normalize=True,
            normalization_method="running",
            use_time_weights=True,
            normalization_min_periods=1,
            reset_on_session_break=True,
            session_break_threshold_hours=1.0,
        )
    )

    feature.fit(df)
    result = feature.transform(df)

    assert result.iloc[0] == pytest.approx(0.0)
    # Real signal after the inf must survive, not be silently zeroed by a
    # poisoned (inf/NaN) scaler state.
    assert result.iloc[3] != pytest.approx(0.0)
    assert np.isfinite(result.iloc[3])


def test_time_weighted_first_row_does_not_get_a_one_second_weight():
    """Issue #957: first tick of a session weighs a median gap, not 1 s."""
    from trading_rl.features.base import _time_gap_weights

    index = pd.date_range("2024-01-02 09:30", periods=5, freq="1ms")
    weights = _time_gap_weights(index)
    assert weights == pytest.approx([0.001] * 5)
    assert _time_gap_weights(index[:1]) == pytest.approx([1.0])


def _running(values, index, **kwargs):
    feature = ColumnValueFeature(
        FeatureConfig(
            name="x",
            feature_type="column_value",
            params={"column": "x"},
            normalization_method="running",
            reset_on_session_break=True,
            **kwargs,
        )
    )
    df = pd.DataFrame({"x": values}, index=index)
    return feature.fit(df).transform(df).to_numpy()


def test_running_session_zscore_has_no_spike_on_second_tick():
    """Issue #1056: tick two used to read 100 * (x1 - x0)."""
    idx = pd.date_range("2024-01-02 09:30", periods=6, freq="1s")
    values = [100.0, 100.5, 100.2, 99.9, 100.4, 100.1]
    legacy = _running(values, idx, normalization_min_periods=1)
    # A single prior tick has no variance, so it is warm-up even at min 1 (#1394).
    assert legacy[1] == pytest.approx(0.0)
    assert legacy[2] != pytest.approx(0.0)
    new = _running(values, idx)
    assert new == pytest.approx(np.zeros(6))
    ten = pd.date_range("2024-01-02 09:30", periods=12, freq="1s")
    out = _running(list(np.arange(12.0) % 3), ten, normalization_min_periods=3)
    assert out[:3] == pytest.approx([0, 0, 0])
    assert out[3] != pytest.approx(0.0)


def test_time_weighted_session_zscore_has_no_spike_on_second_tick():
    idx = pd.date_range("2024-01-02 09:30", periods=4, freq="1s")
    out = _running(
        [100.0, 100.5, 100.2, 99.9], idx, use_time_weights=True, normalize=True
    )
    assert out == pytest.approx(np.zeros(4))


def test_time_weights_use_the_time_a_value_stood_not_the_gap_before_it():
    """Issue #1060: [0, 10, 0, 0] with an overnight gap before the 10."""
    from trading_rl.features.base import (
        TimeWeightedRunningMeanStd,
        _forward_gap_weights,
        _time_gap_weights,
    )

    idx = pd.DatetimeIndex(
        [
            "2024-01-02 20:59:59",
            "2024-01-03 14:30:00",
            "2024-01-03 14:30:01",
            "2024-01-03 14:30:02",
        ]
    )
    assert list(_time_gap_weights(idx)) == pytest.approx([1, 63001, 1, 1])
    assert list(_forward_gap_weights(idx)) == pytest.approx([63001, 1, 1, 1])
    capped = _forward_gap_weights(idx, max_gap_seconds=3600.0)
    assert list(capped) == pytest.approx([1, 1, 1, 1])

    series = pd.Series([0.0, 10.0, 0.0, 0.0], index=idx)
    legacy = TimeWeightedRunningMeanStd(legacy_weights=True).fit(series)
    assert legacy.mean == pytest.approx(10.0, abs=0.2)
    fixed = TimeWeightedRunningMeanStd(max_gap_seconds=3600.0).fit(series)
    assert fixed.mean == pytest.approx(2.5)


def test_forward_gap_weights_exclude_overnight_gaps_from_the_median():
    from trading_rl.features.base import _forward_gap_weights

    idx = pd.to_datetime([0, 1, 86401], unit="s")

    assert _forward_gap_weights(idx, max_gap_seconds=3600) == pytest.approx([1, 1, 1])
    assert _forward_gap_weights(idx[1:], max_gap_seconds=3600) == pytest.approx([1, 1])


def test_online_time_weighted_update_is_one_step_late():
    idx = pd.DatetimeIndex(
        ["2024-01-02 09:30:00", "2024-01-02 09:30:10", "2024-01-02 09:30:11"]
    )
    kwargs = {"use_time_weights": True, "normalization_min_periods": 1}
    new = _running([0.0, 10.0, 5.0], idx, **kwargs)
    legacy = _running([0.0, 10.0, 5.0], idx, legacy_time_weights=True, **kwargs)
    # Row 2: new stats hold {0 (10 s), 10 (1 s)}; legacy {0 (median), 10 (10 s)}.
    assert new[2] != pytest.approx(legacy[2])


def test_rolling_session_zscore_waits_for_min_periods():
    """Issue #1160: the third tick of a flat-then-jump session read 500."""
    from trading_rl.features.base import FeatureConfig
    from trading_rl.features.registry import FeatureRegistry

    index = pd.date_range("2024-01-02 09:30:00", periods=6, freq="1s")
    df = pd.DataFrame({"x": [0.0, 0.0, 5.0, -3.0, 0.0, 0.0]}, index=index)

    def run(min_periods):
        feature = FeatureRegistry.create(
            FeatureConfig(
                name="f",
                feature_type="column_value",
                params={"column": "x"},
                normalization_method="rolling",
                rolling_window=20,
                normalization_min_periods=min_periods,
            )
        )
        return feature.fit(df).transform(df)

    assert run(3).iloc[:3].abs().max() == 0.0
    # Flat history has no variance: no 1/sqrt(epsilon) blow-up (#1394).
    assert run(1).iloc[2] == pytest.approx(0.0)


def test_rolling_window_below_min_periods_does_not_crash():
    """Issue #1393: window < normalization_min_periods (default 10)."""
    df = pd.DataFrame({"x": np.arange(30.0)})
    feature = FeatureConfig(
        name="x",
        feature_type="column_value",
        params={"column": "x"},
        normalize=True,
        normalization_method="rolling",
        rolling_window=5,
    )
    out = ColumnValueFeature(feature).fit(df).transform(df)
    assert len(out) == 30


@pytest.mark.parametrize("rolling_window", [0, 1])
def test_rolling_window_below_two_is_rejected(rolling_window):
    """Issue #1766: windows 0 and 1 silently produced an all-zero feature."""
    with pytest.raises(ValueError, match="rolling_window must be >= 2"):
        FeatureConfig(
            name="x",
            feature_type="column_value",
            params={"column": "x"},
            normalization_method="rolling",
            rolling_window=rolling_window,
        )
    # Methods that ignore the window still accept it.
    FeatureConfig(
        name="x",
        feature_type="column_value",
        normalization_method="running",
        rolling_window=rolling_window,
    )


@pytest.mark.parametrize("use_time_weights", [False, True])
def test_session_aware_running_without_datetime_index_is_causal(use_time_weights):
    """Issue #1587: a RangeIndex used to fall back to frozen whole-train stats."""
    rng = np.random.default_rng(0)
    values = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 200))
    kwargs = {
        "normalization_min_periods": 2,
        "use_time_weights": use_time_weights,
    }
    full = _running(values, pd.RangeIndex(200), **kwargs)
    prefix = _running(values[:50], pd.RangeIndex(50), **kwargs)
    # Causal: rows 0..49 cannot depend on rows 50..199.
    assert full[:50] == pytest.approx(prefix)
    assert full[0] == pytest.approx(0.0)
    if not use_time_weights:
        # One session on regular bars: same result as with a DatetimeIndex.
        dt = pd.date_range("2024-01-02 09:30", periods=200, freq="1s")
        assert full == pytest.approx(_running(values, dt, **kwargs))


@pytest.mark.parametrize(
    ("method", "use_time_weights"),
    [("running", False), ("running", True), ("rolling", False)],
)
def test_flatness_test_is_scale_free_for_high_priced_levels(method, use_time_weights):
    """#1911: a 3-cent std on a 100,000 price is real variance, as at 100."""
    idx = pd.date_range("2024-01-02 15:00", periods=40, freq="1s")
    noise = np.round(np.random.default_rng(0).normal(0.0, 0.03, 40), 2)
    outputs = {}
    for base in (100.0, 100_000.0):
        df = pd.DataFrame({"x": base + noise}, index=idx)
        feature = ColumnValueFeature(
            FeatureConfig(
                name="x",
                feature_type="column_value",
                params={"column": "x"},
                normalize=True,
                normalization_method=method,
                rolling_window=20,
                use_time_weights=use_time_weights,
            )
        )
        outputs[base] = feature.fit(df).transform(df).to_numpy()
    assert np.abs(outputs[100_000.0][10:]).max() > 0.5
    np.testing.assert_allclose(outputs[100_000.0], outputs[100.0], atol=1e-6)


@pytest.mark.parametrize("method", ["running", "rolling"])
def test_constant_high_priced_level_still_reads_flat(method):
    """The scale-free test must still map exact constancy to 0 (#1394, #1911)."""
    idx = pd.date_range("2024-01-02 15:00", periods=30, freq="1s")
    df = pd.DataFrame({"x": np.full(30, 98_765.43)}, index=idx)
    feature = ColumnValueFeature(
        FeatureConfig(
            name="x",
            feature_type="column_value",
            params={"column": "x"},
            normalize=True,
            normalization_method=method,
            rolling_window=10,
        )
    )
    assert (feature.fit(df).transform(df).to_numpy() == 0.0).all()


def test_frozen_running_scaler_keeps_small_variance_of_high_level():
    """#1911: the frozen RunningMeanStd path used the same mean**2 tolerance."""
    from trading_rl.features.base import RunningMeanStd

    x = 100_000.0 + np.round(np.random.default_rng(1).normal(0.0, 0.03, 50), 2)
    out = RunningMeanStd(epsilon=1e-12).fit(x).transform(x)
    np.testing.assert_allclose(out, (x - x.mean()) / x.std(), rtol=1e-6)
