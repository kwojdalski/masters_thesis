from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_rl.features.base import FeatureConfig
from trading_rl.features.price_features import (
    ReturnLagFeature,
    RSIFeature,
    TrendFeature,
)
from trading_rl.features.temporal_features import (
    DayOfWeekCosFeature,
    DayOfWeekSinFeature,
    HourCosFeature,
    HourSinFeature,
    MinuteOfHourCosFeature,
    MinuteOfHourSinFeature,
)
from trading_rl.features.volatility_features import (
    RealizedVolatilityFeature,
    VolatilityRatioFeature,
)
from trading_rl.features.volume_features import (
    AmihudIlliquidityFeature,
    LogVolumeFeature,
    RelativeVolumeFeature,
    VolumeChangeFeature,
    VolumeMAFeature,
)


def _cfg(feature_type: str, **params) -> FeatureConfig:
    return FeatureConfig(name=feature_type, feature_type=feature_type, params=params)


def _priced_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "close": [100.0, 110.0, 99.0, 108.9],
            "volume": [0.0, 10.0, 20.0, 40.0],
        },
        index=pd.date_range("2024-01-01 00:00:00", periods=4, freq="15min"),
    )


def test_hour_sin_is_one_at_6am() -> None:
    df = pd.DataFrame(index=pd.DatetimeIndex(["2024-01-01 06:00:00"]))

    result = HourSinFeature(_cfg("hour_sin")).compute(df)

    assert result.iloc[0] == pytest.approx(1.0)


def test_hour_cos_is_minus_one_at_noon() -> None:
    df = pd.DataFrame(index=pd.DatetimeIndex(["2024-01-01 12:00:00"]))

    result = HourCosFeature(_cfg("hour_cos")).compute(df)

    assert result.iloc[0] == pytest.approx(-1.0)


def test_day_of_week_encoding_starts_at_monday() -> None:
    df = pd.DataFrame(index=pd.DatetimeIndex(["2024-01-01"]))  # Monday

    sin_value = DayOfWeekSinFeature(_cfg("day_of_week_sin")).compute(df).iloc[0]
    cos_value = DayOfWeekCosFeature(_cfg("day_of_week_cos")).compute(df).iloc[0]

    assert sin_value == pytest.approx(0.0)
    assert cos_value == pytest.approx(1.0)


def test_minute_encoding_wraps_within_hour() -> None:
    df = pd.DataFrame(
        index=pd.DatetimeIndex(["2024-01-01 09:15:00", "2024-01-01 09:30:00"])
    )

    sin_values = MinuteOfHourSinFeature(_cfg("minute_of_hour_sin")).compute(df)
    cos_values = MinuteOfHourCosFeature(_cfg("minute_of_hour_cos")).compute(df)

    assert sin_values.iloc[0] == pytest.approx(1.0)
    assert cos_values.iloc[1] == pytest.approx(-1.0)


def test_temporal_features_reject_non_datetime_index() -> None:
    df = pd.DataFrame(index=[0, 1])

    with pytest.raises(ValueError, match="DatetimeIndex"):
        HourSinFeature(_cfg("hour_sin")).compute(df)


def test_log_volume_uses_log1p() -> None:
    result = LogVolumeFeature(_cfg("log_volume")).compute(_priced_frame())

    np.testing.assert_allclose(result.to_numpy(), np.log1p([0.0, 10.0, 20.0, 40.0]))


def test_volume_change_reads_previous_zero_as_no_change() -> None:
    # A zero prior volume leaves the ratio undefined; the row reads as 0.0, not
    # the raw volume level the old replace(0, 1) guard produced (issue #670).
    result = VolumeChangeFeature(_cfg("volume_change")).compute(_priced_frame())

    np.testing.assert_allclose(result.to_numpy(), [0.0, 0.0, 1.0, 1.0])


def test_volume_ma_ratio_uses_causal_rolling_average() -> None:
    result = VolumeMAFeature(_cfg("volume_ma_ratio", window=2)).compute(_priced_frame())

    np.testing.assert_allclose(result.iloc[1:], [1.0, 1.0 / 3.0, 1.0 / 3.0], rtol=1e-7)


def test_relative_volume_uses_rolling_average() -> None:
    result = RelativeVolumeFeature(_cfg("relative_volume", window=2)).compute(
        _priced_frame()
    )

    np.testing.assert_allclose(result.iloc[1:], [2.0, 4.0 / 3.0, 4.0 / 3.0], rtol=1e-7)


def test_amihud_illiquidity_uses_absolute_log_return_over_volume() -> None:
    result = AmihudIlliquidityFeature(_cfg("amihud_illiquidity")).compute(
        _priced_frame()
    )

    expected_second = abs(np.log(110.0 / 100.0)) / 10.0
    assert result.iloc[0] == pytest.approx(0.0)
    assert result.iloc[1] == pytest.approx(expected_second)


def test_realized_volatility_matches_rolling_log_return_std() -> None:
    df = _priced_frame()
    log_returns = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
    expected = log_returns.rolling(window=2, min_periods=1).std().fillna(0.0)

    result = RealizedVolatilityFeature(
        _cfg("realized_volatility", window=2, legacy_session_formula=True)
    ).compute(df)

    np.testing.assert_allclose(result, expected)


def test_volatility_ratio_rejects_invalid_windows() -> None:
    feature = VolatilityRatioFeature(
        _cfg("volatility_ratio", short_window=5, long_window=5)
    )

    with pytest.raises(ValueError, match="short_window"):
        feature.compute(_priced_frame())


def test_volatility_ratio_matches_short_over_long_rolling_volatility() -> None:
    df = pd.DataFrame({"close": [100.0, 102.0, 101.0, 104.0, 108.0]})
    log_returns = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
    rv_short = log_returns.rolling(window=2, min_periods=1).std()
    rv_long = log_returns.rolling(window=4, min_periods=1).std()
    expected = (rv_short / rv_long.where(rv_long > 0)).fillna(1.0)

    result = VolatilityRatioFeature(
        _cfg(
            "volatility_ratio",
            short_window=2,
            long_window=4,
            legacy_session_formula=True,
        )
    ).compute(df)

    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), rtol=1e-10)


def test_trend_is_relative_to_first_close() -> None:
    result = TrendFeature(_cfg("trend")).compute(_priced_frame())

    np.testing.assert_allclose(result.to_numpy(), [1.0, 1.1, 0.99, 1.089])


def test_trend_resets_at_session_boundary_instead_of_using_first_row_of_whole_frame() -> (
    None
):
    """Regression test for #279: prepare_data() calls compute() once on a
    concatenated train+val+test frame for caching. Without a session-aware
    reset, every row -- including val/test -- would be relative to the very
    first row of the whole frame (i.e. the start of the training split)."""
    df = pd.DataFrame(
        {"close": [100.0, 110.0, 120.0, 132.0]},
        index=pd.DatetimeIndex(
            [
                "2024-01-01 09:30:00",  # session 1 (e.g. "train")
                "2024-01-01 09:45:00",  # session 1
                "2024-01-02 09:30:00",  # session 2 (e.g. "val"), >1h gap from prior row
                "2024-01-02 09:45:00",  # session 2
            ]
        ),
    )

    result = TrendFeature(_cfg("trend")).compute(df)

    # session 1: relative to its own first close (100.0)
    # session 2: relative to its own first close (120.0), NOT 100.0
    np.testing.assert_allclose(result.to_numpy(), [1.0, 1.1, 1.0, 1.1])


def test_trend_session_threshold_is_configurable() -> None:
    df = pd.DataFrame(
        {"close": [100.0, 150.0]},
        index=pd.DatetimeIndex(["2024-01-01 09:00:00", "2024-01-01 10:30:00"]),
    )

    # 1.5h gap: below a 2h threshold (one session) vs above a 1h threshold (two sessions)
    one_session_cfg = FeatureConfig(
        name="trend", feature_type="trend", session_break_threshold_hours=2.0
    )
    two_sessions_cfg = FeatureConfig(
        name="trend", feature_type="trend", session_break_threshold_hours=1.0
    )
    one_session = TrendFeature(one_session_cfg).compute(df)
    two_sessions = TrendFeature(two_sessions_cfg).compute(df)

    np.testing.assert_allclose(one_session.to_numpy(), [1.0, 1.5])
    np.testing.assert_allclose(two_sessions.to_numpy(), [1.0, 1.0])


def test_return_lag_uses_past_return_not_current_return() -> None:
    result = ReturnLagFeature(_cfg("return_lag", lag=1)).compute(_priced_frame())

    np.testing.assert_allclose(result.to_numpy(), [0.0, 0.0, 0.10, -0.10])


def test_return_lag_treats_zero_previous_value_as_undefined() -> None:
    """#1912: a 0 -> 50 step gave +inf; it now reads 0.0 like volume_change."""
    df = pd.DataFrame(
        {"volume": [100.0, 120.0, 0.0, 50.0, 80.0, 0.0, 0.0]},
        index=pd.date_range("2024-01-02 09:00", periods=7, freq="1h"),
    )
    result = ReturnLagFeature(_cfg("return_lag", column="volume", lag=1)).compute(df)

    assert np.isfinite(result.to_numpy()).all()
    np.testing.assert_allclose(result.to_numpy(), [0.0, 0.0, 0.2, -1.0, 0.0, 0.6, -1.0])


def test_rsi_is_normalized_to_minus_one_one_range() -> None:
    result = RSIFeature(_cfg("rsi", period=2)).compute(_priced_frame())

    assert np.all(result >= -1.0)
    assert np.all(result <= 1.0)


def test_rsi_matches_wilder_ewm_formula_exactly() -> None:
    df = pd.DataFrame({"close": [100.0, 103.0, 101.0, 105.0, 104.0]})
    period = 3
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).fillna(0)
    loss = (-delta.where(delta < 0, 0)).fillna(0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    total = avg_gain + avg_loss
    # No move yet on the first row: neutral, not oversold (#930).
    rsi = (100 * avg_gain / total.where(total > 0)).fillna(50.0)
    expected = (rsi - 50) / 50

    result = RSIFeature(_cfg("rsi", period=period)).compute(df)

    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), rtol=1e-10)
    assert result.iloc[1] == pytest.approx(1.0, abs=3e-8)
    assert result.iloc[2] < result.iloc[1]


def test_rsi_keeps_its_level_through_a_long_flat_stretch() -> None:
    """Issue #1770: decayed Wilder averages must not drift to oversold."""
    up = pd.DataFrame({"close": 100.0 + 0.01 * np.minimum(np.arange(400), 5)})
    mixed = pd.DataFrame(
        {"close": [100.0, 100.01, 100.02, 100.03, 100.02] + [100.02] * 395}
    )

    up_out = RSIFeature(_cfg("rsi")).compute(up)
    mixed_out = RSIFeature(_cfg("rsi")).compute(mixed)
    legacy = RSIFeature(_cfg("rsi", legacy_formula=True)).compute(up)

    np.testing.assert_allclose(up_out.iloc[5:].to_numpy(), 1.0)
    np.testing.assert_allclose(
        mixed_out.iloc[4:].to_numpy(), mixed_out.iloc[4], rtol=1e-9
    )
    assert legacy.iloc[-1] == pytest.approx(-1.0, abs=1e-6)
    # Scale-free: a series on a micro price scale gives the same values.
    tiny = RSIFeature(_cfg("rsi")).compute(mixed * 1e-9)
    np.testing.assert_allclose(tiny.to_numpy(), mixed_out.to_numpy(), rtol=1e-9)


def test_queue_depletion_accounts_for_best_price_moves():
    """Issue #903: an emptied queue reads 1, a price improvement 0."""
    import pandas as pd

    from trading_rl.features.base import FeatureConfig
    from trading_rl.features.registry import FeatureRegistry

    df = pd.DataFrame(
        {"bid_px_00": [100, 100, 99.99, 100], "bid_sz_00": [100, 40, 500, 50]}
    )
    fixed = FeatureRegistry.create(
        FeatureConfig(name="q", feature_type="queue_depletion", params={"side": "bid"})
    )
    legacy = FeatureRegistry.create(
        FeatureConfig(
            name="q",
            feature_type="queue_depletion",
            params={"side": "bid", "legacy_formula": True},
        )
    )
    assert list(fixed.compute(df)) == pytest.approx([0, 0.6, 1.0, 0.0])
    assert list(legacy.compute(df)) == pytest.approx([0, 0.6, 0.0, 0.9])


def test_cancel_to_trade_ratio_without_trades_is_the_cancel_count():
    """Issue #924."""
    import pandas as pd

    from trading_rl.features.base import FeatureConfig
    from trading_rl.features.registry import FeatureRegistry

    df = pd.DataFrame({"action": ["C"] * 5 + ["T"] + ["C"] * 2})
    feature = FeatureRegistry.create(
        FeatureConfig(name="c", feature_type="cancel_to_trade_ratio", params={})
    )
    assert list(feature.compute(df)) == pytest.approx([1, 2, 3, 4, 5, 5, 6, 7])


def test_rsi_is_neutral_on_a_flat_series():
    """Issue #930: no moves at all is RSI 50 (feature 0), not oversold (-1)."""
    import pandas as pd

    from trading_rl.features.base import FeatureConfig
    from trading_rl.features.registry import FeatureRegistry

    df = pd.DataFrame({"close": [100.0] * 5 + [101.0]})
    feature = FeatureRegistry.create(
        FeatureConfig(name="rsi", feature_type="rsi", params={})
    )
    out = feature.compute(df)
    assert list(out[:5]) == pytest.approx([0.0] * 5)
    assert out.iloc[5] == pytest.approx(1.0)


def test_willr_warmup_rows_are_neutral(monkeypatch):
    """Issue #943: warm-up NaN becomes -0.5, not 0 (the overbought extreme)."""
    import sys
    import types

    import numpy as np
    import pandas as pd

    fake = types.SimpleNamespace(
        WILLR=lambda h, lo, c, timeperiod: np.array([np.nan, np.nan, -20.0])
    )
    from trading_rl.features.registry import FeatureRegistry

    # Importing with a fake talib registers features; undo that afterwards.
    monkeypatch.setattr(FeatureRegistry, "_registry", dict(FeatureRegistry._registry))
    monkeypatch.setitem(sys.modules, "talib", fake)
    monkeypatch.delitem(
        sys.modules, "trading_rl.features.talib_features", raising=False
    )
    from trading_rl.features.base import FeatureConfig
    from trading_rl.features.talib_features import WILLRFeature

    df = pd.DataFrame({"high": [1.0] * 3, "low": [0.0] * 3, "close": [0.5] * 3})
    out = WILLRFeature(
        FeatureConfig(name="w", feature_type="willr", params={})
    ).compute(df)
    assert list(out) == pytest.approx([-0.5, -0.5, -0.2])


def _talib_feature_class(monkeypatch, fake, class_name):
    import sys

    from trading_rl.features.registry import FeatureRegistry

    monkeypatch.setattr(FeatureRegistry, "_registry", dict(FeatureRegistry._registry))
    monkeypatch.setitem(sys.modules, "talib", fake)
    monkeypatch.delitem(
        sys.modules, "trading_rl.features.talib_features", raising=False
    )
    import trading_rl.features.talib_features as module

    return getattr(module, class_name)


def test_bbands_flat_window_is_mid_band(monkeypatch):
    """Issue #956: zero-width bands read 0 (middle), not -1 (lower band)."""
    import types

    close = np.array([100.0] * 4)
    nan = np.nan
    fake = types.SimpleNamespace(
        BBANDS=lambda c, **kw: (
            np.array([nan, 100.0, 102.0, 100.0]),
            np.array([nan, 100.0, 100.0, 100.0]),
            np.array([nan, 100.0, 98.0, 100.0]),
        )
    )
    cls = _talib_feature_class(monkeypatch, fake, "BBANDSFeature")
    df = pd.DataFrame({"close": close})
    new = cls(FeatureConfig(name="b", feature_type="bbands", params={})).compute(df)
    assert list(new) == pytest.approx([0.0, 0.0, 0.0, 0.0])
    legacy = cls(
        FeatureConfig(name="b", feature_type="bbands", params={"legacy_formula": True})
    ).compute(df)
    assert legacy.iloc[1] == pytest.approx(-1.0)


def test_adosc_zero_volume_bar_does_not_explode(monkeypatch):
    """Issue #993: normalise by a rolling volume sum, not the current bar."""
    import types

    fake = types.SimpleNamespace(
        ADOSC=lambda h, lo, c, v, fastperiod, slowperiod: np.array(
            [np.nan, 5000.0, 5000.0]
        )
    )
    cls = _talib_feature_class(monkeypatch, fake, "ADOSCFeature")
    df = pd.DataFrame(
        {
            "high": [1.0] * 3,
            "low": [0.0] * 3,
            "close": [0.5] * 3,
            "volume": [100, 100, 0],
        }
    )
    out = cls(FeatureConfig(name="a", feature_type="adosc", params={})).compute(df)
    assert out.abs().max() < 100
    legacy = cls(
        FeatureConfig(name="a", feature_type="adosc", params={"legacy_formula": True})
    ).compute(df)
    assert legacy.iloc[2] > 1e10


def test_hour_features_follow_exchange_time_across_dst() -> None:
    """Issue #1061: 09:35 New York is UTC hour 14, then 13 after the DST change."""
    df = pd.DataFrame(
        index=pd.DatetimeIndex(["2026-03-06 14:35:00", "2026-03-09 13:35:00"])
    )
    params = {"exchange_tz": "America/New_York"}

    local = HourSinFeature(_cfg("hour_sin", **params)).compute(df)
    utc = HourSinFeature(_cfg("hour_sin")).compute(df)

    assert local.iloc[0] == pytest.approx(local.iloc[1])
    assert utc.iloc[0] != pytest.approx(utc.iloc[1])

    fractional = {**params, "fractional_hours": True}
    cos = HourCosFeature(_cfg("hour_cos", **fractional)).compute(df)
    assert cos.iloc[0] == pytest.approx(np.cos(2 * np.pi * (9 + 35 / 60) / 24))


def test_day_of_week_uses_exchange_tz_when_set():
    # Friday 18:00 and 19:00 ET in winter; 19:00 ET is Saturday 00:00 UTC
    # (#1825).
    df = pd.DataFrame(
        index=pd.DatetimeIndex(["2024-01-12 23:00:00", "2024-01-13 00:00:00"])
    )
    params = {"exchange_tz": "America/New_York"}
    friday = 4 / 7.0

    sin = DayOfWeekSinFeature(_cfg("day_of_week_sin", **params)).compute(df)
    cos = DayOfWeekCosFeature(_cfg("day_of_week_cos", **params)).compute(df)
    np.testing.assert_allclose(sin, np.sin(2 * np.pi * friday))
    np.testing.assert_allclose(cos, np.cos(2 * np.pi * friday))

    # Without the param the index's own (UTC) day is kept for old checkpoints.
    utc = DayOfWeekSinFeature(_cfg("day_of_week_sin")).compute(df)
    assert utc.iloc[1] == pytest.approx(np.sin(2 * np.pi * 5 / 7.0))


def test_transform_split_anchors_val_trend_at_val_start():
    """Val trend restarts at 1.0 in transform_split, as in prepare_data (#1500)."""
    from trading_rl.features import FeaturePipeline
    from trading_rl.features.base import FeatureConfig

    idx = pd.date_range("2024-01-02 15:00", periods=10, freq="1min")
    df = pd.DataFrame({"close": np.linspace(100, 109, 10)}, index=idx)
    train, val = df.iloc[:6], df.iloc[6:]
    p = FeaturePipeline(
        [FeatureConfig(name="trend", feature_type="trend", normalize=False)]
    )
    p.fit(train)
    _, val_feat = p.transform_split(train, val)
    assert val_feat["feature_trend"].iloc[0] == pytest.approx(1.0)


def test_detect_session_breaks_ignores_regular_sparse_bars():
    """Daily/4h bars are not one session per row (#1496)."""
    from trading_rl.features.utils import detect_session_breaks

    assert detect_session_breaks(pd.bdate_range("2023-01-02", periods=30)) == [0]
    assert detect_session_breaks(
        pd.date_range("2023-01-02", periods=30, freq="4h")
    ) == [0]
    intraday = pd.date_range("2024-01-02 09:00", periods=5, freq="1min").append(
        pd.date_range("2024-01-03 09:00", periods=5, freq="1min")
    )
    assert detect_session_breaks(intraday) == [0, 5]


def test_detect_session_breaks_keeps_overnight_gaps_of_hourly_bars():
    """Hourly bars at the 1h default threshold keep overnight breaks (#1607)."""
    from trading_rl.features.utils import detect_session_breaks

    idx = pd.DatetimeIndex([])
    for day in ("2024-01-02", "2024-01-03", "2024-01-04"):
        idx = idx.append(pd.date_range(f"{day} 09:30", periods=7, freq="1h"))
    assert detect_session_breaks(idx, 1.0) == [0, 7, 14]


def test_from_yaml_top_level_normalization_keys_are_defaults(tmp_path):
    """Top-level normalization keys reach every feature entry (#1499)."""
    from trading_rl.features import FeaturePipeline

    path = tmp_path / "set.yaml"
    path.write_text(
        "use_time_weights: true\n"
        "session_break_threshold_hours: 4.0\n"
        "normalization_method: rolling\n"
        "features:\n"
        "  - {name: a, feature_type: log_return}\n"
        "  - {name: b, feature_type: log_return, session_break_threshold_hours: 2.0}\n"
    )
    pipeline = FeaturePipeline.from_yaml(str(path))
    cfgs = [f.config for f in pipeline.features]
    assert all(c.use_time_weights for c in cfgs)
    assert all(c.normalization_method == "rolling" for c in cfgs)
    assert [c.session_break_threshold_hours for c in cfgs] == [4.0, 2.0]


@pytest.mark.parametrize("feature_class", [HourSinFeature, HourCosFeature])
def test_hour_defaults_to_utc_for_an_aware_index(feature_class) -> None:
    """#2069: one instant has one default encoding whatever the index zone."""
    new_york = pd.DatetimeIndex(["2024-01-02 09:00"], tz="America/New_York")
    values = [
        feature_class(_cfg("hour")).compute(pd.DataFrame(index=index)).iloc[0]
        for index in (
            new_york,
            new_york.tz_convert("UTC"),
            new_york.tz_convert("UTC").tz_localize(None),
        )
    ]
    assert values[0] == values[1] == values[2]


@pytest.mark.parametrize("lag", [0.9, 1.5])
def test_return_lag_rejects_fractional_lags(lag: float) -> None:
    """#2091."""
    from trading_rl.features.price_features import ReturnLagFeature

    with pytest.raises(ValueError, match="integer lag"):
        ReturnLagFeature(_cfg("return_lag", lag=lag))
    ReturnLagFeature(_cfg("return_lag", lag=2.0))


@pytest.mark.parametrize("key", ["notional", "bid_notional", "ask_notional"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_price_vamp_rejects_non_finite_notional(key: str, value: float) -> None:
    """#2153."""
    from trading_rl.features.lob_book_features import PriceVampFeature

    with pytest.raises(ValueError, match="finite"):
        PriceVampFeature(_cfg("price_vamp", **{key: value})).required_columns()
