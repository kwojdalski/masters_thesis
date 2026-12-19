"""Issue #905: index-derived periods per year for bars longer than one hour."""

import pandas as pd
import pytest

from trading_rl.evaluation.report import _periods_per_year_from_index


def _rth_bars(times: list[str], days: int = 20) -> pd.DataFrame:
    stamps = [
        pd.Timestamp(f"{d.date()} {t}")
        for d in pd.bdate_range("2024-01-02", periods=days)
        for t in times
    ]
    return pd.DataFrame({"x": range(len(stamps))}, index=pd.DatetimeIndex(stamps))


def test_four_hour_bars_exclude_overnight_gaps():
    assert _periods_per_year_from_index(_rth_bars(["09:30", "13:30"])) == 410


def test_hourly_bars_unchanged():
    hours = [f"{h:02d}:30" for h in range(9, 16)]
    assert _periods_per_year_from_index(_rth_bars(hours)) == 1638


@pytest.mark.parametrize(
    ("freq", "expected"),
    [
        ("B", 252),
        ("D", 365),
        ("2D", 182),
        ("W-FRI", 52),
        ("MS", 12),
        ("QS", 4),
        ("2B", 126),
    ],
)
def test_index_ppy_scales_with_daily_or_lower_spacing(freq: str, expected: int) -> None:
    # Monthly/quarterly bars were mapped to 52 and 2-day bars to 252 (#1523).
    index = pd.date_range("2015-01-01", periods=120, freq=freq)
    frame = pd.DataFrame({"close": range(120)}, index=index)
    assert _periods_per_year_from_index(frame) == expected


def test_extended_hours_bars_use_observed_session_length():
    # 04:00-20:00 ET hourly bars have 16 bars a day, not 6.5 (#1827).
    hours = [f"{h:02d}:00" for h in range(4, 20)]
    assert _periods_per_year_from_index(_rth_bars(hours)) == 252 * 16


def test_regular_session_bars_keep_us_equity_convention():
    # Hourly bars stamped 09:00..16:00 span seven hours but are still
    # regular-session data.
    hours = [f"{h:02d}:00" for h in range(9, 17)]
    assert _periods_per_year_from_index(_rth_bars(hours)) == 1638


def test_continuous_hourly_bars_use_calendar_year():
    index = pd.date_range("2024-01-01", periods=24 * 60, freq="1h", tz="UTC")
    frame = pd.DataFrame({"x": range(len(index))}, index=index)
    assert _periods_per_year_from_index(frame) == 8760


def test_short_gapless_window_infers_from_whole_index_not_window_length():
    # #1861: a 20-bar 24/7 split was annualized with 5040, longer splits with 8760.
    index = pd.date_range("2024-01-01", periods=1200, freq="1h", tz="UTC")
    full = pd.DataFrame({"close": range(1200)}, index=index)
    train, val, test = full.iloc[:700], full.iloc[700:1180], full.iloc[1180:]

    from trading_rl.data.preparation import _stamp_dataset_periods_per_year

    _stamp_dataset_periods_per_year(train, val, test)
    assert len(test) == 20
    for split in (train, val, test, test.iloc[1:], test.iloc[:5]):
        assert _periods_per_year_from_index(split) == 8760


def test_daily_24_7_bars_use_calendar_year():
    # Daily crypto bars got 252 while the same market at 12h got 730 (#1926).
    index = pd.date_range("2022-01-01", periods=730, freq="D")
    assert _periods_per_year_from_index(pd.DataFrame({"c": 0.0}, index=index)) == 365
    half_day = pd.date_range("2022-01-01", periods=1460, freq="12h")
    frame = pd.DataFrame({"c": 0.0}, index=half_day)
    assert _periods_per_year_from_index(frame) == 730


def test_business_day_bars_with_a_stray_weekend_row_keep_252():
    index = pd.bdate_range("2022-01-03", periods=500).append(
        pd.DatetimeIndex([pd.Timestamp("2024-01-06")])
    )
    frame = pd.DataFrame({"c": 0.0}, index=index.sort_values())
    assert _periods_per_year_from_index(frame) == 252
