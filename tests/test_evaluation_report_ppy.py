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
    [("B", 252), ("D", 252), ("W-FRI", 52), ("MS", 12), ("QS", 4), ("2B", 126)],
)
def test_index_ppy_scales_with_daily_or_lower_spacing(freq: str, expected: int) -> None:
    # Monthly/quarterly bars were mapped to 52 and 2-day bars to 252 (#1523).
    index = pd.date_range("2015-01-01", periods=120, freq=freq)
    frame = pd.DataFrame({"close": range(120)}, index=index)
    assert _periods_per_year_from_index(frame) == expected
