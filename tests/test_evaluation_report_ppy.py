"""Issue #905: index-derived periods per year for bars longer than one hour."""

import pandas as pd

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
