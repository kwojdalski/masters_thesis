"""Daily bars follow the exchange calendar day, not UTC midnight (#1508)."""

import pandas as pd

from trading_rl.data_fetchers.stock_fetcher import StockDataFetcher


def _winter_trades() -> pd.DataFrame:
    # Mon 09:30, 15:59 and 19:30 (after-hours) ET; Tue 09:30 and 15:59 ET.
    ts = pd.to_datetime(
        [
            "2026-01-12 14:30",
            "2026-01-12 20:59",
            "2026-01-13 00:30",
            "2026-01-13 14:30",
            "2026-01-13 20:59",
        ],
        utc=True,
    )
    return pd.DataFrame(
        {"price": [100.0, 101.0, 90.0, 102.0, 103.0], "volume": [10] * 5}, index=ts
    )


def test_daily_ohlcv_keeps_after_hours_trades_in_their_own_day() -> None:
    out = StockDataFetcher._resample_ohlcv(_winter_trades(), "1d")

    assert len(out) == 2
    monday, tuesday = out.iloc[0], out.iloc[1]
    assert (monday["open"], monday["close"], monday["low"]) == (100.0, 90.0, 90.0)
    assert (tuesday["open"], tuesday["low"], tuesday["high"]) == (102.0, 102.0, 103.0)
    assert str(out.index.tz) == "UTC"


def test_daily_bars_resample_uses_exchange_day() -> None:
    idx = _winter_trades().index
    bars = pd.DataFrame(
        {
            "open": [1.0, 2.0, 3.0, 4.0, 5.0],
            "high": [1.0, 2.0, 3.0, 4.0, 5.0],
            "low": [1.0, 2.0, 3.0, 4.0, 5.0],
            "close": [1.0, 2.0, 3.0, 4.0, 5.0],
            "volume": [1] * 5,
        },
        index=idx,
    )
    out = StockDataFetcher._resample_bars(bars, "1d")

    assert list(out["volume"]) == [3, 2]
    assert out["open"].iloc[1] == 4.0
