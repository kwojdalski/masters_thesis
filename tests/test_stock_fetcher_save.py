"""Regression test for _save_stock_data naming files after requested symbols
instead of symbols actually present in the fetched data (issue #464)."""

from __future__ import annotations

import pandas as pd
import pytest

from trading_rl.data_fetchers.stock_fetcher import StockDataFetcher


class TestSaveStockDataFilename:
    def test_filename_reflects_symbols_actually_present_not_requested(
        self, tmp_path, caplog
    ):
        fetcher = StockDataFetcher(output_dir=str(tmp_path))
        df = pd.DataFrame(
            {
                "symbol": ["AAPL", "AAPL"],
                "price": [100.0, 101.0],
            }
        )

        fetcher._save_stock_data(
            df,
            symbols=["AAPL", "MSFT"],
            start_date="2024-01-02",
            end_date="2024-01-03",
            file_suffix="1h",
            output_filename=None,
        )

        written = list(tmp_path.glob("*.parquet"))
        assert len(written) == 1
        assert written[0].name == "AAPL_2024-01-02_2024-01-03_1h.parquet"
        assert "MSFT" not in written[0].name

    def test_filename_unchanged_when_requested_symbols_match_data(self, tmp_path):
        fetcher = StockDataFetcher(output_dir=str(tmp_path))
        df = pd.DataFrame({"symbol": ["AAPL", "AAPL"], "price": [100.0, 101.0]})

        fetcher._save_stock_data(
            df,
            symbols=["AAPL"],
            start_date="2024-01-02",
            end_date="2024-01-03",
            file_suffix="1h",
            output_filename=None,
        )

        written = list(tmp_path.glob("*.parquet"))
        assert len(written) == 1
        assert written[0].name == "AAPL_2024-01-02_2024-01-03_1h.parquet"


@pytest.mark.parametrize("as_column", [False, True])
def test_tied_trades_keep_feed_order_when_sorted(as_column):
    """Issue #1997: an unstable sort changed which tied trade closed the bar."""
    n = 1000
    tied = pd.Timestamp("2026-03-02 15:00", tz="UTC")
    times = pd.DatetimeIndex([tied + pd.Timedelta("1s"), *[tied] * n], name="timestamp")
    df = pd.DataFrame({"price": range(n + 1)}, index=times)
    if as_column:
        df = df.reset_index()

    expected = [*range(1, n + 1), 0]
    normalized = StockDataFetcher._normalize_databento_frame(df, symbols=["AAPL"])
    assert normalized["price"].tolist() == expected
    assert StockDataFetcher._ensure_datetime_index(df)["price"].tolist() == expected


def test_mixed_instruments_without_symbol_are_rejected(tmp_path):
    """Issue #1996: two instruments were aggregated into one OHLC bar."""
    fetcher = StockDataFetcher(output_dir=str(tmp_path))
    df = pd.DataFrame(
        {"price": [10.0, 500.0], "size": [1, 1], "instrument_id": [1, 2]},
        index=pd.to_datetime(["2026-03-02 15:00", "2026-03-02 15:01"], utc=True),
    )

    with pytest.raises(ValueError, match="several instruments"):
        fetcher._convert_to_ohlcv(df, schema="trades", timeframe="1h")
    # One symbol can change instrument ID between days, so a label is enough.
    bars = fetcher._convert_to_ohlcv(
        df.assign(symbol="AAPL"), schema="trades", timeframe="1h"
    )
    assert len(bars) == 1


def test_zero_flat_fill_creates_no_bars():
    """Issue #2108: an explicit zero fell back to the four-hour default."""
    df = pd.DataFrame(
        {"price": [10.0, 11.0]},
        index=pd.to_datetime(["2026-03-02 15:00", "2026-03-02 17:00"], utc=True),
    )

    assert len(StockDataFetcher._resample_ohlcv(df, "1h", pd.Timedelta(0))) == 2
    assert len(StockDataFetcher._resample_ohlcv(df, "1h")) == 3
