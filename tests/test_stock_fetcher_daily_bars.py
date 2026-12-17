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



def test_bare_date_request_window_uses_exchange_midnight() -> None:
    # Winter: New York midnight is 05:00 UTC; the end is the next NY midnight.
    assert (
        StockDataFetcher._exchange_start("2024-01-03") == "2024-01-03T05:00:00+00:00"
    )
    assert (
        StockDataFetcher._inclusive_end("2024-01-05") == "2024-01-06T05:00:00+00:00"
    )
    # Summer (EDT) and the day after the spring-forward change.
    assert (
        StockDataFetcher._exchange_start("2024-07-01") == "2024-07-01T04:00:00+00:00"
    )
    assert (
        StockDataFetcher._inclusive_end("2024-03-09") == "2024-03-10T05:00:00+00:00"
    )
    assert (
        StockDataFetcher._inclusive_end("2024-03-10") == "2024-03-11T04:00:00+00:00"
    )
    # Explicit timestamps are passed through unchanged.
    assert (
        StockDataFetcher._exchange_start("2024-01-03T14:30:00+00:00")
        == "2024-01-03T14:30:00+00:00"
    )
    assert (
        StockDataFetcher._inclusive_end("2024-01-05T21:00:00+00:00")
        == "2024-01-05T21:00:00+00:00"
    )




def test_daily_source_bars_keep_their_own_date() -> None:
    # ohlcv-1d bars are stamped at 00:00 UTC; they must not slip a day (#1554).
    idx = pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05"], utc=True)
    bars = pd.DataFrame(
        {
            "open": [10.0, 20.0, 30.0],
            "high": [10.0, 20.0, 30.0],
            "low": [10.0, 20.0, 30.0],
            "close": [10.0, 20.0, 30.0],
            "volume": [100, 200, 300],
        },
        index=idx,
    )
    out = StockDataFetcher()._convert_to_ohlcv(bars, schema="ohlcv-1d", timeframe="1d")

    assert list(out.index) == list(idx)
    assert list(out["open"]) == [10.0, 20.0, 30.0]


def test_single_daily_source_bar_keeps_its_own_date() -> None:
    # One day of ohlcv-1d, for one or two symbols, has no bar spacing to
    # infer the width from; the schema must still keep the date (#1749).
    idx = pd.to_datetime(["2024-01-03", "2024-01-03"], utc=True)
    bars = pd.DataFrame(
        {
            "open": [10.0, 20.0],
            "high": [10.0, 20.0],
            "low": [10.0, 20.0],
            "close": [10.0, 20.0],
            "volume": [100, 200],
            "symbol": ["AAPL", "MSFT"],
        },
        index=idx,
    )
    fetcher = StockDataFetcher()
    for frame in (bars.iloc[:1].drop(columns="symbol"), bars):
        out = fetcher._convert_to_ohlcv(frame, schema="ohlcv-1d", timeframe="1d")
        assert set(out.index) == {pd.Timestamp("2024-01-03", tz="UTC")}



def test_four_hour_bars_drop_overnight_empty_bin() -> None:
    # Winter 04:00-20:00 ET trading leaves exactly one empty 4h UTC bin (#1555).
    ts = pd.date_range("2024-01-03 09:00", "2024-01-04 00:59", freq="min", tz="UTC")
    ts = ts.append(
        pd.date_range("2024-01-04 09:00", "2024-01-05 00:59", freq="min", tz="UTC")
    )
    df = pd.DataFrame({"price": 100.0, "volume": 1}, index=ts)
    out = StockDataFetcher._resample_ohlcv(df, "4h")

    assert (out["volume"] > 0).all()



def test_calendar_offsets_span_exchange_days() -> None:
    # Monthly bars must follow exchange months, not UTC months (#1557).
    for timeframe in ("1d", "1W", "1ME", "1MS", "1QE"):
        assert StockDataFetcher._spans_exchange_days(timeframe), timeframe
    assert not StockDataFetcher._spans_exchange_days("4h")


def test_monthly_ohlcv_keeps_after_hours_in_their_month() -> None:
    ts = pd.to_datetime(
        [
            "2024-01-31 14:30",  # 09:30 ET
            "2024-01-31 20:59",  # 15:59 ET
            "2024-02-01 00:30",  # 19:30 ET, after hours, still Jan 31
            "2024-02-01 14:30",
            "2024-02-01 20:59",
        ],
        utc=True,
    )
    df = pd.DataFrame(
        {"price": [100.0, 101.0, 90.0, 102.0, 103.0], "volume": [1] * 5}, index=ts
    )
    out = StockDataFetcher._resample_ohlcv(df, "1ME")

    jan, feb = out.iloc[0], out.iloc[1]
    assert (jan["open"], jan["low"], jan["close"]) == (100.0, 90.0, 90.0)
    assert (feb["open"], feb["low"], feb["close"]) == (102.0, 102.0, 103.0)


def test_day_bar_schema_request_window_keeps_utc_dates() -> None:
    # ohlcv-1d bars sit at 00:00 UTC; NY-midnight bounds would shift the
    # returned days by one (#1724). Intraday schemas keep the #1552 window.
    assert StockDataFetcher._exchange_start("2024-01-03", "ohlcv-1d") == "2024-01-03"
    assert StockDataFetcher._inclusive_end("2024-01-05", "ohlcv-1d") == "2024-01-06"
    assert (
        StockDataFetcher._exchange_start("2024-01-03", "ohlcv-1h")
        == "2024-01-03T05:00:00+00:00"
    )
    assert (
        StockDataFetcher._inclusive_end("2024-01-05", "trades")
        == "2024-01-06T05:00:00+00:00"
    )


def test_ohlcv_1d_download_returns_requested_days(monkeypatch) -> None:
    import types

    monkeypatch.setenv("DATABENTO_API_KEY", "dummy")
    days = pd.date_range("2024-01-01", "2024-01-10", freq="D", tz="UTC")
    bars = pd.DataFrame(
        {
            "open": range(1, 11),
            "high": range(1, 11),
            "low": range(1, 11),
            "close": range(1, 11),
            "volume": 100,
        },
        index=days.rename("ts_event"),
    )

    class _Store:
        def __init__(self, df: pd.DataFrame) -> None:
            self.df = df

        def to_df(self) -> pd.DataFrame:
            return self.df

    class _Timeseries:
        def get_range(self, **req):
            # Mimic Databento: bare dates are UTC midnight, end is exclusive.
            start = pd.Timestamp(req["start"])
            end = pd.Timestamp(req["end"])
            start = start if start.tzinfo else start.tz_localize("UTC")
            end = end if end.tzinfo else end.tz_localize("UTC")
            return _Store(bars[(bars.index >= start) & (bars.index < end)])

    class _Historical:
        def __init__(self, key: str) -> None:
            self.timeseries = _Timeseries()

    fake = types.SimpleNamespace(Historical=_Historical)
    monkeypatch.setattr(
        StockDataFetcher, "_import_databento", staticmethod(lambda: fake)
    )
    out = StockDataFetcher().fetch_market_data(
        ["AAPL"],
        "2024-01-03",
        "2024-01-05",
        schema="ohlcv-1d",
        timeframe="1d",
        save_to_file=False,
    )

    assert list(out["open"]) == [3, 4, 5]


def _extended_hours_trades(days: list[str]) -> pd.DataFrame:
    # One trade every 30 minutes over the 04:00-20:00 ET session, stored in UTC.
    stamps: list[pd.Timestamp] = []
    for day in days:
        start = pd.Timestamp(f"{day} 04:00", tz="America/New_York")
        stamps += list(pd.date_range(start, periods=32, freq="30min"))
    index = pd.DatetimeIndex(stamps).tz_convert("UTC")
    return pd.DataFrame({"price": 100.0, "volume": 1.0}, index=index)


def test_four_hour_bars_follow_exchange_session_in_both_seasons() -> None:
    # On the UTC grid winter days got a 3-hour first bar and a 1-hour stub
    # stamped the next UTC date (#1826).
    for days in (["2024-01-09", "2024-01-10"], ["2024-07-09", "2024-07-10"]):
        trades = _extended_hours_trades(days)
        for out in (
            StockDataFetcher._resample_ohlcv(trades, "4h"),
            StockDataFetcher._resample_bars(
                trades.assign(open=100.0, high=100.0, low=100.0, close=100.0)[
                    ["open", "high", "low", "close", "volume"]
                ],
                "4h",
            ),
        ):
            local = out.index.tz_convert("America/New_York")
            assert str(out.index.tz) == "UTC"
            assert list(local.hour) == [4, 8, 12, 16] * 2
            assert (out["volume"] == 8.0).all()
