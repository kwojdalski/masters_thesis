"""Regression tests for the shared pandas-3-safe crypto downloader."""

import datetime
import types
from pathlib import Path

import pandas as pd
import pytest


def test_download_trading_data_uses_patched_downloader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1883: the training-time download used the unpatched library code."""
    from gym_trading_env import downloader

    from trading_rl.data.loading import download_trading_data

    hour = 3_600_000

    class FakeExchange:
        def __init__(self, _opts):
            pass

        async def fetch_ohlcv(self, symbol, timeframe, limit, since):
            return [[since + i * hour, 1.0, 2.0, 0.5, 1.5, 10.0] for i in range(limit)]

        async def close(self):
            pass

    async def unpatched(*_args, **_kwargs):
        raise AssertionError("library _download_symbol was not replaced")

    # Stand-in for the library coroutine, which raises under pandas 3; the
    # test fails unless download_trading_data installs the fix itself.
    monkeypatch.setattr(downloader, "_download_symbol", unpatched)
    monkeypatch.setattr(downloader, "ccxt", types.SimpleNamespace(binance=FakeExchange))
    monkeypatch.setattr(
        downloader,
        "EXCHANGE_LIMIT_RATES",
        {"binance": {"limit": 24, "pause_every": 100, "pause": 0}},
    )
    since = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
    until = since + datetime.timedelta(days=1, minutes=30)
    real_download = downloader.download

    def download_with_until(**kwargs):
        # Pin "now" so the still-open candle at the end is deterministic.
        return real_download(**kwargs, until=until)

    monkeypatch.setattr(downloader, "download", download_with_until)

    download_trading_data(["binance"], ["BTC/USDT"], "1h", str(tmp_path), since=since)

    df = pd.read_pickle(tmp_path / "binance-BTCUSDT-1h.pkl")  # noqa: S301
    # 24 closed candles: the start candle is kept and the still-open candle
    # of the next day is dropped (#1795).
    assert len(df) == 24
    assert df.index[0].hour == 0 and df.index[0].day == 1
