"""Pandas-3-safe patch for the ``gym_trading_env`` crypto downloader.

``gym_trading_env.downloader._download_symbol`` computes the candle length as
``int(pd.Timedelta(timeframe).to_timedelta64() / 1E6)``, which raises under
pandas 3 (#1717), and its row filter drops the first candle and keeps the
still-open current one (#1795). Both the ``fetch_crypto`` script and the
training-time auto-download (``download_trading_data``) install the corrected
coroutine below so every download goes through the same code (#1883).
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def timeframe_ms(timeframe: str) -> int:
    """Length of one candle in milliseconds, independent of pandas' unit.

    Under pandas 3 ``pd.Timedelta(...).to_timedelta64()`` is in microseconds,
    so gym_trading_env's ``int(td64 / 1E6)`` both raises and uses the wrong
    unit. Integer division by a 1 ms Timedelta is unit-agnostic.

    Parameters
    ----------
    timeframe : str
        Candle length in pandas notation, e.g. ``"1m"`` or ``"1h"``.

    Returns
    -------
    int
        Candle length in milliseconds.
    """
    return int(pd.Timedelta(timeframe) // pd.Timedelta(milliseconds=1))


async def _download_symbol(
    exchange: Any,
    symbol: str,
    timeframe: str = "5m",
    since: int = 0,
    until: int = 0,
    limit: int = 1000,
    pause_every: int = 10,
    pause: float = 1,
) -> pd.DataFrame:
    """Corrected copy of ``gym_trading_env.downloader._download_symbol`` (#1717).

    Identical paging, except the candle length comes from :func:`timeframe_ms`
    instead of the library's pandas-2-only arithmetic. The row filter also
    differs: the candle that opens exactly at ``since`` is kept, and only
    candles that have closed by ``until`` are kept (#1795).
    """
    import asyncio

    from gym_trading_env.downloader import _ohlcv

    step_ms = timeframe_ms(timeframe)
    tasks = []
    results = []
    for step_since in range(since, until, limit * step_ms):
        tasks.append(
            asyncio.create_task(
                _ohlcv(exchange, symbol, timeframe, limit, step_since, step_ms)
            )
        )
        if len(tasks) >= pause_every:
            results.extend(await asyncio.gather(*tasks))
            await asyncio.sleep(pause)
            tasks = []
    if tasks:
        results.extend(await asyncio.gather(*tasks))
    final_df = pd.concat(results, ignore_index=True)
    # ccxt returns candles opening at or after `since`, so a strict bound
    # dropped the first candle of the start date. `until` is "now" in the
    # library, so the still-open current candle (partial volume, provisional
    # close) must be excluded rather than saved as a complete bar.
    final_df = final_df.loc[
        (final_df["timestamp_open"] >= since)
        & (final_df["timestamp_open"] + step_ms <= until),
        :,
    ]
    del final_df["timestamp_open"]
    final_df = final_df.set_index("date_open", drop=True).sort_index()
    return final_df.dropna().drop_duplicates()


def patched_download() -> Any:
    """Install the corrected ``_download_symbol`` and return ``download``.

    ``_download_symbols`` resolves ``_download_symbol`` from the module
    globals at call time, so rebinding it routes every download through the
    fixed copy. Rebinding is idempotent.

    Returns
    -------
    Callable
        ``gym_trading_env.downloader.download``.
    """
    from gym_trading_env import downloader

    downloader._download_symbol = _download_symbol
    return downloader.download
