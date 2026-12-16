#!/usr/bin/env python
"""
Download cryptocurrency data from exchanges.

Interactive mode: python scripts/fetch_crypto.py
CLI mode: python scripts/fetch_crypto.py --exchange binance --symbols BTC/USDT --timeframe 1h --start-date 2024-01-01
"""

import datetime
import sys
from pathlib import Path
from typing import Annotated

import typer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cli.legacy import renamed
from logger import get_logger

logger = get_logger(__name__)

app = typer.Typer(help="Download cryptocurrency data from exchanges")


_EXCHANGE_DESCRIPTIONS = {
    "bitfinex2": "Bitfinex - High liquidity, good historical data",
    "binance": "Binance - Largest exchange by volume",
    "huobi": "Huobi - Large global exchange",
}


def supported_exchanges() -> dict[str, str]:
    """Exchanges gym_trading_env can download (its EXCHANGE_LIMIT_RATES keys).

    Other ccxt exchanges raise KeyError inside the library before any request.
    """
    from gym_trading_env.downloader import EXCHANGE_LIMIT_RATES

    return {
        name: _EXCHANGE_DESCRIPTIONS.get(name, name) for name in EXCHANGE_LIMIT_RATES
    }


def timeframe_ms(timeframe: str) -> int:
    """Length of one candle in milliseconds, independent of pandas' unit.

    Under pandas 3 ``pd.Timedelta(...).to_timedelta64()`` is in microseconds,
    so gym_trading_env's ``int(td64 / 1E6)`` both raises and uses the wrong
    unit. Integer division by a 1 ms Timedelta is unit-agnostic.
    """
    import pandas as pd

    return int(pd.Timedelta(timeframe) // pd.Timedelta(milliseconds=1))


async def _download_symbol(
    exchange,
    symbol: str,
    timeframe: str = "5m",
    since: int = 0,
    until: int = 0,
    limit: int = 1000,
    pause_every: int = 10,
    pause: float = 1,
):
    """Corrected copy of ``gym_trading_env.downloader._download_symbol`` (#1717).

    Identical paging, except the candle length comes from :func:`timeframe_ms`
    instead of the library's pandas-2-only arithmetic. The row filter also
    differs: the candle that opens exactly at ``since`` is kept, and only
    candles that have closed by ``until`` are kept (#1795).
    """
    import asyncio

    import pandas as pd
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


def check_dependencies():
    """Check if required packages are installed."""
    try:
        from gym_trading_env import downloader
        from gym_trading_env.downloader import download

        # _download_symbols resolves _download_symbol from the module globals,
        # so rebinding it here routes every download through the fixed copy.
        downloader._download_symbol = _download_symbol
        return download
    except ImportError:
        logger.error("gym_trading_env package not found")
        logger.info("To fix this, run: pip install gym-trading-env")
        raise typer.Exit(code=1) from None


def downloaded_filename(exchange: str, symbol: str, timeframe: str) -> str:
    """File name gym_trading_env.downloader writes for one symbol.

    The library pickles each frame (``df.to_pickle``), so the suffix is
    ``.pkl``; the project loader reads ``.pkl`` directly.
    """
    return f"{exchange}-{symbol.replace('/', '')}-{timeframe}.pkl"


def parse_date(date_str: str) -> datetime.datetime:
    """Parse date string to datetime."""
    try:
        year, month, day = map(int, date_str.split("-"))
        return datetime.datetime(year=year, month=month, day=day, tzinfo=datetime.UTC)
    except (ValueError, AttributeError) as e:
        logger.error(f"Invalid date format: {date_str}. Expected YYYY-MM-DD")
        raise typer.BadParameter(f"Invalid date format: {date_str}") from e


@app.command(cls=renamed({"--output-dir": "--output"}))
def download_crypto(
    exchange: Annotated[
        str,
        typer.Option(
            "--exchange",
            "-e",
            help="Exchange name (bitfinex2, binance, huobi)",
        ),
    ] = "bitfinex2",
    symbols: Annotated[
        str,
        typer.Option(
            "--symbols",
            "-s",
            help="Trading pair(s), comma-separated (e.g., BTC/USDT or BTC/USDT,ETH/USDT)",
        ),
    ] = "BTC/USDT",
    timeframe: Annotated[
        str,
        typer.Option(
            "--timeframe", "-t", help="Timeframe for candles (1m, 5m, 1h, 4h, 1d)"
        ),
    ] = "1h",
    start_date: Annotated[
        str,
        typer.Option("--start-date", "-d", help="Start date (YYYY-MM-DD)"),
    ] = "2024-01-01",
    output_dir: Annotated[
        str,
        typer.Option("--output", "-o", help="Output directory"),
    ] = "data/raw/crypto",
    interactive: Annotated[
        bool,
        typer.Option("--interactive", "-i", help="Run in interactive mode"),
    ] = False,
):
    """Download cryptocurrency data from exchanges."""
    # Check dependencies
    download = check_dependencies()

    logger.info("Cryptocurrency Data Downloader (via gym_trading_env)")

    # Available exchanges
    exchanges_info = supported_exchanges()

    # Interactive mode
    if interactive:
        logger.info("Running in interactive mode")
        logger.info("\nAvailable exchanges:")
        for exch, desc in exchanges_info.items():
            logger.info(f"  {exch:15s} - {desc}")

        # Exchange selection
        typer.echo("\nSelect exchange:")
        exchange_map = {str(i): name for i, name in enumerate(exchanges_info, 1)}
        for key, name in exchange_map.items():
            typer.echo(f"  {key}. {name}")
        exchange_choice = typer.prompt(
            f"Choose [1-{len(exchange_map)}, default: 1]", default="1"
        )
        exchange = exchange_map.get(exchange_choice, "bitfinex2")

        # Symbols
        symbols = typer.prompt(
            "Enter trading pair(s) [comma-separated, e.g., BTC/USDT]",
            default="BTC/USDT",
        ).upper()

        # Timeframe
        typer.echo("\nSelect timeframe:")
        typer.echo("  1. 1 hour (1h)")
        typer.echo("  2. 1 day (1d)")
        typer.echo("  3. 5 minutes (5m)")
        typer.echo("  4. 1 minute (1m)")
        typer.echo("  5. 4 hours (4h)")
        timeframe_choice = typer.prompt("Choose [1-5, default: 1]", default="1")

        timeframe_map = {
            "1": "1h",
            "2": "1d",
            "3": "5m",
            "4": "1m",
            "5": "4h",
        }
        timeframe = timeframe_map.get(timeframe_choice, "1h")

        # Date range
        start_date = typer.prompt("Start date (YYYY-MM-DD)", default="2024-01-01")

    if exchange not in exchanges_info:
        raise typer.BadParameter(
            f"Unsupported exchange '{exchange}'. "
            f"Supported: {', '.join(exchanges_info)}",
            param_hint="--exchange",
        )

    # Parse symbols
    symbols_list = [s.strip() for s in symbols.split(",")]
    logger.info(f"Symbols to download: {symbols_list}")

    # Parse start date
    since = parse_date(start_date)

    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_path.absolute()}")

    # Download
    logger.info("Starting download...")
    logger.info(f"Exchange: {exchange}")
    logger.info(f"Symbols: {symbols_list}")
    logger.info(f"Timeframe: {timeframe}")
    logger.info(f"Since: {since.strftime('%Y-%m-%d')}")

    try:
        download(
            exchange_names=[exchange],
            symbols=symbols_list,
            timeframe=timeframe,
            dir=str(output_path),
            since=since,
        )

        logger.info("Download completed successfully")

        # Show downloaded files
        logger.info("\nDownloaded files:")
        for symbol in symbols_list:
            filename = downloaded_filename(exchange, symbol, timeframe)
            file_path = output_path / filename
            if file_path.exists():
                logger.info(f"  {filename}")
            else:
                logger.warning(f"  {filename} (not found)")

        logger.info("\nNext steps:")
        example_file = downloaded_filename(exchange, symbols_list[0], timeframe)

        typer.echo("\n1. Inspect the data:")
        typer.echo(
            f"   python -c \"import pandas as pd; df = pd.read_pickle('{output_path}/{example_file}'); "
            f'print(df.info()); print(df.head())"'
        )

        typer.echo("\n2. Use in training:")
        typer.echo("   Update your scenario YAML config:")
        typer.echo("   data:")
        typer.echo(f"     data_path: './{output_path}/{example_file}'")
        typer.echo("     download_data: false")

        typer.echo("\n3. Available columns:")
        typer.echo("   OHLCV data: open, high, low, close, volume")

    except Exception as e:
        logger.opt(exception=True).error("Failed to download data: {}", e)
        logger.info("\nTroubleshooting:")
        logger.info("1. Check your internet connection")
        logger.info("2. Verify the symbol exists on the exchange")
        logger.info("3. Try a different exchange or timeframe")
        logger.info("4. Check if gym_trading_env supports this exchange")
        raise typer.Exit(code=1) from None


@app.command()
def list_exchanges():
    """List available exchanges and their characteristics."""
    check_dependencies()
    exchanges_info = supported_exchanges()

    typer.echo("Available exchanges:\n")
    for exchange, desc in exchanges_info.items():
        typer.echo(f"  {exchange:15s} - {desc}")


if __name__ == "__main__":
    app()
