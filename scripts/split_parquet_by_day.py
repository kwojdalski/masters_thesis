"""Split multi-day raw MBP-10 parquet files into one file per symbol per day.

Output layout:
    data/raw/stocks/daily/{SYMBOL}/{SYMBOL}_{YYYY-MM-DD}_raw_mbp-10_us_hours.parquet

Usage:
    uv run python scripts/split_parquet_by_day.py
    uv run python scripts/split_parquet_by_day.py --dry-run
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

SYMBOLS = ["AAPL", "MSFT", "TSLA", "META", "AMZN", "AVGO"]
SOURCE_DIR = Path("data/raw/stocks")
OUT_DIR = Path("data/raw/stocks/daily")
SUFFIX = "_raw_mbp-10_us_hours.parquet"
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def find_source(symbol: str, source_dir: Path | None = None) -> Path | None:
    """Return the widest-date-range us_hours parquet for this symbol.

    Picks the file whose end-date component (second date in the filename) is
    latest, so AAPL_2026-02-25_2026-03-03_... beats AAPL_2026-02-25_2026-02-27_...
    """
    source_dir = SOURCE_DIR if source_dir is None else source_dir
    candidates = sorted(source_dir.glob(f"{symbol}_*_raw_mbp-10_us_hours.parquet"))
    if not candidates:
        return None

    def end_date(p: Path) -> str:
        # SYMBOL_START_END_raw_mbp-10_us_hours.parquet, or SYMBOL_DATE_raw_...
        # for a single-day file. Take the last date-shaped part: parts[2] was
        # "raw" for a single-day file, which sorts above every date and won
        # the widest-range pick.
        dates = [part for part in p.stem.split("_") if _DATE_RE.fullmatch(part)]
        return dates[-1] if dates else ""

    return sorted(candidates, key=end_date, reverse=True)[0]


def split_symbol(
    symbol: str,
    dry_run: bool = False,
    source_dir: Path | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
    source = find_source(symbol, source_dir)
    if source is None:
        print(f"  [{symbol}] no source file found — skipping")
        return []

    print(f"  [{symbol}] reading {source.name}  ...", end=" ", flush=True)
    df = pd.read_parquet(source)
    df.index = pd.to_datetime(df.index, utc=True)
    print(f"{len(df):,} rows")

    out_dir = (OUT_DIR if out_dir is None else out_dir) / symbol
    written: list[Path] = []

    for date, group in df.groupby(df.index.date):
        date_str = str(date)
        out_path = out_dir / f"{symbol}_{date_str}{SUFFIX}"
        print(f"    {date_str}  {len(group):>9,} rows  →  {out_path}")
        if not dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            group.to_parquet(out_path)
            written.append(out_path)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Split raw parquet files by day")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print plan without writing"
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=SOURCE_DIR,
        help="Directory holding the multi-day *_us_hours.parquet files",
    )
    parser.add_argument(
        "--symbols",
        default=",".join(SYMBOLS),
        help="Comma-separated symbols to split",
    )
    args = parser.parse_args()
    # Scenario configs read <source>/daily/, so the output follows the source.
    out_root = args.source_dir / "daily"
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]

    if args.dry_run:
        print("DRY RUN — no files will be written\n")

    all_written: list[Path] = []
    for symbol in symbols:
        all_written.extend(
            split_symbol(
                symbol,
                dry_run=args.dry_run,
                source_dir=args.source_dir,
                out_dir=out_root,
            )
        )

    if not args.dry_run:
        print(f"\nWrote {len(all_written)} files to {out_root}/")
        print("\nSummary by symbol:")
        for symbol in symbols:
            files = sorted((out_root / symbol).glob("*.parquet"))
            if files:
                print(f"  {symbol}: {len(files)} days")
    else:
        print("\n(dry run — nothing written)")


if __name__ == "__main__":
    main()
