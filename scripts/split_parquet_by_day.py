"""Split multi-day raw MBP-10 parquet files into one file per symbol per day.

Output layout:
    data/raw/stocks/daily/{SYMBOL}/{SYMBOL}_{YYYY-MM-DD}_raw_mbp-10_us_hours.parquet

Usage:
    uv run python scripts/split_parquet_by_day.py
    uv run python scripts/split_parquet_by_day.py --dry-run

A day file that already exists keeps the timestamps the sources lack. Delete it
first to rebuild the day from the current sources only.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa

SYMBOLS = ["AAPL", "MSFT", "TSLA", "META", "AMZN", "AVGO"]
SOURCE_DIR = Path("data/raw/stocks")
OUT_DIR = Path("data/raw/stocks/daily")
SUFFIX = "_raw_mbp-10_us_hours.parquet"
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _end_date(p: Path) -> str:
    # SYMBOL_START_END_raw_mbp-10_us_hours.parquet, or SYMBOL_DATE_raw_...
    # for a single-day file. Take the last date-shaped part: parts[2] was
    # "raw" for a single-day file, which sorts above every date.
    dates = [part for part in p.stem.split("_") if _DATE_RE.fullmatch(part)]
    return dates[-1] if dates else ""


def _with_utc_index(df: pd.DataFrame) -> pd.DataFrame:
    """Index *df* by UTC time, promoting a timestamp column if needed."""
    if not isinstance(df.index, pd.DatetimeIndex):
        # Integer row numbers would parse as nanoseconds after 1970.
        for column in ("timestamp", "ts_recv", "ts_event"):
            if column in df.columns:
                df = df.set_index(column)
                break
        else:
            raise ValueError(
                "no datetime index and no timestamp, ts_recv or ts_event column"
            )
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def _fill_gaps(base: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Add the rows of *other* at timestamps *base* lacks, in time order.

    Whole timestamps, not rows: identical events at one timestamp are valid, so
    comparing rows could not tell them from the overlap of two extracts.
    """
    missing = other[~other.index.isin(base.index)]
    if missing.empty:
        return base
    return pd.concat([base, missing]).sort_index(kind="stable")


def _read_day(path: Path) -> pd.DataFrame | None:
    """Read an existing day file; None if it is absent or not valid parquet."""
    if not path.exists():
        return None
    try:
        return _with_utc_index(pd.read_parquet(path))
    except pa.ArrowInvalid as exc:
        print(f"    replacing unreadable {path}: {exc}")
        return None


def find_source(symbol: str, source_dir: Path | None = None) -> Path | None:
    """Return the us_hours parquet with the latest end date for this symbol."""
    sources = find_sources(symbol, source_dir)
    return sources[-1] if sources else None


def find_sources(symbol: str, source_dir: Path | None = None) -> list[Path]:
    """Return every us_hours parquet of this symbol, oldest end date first."""
    source_dir = SOURCE_DIR if source_dir is None else source_dir
    candidates = sorted(source_dir.glob(f"{symbol}_*_raw_mbp-10_us_hours.parquet"))
    return sorted(candidates, key=_end_date)


def split_symbol(
    symbol: str,
    dry_run: bool = False,
    source_dir: Path | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
    # Every source is split: a newly downloaded earlier window must not be
    # skipped just because a later-ending file is already on disk (#1353).
    sources = find_sources(symbol, source_dir)
    if not sources:
        print(f"  [{symbol}] no source file found — skipping")
        return []

    out_dir = (OUT_DIR if out_dir is None else out_dir) / symbol
    written: list[Path] = []
    split_days: set[str] = set()

    for source in sources:
        print(f"  [{symbol}] reading {source.name}  ...", end=" ", flush=True)
        df = _with_utc_index(pd.read_parquet(source))
        print(f"{len(df):,} rows")

        for date, group in df.groupby(df.index.date):
            date_str = str(date)
            out_path = out_dir / f"{symbol}_{date_str}{SUFFIX}"
            existing = _read_day(out_path)
            if existing is not None:
                # Of two sources the fuller copy wins a shared timestamp. A file
                # from an earlier run only fills gaps: the source may correct it.
                if date_str in split_days and len(existing) > len(group):
                    group = _fill_gaps(existing, group)
                else:
                    group = _fill_gaps(group, existing)
            split_days.add(date_str)
            print(f"    {date_str}  {len(group):>9,} rows  →  {out_path}")
            if not dry_run:
                out_dir.mkdir(parents=True, exist_ok=True)
                # Rename into place: a failed write must not destroy the old day.
                part_path = out_path.with_name(out_path.name + ".part")
                group.to_parquet(part_path)
                os.replace(part_path, out_path)
                if out_path not in written:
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
