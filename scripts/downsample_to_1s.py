#!/usr/bin/env python
"""Downsample raw MBP-10 tick parquet files to 1-second LOB bars.

Usage:
    uv run python scripts/downsample_to_1s.py [--input DIR] [--output DIR] [--freq 1s]

Defaults:
    --input   data/raw/stocks/daily
    --output  data/raw/stocks_1s/daily
    --freq 1s

Output files mirror the source tree:
    data/raw/stocks_1s/daily/{SYMBOL}/{SYMBOL}_{DATE}_raw_mbp-10_us_hours.parquet

Aggregation logic
-----------------
LOB snapshot columns (bid/ask price, size, count for all levels):
    .last()  — end-of-second LOB state

tick-level metadata (rtype, publisher_id, instrument_id, flags, ts_in_delta,
                     sequence, ts_event, depth):
    .last()

action, side, size, price (the trade-describing fields):
    If any trade occurred in the bin, these are taken from the LAST TRADE in
    that bin, so the bar reports action=='T' together with that trade's own
    side, size and price. Otherwise they are the last event's values.

    Taking action from the trades but size/side from the last event of any
    kind would label the bar a trade while attributing an unrelated book
    update's size and side to it, which is what every action=='T' feature
    reads. The fields therefore move together or not at all.

    Only the last trade in the bin survives: use trade_volume for the bin's
    total traded size.

trade_volume:
    sum of size[action=='T'] — total traded size in the bar (used by VWAP benchmark)

volume (raw field, equals size for every event type in MBP-10):
    .sum()  — approximation; trade_volume is preferred

symbol:
    .last()  (constant per file, just carry through)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cli.legacy import rename_options

_RENAMED = {"--src": "--input", "--dst": "--output"}


# Columns that carry LOB snapshot state — use end-of-period value.
# fmt: off — one row per book level is the point of this layout
_LOB_SNAPSHOT_COLS = [
    "bid_px_00",
    "ask_px_00",
    "bid_sz_00",
    "ask_sz_00",
    "bid_ct_00",
    "ask_ct_00",
    "bid_px_01",
    "ask_px_01",
    "bid_sz_01",
    "ask_sz_01",
    "bid_ct_01",
    "ask_ct_01",
    "bid_px_02",
    "ask_px_02",
    "bid_sz_02",
    "ask_sz_02",
    "bid_ct_02",
    "ask_ct_02",
    "bid_px_03",
    "ask_px_03",
    "bid_sz_03",
    "ask_sz_03",
    "bid_ct_03",
    "ask_ct_03",
    "bid_px_04",
    "ask_px_04",
    "bid_sz_04",
    "ask_sz_04",
    "bid_ct_04",
    "ask_ct_04",
    "bid_px_05",
    "ask_px_05",
    "bid_sz_05",
    "ask_sz_05",
    "bid_ct_05",
    "ask_ct_05",
    "bid_px_06",
    "ask_px_06",
    "bid_sz_06",
    "ask_sz_06",
    "bid_ct_06",
    "ask_ct_06",
    "bid_px_07",
    "ask_px_07",
    "bid_sz_07",
    "ask_sz_07",
    "bid_ct_07",
    "ask_ct_07",
    "bid_px_08",
    "ask_px_08",
    "bid_sz_08",
    "ask_sz_08",
    "bid_ct_08",
    "ask_ct_08",
    "bid_px_09",
    "ask_px_09",
    "bid_sz_09",
    "ask_sz_09",
    "bid_ct_09",
    "ask_ct_09",
]
# fmt: on

# Fields that describe the event itself rather than book state. In a bin that
# contains at least one trade these are taken from that trade, so a bar
# labelled action=='T' carries that trade's own side/size/price -- the columns
# every action=='T' feature reads alongside the label.
_TRADE_ATTR_COLS = ["action", "side", "size", "price"]

# fmt: off
_LAST_COLS = [
    "ts_event", "rtype", "publisher_id", "instrument_id",
    "action", "side", "depth", "price", "size",
    "flags", "ts_in_delta", "sequence", "symbol",
]
# fmt: on


def _resample_file(src: Path, dst: Path, freq: str) -> dict:
    """Resample a single tick parquet file to *freq* bars.

    Returns a dict with stats (input_rows, output_rows, elapsed_s).
    """
    t0 = time.perf_counter()
    df = pd.read_parquet(src)
    # Before the empty-input branch too: a symbol whose first file is empty
    # (e.g. a holiday filtered to nothing) has no output directory yet.
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not df.index.is_monotonic_increasing:
        df = df.sort_index(kind="stable")

    # pandas stores attrs in the parquet metadata; _stale_reason reads them back.
    attrs = {"resample_freq": freq, "source_rows": len(df)}

    if df.empty:
        df.attrs = attrs
        df.to_parquet(dst)
        return {
            "input_rows": 0,
            "output_rows": 0,
            "elapsed_s": time.perf_counter() - t0,
        }

    # --- trade_volume: total traded size per bar (preferred VWAP weight)
    if "action" in df.columns and "size" in df.columns:
        trade_mask = df["action"].astype(str) == "T"
        trade_vol_series = df["size"].where(trade_mask, other=0).resample(freq).sum()
    elif "action" in df.columns:
        trade_mask = df["action"].astype(str) == "T"
        trade_vol_series = None
    else:
        trade_mask = None
        trade_vol_series = None

    # --- volume: raw column sum (MBP-10: volume == size per event)
    sum_cols: dict[str, pd.Series] = {}
    if "volume" in df.columns:
        sum_cols["volume"] = df["volume"].resample(freq).sum()

    # --- all LOB snapshot + metadata columns: take last value in period
    last_cols_present = [c for c in _LOB_SNAPSHOT_COLS + _LAST_COLS if c in df.columns]
    # The last *row* of each bin, not resample().last(): that takes the last
    # non-NaN value of each column independently, so when a level emptied
    # (NaN) late in a second the bar kept an earlier price/size for it and the
    # snapshot was stitched together from different events. Resampling row
    # positions with max() uses exactly the bins of the other columns.
    row_pos = pd.Series(np.arange(len(df)), index=df.index)
    last_pos = row_pos.resample(freq).max()
    present = last_pos.notna()
    resampled_last = (
        df[last_cols_present]
        .iloc[last_pos[present].astype(int).to_numpy()]
        .set_axis(last_pos.index[present])
        .reindex(last_pos.index)
    )

    # --- assemble
    out = resampled_last.copy()

    # --- trade-describing fields: last TRADE in the bin, not last event.
    # Book updates vastly outnumber trades, so the last event in a second is
    # almost never a trade: on a sample session 97.4% of trade-bearing bins
    # were labelled with a book-update action, hiding 98.1% of trade events
    # from every feature that gates on action=='T'.
    if trade_mask is not None:
        attr_cols = [c for c in _TRADE_ATTR_COLS if c in df.columns]
        if attr_cols and bool(trade_mask.any()):
            trade_pos = row_pos[trade_mask].resample(freq).max().dropna()
            last_trade = df[attr_cols].iloc[trade_pos.astype(int).to_numpy()]
            last_trade = last_trade.set_axis(trade_pos.index)
            had_trade = out.index.isin(trade_pos.index)
            for col in attr_cols:
                out[col] = out[col].where(~had_trade, last_trade[col])
    for col, series in sum_cols.items():
        out[col] = series
    if trade_vol_series is not None:
        out["trade_volume"] = trade_vol_series

    # A book clear can leave both quotes missing even though the bin has events.
    out = out.loc[present]

    # Keep all numeric columns as float64. resample().last() already produces
    # float64 for integer-origin columns; converting to pandas Int64 (nullable)
    # would break numpy ufuncs (isinf, isfinite) used in the feature pipeline.

    out.attrs = attrs
    out.to_parquet(dst)
    elapsed = time.perf_counter() - t0
    return {"input_rows": len(df), "output_rows": len(out), "elapsed_s": elapsed}


def _stale_reason(src: Path, dst: Path, freq: str) -> str | None:
    """Why existing bars in *dst* do not match this request, or None."""
    to_offset = pd.tseries.frequencies.to_offset
    metadata = pq.read_schema(dst).metadata or {}
    attrs = json.loads(metadata.get(b"PANDAS_ATTRS", b"{}"))
    if "resample_freq" in attrs:
        written = attrs["resample_freq"]
        source_rows = pq.read_metadata(src).num_rows
        if attrs["source_rows"] != source_rows:
            return f"source had {attrs['source_rows']} rows, now {source_rows}"
    else:
        # Files from before the attrs: the closest two bars give the frequency.
        gaps = pd.read_parquet(dst, columns=[]).index.to_series().diff()
        if gaps.count() == 0:
            return None
        written = gaps.min()
    if to_offset(written) != to_offset(freq):
        return f"has {written} bars, not {freq}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input", default="data/raw/stocks/daily", help="Source directory tree root"
    )
    parser.add_argument(
        "--output",
        "-o",
        default="data/raw/stocks_1s/daily",
        help="Destination directory tree root",
    )
    parser.add_argument(
        "--freq",
        default="1s",
        help="Resample frequency (pandas offset alias, e.g. 1s, 5s, 1min)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing output files"
    )
    args = parser.parse_args(rename_options(sys.argv[1:], _RENAMED))

    src_root = Path(args.input)
    dst_root = Path(args.output)
    freq = args.freq

    files = sorted(src_root.rglob("*_raw_mbp-10_us_hours.parquet"))
    if not files:
        print(f"No parquet files found under {src_root}")
        return

    # Checked up front: skipping would mix frequencies in one tree, and replacing
    # files without --overwrite could destroy bars other configs read.
    if not args.overwrite:
        stale = []
        for src_path in files:
            dst_path = dst_root / src_path.relative_to(src_root)
            if dst_path.exists() and (
                reason := _stale_reason(src_path, dst_path, freq)
            ):
                stale.append(f"  {dst_path}: {reason}")
        if stale:
            sys.exit(
                "Existing output does not match this request. Use another --output "
                "or --overwrite:\n" + "\n".join(stale)
            )

    print(f"Resampling {len(files)} files  {src_root} -> {dst_root}  freq={freq}")
    total_in = total_out = 0
    for i, src_path in enumerate(files, 1):
        rel = src_path.relative_to(src_root)
        dst_path = dst_root / rel
        if dst_path.exists() and not args.overwrite:
            print(f"  [{i}/{len(files)}] SKIP (exists) {rel}")
            continue
        stats = _resample_file(src_path, dst_path, freq)
        total_in += stats["input_rows"]
        total_out += stats["output_rows"]
        compression = 100.0 * (1.0 - stats["output_rows"] / max(stats["input_rows"], 1))
        print(
            f"  [{i}/{len(files)}] {rel}  "
            f"{stats['input_rows']:,} -> {stats['output_rows']:,} rows  "
            f"({compression:.1f}% reduction)  "
            f"{stats['elapsed_s']:.1f}s"
        )

    print(
        f"\nDone. Total: {total_in:,} -> {total_out:,} rows  ({100.0 * (1 - total_out / max(total_in, 1)):.1f}% reduction)"
    )


if __name__ == "__main__":
    main()
