#!/usr/bin/env python3
"""
Validate all raw LOB data files in a directory.

Usage:
    python scripts/validate_all_raw_lob.py <raw_data_dir>

Searches the directory recursively, so a daily root such as
data/raw/stocks/daily/ validates every daily/{SYMBOL}/ file.

Example:
    python scripts/validate_all_raw_lob.py data/raw/stocks/
"""

import sys
from pathlib import Path

import pandas as pd


def validate_raw_file(file_path: Path, root: Path | None = None) -> dict:
    """Quick validation of a single raw LOB file.

    Args:
        file_path: Parquet file to validate.
        root: Directory the file was found under. The file is labeled with
            its path relative to it, so the same day of different symbols
            under ``daily/{SYMBOL}/`` stays distinguishable.

    Returns:
        Validation summary for the file.
    """
    label = str(file_path.relative_to(root)) if root is not None else file_path.name
    try:
        df = pd.read_parquet(file_path)
    except Exception as e:
        return {"error": str(e), "file": label}

    # The ratios and time span below assume rows; a day filtered to nothing
    # (downsample_to_1s writes those) raised IndexError and aborted the run.
    if df.empty:
        return {"error": "empty file (0 rows)", "file": label}

    result = {
        "file": label,
        "rows": len(df),
        "columns": len(df.columns),
        "null_count": int(df.isnull().sum().sum()),
        "null_pct": float(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100),
    }

    # Check for duplicate timestamps
    if isinstance(df.index, pd.DatetimeIndex):
        duplicates = df.index.duplicated().sum()
        result["duplicates"] = int(duplicates)
        result["dup_pct"] = float(duplicates / len(df) * 100)
        # Positional first/last rows give a short or negative span when the
        # file is out of order; min/max matches validate_raw_lob_data.py.
        result["time_span"] = str(df.index.max() - df.index.min())
        result["monotonic"] = bool(df.index.is_monotonic_increasing)
    else:
        result["duplicates"] = None
        result["dup_pct"] = None
        result["time_span"] = None
        result["monotonic"] = None

    # Check key LOB columns
    key_columns = ["bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]
    result["key_columns"] = [col for col in key_columns if col in df.columns]

    return result


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    data_dir = Path(sys.argv[1])

    if not data_dir.exists():
        print(f"Error: Directory not found: {data_dir}")
        sys.exit(1)

    # Recursive: split_parquet_by_day and downsample_to_1s write the per-day
    # files to daily/{SYMBOL}/, below the directory a user would pass.
    raw_files = sorted(data_dir.rglob("*_raw_mbp-10_us_hours.parquet"))

    if not raw_files:
        print("No raw LOB files found with pattern '*_raw_mbp-10_us_hours.parquet'")
        sys.exit(1)

    print(f"{'=' * 70}")
    print(f"🔍 VALIDATING {len(raw_files)} RAW LOB FILES")
    print(f"{'=' * 70}")

    results = []
    for file_path in raw_files:
        result = validate_raw_file(file_path, data_dir)
        results.append(result)

    # Sort by file name
    results.sort(key=lambda x: x["file"])

    # Display results
    for i, result in enumerate(results, 1):
        if "error" in result:
            print(f"\n❌ {i}. {result['file']}")
            print(f"   ERROR: {result['error']}")
            continue

        print(f"\n📊 {i}. {result['file']}")
        print(f"   Rows: {result['rows']:,} × Columns: {result['columns']:,}")
        print(f"   Null: {result['null_count']:,} ({result['null_pct']:.2f}%)")

        if result["duplicates"] is not None:
            print(f"   Duplicates: {result['duplicates']:,} ({result['dup_pct']:.2f}%)")
            print(f"   Time span: {result['time_span']}")
            if not result["monotonic"]:
                print("   ⚠️  Timestamps not monotonically increasing")
        else:
            print("   ⚠️  Index is not a DatetimeIndex: timestamps not checked")

        key_cols = result["key_columns"]
        if len(key_cols) == 4:
            print("   ✅ All key LOB columns present")
        else:
            print(f"   ⚠️  Missing LOB columns: {4 - len(key_cols)}")

    # Summary
    print(f"\n{'=' * 70}")
    print("📋 SUMMARY")
    print(f"{'=' * 70}")

    readable_files = [r for r in results if "error" not in r]
    issues = []

    # Unreadable and incomplete files are issues too (#1305).
    error_files = [r["file"] for r in results if "error" in r]
    if error_files:
        issues.append(
            f"Unreadable files: {len(error_files)} ({', '.join(error_files)})"
        )
    incomplete = [r["file"] for r in readable_files if len(r["key_columns"]) < 4]
    no_time_index = [r["file"] for r in readable_files if r["monotonic"] is None]
    if no_time_index:
        issues.append(
            f"No datetime index in: {len(no_time_index)} files "
            f"({', '.join(no_time_index)})"
        )
    if incomplete:
        issues.append(
            f"Missing LOB columns in: {len(incomplete)} files ({', '.join(incomplete)})"
        )

    out_of_order = [r["file"] for r in readable_files if r["monotonic"] is False]
    if out_of_order:
        issues.append(
            f"Out-of-order timestamps in: {len(out_of_order)} files "
            f"({', '.join(out_of_order)})"
        )

    print(f"Total files: {len(results)}")
    print(f"Readable files: {len(readable_files)}")
    invalid = {*incomplete, *no_time_index, *out_of_order}
    print(f"Valid files: {len(readable_files) - len(invalid)}")
    if readable_files:
        total_rows = sum(r["rows"] for r in readable_files)
        total_nulls = sum(r["null_count"] for r in readable_files)
        total_dups = sum(
            r["duplicates"] for r in readable_files if r["duplicates"] is not None
        )

        print(f"Total rows: {total_rows:,}")
        print(f"Total nulls: {total_nulls:,}")
        print(f"Total duplicates: {total_dups:,}")

        high_null_files = [r["file"] for r in readable_files if r["null_pct"] > 1.0]
        if high_null_files:
            issues.append(f"High null rates in: {len(high_null_files)} files")

        high_dup_files = [
            r["file"] for r in readable_files if r["dup_pct"] and r["dup_pct"] > 10.0
        ]
        if high_dup_files:
            issues.append(f"High duplicate rates in: {len(high_dup_files)} files")

    if issues:
        print("\n⚠️  ISSUES:")
        for issue in issues:
            print(f"   - {issue}")
    else:
        print("\n✅ NO SYSTEMATIC ISSUES - Raw LOB data quality is good")

    print(f"{'=' * 70}")
    if issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
