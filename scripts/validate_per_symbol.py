#!/usr/bin/env python3
"""
Validate prepared trading data by analyzing per-symbol distributions and outliers.

Usage:
    python scripts/validate_per_symbol.py <prepared_data_dir>

Example:
    python scripts/validate_per_symbol.py data/prepared/pooled_aapl_msft_tsla_nvda
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

MISSING_SYMBOL = "<missing>"


def _iqr_outliers(values: pd.Series) -> dict:
    """Count values beyond 1.5 IQR; the share is of observed values."""
    q25, q75 = float(values.quantile(0.25)), float(values.quantile(0.75))
    iqr = q75 - q25
    lower_bound, upper_bound = q25 - 1.5 * iqr, q75 + 1.5 * iqr
    outliers = (values < lower_bound) | (values > upper_bound)
    return {
        "count": int(outliers.sum()),
        "percentage": float(outliers.sum() / values.notna().sum() * 100),
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
    }


def analyze_column_by_symbol(
    df: pd.DataFrame, column: str, symbol_col: str = "symbol"
) -> dict:
    """Analyze a column grouped by symbols."""
    if column not in df.columns or symbol_col not in df.columns:
        return {"error": f"Column '{column}' or '{symbol_col}' not found"}

    result = {"column": column, "symbols": {}}

    # np.issubdtype rejects pandas nullable dtypes; bool has no quantiles.
    values = df[column]
    is_numeric = pd.api.types.is_numeric_dtype(
        values
    ) and not pd.api.types.is_bool_dtype(values)
    if is_numeric:
        values = values.astype(float)
        if values.notna().any():
            result["pooled_outlier_pct"] = _iqr_outliers(values)["percentage"]

    # dropna=False: rows without a symbol must be shown, not lost. By position,
    # since pooled frames repeat timestamps across symbols.
    groups = values.groupby(
        df[symbol_col].to_numpy(), sort=False, observed=True, dropna=False
    )
    for symbol, symbol_data in groups:
        if pd.isna(symbol):
            symbol = MISSING_SYMBOL

        symbol_result = {
            "count": len(symbol_data),
            "non_null_count": symbol_data.notna().sum(),
            "null_count": symbol_data.isna().sum(),
            "null_percentage": float(symbol_data.isna().sum() / len(symbol_data) * 100),
            "dtype": str(df[column].dtype),
        }

        # Numeric analysis
        if is_numeric and not symbol_data.isna().all():
            symbol_result.update(
                {
                    "mean": float(symbol_data.mean()),
                    "std": float(symbol_data.std()),
                    "min": float(symbol_data.min()),
                    "max": float(symbol_data.max()),
                    "median": float(symbol_data.median()),
                    "q25": float(symbol_data.quantile(0.25)),
                    "q75": float(symbol_data.quantile(0.75)),
                }
            )

            # Outlier detection per symbol
            symbol_result["outliers"] = _iqr_outliers(symbol_data)

        result["symbols"][symbol] = symbol_result

    return result


def _unit(column: str) -> tuple[str, str]:
    """Return (currency prefix, range label); only prices are in dollars."""
    if column == "price" or "_px_" in column:
        return "$", "Price range"
    return "", "Range"


def format_per_symbol_analysis(result: dict) -> str:
    """Format per-symbol analysis for display."""
    cur, range_label = _unit(result["column"])
    lines = []
    lines.append(f"\n{'=' * 70}")
    lines.append(f"📊 COLUMN: {result['column']}")
    lines.append(f"{'=' * 70}")

    for symbol, symbol_data in result["symbols"].items():
        lines.append(f"\n🔸 SYMBOL: {symbol}")
        lines.append(
            f"   Rows: {symbol_data['count']:,} ({symbol_data['non_null_count']:,} non-null)"
        )

        if symbol_data["null_count"] > 0:
            lines.append(
                f"   ⚠️  Nulls: {symbol_data['null_count']:,} ({symbol_data['null_percentage']:.2f}%)"
            )

        if "mean" in symbol_data:
            lines.append(
                f"   {range_label}: {cur}{symbol_data['min']:.2f} - {cur}{symbol_data['max']:.2f}"
            )
            lines.append(
                f"   Mean: {cur}{symbol_data['mean']:.2f}, Median: {cur}{symbol_data['median']:.2f}"
            )
            lines.append(f"   Std: {cur}{symbol_data['std']:.2f}")

            outliers = symbol_data.get("outliers", {})
            if outliers:
                lines.append(
                    f"   🚨 Outliers: {outliers['count']:,} ({outliers['percentage']:.2f}%)"
                )
                lines.append(
                    f"      Bounds: [{cur}{outliers['lower_bound']:.2f}, {cur}{outliers['upper_bound']:.2f}]"
                )

                # Flag high outlier percentages
                if outliers["percentage"] > 10.0:
                    lines.append("      ⚠️  HIGH OUTLIER % - expected for HFT LOB data")
                elif outliers["percentage"] > 5.0:
                    lines.append("      ⚠️  Moderate outlier %")
                else:
                    lines.append("      ✅ Normal outlier % for HFT data")

    return "\n".join(lines)


def compare_symbol_ranges(result: dict) -> str:
    """Generate comparison summary showing why cross-symbol outliers are expected."""
    cur, _ = _unit(result["column"])
    lines = []
    lines.append(f"\n{'=' * 70}")
    lines.append(f"📈 SYMBOL {result['column'].upper()} RANGE COMPARISON")
    lines.append(f"{'=' * 70}")

    symbols_with_data = [
        (sym, data)
        for sym, data in result["symbols"].items()
        if "mean" in data and "min" in data
    ]

    if len(symbols_with_data) < 2:
        return "Not enough symbols with numeric data for comparison"

    # Sort by mean price
    symbols_with_data.sort(key=lambda x: x[1]["mean"])

    lines.append("\n📊 Symbol Trading Ranges:")
    for symbol, data in symbols_with_data:
        lines.append(
            f"  {symbol}: {cur}{data['min']:.2f} - {cur}{data['max']:.2f} (mean: {cur}{data['mean']:.2f})"
        )

    # Calculate range spans
    ranges = [data["max"] - data["min"] for _, data in symbols_with_data]
    min_range = min(ranges)
    max_range = max(ranges)
    mean_range = np.mean(ranges)

    lines.append("\n📊 Range Analysis:")
    lines.append(f"  Min range: {cur}{min_range:.2f}")
    lines.append(f"  Max range: {cur}{max_range:.2f}")
    lines.append(f"  Mean range: {cur}{mean_range:.2f}")

    # Explain why cross-symbol analysis shows high outliers
    pooled_pct = result["pooled_outlier_pct"]
    if min_range > 0 and max_range / min_range > 5.0 and pooled_pct > 0:
        ratio = max_range / min_range
        lines.append("\n⚠️  CROSS-SYMBOL OUTLIER EXPLANATION:")
        lines.append(f"  The widest-range symbol (max {cur}{max(ranges):.2f}) has a")
        lines.append(f"  {ratio:.1f}× wider range than the narrowest-range symbol.")
        lines.append(f"  Pooling the symbols flags {pooled_pct:.1f}% of values as")
        lines.append(
            "  outliers; different levels per symbol can cause that without bad data."
        )

    lines.append(f"{'=' * 70}")
    return "\n".join(lines)


def validate_split_per_symbol(
    df: pd.DataFrame, split_name: str, columns_to_analyze: list[str]
) -> None:
    """Validate a split showing per-symbol analysis."""
    print(f"\n{'#' * 70}")
    print(f"🔍 VALIDATING {split_name.upper()} SPLIT (PER SYMBOL)")
    print(f"{'#' * 70}")
    print(f"Shape: {df.shape}")

    if "symbol" not in df.columns:
        # Streaming training splits keep numeric columns only.
        print("No 'symbol' column found - skipping this split")
        return
    print(f"Symbols: {df['symbol'].nunique()} unique")
    missing = int(df["symbol"].isna().sum())
    if missing:
        print(f"⚠️  {missing:,} rows have no symbol (shown as {MISSING_SYMBOL})")

    # Every requested column that is present: a second hard-coded list
    # silently dropped bid_px_00/ask_px_00, the quotes HFT envs trade at (#1716).
    key_columns = [col for col in columns_to_analyze if col in df.columns]

    if not key_columns:
        print("⚠️  No key numeric columns found for analysis")
        return

    for col in key_columns:
        result = analyze_column_by_symbol(df, col)
        print(format_per_symbol_analysis(result))
        print(compare_symbol_ranges(result))


def load_split(data_dir: Path, split_name: str) -> pd.DataFrame | None:
    """Load one split, concatenating <split>_<SYM>_prepared.parquet files.

    In pooled directories the bare val/test file holds one symbol only, so the
    per-symbol files are read and tagged with a ``symbol`` column (#1304); the
    bare file is the fallback.
    """
    suffix = "_prepared.parquet"
    frames = []
    for path in sorted(data_dir.glob(f"{split_name}_*{suffix}")):
        symbol = path.name[len(split_name) + 1 : -len(suffix)]
        print(f"Loading {split_name} split ({symbol}) from: {path}")
        frame = pd.read_parquet(path)
        if "symbol" not in frame.columns:
            frame = frame.assign(symbol=symbol)
        frames.append(frame)
    if frames:
        return pd.concat(frames)
    bare = data_dir / f"{split_name}{suffix}"
    if bare.exists():
        print(f"Loading {split_name} split from: {bare}")
        return pd.read_parquet(bare)
    return None


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    data_dir = Path(sys.argv[1])

    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        sys.exit(1)

    # Load splits
    splits = {}
    for split_name in ["train", "val", "test"]:
        df = load_split(data_dir, split_name)
        if df is not None:
            splits[split_name] = df
        else:
            print(f"⚠️  {split_name} split not found in: {data_dir}")

    if not splits:
        print("Error: No prepared split files found!")
        sys.exit(1)

    # Columns to analyze - focus on key market data
    columns_to_analyze = ["price", "size", "volume", "bid_px_00", "ask_px_00"]

    # Validate each split
    for split_name, df in splits.items():
        validate_split_per_symbol(df, split_name, columns_to_analyze)

    print("\n✅ Per-symbol validation complete!")
    print("📊 Summary: Different stocks naturally trade at different price levels,")
    print("   so cross-symbol outlier detection is expected behavior in pooled data.")


if __name__ == "__main__":
    main()
