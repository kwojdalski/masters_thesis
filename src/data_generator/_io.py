from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def log_dataset_summary(
    df: pd.DataFrame,
    output_path: Path,
    *,
    context: str,
    logger: Any,
) -> None:
    """Log common dataset summary information."""
    logger.info("{} saved to {}", context, output_path)
    logger.trace("n_rows={} n_cols={}", *df.shape)
    if not df.empty:
        logger.trace("Index range: {} -> {}", df.index.min(), df.index.max())
        if "close" in df.columns:
            logger.trace(
                "Close price range: {} -> {}",
                df["close"].min(),
                df["close"].max(),
            )


def require_positive_prices(df: pd.DataFrame, *, context: str) -> pd.DataFrame:
    """Reject a generated OHLC frame with a price at or below zero.

    The generators used to fold such prices back with ``.abs()``, which
    silently rectified the series (a trough became a peak) and produced bars
    whose high/low no longer bracketed open/close (#1700). A non-positive
    price means the parameters are impossible for a price series.

    NaN and inf fail the ``<= 0`` test, so an overflowing ``exp`` used to
    write a file of NaN/inf prices without error (#1920); they are rejected
    here as well.

    Raises
    ------
    ValueError
        If any open/high/low/close value is non-finite or not strictly positive.
    """
    prices = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all():
        raise ValueError(
            f"{context}: parameters make the price overflow to inf/NaN;"
            " lower n_samples, the drift, trend or volatility"
        )
    if (prices <= 0).any():
        raise ValueError(
            f"{context}: parameters drive the price to or below zero"
            f" (min low {df['low'].min():.6g}); lower the amplitude,"
            " trend or volatility, or raise base_price"
        )
    return df


def load_data(source_dir: Path, filename: str, logger: Any) -> pd.DataFrame:
    """Load data from a parquet file in source_dir."""
    filepath = source_dir / filename
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    logger.debug("load dataset path={}", filepath)
    df = pd.read_parquet(filepath)
    logger.trace("loaded rows={} path={}", len(df), filepath)
    return df


def copy_data(
    source_dir: Path,
    output_dir: Path,
    source_file: str,
    output_file: str | None,
    logger: Any,
) -> None:
    """Copy a parquet file from source_dir to output_dir without modification."""
    source_path = source_dir / source_file
    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")
    # Name the default copy after the file only, so a source_file given as a
    # path still lands in output_dir instead of onto the input itself (#1979).
    dest = output_dir / (output_file or Path(source_file).name)
    if dest.resolve() == source_path.resolve():
        raise ValueError(
            f"Refusing to copy {source_path} onto itself; "
            "choose a different output name or directory"
        )
    logger.trace("copy file src={} dst={}", source_path, dest)
    shutil.copy2(source_path, dest)
    logger.info("copied src={} dst={}", source_path, dest)


def list_source_files(source_dir: Path, logger: Any) -> list[str]:
    """Return names of all parquet files in source_dir."""
    filenames = [f.name for f in source_dir.glob("*.parquet")]
    logger.trace("Discovered {} parquet files in {}", len(filenames), source_dir)
    return filenames
