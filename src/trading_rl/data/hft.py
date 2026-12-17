"""HFT-specific data utilities for trading RL."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from logger import get_logger
from trading_rl.constants import EnvBackend, EnvMode, SplitName
from trading_rl.data.validation import check_quotes_not_crossed

logger = get_logger(__name__)

_HFT_MIN_TIMESTAMP_GAP_NS = (
    1_000  # 1 µs — minimum distinguishable by Python datetime (microsecond precision)
)

_Splits = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]


def _map_splits(
    fn,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> _Splits:
    """Apply fn(split_name, df) to each split and return (train, val, test)."""
    results = {
        name: fn(name, df)
        for name, df in (
            (SplitName.TRAIN, train_df),
            (SplitName.VAL, val_df),
            (SplitName.TEST, test_df),
        )
    }
    return results[SplitName.TRAIN], results[SplitName.VAL], results[SplitName.TEST]


def _derive_close_hft_single(
    df: pd.DataFrame,
    split_name: str,
    logger: Any,
) -> pd.DataFrame:
    """Derive 'close' mid-price column for one HFT split if not already present.

    Raises ValueError on a crossed L1 quote, so neither the mid nor
    the bid/ask fills are built from an inverted book (#1888).
    """
    check_quotes_not_crossed(df, str(split_name))
    if "close" in df.columns:
        return df
    required = {"ask_px_00", "bid_px_00"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "HFT mode requires a raw 'close' column or top-of-book columns "
            f"ask_px_00/bid_px_00. Missing in {split_name}: {missing}"
        )
    result = df.copy()
    mid_price = (result["ask_px_00"] + result["bid_px_00"]) / 2.0
    if "price" in result.columns:
        mid_price = mid_price.fillna(result["price"])
    result["close"] = mid_price.ffill().bfill()
    nan_ratio = float(result["close"].isna().mean())
    method = "mid_price+fallback" if "price" in result.columns else "mid_price"
    logger.info(
        "derive close split={} method={} nan_ratio={:.6f}",
        split_name,
        method,
        nan_ratio,
    )
    return result


def _deduplicate_hft_index_single(
    df: pd.DataFrame,
    split_name: str,
    logger: Any,
) -> pd.DataFrame:
    """Enforce unique, monotonic nanosecond timestamps for one HFT split.

    Equal timestamps are spread apart; an index that goes back in time raises
    a ValueError instead of being sorted (#1960).
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(
            "HFT TradingEnv requires DatetimeIndex to enforce unique event ordering, "
            f"but {split_name} split has index type {type(df.index).__name__}."
        )
    min_gap_ns = _HFT_MIN_TIMESTAMP_GAP_NS
    if df.index.unit != "ns":
        # view("i8") counts in the index's own unit: a parquet datetime64[us]
        # index would be read as nanoseconds and land in January 1970.
        df = df.copy(deep=False)
        df.index = df.index.as_unit("ns")
    index = df.index
    index_ns_raw = index.view("i8")
    old_min_gap_ns = (
        int(np.diff(index_ns_raw).min()) if len(index_ns_raw) > 1 else min_gap_ns
    )
    requires_adjustment = (
        not index.is_unique
        or not index.is_monotonic_increasing
        or old_min_gap_ns < min_gap_ns
        or index.tz is not None
    )
    if not requires_adjustment:
        return df
    if not index.is_monotonic_increasing:
        # Callers run this after the feature transform, so sorting here would
        # move lag/return features computed in file order next to rows they
        # were not computed from (#1960). Reject, as check_temporal_ordering
        # does for the other backends.
        pos = int(np.flatnonzero(np.diff(index_ns_raw) < 0)[0]) + 1
        raise ValueError(
            f"Temporal ordering violated inside the {split_name} split: "
            f"row {pos} ({index[pos]}) comes before row {pos - 1} "
            f"({index[pos - 1]}). Sort the data by timestamp."
        )
    df = df.copy(deep=False)
    index_ns = index.view("i8").copy()
    positions = np.arange(len(index_ns), dtype=np.int64) * min_gap_ns
    adjusted_ns = np.maximum.accumulate(index_ns - positions) + positions
    adjusted_index = pd.to_datetime(adjusted_ns, utc=True).tz_localize(None)
    # Counted before the adjustment: afterwards the index is unique by design,
    # so the log would always report zero moved ticks.
    duplicate_count = int(index.duplicated().sum())
    df.index = adjusted_index
    if not df.index.is_unique:
        raise ValueError(f"Failed to enforce unique index for {split_name} HFT split.")
    max_shift_ns = int((adjusted_ns - index_ns).max()) if len(index_ns) else 0
    new_min_gap_ns = (
        int(np.diff(adjusted_ns).min()) if len(adjusted_ns) > 1 else min_gap_ns
    )
    logger.info(
        "adjust hft index split={} duplicates={} min_gap_ns={}->{} max_shift_ns={}",
        split_name,
        duplicate_count,
        old_min_gap_ns,
        new_min_gap_ns,
        max_shift_ns,
    )
    return df


def ensure_close_column_for_hft(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Any,
    logger: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ensure raw `close` exists in HFT mode by deriving mid-price from L1 book."""
    mode = getattr(config.env, "mode", EnvMode.MFT)
    if mode != EnvMode.HFT:
        return train_df, val_df, test_df
    return (
        _derive_close_hft_single(train_df, SplitName.TRAIN, logger),
        _derive_close_hft_single(val_df, SplitName.VAL, logger),
        _derive_close_hft_single(test_df, SplitName.TEST, logger),
    )


def ensure_unique_index_for_hft_tradingenv(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Any,
    logger: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ensure unique, monotonic timestamps for HFT data used with TradingEnv."""
    mode = getattr(config.env, "mode", EnvMode.MFT)
    backend = str(getattr(config.env, "backend", "")).lower().strip()
    if mode != EnvMode.HFT or backend != EnvBackend.TRADINGENV:
        return train_df, val_df, test_df
    frames = (train_df, val_df, test_df)
    if all(isinstance(df.index, pd.DatetimeIndex) for df in frames):
        # A split can fall inside a burst of equal timestamps. Spreading them per
        # split would push the end of one split past the start of the next.
        index = train_df.index.append([val_df.index, test_df.index])
        if index.is_monotonic_increasing:
            joint = _deduplicate_hft_index_single(
                pd.DataFrame(index=index), "all", logger
            ).index
            bounds = np.cumsum([0, *(len(df) for df in frames)])
            train_df, val_df, test_df = (
                df.set_axis(joint[begin:end], axis=0)
                for df, begin, end in zip(frames, bounds, bounds[1:], strict=False)
            )
            return train_df, val_df, test_df
    return (
        _deduplicate_hft_index_single(train_df, SplitName.TRAIN, logger),
        _deduplicate_hft_index_single(val_df, SplitName.VAL, logger),
        _deduplicate_hft_index_single(test_df, SplitName.TEST, logger),
    )
