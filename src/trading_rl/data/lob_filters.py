"""LOB (Limit Order Book) data filtering utilities.

Functions for filtering order book data to remove:
- Stale/unchanged data
- Periods of no activity
- Invalid or corrupted LOB snapshots
"""

from __future__ import annotations

import pandas as pd
from loguru import logger

from trading_rl.constants import MBOAction


def filter_unchanged_lob(
    df: pd.DataFrame,
    levels: int = 5,
    bid_px_prefix: str = "bid_px_",
    ask_px_prefix: str = "ask_px_",
    bid_sz_prefix: str = "bid_sz_",
    ask_sz_prefix: str = "ask_sz_",
    keep_first: bool = True,
    keep_trades: bool = False,
    action_col: str = "action",
) -> pd.DataFrame:
    """Filter out rows where LOB hasn't changed from previous tick.

    Removes rows where all bid/ask prices and sizes for the specified levels
    are identical to the previous row. This is useful for:
    - Removing stale data during low-activity periods
    - Reducing dataset size without losing information
    - Focusing on active trading periods

    Args:
        df: DataFrame with LOB data
        levels: Number of LOB levels to check (default: 5 for L0-L4)
        bid_px_prefix: Column prefix for bid prices (default: "bid_px_")
        ask_px_prefix: Column prefix for ask prices (default: "ask_px_")
        bid_sz_prefix: Column prefix for bid sizes (default: "bid_sz_")
        ask_sz_prefix: Column prefix for ask sizes (default: "ask_sz_")
        keep_first: Whether to keep the first row (default: True)
        keep_trades: Keep trade prints even when the book is unchanged. A trade
            is often recorded one row before the size reduction it causes, so
            without this most prints are dropped and features built from the
            trade tape see only a fraction of the volume (#850).
        action_col: Column holding the event action, used by ``keep_trades``

    Returns:
        Filtered DataFrame with only rows where LOB changed, plus all trade
        prints when ``keep_trades`` is set

    Example:
        >>> df_active = filter_unchanged_lob(df, levels=5)
        >>> print(
        ...     f"Kept {len(df_active)}/{len(df)} rows ({100 * len(df_active) / len(df):.1f}%)"
        ... )
    """
    # levels=0 leaves nothing to compare, so every row after the first would be
    # dropped as "unchanged" (#1512). None, not 0, disables the filter upstream.
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}")

    if len(df) == 0:
        return df.copy()

    # Build list of columns to check
    columns_to_check = []
    for i in range(levels):
        columns_to_check.extend(
            [
                f"{bid_px_prefix}{i:02d}",
                f"{ask_px_prefix}{i:02d}",
                f"{bid_sz_prefix}{i:02d}",
                f"{ask_sz_prefix}{i:02d}",
            ]
        )

    # Verify all columns exist
    required_cols = [*columns_to_check, *([action_col] if keep_trades else [])]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required LOB columns: {missing_cols}. "
            f"Available columns: {list(df.columns)}"
        )

    # Check which rows have changes
    # Compare each row to the previous row across all LOB columns
    subset = df[columns_to_check]

    # Row is different if ANY column changed from previous row. NaN != NaN is
    # True, so an empty level (NaN price in raw Databento data) that stays empty
    # would mark every row as changed (#1662).
    prev = subset.shift(1)
    changed = ((subset != prev) & ~(subset.isna() & prev.isna())).any(axis=1)

    # Row 0 has no previous row: shift(1) makes it NaN, and any real value
    # compared to NaN via != is already True, so `changed.iloc[0]` is True
    # regardless of keep_first unless explicitly overridden here.
    changed.iloc[0] = keep_first

    if keep_trades:
        changed |= df[action_col].astype(str) == MBOAction.TRADE

    # Filter to only changed rows
    df_filtered = df[changed].copy()

    n_original = len(df)
    n_filtered = len(df_filtered)
    n_removed = n_original - n_filtered
    pct_kept = 100 * n_filtered / n_original if n_original > 0 else 0

    logger.info(
        f"LOB change filter: kept {n_filtered:,}/{n_original:,} rows "
        f"({pct_kept:.1f}%), removed {n_removed:,} unchanged rows"
    )

    return df_filtered


def filter_valid_lob(
    df: pd.DataFrame,
    levels: int = 5,
    bid_px_prefix: str = "bid_px_",
    ask_px_prefix: str = "ask_px_",
    bid_sz_prefix: str = "bid_sz_",
    ask_sz_prefix: str = "ask_sz_",
    min_spread_bps: float = 0.1,
    max_spread_bps: float = 100.0,
    min_size: float = 0.0,
) -> pd.DataFrame:
    """Filter out invalid or corrupted LOB snapshots.

    Removes rows with:
    - Crossed book (bid >= ask)
    - Spread too tight or too wide
    - Non-positive or infinite prices and sizes at any checked level
    - Missing/NaN values

    Args:
        df: DataFrame with LOB data
        levels: Number of LOB levels to validate
        bid_px_prefix: Column prefix for bid prices
        ask_px_prefix: Column prefix for ask prices
        bid_sz_prefix: Column prefix for bid sizes
        ask_sz_prefix: Column prefix for ask sizes
        min_spread_bps: Minimum allowed spread in basis points (default: 0.1)
        max_spread_bps: Maximum allowed spread in basis points (default: 100.0)
        min_size: Smallest size kept, inclusive; sizes must be positive
            whatever its value (default: 0.0)

    Returns:
        Filtered DataFrame with only valid LOB snapshots

    Example:
        >>> df_valid = filter_valid_lob(df, levels=5, min_spread_bps=0.5)
    """
    # levels=0 would check nothing and pass every row as valid (#2028).
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}")

    if len(df) == 0:
        return df.copy()

    n_original = len(df)
    valid_mask = pd.Series(True, index=df.index)

    # Check each level
    for i in range(levels):
        bid_px_col = f"{bid_px_prefix}{i:02d}"
        ask_px_col = f"{ask_px_prefix}{i:02d}"
        bid_sz_col = f"{bid_sz_prefix}{i:02d}"
        ask_sz_col = f"{ask_sz_prefix}{i:02d}"

        # Check columns exist
        for col in [bid_px_col, ask_px_col, bid_sz_col, ask_sz_col]:
            if col not in df.columns:
                raise ValueError(f"Missing column: {col}")

        bid_px = df[bid_px_col]
        ask_px = df[ask_px_col]
        bid_sz = df[bid_sz_col]
        ask_sz = df[ask_sz_col]

        # Filter criteria
        # 1. No NaN values
        valid_mask &= ~bid_px.isna()
        valid_mask &= ~ask_px.isna()
        valid_mask &= ~bid_sz.isna()
        valid_mask &= ~ask_sz.isna()

        # 2. Positive finite prices and sizes
        for values in (bid_px, ask_px, bid_sz, ask_sz):
            valid_mask &= (values > 0) & (values < float("inf"))
        valid_mask &= bid_sz >= min_size
        valid_mask &= ask_sz >= min_size

        # 3. Valid spread (for level 0 only)
        if i == 0:
            # Not crossed
            valid_mask &= bid_px < ask_px

            # Spread in reasonable range
            mid_price = (bid_px + ask_px) / 2
            spread_bps = ((ask_px - bid_px) / mid_price) * 10000

            valid_mask &= spread_bps >= min_spread_bps
            valid_mask &= spread_bps <= max_spread_bps

        # 4. Prices are ordered correctly within side
        if i > 0:
            prev_bid_col = f"{bid_px_prefix}{i - 1:02d}"
            prev_ask_col = f"{ask_px_prefix}{i - 1:02d}"

            # Bids should decrease as levels go deeper
            valid_mask &= bid_px <= df[prev_bid_col]

            # Asks should increase as levels go deeper
            valid_mask &= ask_px >= df[prev_ask_col]

    df_filtered = df[valid_mask].copy()

    n_filtered = len(df_filtered)
    n_removed = n_original - n_filtered
    pct_kept = 100 * n_filtered / n_original if n_original > 0 else 0

    logger.info(
        f"LOB validity filter: kept {n_filtered:,}/{n_original:,} rows "
        f"({pct_kept:.1f}%), removed {n_removed:,} invalid rows"
    )

    return df_filtered


def filter_active_lob(
    df: pd.DataFrame,
    levels: int = 5,
    remove_unchanged: bool = True,
    validate: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Combined filter for active, valid LOB data.

    Applies both unchanged and validity filters in sequence.

    Args:
        df: DataFrame with LOB data
        levels: Number of LOB levels to check
        remove_unchanged: Whether to remove unchanged rows (default: True)
        validate: Whether to validate LOB snapshots (default: True)
        **kwargs: Additional arguments passed to filter functions

    Returns:
        Filtered DataFrame with active, valid LOB data

    Example:
        >>> df_active = filter_active_lob(
        ...     df, levels=5, min_spread_bps=0.5, max_spread_bps=50.0
        ... )
    """
    import inspect

    n_original = len(df)

    def _accepted(func) -> dict:
        # Each stage gets only its own options: forwarding all of them made the
        # documented min_spread_bps call raise in filter_unchanged_lob.
        names = set(inspect.signature(func).parameters)
        return {k: v for k, v in kwargs.items() if k in names}

    unknown = (
        set(kwargs)
        - set(inspect.signature(filter_valid_lob).parameters)
        - set(inspect.signature(filter_unchanged_lob).parameters)
    )
    if unknown:
        raise TypeError(f"filter_active_lob got unexpected options: {sorted(unknown)}")

    # First validate (removes invalid data)
    if validate:
        df = filter_valid_lob(df, levels=levels, **_accepted(filter_valid_lob))

    # Then remove unchanged (removes stale data)
    if remove_unchanged:
        df = filter_unchanged_lob(df, levels=levels, **_accepted(filter_unchanged_lob))

    n_filtered = len(df)
    pct_kept = 100 * n_filtered / n_original if n_original > 0 else 0

    logger.info(
        f"Combined LOB filter: kept {n_filtered:,}/{n_original:,} rows "
        f"({pct_kept:.1f}%)"
    )

    return df


def get_lob_change_stats(
    df: pd.DataFrame,
    levels: int = 5,
    bid_px_prefix: str = "bid_px_",
    ask_px_prefix: str = "ask_px_",
    bid_sz_prefix: str = "bid_sz_",
    ask_sz_prefix: str = "ask_sz_",
) -> pd.DataFrame:
    """Calculate statistics about LOB changes.

    Returns a DataFrame with per-column change statistics:
    - n_changes: Number of times the column changed
    - pct_changes: Percentage of rows where column changed
    - mean_abs_change: Mean absolute change when changed
    - std_abs_change: Std dev of absolute changes

    Args:
        df: DataFrame with LOB data
        levels: Number of LOB levels to analyze
        bid_px_prefix: Column prefix for bid prices
        ask_px_prefix: Column prefix for ask prices
        bid_sz_prefix: Column prefix for bid sizes
        ask_sz_prefix: Column prefix for ask sizes

    Returns:
        DataFrame with change statistics per column

    Example:
        >>> stats = get_lob_change_stats(df, levels=5)
        >>> print(stats.sort_values("pct_changes", ascending=False))
    """
    if len(df) == 0:
        return pd.DataFrame()

    columns_to_check = []
    for i in range(levels):
        columns_to_check.extend(
            [
                f"{bid_px_prefix}{i:02d}",
                f"{ask_px_prefix}{i:02d}",
                f"{bid_sz_prefix}{i:02d}",
                f"{ask_sz_prefix}{i:02d}",
            ]
        )

    stats = []
    for col in columns_to_check:
        if col not in df.columns:
            continue

        # Differences of unsigned sizes wrap around instead of going negative.
        values = df[col].astype(float)
        prev = values.shift(1)
        # NaN != NaN is True: an always-empty level would count as changing on
        # every row (#1663).
        changes = (values != prev) & ~(values.isna() & prev.isna())

        # Exclude first row (no previous to compare)
        changes.iloc[0] = False

        abs_changes = (values - values.shift(1)).abs()

        stats.append(
            {
                "column": col,
                "n_changes": changes.sum(),
                # A single row has no transitions; avoid a 0/0 NaN.
                "pct_changes": 100 * changes.sum() / max(len(df) - 1, 1),
                "mean_abs_change": abs_changes[changes].mean() if changes.any() else 0,
                "std_abs_change": abs_changes[changes].std() if changes.any() else 0,
            }
        )

    return pd.DataFrame(stats)
