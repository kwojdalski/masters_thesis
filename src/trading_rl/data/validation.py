"""Data validation utilities for trading RL."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from logger import get_logger
from trading_rl.constants import MBOAction

logger = get_logger(__name__)

#: Fewest rows a split can have and still be stepped: reset sits on row 0 and
#: the first step moves to row 1 (#1857).
MIN_SPLIT_ROWS = 2


class DataValidator:
    """Validates prepared split data before building RL environments.

    Each check is independently callable and can be disabled via constructor
    flags.  The :meth:`validate` method runs all enabled checks in order.

    Args:
        check_nan: Enable NaN value check (default True).
        check_inf: Enable infinite value check (default True).
        check_duplicates: Enable duplicate index check (default True).
        check_zero_variance: Enable zero-variance feature check (default True).
    """

    def __init__(
        self,
        check_nan: bool = True,
        check_inf: bool = True,
        check_duplicates: bool = True,
        check_zero_variance: bool = True,
        check_lob_deltas: bool = True,
        check_temporal_order: bool = True,
        check_overlap: bool = True,
        check_sizes: bool = True,
        lob_levels: int = 5,
    ) -> None:
        self.check_nan = check_nan
        self.check_inf = check_inf
        self.check_duplicates = check_duplicates
        self.check_zero_variance = check_zero_variance
        self.check_lob_deltas = check_lob_deltas
        self.check_temporal_order = check_temporal_order
        self.check_overlap = check_overlap
        self.check_sizes = check_sizes
        self.lob_levels = lob_levels

    # ------------------------------------------------------------------
    # Individual checks — each raises ValueError on failure
    # ------------------------------------------------------------------

    def check_empty_splits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> None:
        """Raise ValueError if any split is empty or too short to step through.

        A one-row split passed this check and then failed on the env's first
        step with "step() called after the episode ended" (#1857).
        """
        if train_df.empty:
            raise ValueError(
                "Training data is empty. Check data_path or download settings."
            )
        if val_df.empty:
            raise ValueError("Validation data is empty. Check train/validation sizes.")
        if test_df.empty:
            raise ValueError(
                "Test data is empty. Check train/validation size settings."
            )
        for split_name, split_df in (
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ):
            if len(split_df) < MIN_SPLIT_ROWS:
                raise ValueError(
                    f"{split_name} split has {len(split_df)} row(s); an episode "
                    f"needs at least {MIN_SPLIT_ROWS} (reset row plus one step). "
                    "Check data.train_size, data.warmup_rows, "
                    "data.validation_size and data.test_size."
                )

    def check_close_column(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> None:
        """Raise ValueError if the 'close' column is missing from any split."""
        for split_name, split_df in (
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ):
            if "close" not in split_df.columns:
                raise ValueError(
                    f"Data must contain raw 'close' column for environment pricing. "
                    f"Found columns in {split_name} data: {list(split_df.columns)}"
                )

    def check_positive_prices(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        price_columns: list[str] | tuple[str, ...] = ("close",),
    ) -> None:
        """Raise ValueError if a price column holds a zero or negative value.

        A local file never goes through ``BaseDataSource.validate_ohlcv``, so
        non-positive prices passed validation and failed only after data
        preparation, in the env or in a log-return feature (#1862).

        Args:
            train_df: Training split.
            val_df: Validation split.
            test_df: Test split.
            price_columns: Columns to check; those missing from a split are
                skipped.
        """
        for split_name, split_df in (
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ):
            for col in dict.fromkeys(price_columns):
                if col not in split_df.columns:
                    continue
                values = pd.to_numeric(split_df[col], errors="coerce")
                bad = (values <= 0).to_numpy()
                if bad.any():
                    pos = int(np.flatnonzero(bad)[0])
                    raise ValueError(
                        f"{split_name} data has {int(bad.sum())} non-positive "
                        f"value(s) in price column {col!r}; the first is "
                        f"{values.iloc[pos]} at {split_df.index[pos]}. Prices "
                        "must be positive."
                    )

    def check_quotes(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        bid_column: str = "bid_px_00",
        ask_column: str = "ask_px_00",
    ) -> None:
        """Raise ValueError if a split holds a crossed best quote.

        The broker buys at the ask, sells at the bid and marks positions at
        the opposite side, so a row with ``bid > ask`` turns the spread cost
        into a riskless gain (#1888). Locked rows (``bid == ask``) only zero
        the cost and occur in real feeds, so they pass. Splits without both
        columns are skipped.

        Args:
            train_df: Training split.
            val_df: Validation split.
            test_df: Test split.
            bid_column: Best-bid price column.
            ask_column: Best-ask price column.
        """
        for split_name, split_df in (
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ):
            check_quotes_not_crossed(split_df, split_name, bid_column, ask_column)

    def check_feature_columns(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        selected_columns: list[str] | None = None,
    ) -> None:
        """Raise ValueError if feature columns are absent.

        Training data needs at least one feature_* column, and every split
        needs each of ``selected_columns`` (``env.feature_columns``).
        """
        feature_cols = [
            col for col in train_df.columns if str(col).startswith("feature_")
        ]
        if not feature_cols:
            raise ValueError(
                "No feature_* columns found in prepared data. "
                "Define features in data.feature_config."
            )
        for split_name, split_df in (
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ):
            # feature_position is added by the env at run time, not prepared.
            missing = [
                col
                for col in selected_columns or []
                if col not in split_df.columns and col != "feature_position"
            ]
            if missing:
                raise ValueError(
                    f"{split_name} data lacks columns selected in "
                    f"env.feature_columns: {missing}"
                )

    def check_env_feature_columns_prefix(
        self,
        config: Any,
    ) -> None:
        """Raise ValueError if env.feature_columns contains non-feature_* names."""
        env_feature_cols = getattr(config.env, "feature_columns", None)
        if env_feature_cols:
            non_feature_cols = [
                col for col in env_feature_cols if not str(col).startswith("feature_")
            ]
            if non_feature_cols:
                raise ValueError(
                    "env.feature_columns must contain only feature_* columns. "
                    f"Found: {non_feature_cols}"
                )

    def check_nan_values(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> None:
        """Raise ValueError if any split contains NaN values."""
        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            if split_df.isnull().any().any():
                nan_cols = split_df.columns[split_df.isnull().any()].tolist()
                raise ValueError(
                    f"{split_name} data contains NaN values in columns: {nan_cols}. "
                    f"Clean the data before training."
                )

    def check_inf_values(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> None:
        """Raise ValueError if any split contains infinite values."""
        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            numeric_cols = split_df.select_dtypes(include="number").columns
            if np.isinf(split_df[numeric_cols].values).any():
                inf_cols = [
                    c for c in numeric_cols if np.isinf(split_df[c].values).any()
                ]
                raise ValueError(
                    f"{split_name} data contains infinite values in columns: {inf_cols}. "
                    f"Clean the data before training."
                )

    def check_duplicate_index(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> None:
        """Raise ValueError if any split contains duplicate index entries."""
        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            # Duplicate row check — identical index + identical data is a data pipeline bug.
            if split_df.index.duplicated().any():
                n_dups = split_df.index.duplicated().sum()
                raise ValueError(
                    f"{split_name} data contains {n_dups} duplicate index entries. "
                    f"De-duplicate before training."
                )

    def check_zero_variance_features(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        selected_columns: list[str] | None = None,
    ) -> None:
        """Raise ValueError if any split has zero-variance feature columns.

        When selected_columns is provided only those columns are checked —
        computed-but-not-selected features (e.g. hour_sin on single-day data)
        are ignored so a stale cache doesn't force a full rebuild.
        """
        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            if selected_columns is not None:
                feat_cols_in_split = [
                    c for c in selected_columns if c in split_df.columns
                ]
            else:
                feat_cols_in_split = [
                    c for c in split_df.columns if str(c).startswith("feature_")
                ]
            if feat_cols_in_split:
                values = split_df[feat_cols_in_split].astype("float64")
                # A constant column whose value is not a dyadic float (0.3,
                # 1/3, a one-tick spread in bps) has a std of ~1e-16 from
                # round-off, so `std == 0` missed it (#1884). Compare the range
                # against a relative tolerance instead. Columns with fewer than
                # two non-NaN values keep the old behavior (std is NaN there);
                # an inf makes both range and tolerance inf, and inf values are
                # reported by their own check, so require a finite range.
                value_range = values.max() - values.min()
                tolerance = 1e-12 * np.maximum(1.0, values.mean().abs())
                constant = (
                    np.isfinite(value_range)
                    & (value_range <= tolerance)
                    & (values.count() >= 2)
                )
                zero_var = value_range.index[constant].tolist()
                if zero_var:
                    raise ValueError(
                        f"{split_name} data has zero-variance feature columns: {zero_var}. "
                        f"These carry no signal and will produce NaN/inf during normalization."
                    )

    def check_temporal_ordering(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        within_split: bool = True,
    ) -> None:
        """Raise ValueError if splits are not in strict temporal order.

        Checks that each split's DatetimeIndex is non-decreasing (duplicates
        are left to ``check_duplicate_index``) and then train < val < test using
        the min/max of each split's index. Comparing only min/max let rows out
        of order inside a split pass (#1858). Splits without a DatetimeIndex
        are skipped; the others are still compared with each other (#2121).

        Args:
            train_df: Training split.
            val_df: Validation split.
            test_df: Test split.
            within_split: Check the order inside each split. Pass False for
                pooled splits, which concatenate symbols and restart the clock
                at each symbol.
        """
        frames = {"train": train_df, "val": val_df, "test": test_df}
        if within_split:
            for split_name, split_df in frames.items():
                index = split_df.index
                if not isinstance(index, pd.DatetimeIndex):
                    continue
                if index.is_monotonic_increasing:
                    continue
                pos = int(np.flatnonzero(np.diff(index.as_unit("ns").asi8) < 0)[0]) + 1
                raise ValueError(
                    f"Temporal ordering violated inside the {split_name} split: "
                    f"row {pos} ({index[pos]}) comes before row {pos - 1} "
                    f"({index[pos - 1]}). Sort the data by timestamp."
                )
        for earlier, later in (("train", "val"), ("val", "test"), ("train", "test")):
            earlier_index, later_index = frames[earlier].index, frames[later].index
            if not (
                isinstance(earlier_index, pd.DatetimeIndex)
                and isinstance(later_index, pd.DatetimeIndex)
            ):
                continue
            end, start = earlier_index.max(), later_index.min()
            if end >= start:
                raise ValueError(
                    f"Temporal ordering violated: {earlier} ends at {end} but "
                    f"{later} starts at {start}. {later.capitalize()} data must "
                    f"come after {earlier} data."
                )

    def check_no_index_overlap(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> None:
        """Raise ValueError if any two splits share index values (data leakage)."""
        train_idx = set(train_df.index)
        val_idx = set(val_df.index)
        test_idx = set(test_df.index)
        tv = train_idx & val_idx
        if tv:
            raise ValueError(
                f"Data leakage: {len(tv)} index values shared between train and val splits."
            )
        tt = train_idx & test_idx
        if tt:
            raise ValueError(
                f"Data leakage: {len(tt)} index values shared between train and test splits."
            )
        vt = val_idx & test_idx
        if vt:
            raise ValueError(
                f"Data leakage: {len(vt)} index values shared between val and test splits."
            )

    def check_split_sizes(
        self,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        expected_val_size: int | None,
        expected_test_size: int | None,
    ) -> None:
        """Raise ValueError if val or test row count doesn't match config sizes.

        This catches stale prepared-data caches written before validation_size /
        test_size were added to the config (e.g. 969 K rows instead of 50 K).
        """
        if expected_val_size is not None and len(val_df) != expected_val_size:
            raise ValueError(
                f"Val split has {len(val_df):,} rows but config validation_size="
                f"{expected_val_size:,}. Delete the prepared-data cache and rerun."
            )
        if expected_test_size is not None and len(test_df) != expected_test_size:
            raise ValueError(
                f"Test split has {len(test_df):,} rows but config test_size="
                f"{expected_test_size:,}. Delete the prepared-data cache and rerun."
            )

    def check_lob_delta(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        levels: int | None = None,
        bid_px_prefix: str = "bid_px_",
        ask_px_prefix: str = "ask_px_",
        bid_sz_prefix: str = "bid_sz_",
        ask_sz_prefix: str = "ask_sz_",
        trades_kept: bool = False,
    ) -> None:
        """Raise ValueError if any consecutive LOB rows are identical across all tracked levels.

        Checks that every row has at least one change (delta) in price or size
        across the first ``levels`` LOB levels compared to the previous row.
        A fully unchanged book between consecutive ticks indicates stale/duplicated
        data that should have been filtered by filter_unchanged_lob.  Trade prints
        are exempt: they carry information even when the book does not move, and
        ``filter_lob_keep_trades`` retains them on purpose.  Pass that setting as
        ``trades_kept``: memmap splits hold numeric columns only, so without the
        ``action`` column a kept trade looks the same as a stale row and the
        split cannot be checked.
        """
        n_levels = levels if levels is not None else self.lob_levels
        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            lob_cols = []
            for i in range(n_levels):
                for prefix in (
                    bid_px_prefix,
                    ask_px_prefix,
                    bid_sz_prefix,
                    ask_sz_prefix,
                ):
                    col = f"{prefix}{i:02d}"
                    if col in split_df.columns:
                        lob_cols.append(col)

            if not lob_cols:
                # No LOB columns present — skip silently (non-LOB dataset).
                continue

            if trades_kept and "action" not in split_df.columns:
                logger.info(
                    "skip lob delta check split={} reason=trades kept, no action column",
                    split_name,
                )
                continue

            lob = split_df[lob_cols]
            # diff() is NaN for the first row; fillna(1) so the first row is never flagged.
            unchanged = (lob.diff().fillna(1) == 0).all(axis=1)
            if "action" in split_df.columns:
                unchanged &= split_df["action"].astype(str) != MBOAction.TRADE
            n_unchanged = int(unchanged.sum())
            if n_unchanged > 0:
                pct = 100.0 * n_unchanged / len(split_df)
                raise ValueError(
                    f"{split_name} data has {n_unchanged} rows ({pct:.2f}%) where the "
                    f"full order book is unchanged across all {n_levels} levels. "
                    f"Run filter_unchanged_lob() before building the dataset."
                )

    # ------------------------------------------------------------------
    # Composite entry point
    # ------------------------------------------------------------------

    def validate(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        config: Any,
    ) -> None:
        """Run all enabled checks against the prepared splits.

        Args:
            train_df: Training split DataFrame.
            val_df: Validation split DataFrame.
            test_df: Test split DataFrame.
            config: Config object exposing at least ``config.env.feature_columns``.
        """
        selected_columns = getattr(
            getattr(config, "env", None), "feature_columns", None
        )
        # Always-on structural checks
        self.check_empty_splits(train_df, val_df, test_df)
        self.check_close_column(train_df, val_df, test_df)
        self.check_positive_prices(train_df, val_df, test_df, price_columns(config))
        self.check_quotes(train_df, val_df, test_df, *quote_columns(config))
        self.check_feature_columns(train_df, val_df, test_df, selected_columns)
        self.check_env_feature_columns_prefix(config)

        # Optionally-disabled data quality checks
        if self.check_nan:
            self.check_nan_values(train_df, val_df, test_df)
        if self.check_inf:
            self.check_inf_values(train_df, val_df, test_df)
        if self.check_duplicates:
            self.check_duplicate_index(train_df, val_df, test_df)
        if self.check_zero_variance:
            self.check_zero_variance_features(
                train_df, val_df, test_df, selected_columns
            )
        if self.check_lob_deltas:
            self.check_lob_delta(
                train_df,
                val_df,
                test_df,
                levels=getattr(
                    getattr(config, "data", None), "filter_lob_levels", None
                ),
                trades_kept=getattr(
                    getattr(config, "data", None), "filter_lob_keep_trades", False
                ),
            )
        if self.check_temporal_order:
            self.check_temporal_ordering(
                train_df,
                val_df,
                test_df,
                within_split=not splits_pool_symbols(config),
            )
        if self.check_overlap:
            self.check_no_index_overlap(train_df, val_df, test_df)
        if self.check_sizes:
            expected_val_size = getattr(
                getattr(config, "data", None), "validation_size", None
            )
            expected_test_size = getattr(
                getattr(config, "data", None), "test_size", None
            )
            self.check_split_sizes(
                val_df, test_df, expected_val_size, expected_test_size
            )


def price_columns(config: Any) -> list[str]:
    """Price columns that must be positive: close, the env price column, and
    the bid/ask columns when trades fill at them."""
    env = getattr(config, "env", None)
    cols = ["close"]
    if getattr(env, "price_column", None):
        cols.append(str(env.price_column))
    if str(getattr(env, "execution_price", "mid")) == "bid_ask":
        cols.append(str(getattr(env, "bid_column", "bid_px_00")))
        cols.append(str(getattr(env, "ask_column", "ask_px_00")))
    return list(dict.fromkeys(cols))


def quote_columns(config: Any) -> tuple[str, str]:
    """Best-bid and best-ask column names configured for the env."""
    env = getattr(config, "env", None)
    return (
        str(getattr(env, "bid_column", "bid_px_00")),
        str(getattr(env, "ask_column", "ask_px_00")),
    )


def check_quotes_not_crossed(
    df: pd.DataFrame,
    split_name: str,
    bid_column: str = "bid_px_00",
    ask_column: str = "ask_px_00",
) -> None:
    """Raise ValueError if ``df`` has a crossed row (``bid > ask``).

    Locked rows (``bid == ask``) are allowed: they occur in real equity feeds
    and a zero spread cannot turn the bid/ask fill cost into a gain, whereas a
    crossed book can. Rows where either side is NaN (an empty book side) are not compared; the
    NaN checks report those.

    Args:
        df: Frame to check; skipped unless it has both quote columns.
        split_name: Name used in the error message.
        bid_column: Best-bid price column.
        ask_column: Best-ask price column.
    """
    if bid_column not in df.columns or ask_column not in df.columns:
        return
    bid = pd.to_numeric(df[bid_column], errors="coerce").to_numpy()
    ask = pd.to_numeric(df[ask_column], errors="coerce").to_numpy()
    bad = bid > ask
    if bad.any():
        pos = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"{split_name} data has {int(bad.sum())} crossed quote "
            f"row(s) ({bid_column} > {ask_column}); the first is "
            f"bid={bid[pos]} ask={ask[pos]} at {df.index[pos]}. Drop them, "
            "e.g. with trading_rl.data.lob_filters.filter_valid_lob, before "
            "building the dataset."
        )


def splits_pool_symbols(config: Any) -> bool:
    """Whether the prepared splits concatenate several symbols' frames.

    Pooled mode without memmap streaming stacks every symbol's split, so the
    index restarts at each symbol; per-day and streaming modes keep one file
    per split.
    """
    data = getattr(config, "data", None)
    paths = getattr(data, "data_paths", None) or []
    return (
        len(paths) > 1
        and not getattr(data, "memmap_dir", None)
        and not getattr(data, "val_data_paths", None)
    )


def validate_prepared_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Any,
) -> None:
    """Validate prepared split data before building environments.

    This is a thin wrapper around :class:`DataValidator` with all checks enabled.
    It exists for backwards compatibility — prefer instantiating ``DataValidator``
    directly when you need to skip individual checks.
    """
    DataValidator().validate(train_df, val_df, test_df, config)
