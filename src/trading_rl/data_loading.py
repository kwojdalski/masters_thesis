"""Lazy-loading DataFrame and numpy memmap utilities for on-demand data access."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from trading_rl.constants import SplitName


class LazyDataFrame:
    """DataFrame-like wrapper that loads data lazily from parquet files.

    Implements a subset of the pandas DataFrame interface to be compatible
    with gym_trading_env environments. Only loads data when columns or
    rows are actually accessed, keeping memory usage minimal.

    Attributes are computed on first access and cached. File-based methods
    (to_csv, to_parquet) operate on the in-memory cache.

    Example:
        lazy_df = LazyDataFrame("data/prepared/train.parquet")
        print(len(lazy_df))  # Loads file to get shape
        print(lazy_df["close"].mean())  # Loads and accesses column
        lazy_df.to_parquet("output.parquet")  # Operates on cached DataFrame
    """

    def __init__(
        self,
        file_path: str | Path,
        cache_after_load: bool = True,
    ) -> None:
        """Initialize lazy DataFrame.

        Args:
            file_path: Path to parquet file containing the prepared DataFrame.
            cache_after_load: If True, keep loaded DataFrame in memory after
                first access. If False, reload from disk each time (slower but
                less memory).
        """
        self.file_path = Path(file_path)
        self.cache_after_load = cache_after_load
        self._df: pd.DataFrame | None = None
        self._loaded = False
        # Set through set_attr before the frame is loaded; applied on every load
        # so stamping metadata does not force the split into memory (#1876).
        self._attrs_on_load: dict[str, Any] = {}

    def _load_if_needed(self) -> pd.DataFrame:
        """Load DataFrame from file if not already cached."""
        if self._df is None or (not self.cache_after_load and self._loaded):
            logger.debug("lazy load path={}", self.file_path)
            self._df = pd.read_parquet(self.file_path)
            self._df.attrs.update(self._attrs_on_load)
            self._loaded = True
        return self._df

    def set_attr(self, key: str, value: Any) -> None:
        """Set ``attrs[key]`` without loading the frame.

        Assigning through ``lazy_df.attrs`` reaches ``__getattr__`` and loads
        (and pins) the whole split. The value is kept on the wrapper and applied
        to the frame whenever it is loaded (#1876).
        """
        self._attrs_on_load[key] = value
        if self._df is not None:
            self._df.attrs[key] = value

    def stored_attrs(self) -> dict[str, Any]:
        """Return the frame's ``attrs`` without loading the frame.

        Reads the attrs pandas writes into the parquet schema metadata, merged
        with those set through ``set_attr``.
        """
        if self._df is not None:
            return dict(self._df.attrs)
        attrs: dict[str, Any] = {}
        try:
            import pyarrow.parquet as pq

            raw = (pq.read_schema(self.file_path).metadata or {}).get(b"PANDAS_ATTRS")
            if raw:
                attrs = json.loads(raw)
        except Exception:
            logger.debug("parquet attrs read failed path={}", self.file_path)
        return {**attrs, **self._attrs_on_load}

    def read_index(self) -> pd.Index:
        """Return the row index without loading or caching the columns."""
        if self._df is not None:
            return self._df.index
        return pd.read_parquet(self.file_path, columns=[]).index

    @property
    def columns(self) -> pd.Index:
        """Return DataFrame columns (loads file)."""
        df = self._load_if_needed()
        return df.columns

    @property
    def shape(self) -> tuple[int, ...]:
        """Return DataFrame shape (loads file)."""
        df = self._load_if_needed()
        return df.shape

    def __len__(self) -> int:
        """Return number of rows (loads file)."""
        df = self._load_if_needed()
        return len(df)

    @property
    def n_rows(self) -> int:
        """Return the row count without loading the frame.

        Reads the parquet footer when the frame is not already cached. Callers
        that only need a size for reporting should prefer this over ``len()``:
        ``__len__`` materialises the whole split and, with the default
        ``cache_after_load=True``, pins it for the process lifetime -- 666 MB
        for the pooled val/test splits, even when the split is never evaluated
        (#519).
        """
        if self._df is not None:
            return len(self._df)
        try:
            import pyarrow.parquet as pq

            return pq.ParquetFile(self.file_path).metadata.num_rows
        except Exception:
            logger.debug(
                "parquet footer read failed, falling back to load path={}",
                self.file_path,
            )
            return len(self._load_if_needed())

    def head_rows(self, n: int) -> pd.DataFrame:
        """Return the first *n* rows without materialising or caching the frame.

        ``.iloc`` reaches ``__getattr__`` and loads the whole split first, which
        defeats the point when a caller only needs a bounded prefix -- e.g. the
        periodic-eval env, which can only ever step through its budget (#514).
        Falls back to the normal load path if the parquet cannot be read
        incrementally.
        """
        if self._df is not None:
            return self._df.iloc[:n]
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(self.file_path)
            batches, total = [], 0
            for batch in pf.iter_batches(batch_size=min(max(n, 1), 65_536)):
                batches.append(batch)
                total += batch.num_rows
                if total >= n:
                    break
            if not batches:
                return self._load_if_needed().iloc[:n]
            prefix = pa.Table.from_batches(batches).to_pandas().iloc[:n]
            prefix.attrs.update(self._attrs_on_load)
            return prefix
        except Exception:
            logger.debug(
                "incremental parquet read failed, falling back to load path={}",
                self.file_path,
            )
            return self._load_if_needed().iloc[:n]

    def __getitem__(self, key):
        """Get column by name or slice rows (loads file if needed)."""
        df = self._load_if_needed()
        return df[key]

    def iterrows(self) -> pd.DataFrame.iterrows:
        """Iterate over DataFrame rows (loads file)."""
        df = self._load_if_needed()
        return df.iterrows()

    def head(self, n: int = 5) -> pd.DataFrame:
        """Return first n rows (loads file)."""
        df = self._load_if_needed()
        return df.head(n)

    def to_csv(self, *args, **kwargs) -> None:
        """Write to CSV (operates on cached DataFrame)."""
        df = self._load_if_needed()
        df.to_csv(*args, **kwargs)

    def to_parquet(self, *args, **kwargs) -> None:
        """Write to parquet (operates on cached DataFrame)."""
        df = self._load_if_needed()
        df.to_parquet(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attribute access to underlying DataFrame."""
        if name.startswith("_"):
            raise AttributeError(f"LazyDataFrame has no attribute '{name}'")
        df = self._load_if_needed()
        return getattr(df, name)

    def __repr__(self) -> str:
        """String representation showing file path and cached status."""
        status = "cached" if self._df is not None else "not loaded"
        return f"LazyDataFrame(file_path='{self.file_path}', {status})"


def save_prepared_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, str]:
    """Save prepared train/val/test splits to parquet files.

    Args:
        train_df: Training DataFrame with engineered features.
        val_df: Validation DataFrame with engineered features.
        test_df: Test DataFrame with engineered features.
        output_dir: Directory to save files.

    Returns:
        Dictionary mapping split name to file path.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for split_name, df in [
        (SplitName.TRAIN, train_df),
        (SplitName.VAL, val_df),
        (SplitName.TEST, test_df),
    ]:
        output_path = output_dir / f"{split_name}_prepared.parquet"
        df.to_parquet(output_path)
        paths[split_name] = output_path
        logger.info(
            "save split name={} path={} n_rows={}", split_name, output_path, len(df)
        )

    return paths


def load_prepared_splits(
    output_dir: str | Path,
) -> dict[str, LazyDataFrame]:
    """Load prepared splits as LazyDataFrame instances.

    Args:
        output_dir: Directory containing prepared parquet files.

    Returns:
        Dictionary mapping split name to LazyDataFrame.
    """
    output_dir = Path(output_dir)
    paths = {}

    for split_name in SplitName:
        file_path = output_dir / f"{split_name}_prepared.parquet"
        if not file_path.exists():
            raise FileNotFoundError(f"Prepared split file not found: {file_path}")
        paths[split_name] = LazyDataFrame(file_path)

    logger.info("load lazy splits n_splits={} dir={}", len(paths), output_dir)
    return paths


@dataclass
class MemmapPaths:
    """Paths and metadata for a single symbol's memmap training split."""

    data_path: Path  # float32 array, shape (n_rows, n_cols)
    index_path: Path  # int64 nanosecond timestamps, shape (n_rows,)
    n_rows: int
    columns: list[str]
    symbol: str = ""  # human-readable ticker, e.g. "AAPL"; empty for legacy caches
    # Layout version (see MEMMAP_FORMAT_VERSION); 1 for files without a marker.
    format_version: int = 1


# Bumped when save_symbol_memmap changes what a file holds, so the prepared
# cache check rebuilds older directories. 2: MBP-10 files carry trade_volume,
# without which train-split VWAP was weighted by every add/cancel event (#1375).
MEMMAP_FORMAT_VERSION = 2


def _replace_array(path: Path, array: np.ndarray) -> None:
    """Write an array so that concurrent readers see the old or the new file.

    Parallel runs share memmap directories, and an environment opens its file at
    every episode; overwriting in place could hand it a truncated one.
    """
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, array)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# No market timestamp precedes this; a smaller int64 is a row counter that
# save_symbol_memmap stored for an index without timestamps.
_EARLIEST_REAL_TIMESTAMP_NS = pd.Timestamp("2000-01-01").value


def memmap_window_index(index_ns: np.ndarray) -> pd.Index:
    """Index for a memmap window: timestamps, or a RangeIndex for a row counter.

    ``pd.DatetimeIndex`` accepts a counter 0..N-1 as nanoseconds since 1970 and
    yields 1 ns steps, which makes time-based latency read thousands of rows
    per microsecond.
    """
    index_ns = np.asarray(index_ns)
    if (
        index_ns.dtype.kind in "iu"
        and len(index_ns)
        and int(index_ns.max()) < _EARLIEST_REAL_TIMESTAMP_NS
    ):
        return pd.RangeIndex(len(index_ns))
    return pd.DatetimeIndex(index_ns)


def save_symbol_memmap(
    df: pd.DataFrame,
    output_dir: Path,
    prefix: str,
    symbol: str = "",
) -> MemmapPaths:
    """Save a single DataFrame as numpy memmap files for streaming access.

    Writes two files:
    - ``{prefix}_train_data.npy``: float32 array of shape (N, C).
    - ``{prefix}_train_index.npy``: int64 nanosecond timestamps of shape (N,).
    - ``{prefix}_columns.json``: ordered list of column names.
    - ``{prefix}_format.txt``: :data:`MEMMAP_FORMAT_VERSION` of the layout.

    When ``action`` and ``size`` exist, a numeric ``trade_volume`` column
    (``size`` on trade events, else 0) is stored as well.

    Args:
        df: DataFrame to serialise (training split for one symbol).
        output_dir: Directory to write files into.
        prefix: File name prefix, e.g. ``"0"`` for the first symbol.

    Returns:
        MemmapPaths pointing at the written files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # The string 'action' column is dropped below, and the raw MBP-10 'volume'
    # equals 'size' for every event type, so without this column the VWAP
    # benchmark on the train split would weight add/cancel events like trades
    # while val/test (parquet, which keep 'action') use traded volume (#1375).
    if (
        "action" in df.columns
        and "size" in df.columns
        and "trade_volume" not in df.columns
    ):
        df = df.assign(
            trade_volume=df["size"]
            .where(df["action"].astype(str) == "T", 0)
            .astype(np.float64)
        )

    # Boolean columns hold 0/1 values; select_dtypes(np.number) excludes them,
    # so a bool feature was dropped here but kept in val/test (#1964).
    bool_cols = [c for c in df.columns if pd.api.types.is_bool_dtype(df[c])]
    if bool_cols:
        df = df.astype(dict.fromkeys(bool_cols, np.float32))

    # Drop non-numeric columns — they cannot be stored as float32 and are not
    # needed by the streaming environment (e.g. ticker symbol string columns).
    numeric_df = df.select_dtypes(include=[np.number])
    dropped = set(df.columns) - set(numeric_df.columns)
    if dropped:
        logger.warning(
            "save memmap dropping non-numeric columns cols={}", sorted(dropped)
        )

    columns = list(numeric_df.columns)
    data_path = output_dir / f"{prefix}_train_data.npy"
    _replace_array(data_path, numeric_df.to_numpy(dtype=np.float32))

    try:
        index = df.index
        if isinstance(index, pd.DatetimeIndex):
            index = index.as_unit("ns")  # the file stores nanoseconds
        index_ns = index.astype(np.int64).to_numpy()
    except (TypeError, AttributeError):
        index_ns = np.arange(len(df), dtype=np.int64)
    index_path = output_dir / f"{prefix}_train_index.npy"
    _replace_array(index_path, index_ns)

    (output_dir / f"{prefix}_columns.json").write_text(json.dumps(columns) + "\n")
    (output_dir / f"{prefix}_format.txt").write_text(str(MEMMAP_FORMAT_VERSION))
    symbol_file = output_dir / f"{prefix}_symbol.txt"
    if symbol:
        symbol_file.write_text(symbol)
    else:
        # A symbol-less rewrite must not keep an older build's symbol label.
        symbol_file.unlink(missing_ok=True)

    logger.info(
        "save memmap prefix={} symbol={} dir={} n_rows={}",
        prefix,
        symbol or "?",
        output_dir,
        len(df),
    )
    return MemmapPaths(
        data_path=data_path,
        index_path=index_path,
        n_rows=len(df),
        columns=columns,
        symbol=symbol,
        format_version=MEMMAP_FORMAT_VERSION,
    )


def memmap_limits(data_config: object) -> tuple[int | None, int | None]:
    """Return (files, rows per file) of a memmap directory that belong to a config.

    Scenarios share directories. Files beyond the configured ones are left over
    from a larger run, and rows beyond the training split are another config's
    training data, which here may be validation data. Rows are None in per-day
    mode, where every training file is used in full.
    """
    data_paths = getattr(data_config, "data_paths", None)
    n_files = len(data_paths) if data_paths else 1
    train_size = getattr(data_config, "train_size", None)
    if getattr(data_config, "val_data_paths", None) or train_size is None:
        return n_files, None
    warmup_rows = getattr(data_config, "warmup_rows", 0) or 0
    return n_files, max(0, int(train_size) - warmup_rows)


def load_memmap_paths(
    output_dir: str | Path,
    n_files: int | None = None,
    max_rows: int | None = None,
) -> list[MemmapPaths]:
    """Discover and load all per-symbol memmap metadata from a directory.

    Scans for ``*_train_data.npy`` files written by :func:`save_symbol_memmap`.

    Args:
        output_dir: Directory previously written by :func:`save_symbol_memmap`.
        n_files: Only return files numbered below this (see :func:`memmap_limits`).
        max_rows: Expose at most this many leading rows per file.

    Returns:
        List of :class:`MemmapPaths`, one per symbol, sorted by prefix.
    """
    output_dir = Path(output_dir)
    results: list[MemmapPaths] = []

    def _by_number(path: Path) -> tuple[int, str]:
        # Text order puts 10 before 2. A fresh build lists files numerically and
        # the env shuffles list positions by seed, so the run that built the
        # cache saw other episodes than later runs with the same seed.
        prefix = path.name.removesuffix("_train_data.npy")
        return (int(prefix) if prefix.isdigit() else -1, prefix)

    for data_file in sorted(output_dir.glob("*_train_data.npy"), key=_by_number):
        prefix = data_file.name[: -len("_train_data.npy")]
        if n_files is not None and prefix.isdigit() and int(prefix) >= n_files:
            continue
        index_file = output_dir / f"{prefix}_train_index.npy"
        cols_file = output_dir / f"{prefix}_columns.json"
        if not index_file.exists() or not cols_file.exists():
            logger.warning("skip incomplete memmap prefix={}", prefix)
            continue
        _data = np.load(data_file, mmap_mode="r")
        n_rows = _data.shape[0]
        if max_rows is not None:
            n_rows = min(n_rows, max_rows)
        del _data
        columns = json.loads(cols_file.read_text())
        symbol_file = output_dir / f"{prefix}_symbol.txt"
        symbol = symbol_file.read_text().strip() if symbol_file.exists() else ""
        format_file = output_dir / f"{prefix}_format.txt"
        try:
            format_version = int(format_file.read_text().strip())
        except (FileNotFoundError, ValueError):
            format_version = 1
        results.append(
            MemmapPaths(
                data_path=data_file,
                index_path=index_file,
                n_rows=n_rows,
                columns=columns,
                symbol=symbol,
                format_version=format_version,
            )
        )

    logger.info("load memmap n_symbols={} dir={}", len(results), output_dir)
    return results
