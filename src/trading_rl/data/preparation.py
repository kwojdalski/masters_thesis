"""Data preparation pipeline for trading RL."""

from __future__ import annotations

import gc
import hashlib
import os
import shutil
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logger import get_logger, setup_logging
from trading_rl.constants import EnvBackend, EnvMode, EvalSymbolSelection
from trading_rl.data.cache import (
    _feature_cache_key,
    _invalidate_prepared_cache,
    _load_prepared_pipeline_state,
    _mark_build_in_progress,
    _prepared_cache_compatible,
    _write_prepared_cache_metadata,
    _write_prepared_pipeline_state,
    pipeline_anchors_to_splits,
)
from trading_rl.data.hft import (
    _deduplicate_hft_index_single,
    _derive_close_hft_single,
    ensure_close_column_for_hft,
    ensure_unique_index_for_hft_tradingenv,
)
from trading_rl.data.loading import (
    _SYMBOL_STATES,
    PreparedDataset,
    download_trading_data,
    dump_pipeline_state,
    load_trading_data,
    restore_pipeline_state,
    with_symbol_states,
)
from trading_rl.data.validation import (
    MIN_SPLIT_ROWS,
    DataValidator,
    price_columns,
    validate_prepared_data,
)
from trading_rl.data_loading import (
    LazyDataFrame,
    MemmapPaths,
    load_memmap_paths,
    load_prepared_splits,
    memmap_limits,
    memmap_window_index,
    save_prepared_splits,
    save_symbol_memmap,
)

logger = get_logger(__name__)


def _worker_log_init() -> None:
    """Configure Loguru in a spawned data-preparation worker."""
    setup_logging(
        level=os.environ.get("LOGURU_LEVEL", "INFO"),
        colored_output=os.environ.get("LOGURU_COLORIZE", "NO") == "YES",
    )


def _resolve_symbol_index(
    strategy: str, n_symbols: int, seed: int | None = None
) -> int:
    """Return the index of the representative symbol for streaming-mode splits.

    "first"   — always 0
    "random"  — uniform random pick; seeded from `seed` for reproducibility
    "rotated" — ``seed % n_symbols``

    Pure in (strategy, n_symbols, seed) by design. "rotated" previously read and
    incremented a counter file under memmap_dir, which every pooled scenario
    shares: each train invocation advanced it, so the agents compared within one
    hypothesis were each scored on a different symbol, and no rerun reproduced
    the previous assignment (#518). Rotating on the seed keeps scenarios sharing
    a seed aligned — which is what H1/H2/H3 need, since they compare algorithms
    or feature sets and must hold the eval symbol fixed — while still letting a
    multi-seed sweep cover different held-out symbols.
    """
    if strategy == EvalSymbolSelection.RANDOM:
        idx = int(np.random.default_rng(seed).integers(n_symbols))
        logger.info(
            "eval_symbol_selection=random seed={} picked idx={} of {}",
            seed,
            idx,
            n_symbols,
        )
        return idx
    if strategy == EvalSymbolSelection.ROTATED:
        idx = (seed if seed is not None else 0) % n_symbols
        logger.info(
            "eval_symbol_selection=rotated seed={} idx={} of {}",
            seed,
            idx,
            n_symbols,
        )
        return idx
    if strategy != EvalSymbolSelection.FIRST:
        raise ValueError(
            f"unknown eval_symbol_selection {strategy!r}; expected one of "
            f"{[m.value for m in EvalSymbolSelection]}"
        )
    return 0


def symbol_from_path(path: str | Path) -> str:
    """Symbol of a day file: its filename prefix up to the first underscore.

    ``AAPL_2026-02-25_raw_mbp-10_us_hours.parquet`` -> ``AAPL``. The per-day
    builder names ``val_<SYM>_prepared.parquet`` and the memmaps this way, so
    every lookup of those files must too; the parent folder is not the symbol
    when day files are not stored in per-symbol folders (#1603).
    """
    return Path(path).name.split("_")[0]


def _rotate_pipeline_state(state: dict | None, symbol: str) -> dict | None:
    """Make ``symbol``'s saved scaler state the top level of ``state``.

    The per-symbol block is kept unchanged. When ``symbol`` has no saved
    state, ``state`` is returned as is.

    Args:
        state: Pipeline state as built by ``with_symbol_states``.
        symbol: Eval symbol of this run.

    Returns:
        The state a fresh build with ``symbol`` as eval symbol would return.
    """
    by_symbol = (state or {}).get(_SYMBOL_STATES) or {}
    sym_state = by_symbol.get(symbol)
    if not sym_state:
        return state
    return with_symbol_states(sym_state, by_symbol)


def _record_eval_symbol(config: Any, symbol: str) -> None:
    """Record the resolved eval symbol under this run's log_dir.

    Deliberately not memmap_dir: every pooled scenario shares that directory, so
    whichever process wrote last determined what all of them reported (#518).
    log_dir is per-scenario, so the train and evaluate invocations of one
    scenario agree and other scenarios cannot clobber it.
    """
    log_dir = getattr(getattr(config, "logging", None), "log_dir", None)
    if not log_dir:
        return
    try:
        out = Path(log_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / ".eval_symbol_used").write_text(symbol)
    except OSError:
        logger.debug("could not record eval symbol under log_dir={}", log_dir)


@dataclass
class PrepareDataConfig:
    """Parameters for prepare_data, decoupled from any specific config system."""

    # None only in per-day mode; the single-file split requires it (#1759).
    train_size: int | None
    validation_size: int | None = None
    test_size: int | None = None
    download_if_missing: bool = False
    exchange_names: list[str] | None = None
    symbols: list[str] | None = None
    timeframe: str = "1h"
    data_dir: str = "data"
    since: Any | None = None
    feature_config_path: str | None = None
    feature_cache_dir: str | None = ".cache/feature_transformation"
    filter_lob_levels: int | None = None
    max_rows_per_file: int | None = None
    filter_lob_keep_trades: bool = False
    # Rows _finalize_splits drops from the train split; the train episode
    # starts after them, so split-anchored features anchor there (#1863).
    warmup_rows: int = 0

    @classmethod
    def from_config(cls, cfg: Any) -> PrepareDataConfig:
        """Build from an OmegaConf node or DataConfig-like object (config.data)."""
        return cls(
            train_size=cfg.train_size,
            validation_size=getattr(cfg, "validation_size", None),
            test_size=getattr(cfg, "test_size", None),
            download_if_missing=getattr(cfg, "download_data", False),
            exchange_names=getattr(cfg, "exchange_names", None),
            symbols=getattr(cfg, "symbols", None),
            timeframe=getattr(cfg, "timeframe", "1h"),
            data_dir=getattr(cfg, "data_dir", "data"),
            since=getattr(cfg, "download_since", None),
            feature_config_path=getattr(cfg, "feature_config", None),
            feature_cache_dir=getattr(
                cfg, "feature_cache_dir", ".cache/feature_transformation"
            ),
            filter_lob_levels=getattr(cfg, "filter_lob_levels", None),
            max_rows_per_file=getattr(cfg, "max_rows_per_file", None),
            filter_lob_keep_trades=getattr(cfg, "filter_lob_keep_trades", False),
            warmup_rows=getattr(cfg, "warmup_rows", 0) or 0,
        )


def _drop_incomplete_rows(df: pd.DataFrame, label: str, logger: Any) -> pd.DataFrame:
    """``dropna()`` that reports how many rows went and which columns caused it.

    Dropped LOB rows leave gaps that diff/lag features read as consecutive
    events, so the count must be visible.
    """
    nan_counts = df.isna().sum()
    nan_counts = nan_counts[nan_counts > 0]
    cleaned = df.dropna()
    if nan_counts.empty:
        return cleaned
    logger.warning(
        "drop rows with NaN source={} before={} after={} dropped={} columns={}",
        label,
        len(df),
        len(cleaned),
        len(df) - len(cleaned),
        nan_counts.to_dict(),
    )
    return cleaned


def resolve_feature_pipeline(config: Any, logger: Any) -> Any:
    """Return a FeaturePipeline built from feature_groups or feature_config
    YAML, or None if neither is set.

    Pre-resolving here (rather than letting prepare_data build its own
    internal pipeline from feature_config_path) ensures the caller always
    holds a reference to the actual pipeline object that gets fit, so its
    scaler state can be captured via dump_pipeline_state() regardless of
    which of the two config paths is used (issue #429).
    """
    feature_groups = getattr(config.data, "feature_groups", None)
    if feature_groups:
        from trading_rl.features.groups import FeatureGroupResolver
        from trading_rl.features.pipeline import FeaturePipeline

        resolver = FeatureGroupResolver.from_yaml(feature_groups)
        group_names = resolver.list_groups()
        logger.info(
            "use feature groups n={} source={}", len(group_names), feature_groups
        )
        pipeline = FeaturePipeline(resolver.resolve(group_names))
        logger.info(
            "build feature pipeline n_features={} n_groups={}",
            len(pipeline.features),
            len(group_names),
        )
        return pipeline

    feature_config = getattr(config.data, "feature_config", None)
    if feature_config:
        from trading_rl.features.pipeline import FeaturePipeline

        logger.info("load feature pipeline path={}", feature_config)
        return FeaturePipeline.from_yaml(feature_config)

    return None


def _config_needs_feature_pipeline_state(config: Any, logger: Any) -> bool:
    """Whether this config's feature pipeline has normalization state that
    must be persisted/restored across a prepared-cache hit.

    Constructs the pipeline (cheap — YAML resolution only, no data) and
    checks for a scaler on any feature, mirroring dump_pipeline_state's own
    "does this pipeline have serialisable state" check.
    """
    pipeline = resolve_feature_pipeline(config, logger)
    return dump_pipeline_state(pipeline) is not None


def _apply_warmup_skip(
    train_df: pd.DataFrame,
    warmup_rows: int | None,
    logger: Any,
    label: str = "",
) -> pd.DataFrame:
    # null means "no warm-up", as in the cache and memmap code (#1511).
    warmup_rows = warmup_rows or 0
    if warmup_rows <= 0:
        return train_df
    # At least two rows must remain: a one-row split cannot be stepped (#1857).
    if warmup_rows > len(train_df) - MIN_SPLIT_ROWS:
        raise ValueError(
            f"warmup_rows ({warmup_rows}) must leave at least {MIN_SPLIT_ROWS} rows "
            f"of the training split ({len(train_df)} rows)"
            + (f" [{label}]" if label else "")
        )
    logger.info(
        "warmup skip n_rows={} train_size_before={}{}",
        warmup_rows,
        len(train_df),
        f" [{label}]" if label else "",
    )
    return train_df.iloc[warmup_rows:]


def _finalize_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Any,
    logger: Any,
    *,
    validate: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply post-processing transforms and, if *validate*, validation."""
    train_df, val_df, test_df = ensure_close_column_for_hft(
        train_df, val_df, test_df, config, logger
    )
    train_df, val_df, test_df = ensure_unique_index_for_hft_tradingenv(
        train_df, val_df, test_df, config, logger
    )
    warmup_rows = getattr(config.data, "warmup_rows", 0)
    train_df = _apply_warmup_skip(train_df, warmup_rows, logger)
    if validate:
        validate_prepared_data(train_df, val_df, test_df, config)
    return train_df, val_df, test_df


def _stamp_dataset_periods_per_year(
    *splits: pd.DataFrame | LazyDataFrame,
) -> int | None:
    """Store one annualization factor, inferred from all splits, on each split.

    Inferring it per split made it depend on the split length: a gapless 24/7
    split shorter than a day looked like one short trading session and got a
    smaller factor than the longer splits of the same series (#1861).

    A factor already stored on one of the splits is reused rather than inferred
    again: the per-day builder stamps the per-symbol val/test files it writes
    to disk and the frames it returns with one factor, and the stamp in
    ``_make_dataset`` must not replace it with one from the sliced frames (#1874).

    A ``LazyDataFrame`` split is read for its index only and stamped through
    ``set_attr``: touching ``.index`` or ``.attrs`` on the wrapper loads and pins
    the whole split, which a prepared-cache hit must not do (#1876).

    Returns:
        The stored factor, or None when it cannot be inferred.
    """
    # Local import: the evaluation package pulls in torch/torchrl.
    from trading_rl.evaluation.report import (
        DATASET_PERIODS_PER_YEAR_ATTR,
        infer_periods_per_year_from_index,
    )

    ppy: int | None = None
    for split in splits:
        attrs = (
            split.stored_attrs() if isinstance(split, LazyDataFrame) else split.attrs
        )
        stored = attrs.get(DATASET_PERIODS_PER_YEAR_ATTR)
        if isinstance(stored, (int, np.integer)) and stored > 0:
            ppy = int(stored)
            break
    if ppy is None:
        split_indexes = [
            s.read_index() if isinstance(s, LazyDataFrame) else s.index for s in splits
        ]
        indexes = [i for i in split_indexes if isinstance(i, pd.DatetimeIndex)]
        if not indexes:
            return None
        try:
            combined = (
                indexes[0].append(indexes[1:]) if len(indexes) > 1 else indexes[0]
            )
            ppy = infer_periods_per_year_from_index(combined)
        except (TypeError, ValueError):
            # Mixed time zones across splits: fall back to per-split inference.
            return None
        if ppy is None:
            return None
    for split in splits:
        if isinstance(split, LazyDataFrame):
            split.set_attr(DATASET_PERIODS_PER_YEAR_ATTR, int(ppy))
        else:
            split.attrs[DATASET_PERIODS_PER_YEAR_ATTR] = int(ppy)
    return int(ppy)


def _make_dataset(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Any,
    memmap_paths: list[MemmapPaths] | None = None,
    feature_pipeline_state: dict[str, dict[str, float]] | None = None,
) -> PreparedDataset:
    """Detect feature/price columns and construct a PreparedDataset."""
    _stamp_dataset_periods_per_year(train_df, val_df, test_df)
    feature_columns = [
        col for col in train_df.columns if str(col).startswith("feature_")
    ]
    configured_price_column = getattr(config.env, "price_column", None)
    price_column = (
        configured_price_column
        if isinstance(configured_price_column, str)
        and configured_price_column in train_df.columns
        else "close"
    )
    return PreparedDataset(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_columns=feature_columns,
        price_column=price_column,
        raw_columns=list(train_df.columns),
        memmap_train_paths=memmap_paths,
        feature_pipeline_state=feature_pipeline_state,
    )


def _build_single_symbol_splits(
    config: Any, logger: Any, *, validate: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict | None]:
    """Load and process one symbol through the full feature engineering pipeline."""
    from trading_rl.features import create_default_pipeline

    # Resolve the default pipeline here rather than inside prepare_data so its
    # train-fitted scaler state is dumped into the checkpoint; evaluate --input
    # needs it to rebuild the features the policy was trained on (#1626).
    pipeline = resolve_feature_pipeline(config, logger) or create_default_pipeline()
    prep_cfg = PrepareDataConfig.from_config(config.data)
    train_df, val_df, test_df = prepare_data(config.data.data_path, prep_cfg, pipeline)
    pipeline_state = dump_pipeline_state(pipeline)
    train_df, val_df, test_df = _finalize_splits(
        train_df, val_df, test_df, config, logger, validate=validate
    )
    return train_df, val_df, test_df, pipeline_state


@dataclass(frozen=True)
class _WorkerArgs:
    symbol: str
    train_indices: list[int]
    train_paths_sym: list[str]
    val_path: str | None
    val_index: int | None
    feature_config: str | None
    feature_configs: list[dict[str, Any]]
    mode: str
    backend: str
    filter_lob_levels: int | None
    max_rows_per_file: int | None
    warmup_rows: int
    memmap_dir_str: str | None
    tmp_dir_str: str
    worker_idx: int
    n_workers_total: int
    feature_cache_dir_str: str | None
    filter_lob_keep_trades: bool = False
    # Resolved from the config in the parent; the worker gets plain types only.
    price_columns: tuple[str, ...] = ("close",)


def _per_symbol_worker(
    args: _WorkerArgs,
) -> tuple[str, list[tuple[int, Any]], dict[str, str] | None, int | None]:
    """Process one symbol: fit pipeline, transform train files, transform val file.

    Runs in a subprocess — all imports are local and config is passed as plain types.

    Returns
    -------
    symbol : str
    train_results : list of (original_train_index, entry)
        With memmap_dir the entry keys are data_path, index_path, n_rows,
        columns, symbol; without it, train_parquet (the transformed day).
    val_entry : {val_str: path_str, test_str: path_str} | None
    val_index : int | None
    """
    symbol = args.symbol
    train_indices = args.train_indices
    train_paths_sym = args.train_paths_sym
    val_path = args.val_path
    val_index = args.val_index
    feature_config = args.feature_config
    mode = args.mode
    backend = args.backend
    filter_lob_levels = args.filter_lob_levels
    filter_lob_keep_trades = args.filter_lob_keep_trades
    max_rows_per_file = args.max_rows_per_file
    warmup_rows = args.warmup_rows or 0
    memmap_dir_str = args.memmap_dir_str
    tmp_dir_str = args.tmp_dir_str
    worker_idx = args.worker_idx
    n_workers_total = args.n_workers_total
    feature_cache_dir_str = args.feature_cache_dir_str

    import gc as _gc
    import hashlib as _hashlib
    from pathlib import Path as _Path

    import pandas as _pd

    from logger import get_logger as _get_logger

    _tag = f"worker {worker_idx}/{n_workers_total}"
    _logger = _get_logger(__name__)

    def _add_worker_tag(record: dict) -> None:
        record["message"] = f"{record['message']} [{_tag}]"

    _logger.configure(patcher=_add_worker_tag)

    from trading_rl.constants import EnvBackend, EnvMode
    from trading_rl.data.cache import (
        data_file_identity,
        lob_filter_signature,
        pipeline_anchors_to_splits,
        pipeline_formula_signature,
        pipeline_normalization_signature,
    )
    from trading_rl.data.hft import _deduplicate_hft_index_single
    from trading_rl.data.loading import load_trading_data
    from trading_rl.data_loading import save_symbol_memmap
    from trading_rl.features import FeaturePipeline
    from trading_rl.features.base import FeatureConfig, NormalizationMethod

    memmap_dir = _Path(memmap_dir_str) if memmap_dir_str else None
    tmp_dir = _Path(tmp_dir_str)

    from trading_rl.data.validation import DataValidator as _DataValidator

    def _check_prices(
        df: _pd.DataFrame, path: str, columns: tuple[str, ...] = args.price_columns
    ) -> None:
        # validate_prepared_data sees one sample day only, so every other day
        # would reach the env unchecked (#1957).
        empty = df.iloc[:0]
        try:
            _DataValidator().check_positive_prices(df, empty, empty, columns)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc

    def _load(path: str) -> _pd.DataFrame:
        df = load_trading_data(path)
        if max_rows_per_file is not None:
            df = df.iloc[:max_rows_per_file]
        df = _drop_incomplete_rows(df, path, _logger)
        if filter_lob_levels is not None:
            from trading_rl.data.lob_filters import filter_unchanged_lob

            df = filter_unchanged_lob(
                df, levels=filter_lob_levels, keep_trades=filter_lob_keep_trades
            )
        # Before the features, whose own price error does not name the file.
        _check_prices(df, path, ("close",))
        return df

    def _feat_cache_path(path: str, val_file: bool = False) -> _Path | None:
        if not feature_cache_dir_str:
            return None
        _cfg = _Path(feature_config) if feature_config else None
        cfg_sig = (
            _hashlib.md5(_cfg.read_bytes(), usedforsecurity=False).hexdigest()[:12]
            if (_cfg and _cfg.exists())
            else "default"
        )
        # Appended only when a formula was corrected, so existing keys hold.
        formulas = pipeline_formula_signature(pipeline.feature_configs)
        formula_sig = f"|{sorted(formulas.items())}" if formulas else ""
        # Normalizer changes (#1394) must invalidate these files too (#1597).
        norms = pipeline_normalization_signature(pipeline.feature_configs)
        formula_sig += f"|norm{sorted(norms.items())}" if norms else ""
        # Val files restart split-anchored features at the val/test cut (#1596).
        # The cut is always the file's midpoint, which the file and row filters
        # in the key already fix, so a marker is enough to drop older entries.
        anchors = pipeline_anchors_to_splits(pipeline, None)
        if val_file and anchors:
            formula_sig += "|episodes_mid"
        # Episodes start after the warm-up rows, where the trend is anchored
        # since #1879; keyed only when set, so caches without it keep their keys.
        if anchors and warmup_rows > 0:
            formula_sig += f"|warmup_anchor{warmup_rows}"
        key = _hashlib.md5(
            (
                # Full path, size and mtime: same-named day files of two
                # symbols must not share an entry (#1965).
                f"{data_file_identity(path)}"
                f"|{lob_filter_signature(filter_lob_levels, filter_lob_keep_trades)}"
                f"|maxrows{max_rows_per_file}|{cfg_sig}{formula_sig}"
            ).encode(),
            usedforsecurity=False,
        ).hexdigest()
        return _Path(feature_cache_dir_str) / key / "full.parquet"

    # ── 1. Fit pipeline ───────────────────────────────────────────────────────
    pipeline = FeaturePipeline([FeatureConfig(**cfg) for cfg in args.feature_configs])
    needs_full_concat = any(
        fc.normalize
        and (
            fc.normalization_method == NormalizationMethod.GLOBAL
            or (
                fc.normalization_method == NormalizationMethod.RUNNING
                and not fc.reset_on_session_break
            )
        )
        for fc in pipeline.feature_configs
    )
    _logger.info(
        "fit pipeline symbol={} n_days={} incremental={}",
        symbol,
        len(train_paths_sym),
        not needs_full_concat,
    )
    if needs_full_concat:
        raw_parts = [_load(p) for p in train_paths_sym]
        combined = _pd.concat(raw_parts)
        del raw_parts
        pipeline.fit(combined)
        del combined
        _gc.collect()
    else:
        for p in train_paths_sym:
            raw_df = _load(p)
            pipeline.fit(raw_df)
            del raw_df
            _gc.collect()

    # ── 2. Transform training files ───────────────────────────────────────────
    train_results: list[tuple[int, Any]] = []
    for orig_idx, train_path in zip(train_indices, train_paths_sym, strict=False):
        _logger.info("transform train path={}", train_path)
        _fcp = _feat_cache_path(train_path) if not needs_full_concat else None
        if _fcp is not None and _fcp.exists():
            _logger.info("feature cache hit path={}", train_path)
            train_df_i = _pd.read_parquet(_fcp)
        else:
            raw_df = _load(train_path)
            # The training episode starts after the warm-up rows dropped below;
            # anchor split-anchored features (trend) there, as prepare_data
            # does since #1863, so the episode's trend starts at 1.0 (#1879).
            if 0 < warmup_rows < len(raw_df):
                raw_df.attrs["episode_starts"] = [warmup_rows]
            feats = pipeline.transform(raw_df)
            train_df_i = _pd.concat([raw_df, feats], axis=1)
            del raw_df, feats
            if _fcp is not None:
                _fcp.parent.mkdir(parents=True, exist_ok=True)
                train_df_i.to_parquet(_fcp)

        if mode == EnvMode.HFT:
            train_df_i = _derive_close_hft_single(
                train_df_i, f"train_{orig_idx}", _logger
            )
        _check_prices(train_df_i, train_path)
        if mode == EnvMode.HFT and backend == EnvBackend.TRADINGENV:
            train_df_i = _deduplicate_hft_index_single(
                train_df_i, f"train_{orig_idx}", _logger
            )

        # Same rule as the single-file and pooled paths: a day shorter than the
        # warmup used to be kept whole, unconverged normaliser rows included.
        train_df_i = _apply_warmup_skip(
            train_df_i, warmup_rows, _logger, label=f"day file {train_path}"
        )

        memmap_entry = None
        if memmap_dir:
            # Always rewritten. Matching row count and column names does not mean
            # matching values: after a change of feature parameters the old file
            # passed that check, and training used stale features while val/test
            # got the new ones. The features are computed by now either way.
            mp = save_symbol_memmap(
                train_df_i, memmap_dir, str(orig_idx), symbol=symbol
            )
            memmap_entry = {
                "data_path": str(mp.data_path),
                "index_path": str(mp.index_path),
                "n_rows": mp.n_rows,
                "columns": mp.columns,
                "symbol": mp.symbol,
                "format_version": mp.format_version,
            }
        else:
            # Without memmaps the parent trains on this frame directly, so it
            # must get the transformed training day back.
            train_p = tmp_dir / f"{orig_idx}_train.parquet"
            train_df_i.to_parquet(train_p)
            memmap_entry = {"train_parquet": str(train_p)}
        train_results.append((orig_idx, memmap_entry))
        del train_df_i
        _gc.collect()

    # ── 3. Transform val file ─────────────────────────────────────────────────
    val_entry: dict[str, str] | None = None
    if val_path is not None and val_index is not None:
        _logger.info("transform val path={} symbol={}", val_path, symbol)
        _fcp_val = (
            _feat_cache_path(val_path, val_file=True) if not needs_full_concat else None
        )
        if _fcp_val is not None and _fcp_val.exists():
            _logger.info("feature cache hit val path={}", val_path)
            val_df_j = _pd.read_parquet(_fcp_val)
        else:
            raw_val = _load(val_path)
            # The file is cut at its midpoint into val and test below (the HFT
            # steps keep the row count), so the test half starts an episode:
            # anchor split-anchored features (trend) there too, as prepare_data
            # does for single-file splits (#1596).
            # The val half also loses its warm-up rows below, so its episode
            # starts at warmup_rows (#1879).
            val_mid = len(raw_val) // 2
            raw_val.attrs["episode_starts"] = [
                *([warmup_rows] if 0 < warmup_rows < val_mid else []),
                val_mid,
            ]
            val_feats = pipeline.transform(raw_val)
            val_df_j = _pd.concat([raw_val, val_feats], axis=1)
            del raw_val, val_feats
            if _fcp_val is not None:
                _fcp_val.parent.mkdir(parents=True, exist_ok=True)
                val_df_j.to_parquet(_fcp_val)

        if mode == EnvMode.HFT:
            val_df_j = _derive_close_hft_single(val_df_j, f"val_{val_index}", _logger)
        _check_prices(val_df_j, val_path)
        if mode == EnvMode.HFT and backend == EnvBackend.TRADINGENV:
            val_df_j = _deduplicate_hft_index_single(
                val_df_j, f"val_{val_index}", _logger
            )

        mid = len(val_df_j) // 2
        val_p = tmp_dir / f"{val_index}_val.parquet"
        test_p = tmp_dir / f"{val_index}_test.parquet"
        # The val file starts a cold session like every training day, so drop
        # the same unconverged warm-up rows. The cut at mid stays where it is so
        # the test boundary does not move; the test half continues the session.
        val_half = _apply_warmup_skip(
            val_df_j.iloc[:mid], warmup_rows, _logger, label=f"val file {val_path}"
        )
        val_half.to_parquet(val_p)
        val_df_j.iloc[mid:].to_parquet(test_p)
        val_entry = {"val": str(val_p), "test": str(test_p)}
        del val_df_j
        _gc.collect()

    from trading_rl.data.loading import dump_pipeline_state as _dump_pipeline_state

    pipeline_state = _dump_pipeline_state(pipeline)
    return symbol, train_results, val_entry, val_index, pipeline_state


def _train_sample_from_memmap(mp: MemmapPaths, tz: Any = None) -> pd.DataFrame:
    """Read one memmapped training file back as a DataFrame (train-eval sample).

    Parameters
    ----------
    mp
        Memmap file paths.
    tz
        Time zone of the val/test frames. The memmap keeps UTC nanoseconds
        without a zone, so a tz-aware val index would otherwise not compare with
        the train index in the temporal-ordering check (#1509).
    """
    data = np.load(mp.data_path, mmap_mode="r")
    idx_ns = np.load(mp.index_path, allow_pickle=True)
    # Index is stored as int64 nanosecond timestamps, or as a row counter for
    # data without timestamps. A counter read as nanoseconds gives 1 ns steps
    # and an absurd annualization factor (#1961), so it becomes a RangeIndex.
    index = memmap_window_index(idx_ns.astype("int64"))
    if tz is not None and isinstance(index, pd.DatetimeIndex):
        index = index.tz_localize("UTC").tz_convert(tz)
    return pd.DataFrame(data, index=index, columns=mp.columns)


def _symbol_periods_per_year(
    memmap_paths: list[MemmapPaths],
    symbol: str,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> int | None:
    """Annualization factor of one symbol, as a fresh per-day build infers it.

    Mirrors the eval-symbol path of ``_build_per_day_splits``: the training
    sample is the symbol's first memmap (or none if it has no memmap), read in
    the val frame's time zone, combined with the val/test halves. Only the
    memmap index is read, not its data. ``val_df``/``test_df`` are not changed.

    Returns:
        The inferred factor, or None when it cannot be inferred.
    """
    mp = next((m for m in memmap_paths if m.symbol == symbol), None)
    frames: list[pd.DataFrame] = []
    if mp is not None:
        idx_ns = np.load(mp.index_path, allow_pickle=True)
        index = memmap_window_index(idx_ns.astype("int64"))
        tz = getattr(val_df.index, "tz", None)
        if tz is not None and isinstance(index, pd.DatetimeIndex):
            index = index.tz_localize("UTC").tz_convert(tz)
        frames.append(pd.DataFrame(index=index))
    # Index-only copies: the stamp writes attrs on what it is given.
    frames += [pd.DataFrame(index=val_df.index), pd.DataFrame(index=test_df.index)]
    return _stamp_dataset_periods_per_year(*frames)


def _parquet_index_tz(path: Path) -> Any:
    """Time zone of a parquet file's DatetimeIndex (None if naive or other)."""
    index = pd.read_parquet(path, columns=[]).index
    return index.tz if isinstance(index, pd.DatetimeIndex) else None


def _resolve_n_workers(configured: int | None, n_symbols: int) -> int:
    """Worker count for per-day feature engineering.

    0 means auto, and so does null (#1601): ``None <= 0`` raised a TypeError,
    the failure #1511 fixed for ``warmup_rows: null``.
    """
    configured = configured or 0
    if configured <= 0:
        return min(n_symbols, os.cpu_count() or 1)
    return min(configured, n_symbols)


def _check_memmaps_precede_val(
    memmap_paths: list[MemmapPaths],
    val_paths: list[str],
    val_tmp: list[dict[str, Path]],
) -> None:
    """Raise unless every training memmap ends before its symbol's val file starts.

    ``validate_prepared_data`` sees only the eval symbol's first training day in
    memmap mode, so a later training day overlapping val/test passed (#1602).
    Index values are compared as UTC nanoseconds, as the memmaps store them.

    Parameters
    ----------
    memmap_paths
        Training memmaps, one per training day file.
    val_paths
        Configured val files, one per symbol.
    val_tmp
        Transformed val/test halves, in ``val_paths`` order.
    """
    val_start: dict[str, tuple[int, str]] = {}
    for vpath, halves in zip(val_paths, val_tmp, strict=True):
        index = pd.read_parquet(halves["val"], columns=[]).index
        if len(index) and isinstance(index, pd.DatetimeIndex):
            val_start[symbol_from_path(vpath)] = (index[0].value, vpath)
    for mp in memmap_paths:
        if mp.symbol not in val_start or mp.n_rows == 0:
            continue
        last_ns = int(np.load(mp.index_path, allow_pickle=True)[-1])
        start_ns, vpath = val_start[mp.symbol]
        if last_ns >= start_ns:
            raise ValueError(
                f"Training memmap {mp.data_path} of symbol {mp.symbol!r} ends at "
                f"{pd.Timestamp(last_ns)} (UTC), not before its val file {vpath} "
                f"starts at {pd.Timestamp(start_ns)} (UTC): training would overlap "
                "the val/test rows."
            )


def _build_per_day_splits(
    config: Any,
    logger: Any,
    train_paths: list[str],
    val_paths: list[str],
    memmap_dir: Path | None,
    symbol_index: int = 0,
    progress_callback: Callable[[str], None] | None = None,
    prepared_dir: Path | None = None,
    *,
    validate: bool = True,
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, list[MemmapPaths] | None, dict | None
]:
    """Process per-(symbol, day) training files with separate validation files.

    Training files are used in full (no internal split).  One feature pipeline
    is fit per symbol from all of that symbol's training days combined, which
    gives more stable normalisation statistics than fitting on a single day.

    Validation files are transformed with their symbol's fitted pipeline then
    split 50/50 into val and test halves.

    Symbol identity is derived from the filename prefix up to the first
    underscore, e.g. ``AAPL_2026-02-25_raw_mbp-10_us_hours.parquet`` → ``AAPL``.
    Training and validation paths must be ordered alphabetically by symbol so
    that each val file maps to the matching symbol group.
    """
    from collections import defaultdict

    from trading_rl.features import create_default_pipeline

    # Groups take precedence, as in resolve_feature_pipeline; the path also keys
    # the per-file feature cache.
    feature_config = getattr(config.data, "feature_groups", None) or getattr(
        config.data, "feature_config", None
    )
    resolved_pipeline = (
        resolve_feature_pipeline(config, logger) or create_default_pipeline()
    )
    feature_configs = [asdict(fc) for fc in resolved_pipeline.feature_configs]
    mode = getattr(config.env, "mode", EnvMode.MFT)
    backend = str(getattr(config.env, "backend", "")).lower().strip()
    filter_lob_levels = getattr(config.data, "filter_lob_levels", None)
    filter_lob_keep_trades = getattr(config.data, "filter_lob_keep_trades", False)
    max_rows_per_file = getattr(config.data, "max_rows_per_file", None)
    # prepare_data rejects this too; without the check iloc[:-N] silently drops
    # the last N rows of every day file (#1513).
    if max_rows_per_file is not None and max_rows_per_file <= 0:
        raise ValueError("max_rows_per_file must be greater than zero")
    warmup_rows = getattr(config.data, "warmup_rows", 0)
    feature_cache_dir = getattr(config.data, "feature_cache_dir", None)

    def _symbol_of(path: str, known_symbols: set[str] | None = None) -> str:
        name = Path(path).name
        sym = symbol_from_path(path)
        if not sym or sym[0].isdigit():
            raise ValueError(
                f"Cannot extract symbol from '{name}': expected SYMBOL_YYYY-MM-DD_*.parquet "
                f"but first '_'-delimited token is '{sym}'. "
                "Rename the file so it starts with the ticker symbol."
            )
        if known_symbols is not None and sym not in known_symbols:
            raise ValueError(
                f"Extracted symbol '{sym}' from '{name}' is not in the expected symbol list "
                f"{sorted(known_symbols)}. "
                "Check filename convention: expected SYMBOL_YYYY-MM-DD_*.parquet"
            )
        return sym

    # Build known symbols from config for validation.
    # When data_paths are provided, symbols are extracted from filenames and
    # the legacy config.data.symbols field (default: ["BTC/USDT"]) is irrelevant.
    config_symbols = getattr(getattr(config, "data", None), "symbols", None)
    has_data_paths = bool(getattr(getattr(config, "data", None), "data_paths", None))
    known_symbols = (
        set(config_symbols) if (config_symbols and not has_data_paths) else None
    )

    # Group training paths by symbol, preserving original indices
    symbol_train_paths: dict[str, list[str]] = defaultdict(list)
    symbol_train_indices: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(train_paths):
        sym = _symbol_of(p, known_symbols)
        symbol_train_paths[sym].append(p)
        symbol_train_indices[sym].append(i)

    # Map val paths to their symbol and original index
    symbol_val_path: dict[str, tuple[str, int]] = {}
    for j, vp in enumerate(val_paths):
        sym = _symbol_of(vp, known_symbols)
        if sym in symbol_val_path:
            raise ValueError(
                f"data.val_data_paths has more than one file for symbol {sym!r}: "
                f"{symbol_val_path[sym][0]!r} and {vp!r}. Per-day mode takes one "
                "validation file per symbol."
            )
        symbol_val_path[sym] = (vp, j)

    # The checks on the train sample see one training day only, so a val file
    # also listed as a training day would be trained on unnoticed (#1602).
    overlap = {Path(p).resolve() for p in train_paths} & {
        Path(p).resolve() for p in val_paths
    }
    if overlap:
        raise ValueError(
            "data.data_paths and data.val_data_paths share files; the agent would "
            f"train on its val/test rows: {sorted(str(p) for p in overlap)}"
        )

    # Validate all val symbols have a fitted pipeline available
    all_symbols = sorted(symbol_train_paths.keys())
    for sym in [_symbol_of(vp, known_symbols) for vp in val_paths]:
        if sym not in symbol_train_paths:
            raise ValueError(
                f"No training paths for symbol '{sym}' (needed to fit pipeline for val). "
                f"Known symbols: {all_symbols}"
            )

    tmp_dir = Path(tempfile.mkdtemp(prefix="per_day_splits_"))
    if memmap_dir:
        memmap_dir.mkdir(parents=True, exist_ok=True)

    n_workers = _resolve_n_workers(
        getattr(getattr(config, "data", None), "n_workers", 0), len(all_symbols)
    )
    logger.info(
        "per-day mode: processing {} symbols with {} workers",
        len(all_symbols),
        n_workers,
    )

    worker_args = []
    for worker_idx, sym in enumerate(all_symbols, start=1):
        val_p, val_j = symbol_val_path.get(sym, (None, None))
        worker_args.append(
            _WorkerArgs(
                symbol=sym,
                train_indices=symbol_train_indices[sym],
                train_paths_sym=symbol_train_paths[sym],
                val_path=val_p,
                val_index=val_j,
                feature_config=feature_config,
                feature_configs=feature_configs,
                mode=mode,
                backend=backend,
                filter_lob_levels=filter_lob_levels,
                filter_lob_keep_trades=filter_lob_keep_trades,
                max_rows_per_file=max_rows_per_file,
                warmup_rows=warmup_rows,
                memmap_dir_str=str(memmap_dir) if memmap_dir else None,
                tmp_dir_str=str(tmp_dir),
                worker_idx=worker_idx,
                n_workers_total=n_workers,
                feature_cache_dir_str=str(feature_cache_dir)
                if feature_cache_dir
                else None,
                price_columns=tuple(price_columns(config)),
            )
        )

    # The eval symbol is the one at symbol_index (capped to available val_paths).
    target_val_idx = min(symbol_index, len(val_paths) - 1)

    # Collect results keyed by original index so ordering is preserved
    train_memmap_by_idx: dict[int, Any] = {}
    val_entries_by_idx: dict[int, dict[str, str]] = {}
    pipeline_states_by_val_idx: dict[int, dict | None] = {}
    pipeline_states_by_symbol: dict[str, dict | None] = {}

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_worker_log_init,
    ) as executor:
        futures = {
            executor.submit(_per_symbol_worker, args): args.symbol
            for args in worker_args
        }
        for future in as_completed(futures):
            sym = futures[future]
            try:
                _sym, train_results, val_entry, val_idx, worker_pipeline_state = (
                    future.result()
                )
            except Exception as exc:
                raise RuntimeError(f"Worker for symbol '{sym}' failed: {exc}") from exc
            for orig_idx, memmap_entry in train_results:
                train_memmap_by_idx[orig_idx] = memmap_entry
            if val_entry is not None and val_idx is not None:
                val_entries_by_idx[val_idx] = val_entry
                pipeline_states_by_val_idx[val_idx] = worker_pipeline_state
            pipeline_states_by_symbol[sym] = worker_pipeline_state
            if progress_callback:
                progress_callback(f"done {sym}")

    # Reconstruct ordered memmap list
    collected_memmap_paths: list[MemmapPaths] = []
    if memmap_dir:
        for i in range(len(train_paths)):
            entry = train_memmap_by_idx.get(i)
            if entry is None:
                raise RuntimeError(f"Missing memmap result for train_paths[{i}]")
            collected_memmap_paths.append(
                MemmapPaths(
                    data_path=Path(entry["data_path"]),
                    index_path=Path(entry["index_path"]),
                    n_rows=entry["n_rows"],
                    columns=entry["columns"],
                    symbol=entry.get("symbol", ""),
                    format_version=entry.get("format_version", 1),
                )
            )

    # Reconstruct ordered val_tmp list
    val_tmp: list[dict[str, Path]] = []
    for j in range(len(val_paths)):
        entry = val_entries_by_idx.get(j)
        if entry is None:
            raise RuntimeError(f"Missing val result for val_paths[{j}]")
        val_tmp.append({"val": Path(entry["val"]), "test": Path(entry["test"])})

    if memmap_dir:
        _check_memmaps_precede_val(collected_memmap_paths, val_paths, val_tmp)

    # first_train_df: with memmaps it is a train-eval sample read back from the
    # eval symbol's memmap; without them it is the frame the env trains on, so
    # it is every transformed training day (one symbol in that mode).
    first_train_df: pd.DataFrame | None = None
    if memmap_dir and collected_memmap_paths:
        # The sample must come from the symbol val/test are taken from, or the
        # train-split evaluation reports a different instrument.
        eval_symbol = _symbol_of(val_paths[target_val_idx], known_symbols)
        mp0 = next(
            (mp for mp in collected_memmap_paths if mp.symbol == eval_symbol),
            collected_memmap_paths[0],
        )
        # Rebuilt below, once val/test are loaded and their time zone is known.
        first_train_df = None
    elif not memmap_dir:
        first_train_df = pd.concat(
            [
                pd.read_parquet(train_memmap_by_idx[i]["train_parquet"])
                for i in range(len(train_paths))
            ]
        )

    if memmap_dir:
        _si = min(symbol_index, len(val_tmp) - 1)
        val_df = pd.read_parquet(val_tmp[_si]["val"])
        test_df = pd.read_parquet(val_tmp[_si]["test"])
        logger.info(
            "streaming mode (per-day): representative sample symbol_index={} val={} test={}",
            _si,
            len(val_df),
            len(test_df),
        )
    else:
        val_df = pd.concat([pd.read_parquet(p["val"]) for p in val_tmp])
        test_df = pd.concat([pd.read_parquet(p["test"]) for p in val_tmp])

    if memmap_dir and collected_memmap_paths:
        first_train_df = _train_sample_from_memmap(
            mp0, tz=getattr(val_df.index, "tz", None)
        )

    # The eval symbol's factor, inferred from its training sample and val/test
    # halves together, stored on the returned frames and on its per-symbol
    # files below (the other symbols get their own): evaluate --per-symbol reads those files from disk, and
    # inferring from a half-day file alone annualized 24/7 hourly data with
    # 3024 instead of 8760 (#1874). attrs round-trip through parquet.
    frames_for_ppy = [f for f in (first_train_df, val_df, test_df) if f is not None]
    dataset_ppy = _stamp_dataset_periods_per_year(*frames_for_ppy)

    # Before cleaning up tmp_dir, persist per-symbol val/test for rotation support
    if prepared_dir is not None and memmap_dir and val_tmp:
        from trading_rl.evaluation.report import DATASET_PERIODS_PER_YEAR_ATTR

        prepared_dir.mkdir(parents=True, exist_ok=True)
        for j, vpath in enumerate(val_paths):
            sym = _symbol_of(vpath, known_symbols)
            sym_val = pd.read_parquet(val_tmp[j]["val"])
            sym_test = pd.read_parquet(val_tmp[j]["test"])
            if mode == EnvMode.HFT and backend == EnvBackend.TRADINGENV:
                sym_val = _deduplicate_hft_index_single(sym_val, f"val_{sym}", logger)
                sym_test = _deduplicate_hft_index_single(
                    sym_test, f"test_{sym}", logger
                )
            # Each symbol's files carry the factor inferred from that symbol's
            # own frames, as a fresh build with it as eval symbol computes. A
            # rotated cache hit reuses the stored factor, so stamping the
            # building run's eval-symbol factor on every symbol made the
            # numbers depend on which seed built the cache (#1946).
            sym_ppy = (
                dataset_ppy
                if j == target_val_idx
                else _symbol_periods_per_year(
                    collected_memmap_paths, sym, sym_val, sym_test
                )
            )
            if sym_ppy is not None:
                sym_val.attrs[DATASET_PERIODS_PER_YEAR_ATTR] = sym_ppy
                sym_test.attrs[DATASET_PERIODS_PER_YEAR_ATTR] = sym_ppy
            sym_val.to_parquet(prepared_dir / f"val_{sym}_prepared.parquet")
            sym_test.to_parquet(prepared_dir / f"test_{sym}_prepared.parquet")
            logger.info(
                "save per-symbol val/test sym={} n_val={} n_test={}",
                sym,
                len(sym_val),
                len(sym_test),
            )

    shutil.rmtree(tmp_dir, ignore_errors=True)

    if mode == EnvMode.HFT and backend == EnvBackend.TRADINGENV:
        val_df = _deduplicate_hft_index_single(val_df, "val_concat", logger)
        test_df = _deduplicate_hft_index_single(test_df, "test_concat", logger)

    train_size_cfg = getattr(config.data, "train_size", None)
    validation_size = getattr(config.data, "validation_size", None)
    test_size_cfg = getattr(config.data, "test_size", None)
    if train_size_cfg is not None and first_train_df is not None:
        first_train_df = first_train_df.iloc[:train_size_cfg]
    if validation_size is not None:
        val_df = val_df.iloc[:validation_size]
    if test_size_cfg is not None:
        test_df = test_df.iloc[:test_size_cfg]

    logger.info(
        "per-day splits: n_train_memmaps={} train_sample={} val={} test={}",
        len(collected_memmap_paths),
        len(first_train_df) if first_train_df is not None else 0,
        len(val_df),
        len(test_df),
    )
    if validate:
        validate_prepared_data(first_train_df, val_df, test_df, config)

    eval_pipeline_state = with_symbol_states(
        pipeline_states_by_val_idx.get(target_val_idx), pipeline_states_by_symbol
    )
    return (
        first_train_df,
        val_df,
        test_df,
        collected_memmap_paths or None,
        eval_pipeline_state,
    )


def _build_pooled_splits(
    config: Any,
    logger: Any,
    data_paths: list[str],
    memmap_dir: Path | None,
    symbol_index: int = 0,
    progress_callback: Callable[[str], None] | None = None,
    prepared_dir: Path | None = None,
    *,
    validate: bool = True,
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, list[MemmapPaths] | None, dict | None
]:
    """Process each symbol independently then concatenate from disk.

    When ``config.data.val_data_paths`` is set the function delegates to
    :func:`_build_per_day_splits`, which treats each training file as a
    complete training unit (no internal train/val split) and sources
    validation data from the separate val files.

    Each symbol is feature-engineered, written to a temp parquet, and freed
    before the next symbol loads.  This keeps peak memory to ~1 symbol at a
    time during feature engineering rather than accumulating all symbols.

    Resumability is provided by the per-symbol feature cache in
    prepare_data(): symbols that were fully processed before an interruption
    return immediately from cache on the next run.
    """
    val_data_paths = getattr(config.data, "val_data_paths", None)
    if val_data_paths:
        return _build_per_day_splits(
            config,
            logger,
            data_paths,
            list(val_data_paths),
            memmap_dir,
            symbol_index,
            progress_callback,
            prepared_dir,
            validate=validate,
        )

    from trading_rl.features import create_default_pipeline

    # Without a feature file prepare_data built a private default pipeline,
    # so its train statistics were never saved with the dataset (#1959).
    pipeline = resolve_feature_pipeline(config, logger) or create_default_pipeline()
    prep_cfg = PrepareDataConfig.from_config(config.data)

    logger.info("pooled training n_symbols={}", len(data_paths))
    tmp_dir = Path(tempfile.mkdtemp(prefix="pooled_splits_"))
    tmp_paths: list[dict[str, Path]] = []
    collected_memmap_paths: list[MemmapPaths] = []
    target_si = min(symbol_index, len(data_paths) - 1)
    eval_pipeline_state: dict | None = None
    pipeline_states_by_symbol: dict[str, dict | None] = {}

    for i, data_path in enumerate(data_paths):
        logger.info(
            "process symbol idx={}/{} path={}", i + 1, len(data_paths), data_path
        )
        # Reset scaler state so each symbol is normalised independently.
        # Without this, RunningMeanStd accumulates statistics across symbols,
        # making symbol N's normalization order-dependent on symbols 1..N-1.
        if pipeline is not None:
            pipeline.reset(symbol_id=str(data_path))
        train_i, val_i, test_i = prepare_data(data_path, prep_cfg, pipeline)
        symbol_state = dump_pipeline_state(pipeline)
        pipeline_states_by_symbol[Path(data_path).stem.split("_")[0]] = symbol_state
        if i == target_si:
            eval_pipeline_state = symbol_state
        # Apply close-column derivation per-symbol so each memmap is self-contained.
        train_i, val_i, test_i = ensure_close_column_for_hft(
            train_i, val_i, test_i, config, logger
        )
        # Deduplicate timestamps before saving to memmap so the streaming env
        # never receives a window with duplicate indices.
        train_i, val_i, test_i = ensure_unique_index_for_hft_tradingenv(
            train_i, val_i, test_i, config, logger
        )
        warmup_rows = getattr(config.data, "warmup_rows", 0)
        train_i = _apply_warmup_skip(
            train_i, warmup_rows, logger, label=Path(data_path).name
        )

        sym_name = Path(data_path).stem.split("_")[0]
        if memmap_dir:
            # Always rewritten, as in per-day mode: an existing file can match in
            # shape and features yet come from another source file or row filter.
            collected_memmap_paths.append(
                save_symbol_memmap(train_i, memmap_dir, prefix=str(i), symbol=sym_name)
            )

        sym: dict[str, Path] = {}
        for split, df in [("train", train_i), ("val", val_i), ("test", test_i)]:
            p = tmp_dir / f"{i}_{split}.parquet"
            df.to_parquet(p)
            logger.trace(
                "tmp parquet write symbol={} split={} n_rows={} path={}",
                i,
                split,
                len(df),
                p,
            )
            sym[split] = p
        tmp_paths.append(sym)
        del train_i, val_i, test_i
        gc.collect()

    # When streaming via memmap the training env never reads train_df, so
    # avoid loading all symbols — use the first symbol as a representative
    # sample for validation, logging, and train-split evaluation.
    # val/test follow the same convention: a single-symbol slice keeps the
    # price series contiguous and prevents spurious cross-symbol returns that
    # corrupt the NLV/portfolio calculation in periodic evaluation.
    if memmap_dir:
        _si = min(symbol_index, len(tmp_paths) - 1)
        train_df = pd.read_parquet(tmp_paths[_si]["train"])
        val_df = pd.read_parquet(tmp_paths[_si]["val"])
        test_df = pd.read_parquet(tmp_paths[_si]["test"])
        logger.info(
            "streaming mode: representative sample symbol_index={} of {}"
            " train={} val={} test={}",
            _si,
            len(tmp_paths),
            len(train_df),
            len(val_df),
            len(test_df),
        )
    else:
        train_df = pd.concat([pd.read_parquet(p["train"]) for p in tmp_paths])
        val_df = pd.concat([pd.read_parquet(p["val"]) for p in tmp_paths])
        test_df = pd.concat([pd.read_parquet(p["test"]) for p in tmp_paths])
    shutil.rmtree(tmp_dir, ignore_errors=True)

    logger.info(
        "pooled splits train={} val={} test={}",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    # ensure_unique_index was applied per-symbol above; re-run on concat to fix
    # cross-symbol timestamp collisions in val/test (train is first-symbol only
    # in streaming mode so also benefits from a re-check).
    train_df, val_df, test_df = ensure_unique_index_for_hft_tradingenv(
        train_df, val_df, test_df, config, logger
    )
    if validate:
        validate_prepared_data(train_df, val_df, test_df, config)

    return (
        train_df,
        val_df,
        test_df,
        collected_memmap_paths or None,
        with_symbol_states(eval_pipeline_state, pipeline_states_by_symbol),
    )


def build_prepared_dataset(
    config: Any,
    logger: Any,
    progress_callback: Callable[[str], None] | None = None,
    *,
    validate: bool = True,
) -> PreparedDataset:
    """Build a prepared dataset bundle for RL training and evaluation.

    Args:
        config: Experiment configuration.
        logger: Logger for progress messages.
        progress_callback: Optional callback receiving progress messages.
        validate: Run ``validate_prepared_data`` on the built splits. ``data
            check`` passes False so its own flag-configured ``DataValidator``
            decides which checks run (#1932). An unvalidated build is not
            written to the prepared cache, whose hits skip validation.

    Returns:
        The prepared dataset bundle.
    """
    lazy_load = getattr(config.data, "lazy_load", False)
    prepared_dir = (
        Path(d) if (d := getattr(config.data, "prepared_data_dir", None)) else None
    )
    memmap_dir = Path(d) if (d := getattr(config.data, "memmap_dir", None)) else None
    if getattr(config.data, "val_data_paths", None) and not getattr(
        config.data, "data_paths", None
    ):
        # Only data_paths reaches the per-day builder; the single-file path
        # would ignore the val files and carve val/test out of data_path (#1599).
        raise ValueError(
            "data.val_data_paths requires data.data_paths (per-day mode); "
            "list the training day files in data.data_paths"
        )

    # Checked before the cache fast path: the cache signature does not record
    # memmap_dir, so a cache hit without memmaps would train on the cached
    # train sample, which a memmap build fills with one day only (#1758).
    data_paths = getattr(config.data, "data_paths", None)
    if data_paths:
        # A repeated day gets its own memmap and is fitted twice, so the
        # streaming env would sample it twice as often, without any warning
        # (#1760).
        seen: set[Path] = set()
        repeated = []
        for p in data_paths:
            resolved = Path(p).resolve()
            if resolved in seen:
                repeated.append(str(p))
            seen.add(resolved)
        if repeated:
            raise ValueError(
                "data.data_paths lists the same file more than once: "
                f"{sorted(set(repeated))}"
            )
    if data_paths and len(data_paths) > 1 and not memmap_dir:
        raise ValueError(
            f"Multi-symbol pooled training requires data.memmap_dir to be set. "
            f"Got {len(data_paths)} symbols in data.data_paths but memmap_dir is not configured. "
            "Use the pooled_streaming scenario configs (e.g. pooled/td3_hft_lob_state_space_pooled_streaming) "
            "which set memmap_dir and use StreamingTradingEnvXY for correct per-symbol episode resets."
        )

    # Fast path: skip feature engineering only when prepared and memmap caches
    # match the current split sizes, data sources, and feature config.
    cache_ready = (
        lazy_load
        and prepared_dir
        and _prepared_cache_compatible(config, prepared_dir, memmap_dir, logger)
    )
    cached_pipeline_state: dict | None = None
    if cache_ready:
        cached_pipeline_state = _load_prepared_pipeline_state(prepared_dir, logger)
        if cached_pipeline_state is None and _config_needs_feature_pipeline_state(
            config, logger
        ):
            # A cache built before pipeline-state persistence was added (or by
            # a run whose feature config has since started using normalized
            # features) has no scaler statistics to restore. Silently
            # proceeding here would reproduce the checkpoint/evaluation
            # normalization-loss bug this cache-hit path had. Rebuild instead.
            logger.info(
                "prepared cache at {} has no pipeline state but the configured "
                "feature pipeline requires normalization state; rebuilding",
                prepared_dir,
            )
            cache_ready = False
    if cache_ready:
        logger.info("load prepared splits cache_dir={}", prepared_dir)
        lazy_splits = load_prepared_splits(prepared_dir)
        memmap_paths = (
            load_memmap_paths(memmap_dir, *memmap_limits(config.data))
            if memmap_dir and memmap_dir.exists()
            else None
        )

        # Re-apply size slicing: a larger cache must not leak extra rows.
        train_df = lazy_splits["train"]
        val_df = lazy_splits["val"]
        test_df = lazy_splits["test"]
        train_size_cfg = getattr(config.data, "train_size", None)
        validation_size = getattr(config.data, "validation_size", None)
        test_size_cfg = getattr(config.data, "test_size", None)
        if train_size_cfg is not None:
            train_df = train_df.iloc[:train_size_cfg]
        if validation_size is not None:
            val_df = val_df.iloc[:validation_size]
        if test_size_cfg is not None:
            test_df = test_df.iloc[:test_size_cfg]

        # Rotation support on cache hit: swap val/test for the correct symbol.
        _val_paths_cfg = getattr(config.data, "val_data_paths", None)
        _strategy = getattr(
            config.data, "eval_symbol_selection", EvalSymbolSelection.FIRST
        )
        # Also for "first": the shared cache holds whichever symbol was selected by
        # the run that built it.
        if _val_paths_cfg and memmap_dir and prepared_dir:
            _syms = [symbol_from_path(p) for p in _val_paths_cfg]
            _per_sym_val = [prepared_dir / f"val_{s}_prepared.parquet" for s in _syms]
            if not all(p.exists() for p in _per_sym_val):
                # The cached bare val/test belong to whichever symbol built the
                # cache, so the eval symbol would silently not follow the config.
                logger.warning(
                    "cache-hit: per-symbol val files missing in {}; serving the "
                    "cached val/test, which may be another symbol",
                    prepared_dir,
                )
            else:
                _idx = _resolve_symbol_index(
                    _strategy,
                    len(_val_paths_cfg),
                    seed=getattr(config, "seed", None),
                )
                _sym = _syms[_idx]
                _val_ldf = LazyDataFrame(prepared_dir / f"val_{_sym}_prepared.parquet")
                _test_ldf = LazyDataFrame(
                    prepared_dir / f"test_{_sym}_prepared.parquet"
                )
                val_df = (
                    _val_ldf.iloc[:validation_size]
                    if validation_size is not None
                    else _val_ldf
                )
                test_df = (
                    _test_ldf.iloc[:test_size_cfg]
                    if test_size_cfg is not None
                    else _test_ldf
                )
                # The cached train sample belongs to whichever symbol built the
                # cache; the train-eval split must come from the same symbol as
                # val/test, as in _build_per_day_splits (#996).
                _mp_sym = next(
                    (mp for mp in (memmap_paths or []) if mp.symbol == _sym), None
                )
                if _mp_sym is not None:
                    train_df = _train_sample_from_memmap(
                        _mp_sym,
                        tz=_parquet_index_tz(
                            prepared_dir / f"val_{_sym}_prepared.parquet"
                        ),
                    )
                    if train_size_cfg is not None:
                        train_df = train_df.iloc[:train_size_cfg]
                else:
                    logger.warning(
                        "cache-hit: no memmap for eval symbol {}; keeping cached "
                        "train sample (may be another symbol)",
                        _sym,
                    )
                # The cached top-level scaler state belongs to the symbol that
                # built the cache. A fresh build puts the eval symbol's state
                # there, and checkpoints and evaluate's state check read it, so
                # serve this run's eval symbol's state (#1890).
                cached_pipeline_state = _rotate_pipeline_state(
                    cached_pipeline_state, _sym
                )
                _record_eval_symbol(config, _sym)
                logger.info("cache-hit rotated val/test sym={} idx={}", _sym, _idx)

        return _make_dataset(
            train_df,
            val_df,
            test_df,
            config,
            memmap_paths or None,
            cached_pipeline_state,
        )

    # The build below rewrites the shared memmaps (and, in pooled mode, the
    # prepared parquets) before the metadata is rewritten. A failed or
    # non-lazy build would leave the old metadata describing another config's
    # cache, so drop it up front (#1268).
    if prepared_dir:
        _invalidate_prepared_cache(prepared_dir, logger)
        # Without metadata the directory would read as a legacy cache, so
        # evaluate/data check would accept per-symbol files written below by a
        # build that then fails (#1600).
        _mark_build_in_progress(prepared_dir)

    if data_paths:
        _strategy = getattr(
            getattr(config, "data", None),
            "eval_symbol_selection",
            EvalSymbolSelection.FIRST,
        )
        _val_paths = getattr(config.data, "val_data_paths", None) or data_paths
        # Draw over the val-path population (one per symbol) — NOT len(data_paths),
        # which counts training day-files (n_symbols * n_days) in per-day mode.
        # The cache-hit path (len(_val_paths_cfg) above) already does this correctly.
        _symbol_index = _resolve_symbol_index(
            _strategy, len(_val_paths), seed=getattr(config, "seed", None)
        )
        _eval_symbol = symbol_from_path(
            _val_paths[min(_symbol_index, len(_val_paths) - 1)]
        )
        _record_eval_symbol(config, _eval_symbol)
        train_df, val_df, test_df, memmap_paths, pipeline_state = _build_pooled_splits(
            config,
            logger,
            data_paths,
            memmap_dir,
            _symbol_index,
            progress_callback,
            prepared_dir,
            validate=validate,
        )
    else:
        train_df, val_df, test_df, pipeline_state = _build_single_symbol_splits(
            config, logger, validate=validate
        )
        memmap_paths = (
            [save_symbol_memmap(train_df, memmap_dir, "0")] if memmap_dir else None
        )

    if lazy_load and prepared_dir and validate:
        logger.info("save prepared splits cache_dir={}", prepared_dir)
        prepared_dir.mkdir(parents=True, exist_ok=True)
        # Stamped before saving so the cached files carry the dataset factor.
        _stamp_dataset_periods_per_year(train_df, val_df, test_df)
        save_prepared_splits(train_df, val_df, test_df, prepared_dir)
        _write_prepared_cache_metadata(
            config,
            prepared_dir,
            train_df,
            val_df,
            test_df,
            memmap_paths,
        )
        _write_prepared_pipeline_state(prepared_dir, pipeline_state)

    return _make_dataset(
        train_df, val_df, test_df, config, memmap_paths, pipeline_state
    )


# Not "full.parquet": files of that name may be cut at an earlier config's test_end.
_ALL_ROWS_FILE = "all_rows.parquet"


def _split_bounds(cfg: PrepareDataConfig, n_rows: int) -> tuple[int, int, int]:
    """Return the validated (train, val, test) end positions for *n_rows* rows."""
    if cfg.train_size is None:
        # Config loading rejects this, but configs built in code bypass it (#1759).
        raise ValueError(
            "data.train_size is required unless data.val_data_paths "
            "(per-day mode) is set"
        )
    if cfg.train_size >= n_rows:
        raise ValueError(
            f"train_size ({cfg.train_size}) must be smaller than dataset length "
            f"({n_rows})"
        )
    remaining = n_rows - cfg.train_size
    validation_size = cfg.validation_size
    if validation_size is None:
        validation_size = (
            remaining // 2
            if cfg.test_size is None
            else max(0, remaining - cfg.test_size)
        )
    if validation_size < 0:
        raise ValueError(f"validation_size must be >= 0, got {validation_size}")
    if validation_size >= remaining:
        raise ValueError(
            f"validation_size ({validation_size}) must be smaller than remaining "
            f"data after train split ({remaining})"
        )
    val_end = cfg.train_size + validation_size
    test_end = n_rows if cfg.test_size is None else val_end + cfg.test_size
    if test_end > n_rows:
        raise ValueError(
            f"train_size + validation_size + test_size ({test_end}) exceeds "
            f"dataset length ({n_rows})"
        )
    return cfg.train_size, val_end, test_end


def _feature_cache_state_path(cache_entry: Path, train_size: int | None) -> Path:
    """Scaler-state file of a feature-cache entry for one train size.

    Args:
        cache_entry: Feature-cache entry directory.
        train_size: Number of rows the pipeline was fitted on.

    Returns:
        ``pipeline_state_train<train_size>.pkl`` inside the entry.
    """
    return cache_entry / f"pipeline_state_train{train_size}.pkl"


def prepare_data(
    data_path: str,
    cfg: PrepareDataConfig,
    feature_pipeline: Any | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare trading data for RL training with proper train/val/test split.

    CRITICAL: This function splits data BEFORE feature engineering to prevent
    data leakage. Normalization statistics are computed only on training data.

    Args:
        data_path: Path to the data file for this symbol.
        cfg: PrepareDataConfig with split sizes, cache settings, and download params.
        feature_pipeline: Pre-built FeaturePipeline instance. When provided it
            takes priority over cfg.feature_config_path.

    Returns:
        Tuple of (train_df, val_df, test_df) with raw OHLCV plus engineered features.

    Example:
        cfg = PrepareDataConfig(train_size=450, feature_config_path="configs/feature_sets/sine_wave.yaml")
        train_df, val_df, test_df = prepare_data("data.parquet", cfg)
    """
    if cfg.max_rows_per_file is not None and cfg.max_rows_per_file <= 0:
        raise ValueError("max_rows_per_file must be greater than zero")

    # Feature cache — skip the expensive transform when inputs haven't changed.
    # The full transformed dataset is cached as a single file; train/val/test
    # splits are sliced at load time so the cache is shared across configs that
    # differ only in split sizes.
    _cache_entry: Path | None = None
    _cache_key: str | None = None
    # The train episode starts after the warm-up rows; anchor there too, else
    # the train trend starts at close[warmup] / close[0] instead of 1.0 (#1863).
    warmup_anchor = (
        int(cfg.warmup_rows)
        if cfg.train_size is not None and 0 < (cfg.warmup_rows or 0) < cfg.train_size
        else 0
    )
    if cfg.feature_cache_dir and Path(data_path).exists():
        _cache_key = _feature_cache_key(
            data_path,
            cfg.feature_config_path,
            feature_pipeline,
            cfg.filter_lob_levels,
            train_size=cfg.train_size,
            max_rows_per_file=cfg.max_rows_per_file,
            filter_lob_keep_trades=cfg.filter_lob_keep_trades,
            episode_starts=(
                # Warm-up is keyed only when set, so caches without it keep
                # their keys.
                ((warmup_anchor,) if warmup_anchor else ())
                + (cfg.train_size, cfg.validation_size, cfg.test_size)
                if pipeline_anchors_to_splits(feature_pipeline, cfg.feature_config_path)
                else None
            ),
        )
        _cache_entry = Path(cfg.feature_cache_dir) / _cache_key
        _full_cache = _cache_entry / _ALL_ROWS_FILE
        _state_path = _feature_cache_state_path(_cache_entry, cfg.train_size)
        # The key leaves train_size out for session-aware normalizers, so one
        # entry serves several train sizes, but the scaler state is fitted on
        # the train rows: it is stored per train size, and a hit without the
        # state for this one recomputes it instead of restoring the state of
        # the run that built the entry (#1958).
        _state_missing = (
            feature_pipeline is not None
            and dump_pipeline_state(feature_pipeline) is not None
            and not _state_path.exists()
        )
        if _full_cache.exists() and _state_missing:
            logger.info(
                "feature cache entry has no pipeline state for train_size={}; "
                "recomputing key={}",
                cfg.train_size,
                _cache_key[:8],
            )
        elif _full_cache.exists():
            logger.info(
                "feature cache hit key={} path={}", _cache_key[:8], _cache_entry
            )
            full_df = pd.read_parquet(_full_cache)
            # Restore pipeline state from the companion file so callers always
            # get a pipeline that reflects training-time scaler statistics,
            # even when the feature cache was populated in a previous run.
            if feature_pipeline is not None and _state_path.exists():
                import pickle

                # Verify checksum before loading pickle for security
                _checksum_path = _state_path.with_name(f"{_state_path.name}.sha256")
                _state_bytes = _state_path.read_bytes()
                _actual_checksum = hashlib.sha256(_state_bytes).hexdigest()
                if _checksum_path.exists():
                    _stored_checksum = _checksum_path.read_text().strip()
                    if _actual_checksum != _stored_checksum:
                        raise RuntimeError(
                            f"Feature cache pipeline state at {_state_path} has invalid checksum. "
                            f"Expected {_stored_checksum}, got {_actual_checksum}. "
                            "The file may have been corrupted or tampered with. "
                            "Delete the cache directory to rebuild."
                        )
                else:
                    logger.warning(
                        "Missing checksum file for {}; loading without verification. "
                        "Delete the cache directory to force rebuild with checksum.",
                        _state_path,
                    )
                try:
                    _saved_state = pickle.loads(_state_bytes)  # noqa: S301 — checksum-verified above, not untrusted input
                    if _saved_state:
                        restore_pipeline_state(feature_pipeline, _saved_state)
                        logger.debug(
                            "cache hit: restored pipeline state from {}", _state_path
                        )
                except Exception as _exc:
                    raise RuntimeError(
                        f"Feature cache pipeline state at {_state_path} is corrupted. "
                        "Delete the cache directory to rebuild."
                    ) from _exc
            train_end, val_end, test_end = _split_bounds(cfg, len(full_df))
            return (
                full_df.iloc[:train_end],
                full_df.iloc[train_end:val_end],
                full_df.iloc[val_end:test_end],
            )
        if not _full_cache.exists():
            logger.info("feature cache miss key={}", _cache_key[:8])

    # Check if data exists
    if not Path(data_path).exists():
        if cfg.download_if_missing and cfg.exchange_names and cfg.symbols and cfg.since:
            download_trading_data(
                cfg.exchange_names, cfg.symbols, cfg.timeframe, cfg.data_dir, cfg.since
            )
        else:
            raise FileNotFoundError(
                f"Data file not found: {data_path}. "
                "Set download_if_missing=True to download."
            )

    # Load raw OHLCV data
    df = load_trading_data(data_path)
    if cfg.max_rows_per_file is not None:
        df = df.iloc[: cfg.max_rows_per_file]
    df = _drop_incomplete_rows(df, str(data_path), logger)
    if cfg.filter_lob_levels is not None:
        from trading_rl.data.lob_filters import filter_unchanged_lob

        df = filter_unchanged_lob(
            df,
            levels=cfg.filter_lob_levels,
            keep_trades=cfg.filter_lob_keep_trades,
        )

    logger.info("load raw data n_rows={} n_cols={}", len(df), len(df.columns))

    # Split data BEFORE feature engineering (critical for preventing leakage!)
    train_size, val_end, test_end = _split_bounds(cfg, len(df))

    train_df_raw = df[:train_size].copy()
    val_df_raw = df[train_size:val_end].copy()
    test_df_raw = df[val_end:test_end].copy()

    logger.info(
        "split data train={} val={} test={}",
        len(train_df_raw),
        len(val_df_raw),
        len(test_df_raw),
    )
    # Before the feature transform: a zero close otherwise fails inside a
    # log-return feature with no mention of the split (#1862). The transform
    # runs on every row, so rows past the test split are checked as well.
    DataValidator().check_positive_prices(train_df_raw, val_df_raw, test_df_raw)
    # Raw quotes are checked here because feature engineering may drop the
    # bid/ask columns before validate_prepared_data sees them (#1888). Only the
    # default L1 names are known at this point; validate_prepared_data checks
    # the configured env.bid_column / env.ask_column.
    DataValidator().check_quotes(train_df_raw, val_df_raw, test_df_raw)
    if "close" in df.columns and (df["close"].iloc[test_end:] <= 0).any():
        raise ValueError(
            f"{data_path} has non-positive 'close' values after the test split "
            "(rows the feature transform still reads). Prices must be positive."
        )

    # Create feature pipeline
    from trading_rl.features import FeaturePipeline, create_default_pipeline

    if feature_pipeline is not None:
        logger.info(
            "use pre-built feature pipeline n_features={}",
            len(feature_pipeline.features),
        )
        pipeline = feature_pipeline
    elif cfg.feature_config_path:
        logger.info("load feature pipeline path={}", cfg.feature_config_path)
        pipeline = FeaturePipeline.from_yaml(cfg.feature_config_path)
    else:
        logger.info("use default feature pipeline")
        pipeline = create_default_pipeline()

    # Fit pipeline on training data ONLY (prevents test data leakage)
    logger.info("fit feature pipeline")
    pipeline.fit(train_df_raw)

    # Transform the full dataset in one pass. Because all normalizers are
    # session-aware causal (stats reset at each intraday session boundary),
    # the feature value at tick t depends only on prior ticks in the same
    # session — not on where the train/val/test boundary falls. Transforming
    # the full array lets us cache once and slice for any split configuration.
    # All rows, not only those up to test_end: the cache key has no split sizes,
    # so a truncated frame would be served to configs asking for more.
    full_df_raw = df.copy()
    # Contiguous frames have no session gap, so tell split-anchored features
    # (trend) where the post-warm-up train episode, val and test begin; 0 is
    # the frame start anyway.
    full_df_raw.attrs["episode_starts"] = [
        *([warmup_anchor] if warmup_anchor else []),
        train_size,
        val_end,
    ]
    logger.info("transform full dataset n_rows={}", len(full_df_raw))
    full_features = pipeline.transform(full_df_raw)
    full_df = pd.concat([full_df_raw, full_features], axis=1)
    del full_df_raw, full_features

    train_df = full_df.iloc[:train_size]
    val_df = full_df.iloc[train_size:val_end]
    test_df = full_df.iloc[val_end:test_end]

    logger.info(
        "feature engineering complete"
        " train_n_rows={} train_n_cols={}"
        " val_n_rows={} val_n_cols={}"
        " test_n_rows={} test_n_cols={}",
        *train_df.shape,
        *val_df.shape,
        *test_df.shape,
    )
    feature_cols = [c for c in train_df.columns if str(c).startswith("feature_")]
    logger.info("feature columns cols={}", feature_cols)

    if _cache_entry is not None:
        _cache_entry.mkdir(parents=True, exist_ok=True)
        full_df.to_parquet(_cache_entry / _ALL_ROWS_FILE)
        _pstate = dump_pipeline_state(pipeline)
        if _pstate:
            import pickle

            _pkl_bytes = pickle.dumps(_pstate)
            _state_path = _feature_cache_state_path(_cache_entry, cfg.train_size)
            _state_path.write_bytes(_pkl_bytes)
            _state_path.with_name(f"{_state_path.name}.sha256").write_text(
                hashlib.sha256(_pkl_bytes).hexdigest()
            )
        logger.info("save feature cache key={} path={}", _cache_key[:8], _cache_entry)

    return train_df, val_df, test_df
