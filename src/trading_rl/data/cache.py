"""Cache utilities for prepared trading data."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from logger import get_logger
from trading_rl.constants import (
    PERIODS_PER_YEAR_RULE_VERSION,
    EvalSymbolSelection,
    SplitName,
)
from trading_rl.data_loading import (
    MEMMAP_FORMAT_VERSION,
    MemmapPaths,
    load_memmap_paths,
    memmap_limits,
)
from trading_rl.features.base import NormalizationMethod

logger = get_logger(__name__)

# Split-size keys are excluded from the cache signature so that a cache built
# at a larger size (e.g. 50k) can be reused for a smaller request (e.g. 5k)
# without reprocessing — the caller slices to the requested size at load time.
_SPLIT_SIZE_KEYS: frozenset[str] = frozenset(
    {"train_size", "validation_size", "test_size"}
)


def _epsilon_signature(feature_config: Any) -> dict[str, float]:
    """Key entry for a non-default epsilon; empty otherwise, so old keys hold."""
    epsilon = getattr(feature_config, "normalization_epsilon", 1e-4)
    return {} if epsilon == 1e-4 else {"normalization_epsilon": epsilon}


def _normalization_signature(feature_config: Any) -> dict[str, Any]:
    """Key entries for the corrected session-aware running normalisers.

    ``normalization_min_periods == 1`` and ``legacy_time_weights`` no longer add
    their own entry, but every running/rolling normalised feature carries
    ``flat_guard: 2`` (#1394: flat prior statistics output 0 instead of a
    1/sqrt(epsilon) spike), so features cached before that fix are not served.
    Rolling-normalised features also carry ``rolling_constant_guard: 1``
    (#1833: a row whose prior window is constant outputs 0 instead of a
    ~50-sigma spike from pandas' online rolling variance), so rolling features
    cached before that fix are rebuilt too (#1875). ``flat_guard: 3`` marks
    the scale-free flatness test (#1911): the old tolerance grew with mean**2
    and zeroed the z-scores of quiet high-priced levels.
    """
    entry: dict[str, Any] = {}
    fc = feature_config
    if fc.normalize and fc.normalization_method in ("running", "rolling"):
        entry["flat_guard"] = 3
    if fc.normalize and fc.normalization_method == "rolling":
        entry["rolling_constant_guard"] = 1
    if fc.normalize and fc.normalization_method == "running":
        if fc.reset_on_session_break and fc.normalization_min_periods != 1:
            entry["normalization_min_periods"] = fc.normalization_min_periods
        if fc.use_time_weights and not fc.legacy_time_weights:
            entry["time_weights"] = 3  # Exclude session breaks from the median gap.
    elif fc.normalize and fc.normalization_method == "rolling":
        if fc.normalization_min_periods != 1:
            entry["normalization_min_periods"] = fc.normalization_min_periods
    return entry


def _formula_signature(feature_config: Any) -> dict[str, int]:
    """Key entry for a feature whose formula was corrected; empty otherwise.

    A feature class bumps ``FORMULA_VERSION`` when its output changes, so
    features cached under the old formula are not served again. A config that
    pins ``params.legacy_formula: true`` keeps the old output and the old key.
    """
    from trading_rl.features.registry import FeatureRegistry

    feature_class = FeatureRegistry._registry.get(feature_config.feature_type)
    version = getattr(feature_class, "FORMULA_VERSION", 1)
    params = feature_config.params or {}
    legacy = bool(params.get("legacy_formula", False))
    signature = {} if version == 1 or legacy else {"formula_version": version}
    # Session-local bar features (#1493, #1494): a separate key, so a config
    # pinning legacy_session_formula keeps its previous key and an unpinned one
    # can never be served values computed across session breaks.
    session_version = getattr(feature_class, "SESSION_FORMULA_VERSION", 0)
    if session_version and not params.get("legacy_session_formula", False):
        signature["session_formula"] = session_version
    return signature


def pipeline_formula_signature(feature_configs: Any) -> dict[str, dict[str, int]]:
    """Formula versions of a pipeline's features; empty while none was corrected.

    Shared by every cache key so that a FORMULA_VERSION bump invalidates all of
    them, not only the single-file feature cache.
    """
    signature = {}
    for fc in feature_configs:
        entry = _formula_signature(fc)
        if entry:
            signature[fc.get_output_name()] = entry
    return signature


def pipeline_normalization_signature(feature_configs: Any) -> dict[str, dict[str, Any]]:
    """Epsilon and normalizer entries of a pipeline's features; empty if none apply.

    Used by the prepared-splits and per-day feature caches, so a code-side
    normalizer change (#1394 flat guard, a new ``normalization_min_periods``
    default) invalidates them as it does the single-file feature cache (#1597).
    """
    signature = {}
    for fc in feature_configs:
        entry = {**_epsilon_signature(fc), **_normalization_signature(fc)}
        if entry:
            signature[fc.get_output_name()] = entry
    return signature


class _QuietLogger:
    def info(self, *args: Any, **kwargs: Any) -> None:
        pass


def _config_formula_signature(config: Any) -> dict[str, Any]:
    """Formula versions and normalizer entries of the features this config resolves to.

    The YAML hash alone misses code-side changes (a FORMULA_VERSION bump) and the
    default pipeline, which has no YAML at all.
    """
    from trading_rl.data.preparation import resolve_feature_pipeline
    from trading_rl.features import create_default_pipeline

    pipeline = (
        resolve_feature_pipeline(config, _QuietLogger()) or create_default_pipeline()
    )
    formulas = pipeline_formula_signature(pipeline.feature_configs)
    normalization = pipeline_normalization_signature(pipeline.feature_configs)
    signature: dict[str, Any] = {}
    if formulas:
        signature["feature_formulas"] = formulas
    # Present only when non-empty, so caches of unnormalised pipelines still match.
    if normalization:
        signature["feature_normalization"] = normalization
    return signature


def _sig_without_sizes(sig: dict) -> dict:
    return {k: v for k, v in sig.items() if k not in _SPLIT_SIZE_KEYS}


def _parquet_cache_exists(prepared_dir: Path) -> bool:
    return all(
        (prepared_dir / f"{split}_prepared.parquet").exists() for split in SplitName
    )


def _prepared_cache_metadata_path(prepared_dir: Path) -> Path:
    return prepared_dir / "_prepared_cache_metadata.json"


def _build_in_progress_path(prepared_dir: Path) -> Path:
    return prepared_dir / "_build_in_progress"


def _build_in_progress(prepared_dir: Path) -> bool:
    """Whether a build dropped the metadata and has not written it back.

    Such a directory is not a legacy cache: it may hold per-symbol val/test
    files of a build that failed or of another config (#1600).
    """
    return _build_in_progress_path(prepared_dir).exists() and not (
        _prepared_cache_metadata_path(prepared_dir).exists()
    )


def _mark_build_in_progress(prepared_dir: Path) -> None:
    """Flag the directory until ``_write_prepared_cache_metadata`` clears it."""
    prepared_dir.mkdir(parents=True, exist_ok=True)
    _build_in_progress_path(prepared_dir).touch()


def _invalidate_prepared_cache(prepared_dir: Path, logger: Any) -> list[Path]:
    """Delete the prepared-splits cache files (metadata, parquets, pipeline state).

    A directory without metadata is accepted as a legacy cache, so the parquets
    must go together with the metadata.
    """
    removed: list[Path] = []
    if not prepared_dir.exists():
        return removed
    candidates = [
        _prepared_cache_metadata_path(prepared_dir),
        _prepared_pipeline_state_path(prepared_dir),
        _prepared_pipeline_state_checksum_path(prepared_dir),
        *prepared_dir.glob("*_prepared.parquet"),
    ]
    for path in candidates:
        if path.exists():
            path.unlink()
            removed.append(path)
    if removed:
        logger.info(
            "invalidated prepared cache dir={} files={}", prepared_dir, len(removed)
        )
    return removed


def _data_source_signature(config: Any) -> list[dict[str, Any]]:
    paths = list(config.data.data_paths or [config.data.data_path])
    val_paths = list(getattr(config.data, "val_data_paths", None) or [])
    signature = []
    for path_value in paths + val_paths:
        path = Path(path_value)
        stat = path.stat() if path.exists() else None
        signature.append(
            {
                "path": str(path),
                "mtime_ns": stat.st_mtime_ns if stat else None,
                "size": stat.st_size if stat else None,
            }
        )
    return signature


def _per_day_mode(config: Any) -> bool:
    """Whether the build uses per-day mode (separate val files).

    Same predicate as ``build_prepared_dataset``: val files without
    ``data_paths`` never reach the per-day builder (#1599).
    """
    return bool(
        getattr(config.data, "data_paths", None)
        and getattr(config.data, "val_data_paths", None)
    )


def _eval_symbol_signature(config: Any) -> dict[str, str]:
    """Which symbol val/test hold, where that cannot be changed after loading.

    Per-day caches keep a file per symbol and are switched on load. Empty for the
    default selection, so existing caches stay valid.
    """
    selection = getattr(config.data, "eval_symbol_selection", EvalSymbolSelection.FIRST)
    if (
        getattr(config.data, "val_data_paths", None)
        or not getattr(config.data, "data_paths", None)
        or selection == EvalSymbolSelection.FIRST
    ):
        return {}
    return {"eval_symbol": f"{selection}:{getattr(config, 'seed', None)}"}


def _validation_signature(config: Any) -> dict[str, Any]:
    """Env settings that change what ``validate_prepared_data`` accepts.

    A cache hit skips validation, so a cache built under ``execution_price:
    mid`` was served to a ``bid_ask`` run without the bid/ask positivity check
    that run needs (#1956). The entries appear only for non-default values, so
    caches of default configs keep their signature.

    Args:
        config: Experiment configuration.

    Returns:
        ``execution_price`` when trades fill at bid/ask, and ``quote_columns``
        when the env reads other than the default L1 quote columns.
    """
    from trading_rl.data.validation import quote_columns

    env = getattr(config, "env", None)
    signature: dict[str, Any] = {}
    execution_price = str(getattr(env, "execution_price", "mid"))
    # Mirrors price_columns(): only bid/ask fills add columns to the check.
    if execution_price == "bid_ask":
        signature["execution_price"] = execution_price
    quotes = list(quote_columns(config))
    if quotes != ["bid_px_00", "ask_px_00"]:
        signature["quote_columns"] = quotes
    return signature


def _config_cache_signature(config: Any) -> dict[str, Any]:
    feature_config = getattr(config.data, "feature_config", None)
    feature_groups = getattr(config.data, "feature_groups", None)

    def _file_hash(path_value: str | None) -> str | None:
        if not path_value:
            return None
        path = Path(path_value)
        if not path.exists():
            return None
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return {
        "version": 2,
        "data_sources": _data_source_signature(config),
        "feature_config": feature_config,
        "feature_config_hash": _file_hash(feature_config),
        "feature_groups": feature_groups,
        "feature_groups_hash": _file_hash(feature_groups),
        **_config_formula_signature(config),
        "env_mode": getattr(config.env, "mode", None),
        "env_backend": getattr(config.env, "backend", None),
        "price_column": getattr(config.env, "price_column", None),
        **_validation_signature(config),
        # The cached splits carry the inferred annualization factor, which a
        # hit reuses instead of inferring again (#1963).
        "periods_per_year_rule": PERIODS_PER_YEAR_RULE_VERSION,
        # filter_lob_levels removes LOB events before feature computation and
        # warmup_rows drops early normalized training rows — both change which
        # rows end up in the prepared cache, so they must be part of the
        # signature (unlike env.feature_columns/include_position_feature below,
        # which are selection settings applied at env build time).
        "filter_lob_levels": getattr(config.data, "filter_lob_levels", None),
        # Only present when set, so caches written before the option existed
        # stay valid for the configs that built them.
        **(
            {"filter_lob_keep_trades": True}
            if getattr(config.data, "filter_lob_keep_trades", False)
            else {}
        ),
        "warmup_rows": getattr(config.data, "warmup_rows", None),
        **_eval_symbol_signature(config),
        "max_rows_per_file": getattr(config.data, "max_rows_per_file", None),
        # env.feature_columns and include_position_feature are selection settings
        # applied at env build time — they do not affect how data is prepared, so
        # they must NOT be part of the cache signature.
    }


def _expected_cached_split_rows(
    config: Any, memmap_dir: Path | None
) -> dict[str, int | None]:
    # Per-day mode: each file has a different number of rows, so we cannot
    # assert a fixed split size — return None to skip row-count validation.
    if _per_day_mode(config):
        return {SplitName.TRAIN: None, SplitName.VAL: None, SplitName.TEST: None}

    data_paths = getattr(config.data, "data_paths", None) or []
    n_symbols = len(data_paths) if data_paths else 1
    # In streaming mode (memmap_dir set) the val/test parquet holds one symbol only;
    # non-streaming pooled mode concatenates all symbols so the full multiplier applies.
    val_test_multiplier = 1 if memmap_dir else n_symbols
    train_rows = getattr(config.data, "train_size", None)
    validation_size = getattr(config.data, "validation_size", None)
    test_size = getattr(config.data, "test_size", None)
    # The cached train split has warmup_rows already dropped (_apply_warmup_skip
    # runs before the cache is written), so the expectation must match that,
    # not the raw configured train_size.
    warmup_rows = getattr(config.data, "warmup_rows", 0) or 0
    if train_rows is not None:
        train_rows = max(0, train_rows - warmup_rows)
    return {
        SplitName.TRAIN: train_rows,
        SplitName.VAL: validation_size * val_test_multiplier
        if validation_size is not None
        else None,
        SplitName.TEST: test_size * val_test_multiplier
        if test_size is not None
        else None,
    }


def _cached_split_rows(prepared_dir: Path) -> dict[str, int]:
    rows = {}
    for split in SplitName:
        rows[split] = len(pd.read_parquet(prepared_dir / f"{split}_prepared.parquet"))
    return rows


def _memmap_cache_compatible(
    config: Any,
    memmap_dir: Path | None,
    logger: Any,
) -> bool:
    if not memmap_dir:
        return True
    if not memmap_dir.exists():
        return False
    paths = load_memmap_paths(memmap_dir, memmap_limits(config.data)[0])
    if not paths:
        return False

    data_paths = getattr(config.data, "data_paths", None) or []
    expected_count = len(data_paths) if data_paths else 1
    if len(paths) != expected_count:
        logger.info(
            "memmap cache mismatch expected_symbols={} actual_symbols={}",
            expected_count,
            len(paths),
        )
        return False

    # Older files lack columns later code relies on (trade_volume for the
    # train-split VWAP, #1375); serving them would silently fall back.
    stale = [
        p.data_path.name for p in paths if p.format_version < MEMMAP_FORMAT_VERSION
    ]
    if stale:
        logger.info(
            "memmap cache outdated format expected={} stale_files={}",
            MEMMAP_FORMAT_VERSION,
            stale,
        )
        return False

    # Per-day mode: each memmap has variable rows (one per (symbol, day) file).
    # Skip the uniform row-count check; file count is sufficient.
    if _per_day_mode(config):
        return True

    # Memmaps are also saved post-warmup-skip, so the expectation must match
    # the post-skip row count, not the raw configured train_size.
    warmup_rows = getattr(config.data, "warmup_rows", 0) or 0
    expected_train_rows = max(0, int(config.data.train_size) - warmup_rows)
    bad_rows = [p.n_rows for p in paths if p.n_rows < expected_train_rows]
    if bad_rows:
        logger.info(
            "memmap cache mismatch expected_train_rows={} actual_rows={}",
            expected_train_rows,
            bad_rows,
        )
        return False
    return True


def prepared_splits_match_config(config: Any, prepared_dir: Path) -> bool:
    """Whether prepared splits were built with this config's data settings.

    Split sizes are ignored: callers slice. A directory without metadata predates
    the check and is accepted, as it is for training.
    """
    metadata_path = _prepared_cache_metadata_path(prepared_dir)
    if _build_in_progress(prepared_dir):
        return False
    if not metadata_path.exists():
        return True
    try:
        cached = json.loads(metadata_path.read_text()).get("config_signature", {})
    except json.JSONDecodeError:
        return False
    expected = _config_cache_signature(config)
    return _sig_without_sizes(cached) == _sig_without_sizes(expected)


def _cache_truncated(
    config: Any, memmap_dir: Path | None, metadata: dict[str, Any]
) -> bool:
    """Whether the cached splits were cut shorter than this config asks for.

    The build saves the frames already cut to ``train_size``/``validation_size``
    /``test_size``, and the cache-hit path cannot re-read the untruncated data.
    The row checks compare with the configured size and skip an unset one, so
    a cache built with ``test_size: 300`` passed for ``test_size: null`` (the
    rest of the series) (#1507, #1605). Compare the sizes the cache was built
    with: a cached size of None is untruncated, otherwise the configured size
    must not exceed it. Asking for less is fine (the test tail may be cut).

    Per-day mode with memmaps is exempt: training streams the full memmaps and
    val/test come from the untruncated per-symbol files.
    """
    if memmap_dir and _per_day_mode(config):
        return False
    cached_sizes = metadata.get("split_sizes")
    if cached_sizes is None:
        # Built before sizes were recorded; truncation cannot be ruled out.
        return True
    for key in ("train_size", "validation_size", "test_size"):
        cached = cached_sizes.get(key)
        wanted = getattr(config.data, key, None)
        if cached is not None and (wanted is None or wanted > cached):
            return True
    return False


def _memmap_stamps(memmap_paths: list[MemmapPaths]) -> dict[str, list[int]]:
    """Size and mtime of each memmap data file, keyed by its resolved path."""
    stamps: dict[str, list[int]] = {}
    for p in memmap_paths:
        stat = p.data_path.stat()
        stamps[str(p.data_path.resolve())] = [stat.st_size, stat.st_mtime_ns]
    return stamps


def _memmaps_belong_to_cache(
    config: Any, memmap_dir: Path, metadata: dict[str, Any], logger: Any
) -> bool:
    """Whether the memmaps in ``memmap_dir`` were written by the cached build.

    A build without ``memmap_dir`` rewrites the prepared parquets but leaves the
    memmap directory alone, so a later hit with ``memmap_dir`` set streamed
    memmaps of an older feature config for training (#1962). The file count,
    format and row count checks of ``_memmap_cache_compatible`` cannot tell
    such files apart; the metadata's file list and stamps can.

    Args:
        config: Experiment configuration.
        memmap_dir: Configured memmap directory.
        metadata: Parsed prepared-cache metadata.
        logger: Logger for the mismatch reason.

    Returns:
        False when the cache was built without memmaps, or the memmap files
        differ from (or were rewritten since) those the build recorded.
    """
    cached_files = metadata.get("memmap_files") or []
    if not cached_files:
        logger.info("prepared cache was built without memmaps dir={}", memmap_dir)
        return False
    paths = load_memmap_paths(memmap_dir, memmap_limits(config.data)[0])
    current = {str(p.data_path.resolve()) for p in paths}
    if current != {str(Path(f).resolve()) for f in cached_files}:
        logger.info(
            "memmap files differ from the prepared cache build dir={}", memmap_dir
        )
        return False
    # Metadata written before the stamps were recorded has only the file list.
    cached_stamps = metadata.get("memmap_stamps")
    if cached_stamps is not None and cached_stamps != _memmap_stamps(paths):
        logger.info(
            "memmap files were rewritten after the prepared cache build dir={}",
            memmap_dir,
        )
        return False
    return True


def _prepared_cache_compatible(
    config: Any,
    prepared_dir: Path,
    memmap_dir: Path | None,
    logger: Any,
) -> bool:
    if not _parquet_cache_exists(prepared_dir):
        return False
    if not _memmap_cache_compatible(config, memmap_dir, logger):
        return False

    metadata_path = _prepared_cache_metadata_path(prepared_dir)
    expected_signature = _config_cache_signature(config)
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text())
        except json.JSONDecodeError:
            logger.info("prepared cache metadata invalid path={}", metadata_path)
            return False
        cached_sig = metadata.get("config_signature", {})
        if _sig_without_sizes(cached_sig) != _sig_without_sizes(expected_signature):
            logger.info("prepared cache metadata mismatch path={}", metadata_path)
            return False
        if _cache_truncated(config, memmap_dir, metadata):
            logger.info(
                "prepared cache holds splits truncated to smaller sizes than "
                "configured path={}",
                metadata_path,
            )
            return False
        if memmap_dir and not _memmaps_belong_to_cache(
            config, memmap_dir, metadata, logger
        ):
            return False
        expected_rows = _expected_cached_split_rows(config, memmap_dir)
        metadata_rows = metadata.get("split_rows", {})
        # Pooled symbols still cut val/test right after their own train rows, so
        # only per-day mode (separate val files) is exempt from the check.
        single_series = not _per_day_mode(config)
        for split, expected in expected_rows.items():
            cached = metadata_rows.get(split)
            # Splits are contiguous slices of one series, cut by position. A
            # longer cached train or val, truncated on load, moves the later
            # splits: val would start at row 1000 instead of 500, with unused
            # rows between the splits. Only the test tail may be cut.
            too_short = cached is None or cached < expected if expected else False
            # With validation_size unset, val is whatever remains before the test
            # tail, so a different test_size moves the val/test boundary and the
            # test split may not be truncated either.
            test_sets_val_end = (
                split == SplitName.TEST
                and getattr(config.data, "validation_size", None) is None
            )
            moved = (
                single_series
                and expected is not None
                and cached is not None
                and (split != SplitName.TEST or test_sets_val_end)
                and cached != expected
            )
            if too_short or moved:
                logger.info(
                    "prepared cache metadata row mismatch split={} expected={} actual={}",
                    split,
                    expected,
                    cached,
                )
                return False
        return True

    if _build_in_progress(prepared_dir):
        logger.info("prepared cache left by an unfinished build dir={}", prepared_dir)
        return False
    expected_rows = _expected_cached_split_rows(config, memmap_dir)
    actual_rows = _cached_split_rows(prepared_dir)
    for split, expected in expected_rows.items():
        if expected is not None and actual_rows[split] < expected:
            logger.info(
                "legacy prepared cache row mismatch split={} expected={} actual={}",
                split,
                expected,
                actual_rows[split],
            )
            return False

    logger.info("legacy prepared cache accepted without metadata dir={}", prepared_dir)
    return True


def _write_prepared_cache_metadata(
    config: Any,
    prepared_dir: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    memmap_paths: list[MemmapPaths] | None,
) -> None:
    metadata = {
        "config_signature": _config_cache_signature(config),
        "split_rows": {
            SplitName.TRAIN: len(train_df),
            SplitName.VAL: len(val_df),
            SplitName.TEST: len(test_df),
        },
        # Sizes the splits were cut to; per-day caches without memmaps are
        # saved truncated, so compatibility depends on them (#1507).
        "split_sizes": {
            key: getattr(config.data, key, None)
            for key in ("train_size", "validation_size", "test_size")
        },
        "memmap_rows": [p.n_rows for p in memmap_paths or []],
        # Absolute: memmap_dir is usually cwd-relative, and readers of this
        # file (validate_prepared_data.py) may run from anywhere (#1948).
        "memmap_files": [str(Path(p.data_path).resolve()) for p in memmap_paths or []],
        "memmap_stamps": _memmap_stamps(memmap_paths or []),
    }
    _prepared_cache_metadata_path(prepared_dir).write_text(
        json.dumps(metadata, indent=2, sort_keys=True)
    )
    # The files now describe this config; only after this may they be trusted.
    _build_in_progress_path(prepared_dir).unlink(missing_ok=True)


def _prepared_pipeline_state_path(prepared_dir: Path) -> Path:
    return prepared_dir / "pipeline_state.pkl"


def _prepared_pipeline_state_checksum_path(prepared_dir: Path) -> Path:
    return prepared_dir / "pipeline_state.pkl.sha256"


def _write_prepared_pipeline_state(
    prepared_dir: Path, pipeline_state: dict | None
) -> None:
    """Persist feature-pipeline scaler state alongside the prepared cache so
    a cache hit can restore the training-time normalization statistics
    instead of silently dropping them (mirrors the checksum pattern used
    for the per-symbol feature_cache_dir cache in preparation.py)."""
    state_path = _prepared_pipeline_state_path(prepared_dir)
    checksum_path = _prepared_pipeline_state_checksum_path(prepared_dir)
    if pipeline_state is None:
        state_path.unlink(missing_ok=True)
        checksum_path.unlink(missing_ok=True)
        return
    state_bytes = pickle.dumps(pipeline_state)
    state_path.write_bytes(state_bytes)
    checksum_path.write_text(hashlib.sha256(state_bytes).hexdigest())


def _load_prepared_pipeline_state(prepared_dir: Path, logger: Any) -> dict | None:
    """Load and checksum-verify feature-pipeline scaler state written by
    _write_prepared_pipeline_state. Returns None if no state file exists."""
    state_path = _prepared_pipeline_state_path(prepared_dir)
    if not state_path.exists():
        return None
    checksum_path = _prepared_pipeline_state_checksum_path(prepared_dir)
    state_bytes = state_path.read_bytes()
    actual_checksum = hashlib.sha256(state_bytes).hexdigest()
    if checksum_path.exists():
        stored_checksum = checksum_path.read_text().strip()
        if actual_checksum != stored_checksum:
            raise RuntimeError(
                f"Prepared cache pipeline state at {state_path} has invalid checksum. "
                f"Expected {stored_checksum}, got {actual_checksum}. "
                "The file may have been corrupted or tampered with. "
                "Delete the cache directory to rebuild."
            )
    else:
        logger.warning(
            "Missing checksum file for {}; loading without verification. "
            "Delete the cache directory to force rebuild with checksum.",
            state_path,
        )
    try:
        return pickle.loads(state_bytes)  # noqa: S301 — checksum-verified above, not untrusted input
    except Exception as exc:
        raise RuntimeError(
            f"Prepared cache pipeline state at {state_path} is corrupted. "
            "Delete the cache directory to rebuild."
        ) from exc


def _depends_on_train_rows(method: str, reset_on_session_break: bool) -> bool:
    """Whether transformed values depend on which rows the scaler was fitted on.

    Running statistics do unless they restart at every session: they carry the
    training rows into the transform.
    """
    return method == NormalizationMethod.GLOBAL or (
        method == NormalizationMethod.RUNNING and not reset_on_session_break
    )


def _pipeline_uses_global(feature_pipeline: Any) -> bool:
    """Return True if any normalised feature depends on the training rows."""
    return any(
        fc.normalize
        and _depends_on_train_rows(fc.normalization_method, fc.reset_on_session_break)
        for fc in feature_pipeline.feature_configs
    )


def _yaml_uses_global(feature_config_path: str) -> bool:
    """Return True if any normalised feature in the yaml depends on the training rows.

    Parsed by the real pipeline loader: re-reading the YAML by hand assumed
    ``normalize`` defaults to False (FeatureConfig defaults to True) and honoured
    a top-level ``normalization_method`` the loader ignores, so a globally
    normalised feature could drop train_size from the cache key.
    """
    try:
        from trading_rl.features.pipeline import FeaturePipeline

        return _pipeline_uses_global(FeaturePipeline.from_yaml(feature_config_path))
    except Exception as exc:
        logger.warning(
            "could not parse feature config for GLOBAL detection, assuming GLOBAL "
            "to keep train_size in the cache key: {}",
            exc,
        )
        return True


def pipeline_anchors_to_splits(
    feature_pipeline: Any | None, feature_config_path: str | None
) -> bool:
    """True when a feature restarts at the train/val/test starts (non-legacy trend)."""
    if feature_pipeline is not None:
        configs = list(feature_pipeline.feature_configs)
    elif feature_config_path and Path(feature_config_path).exists():
        try:
            from trading_rl.features.pipeline import FeaturePipeline

            configs = list(
                FeaturePipeline.from_yaml(feature_config_path).feature_configs
            )
        except Exception:
            return True
    else:
        return True  # the default pipeline contains trend
    return any(
        fc.feature_type == "trend"
        and not (fc.params or {}).get("legacy_formula", False)
        for fc in configs
    )


def data_file_identity(data_path: str | Path) -> str:
    """Cache-key fragment that identifies one input file.

    The base name and ``st_mtime_ns`` alone are shared by same-named files in
    different folders (``AAPL/bars_1h.parquet``, ``MSFT/bars_1h.parquet``)
    written within the file system's timestamp granularity or copied with
    ``cp -p``, so one symbol was served the other's cached prices (#1965). The
    resolved path tells such files apart, and the size catches a rewrite that
    keeps the mtime.

    Args:
        data_path: Path of the input data file; must exist.

    Returns:
        ``"<resolved path>|<size>|<mtime_ns>"``.
    """
    path = Path(data_path)
    stat = path.stat()
    return f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"


def lob_filter_signature(levels: int | None, keep_trades: bool = False) -> str:
    """Cache-key fragment for the LOB filter; unchanged when keep_trades is off."""
    return f"lob{levels}" + ("+trades" if keep_trades else "")


def _feature_cache_key(
    data_path: str,
    feature_config_path: str | None,
    feature_pipeline: Any | None,
    filter_lob_levels: int | None = None,
    train_size: int | None = None,
    max_rows_per_file: int | None = None,
    filter_lob_keep_trades: bool = False,
    episode_starts: tuple[int, ...] | None = None,
) -> str:
    """Compute a cache key that changes whenever feature inputs change.

    episode_starts (split start rows) is keyed only for pipelines whose features
    anchor to them (trend), so other caches stay shared across split sizes.

    For session-aware causal normalizers (RUNNING with reset_on_session_break=True),
    split sizes are excluded: the feature value at tick t depends only on prior ticks
    within the same session, not on where the train/val boundary falls. The full
    transformed dataset is cached once and sliced at load time.

    For GLOBAL normalization (StandardScaler fit on training data only), train_size
    is included in the key because the scaler statistics change when the training
    boundary moves — omitting it would cause stale cached features to be returned
    after a train_size change, encoding lookahead bias into val/test rows.

    filter_lob_levels and filter_lob_keep_trades are included because they change
    the raw row set before feature computation.
    """
    file_identity = data_file_identity(data_path)
    uses_global = False

    if feature_pipeline is None and not (
        feature_config_path and Path(feature_config_path).exists()
    ):
        # prepare_data transforms with the default pipeline here. Key it like
        # any pipeline: a constant "default" kept serving features computed
        # before formula and normalizer fixes (#1604).
        from trading_rl.features import create_default_pipeline

        feature_pipeline = create_default_pipeline()

    if feature_pipeline is not None:
        pipeline_repr = [
            {
                "name": fc.name,
                "feature_type": fc.feature_type,
                "params": fc.params,
                "normalize": fc.normalize,
                "normalization_method": fc.normalization_method,
                "rolling_window": fc.rolling_window,
                "reset_on_session_break": fc.reset_on_session_break,
                "session_break_threshold_hours": fc.session_break_threshold_hours,
                "use_time_weights": fc.use_time_weights,
                "output_name": fc.output_name,
                "domain": str(fc.domain),
                **_epsilon_signature(fc),
                **_normalization_signature(fc),
                **_formula_signature(fc),
            }
            for fc in feature_pipeline.feature_configs
        ]
        config_sig = hashlib.md5(
            json.dumps(pipeline_repr, sort_keys=True).encode(), usedforsecurity=False
        ).hexdigest()[:12]
        uses_global = _pipeline_uses_global(feature_pipeline)
    elif feature_config_path and Path(feature_config_path).exists():
        config_sig = hashlib.md5(
            Path(feature_config_path).read_bytes(), usedforsecurity=False
        ).hexdigest()[:12]
        uses_global = _yaml_uses_global(feature_config_path)

    train_suffix = (
        f"|train{train_size}" if (uses_global and train_size is not None) else ""
    )
    raw = (
        f"{file_identity}"
        f"|{lob_filter_signature(filter_lob_levels, filter_lob_keep_trades)}"
        f"|maxrows{max_rows_per_file}|{config_sig}{train_suffix}"
        + (f"|episodes{list(episode_starts)}" if episode_starts else "")
    )
    key = hashlib.md5(raw.encode(), usedforsecurity=False).hexdigest()
    logger.trace("feature cache key raw={} key={}", raw, key)
    return key
