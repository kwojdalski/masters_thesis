"""Data loading utilities for trading RL."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.preprocessing import StandardScaler

from logger import get_logger
from trading_rl.data_fetchers.crypto import patched_download
from trading_rl.data_loading import MemmapPaths

logger = get_logger(__name__)


@dataclass(frozen=True)
class PreparedDataset:
    """Prepared RL dataset with split dataframes and derived metadata."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_columns: list[str]
    price_column: str
    raw_columns: list[str]
    # Per-symbol memmap paths for StreamingTradingEnv. None when memmap_dir is
    # not configured; set by _build_pooled_dataset / build_prepared_dataset.
    memmap_train_paths: list[MemmapPaths] | None = None
    # Fitted scaler states keyed by feature output name, saved with checkpoints
    # so evaluation can use training-time normalization statistics.
    feature_pipeline_state: dict[str, dict[str, float]] | None = None

    @property
    def train_rows(self) -> int:
        """Training rows the run uses: the streamed memmaps if any, else train_df.

        In pooled streaming mode ``train_df`` is only the eval symbol's staging
        frame (#1331).
        """
        if self.memmap_train_paths:
            return sum(mp.n_rows for mp in self.memmap_train_paths)
        return len(self.train_df)


@dataclass(frozen=True)
class FeaturePipelineRestoreResult:
    """Feature pipeline plus metadata about restored training-time state."""

    pipeline: Any
    restored: bool
    state_size: int = 0
    source: str | None = None


def restore_pipeline_state(pipeline: Any, state: dict[str, dict[str, float]]) -> int:
    """Restore training-time scaler statistics into a FeaturePipeline.

    Delegates to ``pipeline.load_state()`` so that the fitted-state flag is
    managed inside the class rather than poked from outside.

    Args:
        pipeline: A FeaturePipeline instance (fitted or not).
        state: Mapping from feature output names to scaler state dicts, as
            saved by dump_pipeline_state / save_checkpoint.

    Returns:
        Number of features whose scaler state was restored.
    """
    restored = pipeline.load_state(state)
    logger.debug(
        "restore pipeline state restored={} total={}",
        restored,
        len(pipeline.features),
    )
    return restored


def load_feature_pipeline_state_from_checkpoint(
    checkpoint_path: str | Path | None,
) -> dict[str, dict[str, float]] | None:
    """Load saved feature pipeline scaler state from a training checkpoint."""
    if checkpoint_path is None:
        return None

    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        return None

    try:
        import torch

        checkpoint = torch.load(checkpoint_file, weights_only=True)
    except Exception as exc:
        logger.warning(
            "failed to load feature pipeline state checkpoint={} error={}",
            checkpoint_file,
            exc,
        )
        return None

    state = checkpoint.get("feature_pipeline_state")
    return state if state else None


_SYMBOL_STATES = "__by_symbol__"


def with_symbol_states(
    state: dict | None, by_symbol: dict[str, dict | None]
) -> dict | None:
    """Attach every symbol's scaler state to the representative symbol's.

    Each symbol is normalised with its own statistics. Saving only one symbol's
    meant that the others were evaluated with foreign ones.
    """
    saved = {k: v for k, v in by_symbol.items() if v}
    if not state and not saved:
        return state
    return {**(state or {}), _SYMBOL_STATES: saved}


def _observed_entries(
    entries: dict[str, Any] | None, observed: Iterable[str] | None
) -> dict[str, Any]:
    """Per-feature entries without the per-symbol block, limited to *observed*."""
    keep = None if observed is None else set(observed)
    return {
        k: v
        for k, v in (entries or {}).items()
        if k != _SYMBOL_STATES and (keep is None or k in keep)
    }


def feature_pipeline_state_mismatches(
    stored: dict[str, Any] | None,
    refit: dict[str, Any] | None,
    rtol: float = 1e-4,
    observed: Iterable[str] | None = None,
) -> list[str]:
    """Differences between a checkpoint's scaler state and a refitted one.

    Compares feature names and every numeric statistic (mean, var, scale,
    ...) of the representative symbol. The per-symbol block is skipped: its
    symbols depend on the evaluation run, not on the feature definitions.

    Args:
        stored: ``feature_pipeline_state`` saved with the checkpoint.
        refit: State of the pipeline fitted for this evaluation.
        rtol: Relative tolerance for numeric statistics. Loose enough for
            float round-off between builds; a changed feature definition or
            normalization moves the statistics far more.
        observed: Columns the policy observes. The state covers every
            normalized feature of the file, so a change to one the policy never
            sees would refuse an unaffected checkpoint (#1973). None compares
            all features.

    Returns:
        Human-readable descriptions of each difference; empty when they agree.
    """
    import math
    from numbers import Real

    stored = _observed_entries(stored, observed)
    refit = _observed_entries(refit, observed)
    problems = []
    if missing := sorted(set(stored) - set(refit)):
        problems.append(f"features normalized in training but not now: {missing}")
    if added := sorted(set(refit) - set(stored)):
        problems.append(f"features normalized now but not in training: {added}")
    for name in sorted(set(stored) & set(refit)):
        old, new = stored[name] or {}, refit[name] or {}
        for stat in sorted(set(old) & set(new)):
            a, b = old[stat], new[stat]
            if not (isinstance(a, Real) and isinstance(b, Real)):
                continue
            if not math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=1e-12):
                problems.append(f"{name}.{stat}: checkpoint {a:.6g}, now {b:.6g}")
    return problems


def feature_definition_fingerprints(pipeline: Any) -> dict[str, str]:
    """Fingerprint of each feature's definition, keyed by output name.

    Covers the feature type, parameters and normalization settings, plus the
    code-side formula and normalizer versions the caches key on. Only fields
    set away from their defaults are hashed, so a new ``FeatureConfig`` field
    does not change every fingerprint.

    Args:
        pipeline: A FeaturePipeline (or anything with ``feature_configs``).

    Returns:
        Mapping from feature output name to an MD5 hex digest.
    """
    import dataclasses
    import hashlib
    import json

    from trading_rl.data.cache import (
        _epsilon_signature,
        _formula_signature,
        _normalization_signature,
    )

    fingerprints: dict[str, str] = {}
    for fc in getattr(pipeline, "feature_configs", None) or []:
        definition: dict[str, Any] = {}
        if dataclasses.is_dataclass(fc):
            for f in dataclasses.fields(fc):
                # The domain is a validation tag; it does not change the values.
                if f.name in {"domain", "name", "output_name"}:
                    continue
                value = getattr(fc, f.name)
                default = (
                    f.default
                    if f.default is not dataclasses.MISSING
                    else (
                        f.default_factory()
                        if f.default_factory is not dataclasses.MISSING
                        else dataclasses.MISSING
                    )
                )
                if f.name == "params" and not value:
                    continue
                if value != default:
                    definition[f.name] = value
        definition["code"] = {
            **_formula_signature(fc),
            **_epsilon_signature(fc),
            **_normalization_signature(fc),
        }
        payload = json.dumps(definition, sort_keys=True, default=str)
        fingerprints[fc.get_output_name()] = hashlib.md5(
            payload.encode(), usedforsecurity=False
        ).hexdigest()
    return fingerprints


def _stateful_feature_names(pipeline: Any) -> set[str]:
    """Output names of the features whose scaler has train-time statistics."""
    from trading_rl.features.base import RollingWindowScaler

    names = set()
    for feature in getattr(pipeline, "features", None) or []:
        scaler = getattr(feature, "scaler", None)
        if scaler is None or isinstance(scaler, RollingWindowScaler):
            continue
        if hasattr(scaler, "state_dict") or isinstance(scaler, StandardScaler):
            names.add(feature.get_output_name())
    return names


def feature_definition_mismatches(
    stored_definitions: dict[str, str] | None,
    stored_state: dict[str, Any] | None,
    pipeline: Any,
    observed: Iterable[str] | None = None,
) -> list[str]:
    """Differences between the checkpoint's features and the current pipeline.

    Restoring the stored scaler state copies statistics by output name only, so
    a changed formula, window or normalization under the same name would be
    scored with the training statistics of another feature (#1974).

    Args:
        stored_definitions: ``feature_definitions`` saved with the checkpoint;
            None for checkpoints written before they were stored.
        stored_state: ``feature_pipeline_state`` saved with the checkpoint.
        pipeline: The pipeline built from the current feature config.
        observed: Columns the policy observes; features outside them do not
            reach the policy and are not compared (#1973). None compares all.

    Returns:
        Human-readable descriptions of each difference; empty when they agree.
    """
    keep = None if observed is None else set(observed)
    problems = []
    stored_names = {
        k for k, v in _observed_entries(stored_state, observed).items() if v
    }
    if stored_names:
        stateful_now = _stateful_feature_names(pipeline)
        if keep is not None:
            stateful_now &= keep
        if missing := sorted(stored_names - stateful_now):
            problems.append(f"features normalized in training but not now: {missing}")
        if added := sorted(stateful_now - stored_names):
            problems.append(f"features normalized now but not in training: {added}")
    if stored_definitions:
        current = _observed_entries(feature_definition_fingerprints(pipeline), observed)
        stored_definitions = _observed_entries(stored_definitions, observed)
        if changed := sorted(
            name
            for name in set(stored_definitions) | set(current)
            if stored_definitions.get(name) != current.get(name)
        ):
            problems.append(f"feature definitions changed since training: {changed}")
    return problems


def _unrestored_features(pipeline: Any, state: dict[str, Any]) -> list[str]:
    """Features whose transform needs saved statistics that were not restored.

    A running scaler that resets per session is left out: its transform never
    reads the saved statistics, and refusing it would reject a checkpoint over
    a feature added later that the policy does not observe (#1973).
    """
    stateful = _stateful_feature_names(pipeline)
    missing = []
    for feature in pipeline.features:
        name, scaler = feature.get_output_name(), feature.scaler
        if name not in stateful:
            continue
        if isinstance(scaler, StandardScaler):
            ready = True
        elif feature.config.reset_on_session_break:
            continue
        else:
            ready = scaler._fitted
        if not ready or not state.get(name):
            missing.append(name)
    return missing


def build_feature_pipeline_with_state(
    feature_config: Any,
    *,
    feature_pipeline_state: dict[str, dict[str, float]] | None = None,
    checkpoint_path: str | Path | None = None,
    symbol: str | None = None,
) -> FeaturePipelineRestoreResult:
    """Restore training-time scaler state into a FeaturePipeline when available.

    ``feature_config`` is a pipeline or the path of a feature file. With
    ``symbol``, that symbol's own statistics are used if they were saved.

    The checkpoint serialization detail lives here so evaluation callers do not
    each need to know how feature scaler state is stored on disk.
    """
    from trading_rl.features import FeaturePipeline
    from trading_rl.features.base import RollingWindowScaler

    pipeline = (
        feature_config
        if isinstance(feature_config, FeaturePipeline)
        else FeaturePipeline.from_yaml(str(feature_config))
    )

    # Features without a scaler, or with a rolling one, carry no train-time
    # statistics, so there is nothing to restore and nothing that could leak:
    # the pipeline is ready as is.
    if not any(
        getattr(feature, "scaler", None) is not None
        and not isinstance(feature.scaler, RollingWindowScaler)
        for feature in pipeline.features
    ):
        pipeline.load_state({})
        return FeaturePipelineRestoreResult(
            pipeline=pipeline, restored=True, state_size=0, source="stateless"
        )

    state_source = "provided"
    state = feature_pipeline_state
    if not state:
        state_source = "checkpoint"
        state = load_feature_pipeline_state_from_checkpoint(checkpoint_path)

    if state:
        state = state.get(_SYMBOL_STATES, {}).get(symbol) or state
        count = restore_pipeline_state(pipeline, state)
        # A state that misses a needed scaler must not be reported as restored:
        # callers would normalise with fresh statistics or fail in transform.
        missing = _unrestored_features(pipeline, state)
        restored = count > 0 and not missing
        if not restored:
            logger.warning("feature pipeline state incomplete missing={}", missing)
            # A caller that fits next must not add to the part that was loaded.
            pipeline.reset()
        return FeaturePipelineRestoreResult(
            pipeline=pipeline,
            restored=restored,
            state_size=count,
            source=state_source,
        )

    return FeaturePipelineRestoreResult(pipeline=pipeline, restored=False)


def dump_pipeline_state(pipeline: Any) -> dict[str, dict] | None:
    """Extract scaler state from a fitted FeaturePipeline for checkpointing.

    Symmetric counterpart to restore_pipeline_state.  Returns None when the
    pipeline has no features with serialisable scaler state.

    Args:
        pipeline: A fitted FeaturePipeline instance.

    Returns:
        Mapping from feature output names to scaler state dicts, or None.
    """
    if pipeline is None:
        return None
    state: dict[str, dict] = {}
    for feature in pipeline.features:
        name = feature.get_output_name()
        scaler = getattr(feature, "scaler", None)
        if scaler is not None and hasattr(scaler, "state_dict"):
            state[name] = scaler.state_dict()
        elif isinstance(scaler, StandardScaler):
            state[name] = (
                {
                    "mean": float(scaler.mean_[0]),
                    "scale": float(scaler.scale_[0]),
                    # scale_ is 1 for a constant input, so var is not scale**2.
                    "var": float(scaler.var_[0]),
                }
                if hasattr(scaler, "mean_")
                else {}
            )
    return state if state else None


def download_trading_data(
    exchange_names: list[str],
    symbols: list[str],
    timeframe: str,
    data_dir: str,
    since: Any | None = None,
) -> None:
    """Download historical trading data from exchanges.

    Args:
        exchange_names: List of exchange names (e.g., ["binance"])
        symbols: List of trading pairs (e.g., ["BTC/USDT"])
        timeframe: Timeframe for candles (e.g., "1h", "1d")
        data_dir: Directory to save downloaded data
        since: Start date for data download
    """
    # The library's own _download_symbol raises under pandas 3 and keeps the
    # still-open candle, so use the same corrected copy as fetch_crypto (#1883).
    download = patched_download()

    logger.info("download data symbols={} exchanges={}", symbols, exchange_names)
    download(
        exchange_names=exchange_names,
        symbols=symbols,
        timeframe=timeframe,
        dir=data_dir,
        since=since,
    )
    logger.info("download data complete")


def load_trading_data(data_path: str) -> pd.DataFrame:
    """Load trading data from parquet or pickle file.

    Args:
        data_path: Path to parquet or pickle file

    Returns:
        DataFrame with OHLCV data
    """
    data_file = Path(data_path)
    logger.info("load data path={}", data_file)
    suffix = data_file.suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        df = pd.read_pickle(data_file)  # noqa: S301 -- local project data cache, not untrusted input
    elif suffix in {".parquet"}:
        df = pd.read_parquet(data_file)
    else:
        raise ValueError(
            f"Unsupported data format '{suffix}' for file {data_file}. "
            "Supported formats: .pkl, .pickle, .parquet"
        )
    logger.info("load data n_rows={}", len(df))
    return df
