"""Validation service for experiment config and data dependencies."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from logger import get_logger
from trading_rl import ExperimentConfig
from trading_rl.constants import RUN_MODES, EnvBackend, EnvMode, Severity
from trading_rl.data.preparation import resolve_feature_pipeline
from trading_rl.data.validation import MIN_SPLIT_ROWS, price_columns
from trading_rl.data_utils import load_trading_data
from trading_rl.features import FeaturePipeline, create_default_pipeline

logger = get_logger(__name__)

# Mirrors trading_rl.envs.tradingenvxy_wrapper.RUNTIME_POSITION_FEATURE; that
# module pulls in tradingenv/torchrl, too heavy for a config check. Only the
# tradingenv builders exempt it, because only that env appends it; the other
# backends reject it at build time (#1730, #1750).
_RUNTIME_FEATURES = frozenset({"feature_position"})


@dataclass
class ValidationIssue:
    """Single validation finding."""

    code: str
    severity: Severity
    check: str
    message: str


@dataclass
class ValidationReport:
    """Collection of validation findings."""

    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == Severity.ERROR for issue in self.issues)

    @property
    def has_warnings(self) -> bool:
        return any(issue.severity == Severity.WARNING for issue in self.issues)

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == Severity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == Severity.WARNING)

    def add(
        self,
        *,
        code: str,
        severity: Severity,
        check: str,
        message: str,
    ) -> None:
        self.issues.append(
            ValidationIssue(code=code, severity=severity, check=check, message=message)
        )


def _validate_base_config(config: ExperimentConfig, report: ValidationReport) -> None:
    try:
        ExperimentConfig.from_dict(config.to_dict())
    except Exception as exc:  # pragma: no cover - defensive
        report.add(
            code="CONFIG_SCHEMA_INVALID",
            severity=Severity.ERROR,
            check="base_config",
            message=str(exc),
        )


def _validate_paths(config: ExperimentConfig, report: ValidationReport) -> None:
    data_paths = getattr(config.data, "data_paths", None)
    if data_paths:
        # Nothing downloads data_paths/val_data_paths files, and per-day builds
        # open the val file only after feature-engineering the training days,
        # so a missing file is fatal and must fail before training (#1634).
        for key, code, paths in (
            ("data_paths", "DATA_PATH_MISSING", data_paths),
            (
                "val_data_paths",
                "VAL_DATA_PATH_MISSING",
                getattr(config.data, "val_data_paths", None) or [],
            ),
        ):
            for p in paths:
                if not Path(p).exists():
                    report.add(
                        code=code,
                        severity=Severity.ERROR,
                        check="paths",
                        message=f"data.{key} file does not exist: {p}",
                    )
    else:
        # A single data_path can still be created by download_data, so a
        # missing file is only a warning here.
        data_path = Path(config.data.data_path)
        if not data_path.exists():
            report.add(
                code="DATA_PATH_MISSING",
                severity=Severity.WARNING,
                check="paths",
                message=f"Dataset file does not exist: {data_path}",
            )

    feature_cfg = getattr(config.data, "feature_config", None)
    if feature_cfg:
        feature_path = Path(feature_cfg)
        if not feature_path.exists():
            report.add(
                code="FEATURE_CONFIG_MISSING",
                severity=Severity.ERROR,
                check="paths",
                message=f"Feature config file does not exist: {feature_path}",
            )


def _build_feature_pipeline(config: ExperimentConfig, report: ValidationReport):
    try:
        return resolve_feature_pipeline(config, logger) or create_default_pipeline()
    except Exception as exc:
        report.add(
            code="FEATURE_PIPELINE_INVALID",
            severity=Severity.ERROR,
            check="feature_pipeline",
            message=str(exc),
        )
        return None


def _validate_warmup_rows(
    config: ExperimentConfig,
    train_rows: int,
    report: ValidationReport,
    where: str = "",
) -> None:
    """Report a warm-up that would leave the training split too short to step.

    Preparation drops ``warmup_rows`` from the start of each training split and
    raises when fewer than ``MIN_SPLIT_ROWS`` rows would remain
    (``_apply_warmup_skip``), so the same condition must fail validation
    (#1639, #1857).
    """
    # null means "no warm-up", matching _apply_warmup_skip.
    warmup = int(getattr(config.data, "warmup_rows", 0) or 0)
    if warmup > 0 and warmup > train_rows - MIN_SPLIT_ROWS:
        report.add(
            code="WARMUP_ROWS_INVALID",
            severity=Severity.ERROR,
            check="split",
            message=(
                f"{where}warmup_rows ({warmup}) must leave at least "
                f"{MIN_SPLIT_ROWS} rows of the training split ({train_rows} rows)"
            ),
        )


def _validate_split_feasibility(
    config: ExperimentConfig,
    dataset_len: int,
    report: ValidationReport,
    label: str | None = None,
) -> None:
    """Report split sizes that preparation would reject for *dataset_len* rows.

    *label* names the file in each message when several files are checked.
    """
    where = f"{label}: " if label else ""
    train_size = int(config.data.train_size)
    if train_size >= dataset_len:
        report.add(
            code="TRAIN_SPLIT_INVALID",
            severity=Severity.ERROR,
            check="split",
            message=(
                f"{where}train_size ({train_size}) must be smaller than dataset length "
                f"({dataset_len})"
            ),
        )
        return
    _validate_warmup_rows(config, train_size, report, where)

    remaining = dataset_len - train_size
    test_size = config.data.test_size
    validation_size = config.data.validation_size
    if validation_size is None:
        # Mirrors preparation.py's split-resolution formula: when test_size is
        # explicitly set, validation_size defaults to what's left after
        # reserving room for it, not an unconditional 50/50 split.
        validation_size = (
            remaining // 2 if test_size is None else max(0, remaining - test_size)
        )
    if validation_size < 0:
        report.add(
            code="VALIDATION_SPLIT_NEGATIVE",
            severity=Severity.ERROR,
            check="split",
            message=f"{where}validation_size must be >= 0, got {validation_size}",
        )
        return
    if validation_size == 0:
        # A resolved size of 0 (remaining == 1, or test_size taking every
        # remaining row) leaves an empty split that preparation rejects in
        # check_empty_splits, after the data load (#1693).
        report.add(
            code="VALIDATION_SPLIT_INVALID",
            severity=Severity.ERROR,
            check="split",
            message=(
                f"{where}validation split would be empty: validation_size resolves "
                f"to 0 with {remaining} row(s) left after the train split"
            ),
        )
        return
    if validation_size >= remaining:
        report.add(
            code="VALIDATION_SPLIT_INVALID",
            severity=Severity.ERROR,
            check="split",
            message=(
                f"{where}validation_size ({validation_size}) must be smaller than "
                f"remaining samples after train split ({remaining})"
            ),
        )
        return
    if validation_size < MIN_SPLIT_ROWS:
        # One row passes the empty check but cannot be stepped: the first
        # periodic eval then fails after the training budget is spent (#1857).
        report.add(
            code="VALIDATION_SPLIT_INVALID",
            severity=Severity.ERROR,
            check="split",
            message=(
                f"{where}validation split has {validation_size} row(s); an "
                f"episode needs at least {MIN_SPLIT_ROWS}"
            ),
        )
        return
    if test_size is not None and test_size <= 0:
        report.add(
            code="TEST_SPLIT_INVALID",
            severity=Severity.ERROR,
            check="split",
            message=f"{where}test split would be empty: test_size is {test_size}",
        )
        return
    resolved_test = remaining - validation_size if test_size is None else test_size
    if resolved_test < MIN_SPLIT_ROWS:
        report.add(
            code="TEST_SPLIT_INVALID",
            severity=Severity.ERROR,
            check="split",
            message=(
                f"{where}test split has {resolved_test} row(s); an episode "
                f"needs at least {MIN_SPLIT_ROWS}"
            ),
        )
        return
    if test_size is not None:
        test_end = train_size + validation_size + test_size
        if test_end > dataset_len:
            report.add(
                code="TEST_SPLIT_INVALID",
                severity=Severity.ERROR,
                check="split",
                message=(
                    f"{where}train_size + validation_size + test_size ({test_end}) "
                    f"exceeds dataset length ({dataset_len})"
                ),
            )


def _validate_env_columns(
    config: ExperimentConfig,
    available_columns: set[str],
    report: ValidationReport,
) -> None:
    price_column = getattr(config.env, "price_column", None)
    if price_column and price_column not in available_columns:
        mode = str(getattr(config.env, "mode", "mft")).lower().strip()
        can_derive_hft_close = (
            mode == EnvMode.HFT
            and str(price_column) == "close"
            and {"ask_px_00", "bid_px_00"}.issubset(available_columns)
        )
        # Training derives close from the top-of-book midpoint for HFT data,
        # so only the price report is skipped; the feature_columns checks
        # below must still run (#1637).
        if not can_derive_hft_close:
            report.add(
                code="PRICE_COLUMN_MISSING",
                severity=Severity.ERROR,
                check="env_columns",
                message=(
                    "env.price_column contains unknown column: "
                    f"{price_column}. Available: {sorted(available_columns)}"
                ),
            )

    feature_columns = getattr(config.env, "feature_columns", None)
    if feature_columns:
        runtime = (
            _RUNTIME_FEATURES
            if str(getattr(config.env, "backend", "")) == EnvBackend.TRADINGENV
            else frozenset()
        )
        missing_feat = sorted(set(feature_columns) - available_columns - runtime)
        if missing_feat:
            report.add(
                code="FEATURE_COLUMNS_MISSING",
                severity=Severity.ERROR,
                check="env_columns",
                message=(
                    "env.feature_columns contains unknown columns: "
                    f"{missing_feat}. Available: {sorted(available_columns)}"
                ),
            )
        non_feature_prefixed = [
            col for col in feature_columns if not str(col).startswith("feature_")
        ]
        if non_feature_prefixed:
            report.add(
                code="FEATURE_COLUMNS_NOT_FEATURE_PREFIXED",
                severity=Severity.ERROR,
                check="env_columns",
                message=(
                    "env.feature_columns must contain only feature pipeline outputs "
                    "(feature_*). Found non-feature columns: "
                    f"{non_feature_prefixed}"
                ),
            )


def _feature_output_name(feature_cfg) -> str:
    output_name = getattr(feature_cfg, "output_name", None)
    if output_name:
        return str(output_name)
    name = getattr(feature_cfg, "name", "unnamed")
    return f"feature_{name}"


def _feature_domain(feature_cfg) -> str:
    return str(getattr(feature_cfg, "domain", "shared")).lower().strip()


def _validate_feature_domains(
    config: ExperimentConfig,
    pipeline: FeaturePipeline,
    report: ValidationReport,
) -> None:
    mode = str(getattr(config.env, "mode", "mft")).lower().strip()
    # 'shared' is a feature domain, not a run mode: with it neither the MFT
    # nor the HFT rules below would run (#1636).
    if mode not in RUN_MODES:
        report.add(
            code="ENV_MODE_INVALID",
            severity=Severity.ERROR,
            check="feature_mode",
            message=(f"env.mode must be one of {sorted(RUN_MODES)}, got '{mode}'."),
        )
        return

    hft_features: list[str] = []
    mft_features: list[str] = []
    invalid_domain_features: list[str] = []

    for feature_cfg in pipeline.feature_configs:
        domain = _feature_domain(feature_cfg)
        output_name = _feature_output_name(feature_cfg)

        if domain not in set(EnvMode):
            invalid_domain_features.append(f"{output_name}({domain})")
            continue
        if domain == EnvMode.HFT:
            hft_features.append(output_name)
        elif domain == EnvMode.MFT:
            mft_features.append(output_name)

    if invalid_domain_features:
        report.add(
            code="FEATURE_DOMAIN_INVALID",
            severity=Severity.ERROR,
            check="feature_mode",
            message=(
                "Feature config contains invalid domain values. "
                "Use one of ['shared', 'mft', 'hft']. Invalid entries: "
                f"{invalid_domain_features}"
            ),
        )

    if mode == EnvMode.MFT and hft_features:
        report.add(
            code="MFT_HAS_HFT_FEATURES",
            severity=Severity.ERROR,
            check="feature_mode",
            message=(
                "env.mode='mft' cannot include features tagged as domain='hft'. "
                f"Conflicting features: {hft_features}"
            ),
        )

    if mode == EnvMode.HFT:
        if not hft_features:
            report.add(
                code="HFT_FEATURES_MISSING",
                severity=Severity.ERROR,
                check="feature_mode",
                message=(
                    "env.mode='hft' requires at least one feature tagged domain='hft'."
                ),
            )
        if mft_features:
            report.add(
                code="HFT_HAS_MFT_FEATURES",
                severity=Severity.ERROR,
                check="feature_mode",
                message=(
                    "env.mode='hft' cannot include features tagged as "
                    f"domain='mft'. Conflicting features: {mft_features}"
                ),
            )


def _validate_feature_input_columns(
    pipeline: FeaturePipeline,
    raw_columns: set[str],
    report: ValidationReport,
) -> None:
    required_columns: set[str] = set()
    for feature in pipeline.features:
        required_columns.update(feature.required_columns())

    missing_columns = sorted(required_columns - raw_columns)
    if missing_columns:
        report.add(
            code="FEATURE_INPUT_COLUMNS_MISSING",
            severity=Severity.ERROR,
            check="feature_columns",
            message=(
                "Feature pipeline requires input columns missing from dataset: "
                f"{missing_columns}. Available columns: {sorted(raw_columns)}"
            ),
        )


def _load_validation_frame(
    config: ExperimentConfig, path: Path, report: ValidationReport
) -> pd.DataFrame | None:
    """Load *path* and apply the row steps preparation runs before splitting.

    Returns
    -------
    pd.DataFrame or None
        The frame after ``max_rows_per_file``, ``dropna`` and the optional LOB
        filter, or None when it cannot be loaded or ends up empty (an error is
        added to *report* in that case).
    """
    try:
        df = load_trading_data(str(path))
    except Exception as exc:
        report.add(
            code="DATA_LOAD_FAILED",
            severity=Severity.ERROR,
            check="dataset_load",
            message=f"Failed to load dataset {path}: {exc}",
        )
        return None

    max_rows_per_file = getattr(config.data, "max_rows_per_file", None)
    if max_rows_per_file is not None:
        df = df.iloc[:max_rows_per_file]
    df = df.dropna()
    filter_lob_levels = getattr(config.data, "filter_lob_levels", None)
    if filter_lob_levels is not None:
        # Training splits after this filter, so feasibility must be judged on
        # the filtered length (#1432).
        from trading_rl.data.lob_filters import filter_unchanged_lob

        try:
            df = filter_unchanged_lob(
                df,
                levels=filter_lob_levels,
                keep_trades=getattr(config.data, "filter_lob_keep_trades", False),
            )
        except ValueError as exc:
            report.add(
                code="LOB_FILTER_FAILED",
                severity=Severity.ERROR,
                check="dataset_load",
                message=f"filter_lob_levels cannot be applied to {path}: {exc}",
            )
            return None
    if len(df) == 0:
        report.add(
            code="DATASET_EMPTY",
            severity=Severity.ERROR,
            check="dataset_load",
            message=f"Dataset {path} is empty after dropping NaN rows.",
        )
        return None
    _validate_index_order(df, path, report)
    _validate_positive_prices(config, df, path, report)
    return df


def _validate_positive_prices(
    config: ExperimentConfig, df: pd.DataFrame, path: Path, report: ValidationReport
) -> None:
    """Report zero or negative values in the price columns (#1862).

    Same rule as ``DataValidator.check_positive_prices``: a local file skips
    the download-path OHLCV validation, so training failed only after data
    preparation. Checks the whole file, not only the rows a split uses.
    """
    for col in price_columns(config):
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        bad = (values <= 0).to_numpy()
        if not bad.any():
            continue
        pos = int(np.flatnonzero(bad)[0])
        report.add(
            code="DATA_PRICE_NON_POSITIVE",
            severity=Severity.ERROR,
            check="dataset_load",
            message=(
                f"Dataset {path} has {int(bad.sum())} non-positive value(s) in "
                f"price column {col!r}; the first is {values.iloc[pos]} at row "
                f"{pos} ({df.index[pos]}). Prices must be positive."
            ),
        )


def _validate_index_order(
    df: pd.DataFrame, path: Path, report: ValidationReport
) -> None:
    """Report a DatetimeIndex that goes back in time.

    Preparation splits by position, so out-of-order rows end up inside a split;
    tradingenv then fails after data preparation and gym_anytrading trains on
    them silently (#1858).
    """
    index = df.index
    if not isinstance(index, pd.DatetimeIndex) or index.is_monotonic_increasing:
        return
    pos = int(np.flatnonzero(np.diff(index.as_unit("ns").asi8) < 0)[0]) + 1
    report.add(
        code="DATA_INDEX_UNSORTED",
        severity=Severity.ERROR,
        check="dataset_load",
        message=(
            f"Dataset {path} is not in time order: row {pos} ({index[pos]}) "
            f"comes before row {pos - 1} ({index[pos - 1]}). Sort it by timestamp."
        ),
    )


def validate_experiment_config(config: ExperimentConfig) -> ValidationReport:
    """Validate experiment config with filesystem and data-aware checks."""
    report = ValidationReport()
    _validate_base_config(config, report)
    _validate_paths(config, report)

    max_rows_per_file = getattr(config.data, "max_rows_per_file", None)
    if max_rows_per_file is not None and max_rows_per_file <= 0:
        report.add(
            code="MAX_ROWS_PER_FILE_INVALID",
            severity=Severity.ERROR,
            check="base_config",
            message="data.max_rows_per_file must be greater than zero",
        )

    pipeline = _build_feature_pipeline(config, report)
    # Needs only the config and the pipeline, so run it before the early
    # returns below: a missing file is supported (download_data) and must not
    # hide a feature-domain/mode mismatch (#1695).
    if pipeline is not None:
        _validate_feature_domains(config, pipeline, report)

    # Schema/column checks use the first file; pooled split feasibility below
    # covers every file.
    data_paths = getattr(config.data, "data_paths", None)
    paths = (
        [Path(p) for p in data_paths] if data_paths else [Path(config.data.data_path)]
    )
    if not paths[0].exists():
        return report

    df = _load_validation_frame(config, paths[0], report)
    if df is None:
        return report

    # Per-day configs use every row in data_paths for training and split the
    # separate validation files instead, so train_size is intentionally unset.
    if getattr(config.data, "val_data_paths", None):
        # Each day file is a whole training split there; only the first is
        # loaded here, so other days are left to preparation.
        _validate_warmup_rows(config, len(df), report, f"{paths[0].name}: ")
    else:
        multi = len(paths) > 1
        _validate_split_feasibility(
            config, len(df), report, label=paths[0].name if multi else None
        )
        # Pooled training splits every file with the same train_size, so a
        # short later file aborts the build after earlier symbols ran (#1630).
        for path in paths[1:]:
            if not path.exists():
                continue
            other = _load_validation_frame(config, path, report)
            if other is not None:
                _validate_split_feasibility(config, len(other), report, label=path.name)
            del other

    raw_columns = set(df.columns)
    if pipeline is not None:
        _validate_feature_input_columns(pipeline, raw_columns, report)
        available_columns = raw_columns.union(set(pipeline.get_feature_names()))
    else:
        available_columns = raw_columns

    _validate_env_columns(config, available_columns, report)
    return report
