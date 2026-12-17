from pathlib import Path

import pandas as pd
import pytest

from cli.services.config_validation_service import validate_experiment_config
from trading_rl import ExperimentConfig


def _write_dataset(path: Path, rows: int = 20, include_lob: bool = False) -> Path:
    idx = pd.date_range("2024-01-01", periods=rows, freq="h")
    data = {
        "open": range(rows),
        "high": [x + 1 for x in range(rows)],
        "low": [x - 1 for x in range(rows)],
        "close": [100 + x for x in range(rows)],
        "volume": [1000 + x for x in range(rows)],
    }

    if include_lob:
        for level in range(1, 4):
            data[f"bid_px_{level}"] = [
                99.5 + x + (level - 1) * 0.1 for x in range(rows)
            ]
            data[f"ask_px_{level}"] = [
                100.5 + x + (level - 1) * 0.1 for x in range(rows)
            ]
            data[f"bid_sz_{level}"] = [200 + x + level for x in range(rows)]
            data[f"ask_sz_{level}"] = [210 + x + level for x in range(rows)]

    df = pd.DataFrame(data, index=idx)
    df.to_parquet(path)
    return path


def _write_feature_config(
    path: Path,
    feature_type: str = "log_return",
    *,
    name: str = "f1",
    domain: str | None = None,
    params: dict[str, str | int | float] | None = None,
) -> Path:
    lines = [
        "features:",
        f'  - name: "{name}"',
        f'    feature_type: "{feature_type}"',
        "    normalize: true",
    ]
    if domain is not None:
        lines.append(f'    domain: "{domain}"')
    if params:
        lines.append("    params:")
        for key, value in params.items():
            if isinstance(value, str):
                lines.append(f'      {key}: "{value}"')
            else:
                lines.append(f"      {key}: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_valid_config_no_errors(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data.parquet")
    feat_cfg = _write_feature_config(tmp_path / "features.yaml")

    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.train_size = 10
    config.data.validation_size = 5
    config.data.warmup_rows = 2
    config.data.feature_config = str(feat_cfg)
    config.env.price_column = "close"
    config.env.feature_columns = ["feature_f1"]

    report = validate_experiment_config(config)
    assert report.error_count == 0


def test_non_positive_max_rows_per_file_is_error(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data.parquet")
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.max_rows_per_file = 0

    report = validate_experiment_config(config)

    assert any(i.code == "MAX_ROWS_PER_FILE_INVALID" for i in report.issues)


def test_missing_feature_config_is_error(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data.parquet")
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(tmp_path / "missing_features.yaml")

    report = validate_experiment_config(config)
    assert report.has_errors
    assert any(i.code == "FEATURE_CONFIG_MISSING" for i in report.issues)


def test_unknown_feature_type_is_error(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data.parquet")
    feat_cfg = _write_feature_config(tmp_path / "bad_features.yaml", feature_type="foo")

    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)

    report = validate_experiment_config(config)
    assert report.has_errors
    assert any(i.code == "FEATURE_PIPELINE_INVALID" for i in report.issues)


def test_infeasible_split_is_error(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data.parquet", rows=10)
    feat_cfg = _write_feature_config(tmp_path / "features.yaml")
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.data.train_size = 10

    report = validate_experiment_config(config)
    assert report.has_errors
    assert any(i.code == "TRAIN_SPLIT_INVALID" for i in report.issues)


@pytest.mark.parametrize(
    ("train_size", "test_size"),
    [
        # remaining == 1, so validation_size resolves to 1 // 2 == 0.
        (19, None),
        # test_size takes every remaining row, leaving validation_size == 0.
        (10, 10),
    ],
)
def test_split_resolving_to_empty_validation_is_error(
    tmp_path: Path, train_size: int, test_size: int | None
):
    """#1693: preparation rejects an empty validation split, so must validation."""
    data_path = _write_dataset(tmp_path / "data.parquet", rows=20)
    feat_cfg = _write_feature_config(tmp_path / "features.yaml")
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.data.train_size = train_size
    config.data.validation_size = None
    config.data.test_size = test_size
    config.data.warmup_rows = 0

    report = validate_experiment_config(config)
    assert any(i.code == "VALIDATION_SPLIT_INVALID" for i in report.issues)


def test_per_day_config_allows_unbounded_train_size(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "train.parquet")
    val_path = _write_dataset(tmp_path / "val.parquet")
    config = ExperimentConfig()
    config.data.data_paths = [str(data_path)]
    config.data.val_data_paths = [str(val_path)]
    config.data.train_size = None

    report = validate_experiment_config(config)

    assert not any(i.code == "TRAIN_SPLIT_INVALID" for i in report.issues)


def test_missing_env_feature_column_is_error(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data.parquet")
    feat_cfg = _write_feature_config(
        tmp_path / "features.yaml", feature_type="log_return"
    )

    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.env.feature_columns = ["feature_not_existing"]

    report = validate_experiment_config(config)
    assert report.has_errors
    assert any(i.code == "FEATURE_COLUMNS_MISSING" for i in report.issues)


def test_missing_data_path_is_warning_only(tmp_path: Path):
    feat_cfg = _write_feature_config(tmp_path / "features.yaml")
    config = ExperimentConfig()
    config.data.data_path = str(tmp_path / "missing.parquet")
    config.data.feature_config = str(feat_cfg)

    report = validate_experiment_config(config)
    assert report.warning_count >= 1
    assert any(i.code == "DATA_PATH_MISSING" for i in report.issues)
    assert report.error_count == 0


def test_mft_mode_rejects_hft_features(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data.parquet")
    feat_cfg = _write_feature_config(
        tmp_path / "features_hft_domain.yaml",
        feature_type="log_return",
        domain="hft",
    )

    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.env.mode = "mft"
    config.env.feature_columns = ["feature_f1"]

    report = validate_experiment_config(config)
    assert report.has_errors
    assert any(i.code == "MFT_HAS_HFT_FEATURES" for i in report.issues)


def test_feature_domain_checked_when_data_file_missing(tmp_path: Path):
    """#1695: a not-yet-downloaded file must not skip the domain/mode check."""
    feat_cfg = _write_feature_config(
        tmp_path / "features_hft_domain.yaml",
        feature_type="log_return",
        domain="hft",
    )

    config = ExperimentConfig()
    config.data.data_path = str(tmp_path / "missing.parquet")
    config.data.feature_config = str(feat_cfg)
    config.env.mode = "mft"
    config.env.feature_columns = ["feature_f1"]

    report = validate_experiment_config(config)
    codes = {i.code for i in report.issues}
    assert "DATA_PATH_MISSING" in codes
    assert "MFT_HAS_HFT_FEATURES" in codes


def test_hft_mode_requires_hft_features(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data.parquet")
    feat_cfg = _write_feature_config(tmp_path / "features_shared.yaml")

    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.env.mode = "hft"
    config.env.feature_columns = ["feature_f1"]

    report = validate_experiment_config(config)
    assert report.has_errors
    assert any(i.code == "HFT_FEATURES_MISSING" for i in report.issues)


def test_hft_mode_rejects_mft_features(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data.parquet")
    feat_cfg = _write_feature_config(
        tmp_path / "features_mft_domain.yaml",
        feature_type="log_return",
        domain="mft",
    )

    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.env.mode = "hft"
    config.env.feature_columns = ["feature_f1"]

    report = validate_experiment_config(config)
    assert report.has_errors
    assert any(i.code == "HFT_HAS_MFT_FEATURES" for i in report.issues)


def test_hft_mode_requires_lob_input_columns(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data.parquet", include_lob=False)
    feat_cfg = _write_feature_config(
        tmp_path / "features_hft_column_value.yaml",
        feature_type="column_value",
        name="hft_bid_px_1",
        domain="hft",
        params={"column": "bid_px_1"},
    )

    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.env.mode = "hft"
    config.env.feature_columns = ["feature_hft_bid_px_1"]

    report = validate_experiment_config(config)
    assert report.has_errors
    assert any(i.code == "FEATURE_INPUT_COLUMNS_MISSING" for i in report.issues)


def test_hft_mode_with_hft_lob_features_is_valid(tmp_path: Path):
    data_path = _write_dataset(tmp_path / "data_lob.parquet", include_lob=True)
    feat_cfg = _write_feature_config(
        tmp_path / "features_hft_column_value.yaml",
        feature_type="column_value",
        name="hft_bid_px_1",
        domain="hft",
        params={"column": "bid_px_1"},
    )

    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.data.train_size = 10
    config.data.validation_size = 5
    config.data.warmup_rows = 2
    config.env.mode = "hft"
    config.env.price_column = "close"
    config.env.feature_columns = ["feature_hft_bid_px_1"]

    report = validate_experiment_config(config)
    assert report.error_count == 0


def test_hft_price_column_close_allowed_when_derivable_from_l1(tmp_path: Path):
    rows = 20
    idx = pd.date_range("2024-01-01", periods=rows, freq="h")
    df = pd.DataFrame(
        {
            "open": range(rows),
            "high": [x + 1 for x in range(rows)],
            "low": [x - 1 for x in range(rows)],
            "volume": [1000 + x for x in range(rows)],
            "bid_px_00": [100 + x * 0.01 for x in range(rows)],
            "ask_px_00": [100.02 + x * 0.01 for x in range(rows)],
            "bid_px_1": [99.9 + x * 0.01 for x in range(rows)],
            "ask_px_1": [100.1 + x * 0.01 for x in range(rows)],
            "bid_sz_1": [200 + x for x in range(rows)],
            "ask_sz_1": [210 + x for x in range(rows)],
        },
        index=idx,
    )
    data_path = tmp_path / "data_hft_no_close.parquet"
    df.to_parquet(data_path)

    feat_cfg = _write_feature_config(
        tmp_path / "features_hft_column_value.yaml",
        feature_type="column_value",
        name="hft_bid_px_1",
        domain="hft",
        params={"column": "bid_px_1"},
    )

    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.data.train_size = 10
    config.data.validation_size = 5
    config.env.mode = "hft"
    config.env.price_column = "close"
    config.env.feature_columns = ["feature_hft_bid_px_1"]

    report = validate_experiment_config(config)
    assert not any(i.code == "PRICE_COLUMN_MISSING" for i in report.issues)


def test_split_feasibility_uses_length_after_lob_filter(tmp_path: Path):
    # Training splits after filter_unchanged_lob, so a book that never changes
    # leaves one row and cannot satisfy train_size (#1432).
    idx = pd.date_range("2024-01-01", periods=20, freq="h")
    data = {"open": 1.0, "high": 1.0, "low": 1.0, "close": 100.0, "volume": 1.0}
    for prefix in ("bid_px_", "ask_px_", "bid_sz_", "ask_sz_"):
        data[f"{prefix}00"] = 1.0
    data_path = tmp_path / "data.parquet"
    pd.DataFrame(data, index=idx).to_parquet(data_path)
    feat_cfg = _write_feature_config(tmp_path / "features.yaml")
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.data.train_size = 5

    assert not any(
        i.code == "TRAIN_SPLIT_INVALID"
        for i in validate_experiment_config(config).issues
    )

    config.data.filter_lob_levels = 1
    report = validate_experiment_config(config)

    assert any(i.code == "TRAIN_SPLIT_INVALID" for i in report.issues)


def test_runtime_position_feature_is_not_reported_missing(tmp_path: Path):
    # The tradingenv env appends feature_position at runtime, so it is never a
    # data or pipeline column; its builders accept it and so must validation.
    data_path = _write_dataset(tmp_path / "data.parquet")
    feat_cfg = _write_feature_config(tmp_path / "features.yaml")
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.data.train_size = 10
    config.data.validation_size = 5
    config.env.backend = "tradingenv"
    config.env.feature_columns = ["feature_f1", "feature_position"]
    config.env.include_position_feature = True

    report = validate_experiment_config(config)

    assert not any(i.code == "FEATURE_COLUMNS_MISSING" for i in report.issues)


def test_position_feature_is_missing_for_gym_trading_env(tmp_path: Path):
    # gym_trading_env never supplies feature_position and its builders reject
    # it, so config check must report it before a run starts (#1750).
    data_path = _write_dataset(tmp_path / "data.parquet")
    feat_cfg = _write_feature_config(tmp_path / "features.yaml")
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.data.train_size = 10
    config.data.validation_size = 5
    config.env.backend = "gym_trading_env.discrete"
    config.env.feature_columns = ["feature_f1", "feature_position"]

    report = validate_experiment_config(config)

    missing = [i for i in report.issues if i.code == "FEATURE_COLUMNS_MISSING"]
    assert missing and "feature_position" in missing[0].message


def test_hft_derived_close_still_checks_feature_columns(tmp_path: Path):
    # Raw MBP-10 data has no close column; the derived-close shortcut must not
    # skip the env.feature_columns checks (#1637).
    rows = 20
    idx = pd.date_range("2024-01-01", periods=rows, freq="h")
    pd.DataFrame(
        {
            "bid_px_00": [100 + x * 0.01 for x in range(rows)],
            "ask_px_00": [100.02 + x * 0.01 for x in range(rows)],
            "bid_px_1": [99.9 + x * 0.01 for x in range(rows)],
        },
        index=idx,
    ).to_parquet(tmp_path / "lob.parquet")
    feat_cfg = _write_feature_config(
        tmp_path / "features.yaml",
        feature_type="column_value",
        name="hft_bid_px_1",
        domain="hft",
        params={"column": "bid_px_1"},
    )
    config = ExperimentConfig()
    config.data.data_path = str(tmp_path / "lob.parquet")
    config.data.feature_config = str(feat_cfg)
    config.data.train_size = 10
    config.data.validation_size = 5
    config.env.mode = "hft"
    config.env.price_column = "close"
    # feature_position is exempt only where the env supplies it (#1750).
    config.env.backend = "tradingenv"

    config.env.feature_columns = ["feature_hft_bid_px_1", "feature_position"]
    codes = {i.code for i in validate_experiment_config(config).issues}
    assert "PRICE_COLUMN_MISSING" not in codes
    assert "FEATURE_COLUMNS_MISSING" not in codes

    config.env.feature_columns = ["feature_hft_bid_px_1_typo"]
    codes = {i.code for i in validate_experiment_config(config).issues}
    assert "FEATURE_COLUMNS_MISSING" in codes

    config.env.feature_columns = ["feature_hft_bid_px_1", "ask_px_00"]
    codes = {i.code for i in validate_experiment_config(config).issues}
    assert "FEATURE_COLUMNS_NOT_FEATURE_PREFIXED" in codes


def test_pooled_split_feasibility_checks_every_file(tmp_path: Path):
    # Pooled training splits each file with the same train_size, so a short
    # second file must be reported, not just the first (#1630).
    long_path = _write_dataset(tmp_path / "AAA.parquet", rows=40)
    short_path = _write_dataset(tmp_path / "BBB.parquet", rows=12)
    feat_cfg = _write_feature_config(tmp_path / "features.yaml")
    config = ExperimentConfig()
    config.data.data_paths = [str(long_path), str(short_path)]
    config.data.feature_config = str(feat_cfg)
    config.data.train_size = 20
    config.data.validation_size = 5

    report = validate_experiment_config(config)

    errors = [i for i in report.issues if i.code == "TRAIN_SPLIT_INVALID"]
    assert len(errors) == 1
    assert "BBB.parquet" in errors[0].message


def test_missing_data_paths_and_val_data_paths_are_errors(tmp_path: Path):
    # Nothing downloads these files, so a typo is fatal and must block
    # training before the per-day build starts (#1634).
    data_path = _write_dataset(tmp_path / "AAA_2024-01-01.parquet")
    config = ExperimentConfig()
    config.data.data_paths = [str(data_path), str(tmp_path / "missing.parquet")]
    config.data.val_data_paths = [str(tmp_path / "AAA_2024-02-01_typo.parquet")]
    config.data.train_size = None

    report = validate_experiment_config(config)

    errors = {(i.code, i.severity.value) for i in report.issues}
    assert ("DATA_PATH_MISSING", "error") in errors
    assert ("VAL_DATA_PATH_MISSING", "error") in errors


def test_warmup_rows_not_below_train_size_is_error(tmp_path: Path):
    # Preparation rejects a warm-up that consumes the whole train split (#1639).
    data_path = _write_dataset(tmp_path / "data.parquet")
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.train_size = 10
    config.data.validation_size = 5
    config.data.warmup_rows = 10

    codes = {i.code for i in validate_experiment_config(config).issues}
    assert "WARMUP_ROWS_INVALID" in codes

    # One row left cannot be stepped either (#1857).
    config.data.warmup_rows = 9
    codes = {i.code for i in validate_experiment_config(config).issues}
    assert "WARMUP_ROWS_INVALID" in codes

    config.data.warmup_rows = 8
    codes = {i.code for i in validate_experiment_config(config).issues}
    assert "WARMUP_ROWS_INVALID" not in codes


@pytest.mark.parametrize(
    ("validation_size", "test_size", "code"),
    [(1, None, "VALIDATION_SPLIT_INVALID"), (5, 1, "TEST_SPLIT_INVALID")],
)
def test_one_row_eval_split_is_error(
    tmp_path: Path, validation_size: int, test_size: int | None, code: str
):
    # #1857: a one-row split passed validation, then failed on the first step.
    config = ExperimentConfig()
    config.data.data_path = str(_write_dataset(tmp_path / "data.parquet"))
    config.data.train_size = 10
    config.data.validation_size = validation_size
    config.data.test_size = test_size
    codes = {i.code for i in validate_experiment_config(config).issues}
    assert code in codes


def test_env_mode_shared_is_rejected(tmp_path: Path):
    # 'shared' is a feature domain; as a run mode it skipped every domain
    # check and the run was processed as MFT (#1636).
    with pytest.raises(ValueError, match=r"env\.mode"):
        ExperimentConfig.from_dict({"env": {"mode": "shared"}})

    data_path = _write_dataset(tmp_path / "data.parquet")
    feat_cfg = _write_feature_config(
        tmp_path / "features.yaml", name="hft_x", domain="hft"
    )
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.feature_config = str(feat_cfg)
    config.env.mode = "shared"

    codes = {i.code for i in validate_experiment_config(config).issues}
    assert "ENV_MODE_INVALID" in codes


def test_unsorted_dataset_index_is_error(tmp_path: Path):
    # #1858: rows out of time order passed config check.
    data_path = _write_dataset(tmp_path / "data.parquet")
    df = pd.read_parquet(data_path)
    df.iloc[[5, 6]] = df.iloc[[6, 5]].to_numpy()
    df.index = df.index[[*range(5), 6, 5, *range(7, len(df))]]
    df.to_parquet(data_path)
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.train_size = 10
    config.data.validation_size = 5
    codes = {i.code for i in validate_experiment_config(config).issues}
    assert "DATA_INDEX_UNSORTED" in codes


def test_non_positive_price_is_error(tmp_path: Path):
    # #1862: a zero close passed config check and crashed training later.
    data_path = _write_dataset(tmp_path / "data.parquet")
    df = pd.read_parquet(data_path)
    df.iloc[12, df.columns.get_loc("close")] = 0.0
    df.to_parquet(data_path)
    config = ExperimentConfig()
    config.data.data_path = str(data_path)
    config.data.train_size = 10
    config.data.validation_size = 5
    codes = {i.code for i in validate_experiment_config(config).issues}
    assert "DATA_PRICE_NON_POSITIVE" in codes
