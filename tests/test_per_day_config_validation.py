"""Per-day config validation and warm-up handling (#1510, #1511, #1513)."""

from pathlib import Path

import pandas as pd
import pytest
from loguru import logger
from omegaconf import OmegaConf

from trading_rl.data.preparation import _build_per_day_splits


def _per_day_config(tmp_path: Path, val_paths: list[str], **data) -> object:
    train = [str(tmp_path / "AAPL" / "AAPL_2026-02-25_x.parquet")]
    return OmegaConf.create(
        {
            "seed": 0,
            "data": {
                "data_paths": train,
                "val_data_paths": val_paths,
                "data_path": train[0],
                "memmap_dir": None,
                "n_workers": 1,
                "warmup_rows": 0,
                **data,
            },
            "env": {"backend": "tradingenv", "mode": "mft"},
            "logging": {"log_dir": str(tmp_path / "log")},
        }
    )


def test_two_val_files_for_one_symbol_are_rejected(tmp_path: Path) -> None:
    val = [
        str(tmp_path / "AAPL" / "AAPL_2026-03-02_x.parquet"),
        str(tmp_path / "AAPL" / "AAPL_2026-03-03_x.parquet"),
    ]
    cfg = _per_day_config(tmp_path, val)
    with pytest.raises(ValueError, match="more than one file for symbol 'AAPL'"):
        _build_per_day_splits(cfg, logger, cfg.data.data_paths, val, None)


def test_null_warmup_rows_means_no_warmup_skip() -> None:
    from trading_rl.data.preparation import _apply_warmup_skip

    df = pd.DataFrame({"a": range(10)})
    assert len(_apply_warmup_skip(df, None, logger)) == 10
    assert len(_apply_warmup_skip(df, 3, logger)) == 7


@pytest.mark.parametrize("value", [-200, 0])
def test_per_day_rejects_non_positive_max_rows_per_file(
    tmp_path: Path, value: int
) -> None:
    val = [str(tmp_path / "AAPL" / "AAPL_2026-03-02_x.parquet")]
    cfg = _per_day_config(tmp_path, val, max_rows_per_file=value)
    with pytest.raises(ValueError, match="max_rows_per_file must be greater"):
        _build_per_day_splits(cfg, logger, cfg.data.data_paths, val, None)


def test_config_rejects_non_positive_max_rows_per_file() -> None:
    from trading_rl.config import ExperimentConfig, _validate_experiment_config

    cfg = ExperimentConfig()
    cfg.data.max_rows_per_file = -5
    with pytest.raises(ValueError, match="max_rows_per_file"):
        _validate_experiment_config(cfg, check_run_length=False)


def test_val_data_paths_without_data_paths_is_rejected(tmp_path: Path) -> None:
    """Issue #1599: the single-file path ignored val files without a warning."""
    from trading_rl.config import ExperimentConfig
    from trading_rl.data.cache import _expected_cached_split_rows
    from trading_rl.data.preparation import build_prepared_dataset

    with pytest.raises(ValueError, match=r"val_data_paths requires data\.data_paths"):
        ExperimentConfig.from_yaml(
            "src/configs/scenarios/aapl_minimal/train.yaml",
            ["data.data_paths=null", "data.val_data_paths=[x.parquet]"],
        )

    cfg = _per_day_config(tmp_path, ["AAPL_2026-03-02_x.parquet"], data_paths=None)
    with pytest.raises(ValueError, match=r"val_data_paths requires data\.data_paths"):
        build_prepared_dataset(cfg, logger)
    # The cache row checks follow the builder: this is not per-day mode.
    cfg.data.train_size = 100
    assert _expected_cached_split_rows(cfg, None)["train"] == 100
