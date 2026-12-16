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


def test_val_file_listed_as_training_day_is_rejected(tmp_path: Path) -> None:
    """Issue #1602: memmap mode trained on the val day without any error."""
    val = [str(tmp_path / "AAPL" / "AAPL_2026-03-02_x.parquet")]
    cfg = _per_day_config(tmp_path, val)
    with pytest.raises(ValueError, match="share files"):
        _build_per_day_splits(cfg, logger, [*cfg.data.data_paths, *val], val, None)


@pytest.mark.parametrize("tz", [None, "America/New_York"])
def test_training_memmap_after_val_start_is_rejected(tmp_path: Path, tz) -> None:
    """Issue #1602: every training day must end before its val file starts."""
    import numpy as np

    from trading_rl.data.preparation import _check_memmaps_precede_val
    from trading_rl.data_loading import save_symbol_memmap

    def frame(day: str) -> pd.DataFrame:
        index = pd.date_range(f"{day} 14:30", periods=5, freq="s", tz=tz)
        return pd.DataFrame({"x": np.arange(5.0)}, index=index)

    val_p = tmp_path / "val.parquet"
    frame("2026-03-02").to_parquet(val_p)
    val_paths = ["AAPL_2026-03-02_x.parquet"]
    halves = [{"val": val_p, "test": val_p}]
    early = save_symbol_memmap(frame("2026-02-25"), tmp_path, "0", symbol="AAPL")
    late = save_symbol_memmap(frame("2026-03-03"), tmp_path, "1", symbol="AAPL")
    other = save_symbol_memmap(frame("2026-03-03"), tmp_path, "2", symbol="MSFT")

    _check_memmaps_precede_val([early, other], val_paths, halves)
    with pytest.raises(ValueError, match="not before its val file"):
        _check_memmaps_precede_val([early, late], val_paths, halves)


def test_null_n_workers_means_auto() -> None:
    """Issue #1601: n_workers null crashed with a TypeError."""
    import os

    from trading_rl.data.preparation import _resolve_n_workers

    auto = min(3, os.cpu_count() or 1)
    assert _resolve_n_workers(None, 3) == auto
    assert _resolve_n_workers(0, 3) == auto
    assert _resolve_n_workers(2, 3) == 2
    assert _resolve_n_workers(8, 3) == 3


@pytest.mark.parametrize(
    "override",
    ["data.test_size=-100", "data.test_size=0", "data.validation_size=0"],
)
def test_non_positive_split_sizes_are_rejected_at_load(override: str) -> None:
    """Issue #1598: a cache hit sliced iloc[:-100] instead of failing."""
    from trading_rl.config import ExperimentConfig

    with pytest.raises(ValueError, match="must be > 0"):
        ExperimentConfig.from_yaml(
            "src/configs/scenarios/aapl_minimal/train.yaml", [override]
        )


def test_multi_file_without_memmap_dir_is_rejected_on_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1758: a cache hit without memmaps trained on one day only."""
    from trading_rl.data import preparation

    val = [str(tmp_path / "AAPL" / "AAPL_2026-03-02_x.parquet")]
    cfg = _per_day_config(
        tmp_path,
        val,
        lazy_load=True,
        prepared_data_dir=str(tmp_path / "prepared"),
    )
    cfg.data.data_paths = [
        str(tmp_path / "AAPL" / "AAPL_2026-02-25_x.parquet"),
        str(tmp_path / "AAPL" / "AAPL_2026-02-26_x.parquet"),
    ]

    def cache_hit(*args, **kwargs) -> bool:
        raise AssertionError("cache must not be consulted without memmap_dir")

    monkeypatch.setattr(preparation, "_prepared_cache_compatible", cache_hit)
    with pytest.raises(ValueError, match=r"requires data\.memmap_dir"):
        preparation.build_prepared_dataset(cfg, logger)


def test_null_train_size_requires_per_day_mode() -> None:
    """Issue #1759: train_size null crashed with a TypeError outside per-day mode."""
    from trading_rl.config import ExperimentConfig
    from trading_rl.data.preparation import PrepareDataConfig, _split_bounds

    scenario = "src/configs/scenarios/aapl_minimal/train.yaml"
    with pytest.raises(ValueError, match=r"data\.train_size is required"):
        ExperimentConfig.from_yaml(
            scenario, ["data.train_size=null", "data.val_data_paths=null"]
        )
    # Per-day mode still accepts null: the whole training file is used.
    cfg = ExperimentConfig.from_yaml(scenario, ["data.train_size=null"])
    assert cfg.data.train_size is None

    with pytest.raises(ValueError, match=r"data\.train_size is required"):
        _split_bounds(PrepareDataConfig(train_size=None), 1000)


def test_repeated_training_file_is_rejected(tmp_path: Path) -> None:
    """Issue #1760: a repeated day was streamed and fitted twice."""
    from trading_rl.data.preparation import build_prepared_dataset

    val = [str(tmp_path / "AAPL" / "AAPL_2026-03-02_x.parquet")]
    day = str(tmp_path / "AAPL" / "AAPL_2026-02-25_x.parquet")
    other = str(tmp_path / "AAPL" / "AAPL_2026-02-26_x.parquet")
    cfg = _per_day_config(tmp_path, val, memmap_dir=str(tmp_path / "mm"))
    # The second spelling resolves to the same file.
    cfg.data.data_paths = [
        day,
        other,
        str(tmp_path / "AAPL" / ".." / "AAPL" / Path(day).name),
    ]
    with pytest.raises(ValueError, match="same file more than once"):
        build_prepared_dataset(cfg, logger)
