"""Regression tests for the per-day worker's positive-price check (#1957)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_rl.data.preparation import _per_symbol_worker, _WorkerArgs
from trading_rl.features import create_default_pipeline


def _write_day(path: Path, day: str, bad_row: int | None = None) -> str:
    n = 120
    close = 100.0 + np.sin(np.arange(n) / 5.0)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(n, 1000.0),
        },
        index=pd.date_range(day, periods=n, freq="1min"),
    )
    if bad_row is not None:
        df.iloc[bad_row, df.columns.get_loc("close")] = -1.0
    df.to_parquet(path)
    return str(path)


def _args(tmp_path: Path, train_paths: list[str], val_path: str) -> _WorkerArgs:
    configs = [asdict(fc) for fc in create_default_pipeline().feature_configs]
    return _WorkerArgs(
        symbol="AAA",
        train_indices=list(range(len(train_paths))),
        train_paths_sym=train_paths,
        val_path=val_path,
        val_index=0,
        feature_config=None,
        feature_configs=configs,
        mode="mft",
        backend="gym_trading_env",
        filter_lob_levels=None,
        max_rows_per_file=None,
        warmup_rows=0,
        memmap_dir_str=None,
        tmp_dir_str=str(tmp_path),
        worker_idx=1,
        n_workers_total=1,
        feature_cache_dir_str=None,
        price_columns=("close",),
    )


def test_worker_rejects_non_positive_price_on_a_later_training_day(tmp_path):
    """Only the sample day was validated; other days reached the env unchecked."""
    day1 = _write_day(tmp_path / "AAA_2024-01-02_x.parquet", "2024-01-02")
    day2 = _write_day(tmp_path / "AAA_2024-01-03_x.parquet", "2024-01-03", 50)
    val = _write_day(tmp_path / "AAA_2024-01-04_x.parquet", "2024-01-04")

    with pytest.raises(ValueError, match=r"AAA_2024-01-03_x\.parquet.*non-positive"):
        _per_symbol_worker(_args(tmp_path, [day1, day2], val))


def test_worker_rejects_non_positive_price_in_the_val_file(tmp_path):
    day1 = _write_day(tmp_path / "AAA_2024-01-02_x.parquet", "2024-01-02")
    val = _write_day(tmp_path / "AAA_2024-01-04_x.parquet", "2024-01-04", 100)

    with pytest.raises(ValueError, match=r"AAA_2024-01-04_x\.parquet.*non-positive"):
        _per_symbol_worker(_args(tmp_path, [day1], val))


def test_worker_accepts_positive_prices(tmp_path):
    day1 = _write_day(tmp_path / "AAA_2024-01-02_x.parquet", "2024-01-02")
    val = _write_day(tmp_path / "AAA_2024-01-04_x.parquet", "2024-01-04")

    symbol, train_results, val_entry, _, _ = _per_symbol_worker(
        _args(tmp_path, [day1], val)
    )
    assert symbol == "AAA"
    assert len(train_results) == 1
    assert val_entry is not None
