"""Per-day episodes start their trend at 1.0 after the warm-up skip (#1879)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_rl.data.preparation import _per_symbol_worker, _WorkerArgs


def _day(date: str, start: float) -> pd.DataFrame:
    idx = pd.date_range(f"{date} 14:30", periods=200, freq="1min", tz="UTC")
    close = start * np.exp(np.cumsum(np.full(200, 0.001)))
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=idx,
    )


@pytest.mark.parametrize("warmup_rows", [0, 30])
def test_per_day_episodes_start_trend_at_one(tmp_path: Path, warmup_rows: int) -> None:
    train_path = tmp_path / "AAA_2024-01-02.parquet"
    val_path = tmp_path / "AAA_2024-01-03.parquet"
    _day("2024-01-02", 100.0).to_parquet(train_path)
    _day("2024-01-03", 120.0).to_parquet(val_path)
    work = tmp_path / "work"
    work.mkdir()
    args = _WorkerArgs(
        symbol="AAA",
        train_indices=[0],
        train_paths_sym=[str(train_path)],
        val_path=str(val_path),
        val_index=0,
        feature_config=None,
        feature_configs=[
            {"name": "trend", "feature_type": "trend", "normalize": False}
        ],
        mode="mft",
        backend="gym_trading_env.discrete",
        filter_lob_levels=None,
        max_rows_per_file=None,
        warmup_rows=warmup_rows,
        memmap_dir_str=None,
        tmp_dir_str=str(work),
        worker_idx=0,
        n_workers_total=1,
        feature_cache_dir_str=None,
    )

    _, train_results, val_entry, _, _ = _per_symbol_worker(args)

    train = pd.read_parquet(train_results[0][1]["train_parquet"])
    val = pd.read_parquet(val_entry["val"])
    test = pd.read_parquet(val_entry["test"])
    for episode in (train, val, test):
        assert episode["feature_trend"].iloc[0] == pytest.approx(1.0)
