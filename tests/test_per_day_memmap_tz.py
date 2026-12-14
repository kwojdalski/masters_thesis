"""Per-day memmap runs with tz-aware raw data (#1509)."""

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from omegaconf import OmegaConf

from trading_rl.data.preparation import (
    _train_sample_from_memmap,
    build_prepared_dataset,
)
from trading_rl.data_loading import save_symbol_memmap


def _write_day(path: Path, start: str, seed: int, n: int = 400) -> None:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="1s", tz="UTC")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    df = pd.DataFrame(
        {
            "open": c,
            "high": c * (1 + rng.uniform(0, 1e-3, n)),
            "low": c * (1 - rng.uniform(0, 1e-3, n)),
            "close": c,
            "volume": rng.integers(1, 100, n).astype(float),
        },
        index=idx,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def test_train_sample_takes_the_requested_time_zone(tmp_path: Path) -> None:
    idx = pd.date_range("2026-02-25 14:30", periods=5, freq="1s", tz="UTC")
    df = pd.DataFrame({"close": np.arange(5.0)}, index=idx)
    mp = save_symbol_memmap(df, tmp_path, "0")

    assert _train_sample_from_memmap(mp).index.tz is None
    aware = _train_sample_from_memmap(mp, tz="UTC")
    assert str(aware.index.tz) == "UTC"
    assert aware.index.equals(idx)


def test_per_day_memmap_build_with_tz_aware_data(tmp_path: Path) -> None:
    train, val = [], []
    for k, sym in enumerate(["AAPL", "MSFT"]):
        for day in ("25", "26"):
            p = tmp_path / sym / f"{sym}_2026-02-{day}_x.parquet"
            _write_day(p, f"2026-02-{day} 14:30", seed=10 * k + int(day))
            train.append(str(p))
        p = tmp_path / sym / f"{sym}_2026-03-02_x.parquet"
        _write_day(p, "2026-03-02 14:30", seed=100 + k)
        val.append(str(p))
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "data": {
                "data_paths": train,
                "val_data_paths": val,
                "data_path": train[0],
                "train_size": None,
                "validation_size": None,
                "test_size": None,
                "memmap_dir": str(tmp_path / "mm"),
                "prepared_data_dir": str(tmp_path / "prep"),
                "lazy_load": True,
                "feature_cache_dir": None,
                "n_workers": 1,
                "warmup_rows": 50,
            },
            "env": {"backend": "tradingenv", "mode": "mft"},
            "logging": {"log_dir": str(tmp_path / "log")},
        }
    )

    dataset = build_prepared_dataset(cfg, logger)

    assert len(dataset.train_df) > 0
    assert dataset.train_df.index.tz == dataset.val_df.index.tz
