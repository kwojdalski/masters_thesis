"""Per-day feature cache key follows FORMULA_VERSION (#971)."""

from pathlib import Path

import numpy as np
import pandas as pd

from trading_rl.data.preparation import _per_symbol_worker, _WorkerArgs
from trading_rl.features.registry import FeatureRegistry


def _bump_formula(monkeypatch, feature_type: str) -> None:
    cls = FeatureRegistry._registry[feature_type]
    monkeypatch.setattr(
        cls, "FORMULA_VERSION", getattr(cls, "FORMULA_VERSION", 1) + 1, raising=False
    )


def test_per_day_feature_cache_follows_formula_version(
    tmp_path: Path, monkeypatch
) -> None:
    raw = tmp_path / "day.parquet"
    rng = np.random.default_rng(0)
    pd.DataFrame(
        {"close": 100 + rng.normal(size=60).cumsum()},
        index=pd.date_range("2024-01-02", periods=60, freq="s"),
    ).to_parquet(raw)
    cache_dir = tmp_path / "feature_cache"

    def run() -> None:
        _per_symbol_worker(
            _WorkerArgs(
                symbol="A",
                train_indices=[0],
                train_paths_sym=[str(raw)],
                val_path=None,
                val_index=None,
                feature_config=None,
                feature_configs=[
                    {
                        "name": "rsi",
                        "feature_type": "rsi",
                        "params": {"period": 5},
                        "normalize": False,
                    }
                ],
                mode="standard",
                backend="tradingenv",
                filter_lob_levels=None,
                max_rows_per_file=None,
                warmup_rows=0,
                memmap_dir_str=None,
                tmp_dir_str=str(tmp_path),
                worker_idx=0,
                n_workers_total=1,
                feature_cache_dir_str=str(cache_dir),
            )
        )

    run()
    assert len(list(cache_dir.glob("*/full.parquet"))) == 1
    _bump_formula(monkeypatch, "rsi")
    run()
    assert len(list(cache_dir.glob("*/full.parquet"))) == 2
