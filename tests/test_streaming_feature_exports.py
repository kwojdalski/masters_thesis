"""Regression tests for the streaming feature-stats and correlation exports."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import (
    export_streaming_feature_correlations_to_thesis as corr,
)
from scripts import (
    export_streaming_feature_stats_to_thesis as stats,
)

_COLS = ["bid_px_00", "ask_px_00", "feature_hft_a", "feature_hft_b"]


def _write_shard(memmap_dir: Path, i: int, columns: list[str], n: int = 300) -> None:
    """Write one shard whose ``feature_hft_a`` is the next-step log return."""
    rng = np.random.default_rng(i)
    bid = 100 + np.cumsum(rng.normal(0, 0.01, n))
    ask = bid + 0.01
    logret = np.r_[np.diff(np.log((bid + ask) / 2)), 0.0]
    data = {
        "bid_px_00": bid,
        "ask_px_00": ask,
        "feature_hft_a": logret * 1e4,
        "feature_hft_b": rng.normal(size=n),
    }
    arr = np.column_stack([data[c] for c in columns]).astype(np.float32)
    memmap_dir.mkdir(parents=True, exist_ok=True)
    np.save(memmap_dir / f"{i}_train_data.npy", arr)
    np.save(memmap_dir / f"{i}_train_index.npy", np.arange(n, dtype=np.int64))
    (memmap_dir / f"{i}_columns.json").write_text(json.dumps(columns))


def _use_config(
    monkeypatch,
    module,
    tmp_path: Path,
    memmap_dir: Path,
    n_files: int,
    train_size: int | None = None,
    skip: int = 10,
) -> None:
    """Point ``module`` at a stub scenario config over ``memmap_dir``."""
    config = SimpleNamespace(
        data=SimpleNamespace(
            memmap_dir=str(memmap_dir),
            data_paths=[f"f{i}" for i in range(n_files)],
            train_size=train_size,
            val_data_paths=None,
            warmup_rows=0,
        ),
        env=SimpleNamespace(feature_columns=["feature_hft_a"]),
    )
    monkeypatch.setattr(module, "_load_config", lambda scenario: config)
    monkeypatch.setattr(
        "sys.argv",
        ["x", "s", "--skip", str(skip), "--thesis-results-root", str(tmp_path)],
    )


def test_correlations_refuse_mixed_column_layouts(tmp_path: Path, monkeypatch):
    """Issue #1576: shard indices must not be borrowed from shard 0's layout."""
    memmap_dir = tmp_path / "mm"
    _write_shard(memmap_dir, 0, _COLS)
    _write_shard(memmap_dir, 1, [*_COLS[:2], "feature_hft_b", "feature_hft_a"])
    _use_config(monkeypatch, corr, tmp_path, memmap_dir, n_files=2)
    with pytest.raises(SystemExit, match=r"1_train_data\.npy has a different column"):
        corr.main()


def _leftover_dir(tmp_path: Path) -> Path:
    """Two configured shards plus a leftover third one shifted by +50."""
    memmap_dir = tmp_path / "mm"
    for i in range(3):
        _write_shard(memmap_dir, i, _COLS)
    arr = np.load(memmap_dir / "2_train_data.npy")
    arr[:, 2] += 50.0
    np.save(memmap_dir / "2_train_data.npy", arr)
    return memmap_dir


def test_stats_use_only_the_training_shards_and_rows(tmp_path: Path, monkeypatch):
    """Issue #1577: leftover shards and rows past train_size are not trained on."""
    import pandas as pd

    memmap_dir = _leftover_dir(tmp_path)
    # Rows past train_size are another config's data; make them stand out.
    for i in range(2):
        arr = np.load(memmap_dir / f"{i}_train_data.npy")
        arr[200:, 2] = 1e6
        np.save(memmap_dir / f"{i}_train_data.npy", arr)
    _use_config(monkeypatch, stats, tmp_path, memmap_dir, n_files=2, train_size=200)
    assert stats.main() == 0
    df = pd.read_csv(next(tmp_path.rglob("feature_stats.csv"))).set_index("feature")
    assert df.loc["feature_hft_a", "max"] < 10


def test_correlations_use_only_the_training_shards(tmp_path: Path, monkeypatch):
    """Issue #1577: a leftover shard must not enter the correlation table."""
    import pandas as pd

    memmap_dir = _leftover_dir(tmp_path)
    # Pure noise in the leftover shard's signal column drags the correlation
    # well below 1 if the shard is read.
    arr = np.load(memmap_dir / "2_train_data.npy")
    arr[:, 2] = np.random.default_rng(9).normal(size=arr.shape[0]) * 1e3
    np.save(memmap_dir / "2_train_data.npy", arr)
    _use_config(monkeypatch, corr, tmp_path, memmap_dir, n_files=2)
    assert corr.main() == 0
    df = pd.read_csv(next(tmp_path.rglob("correlations.csv"))).set_index("feature")
    assert df.loc["feature_hft_a", "pearson"] > 0.99


@pytest.mark.parametrize("module", [stats, corr])
def test_negative_skip_is_rejected(tmp_path: Path, monkeypatch, module):
    """Issue #1581: --skip=-1 kept only the last row of each shard."""
    memmap_dir = tmp_path / "mm"
    _write_shard(memmap_dir, 0, _COLS)
    _use_config(monkeypatch, module, tmp_path, memmap_dir, n_files=1, skip=-1)
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    assert not list(tmp_path.rglob("*.csv"))
