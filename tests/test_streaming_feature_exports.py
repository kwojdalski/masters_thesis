"""Regression tests for the streaming feature-stats and correlation exports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import (
    export_streaming_feature_correlations_to_thesis as corr,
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


def test_correlations_refuse_mixed_column_layouts(tmp_path: Path, monkeypatch):
    """Issue #1576: shard indices must not be borrowed from shard 0's layout."""
    memmap_dir = tmp_path / "mm"
    _write_shard(memmap_dir, 0, _COLS)
    _write_shard(memmap_dir, 1, [*_COLS[:2], "feature_hft_b", "feature_hft_a"])
    monkeypatch.setattr(corr, "_memmap_dir", lambda scenario: memmap_dir)
    monkeypatch.setattr(
        "sys.argv", ["x", "s", "--skip", "10", "--thesis-results-root", str(tmp_path)]
    )
    with pytest.raises(SystemExit, match="shard 1 has a different column layout"):
        corr.main()
