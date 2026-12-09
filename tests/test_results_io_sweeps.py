"""results_io seed-sweep selection (#962) and per-symbol key parsing (#1036)."""

import json
from pathlib import Path

from trading_rl.evaluation.results_io import (
    SEED_SWEEP_MANIFEST,
    load_run_entry,
)


def _write_seed(root: Path, seed: int, total_return: float) -> None:
    d = root / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(
        json.dumps({"test": {"total_return": total_return}})
    )


def test_stale_seed_dirs_from_an_earlier_sweep_are_excluded(tmp_path):
    for seed in range(42, 47):
        _write_seed(tmp_path, seed, -0.5)
    for seed in range(42, 45):
        _write_seed(tmp_path, seed, 0.1)
    (tmp_path / SEED_SWEEP_MANIFEST).write_text(json.dumps({"seeds": [42, 43, 44]}))

    entry = load_run_entry(tmp_path, "test")

    assert entry.n_seeds == 3
    assert abs(entry.entry["total_return"] - 0.1) < 1e-12


def test_seed_dirs_without_a_manifest_are_all_used(tmp_path):
    for seed in (1, 2):
        _write_seed(tmp_path, seed, float(seed))
    entry = load_run_entry(tmp_path, "test")
    assert entry.n_seeds == 2
