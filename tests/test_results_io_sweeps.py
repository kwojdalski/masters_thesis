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
        json.dumps({"test": {"metrics": {"total_return": total_return}}})
    )


def test_stale_seed_dirs_from_an_earlier_sweep_are_excluded(tmp_path):
    for seed in range(42, 47):
        _write_seed(tmp_path, seed, -0.5)
    for seed in range(42, 45):
        _write_seed(tmp_path, seed, 0.1)
    (tmp_path / SEED_SWEEP_MANIFEST).write_text(json.dumps({"seeds": [42, 43, 44]}))

    entry = load_run_entry(tmp_path, "test")

    assert entry.n_seeds == 3
    assert abs(entry.entry["metrics"]["total_return"] - 0.1) < 1e-12


def test_seed_dirs_without_a_manifest_are_all_used(tmp_path):
    for seed in (1, 2):
        _write_seed(tmp_path, seed, float(seed))
    entry = load_run_entry(tmp_path, "test")
    assert entry.n_seeds == 2


def test_newer_group_without_the_split_does_not_hide_the_test_group(tmp_path):
    """#1379: a later train-only evaluate in pooled_<name> dropped the arm."""
    import os

    run = tmp_path / "scen"
    run.mkdir()
    (run / "results.json").write_text(
        json.dumps({"test": {"metrics": {"total_return": 0.3}}})
    )
    os.utime(run / "results.json", (1000, 1000))
    pooled = tmp_path / "pooled_scen"
    pooled.mkdir()
    (pooled / "results.json").write_text(
        json.dumps({"train": {"metrics": {"total_return": 9}}})
    )
    os.utime(pooled / "results.json", (2000, 2000))

    assert load_run_entry(run, "test").entry == {"metrics": {"total_return": 0.3}}
    assert load_run_entry(run, "train").entry == {"metrics": {"total_return": 9}}


def test_training_double_underscore_key_names_the_symbol(tmp_path):
    from cli.commands.collect_results_command import _symbol_from_split_key
    from trading_rl.evaluation.results_io import load_split_entry

    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            {
                "val__AAPL": {"metrics": {"x": 1.0}},
                "val__MSFT": {"metrics": {"x": 3.0}},
            }
        )
    )
    entry = load_split_entry(path, "val")
    assert entry.symbols == ["AAPL", "MSFT"]
    assert _symbol_from_split_key("val__AAPL") == "AAPL"
    assert _symbol_from_split_key("test_AAPL") == "AAPL"


def test_training_written_results_are_not_labelled_pooled(tmp_path):
    """#1373: a training-written bare entry covers the first file only."""
    from trading_rl.evaluation.results_io import load_split_entry

    results = tmp_path / "results.json"
    results.write_text(json.dumps({"test": {"metrics": {"total_return": 0.1}}}))
    assert load_split_entry(results, "test").label == "pooled"
    (tmp_path / "results.json.meta.json").write_text(
        json.dumps({"generator": "pipeline/experiment_runner.py"})
    )
    entry = load_split_entry(results, "test")
    assert entry.kind == "training"
    assert "first file" in entry.label


def test_metrics_less_pooled_entry_falls_through_to_per_symbol(tmp_path):
    """#1476: `evaluate --only plots` leaves a pooled entry with no metrics."""
    from trading_rl.evaluation.results_io import load_split_entry

    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            {
                "test": {"plots": {}},
                "test_AAPL": {"metrics": {"total_return": 0.2}},
                "test_MSFT": {"metrics": {"total_return": 0.4}},
                "test_NVDA": {"plots": {}},
            }
        )
    )

    entry = load_split_entry(path, "test")

    assert entry.kind == "per_symbol"
    assert entry.symbols == ["AAPL", "MSFT"]
    assert abs(entry.entry["metrics"]["total_return"] - 0.3) < 1e-12
