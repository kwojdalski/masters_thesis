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


def test_newer_group_without_the_split_does_not_hide_the_test_group(tmp_path):
    """#1379: a later train-only evaluate in pooled_<name> dropped the arm."""
    import os

    run = tmp_path / "scen"
    run.mkdir()
    (run / "results.json").write_text(json.dumps({"test": {"total_return": 0.3}}))
    os.utime(run / "results.json", (1000, 1000))
    pooled = tmp_path / "pooled_scen"
    pooled.mkdir()
    (pooled / "results.json").write_text(json.dumps({"train": {"total_return": 9}}))
    os.utime(pooled / "results.json", (2000, 2000))

    assert load_run_entry(run, "test").entry == {"total_return": 0.3}
    assert load_run_entry(run, "train").entry == {"total_return": 9}


def test_newer_unrelated_seed_does_not_change_the_selected_test_group(tmp_path):
    import os

    _write_seed(tmp_path, 1, -0.1)
    _write_seed(tmp_path, 2, 0.0)
    seed_test = tmp_path / "seed_1" / "results.json"
    seed_train = tmp_path / "seed_2" / "results.json"
    seed_train.write_text(json.dumps({"train": {"total_return": 0.9}}))
    standalone = tmp_path / "results.json"
    standalone.write_text(json.dumps({"test": {"total_return": 0.3}}))
    for path, timestamp in ((seed_test, 1000), (standalone, 2000), (seed_train, 3000)):
        os.utime(path, (timestamp, timestamp))

    assert load_run_entry(tmp_path, "test").entry == {"total_return": 0.3}
    assert load_run_entry(tmp_path, "train").entry == {"total_return": 0.9}


def test_training_double_underscore_key_names_the_symbol(tmp_path):
    from cli.commands.collect_results_command import _symbol_from_split_key
    from trading_rl.evaluation.results_io import load_split_entry

    path = tmp_path / "results.json"
    path.write_text(json.dumps({"val__AAPL": {"x": 1.0}, "val__MSFT": {"x": 3.0}}))
    entry = load_split_entry(path, "val")
    assert entry.symbols == ["AAPL", "MSFT"]
    assert _symbol_from_split_key("val__AAPL") == "AAPL"
    assert _symbol_from_split_key("test_AAPL") == "AAPL"


def test_training_written_results_are_not_labelled_pooled(tmp_path):
    """#1373: a training-written bare entry covers the first file only."""
    from trading_rl.evaluation.results_io import load_split_entry

    results = tmp_path / "results.json"
    results.write_text(json.dumps({"test": {"total_return": 0.1}}))
    assert load_split_entry(results, "test").label == "pooled"
    (tmp_path / "results.json.meta.json").write_text(
        json.dumps({"generator": "pipeline/experiment_runner.py"})
    )
    entry = load_split_entry(results, "test")
    assert entry.kind == "training"
    assert "first file" in entry.label
