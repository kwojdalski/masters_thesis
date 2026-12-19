"""results_io seed-sweep selection (#962) and per-symbol key parsing (#1036)."""

import json
from pathlib import Path

import pytest

from trading_rl.evaluation.results_io import (
    SEED_SWEEP_MANIFEST,
    load_run_entry,
    load_seed_entries,
    metric_distribution,
    summarize_seed_metrics,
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


def test_newer_unrelated_seed_does_not_change_the_selected_test_group(tmp_path):
    import os

    _write_seed(tmp_path, 1, -0.1)
    _write_seed(tmp_path, 2, 0.0)
    seed_test = tmp_path / "seed_1" / "results.json"
    seed_train = tmp_path / "seed_2" / "results.json"
    seed_train.write_text(json.dumps({"train": {"metrics": {"total_return": 0.9}}}))
    standalone = tmp_path / "results.json"
    standalone.write_text(json.dumps({"test": {"metrics": {"total_return": 0.3}}}))
    for path, timestamp in ((seed_test, 1000), (standalone, 2000), (seed_train, 3000)):
        os.utime(path, (timestamp, timestamp))

    assert load_run_entry(tmp_path, "test").entry == {"metrics": {"total_return": 0.3}}
    assert load_run_entry(tmp_path, "train").entry == {"metrics": {"total_return": 0.9}}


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


def _write_mixed_arm(root: Path) -> None:
    """Seed 1 training-written (first file), seed 2 a per-symbol evaluate."""
    s1 = root / "seed_1"
    s1.mkdir(parents=True)
    (s1 / "results.json").write_text(
        json.dumps({"test": {"metrics": {"total_return": 0.1}}})
    )
    (s1 / "results.json.meta.json").write_text(
        json.dumps({"generator": "pipeline/experiment_runner.py"})
    )
    s2 = root / "seed_2"
    s2.mkdir(parents=True)
    (s2 / "results.json").write_text(
        json.dumps(
            {
                f"test_{sym}": {"metrics": {"total_return": -0.3}}
                for sym in ("AAPL", "MSFT")
            }
        )
    )


def test_seeds_on_different_bases_are_flagged_mixed(tmp_path):
    """Issue #1585: the first seed's basis stood for all of them."""
    from trading_rl.evaluation.results_io import basis_warning

    mixed = tmp_path / "mixed"
    _write_mixed_arm(mixed)
    clean = tmp_path / "clean"
    for seed in (1, 2):
        _write_seed(clean, seed, 0.1)

    entry = load_run_entry(mixed, "test")
    assert entry.kind == "mixed"
    assert entry.n_seeds == 2
    assert "mean(2)" in entry.label and "train-eval" in entry.label
    assert basis_warning([entry, load_run_entry(clean, "test")])
    # A mixed row is flagged even with nothing to compare it against.
    assert basis_warning([entry])


def test_h3_seeds_on_different_bases_are_flagged_mixed(tmp_path):
    """Issue #1585: the h3 report took loaded[0]'s basis the same way."""
    from scripts import h3_feature_sensitivity_report as h3

    _write_mixed_arm(tmp_path)
    _, _, n_seeds, basis, _ = h3.load_metrics_with_seeds(tmp_path, "test")
    assert n_seeds == 2
    assert basis.kind == "mixed"


def test_seed_entries_are_returned_per_seed_in_numeric_order(tmp_path):
    for seed, value in ((100, 3.0), (42, 1.0), (99, 2.0)):
        _write_seed(tmp_path, seed, value)

    pairs = load_seed_entries(tmp_path, "test")

    assert [label for label, _ in pairs] == ["42", "99", "100"]
    assert [e.entry["metrics"]["total_return"] for _, e in pairs] == [1.0, 2.0, 3.0]


def test_metric_distribution_matches_a_hand_computed_t_interval():
    dist = metric_distribution([1.0, 2.0, 3.0, 4.0, None, float("nan"), "x"])

    assert dist["n"] == 4
    assert dist["mean"] == pytest.approx(2.5)
    assert dist["std"] == pytest.approx(1.2909944487358056)
    assert (dist["min"], dist["max"]) == (1.0, 4.0)
    # t(0.975, 3) = 3.182446305284263
    half = 3.182446305284263 * 1.2909944487358056 / 2.0
    assert dist["ci_low"] == pytest.approx(2.5 - half)
    assert dist["ci_high"] == pytest.approx(2.5 + half)


def test_metric_distribution_of_one_value_has_no_dispersion():
    dist = metric_distribution([0.3])
    assert dist["n"] == 1 and dist["mean"] == 0.3
    assert dist["std"] is None and dist["ci_low"] is None and dist["ci_high"] is None
    assert metric_distribution([])["mean"] is None


def test_summarize_seed_metrics_skips_non_numeric_fields():
    summary = summarize_seed_metrics(
        {"1": {"a": 1.0, "label": "x"}, "2": {"a": 3.0, "label": "y"}}
    )
    assert list(summary) == ["a"]
    assert summary["a"]["mean"] == 2.0 and summary["a"]["n"] == 2


def test_seed_mean_drops_a_metric_missing_in_any_seed(tmp_path):
    """#1752: a metric finite in one seed only was labelled as the N-seed mean."""
    for seed, pf in ((1, 1.1), (2, None), (3, float("nan"))):
        d = tmp_path / f"seed_{seed}"
        d.mkdir()
        (d / "results.json").write_text(
            json.dumps(
                {
                    "test": {
                        "metrics": {"sharpe_ratio": float(seed), "profit_factor": pf},
                        "benchmarks": {"buy_and_hold": {"sharpe_ratio": 0.5}},
                    }
                }
            )
        )

    entry = load_run_entry(tmp_path, "test")

    assert entry.n_seeds == 3
    assert entry.entry["metrics"] == {"sharpe_ratio": 2.0}
    assert entry.entry["benchmarks"] == {"buy_and_hold": {"sharpe_ratio": 0.5}}


@pytest.mark.parametrize("training_first", [True, False])
def test_both_spellings_of_a_symbol_count_once_2008(tmp_path, training_first):
    """Evaluate's test_A wins over training's test__A, in reports and export."""
    from scripts.export_eval_to_thesis import _aggregate_split_metrics
    from trading_rl.evaluation.results_io import load_split_entry

    data = {
        "test__A": {"metrics": {"x": 9.0}},
        "test_A": {"metrics": {"x": 1.0}},
        "test_B": {"metrics": {"x": 3.0}},
    }
    if not training_first:
        data = dict(reversed(data.items()))
    path = tmp_path / "results.json"
    path.write_text(json.dumps(data))

    entry = load_split_entry(path, "test")
    assert entry.symbols == ["A", "B"]
    assert entry.entry["metrics"]["x"] == 2.0
    metrics, _, keys = _aggregate_split_metrics(data)
    assert metrics["x"] == 2.0
    assert keys == ["test_A", "test_B"]


@pytest.mark.parametrize("manifest", ['{"seeds": [4', "{}", "[42]", '{"seeds": "42"}'])
def test_malformed_sweep_manifest_is_an_error_2015(tmp_path, manifest):
    """Falling back to every seed dir would average stale seeds in."""
    _write_seed(tmp_path, 42, 0.1)
    (tmp_path / SEED_SWEEP_MANIFEST).write_text(manifest)
    with pytest.raises(ValueError, match="malformed seed sweep manifest"):
        load_run_entry(tmp_path, "test")


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([float("inf"), float("inf")], None),  # #2060
        ([float("nan"), float("-inf")], None),  # #2060
        ([1e308, 1e308], 1e308),  # #2061
        ([1.0, 2.0], 1.5),
        (["x", "y"], "x"),
    ],
)
@pytest.mark.parametrize("require_all", [True, False])
def test_mean_numeric_is_finite_or_none(values, expected, require_all):
    from trading_rl.evaluation.results_io import _mean_numeric

    assert _mean_numeric(values, require_all=require_all) == expected
