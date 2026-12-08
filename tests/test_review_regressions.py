"""Gaps a review found in the December 2026 bug fixes."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from masters_thesis import experiments
from scripts import export_eval_to_thesis
from trading_rl.config import ExperimentConfig
from trading_rl.config_guardrails_checks import Severity, check_config_guardrails
from trading_rl.constants import BenchmarkName
from trading_rl.evaluation.statistical_benchmarks import (
    build_benchmark_comparison_table,
)
from trading_rl.evaluation.statistical_test_registry import SharpeBootstrapTest
from trading_rl.signals import sigint_as_keyboard_interrupt
from trading_rl.trainers.checkpointing import experiment_checkpoints

_SCENARIOS = Path(__file__).resolve().parents[1] / "src" / "configs" / "scenarios"


def test_runner_evaluates_the_policy_it_just_trained(tmp_path: Path) -> None:
    old, new = tmp_path / "old_checkpoint.pt", tmp_path / "new_checkpoint.pt"
    torch.save({"total_count": 3_000_000}, old)
    torch.save({"total_count": 2_000}, new)
    os.utime(old, (1_000, 1_000))
    os.utime(new, (3_000, 3_000))
    flags = experiments._checkpoint_flags

    trained = flags(tmp_path, SimpleNamespace(trained_since=2_000.0))
    assert trained == ["--checkpoint", str(new)]
    assert flags(tmp_path, SimpleNamespace(trained_since=None)) == []


def test_final_checkpoints_are_found_by_experiment(tmp_path: Path) -> None:
    files = {
        "mine_checkpoint_step_5.pt": "mine",
        "amber-fox_checkpoint.pt": "mine",
        "blue-owl_checkpoint.pt": "other",
    }
    for name, experiment in files.items():
        torch.save({"mlflow_experiment_name": experiment}, tmp_path / name)

    found = {path.name for path in experiment_checkpoints(tmp_path, "mine")}

    assert found == {"mine_checkpoint_step_5.pt", "amber-fox_checkpoint.pt"}


def test_baseline_draws_have_the_length_of_one_trial(monkeypatch) -> None:
    rng = np.random.default_rng(0)
    strategy, pooled = rng.normal(0, 1, 50), rng.normal(0, 1, 500)
    test, sizes = SharpeBootstrapTest(), []
    compute = test.compute_metric
    monkeypatch.setattr(
        test, "compute_metric", lambda r: sizes.append(len(r)) or compute(r)
    )

    test.run(strategy, pooled, n_bootstrap=5, seed=0)

    assert sizes[2:] == [50] * 10  # the first two are the observed samples


def test_comparison_table_averages_random_metrics_over_trials() -> None:
    rng = np.random.default_rng(0)
    trials = [rng.normal(0, 0.01, 500) for _ in range(20)]

    *_, row = build_benchmark_comparison_table(np.zeros(500), {}, random_trials=trials)

    assert row["strategy"] == BenchmarkName.RANDOM_ACTIONS
    assert row["annualized_volatility"] == pytest.approx(0.01 * np.sqrt(252), rel=0.05)


def test_interrupt_guard_works_in_a_worker_thread() -> None:
    outcome: list[str] = []

    def _run() -> None:
        with sigint_as_keyboard_interrupt():
            outcome.append("ran")

    thread = threading.Thread(target=_run)
    thread.start()
    thread.join()

    assert outcome == ["ran"]


def test_metrics_export_without_a_test_benchmark_table(
    tmp_path: Path, monkeypatch
) -> None:
    """H5 runs have test metrics but only train/val benchmark tables."""
    run = tmp_path / "run"
    (run / "benchmark_tables").mkdir(parents=True)
    (run / "results.json").write_text('{"test": {"metrics": {"total_return": 0.1}}}')
    (run / "benchmark_tables" / "val_benchmark_table.json").write_text(
        '{"rows": [{"name": "twap", "total_return": 0.2}]}'
    )
    out = tmp_path / "snapshots"
    argv = ["x", "--output-dir", str(run), "--thesis-results-root", str(out)]
    monkeypatch.setattr(sys, "argv", argv)

    assert export_eval_to_thesis.main() == 0

    assert list(out.rglob("evaluation_report.json"))
    assert not list(out.rglob("statistical_tests.json"))


@pytest.mark.parametrize(
    "name", ["synthetic/mean_reversion", "synthetic/upward_trend_ddpg"]
)
def test_repaired_scenarios_pass_the_guardrails(name: str) -> None:
    findings = check_config_guardrails(ExperimentConfig.load(_SCENARIOS / name))

    assert not [f.message for f in findings if f.severity == Severity.FATAL]
