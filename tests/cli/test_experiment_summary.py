"""Sweep summary reports trials actually run (#1295)."""

from __future__ import annotations

from rich.console import Console

from cli.commands.experiment_command import ExperimentCommand


def _out(n_started, interrupted_trial=None):
    cmd = ExperimentCommand(Console(record=True, width=120))
    cmd._display_experiment_results("exp", 5, n_started, interrupted_trial)
    return cmd.console.export_text()


def test_early_stop_is_reported():
    out = _out(1)
    assert "ran 1 of 5" in out
    assert "Total trials: 1" in out
    assert "All experiments completed" not in out


def test_full_sweep_is_reported():
    out = _out(5)
    assert "All experiments completed" in out
    assert "Total trials: 5" in out


def test_interrupt_during_last_trial_is_not_reported_as_complete():
    """#1491: the interrupted final trial must not count as completed."""
    out = _out(5, interrupted_trial=4)
    assert "ran 4 of 5" in out
    assert "trial 5 interrupted" in out
    assert "All experiments completed" not in out
    assert "Total trials: 4" in out
