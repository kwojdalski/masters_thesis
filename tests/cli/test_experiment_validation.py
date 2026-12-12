"""`train --trials N>1` must validate the config like a single run (#1392)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import typer
from rich.console import Console

from cli.commands import experiment_command
from cli.commands.experiment_command import ExperimentCommand, ExperimentParams
from cli.services.config_validation_service import ValidationReport


def test_invalid_config_rejected_before_sweep(monkeypatch):
    cfg = SimpleNamespace(experiment_name="x", seed=1)
    report = ValidationReport(
        issues=[
            SimpleNamespace(
                severity="error", check="feature_mode", code="E1", message="bad"
            )
        ]
    )
    cmd = ExperimentCommand(Console())
    monkeypatch.setattr(cmd, "_load_experiment_config", lambda params: cfg)
    monkeypatch.setattr(
        experiment_command, "validate_experiment_config", lambda config: report
    )
    reached = []
    monkeypatch.setattr(
        cmd, "_run_experiments_with_progress", lambda *a, **k: reached.append(1)
    )
    with pytest.raises(typer.Exit):
        cmd.execute(ExperimentParams(n_trials=2))
    assert reached == []
