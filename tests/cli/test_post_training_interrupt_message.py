"""Ctrl-C after training must not be reported as a normal finish (#1698)."""

from __future__ import annotations

from rich.console import Console

from cli.commands import training_command
from cli.commands.training_command import TrainingCommand, TrainingParams

_RESULT = {"interrupted": False, "final_metrics": {"interrupted": True}}


def test_fresh_run_reports_post_training_interrupt(monkeypatch) -> None:
    monkeypatch.setattr(
        training_command, "run_single_experiment", lambda **kw: dict(_RESULT)
    )
    console = Console(record=True, width=200)
    cmd = TrainingCommand(console)
    monkeypatch.setattr(cmd, "_display_training_results", lambda result: None)

    cmd._run_training_with_progress_inner(object(), TrainingParams())

    out = console.export_text()
    assert "final evaluation was interrupted" in out
    assert "Training complete!" not in out


def test_resumed_run_reports_post_training_interrupt(monkeypatch, tmp_path) -> None:
    checkpoint = tmp_path / "ckpt.pt"
    checkpoint.write_bytes(b"x")
    monkeypatch.setattr(
        training_command, "run_single_experiment", lambda **kw: dict(_RESULT)
    )
    console = Console(record=True, width=200)
    params = TrainingParams(checkpoint_path=str(checkpoint))

    TrainingCommand(console)._resume_from_checkpoint(object(), params, None)

    out = console.export_text()
    assert "final evaluation was interrupted" in out
    assert "completed successfully" not in out
