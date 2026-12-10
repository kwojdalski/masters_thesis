"""Behaviour of ``checkpoint list`` / ``checkpoint remove``."""

from __future__ import annotations

from pathlib import Path

import pytest
import typer
from rich.console import Console

from cli.commands.checkpoints_command import (
    CheckpointsCommand,
    CheckpointsParams,
    _parse_checkpoint_step,
)


def test_remove_deletes_replay_buffer_directory(tmp_path: Path) -> None:
    ckpt = tmp_path / "exp_checkpoint_step_100.pt"
    ckpt.write_bytes(b"x")
    buf = tmp_path / "exp_checkpoint_step_100_buffer"
    buf.mkdir()
    (buf / "data.bin").write_bytes(b"y")

    with pytest.raises(typer.Exit):
        CheckpointsCommand(Console()).execute(
            CheckpointsParams(log_dir=tmp_path, delete_all=True, force=True)
        )

    assert not ckpt.exists()
    assert not buf.exists()


@pytest.mark.parametrize(
    ("name", "step"),
    [
        ("exp_checkpoint_step_100.pt", 100),
        ("exp_checkpoint_interrupt_step_250_20260101_000000.pt", 250),
        ("exp_checkpoint.pt", None),
    ],
)
def test_parse_checkpoint_step(name: str, step: int | None) -> None:
    assert _parse_checkpoint_step(name) == step


def test_final_checkpoints_group_under_their_experiment(tmp_path: Path) -> None:
    """Finals are named after the MLflow run; group by the recorded experiment (#1178)."""
    import torch

    torch.save(
        {"mlflow_experiment_name": "exp_a", "total_count": 500},
        tmp_path / "calm-orbit-hotel_checkpoint.pt",
    )
    (tmp_path / "exp_a_checkpoint_step_100.pt").write_bytes(b"x")
    console = Console(record=True, width=200)

    CheckpointsCommand(console).execute(CheckpointsParams(log_dir=tmp_path))

    out = console.export_text()
    assert out.count("Experiment: exp_a") == 1
    assert "Experiment: calm-orbit-hotel" not in out
    assert "500" in out
