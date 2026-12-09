"""Behaviour of ``checkpoint list`` / ``checkpoint remove``."""

from __future__ import annotations

from pathlib import Path

import pytest
import typer
from rich.console import Console

from cli.commands.checkpoints_command import (
    CheckpointsCommand,
    CheckpointsParams,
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
