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


def test_resumed_final_checkpoint_groups_under_its_experiment(tmp_path: Path) -> None:
    """A resumed final is "{run_name}_checkpoint_step_N" (#1254)."""
    import torch

    torch.save(
        {"mlflow_experiment_name": "exp_a", "total_count": 700},
        tmp_path / "amber-fox-river_checkpoint_step_700.pt",
    )
    torch.save(
        {"mlflow_experiment_name": "exp_a", "total_count": 100},
        tmp_path / "exp_a_checkpoint_step_100.pt",
    )
    console = Console(record=True, width=200)

    CheckpointsCommand(console).execute(CheckpointsParams(log_dir=tmp_path))

    out = console.export_text()
    assert out.count("Experiment: exp_a") == 1
    assert "amber-fox-river" in out
    assert "Experiment: amber-fox-river" not in out
    assert "700" in out


def test_periodic_checkpoint_in_experiment_dir_is_not_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cli.commands.checkpoints_command as mod

    exp_dir = tmp_path / "exp_a"
    exp_dir.mkdir()
    (exp_dir / "exp_a_checkpoint_step_100.pt").write_bytes(b"x")

    def _fail(path):
        raise AssertionError(f"loaded {path}")

    monkeypatch.setattr(mod, "_final_checkpoint_meta", _fail)
    console = Console(record=True, width=200)
    CheckpointsCommand(console).execute(CheckpointsParams(log_dir=tmp_path))

    assert "Experiment: exp_a" in console.export_text()


def test_failed_buffer_removal_is_reported_and_keeps_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2041: the error was swallowed and full success printed."""
    import cli.commands.checkpoints_command as mod

    for step in (100, 200):
        (tmp_path / f"exp_checkpoint_step_{step}.pt").write_bytes(b"x")
    (tmp_path / "exp_checkpoint_step_100_buffer").mkdir()

    def _denied(path, ignore_errors=False):
        if not ignore_errors:
            raise PermissionError("denied")

    monkeypatch.setattr(mod.shutil, "rmtree", _denied)
    console = Console(record=True, width=200)
    with pytest.raises(typer.Exit) as exc:
        CheckpointsCommand(console).execute(
            CheckpointsParams(log_dir=tmp_path, delete_all=True, force=True)
        )

    assert exc.value.exit_code == 1
    assert "Deleted 1 of 2" in console.export_text()
    # Kept, so a rerun still finds the buffer next to it.
    assert [p.name for p in tmp_path.glob("*.pt")] == ["exp_checkpoint_step_100.pt"]


@pytest.mark.parametrize("total", [0, None])
def test_final_checkpoint_distinguishes_zero_steps_from_unknown(
    tmp_path: Path, total: int | None
) -> None:
    """#2187"""
    import torch

    from cli.commands.checkpoints_command import _final_checkpoint_meta

    path = tmp_path / "run_checkpoint.pt"
    torch.save({"mlflow_experiment_name": "exp_a", "total_count": total}, path)

    assert _final_checkpoint_meta(path) == ("exp_a", total)
