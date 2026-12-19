"""Failed checkpoint saves must not leave a file that resume selects (#1738)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import torch

from trading_rl.trainers import checkpointing
from trading_rl.trainers.checkpointing import (
    CheckpointManager,
    latest_run_checkpoint,
)


def _save(path: Path, run_id: str, step: int, mtime: float) -> None:
    torch.save({"mlflow_run_id": run_id, "total_count": step}, path)
    os.utime(path, (mtime, mtime))


def test_failed_save_leaves_no_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def partial_save(obj: object, path: Path) -> None:
        Path(path).write_bytes(b"PK\x03\x04trunc")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(checkpointing.torch, "save", partial_save)
    target = tmp_path / "expA_checkpoint_step_300.pt"
    with pytest.raises(OSError):
        checkpointing.atomic_torch_save({"a": 1}, target)
    assert list(tmp_path.iterdir()) == []


def test_manager_save_writes_complete_file(tmp_path: Path) -> None:
    from trading_rl.trainers.checkpointing import TrainingCheckpoint

    path = tmp_path / "x_checkpoint_step_1.pt"
    ckpt = TrainingCheckpoint(
        algorithm="TD3",
        total_count=1,
        total_episodes=0,
        logs={},
        network_state={"actor_params_state": {}, "value_params_state": {}},
    )
    manager = CheckpointManager(tmp_path, "x", interval=1)
    manager.save(str(path), ckpt)
    assert manager.load(str(path)).total_count == 1
    assert not path.with_name(path.name + ".tmp").exists()


def test_truncated_newest_file_does_not_disable_run_filter(tmp_path: Path) -> None:
    now = time.time()
    other = tmp_path / "expA_checkpoint_step_5000.pt"
    _save(other, "runB", 5000, now - 100)
    a100 = tmp_path / "expA_checkpoint_step_100.pt"
    a200 = tmp_path / "expA_checkpoint_step_200.pt"
    _save(a100, "runA", 100, now - 20)
    _save(a200, "runA", 200, now - 10)
    truncated = tmp_path / "expA_checkpoint_step_300.pt"
    truncated.write_bytes(b"PK\x03\x04trunc")
    os.utime(truncated, (now, now))

    picked = latest_run_checkpoint([other, a100, a200, truncated])
    assert picked == a200
