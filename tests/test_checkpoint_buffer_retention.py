"""A failed replay-buffer dump must not delete the last good buffer (#1741)."""

from __future__ import annotations

from pathlib import Path

import torch

from trading_rl.trainers.base import BaseTrainer
from trading_rl.trainers.checkpointing import CheckpointManager, TrainingCheckpoint


class _Buffer:
    fail = False
    _storage = type("S", (), {"max_size": 1000})()

    def __len__(self) -> int:
        return 500

    def dumps(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "storage.memmap").write_bytes(b"x" * 64)
        if self.fail:
            raise OSError(28, "No space left on device")


class _Trainer:
    feature_pipeline_state = None

    def __init__(self, directory: Path) -> None:
        self.replay_buffer = _Buffer()
        self.checkpoint_manager = CheckpointManager(
            directory, "expA", interval=100, save_buffer=True
        )

    def _snapshot(self, fps: object, meta: object) -> TrainingCheckpoint:
        return TrainingCheckpoint(
            algorithm="TD3",
            total_count=0,
            total_episodes=0,
            logs={},
            network_state={"actor_params_state": {}, "value_params_state": {}},
            mlflow_run_id="runA",
        )


def test_failed_buffer_dump_keeps_previous_buffer(tmp_path: Path) -> None:
    trainer = _Trainer(tmp_path)
    manager = trainer.checkpoint_manager

    def save(path: str) -> None:
        BaseTrainer.save_checkpoint(trainer, path)

    manager.maybe_save(100, save)
    trainer.replay_buffer.fail = True
    manager.maybe_save(200, save)

    buf100 = tmp_path / "expA_checkpoint_step_100_buffer"
    buf200 = tmp_path / "expA_checkpoint_step_200_buffer"
    assert buf100.is_dir()
    assert not buf200.exists()
    ck100 = torch.load(tmp_path / "expA_checkpoint_step_100.pt", weights_only=True)
    assert Path(ck100["replay_buffer_path"]) == buf100.resolve()

    # The next good save cleans up the kept buffer as usual.
    trainer.replay_buffer.fail = False
    manager.maybe_save(300, save)
    assert not buf100.exists()
    assert (tmp_path / "expA_checkpoint_step_300_buffer").is_dir()
