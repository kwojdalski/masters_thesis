"""Issue #1732: resuming an earlier checkpoint must not rewrite the original run."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest

from trading_rl.pipeline.checkpoint import (
    CHECKPOINT_PREFIX_TAG,
    RESUMED_FROM_RUN_TAG,
    RESUMED_FROM_STEP_TAG,
    _start_mlflow_run_for_resumption,
)
from trading_rl.trainers.checkpointing import CheckpointManager

_LOG = SimpleNamespace(info=print, warning=print, debug=print)


@pytest.fixture
def finished_run(tmp_path: Path):
    # Restored afterwards so later tests do not log into this temporary store.
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("exp")
    with mlflow.start_run(run_name="orig") as run:
        mlflow.log_metric("total_env_steps", 300)
    yield run.info.run_id
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_tracking_uri(previous_uri)


def _trainer(tmp_path: Path, run_id: str) -> SimpleNamespace:
    manager = CheckpointManager(tmp_path / "logs", "exp", interval=100)
    manager._last_periodic_path = tmp_path / "logs" / "exp_checkpoint_step_100.pt"
    return SimpleNamespace(
        mlflow_run_id=run_id, checkpoint_manager=manager, checkpoint_prefix="exp"
    )


def test_resume_from_earlier_checkpoint_starts_a_linked_run(
    tmp_path: Path, finished_run: str
) -> None:
    trainer = _trainer(tmp_path, finished_run)

    _start_mlflow_run_for_resumption(trainer, 100, _LOG)

    active = mlflow.active_run()
    assert active.info.run_id != finished_run
    assert trainer.mlflow_run_id == active.info.run_id
    tags = mlflow.get_run(active.info.run_id).data.tags
    assert tags[RESUMED_FROM_RUN_TAG] == finished_run
    assert tags[RESUMED_FROM_STEP_TAG] == "100"
    assert tags[CHECKPOINT_PREFIX_TAG].startswith("exp_from_step_100_")
    # Periodic files of the branch must not reuse the original run's names.
    assert trainer.checkpoint_prefix == tags[CHECKPOINT_PREFIX_TAG]
    assert trainer.checkpoint_manager._last_periodic_path is None


def test_two_resumes_of_one_checkpoint_get_distinct_names(
    tmp_path: Path, finished_run: str
) -> None:
    """Issue #1846: a second branch must not overwrite the first one's files."""
    first = _trainer(tmp_path, finished_run)
    _start_mlflow_run_for_resumption(first, 100, _LOG)
    first_name = mlflow.active_run().info.run_name
    mlflow.end_run()
    second = _trainer(tmp_path, finished_run)
    _start_mlflow_run_for_resumption(second, 100, _LOG)

    assert second.checkpoint_prefix != first.checkpoint_prefix
    assert mlflow.active_run().info.run_name != first_name
    assert first_name.startswith("orig_from_step_100_")


def test_resume_from_latest_checkpoint_reopens_the_run(
    tmp_path: Path, finished_run: str
) -> None:
    trainer = _trainer(tmp_path, finished_run)

    _start_mlflow_run_for_resumption(trainer, 300, _LOG)

    assert mlflow.active_run().info.run_id == finished_run
    assert trainer.checkpoint_prefix == "exp"


def test_resume_of_deleted_run_starts_a_new_linked_run(
    tmp_path: Path, finished_run: str
) -> None:
    """Issue #1836: a deleted run cannot be reopened, so a new one is started."""
    mlflow.tracking.MlflowClient().delete_run(finished_run)
    trainer = _trainer(tmp_path, finished_run)

    _start_mlflow_run_for_resumption(trainer, 300, _LOG)

    active = mlflow.active_run()
    assert active.info.run_id != finished_run
    assert trainer.mlflow_run_id == active.info.run_id
    tags = mlflow.get_run(active.info.run_id).data.tags
    assert tags[RESUMED_FROM_RUN_TAG] == finished_run
    assert tags[RESUMED_FROM_STEP_TAG] == "300"
    # Issue #1847: the deleted run's files may survive, so the new run must
    # not write periodic checkpoints under their names.
    assert trainer.checkpoint_prefix.startswith("exp_from_step_300_")
    assert tags[CHECKPOINT_PREFIX_TAG] == trainer.checkpoint_prefix
    assert trainer.checkpoint_manager._last_periodic_path is None


def test_resume_of_missing_run_starts_a_new_linked_run(
    tmp_path: Path, finished_run: str
) -> None:
    """Issue #1836: a run absent from the store cannot be reopened either."""
    missing = "0" * 32
    trainer = _trainer(tmp_path, missing)

    _start_mlflow_run_for_resumption(trainer, 300, _LOG)

    active = mlflow.active_run()
    assert active.info.run_id != missing
    assert trainer.mlflow_run_id == active.info.run_id
    tags = mlflow.get_run(active.info.run_id).data.tags
    assert tags[RESUMED_FROM_RUN_TAG] == missing


class _PrefixForwardingTrainer(SimpleNamespace):
    """Forwards checkpoint_prefix to its manager, as the real trainer does."""

    @property
    def checkpoint_prefix(self) -> str | None:
        return self.checkpoint_manager.prefix

    @checkpoint_prefix.setter
    def checkpoint_prefix(self, value: str | None) -> None:
        self.checkpoint_manager.prefix = value


def test_reopened_branch_run_tracks_its_resumed_periodic_checkpoint(
    tmp_path: Path,
) -> None:
    """Issue #1840: the resumed-from periodic file must count as the run's last."""
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("exp")
    try:
        with mlflow.start_run(
            run_name="orig_from_step_100",
            tags={CHECKPOINT_PREFIX_TAG: "exp_from_step_100"},
        ) as run:
            mlflow.log_metric("total_env_steps", 300)
        manager = CheckpointManager(tmp_path / "logs", "exp", interval=100)
        path = tmp_path / "logs" / "exp_from_step_100_checkpoint_step_300.pt"
        # As load_checkpoint leaves it: the experiment-name prefix does not
        # match the branch file, so no last periodic checkpoint is known yet.
        manager.continue_from(path)
        assert manager._last_periodic_path is None
        trainer = _PrefixForwardingTrainer(
            mlflow_run_id=run.info.run_id, checkpoint_manager=manager
        )

        _start_mlflow_run_for_resumption(trainer, 300, _LOG, checkpoint_path=path)

        assert mlflow.active_run().info.run_id == run.info.run_id
        assert manager.prefix == "exp_from_step_100"
        assert manager._last_periodic_path == path
    finally:
        while mlflow.active_run():
            mlflow.end_run()
        mlflow.set_tracking_uri(previous_uri)


def test_stale_total_env_steps_does_not_hide_later_checkpoints(
    tmp_path: Path, finished_run: str
) -> None:
    """Issue #1938: a crashed later segment leaves total_env_steps stale.

    The run logged 300 at the end of its first segment, then a reopened
    segment wrote periodic checkpoints up to 500 and died. Resuming from 400
    must branch, not reopen the run and overwrite its step-500 file.
    """
    import torch

    logs = tmp_path / "logs"
    logs.mkdir()
    torch.save({"mlflow_run_id": finished_run}, logs / "exp_checkpoint_step_500.pt")
    trainer = _trainer(tmp_path, finished_run)

    _start_mlflow_run_for_resumption(trainer, 400, _LOG)

    active = mlflow.active_run()
    assert active.info.run_id != finished_run
    assert trainer.checkpoint_prefix.startswith("exp_from_step_400_")
