"""The train command must end the MLflow run it started (#1350)."""

from __future__ import annotations

import mlflow
import pytest
from rich.console import Console

from cli.commands import training_command
from cli.commands.training_command import TrainingCommand, TrainingParams


@pytest.mark.parametrize("fail", [False, True])
def test_run_is_ended_with_status(tmp_path, monkeypatch, fail):
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("t1350")

    def fake_run(**kwargs):
        mlflow.start_run()
        if fail:
            raise RuntimeError("boom")
        return {"final_metrics": {}}

    monkeypatch.setattr(training_command, "run_single_experiment", fake_run)
    cmd = TrainingCommand(Console())
    try:
        if fail:
            with pytest.raises(RuntimeError):
                cmd._run_training_with_progress(object(), TrainingParams())
        else:
            cmd._run_training_with_progress(object(), TrainingParams())
        assert mlflow.active_run() is None
        runs = mlflow.MlflowClient(uri).search_runs(
            [mlflow.get_experiment_by_name("t1350").experiment_id]
        )
        assert runs[0].info.status == ("FAILED" if fail else "FINISHED")
    finally:
        if mlflow.active_run():
            mlflow.end_run()
        mlflow.set_tracking_uri("sqlite:///:memory:")
