"""Scenario status must prefer final val/test metrics over periodic ones (#1490)."""

from __future__ import annotations

import io
from types import SimpleNamespace

from rich.console import Console

import cli.commands.peek_command as peek
from cli.commands.peek_command import PeekCommand


def _status_output(monkeypatch, tmp_path, metrics: dict) -> str:
    import mlflow.tracking

    run = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED", start_time=0, end_time=0),
        data=SimpleNamespace(metrics=metrics),
    )

    class _Client:
        def __init__(self, tracking_uri=None):
            pass

        def get_experiment_by_name(self, name):
            return SimpleNamespace(experiment_id="1")

        def search_runs(self, *args, **kwargs):
            return [run]

    monkeypatch.setattr(mlflow.tracking, "MlflowClient", _Client)
    monkeypatch.setattr(peek, "_latest_training_run", lambda runs, *a: runs[0])
    monkeypatch.setattr(peek, "_latest_checkpoint", lambda *a, **k: None)
    config = SimpleNamespace(
        experiment_name="exp",
        tracking=SimpleNamespace(tracking_uri="http://localhost:1"),
        logging=SimpleNamespace(log_dir=str(tmp_path)),
    )
    buf = io.StringIO()
    PeekCommand(Console(file=buf, width=200))._print_scenario_status(config)
    return buf.getvalue()


def test_final_metrics_preferred_over_periodic(monkeypatch, tmp_path) -> None:
    out = _status_output(
        monkeypatch,
        tmp_path,
        {
            "val_total_return": 0.5,
            "test_total_return": 0.25,
            "eval_val_total_return": 0.01,
            "eval_train_total_return": 0.02,
            "total_steps_trained": 9,
            "optimizer_steps": 7,
            "total_env_steps": 100,
        },
    )
    assert "50.0000%" in out and "25.0000%" in out
    assert "1.0000%" not in out
    # Train has only periodic data, which must be labeled as such.
    assert "periodic" in out and "2.0000%" in out
    assert "optimizer steps" in out and "env steps" in out
    # Real update count (#1530), not the step-axis index.
    optimizer_line = next(ln for ln in out.splitlines() if "optimizer steps" in ln)
    assert " 7" in optimizer_line and "9" not in optimizer_line


def test_periodic_fallback_is_labeled(monkeypatch, tmp_path) -> None:
    out = _status_output(monkeypatch, tmp_path, {"eval_val_total_return": 0.01})
    assert "periodic" in out and "1.0000%" in out


def test_training_run_found_behind_many_evaluation_runs(tmp_path) -> None:
    """#1843: 50+ newer evaluate runs must not hide the training run."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    exp_id = client.create_experiment("exp")
    train = client.create_run(exp_id, start_time=1_000)
    client.set_terminated(train.info.run_id)
    for i in range(55):
        run = client.create_run(
            exp_id, start_time=2_000 + i, tags={"run_type": "evaluation"}
        )
        client.set_terminated(run.info.run_id)

    runs = peek._recent_non_evaluation_runs(client, exp_id)

    assert [r.info.run_id for r in runs] == [train.info.run_id]
    assert peek._latest_training_run(runs).info.run_id == train.info.run_id
