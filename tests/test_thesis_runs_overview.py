"""runs_overview must read the step count under its current metric name (#1133)."""

import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


def _tmr():
    sys.path.insert(0, str(SRC))
    try:
        import thesis_mlflow_results as tmr
    finally:
        sys.path.remove(str(SRC))
    return tmr


def test_runs_overview_reads_optimizer_steps_and_old_training_steps(monkeypatch):
    tmr = _tmr()
    metrics = {
        "new": {"optimizer_steps": 1200.0},
        "old": {"training_steps": 59361.0},
    }
    monkeypatch.setattr(tmr, "get_experiment_by_name", lambda _: {"experiment_id": 1})
    monkeypatch.setattr(
        tmr,
        "get_runs",
        lambda _: pd.DataFrame(
            {
                "run_id": ["new", "old"],
                "run_name": ["new", "old"],
                "status": ["FINISHED"] * 2,
                "start_time": [None] * 2,
                "end_time": [None] * 2,
            }
        ),
    )
    monkeypatch.setattr(tmr, "get_latest_metrics", lambda run_id: metrics[run_id])

    df = tmr._runs_overview_table_from_mlflow("exp")

    assert df["training_steps"].tolist() == [1200.0, 59361.0]
