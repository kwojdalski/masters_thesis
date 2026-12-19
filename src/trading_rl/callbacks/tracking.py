"""Infrastructure adapter for experiment-level MLflow configuration."""

from __future__ import annotations

import fcntl
import hashlib
import tempfile
from pathlib import Path

import mlflow


def select_experiment(experiment_name: str, tracking_uri: str | None = None) -> None:
    """Make ``experiment_name`` the active MLflow experiment, one process at a time.

    MLflow creates the tables of a new tracking store without a lock, so of two
    runs started together on a fresh database one crashed with "table
    experiments already exists".
    """
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    uri = str(mlflow.get_tracking_uri())
    digest = hashlib.sha256(uri.encode()).hexdigest()[:16]
    with open(Path(tempfile.gettempdir()) / f"mlflow_init_{digest}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mlflow.set_experiment(experiment_name)


class MLflowExperimentTracker:
    """Keep MLflow experiment setup behind an infrastructure boundary."""

    def configure_experiment(
        self, experiment_name: str, tracking_uri: str | None = None
    ) -> str:
        select_experiment(experiment_name, tracking_uri)
        return experiment_name
