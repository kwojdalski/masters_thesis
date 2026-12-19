"""Runs started together on a fresh MLflow database must all get their experiment."""

from __future__ import annotations

import subprocess
import sys

import mlflow

_SCRIPT = """
import sys
from trading_rl.callbacks.tracking import select_experiment

print("ready", flush=True)
sys.stdin.readline()
select_experiment(sys.argv[2], sys.argv[1])
"""


def test_parallel_first_runs_create_the_store_once(tmp_path) -> None:
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    names = [f"arm_{i}" for i in range(3)]
    runs = [
        subprocess.Popen(  # noqa: S603 -- fixed interpreter and script
            [sys.executable, "-c", _SCRIPT, uri, name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for name in names
    ]
    # Imports take seconds and vary; release all runs only once each is ready.
    for run in runs:
        assert any(line == "ready\n" for line in run.stdout), run.stderr.read()
    for run in runs:
        run.stdin.write("\n")
        run.stdin.flush()
    errors = [run.communicate(timeout=120)[1] for run in runs]

    assert [run.returncode for run in runs] == [0] * 3, errors
    client = mlflow.MlflowClient(tracking_uri=uri)
    found = {e.name for e in client.search_experiments()}
    assert found >= set(names)
