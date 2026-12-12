"""job_status must carry the failure reason for failed jobs."""

from __future__ import annotations

import time

import typer
from rich.console import Console

from mcp_server.jobs import JobManager, JobStatus
from mcp_server.support import run_command


class _Boom:
    def __init__(self, console: Console) -> None:
        pass

    def execute(self) -> None:
        raise RuntimeError("boom: config not found")


class _Exit:
    def __init__(self, console: Console) -> None:
        pass

    def execute(self) -> None:
        raise typer.Exit(3)


def _wait(manager: JobManager, job_id: str):
    job = manager.get(job_id)
    for _ in range(200):
        if job.finished_at is not None:
            return job
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def _run(build):
    manager = JobManager()
    job_id = manager.start(
        "t", lambda console, buffer: run_command(console, buffer, build)
    )
    return _wait(manager, job_id)


def test_failed_job_reports_exception_text() -> None:
    job = _run(_Boom)
    assert job.status is JobStatus.FAILED
    assert job.summary()["error"] == "boom: config not found"


def test_failed_job_reports_exit_code() -> None:
    job = _run(_Exit)
    assert job.status is JobStatus.FAILED
    assert job.summary()["error"] == "exit code 3"


def test_jobs_never_overlap() -> None:
    """Jobs share process-global mlflow URI and RNGs, so run one at a time (#1348, #1351)."""
    import threading

    manager = JobManager()
    state = {"active": 0, "peak": 0}
    guard = threading.Lock()

    def slow(console, buffer):
        with guard:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.05)
        with guard:
            state["active"] -= 1
        return {"ok": True}

    ids = [manager.start("t", slow) for _ in range(3)]
    for job_id in ids:
        _wait(manager, job_id)
    assert state["peak"] == 1
