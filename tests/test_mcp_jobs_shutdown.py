"""MCP server shutdown stops running jobs instead of killing them (#1984)."""

from __future__ import annotations

import time

import pytest

from mcp_server.jobs import JobManager, JobStatus
from trading_rl.signals import clear_stop, stop_requested


@pytest.fixture(autouse=True)
def _clear_stop():
    yield
    clear_stop()


def _wait_running(manager: JobManager, job_id: str) -> None:
    for _ in range(200):
        if manager.get(job_id).status is JobStatus.RUNNING:
            return
        time.sleep(0.01)
    raise AssertionError("job never started")


def test_shutdown_stops_cooperative_job_and_drops_pending() -> None:
    manager = JobManager()
    seen: list[str] = []

    def cooperative(console, buffer):
        while not stop_requested():
            time.sleep(0.01)
        seen.append("stopped")
        return {"ok": True}

    running = manager.start("train", cooperative)
    _wait_running(manager, running)
    pending = manager.start("train", lambda c, b: seen.append("ran") or {"ok": True})

    manager.shutdown(stop_timeout=5, interrupt_timeout=5)
    manager.get(pending).thread.join(5)

    assert seen == ["stopped"]
    assert manager.get(pending).status is JobStatus.FAILED
    assert "shut down" in manager.get(pending).error


def test_shutdown_interrupts_job_that_ignores_the_stop_request() -> None:
    manager = JobManager()
    cleaned: list[str] = []

    def stubborn(console, buffer):
        try:
            while True:
                time.sleep(0.01)
        finally:
            cleaned.append("finally")

    job_id = manager.start("evaluate", stubborn)
    _wait_running(manager, job_id)

    manager.shutdown(stop_timeout=0.1, interrupt_timeout=5)

    job = manager.get(job_id)
    assert not job.thread.is_alive()
    assert cleaned == ["finally"]
    assert job.status is JobStatus.FAILED
    assert "interrupted" in job.error
