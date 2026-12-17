"""Background execution for CLI commands that can run for minutes to hours.

Training/evaluation/experiment runs are too slow for a blocking MCP tool call
(clients typically enforce call timeouts). Instead, a `*_start` tool launches
the command on a daemon thread and returns a job id; `job_status` / `job_logs`
poll it.
"""

from __future__ import annotations

import ctypes
import io
import sys
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from rich.console import Console

from logger import get_logger

from .support import new_capture_console

logger = get_logger(__name__)


class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    id: str
    kind: str
    console: Console
    buffer: io.StringIO
    status: JobStatus = JobStatus.PENDING
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    outcome: dict[str, Any] | None = None
    error: str | None = None
    thread: threading.Thread | None = field(default=None, repr=False)

    def logs(self) -> str:
        return self.buffer.getvalue()

    def summary(self) -> dict[str, Any]:
        return {
            "job_id": self.id,
            "kind": self.kind,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "error": self.error,
            "result": (self.outcome or {}).get("result") if self.outcome else None,
        }


class JobManager:
    """Runs CLI commands on background threads so MCP tool calls return immediately."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        # Jobs share one process: mlflow's tracking URI and the torch/numpy/random
        # RNGs are process-global, so overlapping jobs corrupt each other's runs
        # (#1348, #1351). Run them one at a time; later jobs stay PENDING.
        self._run_lock = threading.Lock()
        self._stopping = False

    def start(
        self, kind: str, run: Callable[[Console, io.StringIO], dict[str, Any]]
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        console, buffer = new_capture_console()
        job = Job(id=job_id, kind=kind, console=console, buffer=buffer)
        with self._lock:
            self._jobs[job_id] = job

        def _target() -> None:
            self._run_lock.acquire()
            if self._stopping:
                # The server is exiting; starting a run now would only be
                # killed part-way (#1984).
                job.status = JobStatus.FAILED
                job.error = "MCP server shut down before the job started"
                job.finished_at = datetime.now(UTC)
                self._run_lock.release()
                return
            job.status = JobStatus.RUNNING
            job.started_at = datetime.now(UTC)
            try:
                job.outcome = run(job.console, job.buffer)
                job.status = (
                    JobStatus.COMPLETED if job.outcome.get("ok") else JobStatus.FAILED
                )
                # run_command reports failures in the outcome instead of raising,
                # so surface the reason here or job_status shows error: null.
                if not job.outcome.get("ok"):
                    job.error = (
                        job.outcome.get("error")
                        or f"exit code {job.outcome.get('exit_code')}"
                    )
            except Exception as exc:
                job.error = str(exc)
                job.status = JobStatus.FAILED
            except KeyboardInterrupt:
                # Raised into this thread by shutdown(); nothing caught it.
                job.error = "interrupted: MCP server shut down"
                job.status = JobStatus.FAILED
            finally:
                _release_run_log_sink()
                job.finished_at = datetime.now(UTC)
                self._run_lock.release()

        # Daemon, so a job that ignores every stop request cannot keep the
        # process alive forever; shutdown() stops and joins the others.
        job.thread = threading.Thread(
            target=_target, name=f"mcp-job-{job_id}", daemon=True
        )
        job.thread.start()
        return job_id

    def shutdown(
        self, stop_timeout: float = 60.0, interrupt_timeout: float = 60.0
    ) -> None:
        """Stop running jobs the way a Ctrl-C would, before the server exits.

        Jobs run on daemon threads, so returning from ``main`` used to kill a
        training run mid-step: no interrupt checkpoint, and its MLflow run left
        RUNNING forever (#1984). This first asks the training loop to stop at
        its next batch boundary (it then saves an interrupt checkpoint), then
        raises ``KeyboardInterrupt`` in a job still running (for example in its
        final evaluation, which then saves partial results). Pending jobs are
        marked failed instead of started.

        Args:
            stop_timeout: Seconds to wait for a job to stop on its own after
                the cooperative stop request.
            interrupt_timeout: Seconds to wait after each ``KeyboardInterrupt``
                raised in a job's thread.
        """
        from trading_rl.signals import request_stop

        self._stopping = True
        jobs = self.list()
        pending = [j.id for j in jobs if j.status is JobStatus.PENDING]
        if pending:
            logger.warning("mcp shutdown dropping pending jobs ids={}", pending)
        running = [
            j for j in jobs if j.status is JobStatus.RUNNING and j.thread is not None
        ]
        if not running:
            return
        request_stop()
        for job in running:
            logger.warning("mcp shutdown stopping job id={} kind={}", job.id, job.kind)
            job.thread.join(stop_timeout)
            # Twice: the first interrupt of a training job runs its final
            # evaluation, a second one cuts that short, as with Ctrl-C.
            for _ in range(2):
                if not job.thread.is_alive():
                    break
                _raise_in_thread(job.thread, KeyboardInterrupt)
                job.thread.join(interrupt_timeout)
            if job.thread.is_alive():
                logger.error("mcp shutdown job did not stop id={}", job.id)
            else:
                logger.info(
                    "mcp shutdown job stopped id={} status={}", job.id, job.status
                )

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)


def _release_run_log_sink() -> None:
    """Close the run's own log file sink once its job ends (#1986).

    The training pipeline is imported only if a job ran it; a job that never
    did has no sink to close, so the heavy import is skipped.
    """
    training = sys.modules.get("trading_rl.pipeline.training")
    if training is not None:
        training.release_run_log_sink()


def _raise_in_thread(thread: threading.Thread, exc_type: type[BaseException]) -> None:
    """Raise *exc_type* in *thread* at its next Python bytecode.

    Signals reach only the main thread, so this is the one way to deliver a
    Ctrl-C equivalent to a job's worker thread.
    """
    if thread.ident is None:
        return
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread.ident), ctypes.py_object(exc_type)
    )


JOBS = JobManager()
