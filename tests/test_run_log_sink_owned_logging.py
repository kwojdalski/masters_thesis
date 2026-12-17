"""Under a host that owns logging (the MCP server), a run still writes its own
log file at its configured level (#1986)."""

from __future__ import annotations

from loguru import logger

from mcp_server.jobs import JobManager
from trading_rl.config import LoggingParams
from trading_rl.pipeline.training import setup_logging


def test_job_run_writes_its_debug_log_file_and_keeps_host_sink(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("TRADING_RL_LOGGING_OWNED", "1")
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    host_messages: list[str] = []
    host_sink = logger.add(lambda m: host_messages.append(str(m)), level="INFO")
    params = LoggingParams(
        log_level="DEBUG", log_dir=str(tmp_path), log_file="run.log", log_to_file=True
    )

    def run(console, buffer):
        setup_logging(params)
        logger.debug("probe debug line inside run")
        logger.info("probe info line inside run")
        return {"ok": True}

    manager = JobManager()
    job_id = manager.start("train", run)
    try:
        manager.get(job_id).thread.join(30)
        logger.info("probe line after job")
    finally:
        logger.remove(host_sink)

    text = (tmp_path / "run.log").read_text()
    assert "probe debug line inside run" in text
    assert "probe line after job" not in text
    assert any("probe info line inside run" in m for m in host_messages)
    assert manager.get(job_id).finished_at is not None
