"""Logger fixes: console tracebacks, TRACE in LoggingConfig, LogContext failure."""

from __future__ import annotations

import pytest
from loguru import logger

from logger import LogContext, setup_logging
from logger.config import LoggingConfig


@pytest.fixture(autouse=True)
def _restore_logging():
    yield
    setup_logging(level="INFO")


def test_colored_console_sink_prints_tracebacks(capsys, monkeypatch):
    """Issue #1139."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    setup_logging(level="INFO", colored_output=True)
    try:
        1 / 0
    except ZeroDivisionError:
        logger.exception("boom x=1")
    out = capsys.readouterr().out
    assert "ZeroDivisionError" in out
    assert "Traceback" in out


def test_logging_config_accepts_trace_and_success():
    """Issue #1140."""
    assert LoggingConfig(level="TRACE").level == "TRACE"
    assert LoggingConfig(level="success").level == "success"
    with pytest.raises(ValueError):
        LoggingConfig(level="LOUD")


def test_log_context_does_not_report_failed_operation_as_complete():
    """Issue #1141."""
    messages: list[str] = []
    sink_id = logger.add(lambda m: messages.append(str(m)), level="TRACE")
    try:
        with pytest.raises(RuntimeError):
            with LogContext(logger, "op"):
                raise RuntimeError("x")
        with LogContext(logger, "ok"):
            pass
    finally:
        logger.remove(sink_id)
    text = "".join(messages)
    assert "complete operation=op" not in text
    assert "Performance - op" not in text
    assert "complete operation=ok" in text
