"""Call-logging decorators: ``logged_function`` and ``trace_calls``."""

from __future__ import annotations

import pytest
from loguru import logger as loguru_logger

from logger import logged_function


@pytest.fixture
def lines(monkeypatch):
    """Messages logged at DEBUG or above, as ``LEVEL message``."""
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    seen: list[str] = []
    sink = loguru_logger.add(
        lambda m: seen.append(f"{m.record['level'].name} {m.record['message']}"),
        level="DEBUG",
    )
    yield seen
    loguru_logger.remove(sink)


def test_result_is_logged_at_the_requested_level(lines) -> None:
    """#2176: the result was always logged at DEBUG."""
    assert logged_function(level="INFO", log_result=True)(lambda: 41)() == 41

    assert any(x.startswith("INFO") and x.endswith("returned: 41") for x in lines)
