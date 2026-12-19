"""Call-logging decorators: ``logged_function`` and ``trace_calls``."""

from __future__ import annotations

import asyncio

import pytest
from loguru import logger as loguru_logger

from logger import logged_function, trace_calls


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


def test_logged_async_function_completes_after_it_ran(lines) -> None:
    """#2164: creating the coroutine was logged as completion."""

    @logged_function()
    async def work(fail: bool = False) -> int:
        await asyncio.sleep(0)
        lines.append("ran")
        if fail:
            raise ValueError("boom")
        return 3

    assert asyncio.run(work()) == 3
    assert lines.index("ran") < next(
        i for i, x in enumerate(lines) if "Performance" in x
    )
    with pytest.raises(ValueError, match="boom"):
        asyncio.run(work(fail=True))
    assert any(x.startswith("ERROR") and "boom" in x for x in lines)


def test_trace_does_not_name_variadic_values(lines) -> None:
    """#2171: f(1, 2) was traced as flag=2."""

    @trace_calls()
    def f(first, *args, flag=False):
        return None

    f(1, 2, 3, flag=True)

    assert any("(first=1, 2, 3, flag=True)" in x for x in lines)


def test_traced_generator_is_timed_through_exhaustion(lines) -> None:
    """#2165: completion was logged before the first yield."""

    @trace_calls(show_return=True)
    def gen(fail: bool = False):
        yield 1
        if fail:
            raise ValueError("boom")
        return 2

    it = gen()
    assert next(it) == 1
    assert not any("returned" in x for x in lines)
    with pytest.raises(StopIteration) as stop:
        next(it)
    assert stop.value.value == 2
    assert any("returned 2" in x for x in lines)

    with pytest.raises(ValueError, match="boom"):
        list(gen(fail=True))
    assert any("raised ValueError: boom" in x for x in lines)
