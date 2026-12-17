"""Messages with '=<' must render instead of raising a loguru error (#1302)."""

from __future__ import annotations

import io

import pytest
from loguru import logger as _logger

from logger.core import _make_kv_format


def test_equals_followed_by_angle_bracket_renders():
    buf = io.StringIO()
    handler_id = _logger.add(
        buf,
        format=_make_kv_format("{message}"),
        colorize=True,
        catch=False,
    )
    try:
        _logger.warning("failed err=<urlopen error x> env=<object object>")
    finally:
        _logger.remove(handler_id)
    assert "urlopen error x" in buf.getvalue()


def _render(message: str, fmt: str = "<level>{message}</level>") -> str:
    buf = io.StringIO()
    handler_id = _logger.add(
        buf,
        format=_make_kv_format(fmt),
        colorize=False,
        catch=False,
    )
    try:
        _logger.info("{}", message)
    finally:
        _logger.remove(handler_id)
    return buf.getvalue().rstrip("\n")


@pytest.mark.parametrize(
    "message",
    [
        "path=C:\\dir\\",
        "trailing backslash\\",
        "x=1\\",
        "two\\\\",
        "a\\<b",
        "a\\\\<b",
        "w=a\\b",
        "x=1 <tag> y=2",
        "a\\<b>",
        "a\\\\<red>x</red>",
        "a<b c>",
        "v=</red>",
    ],
)
@pytest.mark.parametrize(
    "fmt",
    ["<level>{message}</level>", "{message}", "<green>x</green> - {message}"],
)
def test_backslashes_render_verbatim(message, fmt):
    """#1443: a trailing backslash escaped the closing tag and dropped the line.

    #1629: formats with no tag after the message printed it with doubled
    trailing backslashes.
    """
    prefix = "x - " if fmt.startswith("<green>") else ""
    # startswith: other tests may install a global patcher that appends a
    # worker suffix to every message.
    out = _render(message, fmt)
    assert out.startswith(prefix + message)
    # startswith alone misses a doubled trailing backslash.
    assert not out[len(prefix + message) :].startswith("\\")
