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


def _render(message: str) -> str:
    buf = io.StringIO()
    handler_id = _logger.add(
        buf,
        format=_make_kv_format("<level>{message}</level>"),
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
def test_backslashes_render_verbatim(message):
    """#1443: a trailing backslash escaped the closing tag and dropped the line."""
    # startswith: other tests may install a global patcher that appends a
    # worker suffix to every message.
    assert _render(message).startswith(message)
