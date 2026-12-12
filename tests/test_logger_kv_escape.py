"""Messages with '=<' must render instead of raising a loguru error (#1302)."""

from __future__ import annotations

import io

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
