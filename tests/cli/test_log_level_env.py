"""cli.py must not export a fallback LOG_LEVEL that overrides the config (#1301)."""

from __future__ import annotations

import os
import runpy
from pathlib import Path

_CLI = Path(__file__).resolve().parents[2] / "src" / "cli.py"


def _ns():
    ns = runpy.run_path(str(_CLI))
    ns["_configure_logging"].__globals__["_setup_root_logging"] = lambda **kw: None
    return ns


def test_no_log_level_export_without_request(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    _ns()["_configure_logging"](False, None)
    assert "LOG_LEVEL" not in os.environ


def test_verbose_exports_debug(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    _ns()["_configure_logging"](True, None)
    assert os.environ["LOG_LEVEL"] == "DEBUG"
    monkeypatch.delenv("LOG_LEVEL")
