"""Rendering of the H1 performance report (scripts/h1_performance_report.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from rich.console import Console

from trading_rl.evaluation.results_io import SplitEntry


@pytest.fixture(scope="module")
def h1():
    spec = importlib.util.spec_from_file_location(
        "h1_performance_report", Path("scripts/h1_performance_report.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _render(table) -> str:
    console = Console(width=200, record=True)
    console.print(table)
    return console.export_text()


@pytest.mark.parametrize(
    ("kind", "suffix"),
    [
        ("pooled", "[pooled]"),
        ("training", "[training-written, first file only]"),
    ],
)
def test_lowercase_basis_is_shown_in_title(h1, kind: str, suffix: str) -> None:
    """Rich swallowed a lowercase bracketed basis as a markup tag (#1976)."""
    resolved = SplitEntry({"metrics": {"sharpe_ratio": 1.0}}, kind, [])
    out = _render(h1.build_agent_table("TD3", resolved, []))
    assert f"TD3 vs Benchmarks {suffix}" in out
