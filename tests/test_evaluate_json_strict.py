"""evaluate results.json is strict JSON: NaN becomes null (#1131)."""

from __future__ import annotations

import io
import json

import numpy as np

from cli.commands.evaluate_command import _dump_json
from trading_rl.evaluation.metrics import MetricReport


def test_nan_and_inf_are_written_as_null() -> None:
    buf = io.StringIO()
    _dump_json(
        {"test": {"report": MetricReport.all_nan(), "x": np.float64("inf"), "y": 1.5}},
        buf,
    )
    assert "NaN" not in buf.getvalue()
    assert "Infinity" not in buf.getvalue()
    data = json.loads(buf.getvalue(), parse_constant=lambda c: pytest_fail(c))
    assert data["test"]["x"] is None and data["test"]["y"] == 1.5
    assert data["test"]["report"]["sharpe_ratio"] is None


def pytest_fail(token: str):
    raise AssertionError(f"bare {token} token in JSON")
