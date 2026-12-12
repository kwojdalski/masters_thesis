"""Argument validation in cli.py (#1400, #1401)."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from typer.testing import CliRunner

_CLI = Path(__file__).resolve().parents[2] / "src" / "cli.py"


@pytest.fixture(scope="module")
def app():
    return runpy.run_path(str(_CLI))["app"]


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "x", "--trials", "0"],
        ["train", "x", "--trials", "3", "--interactive"],
        ["guardrail", "check", "foo", "--all"],
    ],
)
def test_rejected(app, argv):
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 2, result.output
