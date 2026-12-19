"""Regression tests for the data-quality-auditor skill scripts."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = (
    Path(__file__).resolve().parents[1] / ".claude/skills/data-quality-auditor/scripts"
)


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


profiler = _load("data_profiler")
missing = _load("missing_value_analyzer")
outliers = _load("outlier_detector")


def _run(module: ModuleType, monkeypatch, capsys, csv_file: Path, *args: str) -> str:
    """Run a script's main() on a CSV file and return its stdout."""
    argv = [module.__name__, "--file", str(csv_file), *args]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    return capsys.readouterr().out


@pytest.mark.parametrize("module", [profiler, missing, outliers])
def test_duplicate_headers_are_rejected(module, tmp_path: Path, monkeypatch, capsys):
    """Issue #2001: header a,a with row 1,2 read the value 2 twice."""
    csv_file = tmp_path / "d.csv"
    csv_file.write_text("a,a\n1,2\n")
    with pytest.raises(SystemExit) as exc:
        _run(module, monkeypatch, capsys, csv_file)
    assert exc.value.code == 1
    assert "duplicate column names: a" in capsys.readouterr().err
