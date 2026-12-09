"""Regression tests for artifact selection in thesis_mlflow_results (#960)."""

import json
import os
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


@pytest.fixture(scope="module")
def tmr():
    sys.path.insert(0, str(SRC))
    try:
        import thesis_mlflow_results
    finally:
        sys.path.remove(str(SRC))
    return thesis_mlflow_results


def _write(path: Path, payload: dict, mtime: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    os.utime(path, (mtime, mtime))


def test_per_symbol_dirs_are_not_taken_as_pooled(tmr, tmp_path):
    _write(tmp_path / "evaluation_data/test_TSLA/metrics.json", {"r": 5.18}, 2000)
    assert tmr.load_latest_evaluation_report(str(tmp_path)) is None


def test_split_preference_beats_newer_mtime(tmr, tmp_path):
    _write(tmp_path / "evaluation_data/test/metrics.json", {"r": 3.05}, 1000)
    _write(tmp_path / "evaluation_data/val/metrics.json", {"r": 9.0}, 3000)
    assert tmr.load_latest_evaluation_report(str(tmp_path)) == {"r": 3.05}
