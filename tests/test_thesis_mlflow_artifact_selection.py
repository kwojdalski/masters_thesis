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


def _parquet(path: Path) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"split": [path.parent.name]}).to_parquet(path)


def test_per_symbol_plot_data_prefers_test_over_val(tmr, tmp_path):
    """X1: val_<SYM>/ sorted after test_<SYM>/ and won the files[-1] pick."""
    plots = tmp_path / "evaluation_plots"
    _parquet(plots / "test_AAPL" / "t1_rewards_data.parquet")
    _parquet(plots / "val_AAPL" / "t2_rewards_data.parquet")
    (plots / "val_AAPL" / "t2_plot_meta.json").write_text('{"split": "val"}')
    (plots / "test_AAPL" / "t1_plot_meta.json").write_text('{"split": "test"}')

    data = tmr.find_evaluation_plot_data(str(tmp_path))

    assert data["rewards"]["split"].iloc[0] == "test_AAPL"
    assert data["split"] == "test"


def test_final_plots_are_found_under_their_split_dir(tmr, tmp_path):
    """X9: final plots live in evaluation_plots/<split>/, not at its root."""
    final = tmp_path / "evaluation_plots" / "test" / "t1_rewards.png"
    temp = tmp_path / "evaluation_plots_temp" / "val" / "step_1" / "t0_rewards.png"
    for path in (final, temp):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")

    assert tmr.find_evaluation_plots(str(tmp_path))["rewards"] == final
