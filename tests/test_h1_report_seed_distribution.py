"""Seed distribution in the H1 report (#859)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml


@pytest.fixture(scope="module")
def h1():
    spec = importlib.util.spec_from_file_location(
        "h1_performance_report", Path("scripts/h1_performance_report.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, total_return: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"test": {"metrics": {"total_return": total_return}}}))


def _run(h1, tmp_path: Path, monkeypatch, capsys) -> str:
    config = tmp_path / "h1.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "agents": [
                    {"label": "Sweep", "log_dir": str(tmp_path / "sweep")},
                    {"label": "Single", "log_dir": str(tmp_path / "single")},
                ],
                "benchmarks": [],
            }
        )
    )
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(sys, "argv", ["h1", "--config", str(config)])
    h1.main()
    return capsys.readouterr().out


def test_seed_distribution_is_printed_for_a_sweep_only(
    h1, tmp_path: Path, monkeypatch, capsys
) -> None:
    for seed, value in ((42, 0.1), (43, 0.2), (44, 0.3)):
        _write(tmp_path / "sweep" / f"seed_{seed}" / "results.json", value)
    _write(tmp_path / "single" / "results.json", 0.5)

    out = _run(h1, tmp_path, monkeypatch, capsys)

    assert "Sweep seed distribution (3 seeds: 42, 43, 44)" in out
    assert "Single seed distribution" not in out
    # Return row: n=3, mean 20.00%, sd 10.00%, t(0.975, 2) interval.
    row = next(line for line in out.splitlines() if "Return" in line and "3" in line)
    assert "20.00%" in row and "10.00%" in row
    assert "[-4.84%, 44.84%]" in row


def test_seed_table_reports_partial_coverage(h1) -> None:
    from trading_rl.evaluation.results_io import SplitEntry

    entries = [
        ("1", SplitEntry({"metrics": {"sharpe_ratio": 1.0}}, "pooled", [])),
        ("2", SplitEntry({"metrics": {"sharpe_ratio": None}}, "pooled", [])),
    ]
    table = h1.build_seed_table("Agent", entries)
    n_col = next(c for c in table.columns if c.header == "n")
    std_col = next(c for c in table.columns if c.header == "Std")
    assert str(n_col._cells[0]) == "1"
    assert str(std_col._cells[0]) == "—"
