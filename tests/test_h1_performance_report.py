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


def _bench(sharpe: float) -> dict:
    return {"benchmark_metrics": {"sharpe_ratio": sharpe}, "relative_metrics": {}}


def test_partially_covered_benchmark_keeps_a_row_and_notice(
    h1, tmp_path: Path, monkeypatch, capsys
) -> None:
    """A benchmark missing for one symbol vanished without notice (#1977)."""
    import json
    import sys

    import yaml

    full = {"buy_and_hold": _bench(0.01), "vwap": _bench(0.02)}
    results = {
        "test_AAPL": {"metrics": {"sharpe_ratio": 0.2}, "benchmarks": full},
        "test_MSFT": {"metrics": {"sharpe_ratio": 0.2}, "benchmarks": full},
        "test_TSLA": {
            "metrics": {"sharpe_ratio": 0.2},
            "benchmarks": {"buy_and_hold": _bench(0.01)},
        },
    }
    run = tmp_path / "td3"
    run.mkdir()
    (run / "results.json").write_text(json.dumps(results))
    config = tmp_path / "h1.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "agents": [{"label": "TD3", "log_dir": str(run)}],
                "benchmarks": [
                    {"name": "buy_and_hold", "label": "Buy & Hold"},
                    {"name": "twap", "label": "TWAP"},
                    {"name": "vwap", "label": "VWAP"},
                ],
            }
        )
    )
    monkeypatch.setenv("COLUMNS", "250")
    monkeypatch.setattr(sys, "argv", ["h1", "--config", str(config)])
    h1.main()
    out = capsys.readouterr().out

    assert "VWAP (partial)" in out
    assert "vwap: missing for TSLA" in out
    # Absent for every symbol: never evaluated, so still no row.
    assert "TWAP" not in out
    assert h1.benchmark_coverage_gaps(run, "test", ["buy_and_hold", "vwap"]) == {
        "vwap": ["TSLA"]
    }


def test_no_results_hint_names_a_working_evaluate_command(
    h1, tmp_path: Path, monkeypatch, capsys
) -> None:
    """The hint used a nonexistent --components option and wrote elsewhere (#1978)."""
    import sys

    import yaml

    config = tmp_path / "h1.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "agents": [{"label": "TD3", "log_dir": "output/experiments/td3_x"}],
                "benchmarks": [],
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["h1", "--config", str(config), "--results-root", str(tmp_path / "r")],
    )
    with pytest.raises(SystemExit):
        h1.main()
    out = capsys.readouterr().out

    assert "--components" not in out
    log_dir = tmp_path / "r" / "td3_x"
    assert (
        "uv run python src/cli.py evaluate pooled/td3_x --per-symbol "
        "--only metrics --only benchmarks "
        f"--output {log_dir} --config-override logging.log_dir={log_dir}"
    ) in out
