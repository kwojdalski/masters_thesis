"""Table H1 must not silently drop its benchmark rows (#1568)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


def _run_h1_cell(monkeypatch, metrics: dict) -> tuple[dict, list[str]]:
    """Exec the tbl-h1-algo-comparison cell with ``metrics`` for every scenario."""
    monkeypatch.syspath_prepend(str(_SRC))
    import thesis_mlflow_results
    import thesis_tables

    monkeypatch.setattr(
        thesis_mlflow_results, "load_scenario_metrics", lambda name, **kw: metrics
    )
    shown: list[str] = []
    monkeypatch.setattr(
        thesis_tables, "display", lambda *objs: shown.extend(str(o.data) for o in objs)
    )
    src = (_SRC / "06-00-results.qmd").read_text()
    match = re.search(r"#\| label: tbl-h1-algo-comparison\n(.*?)```", src, re.S)
    assert match is not None
    namespace = {
        "show_table_meta": lambda *a, **k: None,
        "finished": None,
        "_audit": False,
    }
    exec(match.group(1), namespace)  # noqa: S102 -- runs the committed qmd cell
    return namespace, shown


@pytest.mark.parametrize(
    ("per_symbol", "expect_rows"),
    [
        (
            {
                "test_AAPL": {
                    "benchmarks": {
                        k: {"benchmark_metrics": {"total_return": 0.1}}
                        for k in ("buy_and_hold", "twap", "vwap")
                    }
                }
            },
            True,
        ),
        (None, False),
    ],
)
def test_missing_benchmarks_are_reported(monkeypatch, per_symbol, expect_rows) -> None:
    metrics = {"total_return": 1.0}
    if per_symbol is not None:
        metrics["__per_symbol__"] = per_symbol
    namespace, shown = _run_h1_cell(monkeypatch, metrics)

    labels = namespace["h1_df"]["Algorithm"].tolist()
    notices = [s for s in shown if "Benchmark rows missing" in s]
    if expect_rows:
        assert labels[-3:] == ["Buy-and-Hold", "TWAP", "VWAP"]
        assert notices == []
    else:
        assert "Buy-and-Hold" not in labels
        assert len(notices) == 1 and "TWAP" in notices[0]
