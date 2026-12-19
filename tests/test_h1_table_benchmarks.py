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


_THREE_SEEDS = {
    "n_seeds": 3,
    "reference_seed": 42,
    "summary": {"total_return": {"mean": 0.5, "std": 0.2, "n": 3}},
}


@pytest.mark.parametrize("seeds", [None, _THREE_SEEDS])
def test_per_symbol_relation_matches_seed_basis(monkeypatch, seeds) -> None:
    """#1805: Table 4 claimed to average Table 5 even for a seed-mean TD3 row."""
    metrics = {"total_return": 1.0}
    if seeds is not None:
        metrics["__seed_distribution__"] = seeds
    _, shown = _run_h1_cell(monkeypatch, metrics)

    notes = [s for s in shown if "**Note:**" in s]
    assert len(notes) == 1
    if seeds is None:
        assert "the per-instrument values are in @tbl-h1-per-symbol" in notes[0]
    else:
        assert "reference seed 42 only" in notes[0]
        assert "the per-instrument values are in" not in notes[0]


@pytest.mark.parametrize("seeds", [None, _THREE_SEEDS])
def test_per_symbol_table_labels_reference_seed(monkeypatch, seeds) -> None:
    """#1805: Table 5 showed one seed of a sweep without saying so."""
    monkeypatch.syspath_prepend(str(_SRC))
    import thesis_mlflow_results
    import thesis_tables

    metrics = {"total_return": 1.0}
    if seeds is not None:
        metrics["__seed_distribution__"] = seeds
    monkeypatch.setattr(
        thesis_mlflow_results, "load_scenario_metrics", lambda name, **kw: metrics
    )
    monkeypatch.setattr(
        thesis_mlflow_results,
        "load_scenario_per_symbol_metrics",
        lambda name, **kw: {"AAPL": {"total_return": 0.1, "n_steps": 10}},
    )
    shown: list[str] = []
    monkeypatch.setattr(
        thesis_tables, "display", lambda *objs: shown.extend(str(o.data) for o in objs)
    )
    src = (_SRC / "06-00-results.qmd").read_text()
    match = re.search(r"#\| label: tbl-h1-per-symbol\n(.*?)```", src, re.S)
    assert match is not None
    namespace = {
        "_H1_EXPERIMENT": "td3",
        "show_table_meta": lambda *a, **k: None,
        "finished": None,
        "_audit": False,
    }
    exec(match.group(1), namespace)  # noqa: S102 -- runs the committed qmd cell

    notes = [s for s in shown if "**Note:**" in s]
    assert len(notes) == 1
    assert ("Reference seed 42 of 3" in notes[0]) == (seeds is not None)


def test_partially_missing_benchmark_is_named(monkeypatch) -> None:
    """#1807: a benchmark absent for one instrument was shown without a notice."""
    full = {
        k: {"benchmark_metrics": {"total_return": 0.1}}
        for k in ("buy_and_hold", "twap", "vwap")
    }
    partial = {k: v for k, v in full.items() if k != "twap"}
    metrics = {
        "total_return": 1.0,
        "__per_symbol__": {
            "test_AAPL": {"benchmarks": full},
            "test_META": {"benchmarks": partial},
        },
    }
    _, shown = _run_h1_cell(monkeypatch, metrics)

    notices = [s for s in shown if "Benchmark rows incomplete" in s]
    assert len(notices) == 1
    assert "TWAP: missing for test_META" in notices[0]
    assert "VWAP" not in notices[0]
