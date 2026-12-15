"""Multi-seed cells in the thesis results tables (#859)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.test_h1_table_benchmarks import _run_h1_cell

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"
sys.path.insert(0, str(SRC))
try:
    import thesis_tables
finally:
    sys.path.remove(str(SRC))


def _multi_seed(n_seeds: int = 10, n_return: int = 10) -> dict:
    return {
        "total_return": 3.05,
        "sharpe_ratio": 5.0,
        thesis_tables.SEED_DISTRIBUTION_KEY: {
            "n_seeds": n_seeds,
            "summary": {
                "total_return": {"n": n_return, "mean": 2.5, "std": 0.25},
                "sharpe_ratio": {"n": n_seeds, "mean": 4.0, "std": None},
            },
        },
    }


def test_single_run_cells_render_as_fmt_val() -> None:
    metrics = {"total_return": 3.0494, "sharpe_ratio": None}
    assert thesis_tables.fmt_metric(metrics, "total_return", ".2%") == "304.94%"
    assert thesis_tables.fmt_metric(metrics, "sharpe_ratio", ".3f") == "—"
    assert thesis_tables.seed_count_label("TD3", metrics) == "TD3"
    # A block from a one-seed sweep is not a distribution.
    one = {"total_return": 0.1, "__seed_distribution__": {"n_seeds": 1, "summary": {}}}
    assert thesis_tables.fmt_metric(one, "total_return", ".2%") == "10.00%"


def test_multi_seed_cells_render_mean_and_std() -> None:
    metrics = _multi_seed()
    assert (
        thesis_tables.fmt_metric(metrics, "total_return", ".2%") == "250.00% (25.00%)"
    )
    assert thesis_tables.fmt_metric(metrics, "sharpe_ratio", ".3f") == "4.000"
    assert thesis_tables.fmt_metric(metrics, "win_rate", ".2%") == "—"
    assert thesis_tables.seed_count_label("TD3", metrics) == "TD3 (10 seeds)"
    assert thesis_tables.metric_value(metrics, "total_return") == 2.5


def test_partial_seed_coverage_is_marked() -> None:
    cell = thesis_tables.fmt_metric(_multi_seed(n_return=7), "total_return", ".2%")
    assert cell == "250.00% (25.00%) [n=7]"


def test_comparison_rows_use_seed_means_for_deltas() -> None:
    cols = [("total_return", "Return", ".2%")]
    rows = thesis_tables.build_comparison_rows(
        [("Base", {"total_return": 2.0}, True), ("Arm", _multi_seed(), False)],
        cols,
        index_col="Arm",
    )
    assert rows[0] == {"Arm": "Base", "Return": "200.00%", "Δ Return": "(baseline)"}
    assert rows[1]["Arm"] == "Arm (10 seeds)"
    assert rows[1]["Return"] == "250.00% (25.00%)"
    assert rows[1]["Δ Return"] == "+50.00%"


@pytest.mark.parametrize("multi", [False, True])
def test_h1_table_renders_seed_distribution(monkeypatch, multi: bool) -> None:
    metrics = _multi_seed() if multi else {"total_return": 3.0494}
    namespace, _ = _run_h1_cell(monkeypatch, metrics)
    td3 = namespace["h1_df"].iloc[0]
    if multi:
        assert td3["Algorithm"] == "TD3 (10 seeds)"
        assert td3["Return"] == "250.00% (25.00%)"
    else:
        assert td3["Algorithm"] == "TD3"
        assert td3["Return"] == "304.94%"
