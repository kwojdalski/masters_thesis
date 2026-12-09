"""Regression tests for small fixes in scripts/ (#997, #1025)."""

from pathlib import Path

from scripts import compare_equity_curves, diff_scenarios


def test_diff_scenarios_distinguishes_equal_length_path_lists():
    """Issue #1025."""
    a = diff_scenarios._flatten(
        {"data": {"data_paths": ["a_2026-02-25", "b_2026-02-25"]}}
    )
    b = diff_scenarios._flatten(
        {"data": {"data_paths": ["a_2026-03-09", "b_2026-03-09"]}}
    )
    assert a["data.data_paths"] != b["data.data_paths"]
    assert a["data.data_paths"].startswith("[2 paths")


def test_compare_equity_curves_reads_per_symbol_csv(tmp_path: Path):
    """Issue #997."""
    name = "val_META_portfolio_value_plot.csv"
    assert compare_equity_curves._csv_path(tmp_path, "val", "META") == tmp_path / name
    nested = tmp_path / "per_symbol" / "META" / name
    nested.parent.mkdir(parents=True)
    nested.write_text("Run,Portfolio_Value\n")
    assert compare_equity_curves._csv_path(tmp_path, "val", "META") == nested
