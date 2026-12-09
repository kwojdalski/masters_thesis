"""Regression tests for small fixes in scripts/ (#997, #1025)."""

from scripts import diff_scenarios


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
