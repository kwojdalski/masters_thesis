"""Issue #976: a plot export must leave exactly one evaluation in its dir."""

from pathlib import Path

import pytest

from scripts import export_algo_comparison_plots, export_rollout_plots_to_thesis


@pytest.mark.parametrize(
    "module", [export_rollout_plots_to_thesis, export_algo_comparison_plots]
)
def test_clear_previous_export_removes_older_evaluations(module, tmp_path: Path):
    old = "2026-09-05T00-00-00"
    for name in (f"{old}_equity_data.parquet", f"{old}_plot_meta.json"):
        (tmp_path / name).write_text("x")
    (tmp_path / "provenance.json").write_text("{}")

    module._clear_previous_export(tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["provenance.json"]
