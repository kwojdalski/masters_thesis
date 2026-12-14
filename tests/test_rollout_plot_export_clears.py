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


@pytest.mark.parametrize(
    "module", [export_rollout_plots_to_thesis, export_algo_comparison_plots]
)
def test_clear_snapshot_removes_other_splits(module, tmp_path: Path):
    """Issue #1434: frames from another split must not survive an export."""
    for split in ("test", "val"):
        (tmp_path / split).mkdir()
        (tmp_path / split / "old_equity_data.parquet").write_text("x")
        (tmp_path / split / "old_plot_meta.json").write_text("{}")
    (tmp_path / "provenance.json").write_text("{}")

    module._clear_snapshot(tmp_path)

    assert not list(tmp_path.rglob("*_data.parquet"))
    assert not list(tmp_path.rglob("*_plot_meta.json"))
    assert not (tmp_path / "provenance.json").exists()


def test_rollout_export_leaves_only_its_own_split(tmp_path: Path, monkeypatch):
    """Issue #1434: a val export must not leave an earlier run's test frames."""
    import json
    import sys

    import pandas as pd

    module = export_rollout_plots_to_thesis
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)

    def make_run(run_id: str, split: str, prefix: str, steps: int) -> None:
        d = tmp_path / "mlruns" / "1" / run_id / "artifacts" / "evaluation_plots"
        d = d / split
        d.mkdir(parents=True)
        pd.DataFrame(
            {"Steps": range(10), "Portfolio_Value": [1.0] * 10, "Run": ["X"] * 10}
        ).to_parquet(d / f"{prefix}_equity_data.parquet")
        (d / f"{prefix}_plot_meta.json").write_text(
            json.dumps({"training_steps": steps})
        )

    make_run("runA", "test", "20260101_000000", 200_000)
    make_run("runB", "val", "20260201_000000", 3_000_000)
    for run_id, split in (("runA", "test"), ("runB", "val")):
        monkeypatch.setattr(
            sys,
            "argv",
            ["x", "--experiment-name", "exp", run_id, "--splits", split],
        )
        assert module.main() == 0

    root = tmp_path / "thesis" / "qmd" / "results" / "exp" / "evaluation_plots"
    assert not list((root / "test").glob("*"))
    assert len(list((root / "val").glob("*"))) == 2
    provenance = json.loads((root / "provenance.json").read_text())
    assert provenance["run_id"] == "runB"
    assert provenance["split"] == "val"
    assert provenance["training_steps"] == 3_000_000
