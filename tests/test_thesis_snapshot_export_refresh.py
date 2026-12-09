"""export_experiment_snapshot must only refresh its own outputs (#1035)."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


def test_clear_keeps_other_exporters_output(tmp_path):
    sys.path.insert(0, str(SRC))
    try:
        import thesis_mlflow_results as tmr
    finally:
        sys.path.remove(str(SRC))
    (tmp_path / "peek").mkdir()
    (tmp_path / "peek" / "a.csv").write_text("x")
    (tmp_path / "evaluation_plots_comparison").mkdir()
    (tmp_path / "latest_finished").mkdir()
    (tmp_path / "latest_finished" / "run.json").write_text("{}")
    (tmp_path / "manifest.json").write_text("{}")

    tmr._clear_snapshot_outputs(tmp_path)

    assert (tmp_path / "peek" / "a.csv").exists()
    assert (tmp_path / "evaluation_plots_comparison").exists()
    assert not (tmp_path / "latest_finished").exists()
    assert not (tmp_path / "manifest.json").exists()
