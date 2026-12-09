"""Audit footnote describes the exported run the tables read (#1031)."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


def test_footnote_uses_exported_run_not_live_run(monkeypatch):
    sys.path.insert(0, str(SRC))
    try:
        import thesis_mlflow_results as tmr
        import thesis_tables
    finally:
        sys.path.remove(str(SRC))

    exported_run = {
        "run_name": "exported_run",
        "source": {
            "exported_at_utc": "2026-09-02T15:41:55+00:00",
            "results_file_mtime_utc": "2026-09-01T20:52:20+00:00",
        },
    }
    monkeypatch.setattr(
        tmr,
        "_load_experiment_snapshot_from_export",
        lambda name: tmr.ExperimentSnapshot(name, None, exported_run),
    )
    notes = []
    monkeypatch.setattr(thesis_tables, "table_note", lambda **kw: notes.append(kw))

    live = {
        "run_name": "live_eval_run",
        "start_time": "2026-09-01T16:51:00",
        "_experiment_name": "scen",
    }
    tmr.show_table_meta(live, audit=True)

    text = notes[0]["note"]
    assert "exported_run" in text and "live_eval_run" not in text
    assert "2026-09-01T20:52:20" in text
    assert "rendered at commit:" in text and "| commit:" not in text
