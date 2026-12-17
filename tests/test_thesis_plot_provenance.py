"""Exported rollout provenance carries split and a checkpoint check (#1032)."""

import json
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


def _build(tmp_path, monkeypatch, trained_steps, rollout_steps, split):
    sys.path.insert(0, str(SRC))
    try:
        import thesis_mlflow_results as tmr
    finally:
        sys.path.remove(str(SRC))
    root = tmp_path / "scen" / "evaluation_plots"
    (root / "test").mkdir(parents=True)
    pd.DataFrame({"a": [1]}).to_parquet(root / "test" / "t_rewards_data.parquet")
    (root / "provenance.json").write_text(
        json.dumps({"run_id": "r", "split": split, "n_obs": 1, "symbols": ["AAPL"]})
    )
    monkeypatch.setattr(
        tmr, "_experiment_snapshot_dir", lambda name, **k: tmp_path / name
    )
    monkeypatch.setattr(
        tmr,
        "find_evaluation_plot_data",
        lambda *a, **k: {"rewards": 1, "training_steps": rollout_steps},
    )
    monkeypatch.setattr(
        tmr,
        "load_experiment_hyperparams",
        lambda name: {"trained_steps": trained_steps},
    )
    return tmr.find_exported_plot_data("scen")


def test_checkpoint_match_and_split_reported(tmp_path, monkeypatch):
    _, prov = _build(tmp_path, monkeypatch, 3_000_000, 3_000_000, "test")
    assert prov["same_checkpoint_as_tables"] is True
    assert prov["split"] == "test"


def test_checkpoint_mismatch_detected(tmp_path, monkeypatch):
    _, prov = _build(tmp_path, monkeypatch, 3_000_000, 200_000, "val")
    assert prov["same_checkpoint_as_tables"] is False
    assert prov["split"] == "val"


def test_split_is_the_directory_actually_read(tmp_path, monkeypatch):
    """#1685: a val export must not be captioned as the test split.

    export_rollout_plots_to_thesis.py --splits val,train records no single
    split; the reader then picks val/ itself, and the provenance must say so.
    """
    sys.path.insert(0, str(SRC))
    try:
        import thesis_mlflow_results as tmr
    finally:
        sys.path.remove(str(SRC))
    root = tmp_path / "scen" / "evaluation_plots"
    for split in ("val", "train"):
        (root / split).mkdir(parents=True)
        pd.DataFrame({"a": [1]}).to_parquet(root / split / "t_rewards_data.parquet")
    (root / "provenance.json").write_text(
        json.dumps({"run_id": "r", "splits": ["val", "train"]})
    )
    monkeypatch.setattr(
        tmr, "_experiment_snapshot_dir", lambda name, **k: tmp_path / name
    )
    monkeypatch.setattr(tmr, "load_experiment_hyperparams", lambda name: {})
    data, prov = tmr.find_exported_plot_data("scen")
    assert data.get("rewards") is not None
    assert prov["split"] == "val"
