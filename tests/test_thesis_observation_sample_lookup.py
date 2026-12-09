"""find_observation_sample prefers a symbol-qualified file in any directory (#1030)."""

import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


def test_qualified_snapshot_beats_pooled_local_file(monkeypatch, tmp_path):
    sys.path.insert(0, str(SRC))
    try:
        import thesis_mlflow_results as tmr
    finally:
        sys.path.remove(str(SRC))
    monkeypatch.setattr(tmr, "_repo_root", lambda: tmp_path)
    local = tmp_path / "eval_results" / "evaluation_data"
    snap = tmp_path / "thesis" / "qmd" / "results" / "observation_samples"
    local.mkdir(parents=True)
    snap.mkdir(parents=True)
    pd.DataFrame({"src": ["pooled"]}).to_parquet(
        local / "test_observations_head_5000.parquet"
    )
    pd.DataFrame({"src": ["aapl"]}).to_parquet(
        snap / "test_AAPL_observations_head_500.parquet"
    )

    assert tmr.find_observation_sample("test", "AAPL")["src"].iloc[0] == "aapl"
    # Without a symbol the first directory wins, as before.
    assert tmr.find_observation_sample("test")["src"].iloc[0] == "pooled"
