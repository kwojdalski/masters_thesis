"""Regression tests for artifact selection in thesis_mlflow_results (#960)."""

import json
import os
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


@pytest.fixture(scope="module")
def tmr():
    sys.path.insert(0, str(SRC))
    try:
        import thesis_mlflow_results
    finally:
        sys.path.remove(str(SRC))
    return thesis_mlflow_results


def _write(path: Path, payload: dict, mtime: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    os.utime(path, (mtime, mtime))


def test_per_symbol_dirs_are_not_taken_as_pooled(tmr, tmp_path):
    _write(tmp_path / "evaluation_data/test_TSLA/metrics.json", {"r": 5.18}, 2000)
    assert tmr.load_latest_evaluation_report(str(tmp_path)) is None


def test_split_preference_beats_newer_mtime(tmr, tmp_path):
    _write(tmp_path / "evaluation_data/test/metrics.json", {"r": 3.05}, 1000)
    _write(tmp_path / "evaluation_data/val/metrics.json", {"r": 9.0}, 3000)
    assert tmr.load_latest_evaluation_report(str(tmp_path)) == {
        "r": 3.05,
        "__source_split__": "test",
    }


def _parquet(path: Path) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"split": [path.parent.name]}).to_parquet(path)


def test_per_symbol_plot_data_prefers_test_over_val(tmr, tmp_path):
    """X1: val_<SYM>/ sorted after test_<SYM>/ and won the files[-1] pick."""
    plots = tmp_path / "evaluation_plots"
    _parquet(plots / "test_AAPL" / "t1_rewards_data.parquet")
    _parquet(plots / "val_AAPL" / "t2_rewards_data.parquet")
    (plots / "val_AAPL" / "t2_plot_meta.json").write_text('{"split": "val"}')
    (plots / "test_AAPL" / "t1_plot_meta.json").write_text('{"split": "test"}')

    data = tmr.find_evaluation_plot_data(str(tmp_path))

    assert data["rewards"]["split"].iloc[0] == "test_AAPL"
    assert data["split"] == "test"


def test_per_symbol_plot_data_is_never_merged_across_symbols(tmr, tmp_path):
    """#1324: files[-1] over all test_<SYM>/ dirs returned the last symbol."""
    plots = tmp_path / "evaluation_plots"
    _parquet(plots / "test_AMZN" / "t1_rewards_data.parquet")
    _parquet(plots / "test_TSLA" / "t1_rewards_data.parquet")

    assert tmr.find_evaluation_plot_data(str(tmp_path)) == {}
    data = tmr.find_evaluation_plot_data(str(tmp_path), symbol="AMZN")
    assert data["rewards"]["split"].iloc[0] == "test_AMZN"


def test_plot_frames_come_from_one_evaluation(tmr, tmp_path):
    """#1565: each frame and the meta were picked independently (files[-1])."""
    plots = tmp_path / "evaluation_plots"
    # A val evaluation with every frame; a test evaluation without equity.
    for frame in ("rewards", "actions", "equity"):
        _parquet(plots / "val" / f"t1_{frame}_data.parquet")
    (plots / "val" / "t1_plot_meta.json").write_text('{"training_steps": 1}')
    for frame in ("rewards", "actions"):
        _parquet(plots / "test" / f"t2_{frame}_data.parquet")
    (plots / "test" / "t2_plot_meta.json").write_text('{"training_steps": 2}')
    # An older test evaluation (resumed run) that did write equity.
    _parquet(plots / "test" / "t0_equity_data.parquet")
    (plots / "test" / "t0_plot_meta.json").write_text('{"training_steps": 0}')

    data = tmr.find_evaluation_plot_data(str(tmp_path))

    assert data["rewards"]["split"].iloc[0] == "test"
    assert data["training_steps"] == 2
    assert "equity" not in data


def test_final_plots_are_found_under_their_split_dir(tmr, tmp_path):
    """X9: final plots live in evaluation_plots/<split>/, not at its root."""
    final = tmp_path / "evaluation_plots" / "test" / "t1_rewards.png"
    temp = tmp_path / "evaluation_plots_temp" / "val" / "step_1" / "t0_rewards.png"
    for path in (final, temp):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")

    assert tmr.find_evaluation_plots(str(tmp_path))["rewards"] == final


def test_mlflow_tier_honours_requested_split_and_warns(tmr, tmp_path, monkeypatch):
    """X10: the MLflow tier ignored ``split`` and never warned on a mismatch."""
    from types import SimpleNamespace

    _write(tmp_path / "evaluation_data/test/metrics.json", {"r": 1.0}, 1000)
    _write(tmp_path / "evaluation_data/val/metrics.json", {"r": 2.0}, 1000)
    run = {"artifact_uri": str(tmp_path), "evaluation_report": {"r": 1.0}}
    monkeypatch.setattr(tmr, "thesis_results_root", lambda: tmp_path / "none")
    monkeypatch.setattr(
        tmr,
        "_load_experiment_snapshot_from_mlflow",
        lambda name: SimpleNamespace(latest_finished=run),
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        tmr, "_logger", SimpleNamespace(warning=warnings.append), raising=False
    )

    assert tmr.load_scenario_metrics("scen", split="val")["r"] == 2.0
    assert warnings == []

    (tmp_path / "evaluation_data/val/metrics.json").unlink()
    assert tmr.load_scenario_metrics("scen", split="val")["r"] == 1.0
    assert len(warnings) == 1 and "'test' split" in warnings[0]


def test_running_live_run_does_not_hide_exported_finished_run(tmr, monkeypatch):
    """#1566: a lone RUNNING run in mlflow.db dropped the exported finished run."""
    running = {"run_name": "retrain-in-progress"}
    exported = {"run_name": "exported_run"}
    monkeypatch.setattr(
        tmr,
        "_load_experiment_snapshot_from_mlflow",
        lambda name: tmr.ExperimentSnapshot(name, running, None),
    )
    monkeypatch.setattr(
        tmr,
        "_load_experiment_snapshot_from_export",
        lambda name: tmr.ExperimentSnapshot(name, None, exported),
    )

    snap = tmr.load_experiment_snapshot("scen")

    assert snap.latest_finished["run_name"] == "exported_run"
    assert snap.latest_running["run_name"] == "retrain-in-progress"


def test_snapshot_tier_never_answers_val_with_test_numbers(tmr, tmp_path, monkeypatch):
    """#1567: the snapshot tier returned the test snapshot for split="val"."""
    from types import SimpleNamespace

    _write(
        tmp_path / "scen/latest_finished/evaluation_report.json",
        {"r": 3.05, "__source_split__": "test"},
        1000,
    )
    monkeypatch.setattr(tmr, "thesis_results_root", lambda: tmp_path)
    monkeypatch.setattr(
        tmr,
        "_load_experiment_snapshot_from_mlflow",
        lambda name: SimpleNamespace(latest_finished=None),
    )

    assert tmr.load_scenario_metrics("scen", split="test")["r"] == 3.05
    assert tmr.load_scenario_metrics("scen", split="val") == {}


def test_split_mismatch_warning_only_says_in_sample_for_val_or_train(tmr, monkeypatch):
    """#1567: test numbers given to a val request were called in-sample."""
    from types import SimpleNamespace

    warnings: list[str] = []
    monkeypatch.setattr(
        tmr, "_logger", SimpleNamespace(warning=warnings.append), raising=False
    )

    tmr._warn_on_split_mismatch("s", {"__source_split__": "test"}, "val", "x")
    tmr._warn_on_split_mismatch("s", {"__source_split__": "val"}, "test", "x")

    assert "NOT out-of-sample" not in warnings[0]
    assert "NOT out-of-sample" in warnings[1]


@pytest.mark.parametrize(
    ("data_paths", "expected"),
    [
        (["d/AAPL_2026-02-25_x.parquet", "d/MSFT_2026-02-25_x.parquet"], {}),
        (["d/AAPL_2026-02-25_x.parquet", "d/AAPL_2026-02-26_x.parquet"], 1.0),
    ],
)
def test_mlflow_tier_skips_multi_symbol_training_runs(
    tmr, tmp_path, monkeypatch, data_paths, expected
):
    """#1894: a pooled run's test/ metrics are one symbol, not the scenario."""
    from types import SimpleNamespace

    _write(tmp_path / "evaluation_data/test/metrics.json", {"r": 1.0}, 1000)
    config = tmp_path / "config/effective_config_abc.yaml"
    config.parent.mkdir(parents=True)
    # Day files in one flat folder: the parent folder is not the symbol.
    config.write_text(
        "data:\n  data_paths:\n" + "".join(f"  - {p}\n" for p in data_paths)
    )
    run = {"artifact_uri": str(tmp_path), "params": {"data_symbols": '["d"]'}}
    monkeypatch.setattr(tmr, "thesis_results_root", lambda: tmp_path / "none")
    monkeypatch.setattr(
        tmr,
        "_load_experiment_snapshot_from_mlflow",
        lambda name: SimpleNamespace(latest_finished=run),
    )
    monkeypatch.setattr(
        tmr, "_logger", SimpleNamespace(warning=lambda m: None), raising=False
    )

    metrics = tmr.load_scenario_metrics("scen", split="test")
    assert (metrics if expected == {} else metrics["r"]) == expected


def test_mlflow_db_path_honors_tracking_uri_env(tmr, tmp_path, monkeypatch) -> None:
    """#1949: chapters read the store train/evaluate log to, not <repo>/mlflow.db."""
    import trading_rl.config as trl_config

    store = tmp_path / "store.db"
    monkeypatch.setattr(trl_config, "DEFAULT_TRACKING_URI", f"sqlite:///{store}")
    assert tmr.mlflow_db_path() == store

    monkeypatch.setattr(trl_config, "DEFAULT_TRACKING_URI", "sqlite:///mlflow.db")
    monkeypatch.chdir(tmp_path)
    assert tmr.mlflow_db_path() == tmr._repo_root() / "mlflow.db"
