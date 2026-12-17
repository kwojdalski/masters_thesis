"""Reporting metadata produced by pipeline.evaluation.build_final_metrics."""

from __future__ import annotations

from typing import Any

import pandas as pd

from trading_rl.config import ExperimentConfig
from trading_rl.evaluation.metrics import MetricReport
from trading_rl.pipeline.evaluation import build_final_metrics


def _frame(n: int) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame({"close": range(n)}, index=index, dtype=float)


def _final_metrics(
    config: ExperimentConfig,
    split_results: dict[str, dict[str, Any]] | None = None,
    primary_split: str | None = None,
    n_train: int = 20,
) -> dict[str, Any]:
    return build_final_metrics(
        config=config,
        effective_experiment_name="t",
        interrupted=False,
        logs={},
        train_df=_frame(n_train),
        val_df=_frame(10),
        test_df=_frame(10),
        n_obs=1,
        n_act=1,
        primary_split=primary_split,
        final_reward=0.0,
        last_positions=[],
        evaluation_report=MetricReport.all_nan(),
        split_results=split_results or {},
    )


def test_single_file_run_is_labelled_by_its_file_not_default_symbol() -> None:
    # DataConfig.symbols defaults to BTC/USDT (#1014).
    config = ExperimentConfig()
    config.data.data_path = "data/raw/synthetic/sine_wave_hft_lob.parquet"
    assert _final_metrics(config)["unique_symbols"] == ["sine_wave_hft_lob"]


def test_explicit_symbols_are_kept() -> None:
    config = ExperimentConfig()
    config.data.data_path = "data/raw/synthetic/sine.parquet"
    config.data.symbols = ["SINE/WAVE"]
    assert _final_metrics(config)["unique_symbols"] == ["SINE/WAVE"]


def test_per_symbol_entry_lists_only_its_symbol() -> None:
    # val__AAPL used to inherit the full training symbol list (#1037).
    config = ExperimentConfig()
    config.data.data_paths = [
        "data/AAPL/AAPL_2024-01-02.parquet",
        "data/MSFT/MSFT_2024-01-02.parquet",
    ]
    entry = {
        "final_reward": 0.0,
        "last_positions": [],
        "evaluation_report": MetricReport.all_nan(),
    }
    out = _final_metrics(config, split_results={"val__AAPL": dict(entry)})
    assert out["split_results"]["val__AAPL"]["symbols"] == ["AAPL"]


def test_eval_steps_is_the_primary_splits_rollout_length() -> None:
    # Used to be resolve_eval_steps(len(val_df)) whatever split was scored (#999).
    config = ExperimentConfig()
    entry = {
        "final_reward": 0.0,
        "last_positions": [],
        "evaluation_report": MetricReport.all_nan(),
        "eval_steps": 7,
    }
    out = _final_metrics(config, split_results={"test": entry}, primary_split="test")
    assert out["eval_steps"] == 7


def test_eval_steps_falls_back_without_evaluated_split() -> None:
    config = ExperimentConfig()
    out = _final_metrics(config)
    assert out["eval_steps"] == config.evaluation.resolve_eval_steps(10)


def test_episode_length_is_train_rows_without_streaming() -> None:
    # The EnvConfig default of 10_000 was reported for every run (#1013).
    config = ExperimentConfig()
    assert _final_metrics(config, n_train=20)["episode_length"] == 20


def test_episode_length_is_streaming_length_with_memmap() -> None:
    config = ExperimentConfig()
    config.data.memmap_dir = "data/memmap"
    config.env.streaming_episode_length = 500
    assert _final_metrics(config)["episode_length"] == 500


def test_split_dates_cover_the_evaluated_window_not_the_whole_split() -> None:
    # #1147: eval_steps caps the rollout far before the last bar of the split.
    config = ExperimentConfig()
    val = _frame(10)
    result = {"eval_steps": 3, "eval_window": (val.index[0], val.index[3])}
    out = _final_metrics(config, {"val": result}, primary_split="val")
    assert out["split_results"]["val"]["date_end"].startswith("2024-01-01 00:03")
    assert "eval_window" not in out["split_results"]["val"]
    assert out["data_end_date"].startswith("2024-01-01 00:03")


def test_train_split_in_streaming_mode_lists_only_the_eval_symbol() -> None:
    # #1148: with memmap_dir the train frame is one symbol's day file.
    config = ExperimentConfig()
    config.data.data_paths = [f"d/{s}/x.parquet" for s in ("A", "B", "C")]
    config.data.val_data_paths = [f"d/{s}/v.parquet" for s in ("A", "B", "C")]
    config.data.memmap_dir = "data/memmap"
    out = _final_metrics(config, {"train": {"eval_steps": 2}})
    assert len(out["split_results"]["train"]["symbols"]) == 1


def test_streaming_without_val_paths_labels_every_split_with_one_symbol() -> None:
    # #1627: _build_pooled_splits reads train/val/test from one representative
    # file when val_data_paths is empty; the label listed every pooled symbol.
    config = ExperimentConfig()
    config.data.data_paths = [f"d/{s}/{s}_x.parquet" for s in ("AAA", "BBB", "CCC")]
    config.data.val_data_paths = None
    config.data.memmap_dir = "data/memmap"
    out = _final_metrics(
        config, {split: {"eval_steps": 2} for split in ("train", "val", "test")}
    )
    labels = [out["split_results"][s]["symbols"] for s in ("train", "val", "test")]
    assert labels == [["AAA"], ["AAA"], ["AAA"]]
    assert out["unique_symbols"] == ["AAA", "BBB", "CCC"]


def test_symbols_come_from_filename_prefix_in_a_flat_folder() -> None:
    # #1895: with day files of every symbol in one folder, the folder name
    # ("daily") was reported as the only symbol.
    config = ExperimentConfig()
    config.data.data_paths = [
        f"data/daily/{s}_2026-02-2{d}_raw.parquet"
        for s in ("AAPL", "MSFT")
        for d in (5, 6)
    ]
    config.data.val_data_paths = [
        f"data/daily/{s}_2026-03-02_raw.parquet" for s in ("AAPL", "MSFT")
    ]
    config.data.memmap_dir = "data/memmap"
    config.data.eval_symbol_selection = "rotated"
    config.seed = 1
    out = _final_metrics(
        config, {split: {"eval_steps": 2} for split in ("train", "val", "test")}
    )
    assert out["unique_symbols"] == ["AAPL", "MSFT"]
    labels = {out["split_results"][s]["symbols"][0] for s in ("train", "val", "test")}
    assert len(labels) == 1 and labels <= {"AAPL", "MSFT"}
