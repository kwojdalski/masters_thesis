"""Startup code must not load and pin the lazy val/test splits (#1681, #1682)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from logger import get_logger
from trading_rl.data.loading import PreparedDataset
from trading_rl.data_loading import LazyDataFrame
from trading_rl.pipeline.training import _log_data_diagnostics


def _lazy_split(tmp_path: Path, name: str, n: int = 500) -> LazyDataFrame:
    idx = pd.date_range("2026-03-02", periods=n, freq="ms", tz="UTC")
    frame = pd.DataFrame(
        {"close": np.linspace(100.0, 101.0, n), "feature_a": np.zeros(n)}, index=idx
    )
    path = tmp_path / f"{name}.parquet"
    frame.to_parquet(path)
    return LazyDataFrame(path)


def test_data_diagnostics_do_not_load_lazy_val_and_test(tmp_path) -> None:
    val = _lazy_split(tmp_path, "val")
    test = _lazy_split(tmp_path, "test")
    train = pd.read_parquet(val.file_path).iloc[:50]
    dataset = PreparedDataset(
        train_df=train,
        val_df=val,
        test_df=test,
        feature_columns=["feature_a"],
        price_column="close",
        raw_columns=["close"],
    )

    _log_data_diagnostics(dataset, get_logger(__name__))

    assert val._df is None
    assert test._df is None


def test_periodic_eval_setup_reads_only_the_prefix_of_a_lazy_split(
    monkeypatch, tmp_path
) -> None:
    from types import SimpleNamespace

    import trading_rl.pipeline.experiment_runner as runner
    from trading_rl.pipeline.training import ExperimentRuntime, TrainingBundle

    val = _lazy_split(tmp_path, "val")

    class _HookTrainer:
        eval_kwargs: dict | None = None

        def setup_periodic_evaluation(self, **kwargs) -> None:
            self.eval_kwargs = kwargs

        def setup_periodic_explainability(self, **kwargs) -> None:
            pass

    dataset = PreparedDataset(
        train_df=pd.DataFrame({"close": [1.0]}),
        val_df=val,
        test_df=pd.DataFrame({"close": [1.0]}),
        feature_columns=["close"],
        price_column="close",
        raw_columns=["close"],
    )
    trainer = _HookTrainer()
    runtime = ExperimentRuntime(
        logger=get_logger(__name__),
        effective_experiment_name="lazy",
        prepared_dataset=dataset,
        training_bundle=TrainingBundle(
            train_env=object(),
            trainer=trainer,
            mlflow_callback=None,
            algorithm="TD3",
            n_obs=1,
            n_act=1,
        ),
    )
    config = SimpleNamespace(
        training=SimpleNamespace(
            temp_eval=SimpleNamespace(splits=["val"], max_steps=20, interval=100),
        ),
        explainability=SimpleNamespace(enabled=False),
    )
    seen_rows: list[int] = []

    def fake_context(*, split, df, config):
        seen_rows.append(len(df))
        return SimpleNamespace(split=split, df=df, max_steps=len(df), env="env")

    monkeypatch.setattr(runner, "build_evaluation_context_for_split", fake_context)

    runner._configure_periodic_hooks(runtime=runtime, config=config)

    assert seen_rows == [21]
    assert val._df is None


def test_dataset_annualization_stamp_does_not_load_lazy_splits(tmp_path) -> None:
    # #1876: the #1861 stamp read .index and .attrs on each LazyDataFrame,
    # which loaded and pinned every split on a prepared-cache hit.
    from trading_rl.data.preparation import _stamp_dataset_periods_per_year
    from trading_rl.evaluation.report import (
        DATASET_PERIODS_PER_YEAR_ATTR,
        _periods_per_year_from_index,
    )

    idx = pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC")
    full = pd.DataFrame({"close": np.linspace(100.0, 101.0, 48)}, index=idx)
    paths = {}
    for name, part in (
        ("train", full.iloc[:24]),
        ("val", full.iloc[24:36]),
        ("test", full.iloc[36:]),
    ):
        paths[name] = tmp_path / f"{name}.parquet"
        part.to_parquet(paths[name])
    splits = [LazyDataFrame(paths[name]) for name in ("train", "val", "test")]

    _stamp_dataset_periods_per_year(*splits)

    assert all(split._df is None for split in splits)
    assert splits[1].stored_attrs()[DATASET_PERIODS_PER_YEAR_ATTR] == 8760
    # Applied once the split is evaluated: the 12-row half day alone gives 3024.
    assert _periods_per_year_from_index(splits[1]) == 8760
    assert splits[2].head_rows(5).attrs[DATASET_PERIODS_PER_YEAR_ATTR] == 8760
