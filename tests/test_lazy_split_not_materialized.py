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
