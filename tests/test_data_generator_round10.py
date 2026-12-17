"""Data generator fixes from the 2026-12-17 bug hunt."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_generator import PriceDataGenerator
from data_generator._io import require_positive_prices


def _ohlc(close: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close})


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_require_positive_prices_rejects_non_finite(bad: float) -> None:
    """Issue #1920: NaN and inf passed the ``<= 0`` check."""
    with pytest.raises(ValueError, match="inf/NaN"):
        require_positive_prices(_ohlc([1.0, bad, 2.0]), context="test")


@pytest.mark.parametrize("legacy_ohlc", [False, True])
def test_overflowing_upward_drift_is_rejected(
    tmp_path: Path, legacy_ohlc: bool
) -> None:
    """Issue #1920: exp(drift * steps) overflowed into an all-NaN open column."""
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="inf/NaN"):
            gen.generate_upward_drift_pattern(
                output_file="inf.parquet",
                n_samples=50000,
                drift_rate=0.015,
                seed=1,
                legacy_ohlc=legacy_ohlc,
            )

    assert not (tmp_path / "inf.parquet").exists()
