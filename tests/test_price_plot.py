"""Regression tests for the per-split close-price plot."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_rl.evaluation.plots import create_price_plot


def _minute_closes(n: int) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="min")
    return pd.DataFrame({"close": np.linspace(100.0, 110.0, n)}, index=idx)


@pytest.mark.parametrize("n", [9_999, 10_000, 12_345])
def test_downsampling_respects_cap_and_keeps_last_close(n: int) -> None:
    """Floor striding overshot the cap and dropped the final close (#1620)."""
    df = _minute_closes(n)
    plot = create_price_plot(df, max_points=5_000)

    assert plot is not None
    assert len(plot.data) <= 5_000 + 1
    assert plot.data["x"].iloc[-1] == df.index[-1]
