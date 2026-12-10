"""Benchmark curves/series follow the agent's fill rows (#1206, #1211)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading_rl.envs.latency import latency_price_frame
from trading_rl.evaluation.plots import build_equity_plot_data
from trading_rl.evaluation.returns import ReturnKind, ReturnSeries


def _prices(n: int = 30) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="s")
    return pd.DataFrame(
        {"close": 100.0 * 1.01 ** np.arange(n) + np.arange(n) ** 2 * 0.01}, index=idx
    )


def test_latency_price_frame_shifts_rows_and_keeps_timestamps() -> None:
    df = _prices()
    cfg = SimpleNamespace(
        obs_latency_ticks=0,
        obs_latency_us=0.0,
        exec_latency_ticks=3,
        exec_latency_us=0.0,
    )
    out = latency_price_frame(df, cfg)
    assert len(out) == len(df) - 3
    assert out["close"].iloc[0] == df["close"].iloc[3]
    assert out.index.equals(df.index[:-3])


def test_latency_price_frame_is_identity_without_latency() -> None:
    df = _prices()
    assert latency_price_frame(df, SimpleNamespace()).equals(df)


def test_equity_benchmark_lags_one_step_for_broker_series() -> None:
    df = _prices()
    n = 10
    agent = ReturnSeries(np.zeros(n), ReturnKind.SIMPLE)

    def curve(broker: bool) -> np.ndarray:
        data = build_equity_plot_data(
            None, n, df_prices=df, actual_returns_list=[agent], broker_returns=broker
        )
        r = data["returns"]
        return r[r["Run"] == "Buy-and-Hold"]["Portfolio_Value"].to_numpy()

    plain, aligned = curve(False), curve(True)
    # The broker books the first price move one step later, so the aligned
    # curve starts flat and equals the plain curve shifted by one step.
    assert aligned[0] == pytest.approx(
        plain[0] / (1 + df["close"].pct_change().iloc[1])
    )
    np.testing.assert_allclose(aligned[1:], plain[:-1])
