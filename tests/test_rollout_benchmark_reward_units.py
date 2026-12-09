"""Benchmark reward curves must share the agent reward units (#1075)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from trading_rl.evaluation.plots import (
    build_rollout_plot_data,
)


def _df(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))})


def _rollout(action: torch.Tensor, n: int) -> dict:
    return {"action": action, "next": {"reward": torch.zeros(n, 1)}}


def _bench(data: dict, run: str) -> np.ndarray:
    d = data["rewards"]
    return d[d["Run"].astype(str) == run]["Cumulative_Reward"].to_numpy()


def test_log_return_benchmarks_carry_reward_scale() -> None:
    df, n = _df(), 20
    kw = {"df": df, "reward_type": "log_return", "show_benchmarks": True}
    base = build_rollout_plot_data([_rollout(torch.zeros(n), n)], n, **kw)
    scaled = build_rollout_plot_data(
        [_rollout(torch.zeros(n), n)], n, reward_scale=1e4, **kw
    )
    for run in ("Buy-and-Hold", "Short-and-Hold", "TWAP"):
        np.testing.assert_allclose(_bench(scaled, run), 1e4 * _bench(base, run))


def test_dsr_benchmarks_use_configured_eta_and_scale() -> None:
    df, n = _df(), 20
    kw = {"df": df, "reward_type": "differential_sharpe", "show_benchmarks": True}
    base = build_rollout_plot_data([_rollout(torch.zeros(n), n)], n, **kw)
    scaled = build_rollout_plot_data(
        [_rollout(torch.zeros(n), n)], n, reward_scale=5.0, **kw
    )
    np.testing.assert_allclose(
        _bench(scaled, "Buy-and-Hold"), 5.0 * _bench(base, "Buy-and-Hold")
    )
    other_eta = build_rollout_plot_data(
        [_rollout(torch.zeros(n), n)], n, reward_eta=0.2, **kw
    )
    assert not np.allclose(
        _bench(other_eta, "Buy-and-Hold"), _bench(base, "Buy-and-Hold")
    )
