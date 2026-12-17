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


def test_benchmark_dsr_terms_are_clipped_like_the_training_reward() -> None:
    import numpy as np
    import pandas as pd

    from trading_rl.evaluation.benchmarks import (
        calculate_benchmark_dsr,
        calculate_twap_dsr,
    )

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 3000)))})
    clipped, _ = calculate_benchmark_dsr(df, "buy_and_hold", clip_reward=10.0)
    raw, _ = calculate_benchmark_dsr(df, "buy_and_hold", clip_reward=None)
    assert np.abs(np.diff(clipped, prepend=0.0)).max() <= 10.0 + 1e-9
    assert np.abs(np.diff(raw, prepend=0.0)).max() > 10.0
    twap, _ = calculate_twap_dsr(df, clip_reward=1e-3)
    assert np.abs(np.diff(twap, prepend=0.0)).max() <= 1e-3 + 1e-12


def test_log_return_short_and_twap_use_log1p_of_weighted_simple_return() -> None:
    # Short log return is log(1 - r), TWAP is log(1 + w r) (#1461).
    df, n = _df(), 20
    data = build_rollout_plot_data(
        [_rollout(torch.zeros(n), n)],
        n,
        df=df,
        reward_type="log_return",
        show_benchmarks=True,
    )
    price = df["close"].iloc[: n + 1]
    simple = price.pct_change().iloc[1:].to_numpy()
    w = np.arange(len(simple)) / len(simple)
    np.testing.assert_allclose(
        _bench(data, "Short-and-Hold"),
        np.log1p(-simple).cumsum()[: len(_bench(data, "Short-and-Hold"))],
    )
    np.testing.assert_allclose(
        _bench(data, "TWAP"), np.log1p(w * simple).cumsum()[: len(_bench(data, "TWAP"))]
    )
