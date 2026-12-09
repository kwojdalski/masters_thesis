"""Regression tests for the round-3 RL fixes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from trading_rl.envs.tradingenvxy_wrapper import TradingEnvXYFactory


def test_throttled_rollout_records_the_executed_action() -> None:
    n = 12
    close = 100 * np.exp(np.cumsum(np.full(n, 0.01)))
    df = pd.DataFrame(
        {"close": close, "feature_a": np.arange(n, dtype=float)},
        index=pd.date_range("2024", periods=n, freq="min"),
    )
    env = TradingEnvXYFactory().make(
        df=df,
        feature_columns=["feature_a"],
        price_column="close",
        obs_clip=None,
        action_every_n_steps=3,
    )
    it = iter(torch.tensor([1.0, -1.0, -1.0, -1.0, 1.0, 1.0]).reshape(-1, 1))

    def policy(td):
        td["action"] = next(it)
        return td

    rollout = env.rollout(6, policy)

    # Held steps must be stored as the action that actually ran, otherwise the
    # replay buffer pairs a short action with a long position's reward.
    assert rollout["action"].flatten().tolist() == [1, 1, 1, -1, -1, -1]
    assert np.sign(rollout["next", "reward"].flatten().numpy()).tolist() == [
        1,
        1,
        1,
        -1,
        -1,
        -1,
    ]
