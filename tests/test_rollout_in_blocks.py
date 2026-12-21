"""Block-wise evaluation rollouts must equal one ``env.rollout`` call."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from trading_rl.config import ExperimentConfig
from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder, EnvBuildParams
from trading_rl.evaluation import evaluator
from trading_rl.evaluation.returns import extract_tradingenv_return_series

_ROWS = 60


def _env(ruin: bool):
    price = 100 + np.sin(np.arange(_ROWS))
    if ruin:
        price[33:] = 500.0
    df = pd.DataFrame(
        dict.fromkeys(("open", "high", "low", "close"), price)
        | {"volume": 1.0, "feature_a": np.random.default_rng(0).random(_ROWS)},
        index=pd.date_range("2026-01-05 15:00", periods=_ROWS, freq="min"),
    )
    cfg = ExperimentConfig()
    cfg.env.backend = "tradingenv"
    cfg.env.price_column = "close"
    cfg.env.feature_columns = ["feature_a"]
    cfg.env.include_position_feature = True
    params = EnvBuildParams.from_config(cfg)
    return AlgorithmicEnvironmentBuilder().create(df, params, use_memmap=False)


def _policy(td):
    # Depends on the observation, which includes the position held so far.
    return td.set(
        "action", 0.2 * torch.tanh(td["observation"].sum(-1, keepdim=True)) - 0.8
    )


@pytest.mark.parametrize("ruin", [False, True])
@pytest.mark.parametrize("block", [1, 7, 33, 34, 59, 100])
@pytest.mark.parametrize("steps", [20, _ROWS - 1])
def test_blocks_equal_one_rollout(monkeypatch, ruin, block, steps) -> None:
    monkeypatch.setattr(evaluator, "_ROLLOUT_BLOCK_STEPS", block)
    runs = []
    for rollout in (
        lambda env, *a: env.rollout(a[0], policy=a[1], callback=a[2]),
        evaluator.rollout_in_blocks,
    ):
        env, calls = _env(ruin), []

        def record(_env, td, calls=calls):
            calls.append(td["observation"])

        td = rollout(env, steps, _policy, record)
        runs.append((td, calls, extract_tradingenv_return_series(env, steps)))
    (one, one_calls, one_returns), (blocks, block_calls, block_returns) = runs

    assert bool(one["next", "terminated"].any()) == (ruin and steps > 33)
    assert one.batch_size == blocks.batch_size
    keys = set(one.keys(True, True))
    assert keys == set(blocks.keys(True, True))
    for key in keys:
        torch.testing.assert_close(blocks[key], one[key], rtol=0, atol=0)
    torch.testing.assert_close(block_calls, one_calls, rtol=0, atol=0)
    np.testing.assert_array_equal(block_returns.values, one_returns.values)
