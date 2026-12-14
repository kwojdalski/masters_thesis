"""Streaming DSR moments must survive a checkpoint/resume (#1465)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from trading_rl.data_loading import save_symbol_memmap
from trading_rl.envs.tradingenvxy_wrapper import StreamingTradingEnvXY
from trading_rl.trainers.base import BaseTrainer

ACTIONS = [0.5, -0.5, 1.0, 0.2, -1.0]


def _env(tmp_path) -> StreamingTradingEnvXY:
    rng = np.random.default_rng(0)
    n = 400
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    df = pd.DataFrame(
        {"close": close, "feature_a": rng.normal(size=n)},
        index=pd.date_range("2026-01-05 14:30", periods=n, freq="1ms"),
    )
    mp = save_symbol_memmap(df, tmp_path, "0", symbol="AAPL")
    return StreamingTradingEnvXY(
        [mp],
        episode_length=50,
        feature_columns=["feature_a"],
        price_column="close",
        reward_type="differential_sharpe",
        seed=0,
    )


def _episode(env) -> list[float]:
    env.reset()
    return [env.step(np.array([a]))[1] for a in ACTIONS]


def test_resumed_env_matches_uninterrupted_rewards(tmp_path):
    env = _env(tmp_path / "a")
    _episode(env)
    _episode(env)
    state = env.dsr_state_dict()
    rng_state = env._symbol_rng.bit_generator.state
    expected = _episode(env)

    resumed = _env(tmp_path / "b")
    resumed._symbol_rng.bit_generator.state = rng_state
    resumed.load_dsr_state_dict(state)
    assert _episode(resumed) == expected

    cold = _env(tmp_path / "c")
    cold._symbol_rng.bit_generator.state = rng_state
    assert _episode(cold) != expected  # the bug: moments restart at zero


def test_dsr_state_is_weights_only_loadable(tmp_path):
    env = _env(tmp_path / "a")
    _episode(env)
    path = tmp_path / "state.pt"
    torch.save({"env_reward_state": env.dsr_state_dict()}, path)
    loaded = torch.load(path, weights_only=True)["env_reward_state"]
    assert loaded == env.dsr_state_dict()


def test_trainer_finds_env_state_through_wrappers():
    class _Inner:
        def __init__(self):
            self.state = None

        def dsr_state_dict(self):
            return {"per_symbol": {"X": [1.0, 2.0]}, "shared": None}

        def load_dsr_state_dict(self, state):
            self.state = state

    class _Wrapper:
        def __init__(self, env):
            self.env = env

    inner = _Inner()
    trainer = SimpleNamespace(env=_Wrapper(_Wrapper(inner)))
    trainer._find_env_attr = lambda name: BaseTrainer._find_env_attr(trainer, name)
    assert BaseTrainer._env_reward_state(trainer) == inner.dsr_state_dict()
    trainer._find_env_attr("load_dsr_state_dict")({"a": 1})
    assert inner.state == {"a": 1}
