"""Regression tests for #1534 (flat start)."""

import numpy as np
import pandas as pd
import pytest

from trading_rl.config import ExperimentConfig
from trading_rl.envs.builder import _needs_flat_start
from trading_rl.envs.trading_envs import create_environment


def _df(n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame(
        {"close": close, "feature_a": rng.normal(size=n)},
        index=pd.date_range("2024-01-01", periods=n, freq="min"),
    )


def _cfg(positions, fees=0.01, legacy=False) -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.env.backend = "gym_trading_env.discrete"
    cfg.env.positions = positions
    cfg.env.trading_fees = fees
    cfg.env.legacy_initial_position = legacy
    return cfg


def test_needs_flat_start():
    assert _needs_flat_start([-1, 1])
    assert not _needs_flat_start([-1, 0, 1])
    assert not _needs_flat_start([-1, 1], legacy=True)


def test_hold_less_positions_start_flat_and_fee_is_side_neutral():
    env = create_environment(_df(), _cfg([-1, 1]))
    td = env.reset()
    assert td["observation"][-2:].abs().sum() == 0
    rewards = []
    for idx in (0, 1):
        td = env.reset()
        td["action"] = env.action_spec.encode(idx)
        rewards.append(float(env.step(td)["next", "reward"]))
    # One fee each, so the difference is just the +-2*return of the price move.
    ret = np.log(_df()["close"].iloc[1] / _df()["close"].iloc[0])
    assert rewards[0] == pytest.approx(-ret + np.log(1 - 0.01), abs=1e-3)
    assert rewards[1] == pytest.approx(ret + np.log(1 - 0.01), abs=1e-3)


def test_legacy_flag_keeps_old_start():
    env = create_environment(_df(), _cfg([-1, 1], legacy=True))
    td = env.reset()
    assert td["observation"][-1] == -1.0
