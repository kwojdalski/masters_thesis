"""Regression test for #1535 (observation aliasing)."""

import numpy as np
import pandas as pd

from trading_rl.config import ExperimentConfig
from trading_rl.envs.trading_envs import create_environment


def _df(n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame(
        {"close": close, "feature_a": rng.normal(size=n)},
        index=pd.date_range("2024-01-01", periods=n, freq="min"),
    )


def _cfg() -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.env.backend = "gym_trading_env.discrete"
    cfg.env.positions = [-1, 0, 1]
    return cfg


def test_observation_does_not_alias_library_array():
    env = create_environment(_df(), _cfg())
    td = env.reset()
    before = td["observation"].clone()
    inner = env.base_env._env if hasattr(env.base_env, "_env") else None
    u = inner.unwrapped
    u._obs_array[0] = 999
    assert (td["observation"] == before).all()
