"""Regression tests for the public trading_envs.create_environment entry point."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_rl.config import ExperimentConfig
from trading_rl.constants import EnvBackend
from trading_rl.envs.trading_envs import create_environment


def _df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 0.1, n))
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": np.full(n, 1000.0),
            "feature_a": rng.normal(size=n),
            "feature_b": rng.normal(size=n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="min"),
    )


def test_positions_kwarg_is_not_forwarded_to_anytrading_gym_make_1066():
    env = create_environment(
        _df(), backend=EnvBackend.GYM_ANYTRADING_FOREX, positions=[0, 1]
    )
    assert env is not None


def test_default_experiment_config_builds_an_environment_1069():
    env = create_environment(_df(), ExperimentConfig())
    assert env is not None


def test_tradingenv_factory_reads_execution_settings_from_config_1064():
    from trading_rl.envs.tradingenvxy_wrapper import (
        GymnasiumTradingEnvWrapper,
        HeldActionTransform,
    )

    cfg = ExperimentConfig()
    cfg.env.backend = EnvBackend.TRADINGENV
    cfg.env.price_column = "close"
    cfg.env.feature_columns = ["feature_a", "feature_b"]
    cfg.env.action_penalty_lambda = 0.5
    cfg.env.action_every_n_steps = 5
    env = create_environment(_df(), cfg)

    assert any(isinstance(t, HeldActionTransform) for t in env.transform)
    inner = env.base_env.base_env if hasattr(env.base_env, "base_env") else env.base_env
    gym_env = getattr(inner, "_env", inner)
    assert isinstance(gym_env, GymnasiumTradingEnvWrapper)
    assert gym_env._action_penalty_lambda == 0.5
