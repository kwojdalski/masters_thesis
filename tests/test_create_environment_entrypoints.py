"""Regression tests for the public trading_envs.create_environment entry point."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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


def _rising_df(n: int = 14) -> pd.DataFrame:
    close = 100 * 1.01 ** np.arange(n)
    return pd.DataFrame(
        {"close": close, "feature_a": np.zeros(n)},
        index=pd.date_range("2024-01-01", periods=n, freq="min"),
    )


def _shares_per_step(every_n: int, steps: int = 8) -> list[float]:
    import torch

    from trading_rl.envs.tradingenvxy_wrapper import (
        GymnasiumTradingEnvWrapper,
        TradingEnvXYFactory,
    )

    env = TradingEnvXYFactory().make(
        df=_rising_df(),
        feature_columns=["feature_a"],
        price_column="close",
        fee=1e-3,
        action_every_n_steps=every_n,
    )
    wrapper = env.base_env
    while not isinstance(wrapper, GymnasiumTradingEnvWrapper):
        wrapper = wrapper.env if hasattr(wrapper, "env") else wrapper._env
    td = env.reset()
    shares = []
    for _ in range(steps):
        td["action"] = torch.tensor([-1.0])
        td = env.step(td)
        shares.append(float(sum(wrapper._env.broker.holdings_quantity.values())))
        td = td["next"]
    return shares


def test_held_short_is_not_rebalanced_on_held_steps_1054():
    unthrottled = _shares_per_step(1)
    throttled = _shares_per_step(3)

    # Unthrottled behaviour is unchanged: the short is re-targeted every tick.
    # Decisions at steps 0 and 3 (0-indexed); steps 1-2 and 4-5 hold the position.
    # Tolerance covers mid-vs-bid/ask mark-to-market rounding on the re-sent
    # current weights; a real re-target moves the share count by ~1e-2 relative.
    assert throttled[1] == pytest.approx(throttled[0], rel=1e-6)
    assert throttled[2] == pytest.approx(throttled[0], rel=1e-6)
    assert throttled[4] == pytest.approx(throttled[3], rel=1e-6)
    assert throttled[5] == pytest.approx(throttled[3], rel=1e-6)
    assert unthrottled[1] != pytest.approx(unthrottled[0], rel=1e-4)


def _anytrading_obs(use_features: bool):
    from trading_rl.config import ExperimentConfig
    from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder, EnvBuildParams

    cfg = ExperimentConfig()
    cfg.env.backend = EnvBackend.GYM_ANYTRADING_FOREX
    cfg.env.positions = [0, 1]
    cfg.env.anytrading_use_features = use_features
    params = EnvBuildParams.from_config(cfg)
    env = AlgorithmicEnvironmentBuilder()._create_anytrading_env(
        _df(), params, EnvBackend.GYM_ANYTRADING_FOREX
    )
    return env.reset()["observation"].numpy()


def test_anytrading_feeds_feature_columns_by_default_981():
    df = _df()
    obs = _anytrading_obs(True)
    assert obs.shape == (24, 2)
    # Engineered columns, not raw prices (~100).
    np.testing.assert_allclose(
        obs, df[["feature_a", "feature_b"]].to_numpy()[1:25].astype("float32")
    )


def test_anytrading_legacy_flag_keeps_price_window_981():
    obs = _anytrading_obs(False)
    assert obs.shape == (24, 2)
    assert obs[:, 0].min() > 90  # raw Close levels


def test_create_environment_gym_trading_env_honours_obs_clip_1464():
    df = _df()
    df["feature_a"] = 50.0
    cfg = ExperimentConfig()
    cfg.env.backend = EnvBackend.GYM_TRADING_DISCRETE
    cfg.env.obs_clip = 5.0
    obs = create_environment(df, cfg).reset()["observation"]
    assert float(obs.abs().max()) == 5.0


@pytest.mark.parametrize(
    "backend", [EnvBackend.GYM_ANYTRADING_FOREX, EnvBackend.GYM_ANYTRADING_STOCKS]
)
def test_create_environment_anytrading_rejects_unsupported_execution_1462(backend):
    cfg = ExperimentConfig()
    cfg.env.backend = backend
    cfg.env.positions = [0, 1]
    cfg.env.exec_latency_ticks = 5
    cfg.env.action_every_n_steps = 4
    with pytest.raises(ValueError, match="not supported for gym_anytrading"):
        create_environment(_df(), cfg)


@pytest.mark.parametrize(
    "backend", [EnvBackend.GYM_ANYTRADING_FOREX, EnvBackend.GYM_ANYTRADING_STOCKS]
)
def test_anytrading_rejects_borrow_interest_rate_1472(backend):
    from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder, EnvBuildParams

    cfg = ExperimentConfig()
    cfg.env.backend = backend
    cfg.env.positions = [0, 1]
    cfg.env.borrow_interest_rate = 0.05
    with pytest.raises(ValueError, match="borrow_interest_rate"):
        create_environment(_df(), cfg)
    with pytest.raises(ValueError, match="borrow_interest_rate"):
        AlgorithmicEnvironmentBuilder()._create_anytrading_env(
            _df(), EnvBuildParams.from_config(cfg), backend
        )


def test_create_environment_gym_trading_env_honours_feature_columns_1463():
    df = _df()
    df["feature_c"] = 0.0
    cfg = ExperimentConfig()
    cfg.env.backend = EnvBackend.GYM_TRADING_DISCRETE
    cfg.env.feature_columns = ["feature_a"]
    obs = create_environment(df, cfg).reset()["observation"]
    # one configured feature + the two env-dynamic position features
    assert obs.shape[-1] == 3


@pytest.mark.parametrize("columns", [["feature_typo"], ["feature_a", "feature_typo"]])
def test_anytrading_rejects_unknown_feature_columns_1467(columns):
    cfg = ExperimentConfig()
    cfg.env.backend = EnvBackend.GYM_ANYTRADING_FOREX
    cfg.env.positions = [0, 1]
    cfg.env.feature_columns = columns
    with pytest.raises(ValueError, match="feature_typo"):
        create_environment(_df(), cfg)


@pytest.mark.parametrize(
    "backend",
    [
        EnvBackend.GYM_TRADING_DISCRETE,
        EnvBackend.GYM_ANYTRADING_FOREX,
        EnvBackend.GYM_ANYTRADING_STOCKS,
    ],
)
def test_non_close_price_column_rejected_on_close_only_backends_1501(backend):
    df = _df().assign(mid=lambda d: d["close"] * 1.01)
    cfg = ExperimentConfig()
    cfg.env.backend = backend
    cfg.env.positions = [0, 1]
    cfg.env.price_column = "mid"
    with pytest.raises(ValueError, match="price_column"):
        create_environment(df, cfg)
