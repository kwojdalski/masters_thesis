"""gym_anytrading rewards must be returns, because evaluation compounds them."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from trading_rl.config import ExperimentConfig
from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder, EnvBuildParams
from trading_rl.envs.trading_envs import create_environment

_PRICES = 100.0 * np.exp(np.cumsum(np.sin(np.arange(7_000.0)) * 1e-3))


def _config(backend: str, reward_type: str = "log_return") -> ExperimentConfig:
    config = ExperimentConfig()
    config.training.algorithm = "PPO"
    config.env.backend = backend
    config.env.positions = [0, 1]
    config.env.reward_type = reward_type
    return config


def _builder_env(config: ExperimentConfig, df: pd.DataFrame):
    params = EnvBuildParams.from_config(config)
    return AlgorithmicEnvironmentBuilder().create(df, params, use_memmap=False)


def _factory_env(config: ExperimentConfig, df: pd.DataFrame):
    return create_environment(df, config=config)


def _df() -> pd.DataFrame:
    columns = ("open", "high", "low", "close")
    return pd.DataFrame(dict.fromkeys(columns, _PRICES) | {"volume": 1.0})


def _rollout(env, sides: list[int]) -> np.ndarray:
    actions = iter(sides)

    def policy(td):
        return td.set("action", torch.eye(2, dtype=torch.int64)[next(actions)])

    return env.rollout(len(sides), policy)["next", "reward"].flatten().numpy()


@pytest.mark.parametrize("make", [_builder_env, _factory_env])
@pytest.mark.parametrize(
    ("backend", "window"), [("gym_anytrading.forex", 24), ("gym_anytrading.stocks", 30)]
)
def test_log_return_is_the_per_step_return_of_the_held_side(
    make, backend: str, window: int
) -> None:
    sides = [1, 1, 1, 0, 0, 1]
    rewards = _rollout(make(_config(backend), _df()), sides)

    held = np.array([0, 1, 1, 1, -1, -1])  # starts flat (#1468); an action fills next
    prices = _PRICES.astype(np.float32)[window : window + len(sides) + 1].astype(float)
    expected = np.log1p(held * (prices[1:] / prices[:-1] - 1.0))
    assert rewards == pytest.approx(expected, abs=1e-7)


def test_dsr_responds_while_the_position_is_unchanged() -> None:
    config = _config("gym_anytrading.forex", "differential_sharpe")

    rewards = _rollout(_builder_env(config, _df()), [1] * 50)

    assert np.count_nonzero(rewards) > 40


def test_the_whole_frame_is_used() -> None:
    env = _builder_env(_config("gym_anytrading.forex"), _df())
    base = env
    while not hasattr(base, "prices"):
        base = getattr(base, "_env", None) or base.env

    assert len(base.prices) == len(_PRICES)


def test_unsupported_reward_scale_is_rejected() -> None:
    config = _config("gym_anytrading.forex")
    config.env.reward_scale = 100.0

    with pytest.raises(ValueError, match="reward_scale"):
        _builder_env(config, _df())


def _anytrading_wrapper(fee: float):
    import gymnasium as gym

    from trading_rl.envs.trading_envs import anytrading_frame
    from trading_rl.rewards.dsr_wrapper import AnyTradingLogReturnWrapper

    frame = _df().rename(columns={"close": "Close"})
    base = gym.make(
        "forex-v0", df=frame, frame_bound=anytrading_frame("forex-v0", frame)
    )
    return AnyTradingLogReturnWrapper(base, trading_fees=fee)


def test_first_entry_pays_one_fee_on_either_side_1468() -> None:
    fee = 1e-3
    first = {}
    for side in (0, 1):
        env = _anytrading_wrapper(fee)
        env.reset()
        _obs, reward, *_ = env.step(side)
        first[side] = reward
    # Flat start: no forced short exposure, one entry fee whichever side is chosen.
    assert first[0] == pytest.approx(np.log(1.0 - fee))
    assert first[1] == pytest.approx(np.log(1.0 - fee))
