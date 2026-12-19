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
    prices = _PRICES[window : window + len(sides) + 1]
    expected = np.log1p(held * (prices[1:] / prices[:-1] - 1.0))
    assert rewards == pytest.approx(expected, abs=1e-7)  # rewards stored as float32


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


def _ruin_wrapper(reward_type: str = "log_return"):
    import gymnasium as gym

    from trading_rl.envs.trading_envs import anytrading_frame
    from trading_rl.rewards.dsr_wrapper import apply_anytrading_reward

    prices = np.full(80, 100.0)
    prices[40:] *= 2.3  # a short loses 130% on this move
    frame = pd.DataFrame({"Close": prices})
    base = gym.make(
        "forex-v0", df=frame, frame_bound=anytrading_frame("forex-v0", frame)
    )
    return apply_anytrading_reward(base, reward_type, eta=0.01, scale=1.0)


@pytest.mark.parametrize("reward_type", ["log_return", "differential_sharpe"])
def test_ruin_ends_the_episode_at_zero_value_1852(reward_type: str) -> None:
    from trading_rl.rewards import ruin_reward

    env = _ruin_wrapper(reward_type)
    env.reset()
    for _ in range(200):
        _obs, reward, terminated, truncated, info = env.step(0)  # always short
        if terminated or truncated:
            break

    assert terminated and not truncated
    assert info["bankrupt"] is True
    assert reward == pytest.approx(ruin_reward(reward_type))
    values = (env if reward_type == "log_return" else env.env).portfolio_values
    assert values[-1] == 0.0
    assert all(v > 0 for v in values[:-1])


def test_returns_use_float64_prices_1854() -> None:
    """A cent move at 60,000 must not be rounded to the float32 grid."""
    import gymnasium as gym

    from trading_rl.envs.trading_envs import anytrading_frame
    from trading_rl.rewards.dsr_wrapper import AnyTradingLogReturnWrapper

    prices = 60_123.45 + 0.01 * np.arange(60)
    frame = pd.DataFrame({"Close": prices})
    env = AnyTradingLogReturnWrapper(
        gym.make("forex-v0", df=frame, frame_bound=anytrading_frame("forex-v0", frame))
    )
    env.reset()
    start = env.unwrapped._current_tick
    env.step(1)  # enter long; the first step is flat
    _obs, reward, *_ = env.step(1)

    expected = np.log(prices[start + 2] / prices[start + 1])
    assert reward == pytest.approx(expected, rel=1e-9)


def _log_return_wrapper(env):
    from trading_rl.rewards.dsr_wrapper import AnyTradingLogReturnWrapper

    node = env
    while not isinstance(node, AnyTradingLogReturnWrapper):
        node = getattr(node, "_env", None) or node.env
    return node


@pytest.mark.parametrize("make", [_builder_env, _factory_env])
def test_dsr_episode_final_value_reaches_the_trainer_1873(make) -> None:
    """The collector's auto-reset clears portfolio_values before the trainer
    logs the episode, so the final value must be queued on reset."""
    from types import SimpleNamespace

    from trading_rl.trainers.base import BaseTrainer

    config = _config("gym_anytrading.forex", "differential_sharpe")
    config.env.initial_portfolio_value = 5_000.0
    env = make(config, _df())
    env.reset()  # a reset with no step must queue nothing
    _rollout(env, [1, 1, 0, 0, 1])
    wrapper = _log_return_wrapper(env)
    final = wrapper.portfolio_values[-1]
    env.reset()

    trainer = SimpleNamespace(env=env)
    value, steps = BaseTrainer._get_last_episode_final_nlv(trainer)
    assert value == pytest.approx(5_000.0 * final)
    assert value != pytest.approx(5_000.0)
    assert steps == 5
    assert BaseTrainer._get_last_episode_final_nlv(trainer) == (None, None)


def test_ruined_episode_is_queued_at_zero_1873() -> None:
    env = _ruin_wrapper("differential_sharpe")
    env.reset()
    for _ in range(200):
        *_, terminated, truncated, _info = env.step(0)  # always short
        if terminated or truncated:
            break
    env.reset()

    assert env.env._episode_final_nlv_queue[-1][0] == 0.0
