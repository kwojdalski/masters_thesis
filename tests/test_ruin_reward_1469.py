"""Ruin reward is at least as bad as any surviving loss (#1469)."""

import numpy as np
import pytest

from trading_rl.constants import RewardType
from trading_rl.rewards import DifferentialSharpeRatio, ruin_reward


@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_log_return_ruin_below_a_90_percent_loss(scale: float) -> None:
    assert ruin_reward(RewardType.LOG_RETURN, scale) == pytest.approx(
        scale * np.log(1e-12)
    )
    assert ruin_reward(RewardType.LOG_RETURN, scale) < scale * np.log(0.1)


@pytest.mark.parametrize("scale", [1.0, 5.0])
def test_dsr_ruin_equals_clip_floor_times_scale(scale: float) -> None:
    floor = -DifferentialSharpeRatio().clip_reward * scale
    assert ruin_reward(RewardType.DIFFERENTIAL_SHARPE, scale) == pytest.approx(floor)


def test_legacy_ruin_reward_is_bit_identical() -> None:
    for rt in (RewardType.LOG_RETURN, RewardType.DIFFERENTIAL_SHARPE):
        assert ruin_reward(rt, 7.0, legacy=True) == -1.0


def test_tradingenv_wrapper_uses_the_shared_ruin_reward() -> None:
    from trading_rl.envs.tradingenvxy_wrapper import GymnasiumTradingEnvWrapper

    for rt, legacy, expected in (
        (RewardType.LOG_RETURN, False, 2.0 * np.log(1e-12)),
        (RewardType.DIFFERENTIAL_SHARPE, False, -20.0),
        (RewardType.LOG_RETURN, True, -1.0),
    ):
        env = GymnasiumTradingEnvWrapper(
            _DummyEnv(),
            reward_scale=2.0,
            legacy_bankruptcy_reward=legacy,
            reward_type=rt,
        )
        assert env._ruin_reward == pytest.approx(expected)


class _DummyEnv:
    import gymnasium as gym

    observation_space = gym.spaces.Box(-1, 1, (1,))
    action_space = gym.spaces.Box(-1, 1, (1,))
