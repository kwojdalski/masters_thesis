"""The continuous gym_trading_env backend must execute the action it is given."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from trading_rl.config import ExperimentConfig
from trading_rl.continuous_action_wrapper import ContinuousToDiscreteAction
from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder, EnvBuildParams


def _env(positions: list[int], thresholds: list[float]):
    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.env.backend = "gym_trading_env.continuous"
    config.env.positions = positions
    config.env.continuous_action_thresholds = thresholds
    prices = 100.0 * 1.01 ** np.arange(30.0)
    df = pd.DataFrame(
        dict.fromkeys(("open", "high", "low", "close"), prices) | {"volume": 1.0},
        index=pd.date_range("2024-01-01", periods=30, freq="h"),
    )
    df["feature_x"] = 0.0
    params = EnvBuildParams.from_config(config)
    return AlgorithmicEnvironmentBuilder().create(df, params, use_memmap=False)


def _rewards(env, action: float) -> np.ndarray:
    rollout = env.rollout(
        5, lambda td: td.set("action", torch.tensor([action])), auto_cast_to_device=True
    )
    assert rollout["action"].flatten().tolist() == pytest.approx([action] * 5)
    return rollout["next", "reward"].flatten().numpy()


def test_each_action_region_reaches_its_position() -> None:
    env = _env([-1, 0, 1], [-0.33, 0.33])

    assert _rewards(env, -0.9)[1:].max() < 0  # short a rising price
    assert _rewards(env, 0.1) == pytest.approx(np.zeros(5))
    assert _rewards(env, 0.9)[1:].min() > 0


def test_two_positions_split_at_a_single_threshold() -> None:
    env = _env([-1, 1], [0.0])

    assert _rewards(env, -0.2)[1:].max() < 0
    assert _rewards(env, 0.2)[1:].min() > 0


def test_threshold_count_must_match_positions() -> None:
    with pytest.raises(ValueError, match="threshold"):
        ContinuousToDiscreteAction([-1, 1], [-0.33, 0.33])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize(
    ("positions", "thresholds"), [([-1, 0, 1], [-0.33, 0.33]), ([-1, 1], [0.0])]
)
def test_non_finite_actions_are_rejected(positions, thresholds, bad):
    """#2021: NaN compared False everywhere and executed as a valid position."""
    transform = ContinuousToDiscreteAction(positions, thresholds)
    with pytest.raises(ValueError, match="NaN or infinite"):
        transform._continuous_to_discrete(torch.tensor([[0.5], [bad]]))
