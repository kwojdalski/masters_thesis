"""The configured PPO entropy bonus must reach ClipPPOLoss as its coefficient."""

from __future__ import annotations

import warnings

import pytest
from torchrl.envs import GymEnv

from trading_rl.config import ExperimentConfig
from trading_rl.trainers.ppo import PPOTrainer


def _ppo_loss(entropy_bonus: float):
    cfg = ExperimentConfig()
    training = cfg.training
    training.algorithm = "PPO"
    training.frames_per_batch = 16
    training.max_steps = 32
    training.ppo.entropy_bonus = entropy_bonus
    env = GymEnv("Pendulum-v1")
    n_obs = env.observation_spec["observation"].shape[-1]
    actor, value_net = PPOTrainer.build_models(n_obs, 1, cfg, env)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        trainer = PPOTrainer(
            actor,
            value_net,
            env,
            training,
            n_obs=n_obs,
            n_act=1,
            actor_hidden_dims=cfg.network.actor_hidden_dims,
            value_hidden_dims=cfg.network.value_hidden_dims,
        )
    return trainer.ppo_loss


@pytest.mark.parametrize("entropy_bonus", [0.15, 0.05])
def test_entropy_bonus_is_used_as_coefficient(entropy_bonus: float) -> None:
    # Regression: the float was passed to ClipPPOLoss's boolean entropy_bonus
    # flag, so the coefficient stayed at TorchRL's default 0.01.
    loss = _ppo_loss(entropy_bonus)
    assert loss.entropy_bonus is True
    assert float(loss.entropy_coeff) == pytest.approx(entropy_bonus)


def test_zero_entropy_bonus_disables_the_term() -> None:
    loss = _ppo_loss(0.0)
    assert loss.entropy_bonus is False
