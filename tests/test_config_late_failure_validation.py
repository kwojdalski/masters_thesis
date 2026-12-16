"""Config errors that used to surface only after data preparation (#1813-#1819)."""

from __future__ import annotations

import pytest

from trading_rl.config import ExperimentConfig


@pytest.mark.parametrize("value", [0, -50])
def test_non_positive_temp_eval_max_steps_is_rejected(value: int) -> None:
    # 0 ran empty eval rollouts; a negative cap aborted training (#1815).
    with pytest.raises(ValueError, match=r"temp_eval\.max_steps"):
        ExperimentConfig.from_dict(
            {"training": {"temp_eval": {"interval": 200, "max_steps": value}}}
        )


def test_temp_eval_max_steps_is_ignored_when_temp_eval_is_off() -> None:
    config = ExperimentConfig.from_dict({"training": {"temp_eval": {"max_steps": 0}}})
    assert config.training.temp_eval.interval is None


@pytest.mark.parametrize("algorithm", ["TD3", "PPO"])
@pytest.mark.parametrize("name", ["actor_weight_decay", "value_weight_decay"])
def test_negative_weight_decay_is_rejected(algorithm: str, name: str) -> None:
    # TD3 crashed in Adam after data prep; PPO grew the weights (#1813).
    with pytest.raises(ValueError, match=name):
        ExperimentConfig.from_dict({"training": {"algorithm": algorithm, name: -0.01}})


def test_zero_weight_decay_is_allowed() -> None:
    config = ExperimentConfig.from_dict(
        {"training": {"actor_weight_decay": 0.0, "value_weight_decay": 0.0}}
    )
    assert config.training.actor_weight_decay == 0.0


@pytest.mark.parametrize("value", [0.0, -0.001])
def test_non_positive_sac_alpha_lr_is_rejected(value: float) -> None:
    # < 0 crashed in Adam after data prep; 0 froze alpha silently (#1814).
    with pytest.raises(ValueError, match="alpha_lr"):
        ExperimentConfig.from_dict(
            {"training": {"algorithm": "SAC", "sac": {"alpha_lr": value}}}
        )


def test_td3_without_any_target_network_is_rejected() -> None:
    # TD3Trainer raised this only after data preparation (#1818).
    with pytest.raises(ValueError, match="delay_actor"):
        ExperimentConfig.from_dict(
            {
                "training": {
                    "algorithm": "TD3",
                    "td3": {"delay_actor": False, "delay_qvalue": False},
                }
            }
        )


def test_td3_with_one_target_network_is_allowed() -> None:
    config = ExperimentConfig.from_dict(
        {"training": {"algorithm": "TD3", "td3": {"delay_actor": False}}}
    )
    assert config.training.td3.delay_qvalue is True


@pytest.mark.parametrize("algorithm", ["PPO", "RECURRENT_PPO"])
def test_ppo_with_throttled_env_is_rejected(algorithm: str) -> None:
    # The PPO trainers refused this only after data preparation (#1819).
    with pytest.raises(ValueError, match="action_every_n_steps=5"):
        ExperimentConfig.from_dict(
            {"training": {"algorithm": algorithm}, "env": {"action_every_n_steps": 5}}
        )


def test_off_policy_with_throttled_env_is_allowed() -> None:
    config = ExperimentConfig.from_dict(
        {"training": {"algorithm": "TD3"}, "env": {"action_every_n_steps": 5}}
    )
    assert config.env.action_every_n_steps == 5
