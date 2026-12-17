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


@pytest.mark.parametrize(
    ("env", "match"),
    [
        (
            {
                "backend": "gym_trading_env.continuous",
                "reward_type": "differential_sharpe",
            },
            "reward_type",
        ),
        (
            {"backend": "gym_trading_env.discrete", "reward_scale": 10000.0},
            "reward_scale",
        ),
        (
            {
                "backend": "gym_anytrading.forex",
                "reward_type": "log_return",
                "reward_scale": 10000.0,
            },
            "reward_scale",
        ),
    ],
)
def test_backend_incompatible_reward_is_rejected(env: dict, match: str) -> None:
    # The env builder raised on these only after data preparation (#1871).
    with pytest.raises(ValueError, match=match):
        ExperimentConfig.from_dict({"env": env})


@pytest.mark.parametrize(
    "env",
    [
        {"backend": "tradingenv", "reward_type": "log_return", "reward_scale": 10000.0},
        {"backend": "tradingenv", "reward_type": "differential_sharpe"},
        {
            "backend": "gym_anytrading.forex",
            "reward_type": "differential_sharpe",
            "reward_scale": 10.0,
        },
    ],
)
def test_backend_compatible_reward_is_allowed(env: dict) -> None:
    config = ExperimentConfig.from_dict({"env": env})
    assert config.env.backend == env["backend"]


@pytest.mark.parametrize("ticks", [49, 60])
def test_latency_ticks_filling_streaming_window_are_rejected(ticks: int) -> None:
    # The first streaming reset raised in split_for_latency after data prep (#1887).
    with pytest.raises(ValueError, match="streaming_episode_length"):
        ExperimentConfig.from_dict(
            {
                "data": {"memmap_dir": "some/dir"},
                "env": {"streaming_episode_length": 50, "exec_latency_ticks": ticks},
            }
        )


def test_latency_ticks_leaving_two_rows_are_allowed() -> None:
    config = ExperimentConfig.from_dict(
        {
            "data": {"memmap_dir": "some/dir"},
            "env": {
                "streaming_episode_length": 50,
                "obs_latency_ticks": 41,
                "exec_latency_ticks": 7,
            },
        }
    )
    assert config.env.exec_latency_ticks == 7


def test_latency_ticks_filling_temp_eval_window_are_rejected() -> None:
    # The temp-eval env is built on max_steps + 1 rows (#1887).
    with pytest.raises(ValueError, match=r"temp_eval\.max_steps"):
        ExperimentConfig.from_dict(
            {
                "env": {"exec_latency_ticks": 8},
                "training": {"temp_eval": {"interval": 1000, "max_steps": 5}},
            }
        )


def test_latency_ticks_filling_periodic_eval_window_are_rejected() -> None:
    with pytest.raises(ValueError, match="periodic_eval_steps"):
        ExperimentConfig.from_dict(
            {
                "env": {"exec_latency_ticks": 8},
                "training": {"eval_interval": 100},
                "evaluation": {"periodic_eval_steps": 8},
            }
        )


def test_periodic_eval_window_is_ignored_when_eval_is_off() -> None:
    config = ExperimentConfig.from_dict(
        {
            "env": {"exec_latency_ticks": 8},
            "training": {"eval_interval": 0},
            "evaluation": {"periodic_eval_steps": 8},
        }
    )
    assert config.training.eval_interval == 0


@pytest.mark.parametrize("part", ["obs", "exec"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_non_finite_or_negative_latency_us_is_rejected(part: str, value: float) -> None:
    # NaN ran as a silent zero-latency arm; inf crashed in _us_to_ticks (#1889).
    with pytest.raises(ValueError, match=rf"env\.{part}_latency_us=.*finite"):
        ExperimentConfig.from_dict({"env": {f"{part}_latency_us": value}})


def test_finite_latency_us_is_allowed() -> None:
    config = ExperimentConfig.from_dict({"env": {"exec_latency_us": 1000}})
    assert config.env.exec_latency_us == 1000
