"""Guardrails must only fire when the setting they check is actually in effect."""

from __future__ import annotations

from trading_rl.config import ExperimentConfig
from trading_rl.config_guardrails_checks import check_config_guardrails

EFFECTIVE_STEPS = "training.max_steps - training.init_rand_steps"


def _parameters(config: ExperimentConfig) -> set[str]:
    return {f.parameter for f in check_config_guardrails(config)}


def test_effective_training_steps_ignores_on_policy_algorithms() -> None:
    # init_rand_steps gates only replay-buffer trainers (#1015).
    for algorithm in ("PPO", "RANDOM"):
        config = ExperimentConfig()
        config.training.algorithm = algorithm
        config.training.max_steps = 5_500
        config.training.init_rand_steps = 5_000
        assert EFFECTIVE_STEPS not in _parameters(config), algorithm


def test_effective_training_steps_still_fires_for_off_policy() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.training.max_steps = 5_500
    config.training.init_rand_steps = 5_000
    assert EFFECTIVE_STEPS in _parameters(config)


TEMP_EVAL = "training.temp_eval.max_steps / evaluation.eval_steps"


def _long_eval_config(interval: int | None) -> ExperimentConfig:
    return ExperimentConfig.from_dict(
        {
            "seed": 1,
            "evaluation": {"eval_steps": 300_000},
            "training": {"max_steps": 1_000_000, "temp_eval": {"interval": interval}},
        }
    )


def test_temp_eval_check_skipped_when_periodic_eval_disabled() -> None:
    # interval=None means no periodic eval runs at all (#1016).
    assert TEMP_EVAL not in _parameters(_long_eval_config(None))


def test_temp_eval_check_fires_when_periodic_eval_enabled() -> None:
    assert TEMP_EVAL in _parameters(_long_eval_config(10_000))


def test_replay_settings_ignored_by_on_policy_and_baselines() -> None:
    # buffer_size, optim_steps_per_batch and sample_size are not read by
    # algorithms without a replay buffer or minibatches (#1896).
    cases = {
        "PPO": {"training.sample_size / training.buffer_size"},
        "RECURRENT_PPO": {
            "training.sample_size / training.buffer_size",
            "training.sample_size",
        },
        "RANDOM": {
            "training.sample_size / training.buffer_size",
            "training.sample_size",
            "training.checkpoint_interval / training.max_steps",
        },
    }
    for algorithm, absent in cases.items():
        config = ExperimentConfig()
        config.training.algorithm = algorithm
        config.training.optim_steps_per_batch = 500
        config.training.buffer_size = 4
        config.training.sample_size = 8
        config.training.max_steps = 200_000
        config.training.checkpoint_interval = 0
        params = _parameters(config)
        assert "training.optim_steps_per_batch" not in params, algorithm
        assert not absent & params, (algorithm, absent & params)


def test_network_and_lr_checks_skip_linear_and_random() -> None:
    for algorithm in ("LINEAR", "RANDOM"):
        config = ExperimentConfig()
        config.training.algorithm = algorithm
        config.network.actor_hidden_dims = [4]
        config.training.actor_lr = 0.05
        config.training.value_lr = 1e-3
        config.training.log_interval = 5_000
        config.training.eval_interval = 1_000
        params = _parameters(config)
        assert "network.actor_hidden_dims" not in params, algorithm
        assert "training.actor_lr / training.value_lr" not in params, algorithm
        assert "training.log_interval / training.eval_interval" not in params


def test_replay_and_network_checks_still_fire_for_td3() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.training.optim_steps_per_batch = 500
    config.training.buffer_size = 4
    config.training.sample_size = 8
    config.network.actor_hidden_dims = [4]
    params = _parameters(config)
    assert "training.optim_steps_per_batch" in params
    assert "training.sample_size / training.buffer_size" in params
    assert "training.sample_size" in params
    assert "network.actor_hidden_dims" in params
