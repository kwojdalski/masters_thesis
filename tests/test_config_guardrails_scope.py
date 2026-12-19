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


def test_run_length_checks_count_whole_collected_batches() -> None:
    # The loop collects ceil(max_steps / fpb) full batches (#1898).
    from trading_rl.config_guardrails_checks import (
        _check_buffer_never_full,
        _check_effective_training_steps,
        _check_frames_per_batch_vs_max_steps,
    )

    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.training.max_steps = 399
    config.training.frames_per_batch = 200
    assert _check_frames_per_batch_vs_max_steps(config) is None
    config.training.max_steps = 200
    assert _check_frames_per_batch_vs_max_steps(config) is not None

    config.training.max_steps = 10_001
    config.training.frames_per_batch = 400
    config.training.buffer_size = 10_400
    assert _check_buffer_never_full(config) is None
    config.training.buffer_size = 10_401
    assert _check_buffer_never_full(config) is not None

    config.training.max_steps = 1_500
    config.training.init_rand_steps = 900
    config.training.frames_per_batch = 200
    finding = _check_effective_training_steps(config)
    assert finding is not None
    assert "only 800 collected steps" in finding.message
    assert "~4 collection iterations" in finding.message


def test_sample_size_vs_init_rand_uses_first_update_fill() -> None:
    # The first update sees the whole batch that crosses init_rand_steps (#1899).
    from trading_rl.config_guardrails_checks import _check_sample_size_vs_init_rand

    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.training.frames_per_batch = 200
    config.training.sample_size = 64
    config.training.buffer_size = 100_000
    for init_rand in (0, 40):
        config.training.init_rand_steps = init_rand
        assert _check_sample_size_vs_init_rand(config) is None, init_rand

    config.training.frames_per_batch = 32
    config.training.init_rand_steps = 0
    finding = _check_sample_size_vs_init_rand(config)
    assert finding is not None
    assert "32 transitions" in finding.message


def test_init_rand_too_small_uses_batch_rounded_warmup() -> None:
    # 900 random steps at fpb=200 buffer 1000 transitions = 5% of 20_000 (#1906).
    from trading_rl.config_guardrails_checks import _check_init_rand_too_small

    config = ExperimentConfig()
    config.training.algorithm = "DDPG"
    config.training.init_rand_steps = 900
    config.training.frames_per_batch = 200
    config.training.buffer_size = 20_000
    assert _check_init_rand_too_small(config) is None

    config.training.init_rand_steps = 600
    finding = _check_init_rand_too_small(config)
    assert finding is not None
    assert "800 transitions" in finding.message


def test_effective_eval_steps_applies_split_cap() -> None:
    # The evaluator runs min(resolved, len(val) - 1) steps (#1900).
    from trading_rl.config_guardrails_checks import (
        _check_eval_steps_too_small,
        _check_temp_eval_shorter_than_final,
    )

    config = ExperimentConfig()
    config.data.validation_size = 10
    config.evaluation.eval_fraction = 1.0
    assert _check_eval_steps_too_small(config) is not None

    config = ExperimentConfig()
    config.data.validation_size = 5_000
    config.evaluation.eval_steps = 5_000
    config.training.temp_eval.interval = 1_000
    config.training.temp_eval.max_steps = 4_999
    assert _check_temp_eval_shorter_than_final(config) is None
    config.training.temp_eval.max_steps = 4_000
    assert _check_temp_eval_shorter_than_final(config) is not None


def test_action_bounds_asymmetry_checks_single_threshold() -> None:
    # Two positions have one threshold; [0.6] maps 80% of tanh range to short (#1903).
    from trading_rl.config_guardrails_checks import _check_action_bounds_asymmetry

    config = ExperimentConfig()
    config.env.backend = "gym_trading_env.continuous"
    config.env.positions = [-1, 1]
    config.env.continuous_action_thresholds = [0.6]
    finding = _check_action_bounds_asymmetry(config)
    assert finding is not None
    assert "[0.6]" in finding.message

    config.env.continuous_action_thresholds = [0.0]
    assert _check_action_bounds_asymmetry(config) is None
