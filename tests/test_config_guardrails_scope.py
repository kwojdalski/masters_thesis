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
