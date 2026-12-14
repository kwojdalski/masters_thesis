"""Regression tests: guardrail checks must read the nested TrainingConfig
sub-configs (training.td3.*, training.ppo.*) rather than pre-refactor flat
attributes that no longer exist. A check reading a removed flat attribute
raises AttributeError, which check_config_guardrails silently swallows
("never let a guardrail crash the run"), so a broken check just never fires
instead of erroring -- these tests confirm each check still fires.
"""

from __future__ import annotations

import pytest

from trading_rl.config import ExperimentConfig
from trading_rl.config_guardrails_checks import Severity, check_config_guardrails


def _findings_for(config: ExperimentConfig, parameter: str) -> list:
    return [f for f in check_config_guardrails(config) if f.parameter == parameter]


def test_ppo_updates_per_rollout_check_reads_nested_epochs() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "PPO"
    config.training.ppo.epochs = 50
    config.training.frames_per_batch = 64
    config.training.sample_size = 1

    findings = _findings_for(
        config, "training.ppo.epochs / training.frames_per_batch / training.sample_size"
    )
    assert len(findings) == 1
    assert findings[0].severity == Severity.WARN


def test_td3_noise_vs_clip_check_reads_nested_policy_noise_and_clip() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.training.td3.policy_noise = 0.6
    config.training.td3.noise_clip = 0.3

    findings = _findings_for(
        config, "training.td3.policy_noise / training.td3.noise_clip"
    )
    assert len(findings) == 1
    assert findings[0].severity == Severity.WARN


def test_ppo_clip_epsilon_check_reads_nested_clip_epsilon() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "PPO"
    config.training.ppo.clip_epsilon = 0.9

    findings = _findings_for(config, "training.ppo.clip_epsilon")
    assert len(findings) == 1
    assert findings[0].severity == Severity.WARN


def test_no_exploration_check_reads_nested_exploration_noise_std() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.training.td3.exploration_noise_std = 0.0
    config.training.init_rand_steps = 0

    findings = _findings_for(
        config, "training.td3.exploration_noise_std / training.init_rand_steps"
    )
    assert len(findings) == 1
    assert findings[0].severity == Severity.WARN


def test_ppo_entropy_bonus_check_reads_nested_entropy_bonus() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "PPO"
    config.training.ppo.entropy_bonus = 0.5

    findings = _findings_for(config, "training.ppo.entropy_bonus")
    assert len(findings) == 1
    assert findings[0].severity == Severity.WARN


def test_ppo_vf_coef_check_reads_nested_vf_coef() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "PPO"
    config.training.ppo.vf_coef = 2.0

    findings = _findings_for(config, "training.ppo.vf_coef")
    assert len(findings) == 1
    assert findings[0].severity == Severity.WARN


def test_exploration_noise_too_large_check_reads_nested_exploration_noise_std() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.training.td3.exploration_noise_std = 1.5

    findings = _findings_for(config, "training.td3.exploration_noise_std")
    assert len(findings) == 1
    assert findings[0].severity == Severity.WARN


def test_undersized_batches_are_warnings_not_fatal() -> None:
    # Off-policy buffers sample with replacement and PPO's sampler returns the
    # whole rollout, so none of these configs crash (#969).
    td3 = ExperimentConfig()
    td3.training.algorithm = "TD3"
    td3.training.init_rand_steps = 0
    td3.training.sample_size = 128
    td3.training.buffer_size = 64
    for param in (
        "training.sample_size / training.init_rand_steps",
        "training.sample_size / training.buffer_size",
    ):
        findings = _findings_for(td3, param)
        assert len(findings) == 1
        assert findings[0].severity == Severity.WARN

    ppo = ExperimentConfig()
    ppo.training.algorithm = "PPO"
    ppo.training.sample_size = 256
    ppo.training.frames_per_batch = 200
    findings = _findings_for(ppo, "training.sample_size / training.frames_per_batch")
    assert len(findings) == 1
    assert findings[0].severity == Severity.WARN


def test_td3_exploration_noise_reports_a_single_suppressible_finding() -> None:
    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.training.td3.exploration_noise_std = 2.0

    findings = _findings_for(config, "training.td3.exploration_noise_std")
    assert len(findings) == 1

    config.disabled_guardrails = ["check_exploration_noise_too_large"]
    assert _findings_for(config, "training.td3.exploration_noise_std") == []


def test_every_finding_parameter_names_a_real_config_key() -> None:
    import re
    from pathlib import Path

    import trading_rl.config_guardrails_checks as checks

    source = Path(checks.__file__).read_text()
    literals = re.findall(r'parameter\s*=\s*"([^"]+)"', source)
    assert literals
    unresolved = []
    for literal in literals:
        for token in re.findall(r"[A-Za-z_][\w.]*", literal):
            obj = ExperimentConfig()
            for part in token.split("."):
                if not hasattr(obj, part):
                    unresolved.append(token)
                    break
                obj = getattr(obj, part)
    assert not unresolved, sorted(set(unresolved))


def test_per_day_mode_skips_streaming_episode_vs_train_size_checks() -> None:
    """With val_data_paths every day file is streamed in full, so train_size
    (which only truncates the train-eval sample) must not gate episode length."""
    config = ExperimentConfig()
    config.data.memmap_dir = "data/memmap/x"
    config.data.train_size = 5000
    config.env.streaming_episode_length = 20000
    param = "env.streaming_episode_length / data.train_size"
    assert any(f.severity == Severity.FATAL for f in _findings_for(config, param))
    config.data.val_data_paths = ["data/raw/AAA/val.parquet"]
    assert _findings_for(config, param) == []


def test_unknown_eval_symbol_selection_is_rejected() -> None:
    import pytest

    from trading_rl.data.preparation import _resolve_symbol_index

    with pytest.raises(ValueError, match="eval_symbol_selection"):
        ExperimentConfig.from_dict({"data": {"eval_symbol_selection": "rotatd"}})
    with pytest.raises(ValueError, match="eval_symbol_selection"):
        _resolve_symbol_index("rotatd", 6, seed=3)
    assert _resolve_symbol_index("rotated", 6, seed=3) == 3


def test_out_of_range_statistical_testing_params_are_rejected() -> None:
    """A percentage typo silently made every verdict not significant (#1488)."""
    for key, value in (
        ("confidence_level", 95),
        ("confidence_level", 0.0),
        ("n_bootstrap_samples", 0),
        ("n_permutations", 0),
    ):
        with pytest.raises(ValueError, match=key):
            ExperimentConfig.from_dict({"statistical_testing": {key: value}})
    ExperimentConfig.from_dict({"statistical_testing": {"confidence_level": 0.99}})


def test_negative_benchmark_random_seed_is_rejected() -> None:
    """np.random.default_rng rejects it later, dropping the random rows (#1676)."""
    with pytest.raises(ValueError, match=r"benchmarks\.random_seed"):
        ExperimentConfig.from_dict({"benchmarks": {"random_seed": -1}})
    ExperimentConfig.from_dict({"benchmarks": {"random_seed": 0}})


def test_saturation_guardrail_warns_on_anytrading_backend() -> None:
    """#1660: gym_anytrading has no flat position to measure saturation against."""
    config = ExperimentConfig()
    config.env.backend = "gym_anytrading.stocks"
    config.training.es_saturation_max_rate = 0.9
    config.training.es_saturation_window = 10

    findings = _findings_for(config, "training.es_saturation_max_rate")
    assert len(findings) == 1
    assert "no flat position" in findings[0].message


def test_saturation_guardrail_warns_on_gym_trading_env_without_flat_position() -> None:
    """#1745: gym_trading_env with positions [-1, 1] never goes flat."""
    config = ExperimentConfig()
    config.env.backend = "gym_trading_env.continuous"
    config.env.positions = [-1, 1]
    config.training.es_saturation_max_rate = 0.9
    config.training.es_saturation_window = 10

    findings = _findings_for(config, "training.es_saturation_max_rate")
    assert len(findings) == 1
    assert "no flat position" in findings[0].message

    config.env.positions = [-1, 0, 1]
    assert _findings_for(config, "training.es_saturation_max_rate") == []
