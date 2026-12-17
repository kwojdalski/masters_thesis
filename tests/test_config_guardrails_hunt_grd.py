"""Regression tests for the guardrail-hunt findings of 2026-12-14 (#1538-#1548)."""

from __future__ import annotations

import pytest

from trading_rl.config import ExperimentConfig
from trading_rl.config_guardrails_checks import (
    Severity,
    _check_action_bounds_asymmetry,
    _check_action_thresholds_invalid,
    _check_es_saturation_config,
    _check_es_stale_policy_config,
    _check_frames_per_batch_vs_train_size,
    _check_frictionless_microstructure,
    _check_off_policy_too_few_total_updates,
    _check_train_size_vs_warmup_rows,
    _check_validation_size_vs_eval_steps,
    _check_warmup_rows,
    _interval_hits,
    check_config_guardrails,
)

# ---------------------------------------------------------------------------
# #1538 - frames_per_batch vs the real episode length
# ---------------------------------------------------------------------------


def test_frames_per_batch_check_subtracts_warmup_rows_in_memory() -> None:
    config = ExperimentConfig()
    config.data.memmap_dir = None
    config.data.train_size = 450
    config.data.warmup_rows = 300
    config.training.frames_per_batch = 200

    finding = _check_frames_per_batch_vs_train_size(config)

    assert finding is not None
    assert "150" in finding.message


def test_frames_per_batch_check_silent_when_episode_covers_batch() -> None:
    config = ExperimentConfig()
    config.data.memmap_dir = None
    config.data.train_size = 1_000
    config.data.warmup_rows = 300
    # 700 rows give 699 steps (#1902).
    config.training.frames_per_batch = 699

    assert _check_frames_per_batch_vs_train_size(config) is None


def test_frames_per_batch_check_uses_streaming_episode_length() -> None:
    config = ExperimentConfig()
    config.data.memmap_dir = "memmap-dir-placeholder"
    config.data.train_size = 1_000_000
    config.env.streaming_episode_length = 500
    config.training.frames_per_batch = 1_000

    finding = _check_frames_per_batch_vs_train_size(config)

    assert finding is not None
    assert "streaming_episode_length" in finding.parameter


# ---------------------------------------------------------------------------
# #1539 - every continuous action threshold is validated
# ---------------------------------------------------------------------------


def _continuous_config(positions: list[float], thresholds: list[float]):
    config = ExperimentConfig()
    config.env.backend = "gym_trading_env.continuous"
    config.env.positions = positions
    config.env.continuous_action_thresholds = thresholds
    return config


@pytest.mark.parametrize(
    ("positions", "thresholds"),
    [
        ([-1, 1], [1.0]),  # single threshold, long side unreachable
        ([-1, 0, 1, 2], [-0.3, 0.3, 1.5]),  # last threshold unreachable
        ([-1, 0, 1, 2], [-0.3, 0.6, 0.2]),  # unsorted later thresholds
    ],
)
def test_threshold_check_flags_unreachable_positions(
    positions: list[float], thresholds: list[float]
) -> None:
    finding = _check_action_thresholds_invalid(
        _continuous_config(positions, thresholds)
    )
    assert finding is not None
    assert finding.severity is Severity.WARN


def test_threshold_check_flags_wrong_threshold_count_as_fatal() -> None:
    finding = _check_action_thresholds_invalid(
        _continuous_config([-1, 0, 1], [-0.3, 0.0, 0.3])
    )
    assert finding is not None
    assert finding.severity is Severity.FATAL


@pytest.mark.parametrize(
    ("positions", "thresholds"),
    [([-1, 1], [0.0]), ([-1, 0, 1], [-0.33, 0.33]), ([-1, 0, 1, 2], [-0.5, 0, 0.5])],
)
def test_threshold_check_accepts_valid_thresholds(
    positions: list[float], thresholds: list[float]
) -> None:
    assert (
        _check_action_thresholds_invalid(_continuous_config(positions, thresholds))
        is None
    )


def test_threshold_checks_ignore_backends_without_thresholds() -> None:
    config = _continuous_config([-1, 1], [1.0])
    config.env.backend = "gym_trading_env.discrete"
    assert _check_action_thresholds_invalid(config) is None
    assert _check_action_bounds_asymmetry(config) is None


def test_asymmetry_check_uses_outermost_thresholds() -> None:
    config = _continuous_config([-1, 0, 1, 2], [-0.2, 0.0, 0.9])
    finding = _check_action_bounds_asymmetry(config)
    assert finding is not None
    assert "0.9" in finding.message


# ---------------------------------------------------------------------------
# #1540 - es_stale_policy_min_ratio above 1 can never be met
# ---------------------------------------------------------------------------


def test_stale_policy_ratio_above_one_is_fatal() -> None:
    config = ExperimentConfig()
    config.training.es_stale_policy_min_ratio = 5
    config.training.es_stale_policy_window = 20

    finding = _check_es_stale_policy_config(config)

    assert finding is not None
    assert finding.severity is Severity.FATAL
    assert finding.parameter == "training.es_stale_policy_min_ratio"


@pytest.mark.parametrize("ratio", [0.0, 0.05, 1.0])
def test_stale_policy_ratio_in_unit_interval_passes(ratio: float) -> None:
    config = ExperimentConfig()
    config.training.es_stale_policy_min_ratio = ratio
    config.training.es_stale_policy_window = 20
    assert _check_es_stale_policy_config(config) is None


# ---------------------------------------------------------------------------
# #1541 - es_saturation_max_rate >= 1 disables the saturation stop
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rate", [1.0, 95])
def test_saturation_rate_at_or_above_one_warns(rate: float) -> None:
    config = ExperimentConfig()
    config.training.es_saturation_max_rate = rate
    config.training.es_saturation_window = 20

    finding = _check_es_saturation_config(config)

    assert finding is not None
    assert finding.parameter == "training.es_saturation_max_rate"
    assert "never fire" in finding.message


def test_saturation_rate_below_one_passes() -> None:
    config = ExperimentConfig()
    config.training.es_saturation_max_rate = 0.95
    config.training.es_saturation_window = 20
    assert _check_es_saturation_config(config) is None


# ---------------------------------------------------------------------------
# #1542 - frictionless check reads feature_groups when it is set
# ---------------------------------------------------------------------------


def test_frictionless_check_reads_feature_groups(tmp_path) -> None:
    groups = tmp_path / "groups.yaml"
    groups.write_text(
        """
groups:
  micro:
    description: microstructure
    features:
      - name: hft_microprice
        feature_type: log_return
""".lstrip()
    )
    config = ExperimentConfig()
    config.data.feature_groups = str(groups)
    config.data.feature_config = None
    config.env.feature_columns = None
    config.env.trading_fees = 0.0
    config.env.execution_price = "mid"

    assert _check_frictionless_microstructure(config) is not None


# ---------------------------------------------------------------------------
# #1543 - per-day mode: warmup is stripped per day file, not from train_size
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "check", [_check_train_size_vs_warmup_rows, _check_warmup_rows]
)
def test_warmup_checks_skip_per_day_mode(check) -> None:
    config = ExperimentConfig()
    config.data.train_size = 5_000
    config.data.warmup_rows = 5_000
    assert check(config) is not None  # fires in single-split mode

    config.data.val_data_paths = ["day2.parquet"]
    assert check(config) is None


# ---------------------------------------------------------------------------
# #1544 - batch arithmetic matches the training loop
# ---------------------------------------------------------------------------


def _td3_config(max_steps: int, init_rand_steps: int) -> ExperimentConfig:
    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.training.max_steps = max_steps
    config.training.frames_per_batch = 200
    config.training.init_rand_steps = init_rand_steps
    config.training.optim_steps_per_batch = 1
    return config


@pytest.mark.parametrize(
    ("max_steps", "init_rand_steps", "expected"),
    # Measured on real TD3 runs: batches 1-4 and 0-5 run optimisation steps.
    [(1_000, 250, 4), (1_100, 0, 6)],
)
def test_interval_hits_match_training_loop(
    max_steps: int, init_rand_steps: int, expected: int
) -> None:
    config = _td3_config(max_steps, init_rand_steps)
    assert _interval_hits(config, 1) == expected

    finding = _check_off_policy_too_few_total_updates(config)
    assert finding is not None
    assert f"Total gradient updates = {expected} " in finding.message


# ---------------------------------------------------------------------------
# #1545 - disabled_guardrails given as a plain string
# ---------------------------------------------------------------------------

_SCENARIO = "src/configs/scenarios/sine_wave/td3_no_trend"


@pytest.mark.parametrize(
    "override",
    [
        "disabled_guardrails=check_no_neutral_position",
        "disabled_guardrails=[check_no_neutral_position]",
    ],
)
def test_disabled_guardrails_string_override_is_one_name(override: str) -> None:
    config = ExperimentConfig.load(_SCENARIO, overrides=[override])

    assert config.disabled_guardrails == ["check_no_neutral_position"]
    findings = check_config_guardrails(config)
    assert not any(f.parameter == "disabled_guardrails" for f in findings)


def test_unknown_disabled_guardrail_name_is_reported() -> None:
    config = ExperimentConfig()
    config.disabled_guardrails = ["check_does_not_exist"]

    findings = check_config_guardrails(config)

    unknown = [f for f in findings if f.parameter == "disabled_guardrails"]
    assert len(unknown) == 1
    assert "check_does_not_exist" in unknown[0].message


# ---------------------------------------------------------------------------
# #1547 - the evaluator caps the rollout at validation_size - 1 steps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("validation_size", "eval_steps", "fires"),
    [(25, 25, True), (25, 26, True), (25, 24, False)],
)
def test_validation_size_check_accounts_for_transition_cap(
    validation_size: int, eval_steps: int, fires: bool
) -> None:
    config = ExperimentConfig()
    config.evaluation.eval_fraction = None
    config.data.validation_size = validation_size
    config.evaluation.eval_steps = eval_steps

    finding = _check_validation_size_vs_eval_steps(config)

    assert (finding is not None) is fires
    if fires:
        assert "at most 24 steps" in finding.message


def test_validation_size_check_skips_eval_fraction() -> None:
    config = ExperimentConfig()
    config.data.validation_size = 25
    config.evaluation.eval_fraction = 1.0
    assert _check_validation_size_vs_eval_steps(config) is None


# ---------------------------------------------------------------------------
# #1548 - no per-episode normalizer warm-up in streaming mode
# ---------------------------------------------------------------------------


def test_short_streaming_episodes_do_not_warn_about_warmup_rows() -> None:
    # Features are normalized and warm-up rows dropped before the memmap is
    # written; reset() only slices those rows, so episode length and warm-up
    # length are unrelated.
    config = ExperimentConfig()
    config.data.memmap_dir = "memmap-dir-placeholder"
    config.data.train_size = 100_000
    config.data.warmup_rows = 60
    config.env.streaming_episode_length = 40

    findings = check_config_guardrails(config)

    assert not any(
        "streaming_episode_length" in f.parameter and "warmup_rows" in f.parameter
        for f in findings
    )


# ---------------------------------------------------------------------------
# #1788 - continuous_action_thresholds: null
# ---------------------------------------------------------------------------


def test_null_action_thresholds_rejected_at_load() -> None:
    with pytest.raises(ValueError, match="continuous_action_thresholds must not"):
        ExperimentConfig.load(
            _SCENARIO, overrides=["env.continuous_action_thresholds=null"]
        )


def test_frames_per_batch_check_counts_steps_not_rows() -> None:
    # An n-row episode has n - 1 steps, and gym_anytrading also skips its
    # observation window (24 for forex-v0) (#1902).
    config = ExperimentConfig()
    config.data.memmap_dir = None
    config.data.train_size = 450
    config.data.warmup_rows = 300
    config.env.backend = "gym_trading_env.continuous"
    config.training.frames_per_batch = 150
    assert _check_frames_per_batch_vs_train_size(config) is not None
    config.training.frames_per_batch = 149
    assert _check_frames_per_batch_vs_train_size(config) is None

    config.env.backend = "gym_anytrading.forex"
    config.training.frames_per_batch = 126
    assert _check_frames_per_batch_vs_train_size(config) is not None
    config.training.frames_per_batch = 125
    assert _check_frames_per_batch_vs_train_size(config) is None


def test_frames_per_batch_check_per_day_mode_keeps_train_size_rows() -> None:
    # Per-day in-memory mode removes warm-up per day before train_size (#1904).
    config = ExperimentConfig()
    config.data.memmap_dir = None
    config.data.val_data_paths = ["val_day.parquet"]
    config.data.train_size = 500
    config.data.warmup_rows = 300
    config.env.backend = "gym_trading_env.continuous"
    config.training.frames_per_batch = 300
    assert _check_frames_per_batch_vs_train_size(config) is None
    config.training.frames_per_batch = 500
    assert _check_frames_per_batch_vs_train_size(config) is not None
