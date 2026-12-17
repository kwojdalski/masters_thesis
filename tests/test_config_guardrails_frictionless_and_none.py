"""Guardrail checks added / fixed for experiment-audit 2026-08-31 findings #17, #18.

#17 - `data.train_size: null` (a legal "use every row" setting) made five
size-ratio checks raise TypeError, which `check_config_guardrails` swallowed to a
log line while still printing "Guardrails passed".

#18 - nothing flagged the frictionless-microstructure combination
(trading_fees=0 + execution_price='mid' + exec_latency_ticks=0 on a microstructure
feature set) that lets an agent harvest the uncharged half-spread.
"""

from __future__ import annotations

import pytest

from trading_rl.config import ExperimentConfig
from trading_rl.config_guardrails_checks import (
    Severity,
    _check_frictionless_microstructure,
    check_config_guardrails,
)

_FRICTIONLESS_PARAM = (
    "env.trading_fees / env.execution_price / "
    "env.obs_latency_ticks / env.exec_latency_ticks"
)


# ---------------------------------------------------------------------------
# #17 - train_size: None must not crash any check
# ---------------------------------------------------------------------------


def _config_that_would_trip_the_size_checks() -> ExperimentConfig:
    """train_size=None with every condition the 5 ratio checks look at set to a
    value that WOULD fire if train_size were an int."""
    config = ExperimentConfig()
    config.data.train_size = None
    config.data.memmap_dir = "memmap-dir-placeholder"  # defeats streaming early-returns
    config.data.warmup_rows = 10_000
    config.env.streaming_episode_length = 1_000_000
    # One step fewer than the episode's rows, so a batch fits exactly (#1902).
    config.training.frames_per_batch = 999_999
    return config


def test_train_size_none_does_not_crash_any_guardrail_check() -> None:
    findings = check_config_guardrails(_config_that_would_trip_the_size_checks())

    # A swallowed TypeError now surfaces as a WARN with a "guardrail:" parameter;
    # there must be none of those.
    crashed = [f for f in findings if f.parameter.startswith("guardrail:")]
    assert not crashed, [f.message for f in crashed]


@pytest.mark.parametrize(
    "check_name",
    [
        "_check_streaming_episode_vs_train_size",
        "_check_train_size_vs_warmup_rows",
        "_check_warmup_rows",
        "_check_frames_per_batch_vs_train_size",
        "_check_streaming_episode_too_long",
    ],
)
def test_each_size_check_returns_none_for_null_train_size(check_name: str) -> None:
    from trading_rl import config_guardrails_checks as m

    check = getattr(m, check_name)
    assert check(_config_that_would_trip_the_size_checks()) is None


def test_a_check_that_raises_is_surfaced_as_a_warn_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trading_rl import config_guardrails_checks as m

    def _boom(_config: ExperimentConfig):
        raise RuntimeError("simulated guardrail bug")

    _boom.__name__ = "_check_simulated_bug"
    monkeypatch.setattr(m, "_ALL_CHECKS", [_boom])

    findings = check_config_guardrails(ExperimentConfig())

    assert len(findings) == 1
    assert findings[0].severity == Severity.WARN
    assert findings[0].parameter == "guardrail:_check_simulated_bug"
    assert "simulated guardrail bug" in findings[0].message


# ---------------------------------------------------------------------------
# #18 - frictionless-microstructure combination
# ---------------------------------------------------------------------------


def _frictionless_micro_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.env.trading_fees = 0.0
    config.env.execution_price = "mid"
    config.env.exec_latency_ticks = 0
    config.env.feature_columns = [
        "feature_hft_microprice_divergence",
        "feature_hft_ofi",
        "feature_position",
    ]
    return config


def test_frictionless_microstructure_combination_warns() -> None:
    finding = _check_frictionless_microstructure(_frictionless_micro_config())
    assert finding is not None
    assert finding.severity == Severity.WARN
    assert finding.parameter == _FRICTIONLESS_PARAM


def test_frictionless_warning_reads_feature_config_when_columns_unset(tmp_path) -> None:
    """Issue #1381: feature_columns=None observes every feature_* column."""
    path = tmp_path / "f.yaml"
    path.write_text("features:\n  - name: hft_ofi\n    feature_type: column_value\n")
    config = _frictionless_micro_config()
    config.env.feature_columns = None
    config.data.feature_config = str(path)
    finding = _check_frictionless_microstructure(config)
    assert finding is not None and finding.severity == Severity.WARN


def test_streaming_episode_capacity_excludes_warmup_rows() -> None:
    """Issue #1380: the memmap holds train_size - warmup_rows rows."""
    from trading_rl.config_guardrails_checks import (
        _check_streaming_episode_vs_train_size,
    )

    config = ExperimentConfig()
    config.data.memmap_dir = "memmap-dir-placeholder"
    config.data.val_data_paths = None
    config.data.train_size = 50_000
    config.data.warmup_rows = 300
    config.env.streaming_episode_length = 50_000
    finding = _check_streaming_episode_vs_train_size(config)
    assert finding is not None and finding.severity == Severity.FATAL


def test_opt_in_silences_the_frictionless_warning() -> None:
    config = _frictionless_micro_config()
    config.env.allow_frictionless = True
    assert _check_frictionless_microstructure(config) is None


@pytest.mark.parametrize(
    ("attr", "value"),
    [
        ("trading_fees", 1e-4),
        ("execution_price", "bid_ask"),
        ("exec_latency_ticks", 1),
        # The env sums obs and exec latency into one shift (#1546).
        ("obs_latency_ticks", 1),
        ("obs_latency_us", 50.0),
        ("exec_latency_us", 50.0),
    ],
)
def test_any_single_realistic_ingredient_clears_the_warning(
    attr: str, value: object
) -> None:
    config = _frictionless_micro_config()
    setattr(config.env, attr, value)
    assert _check_frictionless_microstructure(config) is None


def test_frictionless_without_microstructure_features_does_not_warn() -> None:
    config = _frictionless_micro_config()
    config.env.feature_columns = ["feature_log_return", "feature_position"]
    assert _check_frictionless_microstructure(config) is None


def test_the_four_h1_dsr_scenarios_opt_in_so_the_warning_is_silent() -> None:
    """The deliberate signal-ceiling arm sets env.allow_frictionless: true."""
    from pathlib import Path

    root = Path("src/configs/scenarios/pooled")
    for algo in ("td3", "ddpg", "ppo", "random"):
        scenario = root / f"{algo}_hft_lob_state_space_pooled_streaming_selected_dsr"
        config = ExperimentConfig.load(scenario, command="train")
        assert config.env.allow_frictionless is True, algo
        assert _check_frictionless_microstructure(config) is None, algo


def test_position_checks_ignore_backends_that_do_not_read_positions() -> None:
    """Issue #1382: tradingenv/gym_anytrading ignore env.positions."""
    from trading_rl.config_guardrails_checks import _check_positions_one_sided

    config = ExperimentConfig()
    config.env.positions = [0, 1]
    config.env.backend = "tradingenv"
    assert _check_positions_one_sided(config) is None
    config.env.backend = "gym_trading_env.discrete"
    assert _check_positions_one_sided(config) is not None


def test_init_rand_too_small_only_fires_on_its_five_percent_rule() -> None:
    """Issue #1383: the sample_size case belongs to another check."""
    from trading_rl.config_guardrails_checks import _check_init_rand_too_small

    config = ExperimentConfig()
    config.training.algorithm = "TD3"
    config.training.buffer_size = 1000
    config.training.sample_size = 128
    # fpb=1 so the batch-rounded warm-up (#1906) stays close to init_rand_steps.
    config.training.frames_per_batch = 1
    config.training.init_rand_steps = 100
    assert _check_init_rand_too_small(config) is None
    config.training.init_rand_steps = 10
    assert _check_init_rand_too_small(config) is not None


def _interval_config(algorithm, **training):
    config = ExperimentConfig()
    config.training.algorithm = algorithm
    for key, value in training.items():
        setattr(config.training, key, value)
    return config


def test_eval_and_log_interval_checks_count_optimisation_steps() -> None:
    """Issue #1374: intervals are in optimisation steps, not env frames."""
    from trading_rl.config_guardrails_checks import (
        _check_eval_interval,
        _check_log_interval_too_coarse,
    )

    # TD3: 100k frames look like 100 checkpoints, but the run does 0 evaluations.
    td3 = _interval_config(
        "TD3",
        max_steps=100_000,
        frames_per_batch=1000,
        optim_steps_per_batch=1,
        init_rand_steps=5000,
        eval_interval=1000,
        log_interval=1000,
    )
    assert _check_eval_interval(td3) is not None
    assert _check_log_interval_too_coarse(td3) is not None
    # PPO: 10k frames / 3000 would say 3; real count is 1.
    ppo = _interval_config(
        "PPO",
        max_steps=10_000,
        frames_per_batch=2000,
        sample_size=64,
        eval_interval=3000,
    )
    ppo.training.ppo.epochs = 4
    finding = _check_eval_interval(ppo)
    assert finding is not None and "only 1 evaluation checkpoint" in finding.message
    # RANDOM never evaluates.
    rnd = _interval_config("RANDOM", max_steps=2000, eval_interval=1000)
    assert _check_eval_interval(rnd) is None
