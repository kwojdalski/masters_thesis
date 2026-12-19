"""ExperimentConfig.from_dict must not silently drop benchmark/metrics settings."""

from __future__ import annotations

import pytest

from trading_rl.config import ExperimentConfig
from trading_rl.constants import BenchmarkName


def test_legacy_benchmark_bool_applies_on_top_of_enabled_list() -> None:
    # benchmarks.twap=true next to an `enabled` list used to vanish (#1018).
    config = ExperimentConfig.from_dict(
        {"benchmarks": {"enabled": ["buy_and_hold"], "twap": True}}
    )
    assert config.benchmarks.enabled == [
        BenchmarkName.BUY_AND_HOLD,
        BenchmarkName.TWAP,
    ]


def test_legacy_benchmark_false_removes_from_enabled_list() -> None:
    config = ExperimentConfig.from_dict(
        {"benchmarks": {"enabled": ["buy_and_hold", "twap"], "twap": False}}
    )
    assert config.benchmarks.enabled == [BenchmarkName.BUY_AND_HOLD]


def test_misspelt_metrics_key_is_rejected() -> None:
    # `enable` instead of `enabled` used to load and keep every metric (#1019).
    with pytest.raises(ValueError, match=r"metrics\.enable\b"):
        ExperimentConfig.from_dict({"metrics": {"enable": ["sharpe_ratio"]}})


def test_non_cpu_device_is_rejected() -> None:
    # Nothing reads config.device, so cuda would be silently ignored (#1020).
    with pytest.raises(ValueError, match="device"):
        ExperimentConfig.from_dict({"device": "cuda"})
    assert ExperimentConfig.from_dict({"device": "cpu"}).device == "cpu"


def test_equity_plot_symbol_count_counts_symbols_not_day_files() -> None:
    # Per-day scenarios list one file per (symbol, day) (#1012).
    from trading_rl.config import EvaluationRunParams

    config = ExperimentConfig()
    config.data.data_paths = [
        "data/AAPL/AAPL_2024-01-02.parquet",
        "data/AAPL/AAPL_2024-01-03.parquet",
        "data/MSFT/MSFT_2024-01-02.parquet",
    ]
    assert EvaluationRunParams.from_config(config).n_total_symbols == 2


def test_empty_yaml_sections_use_defaults(tmp_path):
    from trading_rl.config import ExperimentConfig

    path = tmp_path / "c.yaml"
    path.write_text(
        "experiment_name: x\nbenchmarks:\ndata:\nenv:\ntraining:\nmetrics:\n"
    )
    config = ExperimentConfig.from_yaml(path)
    assert config.experiment_name == "x"
    assert config.benchmarks.enabled == ExperimentConfig().benchmarks.enabled
    assert ExperimentConfig.from_dict({"env": None}).env == ExperimentConfig().env


@pytest.mark.parametrize(
    "section",
    [
        {"training": {"td3": None}},
        {"training": {"ppo": None}},
        {"benchmarks": {"enabled": None}},
        {"metrics": {"enabled": None}},
    ],
)
def test_empty_nested_yaml_sections_keep_defaults(section):
    """#1127: `td3:` with no children must not replace the dataclass with None."""
    cfg = ExperimentConfig.from_dict(section)
    default = ExperimentConfig()
    assert cfg.training.td3 == default.training.td3
    assert cfg.training.ppo == default.training.ppo
    assert cfg.benchmarks.enabled == default.benchmarks.enabled
    assert cfg.metrics.enabled == default.metrics.enabled


def test_uppercase_env_mode_is_normalized() -> None:
    # 'HFT' passed validation but skipped every `mode == EnvMode.HFT` branch (#1429).
    from trading_rl.constants import EnvMode

    config = ExperimentConfig.from_dict({"env": {"mode": "HFT"}})
    assert config.env.mode == EnvMode.HFT


@pytest.mark.parametrize("value", [0.0, -5.0])
def test_non_positive_obs_clip_is_rejected(value: float) -> None:
    # obs_clip<=0 turned every observation into a constant (#1430).
    with pytest.raises(ValueError, match="obs_clip"):
        ExperimentConfig.from_dict({"env": {"obs_clip": value}})


def test_obs_clip_none_disables_clipping() -> None:
    assert ExperimentConfig.from_dict({"env": {"obs_clip": None}}).env.obs_clip is None


@pytest.mark.parametrize("value", [0, -1])
def test_td3_policy_delay_below_one_is_rejected(value: int) -> None:
    # policy_delay=0 loaded fine and crashed with ZeroDivisionError later (#1431).
    with pytest.raises(ValueError, match="policy_delay"):
        ExperimentConfig.from_dict({"training": {"td3": {"policy_delay": value}}})


@pytest.mark.parametrize(
    "env",
    [
        {"exec_latency_ticks": -3},
        {"exec_latency_us": -500.0},
        {"obs_latency_ticks": -1},
        {"obs_latency_us": -1.0},
        {"exec_latency_ticks": 2, "exec_latency_us": 1000.0},
        {"obs_latency_ticks": 2, "obs_latency_us": 500.0},
    ],
)
def test_invalid_latency_is_rejected_1503(env: dict) -> None:
    with pytest.raises(ValueError, match="latency"):
        ExperimentConfig.from_dict({"env": env})


@pytest.mark.parametrize(
    "env",
    [
        {"obs_latency_ticks": None},
        {"exec_latency_ticks": None},
        {"obs_latency_us": None},
        {"exec_latency_us": None},
    ],
)
def test_null_latency_is_rejected_1623(env: dict) -> None:
    # null ran at zero latency in memory but crashed the streaming env.
    with pytest.raises(ValueError, match="latency"):
        ExperimentConfig.from_dict({"env": env})


@pytest.mark.parametrize("value", [0, -2, None, 1.5, True])
def test_invalid_action_every_n_steps_is_rejected_1623(value: object) -> None:
    with pytest.raises(ValueError, match="action_every_n_steps"):
        ExperimentConfig.from_dict({"env": {"action_every_n_steps": value}})


def test_streaming_params_coerce_null_like_in_memory_path_1623() -> None:
    from types import SimpleNamespace

    from trading_rl.envs.builder import EnvBuildParams

    config = ExperimentConfig.from_dict({})
    config.env = SimpleNamespace(
        **{
            **vars(config.env),
            "obs_latency_ticks": None,
            "exec_latency_us": None,
            "action_every_n_steps": 0,
        }
    )
    streaming = EnvBuildParams.from_config(config).streaming
    assert streaming.obs_latency_ticks == 0
    assert streaming.exec_latency_us == 0.0
    assert streaming.action_every_n_steps == 1


@pytest.mark.parametrize("value", [0.0, -1.0])
@pytest.mark.parametrize("algorithm", ["PPO", "RECURRENT_PPO"])
def test_non_positive_vf_coef_is_rejected(algorithm: str, value: float) -> None:
    # vf_coef<=0 crashed with KeyError: loss_critic at the first update (#1515).
    with pytest.raises(ValueError, match="vf_coef"):
        ExperimentConfig.from_dict(
            {"training": {"algorithm": algorithm, "ppo": {"vf_coef": value}}}
        )


@pytest.mark.parametrize("key", ["noise_clip", "policy_noise"])
def test_negative_td3_noise_settings_are_rejected(key: str) -> None:
    # A negative noise_clip turned target smoothing into a constant offset (#1516).
    with pytest.raises(ValueError, match=key):
        ExperimentConfig.from_dict(
            {"training": {"algorithm": "TD3", "td3": {key: -0.3}}}
        )


@pytest.mark.parametrize("value", [1.5, -0.5, 99])
def test_gamma_outside_unit_interval_is_rejected(value: float) -> None:
    # gamma=99 (typo for 0.99) trained with a diverging bootstrap target (#1517).
    with pytest.raises(ValueError, match="gamma"):
        ExperimentConfig.from_dict({"training": {"gamma": value}})


@pytest.mark.parametrize("value", [0, -5])
def test_sample_size_below_one_is_rejected(value: int) -> None:
    # sample_size=0 crashed PPO and made TD3 losses NaN (#1518).
    with pytest.raises(ValueError, match="sample_size"):
        ExperimentConfig.from_dict({"training": {"sample_size": value}})


@pytest.mark.parametrize("algorithm", ["TD3", "DDPG", "SAC"])
@pytest.mark.parametrize("value", [0, -1])
def test_off_policy_optim_steps_below_one_is_rejected(
    algorithm: str, value: int
) -> None:
    # 0 ran zero gradient updates and evaluated the random actor (#1640).
    with pytest.raises(ValueError, match="optim_steps_per_batch"):
        ExperimentConfig.from_dict(
            {"training": {"algorithm": algorithm, "optim_steps_per_batch": value}}
        )


@pytest.mark.parametrize("value", [0.0, -0.1])
def test_non_positive_sac_initial_alpha_is_rejected(value: float) -> None:
    # initial_alpha<=0 crashed in math.log inside SACLoss (#1519).
    with pytest.raises(ValueError, match="initial_alpha"):
        ExperimentConfig.from_dict(
            {"training": {"algorithm": "SAC", "sac": {"initial_alpha": value}}}
        )


def test_tensorboard_dir_is_retired(tmp_path, monkeypatch) -> None:
    """#1952: no TensorBoard writer exists, so no ./runs directory is made."""
    from trading_rl.config import LoggingParams
    from trading_rl.pipeline.training import setup_logging

    # Effective configs saved before the removal carry the default.
    legacy = ExperimentConfig.from_dict(
        {"logging": {"tensorboard_dir": "runs", "log_dir": str(tmp_path / "logs")}}
    )
    with pytest.raises(ValueError, match=r"logging\.tensorboard_dir"):
        ExperimentConfig.from_dict({"logging": {"tensorboard_dir": "tb"}})

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRADING_RL_LOGGING_OWNED", "1")
    setup_logging(LoggingParams.from_config(legacy))

    assert not (tmp_path / "runs").exists()
