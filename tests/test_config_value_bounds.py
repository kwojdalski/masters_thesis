"""Config-load bounds for fields that consumers misread when out of range."""

from __future__ import annotations

import pytest

from trading_rl.config import ExperimentConfig


def test_negative_warmup_rows_is_rejected_1666() -> None:
    with pytest.raises(ValueError, match="warmup_rows"):
        ExperimentConfig.from_dict({"data": {"warmup_rows": -300}})


@pytest.mark.parametrize("value", [0, 300, None])
def test_valid_warmup_rows_loads_1666(value: int | None) -> None:
    cfg = ExperimentConfig.from_dict({"data": {"warmup_rows": value}})
    assert cfg.data.warmup_rows == value


@pytest.mark.parametrize("value", ["gym_trading_env.continous", None, "bogus"])
def test_unknown_env_backend_is_rejected_1669(value: str | None) -> None:
    with pytest.raises(ValueError, match="backend="):
        ExperimentConfig.from_dict({"env": {"backend": value}})


def test_known_env_backend_loads_1669() -> None:
    cfg = ExperimentConfig.from_dict({"env": {"backend": "tradingenv"}})
    assert cfg.env.backend == "tradingenv"


@pytest.mark.parametrize("value", [0, -5])
def test_non_positive_max_train_seconds_is_rejected_1672(value: int) -> None:
    with pytest.raises(ValueError, match="max_train_seconds="):
        ExperimentConfig.from_dict({"training": {"max_train_seconds": value}})


@pytest.mark.parametrize("value", [0, -5])
def test_non_positive_max_total_seconds_is_rejected_1672(value: int) -> None:
    with pytest.raises(ValueError, match="max_total_seconds="):
        ExperimentConfig.from_dict({"max_total_seconds": value})


def test_positive_or_null_time_budgets_load_1672() -> None:
    cfg = ExperimentConfig.from_dict(
        {"training": {"max_train_seconds": 60}, "max_total_seconds": None}
    )
    assert cfg.training.max_train_seconds == 60
    assert cfg.max_total_seconds is None


def _dense(**temp_eval: object) -> dict:
    return {
        "training": {
            "temp_eval": {"interval": 1000, "dense_enabled": True, **temp_eval}
        }
    }


def test_zero_dense_window_is_rejected_1667() -> None:
    with pytest.raises(ValueError, match="dense_window="):
        ExperimentConfig.from_dict(_dense(dense_window=0, dense_min_evals=4))


@pytest.mark.parametrize("value", [0, -100])
def test_non_positive_dense_interval_is_rejected_1667(value: int) -> None:
    with pytest.raises(ValueError, match="dense_interval="):
        ExperimentConfig.from_dict(_dense(dense_interval=value))


def test_valid_dense_settings_load_1667() -> None:
    cfg = ExperimentConfig.from_dict(_dense(dense_window=3, dense_interval=500))
    assert cfg.training.temp_eval.dense_interval == 500


@pytest.mark.parametrize("value", [0, -3])
def test_non_positive_random_trials_is_rejected_1670(value: int) -> None:
    with pytest.raises(ValueError, match="n_random_trials="):
        ExperimentConfig.from_dict({"benchmarks": {"n_random_trials": value}})


def test_zero_random_trials_allowed_without_random_baseline_1670() -> None:
    cfg = ExperimentConfig.from_dict(
        {"benchmarks": {"enabled": ["buy_and_hold"], "n_random_trials": 0}}
    )
    assert not cfg.benchmarks.is_random


@pytest.mark.parametrize("value", ["huber", "huber2"])
def test_unknown_loss_function_is_rejected_1673(value: str) -> None:
    with pytest.raises(ValueError, match="smooth_l1 for Huber"):
        ExperimentConfig.from_dict({"training": {"loss_function": value}})


@pytest.mark.parametrize("value", ["l1", "l2", "smooth_l1"])
def test_known_loss_function_loads_1673(value: str) -> None:
    cfg = ExperimentConfig.from_dict({"training": {"loss_function": value}})
    assert cfg.training.loss_function == value


@pytest.mark.parametrize("value", [0, -10])
def test_non_positive_explainability_steps_is_rejected_1674(value: int) -> None:
    with pytest.raises(ValueError, match="n_steps="):
        ExperimentConfig.from_dict(
            {"explainability": {"enabled": True, "n_steps": value}}
        )


def test_explainability_steps_ignored_when_disabled_1674() -> None:
    cfg = ExperimentConfig.from_dict(
        {"explainability": {"enabled": False, "n_steps": 0}}
    )
    assert cfg.explainability.n_steps == 0


@pytest.mark.parametrize(
    "key",
    [
        "es_stale_policy_min_ratio",
        "es_stale_policy_window",
        "es_saturation_max_rate",
        "es_saturation_window",
    ],
)
def test_null_early_stop_setting_is_rejected_1746(key: str) -> None:
    with pytest.raises(ValueError, match=f"training.{key} must not be null"):
        ExperimentConfig.from_dict({"training": {key: None}})


@pytest.mark.parametrize("value", [0, -1])
def test_non_positive_gru_num_layers_is_rejected_1747(value: int) -> None:
    with pytest.raises(ValueError, match="gru_num_layers must be"):
        ExperimentConfig.from_dict(
            {
                "training": {"algorithm": "RECURRENT_PPO"},
                "network": {"gru_num_layers": value},
            }
        )


def test_gru_num_layers_ignored_for_other_algorithms_1747() -> None:
    cfg = ExperimentConfig.from_dict(
        {"training": {"algorithm": "PPO"}, "network": {"gru_num_layers": 0}}
    )
    assert cfg.network.gru_num_layers == 0


def test_integral_floats_in_int_fields_become_ints_1809() -> None:
    cfg = ExperimentConfig.from_dict(
        {
            "seed": 42.0,
            "data": {"train_size": 2000.0, "warmup_rows": 3e2},
            "training": {"frames_per_batch": 2e2, "sample_size": 64.0},
            "network": {"actor_hidden_dims": [64.0, 32]},
            "evaluation": {"eval_steps": 1e4},
        }
    )
    values = [
        cfg.seed,
        cfg.data.train_size,
        cfg.data.warmup_rows,
        cfg.training.frames_per_batch,
        cfg.training.sample_size,
        *cfg.network.actor_hidden_dims,
        cfg.evaluation.eval_steps,
    ]
    assert values == [42, 2000, 300, 200, 64, 64, 32, 10000]
    assert all(type(v) is int for v in values)
    # Float-typed fields keep their float values.
    assert isinstance(cfg.training.actor_lr, float)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("evaluation", "eval_steps", 200.5),
        ("training", "optim_steps_per_batch", 5.5),
        ("data", "validation_size", 500.25),
    ],
)
def test_non_integral_float_in_int_field_is_rejected_1809(
    section: str, key: str, value: float
) -> None:
    with pytest.raises(ValueError, match=rf"{section}\.{key} must be an integer"):
        ExperimentConfig.from_dict({section: {key: value}})


def test_non_integral_float_in_int_list_is_rejected_1809() -> None:
    with pytest.raises(
        ValueError, match=r"network\.value_hidden_dims must be an integer"
    ):
        ExperimentConfig.from_dict({"network": {"value_hidden_dims": [64.5, 32]}})


@pytest.mark.parametrize(
    ("overrides", "key"),
    [
        ({"training": {"max_grad_norm": None}}, "training.max_grad_norm="),
        ({"training": {"max_grad_norm": -1.0}}, "training.max_grad_norm="),
        ({"training": {"log_interval": None}}, "training.log_interval="),
        ({"training": {"log_interval": 0}}, "training.log_interval="),
        ({"training": {"eval_interval": None}}, "training.eval_interval="),
        ({"training": {"eval_interval": -1}}, "training.eval_interval="),
        (
            {"training": {"algorithm": "TD3", "td3": {"exploration_noise_std": None}}},
            "training.td3.exploration_noise_std=",
        ),
        # DDPG reads the TD3 noise block too (#1944).
        (
            {"training": {"algorithm": "DDPG", "td3": {"exploration_noise_std": None}}},
            "training.td3.exploration_noise_std=",
        ),
        (
            {"training": {"algorithm": "DDPG", "td3": {"exploration_noise_std": -0.1}}},
            "training.td3.exploration_noise_std=",
        ),
        ({"profiling": {"level": None}}, "profiling.level="),
        ({"profiling": {"level": 3}}, "profiling.level="),
        ({"logging": {"log_level": None}}, "logging.log_level="),
        ({"logging": {"log_level": "verbose"}}, "logging.log_level="),
    ],
)
def test_null_or_invalid_runtime_setting_is_rejected_1808(
    overrides: dict, key: str
) -> None:
    with pytest.raises(ValueError, match=key):
        ExperimentConfig.from_dict(overrides)


def test_disabling_values_still_load_1808() -> None:
    cfg = ExperimentConfig.from_dict(
        {
            "training": {"max_grad_norm": 0, "eval_interval": 0},
            "profiling": {"level": 0},
            "logging": {"log_level": "debug"},
        }
    )
    assert cfg.training.max_grad_norm == 0
    assert cfg.training.eval_interval == 0
    assert cfg.profiling.level == 0


@pytest.mark.parametrize("value", [-1, 2**32])
def test_out_of_range_statistical_testing_seed_is_rejected_1811(value: int) -> None:
    with pytest.raises(ValueError, match=r"statistical_testing\.random_seed="):
        ExperimentConfig.from_dict({"statistical_testing": {"random_seed": value}})


@pytest.mark.parametrize("value", [0, 42, None])
def test_valid_statistical_testing_seed_loads_1811(value: int | None) -> None:
    cfg = ExperimentConfig.from_dict({"statistical_testing": {"random_seed": value}})
    assert cfg.statistical_testing.random_seed == value


@pytest.mark.parametrize("value", [0, -5, None])
def test_non_positive_allocation_ma_window_is_rejected_1812(value: int | None) -> None:
    with pytest.raises(ValueError, match=r"training\.allocation_ma_window="):
        ExperimentConfig.from_dict({"training": {"allocation_ma_window": value}})


def test_allocation_ma_window_ignored_when_line_hidden_1812() -> None:
    cfg = ExperimentConfig.from_dict(
        {"training": {"show_allocation_ma": False, "allocation_ma_window": 0}}
    )
    assert cfg.training.allocation_ma_window == 0


def test_duplicate_temp_eval_splits_are_rejected_1922() -> None:
    cfg = {"training": {"temp_eval": {"interval": 1000, "splits": ["val", "val"]}}}
    with pytest.raises(ValueError, match=r"duplicate value\(s\) \['val'\]"):
        ExperimentConfig.from_dict(cfg)


def test_distinct_temp_eval_splits_load_1922() -> None:
    cfg = ExperimentConfig.from_dict(
        {"training": {"temp_eval": {"interval": 1000, "splits": ["val", "test"]}}}
    )
    assert [str(s) for s in cfg.training.temp_eval.splits] == ["val", "test"]


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -0.5, "0.05"])
def test_invalid_dense_improvement_threshold_is_rejected_1923(value: object) -> None:
    with pytest.raises(ValueError, match="dense_improvement_threshold="):
        ExperimentConfig.from_dict(_dense(dense_improvement_threshold=value))


@pytest.mark.parametrize("value", [0, 0.0, 0.05])
def test_valid_dense_improvement_threshold_loads_1923(value: float) -> None:
    cfg = ExperimentConfig.from_dict(_dense(dense_improvement_threshold=value))
    assert cfg.training.temp_eval.dense_improvement_threshold == value


@pytest.mark.parametrize("value", ["None", "Auto", "foo", "-1.0", float("nan")])
def test_invalid_sac_target_entropy_is_rejected_1945(value: object) -> None:
    with pytest.raises(ValueError, match=r"training\.sac\.target_entropy="):
        ExperimentConfig.from_dict(
            {"training": {"algorithm": "SAC", "sac": {"target_entropy": value}}}
        )


@pytest.mark.parametrize("value", [None, "auto", -1.0, -2])
def test_valid_sac_target_entropy_loads_1945(value: object) -> None:
    cfg = ExperimentConfig.from_dict(
        {"training": {"algorithm": "SAC", "sac": {"target_entropy": value}}}
    )
    assert cfg.training.sac.target_entropy == value


def test_duplicate_env_feature_columns_are_rejected_1955() -> None:
    with pytest.raises(ValueError, match=r"duplicates: \['feature_a'\]"):
        ExperimentConfig.from_dict(
            {"env": {"feature_columns": ["feature_a", "feature_b", "feature_a"]}}
        )


def test_distinct_env_feature_columns_load_1955() -> None:
    cfg = ExperimentConfig.from_dict(
        {"env": {"feature_columns": ["feature_a", "feature_b"]}}
    )
    assert cfg.env.feature_columns == ["feature_a", "feature_b"]
