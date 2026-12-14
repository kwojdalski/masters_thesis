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
