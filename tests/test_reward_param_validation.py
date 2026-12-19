"""Reward parameter validation (#1470, #1471)."""

from __future__ import annotations

import pytest

from trading_rl.config import ExperimentConfig, _validate_experiment_config
from trading_rl.rewards.differential_sharpe import DifferentialSharpeRatio
from trading_rl.rewards.dsr_wrapper import DifferentialSharpeRatioAnyTrading


@pytest.mark.parametrize("eta", [0.0, -0.1, 1.5])
def test_anytrading_dsr_rejects_invalid_eta_1471(eta):
    with pytest.raises(ValueError, match="eta must be in"):
        DifferentialSharpeRatioAnyTrading(eta=eta)


def test_anytrading_dsr_rejects_non_positive_epsilon_1471():
    with pytest.raises(ValueError, match="epsilon"):
        DifferentialSharpeRatioAnyTrading(epsilon=0.0)


def test_dsr_rejects_eta_one_1537():
    # eta == 1 keeps no EMA memory: variance is always 0 and the reward is
    # just minus the sign of the previous return.
    with pytest.raises(ValueError, match="eta must be in"):
        DifferentialSharpeRatioAnyTrading(eta=1.0)
    with pytest.raises(ValueError, match="eta must be in"):
        DifferentialSharpeRatio(eta=1.0)


def test_config_rejects_dsr_eta_one_1537():
    cfg = ExperimentConfig()
    cfg.env.reward_type = "differential_sharpe"
    cfg.env.reward_eta = 1.0
    with pytest.raises(ValueError, match="reward_eta"):
        _validate_experiment_config(cfg, check_run_length=False)


def test_config_rejects_dsr_eta_above_one_1471():
    cfg = ExperimentConfig()
    cfg.env.reward_type = "differential_sharpe"
    cfg.env.reward_eta = 1.5
    with pytest.raises(ValueError, match="reward_eta"):
        _validate_experiment_config(cfg, check_run_length=False)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan")])
def test_config_rejects_non_positive_reward_scale_1470(scale):
    # inf and NaN passed the old ``<= 0`` check and made every reward NaN (#1869).
    cfg = ExperimentConfig()
    cfg.env.reward_scale = scale
    with pytest.raises(ValueError, match="reward_scale"):
        _validate_experiment_config(cfg, check_run_length=False)


def test_default_config_passes_validation():
    _validate_experiment_config(ExperimentConfig(), check_run_length=False)
