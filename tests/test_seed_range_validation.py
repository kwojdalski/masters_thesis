"""Out-of-range seeds are rejected before training (#1699)."""

from __future__ import annotations

import contextlib

import pytest

import trading_rl.train_trading_agent as tta
from trading_rl.config import ExperimentConfig, _validate_experiment_config


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_config_rejects_out_of_range_seed(seed: int) -> None:
    cfg = ExperimentConfig()
    cfg.seed = seed
    with pytest.raises(ValueError, match="seed must be between"):
        _validate_experiment_config(cfg, check_run_length=False)


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_config_accepts_boundary_seed(seed: int) -> None:
    cfg = ExperimentConfig()
    cfg.seed = seed
    _validate_experiment_config(cfg, check_run_length=False)


def test_sweep_rejects_seed_range_before_first_trial(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(tta, "setup_mlflow_experiment", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tta.mlflow, "start_run", lambda *args, **kwargs: contextlib.nullcontext()
    )
    trials: list[int] = []
    monkeypatch.setattr(
        tta,
        "run_single_experiment",
        lambda **kw: trials.append(kw["custom_config"].seed) or {},
    )
    config = ExperimentConfig()
    config.logging.log_dir = str(tmp_path)
    with pytest.raises(ValueError, match="base_seed"):
        tta.run_multiple_experiments(
            n_trials=3,
            base_seed=2**32 - 2,
            custom_config=config,
            show_progress=False,
        )
    assert trials == []
