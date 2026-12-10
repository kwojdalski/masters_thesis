"""StrategyEvaluator carries the latency settings it shifts benchmarks by (#1243)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_rl.config import EvaluationRunParams, ExperimentConfig
from trading_rl.envs.latency import latency_price_frame
from trading_rl.evaluation.evaluator import StrategyEvaluatorConfig


def _prices(n: int = 30) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="s")
    return pd.DataFrame({"close": 100.0 + np.arange(n, dtype=float)}, index=idx)


def _latency_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.env.exec_latency_ticks = 2
    config.env.obs_latency_ticks = 1
    return config


def test_from_experiment_config_keeps_latency_so_benchmarks_shift() -> None:
    env = StrategyEvaluatorConfig.from_experiment_config(_latency_config()).env
    shifted = latency_price_frame(_prices(), env)
    assert len(shifted) == 27
    assert shifted["close"].iloc[0] == 103.0


def test_evaluation_run_params_keep_latency() -> None:
    params = EvaluationRunParams.from_config(_latency_config())
    assert (params.obs_latency_ticks, params.exec_latency_ticks) == (1, 2)
