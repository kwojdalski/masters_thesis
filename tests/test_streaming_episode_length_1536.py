"""Regression tests for #1536: streaming episode length below 2 is rejected."""

import pandas as pd
import pytest

from trading_rl.config import ExperimentConfig, _validate_experiment_config
from trading_rl.data_loading import save_symbol_memmap
from trading_rl.envs.streaming_env import StreamingTradingEnv


@pytest.mark.parametrize("length", [-3, 0, 1])
def test_env_rejects_short_episode_length(tmp_path, length):
    df = pd.DataFrame(
        {"close": range(1, 51)},
        index=pd.date_range("2024-01-01", periods=50, freq="s"),
        dtype="float32",
    )
    mp = save_symbol_memmap(df, tmp_path, "0")
    with pytest.raises(ValueError, match="episode_length must be >= 2"):
        StreamingTradingEnv(memmap_paths=[mp], episode_length=length)


@pytest.mark.parametrize("length", [-3, 0, 1])
def test_config_rejects_short_episode_length(length):
    cfg = ExperimentConfig()
    cfg.env.streaming_episode_length = length
    with pytest.raises(ValueError, match="streaming_episode_length must be >= 2"):
        _validate_experiment_config(cfg, check_run_length=False)
