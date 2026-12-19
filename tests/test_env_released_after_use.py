"""A finished environment must not stay in memory with its trade history."""

from __future__ import annotations

import subprocess
import sys

# A new process: only the first environment of a process was kept.
_SCRIPT = """
import gc
import numpy as np
import pandas as pd
from trading_rl.config import ExperimentConfig
from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder, EnvBuildParams
from trading_rl.envs.tradingenvxy_wrapper import FastTradingEnv

cfg = ExperimentConfig()
cfg.env.backend = "tradingenv"
cfg.env.price_column = "close"
cfg.env.feature_columns = ["feature_a"]
price = 100 + np.sin(np.arange(30))
df = pd.DataFrame(
    {c: price for c in ("open", "high", "low", "close")}
    | {"volume": 1.0, "feature_a": price},
    index=pd.date_range("2026-01-05 15:00", periods=30, freq="min"),
)
env = AlgorithmicEnvironmentBuilder().create(
    df, EnvBuildParams.from_config(cfg), use_memmap=False
)
env.rollout(5)
count = lambda: sum(isinstance(o, FastTradingEnv) for o in gc.get_objects())
assert count() == 1
del env
gc.collect()
assert count() == 0, "the environment is still referenced"
"""


def test_first_environment_is_released() -> None:
    result = subprocess.run(  # noqa: S603 -- fixed interpreter and script
        [sys.executable, "-c", _SCRIPT], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr[-2000:]
