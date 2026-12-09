"""ExperimentConfig.from_dict must not silently drop benchmark/metrics settings."""

from __future__ import annotations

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
