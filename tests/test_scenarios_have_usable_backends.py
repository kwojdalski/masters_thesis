"""Every shipped scenario must pair its algorithm with a backend that accepts it."""

from __future__ import annotations

from pathlib import Path

import pytest

from trading_rl.config import ExperimentConfig
from trading_rl.envs.builder import AlgorithmicEnvironmentBuilder, EnvBuildParams

_SCENARIOS = Path(__file__).resolve().parents[1] / "src" / "configs" / "scenarios"
_FILES = sorted([*_SCENARIOS.rglob("train.yaml"), _SCENARIOS / "default.yaml"])


@pytest.mark.parametrize("path", _FILES, ids=lambda p: str(p.relative_to(_SCENARIOS)))
def test_backend_accepts_the_algorithm(path: Path) -> None:
    config = ExperimentConfig.from_yaml(path)

    AlgorithmicEnvironmentBuilder()._resolve_backend(EnvBuildParams.from_config(config))
