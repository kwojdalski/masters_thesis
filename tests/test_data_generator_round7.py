"""Data generator fixes from the 2026-12-14 bug hunt (DG2)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from data_generator import PriceDataGenerator
from data_generator._config import dispatch_from_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "src" / "configs" / "data"


def _generator_configs() -> list[Path]:
    return sorted(
        p
        for p in CONFIG_DIR.glob("*.yaml")
        if "data_generator" in (yaml.safe_load(p.read_text()) or {})
    )


@pytest.mark.parametrize("path", _generator_configs(), ids=lambda p: p.stem)
def test_shipped_generator_configs_pin_a_seed(path: Path) -> None:
    """Issue #1706: an unseeded config regenerates different data each run."""
    cfg = yaml.safe_load(path.read_text())["data_generator"]
    assert isinstance(cfg.get("seed"), int)


@pytest.mark.parametrize(
    "name", ["white_noise", "mean_reversion", "sine_wave_standard"]
)
def test_shipped_generator_config_is_reproducible(tmp_path: Path, name: str) -> None:
    """Issue #1706."""
    gen = PriceDataGenerator(output_dir=str(tmp_path))
    cfg = str(CONFIG_DIR / f"{name}.yaml")
    first = dispatch_from_config(gen, cfg, "a.parquet")
    second = dispatch_from_config(gen, cfg, "b.parquet")
    pd.testing.assert_frame_equal(first, second)
