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


def test_sine_rejects_parameters_that_drive_the_price_negative(
    tmp_path: Path,
) -> None:
    """Issue #1700: the trough used to be folded into a peak by ``.abs()``."""
    gen = PriceDataGenerator(output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="to or below zero"):
        gen.generate_sine_wave_pattern(
            output_file="s.parquet",
            base_price=1000.0,
            amplitude=5000.0,
            volatility=1e-5,
            seed=1,
        )
    assert not (tmp_path / "s.parquet").exists()


@pytest.mark.parametrize(
    "method", ["generate_upward_drift_pattern", "generate_random_walk_pattern"]
)
def test_wide_spread_lows_below_zero_are_rejected(tmp_path: Path, method: str) -> None:
    """Issue #1700: a spread scale >= 1 pushes the low below zero."""
    gen = PriceDataGenerator(output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="to or below zero"):
        getattr(gen, method)(output_file="d.parquet", volatility=0.2, seed=0)


def test_valid_sine_keeps_bars_consistent(tmp_path: Path) -> None:
    """Issue #1700."""
    gen = PriceDataGenerator(output_dir=str(tmp_path))
    df = gen.generate_sine_wave_pattern(
        output_file="s.parquet", base_price=50000.0, amplitude=5000.0, seed=1
    )
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()


def test_sampling_path_rejects_pattern_options() -> None:
    """Issue #1701: without a pattern every pattern option is dropped."""
    import typer

    from cli.commands.data_generator_command import (
        DataGeneratorCommand,
        SineWaveParams,
        UpwardDriftParams,
    )

    reject = DataGeneratorCommand._reject_unused_pattern_options
    with pytest.raises(typer.BadParameter, match="--amplitude, --drift-rate"):
        reject(
            SineWaveParams(amplitude=5000.0), UpwardDriftParams(drift_rate=0.5), None
        )
    reject(SineWaveParams(), UpwardDriftParams(), None)


@pytest.mark.parametrize(
    "extra",
    [{"source_file": "x.parquet"}, {"sample_size": 0}],
    ids=["input", "sample_size_zero"],
)
def test_kind_rejects_sampling_only_options(tmp_path: Path, extra: dict) -> None:
    """Issue #1709: --input was ignored when generating a pattern."""
    import io

    import typer
    from rich.console import Console

    from cli.commands.data_generator_command import (
        DataGenerationParams,
        DataGeneratorCommand,
        SineWaveParams,
        UpwardDriftParams,
    )

    out = tmp_path / "out.parquet"
    console = Console(file=io.StringIO())
    with pytest.raises(typer.Exit):
        DataGeneratorCommand(console).execute(
            DataGenerationParams(output_file=str(out), **extra),
            SineWaveParams(),
            UpwardDriftParams(enabled=True),
        )
    assert not out.exists()
    assert "--input" in console.file.getvalue()


@pytest.mark.parametrize(
    ("end_date", "rows", "last_hour"),
    [
        ("2024-01-05", 120, 23),
        ("20240105", 120, 23),
        ("2024-1-5", 120, 23),
        ("2024-01-05T12:00:00Z", 109, 12),
        ("2024-01-05T00", 97, 0),
    ],
)
def test_end_date_spelling_keeps_the_whole_day(
    tmp_path: Path, end_date: str, rows: int, last_hour: int
) -> None:
    """Issue #1708: only a 10-character bare date kept the whole end day."""
    index = pd.date_range("2024-01-01", periods=240, freq="h", tz="UTC")
    pd.DataFrame({"close": range(1, 241)}, index=index).to_parquet(
        tmp_path / "x.parquet"
    )
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))
    df = gen.generate_synthetic_sample("x.parquet", "o.parquet", end_date=end_date)
    assert len(df) == rows
    assert df.index[-1].hour == last_hour


def test_numeric_string_log_level_maps_to_its_number() -> None:
    """Issue #1707: "5" from an env var fell back to INFO."""
    from data_generator._types import _log_level_name

    assert _log_level_name("5") == "TRACE"
    assert _log_level_name(" 30 ") == "WARNING"


def test_generator_level_leaves_owned_sinks_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1707: the generator replaced the MCP server's sinks."""
    calls: list[str] = []
    monkeypatch.setattr(
        "data_generator._generator.setup_logging",
        lambda *, level: calls.append(level),
    )
    monkeypatch.setenv("DATA_GENERATOR_LOG_LEVEL", "5")
    monkeypatch.setenv("TRADING_RL_LOGGING_OWNED", "1")
    PriceDataGenerator(output_dir=str(tmp_path))
    assert calls == []

    monkeypatch.delenv("TRADING_RL_LOGGING_OWNED")
    PriceDataGenerator(output_dir=str(tmp_path))
    assert calls == ["TRACE"]
