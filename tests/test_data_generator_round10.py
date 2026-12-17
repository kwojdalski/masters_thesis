"""Data generator fixes from the 2026-12-17 bug hunt."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_generator import PriceDataGenerator
from data_generator._io import require_positive_prices


def _ohlc(close: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close})


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_require_positive_prices_rejects_non_finite(bad: float) -> None:
    """Issue #1920: NaN and inf passed the ``<= 0`` check."""
    with pytest.raises(ValueError, match="inf/NaN"):
        require_positive_prices(_ohlc([1.0, bad, 2.0]), context="test")


@pytest.mark.parametrize("legacy_ohlc", [False, True])
def test_overflowing_upward_drift_is_rejected(
    tmp_path: Path, legacy_ohlc: bool
) -> None:
    """Issue #1920: exp(drift * steps) overflowed into an all-NaN open column."""
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="inf/NaN"):
            gen.generate_upward_drift_pattern(
                output_file="inf.parquet",
                n_samples=50000,
                drift_rate=0.015,
                seed=1,
                legacy_ohlc=legacy_ohlc,
            )

    assert not (tmp_path / "inf.parquet").exists()


def _run_cli(scenario: str | None = None, *, sine: bool = False, **params) -> None:
    import io

    from rich.console import Console

    from cli.commands.data_generator_command import (
        DataGenerationParams,
        DataGeneratorCommand,
        SineWaveParams,
        UpwardDriftParams,
    )

    DataGeneratorCommand(Console(file=io.StringIO())).execute(
        DataGenerationParams(scenario=scenario, **params),
        SineWaveParams(enabled=sine),
        UpwardDriftParams(),
    )


def _write_training_scenario(tmp_path: Path) -> Path:
    gen_cfg = tmp_path / "gen.yaml"
    gen_cfg.write_text(
        "data_generator:\n  pattern_type: sine_wave\n  n_periods: 4\n"
        "  samples_per_period: 25\n  amplitude: 800.0\n  seed: 7\n"
    )
    scenario = tmp_path / "train.yaml"
    scenario.write_text(
        f"data:\n  data_path: {tmp_path / 'data' / 'scen.parquet'}\n"
        f"  data_config: {gen_cfg}\n  train_size: 90\n"
    )
    return scenario


@pytest.mark.parametrize("sine", [False, True])
def test_scenario_data_config_drives_generation(tmp_path: Path, sine: bool) -> None:
    """Issue #1915: data.data_config was ignored for CLI defaults (3x120 rows)."""
    scenario = _write_training_scenario(tmp_path)

    _run_cli(str(scenario), sine=sine)

    df = pd.read_parquet(tmp_path / "data" / "scen.parquet")
    assert len(df) == 100
    assert df["close"].max() - df["close"].min() > 1000


def test_shipped_scenario_resolves_its_data_config() -> None:
    import io

    from rich.console import Console

    from cli.commands.data_generator_command import DataGeneratorCommand

    defaults = DataGeneratorCommand(
        Console(file=io.StringIO())
    )._load_scenario_defaults("sine_wave/td3_no_trend")

    assert defaults.pattern_type == "sine_wave"
    assert defaults.pattern["amplitude"] == 8000.0
    assert defaults.path.name == "sine_wave_standard.yaml"
    assert defaults.data["data_path"].endswith("sine_wave_ppo_no_trend.parquet")


def test_kind_with_generatorless_scenario_is_rejected(tmp_path: Path) -> None:
    import typer

    scenario = tmp_path / "train.yaml"
    scenario.write_text(f"data:\n  data_path: {tmp_path / 'real.parquet'}\n")

    with pytest.raises(typer.Exit):
        _run_cli(str(scenario), sine=True)

    assert not (tmp_path / "real.parquet").exists()


def test_cli_and_generate_from_config_share_sine_defaults(tmp_path: Path) -> None:
    """Issue #1916: CLI fell back to 3x120 / amplitude 5000, the dispatcher to
    5x100 / amplitude 30, for the same config."""
    cfg = tmp_path / "min_sine.yaml"
    cfg.write_text("data_generator:\n  pattern_type: sine_wave\n  seed: 1\n")
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    via_dispatch = gen.generate_from_config(str(cfg), output_file="a.parquet")
    _run_cli(str(cfg), output_file=str(tmp_path / "b.parquet"))
    via_cli = pd.read_parquet(tmp_path / "b.parquet")

    assert len(via_dispatch) == 500
    pd.testing.assert_frame_equal(via_dispatch, via_cli, check_freq=False)


def test_cli_accepts_n_samples_matching_shared_sine_default(tmp_path: Path) -> None:
    cfg = tmp_path / "n500.yaml"
    cfg.write_text("data_generator:\n  pattern_type: sine_wave\n  n_samples: 500\n")

    _run_cli(str(cfg), output_file=str(tmp_path / "out.parquet"))

    assert len(pd.read_parquet(tmp_path / "out.parquet")) == 500


def test_default_output_name_follows_the_config(tmp_path: Path) -> None:
    """Issue #1917: every sine_wave config wrote sine_wave_pattern.parquet."""
    out = tmp_path / "out"
    for name, periods in [("small", 2), ("large", 4)]:
        (tmp_path / f"{name}.yaml").write_text(
            "data_generator:\n  pattern_type: sine_wave\n"
            f"  n_periods: {periods}\n  samples_per_period: 10\n  seed: 1\n"
        )
        _run_cli(str(tmp_path / f"{name}.yaml"), output_dir=str(out))
    mr = tmp_path / "mr.yaml"
    mr.write_text("data_generator:\n  pattern_type: mean_reversion\n  n_samples: 30\n")
    PriceDataGenerator(str(tmp_path), str(out)).generate_from_config(str(mr))

    assert len(pd.read_parquet(out / "small.parquet")) == 20
    assert len(pd.read_parquet(out / "large.parquet")) == 40
    assert len(pd.read_parquet(out / "mr.parquet")) == 30


def test_lob_generator_rejects_non_positive_prices(tmp_path: Path) -> None:
    """Issue #1913: amplitude > base_price wrote bids down to -2.97."""
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    with pytest.raises(ValueError, match="to or below zero"):
        gen.generate_hft_sine_wave_lob(
            "lob_neg.parquet", n_events=2000, base_price=3.0, amplitude=5.0
        )

    assert not (tmp_path / "lob_neg.parquet").exists()


@pytest.mark.parametrize(
    ("spread", "noise", "spacing"),
    [(0.01, 0.01, 0.10), (0.01, 0.001, 0.10), (0.02, 0.01, 0.01), (0.12, 0.001, 0.10)],
)
def test_lob_generator_book_is_never_crossed(
    tmp_path: Path, spread: float, noise: float, spacing: float
) -> None:
    """Issue #1914: independent bid/ask noise crossed 37% of one-tick books."""
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))
    df = gen.generate_hft_sine_wave_lob(
        "lob.parquet",
        n_events=5000,
        base_price=50.0,
        spread=spread,
        price_noise_std=noise,
        level_spacing=spacing,
    )
    bids = df[[f"bid_px_{lvl:02d}" for lvl in range(10)]].to_numpy()
    asks = df[[f"ask_px_{lvl:02d}" for lvl in range(10)]].to_numpy()
    tick = 0.01

    assert (asks[:, 0] - bids[:, 0] >= tick - 1e-9).all()
    assert (np.diff(bids, axis=1) <= -tick + 1e-9).all()
    assert (np.diff(asks, axis=1) >= tick - 1e-9).all()


def test_lob_generator_rejects_sub_tick_spread(tmp_path: Path) -> None:
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    with pytest.raises(ValueError, match="below tick_size"):
        gen.generate_hft_sine_wave_lob("lob.parquet", n_events=100, spread=0.005)


@pytest.mark.parametrize(
    "pattern", ["random_walk", "upward_drift", "mean_reversion", "trending"]
)
@pytest.mark.parametrize("via_cli", [False, True])
def test_config_freq_is_honored_for_every_pattern(
    tmp_path: Path, pattern: str, via_cli: bool
) -> None:
    """Issue #1918: freq was read only for sine_wave; others stamped hourly."""
    cfg = tmp_path / f"{pattern}.yaml"
    cfg.write_text(
        f"data_generator:\n  pattern_type: {pattern}\n  n_samples: 200\n"
        "  freq: min\n  seed: 3\n"
    )
    if via_cli:
        _run_cli(str(cfg), output_file=str(tmp_path / "out.parquet"))
        df = pd.read_parquet(tmp_path / "out.parquet")
    else:
        df = PriceDataGenerator(str(tmp_path), str(tmp_path)).generate_from_config(
            str(cfg)
        )

    assert df.index[1] - df.index[0] == pd.Timedelta("1min")


def test_output_file_sub_path_is_joined_onto_output_dir(tmp_path: Path) -> None:
    """Issue #1919: output_dir "a" + output_file "b/c.parquet" wrote a/c.parquet."""
    import io

    from rich.console import Console

    from cli.commands.data_generator_command import (
        DataGenerationParams,
        DataGeneratorCommand,
        SineWaveParams,
        UpwardDriftParams,
    )

    out_dir = tmp_path / "a"
    DataGeneratorCommand(Console(file=io.StringIO())).execute(
        DataGenerationParams(output_dir=str(out_dir), output_file="b/c.parquet"),
        SineWaveParams(enabled=True, n_periods=2, samples_per_period=10),
        UpwardDriftParams(),
    )

    assert (out_dir / "b" / "c.parquet").exists()
    assert not (out_dir / "c.parquet").exists()


@pytest.mark.parametrize("size", [0, -1])
def test_sample_size_below_one_is_rejected(tmp_path: Path, size: int) -> None:
    """Issue #1921: --sample-size 0 wrote an empty parquet and exited 0."""
    index = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
    pd.DataFrame({"close": range(10)}, index=index).to_parquet(tmp_path / "in.parquet")
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    with pytest.raises(ValueError, match="at least 1"):
        gen.generate_synthetic_sample("in.parquet", "out.parquet", sample_size=size)

    assert not (tmp_path / "out.parquet").exists()


def test_cli_sample_size_option_has_a_minimum(tmp_path: Path) -> None:
    import subprocess
    import sys

    cli = Path(__file__).resolve().parents[1] / "src" / "cli.py"
    result = subprocess.run(  # noqa: S603 -- sys.executable + fixed args
        [
            sys.executable,
            str(cli),
            "data",
            "generate",
            "--input",
            "x.parquet",
            "--sample-size",
            "0",
            "-o",
            str(tmp_path / "out.parquet"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2, result.stderr
    assert not (tmp_path / "out.parquet").exists()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"pullback_floor": 2.0}, "pullback_floor"),
        ({"pullback_floor": 0.0}, "pullback_floor"),
        ({"n_samples": 0}, "n_samples"),
    ],
)
def test_upward_drift_rejects_out_of_range_sizes_and_floor(
    tmp_path: Path, kwargs: dict, match: str
) -> None:
    """Issue #1934: a floor above 1 turned the series into a 2x-peak ramp."""
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    with pytest.raises(ValueError, match=match):
        gen.generate_upward_drift_pattern(output_file="bad.parquet", **kwargs)
    assert not (tmp_path / "bad.parquet").exists()


@pytest.mark.parametrize("kwargs", [{"n_periods": 0}, {"samples_per_period": 0}])
def test_sine_wave_rejects_empty_sizes(tmp_path: Path, kwargs: dict) -> None:
    """Issue #1934: zero sizes crashed with a bare IndexError."""
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    with pytest.raises(ValueError, match="at least 1"):
        gen.generate_sine_wave_pattern(output_file="bad.parquet", **kwargs)


@pytest.mark.parametrize("option", [["--drift-floor", "2"], ["--drift-samples", "0"]])
def test_cli_rejects_out_of_range_drift_options(
    tmp_path: Path, option: list[str]
) -> None:
    """Issue #1934: typer bounds reject the values before any generation."""
    import subprocess
    import sys

    cli = Path(__file__).resolve().parents[1] / "src" / "cli.py"
    result = subprocess.run(  # noqa: S603 -- sys.executable + fixed args
        [
            sys.executable,
            str(cli),
            "data",
            "generate",
            "--kind",
            "upward-drift",
            *option,
            "-o",
            str(tmp_path / "out.parquet"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2, result.stderr
    assert not (tmp_path / "out.parquet").exists()
