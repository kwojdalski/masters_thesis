"""Data generator fixes: drift OHLC, mean-reversion config key, log levels."""

from __future__ import annotations

import textwrap
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from data_generator import PriceDataGenerator
from data_generator._config import dispatch_from_config
from data_generator._drift import generate_upward_drift_pattern
from data_generator._types import _log_level_name


def _drift(tmp_path, **kw):
    return generate_upward_drift_pattern(
        tmp_path, "d.parquet", MagicMock(), n_samples=2000, seed=0, **kw
    )


def test_drift_open_is_previous_close_inside_the_bar(tmp_path):
    """Issue #1136."""
    df = _drift(tmp_path, drift_rate=0.0015, volatility=0.0)
    assert (df["open"] <= df["high"]).all() and (df["open"] >= df["low"]).all()
    assert (df["low"] <= df["close"]).all() and (df["high"] >= df["close"]).all()
    assert np.isclose(df["open"], df["low"]).mean() < 0.01
    legacy = _drift(tmp_path, drift_rate=0.0015, volatility=0.0, legacy_ohlc=True)
    assert np.isclose(legacy["open"], legacy["low"]).mean() > 0.9


def test_mean_reversion_honours_base_price(tmp_path):
    """Issue #1137."""
    cfg = tmp_path / "mr.yaml"
    cfg.write_text(
        textwrap.dedent(
            """
            data_generator:
              pattern_type: mean_reversion
              n_samples: 200
              base_price: 100.0
              volatility: 0.001
              shock_probability: 0.0
            """
        )
    )
    gen = PriceDataGenerator(output_dir=str(tmp_path))
    df = dispatch_from_config(gen, str(cfg), "mr.parquet")
    assert isinstance(df, pd.DataFrame)
    assert df["close"].mean() < 1000


def test_trace_and_numeric_levels_map_to_loguru_names():
    """Issue #1138."""
    assert _log_level_name("TRACE") == "TRACE"
    assert _log_level_name(5) == "TRACE"
    assert _log_level_name("success") == "SUCCESS"
    assert _log_level_name(20) == "INFO"


def test_other_patterns_keep_the_open_inside_the_bar(tmp_path):
    """Issue #1309: mean-reversion, trending and sine clipped the open."""
    gen = PriceDataGenerator(output_dir=str(tmp_path))
    frames = [
        gen.generate_mean_reversion_pattern("a.parquet", seed=0),
        gen.generate_trending_pattern("b.parquet", seed=0),
        gen.generate_sine_wave_pattern(
            "c.parquet", amplitude=8000.0, volatility=0.0002, seed=0
        ),
    ]
    for df in frames:
        assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
        assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
        pinned = np.isclose(df["open"], df["low"]) | np.isclose(df["open"], df["high"])
        assert pinned.mean() < 0.3
    legacy = gen.generate_mean_reversion_pattern("d.parquet", seed=0, legacy_ohlc=True)
    legacy_pinned = np.isclose(legacy["open"], legacy["low"]) | np.isclose(
        legacy["open"], legacy["high"]
    )
    assert legacy_pinned.mean() > 0.5


def test_sine_config_rejects_a_contradicting_n_samples(tmp_path):
    """Issue #1310: n_samples was ignored by the sine dispatcher."""
    import pytest

    gen = PriceDataGenerator(output_dir=str(tmp_path))
    ok = tmp_path / "ok.yaml"
    ok.write_text(
        "data_generator:\n  pattern_type: sine_wave\n  n_periods: 5\n"
        "  samples_per_period: 100\n  n_samples: 500\n"
    )
    assert len(dispatch_from_config(gen, str(ok), "ok.parquet")) == 500
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "data_generator:\n  pattern_type: sine_wave\n  n_periods: 5\n"
        "  samples_per_period: 100\n  n_samples: 5000\n"
    )
    with pytest.raises(ValueError, match="n_samples"):
        dispatch_from_config(gen, str(bad), "bad.parquet")


def test_sine_noise_is_not_smoothed_unless_legacy(tmp_path):
    """Issue #1377: the 5-bar MA shrank the noise and autocorrelated returns."""
    gen = PriceDataGenerator(output_dir=str(tmp_path))
    kw = {
        "n_periods": 50,
        "samples_per_period": 200,
        "amplitude": 0.0,
        "base_price": 1000.0,
        "volatility": 0.01,
        "seed": 0,
    }
    new = gen.generate_sine_wave_pattern("n.parquet", **kw)
    old = gen.generate_sine_wave_pattern("o.parquet", legacy_smoothing=True, **kw)

    def lag5(df):
        r = np.diff(df["close"].to_numpy())
        return np.corrcoef(r[:-5], r[5:])[0, 1]

    assert abs(lag5(new)) < 0.05 and lag5(old) < -0.3
    assert 8.0 < new["close"].std() < 12.0  # requested 0.01 * 1000


def test_cli_sine_config_rejects_a_contradicting_n_samples(tmp_path):
    """Issue #1632: the CLI sine path never reached the #1310 check."""
    import io

    import pytest
    import typer
    from rich.console import Console

    from cli.commands.data_generator_command import (
        DataGenerationParams,
        DataGeneratorCommand,
        SineWaveParams,
        UpwardDriftParams,
    )

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "data_generator:\n  pattern_type: sine_wave\n  n_periods: 5\n"
        "  samples_per_period: 100\n  n_samples: 5000\n"
    )
    out = tmp_path / "out.parquet"
    with pytest.raises(typer.Exit):
        DataGeneratorCommand(Console(file=io.StringIO())).execute(
            DataGenerationParams(scenario=str(bad), output_file=str(out)),
            SineWaveParams(),
            UpwardDriftParams(),
        )
    assert not out.exists()
