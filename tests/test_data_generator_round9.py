"""Data generator fixes from the 2026-12-16 bug hunt."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from data_generator import PriceDataGenerator


def _write_prices(path: Path, rows: int = 100) -> None:
    index = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    pd.DataFrame({"close": range(1, rows + 1)}, index=index).to_parquet(path)


@pytest.mark.parametrize("name", ["prices.pq", "PRICES.PARQUET", "bars"])
def test_default_sample_name_never_overwrites_input(tmp_path: Path, name: str) -> None:
    """Issue #1822: "prices.pq" defaulted to its own name and was overwritten."""
    _write_prices(tmp_path / name)
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    gen.generate_synthetic_sample(name, sample_size=10)

    assert len(pd.read_parquet(tmp_path / name)) == 100
    stem, suffix = Path(name).stem, Path(name).suffix or ".parquet"
    assert len(pd.read_parquet(tmp_path / f"{stem}_synthetic{suffix}")) == 10


def test_default_sample_name_for_parquet_is_unchanged(tmp_path: Path) -> None:
    _write_prices(tmp_path / "x.parquet")
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    gen.generate_synthetic_sample("x.parquet", sample_size=10)

    assert (tmp_path / "x_synthetic.parquet").exists()


def test_explicit_output_equal_to_input_is_refused(tmp_path: Path) -> None:
    """Issue #1822: writing the sample onto the file it was read from."""
    _write_prices(tmp_path / "x.parquet")
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    with pytest.raises(ValueError, match="overwrite the input"):
        gen.generate_synthetic_sample("x.parquet", "x.parquet", sample_size=10)
    with pytest.raises(ValueError, match="onto itself"):
        gen.copy_data("x.parquet")

    assert len(pd.read_parquet(tmp_path / "x.parquet")) == 100


def test_config_pattern_type_is_case_insensitive(tmp_path: Path) -> None:
    """Issue #1821: "Mean_Reversion" crashed while "Sine_Wave" worked in the CLI."""
    config = tmp_path / "mr.yaml"
    config.write_text(
        "data_generator:\n  pattern_type: Mean_Reversion\n  n_samples: 50\n  seed: 1\n"
    )
    gen = PriceDataGenerator(source_dir=str(tmp_path), output_dir=str(tmp_path))

    df = gen.generate_from_config(str(config))

    assert len(df) == 50
    assert (tmp_path / "mean_reversion_validation.parquet").exists()
