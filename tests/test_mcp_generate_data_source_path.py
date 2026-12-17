"""MCP generate_data with source_file given as a path writes into output_dir (#1979)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import mcp_server.server as server


def _call(**kwargs) -> dict:
    fn = getattr(server.generate_data, "fn", server.generate_data)
    return fn(**kwargs)


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    idx = pd.date_range("2024-01-01", periods=60, freq="h", tz="UTC")
    close = 100 + np.arange(60, dtype=float)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.ones(60),
        },
        index=idx,
    )
    path = src / "prices.parquet"
    df.to_parquet(path)
    return path


def test_sample_with_path_source_lands_in_output_dir(tmp_path, source) -> None:
    out = tmp_path / "out"
    out.mkdir()
    result = _call(source_file=str(source), output_dir=str(out), sample_size=10)
    assert result["ok"] is True, result
    assert (out / "prices_synthetic.parquet").is_file()
    assert sorted(p.name for p in source.parent.iterdir()) == ["prices.parquet"]


def test_copy_with_path_source_lands_in_output_dir(tmp_path, source) -> None:
    out = tmp_path / "out"
    out.mkdir()
    result = _call(source_file=str(source), output_dir=str(out), copy=True)
    assert result["ok"] is True, result
    assert (out / "prices.parquet").is_file()
