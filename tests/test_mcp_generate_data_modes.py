"""MCP generate_data must reject more than one mode flag (#1789)."""

from __future__ import annotations

import pytest

import mcp_server.server as server


@pytest.mark.parametrize(
    "flags",
    [
        {"sine_wave": True, "upward_drift": True},
        {"copy": True, "upward_drift": True},
        {"list_files": True, "sine_wave": True},
    ],
)
def test_generate_data_rejects_combined_modes(tmp_path, flags: dict) -> None:
    fn = getattr(server.generate_data, "fn", server.generate_data)
    with pytest.raises(ValueError, match="at most one of"):
        fn(output_dir=str(tmp_path), output_file="x.parquet", **flags)
    assert not (tmp_path / "x.parquet").exists()


@pytest.mark.parametrize(
    "extra",
    [
        {"sample_size": 5},
        {"start_date": "2024-01-05"},
        {"end_date": "2024-01-06"},
        {"scenario": "sine_wave/td3_no_trend"},
    ],
)
def test_copy_rejects_options_it_would_ignore(tmp_path, extra: dict) -> None:
    """#1981: copy dropped these silently (or generated data for a scenario)."""
    src = tmp_path / "prices.parquet"
    src.write_bytes(b"")
    out = tmp_path / "out"
    out.mkdir()
    fn = getattr(server.generate_data, "fn", server.generate_data)
    result = fn(
        source_dir=str(tmp_path),
        source_file="prices.parquet",
        output_dir=str(out),
        output_file="c.parquet",
        copy=True,
        **extra,
    )
    assert result["ok"] is False
    assert next(iter(extra)) in result["output"] + str(result.get("error"))
    assert not (out / "c.parquet").exists()
