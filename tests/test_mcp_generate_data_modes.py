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
