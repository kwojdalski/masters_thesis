"""MCP generate_data(list_files=True) must return the file names (#1299)."""

from __future__ import annotations

import mcp_server.server as server


def _list(source_dir) -> dict:
    fn = getattr(server.generate_data, "fn", server.generate_data)
    return fn(source_dir=str(source_dir), list_files=True)


def test_list_files_returns_names_in_output(tmp_path) -> None:
    for name in ("a.parquet", "b.parquet"):
        (tmp_path / name).write_bytes(b"")
    result = _list(tmp_path)
    assert result["ok"] is True
    assert "a.parquet" in result["output"]
    assert "b.parquet" in result["output"]


def test_list_files_reports_empty_directory(tmp_path) -> None:
    result = _list(tmp_path)
    assert result["ok"] is True
    assert "No parquet files" in result["output"]
