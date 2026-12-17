"""MCP checkpoints() must return full checkpoint paths, not cut ones (#1982)."""

from __future__ import annotations

import time

import mcp_server.server as server
from mcp_server.jobs import JobManager


def test_checkpoints_output_keeps_long_paths(tmp_path) -> None:
    name = "pooled_td3_hft_lob_state_space_pooled_streaming_selected_dsr"
    log_dir = tmp_path / name
    log_dir.mkdir()
    files = [f"{name}_checkpoint_step_{step}.pt" for step in (100000, 200000)]
    for f in files:
        (log_dir / f).write_bytes(b"x")

    fn = getattr(server.checkpoints, "fn", server.checkpoints)
    result = fn(log_dir=str(log_dir))

    assert result["ok"] is True
    for f in files:
        assert f in result["output"]
    assert "\u2026" not in result["output"]


def test_job_console_is_wide_enough_for_long_paths() -> None:
    manager = JobManager()
    seen: dict[str, int] = {}

    def run(console, buffer):
        seen["width"] = console.width
        return {"ok": True}

    job_id = manager.start("probe", run)
    for _ in range(100):
        job = manager.get(job_id)
        if job is not None and job.finished_at is not None:
            break
        time.sleep(0.05)
    assert seen["width"] >= 1000
