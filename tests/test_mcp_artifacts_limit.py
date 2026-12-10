"""MCP artifacts delete must not stop at the newest runs (#1181)."""

from __future__ import annotations

import mcp_server.server as server


def _captured(monkeypatch, **kwargs):
    seen = {}

    def fake(_command, params):
        seen["max_runs"] = params.max_runs
        return {}

    monkeypatch.setattr(server, "_run_sync", fake)
    fn = getattr(server.artifacts, "fn", server.artifacts)
    fn(**kwargs)
    return seen["max_runs"]


def test_delete_covers_every_run_by_default(monkeypatch) -> None:
    assert _captured(monkeypatch, delete_all=True, dry_run=True) is None
    assert _captured(monkeypatch, delete="x", dry_run=True) is None


def test_listing_keeps_a_cap_and_explicit_limit_wins(monkeypatch) -> None:
    assert _captured(monkeypatch) == 50
    assert _captured(monkeypatch, delete_all=True, dry_run=True, max_runs=5) == 5
