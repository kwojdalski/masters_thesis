"""MCP generate_data must pass the base price to the drift generator (#1371)."""

from __future__ import annotations

import mcp_server.server as server


def _call(monkeypatch, **kwargs):
    seen = {}

    def fake(_command, _params, sine_params, drift_params, _start_date):
        seen["sine"] = sine_params
        seen["drift"] = drift_params
        return {}

    monkeypatch.setattr(server, "_run_sync", fake)
    fn = getattr(server.generate_data, "fn", server.generate_data)
    fn(**kwargs)
    return seen


def test_base_price_reaches_the_drift_generator(monkeypatch) -> None:
    seen = _call(monkeypatch, upward_drift=True, base_price=500.0)
    assert seen["drift"].base_price == 500.0
    assert seen["sine"].base_price == 500.0


def test_sine_base_price_alias_still_works(monkeypatch) -> None:
    seen = _call(monkeypatch, sine_wave=True, sine_base_price=300.0)
    assert seen["sine"].base_price == 300.0
