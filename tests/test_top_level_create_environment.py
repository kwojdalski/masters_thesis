"""Regression test for the top-level trading_rl.create_environment helper."""

from __future__ import annotations

import pandas as pd

import trading_rl


def test_create_environment_builds_from_df_not_memmaps(monkeypatch):
    """#1441: the helper must never stream training memmaps instead of ``df``."""
    calls: list[dict] = []

    def fake_create(df, params, **kwargs):
        calls.append({"df": df, **kwargs})
        return "env"

    monkeypatch.setattr(trading_rl._env_builder, "create", fake_create)
    monkeypatch.setattr(
        trading_rl.EnvBuildParams, "from_config", staticmethod(lambda cfg: cfg)
    )

    df = pd.DataFrame({"close": [1.0, 2.0]})
    assert trading_rl.create_environment(df, object()) == "env"
    assert calls[0]["df"] is df
    assert calls[0]["use_memmap"] is False
