"""Issue #1128: MCP train_start ignored additional_steps without a checkpoint."""

import pytest

from cli.commands import TrainingParams


def test_additional_steps_without_checkpoint_is_rejected():
    with pytest.raises(ValueError, match="additional_steps needs a checkpoint"):
        TrainingParams(scenario="x", additional_steps=100)


def test_additional_steps_with_checkpoint_is_accepted():
    TrainingParams(scenario="x", additional_steps=100, from_last_checkpoint=True)


def test_mcp_train_start_rejects_additional_steps_without_checkpoint(monkeypatch):
    from mcp_server import server

    started = []
    monkeypatch.setattr(server.JOBS, "start", lambda *a, **k: started.append(a))
    with pytest.raises(ValueError):
        server.train_start(scenario="x", additional_steps=100)
    assert started == []
