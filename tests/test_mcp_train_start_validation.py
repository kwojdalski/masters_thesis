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


@pytest.mark.parametrize("n_trials", [0, -1])
def test_mcp_experiment_start_rejects_non_positive_trials(monkeypatch, n_trials):
    from mcp_server import server

    started = []
    monkeypatch.setattr(server.JOBS, "start", lambda *a, **k: started.append(a))
    with pytest.raises(ValueError, match="n_trials"):
        server.experiment_start(scenario="x", n_trials=n_trials)
    assert started == []


@pytest.mark.parametrize("additional_steps", [0, -300])
def test_non_positive_additional_steps_is_rejected(additional_steps):
    """#1647: 0 resumed to the old budget, -N trained nothing and succeeded."""
    with pytest.raises(ValueError, match="additional_steps must be >= 1"):
        TrainingParams(
            scenario="x", additional_steps=additional_steps, from_last_checkpoint=True
        )
