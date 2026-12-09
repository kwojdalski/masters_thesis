from __future__ import annotations

from types import SimpleNamespace

import pytest

from trading_rl.pipeline.experiment_runner import _run_training_phase


class _Trainer:
    def __init__(self, error: Exception | None) -> None:
        self.error = error
        self.torn_down = 0
        self.logs: dict = {}

    def train(self, callback=None):
        if self.error is not None:
            raise self.error
        return {}

    def teardown_runtime_hooks(self) -> None:
        self.torn_down += 1


def _runtime(trainer: _Trainer) -> SimpleNamespace:
    return SimpleNamespace(
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
        training_bundle=SimpleNamespace(trainer=trainer, mlflow_callback=None),
        prepared_dataset=SimpleNamespace(),
    )


def test_hooks_are_torn_down_when_training_raises() -> None:
    trainer = _Trainer(RuntimeError("hook failed"))

    with pytest.raises(RuntimeError, match="hook failed"):
        _run_training_phase(runtime=_runtime(trainer))

    assert trainer.torn_down == 1
