"""A failed checkpoint resume must stop the trainer's IPC server (#1337)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from trading_rl.pipeline import experiment_runner


def test_failed_resumption_tears_down_runtime_hooks(monkeypatch) -> None:
    torn_down: list[bool] = []
    trainer = SimpleNamespace(teardown_runtime_hooks=lambda: torn_down.append(True))
    runtime = SimpleNamespace(
        logger=None,
        effective_experiment_name="exp",
        prepared_dataset=SimpleNamespace(train_df=None),
        training_bundle=SimpleNamespace(trainer=trainer),
    )

    def boom(**_kwargs):
        raise RuntimeError("size mismatch")

    monkeypatch.setattr(experiment_runner, "setup_checkpoint_resumption", boom)

    with pytest.raises(RuntimeError, match="size mismatch"):
        experiment_runner._resolve_runtime(
            config=None,
            environment=None,
            progress_bar=None,
            checkpoint_path="x.pt",
            additional_steps=None,
            build_experiment_runtime_fn=lambda **_k: runtime,
        )
    assert torn_down == [True]
