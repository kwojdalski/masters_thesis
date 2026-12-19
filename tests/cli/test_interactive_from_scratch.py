"""Interactive "process features from scratch" must bypass every cache (#1648)."""

from __future__ import annotations

from types import SimpleNamespace

import typer
from rich.console import Console

from cli.commands.training_command import TrainingCommand, TrainingParams


def test_from_scratch_invalidates_prepared_splits_cache(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    for name in ("_prepared_cache_metadata.json", "train_prepared.parquet"):
        (prepared / name).write_bytes(b"x")
    config = SimpleNamespace(
        training=SimpleNamespace(max_steps=100),
        data=SimpleNamespace(
            feature_cache_dir=str(tmp_path / "features"),
            lazy_load=True,
            prepared_data_dir=str(prepared),
        ),
    )
    # First prompt: keep max_steps; second: process features from scratch.
    answers = iter([False, True])
    monkeypatch.setattr(typer, "confirm", lambda *a, **k: next(answers))

    TrainingCommand(Console(record=True))._interactive_post_config(
        config, TrainingParams(scenario="x")
    )

    assert config.data.feature_cache_dir is None
    # Without this the lazy_load fast path served the cached features anyway.
    assert list(prepared.iterdir()) == []


def test_interactive_max_steps_reprompts_on_non_positive(tmp_path, monkeypatch):
    """#1694: a 0 or negative answer must not reach the training loop."""
    config = SimpleNamespace(
        training=SimpleNamespace(max_steps=100),
        data=SimpleNamespace(
            feature_cache_dir=None,
            lazy_load=False,
            prepared_data_dir=str(tmp_path / "prepared"),
        ),
    )
    # Only the max_steps question is asked: the feature cache is disabled.
    monkeypatch.setattr(typer, "confirm", lambda *a, **k: True)
    prompts = iter(["-1", "0", "250"])
    monkeypatch.setattr(typer, "prompt", lambda *a, **k: next(prompts))

    TrainingCommand(Console(record=True))._interactive_post_config(
        config, TrainingParams(scenario="x")
    )

    assert config.training.max_steps == 250
