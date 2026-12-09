"""Tests for per-trial teardown in run_multiple_experiments (#363)."""

from __future__ import annotations

import contextlib
import gc
from typing import Any

import trading_rl.train_trading_agent as tta


def test_run_multiple_experiments_collects_gc_between_trials(
    monkeypatch, tmp_path
) -> None:
    """Each trial boundary must force gc.collect() (#363)."""
    monkeypatch.setattr(tta, "setup_mlflow_experiment", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tta.mlflow, "start_run", lambda *args, **kwargs: contextlib.nullcontext()
    )

    trials: list[Any] = []
    monkeypatch.setattr(
        tta,
        "run_single_experiment",
        lambda **kwargs: trials.append(kwargs) or {},
    )

    collected: list[bool] = []
    monkeypatch.setattr(
        gc, "collect", lambda: collected.append(True) or 0, raising=True
    )

    config = tta.ExperimentConfig()
    config.logging.log_dir = str(tmp_path)
    result = tta.run_multiple_experiments(
        n_trials=3,
        base_seed=42,
        custom_config=config,
        show_progress=False,
    )

    assert isinstance(result, str)
    assert len(trials) == 3
    # One forced collection per completed trial, between trials.
    assert len(collected) == 3


def test_run_multiple_experiments_writes_seed_sweep_manifest(
    monkeypatch, tmp_path
) -> None:
    """Issue #962: the reports must know which seed dirs belong to this sweep."""
    import json

    from trading_rl.evaluation.results_io import SEED_SWEEP_MANIFEST

    monkeypatch.setattr(tta, "setup_mlflow_experiment", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tta.mlflow, "start_run", lambda *args, **kwargs: contextlib.nullcontext()
    )
    monkeypatch.setattr(tta, "run_single_experiment", lambda **kwargs: {})
    config = tta.ExperimentConfig()
    config.logging.log_dir = str(tmp_path)
    tta.run_multiple_experiments(
        n_trials=5, base_seed=42, custom_config=config, show_progress=False
    )
    tta.run_multiple_experiments(
        n_trials=3, base_seed=42, custom_config=config, show_progress=False
    )
    manifest = json.loads((tmp_path / SEED_SWEEP_MANIFEST).read_text())
    assert manifest == {"seeds": [42, 43, 44]}
