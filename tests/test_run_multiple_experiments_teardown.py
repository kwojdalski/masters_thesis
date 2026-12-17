"""Tests for per-trial teardown in run_multiple_experiments (#363)."""

from __future__ import annotations

import contextlib
import gc
from pathlib import Path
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


def test_stale_seed_results_removed_before_trial(monkeypatch, tmp_path) -> None:
    """#1391: a trial that writes nothing must not leave the old sweep's results."""
    seed_dir = tmp_path / "seed_42"
    seed_dir.mkdir()
    (seed_dir / "results.json").write_text("{}")
    (seed_dir / "evaluated_checkpoint.json").write_text("{}")

    monkeypatch.setattr(tta, "setup_mlflow_experiment", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tta.mlflow, "start_run", lambda *args, **kwargs: contextlib.nullcontext()
    )
    monkeypatch.setattr(tta, "run_single_experiment", lambda **kwargs: {})
    config = tta.ExperimentConfig()
    config.logging.log_dir = str(tmp_path)
    tta.run_multiple_experiments(
        n_trials=1, base_seed=42, custom_config=config, show_progress=False
    )
    assert not (seed_dir / "results.json").exists()
    assert not (seed_dir / "evaluated_checkpoint.json").exists()


def test_sweep_saves_plots_when_enabled(monkeypatch, tmp_path) -> None:
    """#1399: logging.save_plots must be honored per trial."""

    class _Plot:
        def save(self, path, verbose=False):
            Path(path).write_text("png")

    monkeypatch.setattr(tta, "setup_mlflow_experiment", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tta.mlflow, "start_run", lambda *args, **kwargs: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        tta, "run_single_experiment", lambda **kw: {"plots": {"loss": _Plot()}}
    )
    config = tta.ExperimentConfig()
    config.logging.log_dir = str(tmp_path)
    config.logging.save_plots = True
    tta.run_multiple_experiments(
        n_trials=2, base_seed=42, custom_config=config, show_progress=False
    )
    assert (tmp_path / "seed_42" / "plots" / "loss.png").exists()
    assert (tmp_path / "seed_43" / "plots" / "loss.png").exists()


def test_interrupted_trial_is_dropped_from_seed_sweep_manifest(
    monkeypatch, tmp_path
) -> None:
    """#1678: a Ctrl-C'd, partially trained trial must not count as a seed."""
    import json

    from trading_rl.evaluation.results_io import (
        SEED_SWEEP_MANIFEST,
        latest_sweep_seed_files,
    )

    monkeypatch.setattr(tta, "setup_mlflow_experiment", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tta.mlflow, "start_run", lambda *args, **kwargs: contextlib.nullcontext()
    )

    def _trial(custom_config, **kwargs):
        log_dir = Path(custom_config.logging.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "results.json").write_text("{}")
        return {"interrupted": custom_config.seed == 43}

    monkeypatch.setattr(tta, "run_single_experiment", _trial)
    interrupted: list[int] = []
    config = tta.ExperimentConfig()
    config.logging.log_dir = str(tmp_path)
    tta.run_multiple_experiments(
        n_trials=3,
        base_seed=42,
        custom_config=config,
        show_progress=False,
        on_trial_interrupted=interrupted.append,
    )

    assert interrupted == [1]
    manifest = json.loads((tmp_path / SEED_SWEEP_MANIFEST).read_text())
    assert manifest == {"seeds": [42]}
    # The partial results stay on disk but are not picked up by the reports.
    assert (tmp_path / "seed_43" / "results.json").exists()
    assert latest_sweep_seed_files(tmp_path) == [tmp_path / "seed_42" / "results.json"]


def test_sweep_runs_guardrail_prompt_once(monkeypatch, tmp_path) -> None:
    """#1696: the sweep asks the guardrail question once, not per trial."""
    monkeypatch.setattr(tta, "setup_mlflow_experiment", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tta.mlflow, "start_run", lambda *args, **kwargs: contextlib.nullcontext()
    )
    checks: list[bool] = []
    monkeypatch.setattr(
        tta,
        "run_guardrail_check",
        lambda cfg, progress_bar=None: checks.append(
            cfg.training.skip_guardrail_prompts
        ),
    )
    trial_flags: list[bool] = []
    monkeypatch.setattr(
        tta,
        "run_single_experiment",
        lambda **kw: (
            trial_flags.append(kw["custom_config"].training.skip_guardrail_prompts)
            or {}
        ),
    )
    config = tta.ExperimentConfig()
    config.logging.log_dir = str(tmp_path)
    tta.run_multiple_experiments(
        n_trials=3, base_seed=42, custom_config=config, show_progress=False
    )
    # One up-front check with prompts enabled; every trial then only logs.
    assert checks == [False]
    assert trial_flags == [True, True, True]


def test_previous_trial_trainer_released_before_next_trial(
    monkeypatch, tmp_path
) -> None:
    """#1697: the loop must not keep the last trial's trainer alive."""
    import weakref

    monkeypatch.setattr(tta, "setup_mlflow_experiment", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tta.mlflow, "start_run", lambda *args, **kwargs: contextlib.nullcontext()
    )

    class _Trainer:
        pass

    refs: list[weakref.ref] = []
    alive_at_start: list[list[bool]] = []

    def _run(**kwargs):
        alive_at_start.append([r() is not None for r in refs])
        trainer = _Trainer()
        refs.append(weakref.ref(trainer))
        return {"trainer": trainer, "plots": {}}

    monkeypatch.setattr(tta, "run_single_experiment", _run)
    config = tta.ExperimentConfig()
    config.logging.log_dir = str(tmp_path)
    tta.run_multiple_experiments(
        n_trials=3, base_seed=42, custom_config=config, show_progress=False
    )
    assert alive_at_start == [[], [False], [False, False]]
