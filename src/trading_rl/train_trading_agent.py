"""Main training entry point for trading RL experiments.

Public API
----------
run_single_experiment   — run one fresh or resumed experiment
run_multiple_experiments — run N seeded trials under one MLflow experiment
run_experiment_from_config — load a YAML config and run experiment(s)

Everything else (data prep, environment construction, evaluation,
checkpoint management, explainability) lives in trading_rl/pipeline/.
"""

# %%
import contextlib
import json
import warnings
from pathlib import Path
from typing import Any

import gym_trading_env  # noqa: F401

# gym_trading_env sets warnings.filterwarnings("error") at import time.
# Reset to defaults now so that TorchRL's own DeprecationWarnings (e.g.
# VanillaWeightUpdater) don't become fatal errors during the next imports.
warnings.filterwarnings("default")
# Suppress TorchRL internal deprecation warnings about WeightUpdaterBase subclasses;
# these are library-internal and not actionable from user code.
warnings.filterwarnings(
    "ignore",
    message=".*inherits from WeightUpdaterBase is deprecated.*",
    category=DeprecationWarning,
)

import mlflow  # noqa: E402 — must follow the warnings.filterwarnings reset above
import torch.multiprocessing as mp  # noqa: E402

from logger import get_logger as get_project_logger  # noqa: E402
from logger import trace_calls  # noqa: E402
from trading_rl.callbacks import (  # noqa: E402
    MLflowTrainingCallback,  # noqa: F401 — tests monkeypatch this via module attribute
)
from trading_rl.config import MAX_SEED, ExperimentConfig  # noqa: E402
from trading_rl.config_guardrails_runner import run_guardrail_check  # noqa: E402
from trading_rl.data_utils import (  # noqa: E402
    ensure_close_column_for_hft,
    ensure_unique_index_for_hft_tradingenv,
)
from trading_rl.evaluation.results_io import SEED_SWEEP_MANIFEST  # noqa: E402
from trading_rl.pipeline.experiment_runner import (  # noqa: E402
    execute_single_experiment,
)
from trading_rl.pipeline.training import (  # noqa: E402
    _configure_experiment_environment,
    build_experiment_runtime,
    setup_mlflow_experiment,
)

# Avoid torch_shm_manager requirement in restricted environments
mp.set_sharing_strategy("file_system")
# tradingenv TrackRecord converts pandas.Timestamp -> datetime (microseconds),
# which emits this noisy warning when nanoseconds are present.
warnings.filterwarnings(
    "ignore",
    message=r"Discarding nonzero nanoseconds in conversion\.",
    category=UserWarning,
)

# ---------------------------------------------------------------------------
# Thin re-exports kept for test backwards-compatibility
# ---------------------------------------------------------------------------

# Tests in test_hft_close_derivation.py import these by name from this module.
_ensure_close_column_for_hft = ensure_close_column_for_hft
_ensure_unique_index_for_hft_tradingenv = ensure_unique_index_for_hft_tradingenv


def build_training_context(
    config: ExperimentConfig,
    experiment_name: str | None = None,
    progress_bar: Any = None,
    create_mlflow_callback: bool = True,
) -> dict[str, Any]:
    """Build backward-compatible dict context used by older callers/tests."""
    environment = _configure_experiment_environment(config, experiment_name)
    runtime = build_experiment_runtime(
        config=config,
        environment=environment,
        progress_bar=progress_bar,
        create_mlflow_callback=create_mlflow_callback,
    )
    prepared_dataset = runtime.prepared_dataset
    training_bundle = runtime.training_bundle
    return {
        "logger": runtime.logger,
        "prepared_dataset": prepared_dataset,
        "train_df": prepared_dataset.train_df,
        "val_df": prepared_dataset.val_df,
        "test_df": prepared_dataset.test_df,
        "env": training_bundle.train_env,
        "training_bundle": training_bundle,
        "trainer": training_bundle.trainer,
        "mlflow_callback": training_bundle.mlflow_callback,
        "algorithm": training_bundle.algorithm,
        "n_obs": training_bundle.n_obs,
        "n_act": training_bundle.n_act,
        "effective_experiment_name": runtime.effective_experiment_name,
    }


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


@trace_calls(show_return=False)
def run_single_experiment(
    custom_config: ExperimentConfig | None = None,
    experiment_name: str | None = None,
    progress_bar: Any = None,
    checkpoint_path: str | None = None,
    additional_steps: int | None = None,
) -> dict[str, Any]:
    """Run a single training experiment with MLflow tracking (fresh or resumed).

    Args:
        custom_config: Optional custom configuration.
        experiment_name: Optional override for MLflow experiment name.
        progress_bar: Optional Rich progress bar for episode tracking.
        checkpoint_path: Optional path to checkpoint to resume from.
        additional_steps: Optional additional steps when resuming.

    Returns:
        Dictionary with experiment results.
    """
    config = custom_config or ExperimentConfig()
    return execute_single_experiment(
        config=config,
        experiment_name=experiment_name,
        progress_bar=progress_bar,
        checkpoint_path=checkpoint_path,
        additional_steps=additional_steps,
        build_experiment_runtime_fn=build_experiment_runtime,
    )


# %%
@trace_calls(show_return=True)
def run_multiple_experiments(
    n_trials: int = 5,
    base_seed: int | None = None,
    custom_config: ExperimentConfig | None = None,
    experiment_name: str | None = None,
    show_progress: bool = True,
    max_total_seconds: int | None = None,
    on_trial_start: Any = None,
    on_trial_interrupted: Any = None,
) -> str:
    """Run multiple experiments and track with MLflow.

    Args:
        n_trials: Number of experiments to run.
        base_seed: Base seed for reproducible experiments.
        custom_config: Optional custom configuration.
        experiment_name: Optional override for MLflow experiment name.
        show_progress: Whether to show progress bar for episodes.
        max_total_seconds: Optional wall-clock budget for the whole sweep.
            Checked between trials (not within one), so it caps how many
            trials run rather than cutting one short — each trial's own
            budget is set via config.training.max_train_seconds instead.
            Remaining trials are skipped, not marked failed, once the
            budget is exceeded.
        on_trial_start: Optional callable(trial_number: int, n_trials: int)
            invoked right before each trial starts (0-indexed). Lets a
            caller-owned progress display show which trial is running,
            e.g. "Running 2/5 trials...", without this function needing to
            own that UI itself.
        on_trial_interrupted: Optional callable(trial_number: int) invoked
            when a trial reports it was interrupted (e.g. Ctrl-C) and the
            sweep stops. Lets the caller tell an interrupted final trial from
            a normal finish, which the returned name alone cannot.

    Returns:
        MLflow experiment name with all results.
    """
    import copy
    import random
    import time

    from rich.progress import Progress

    # Trial seeds are base_seed + trial_number; check the whole range up front
    # so an out-of-range seed cannot abort the sweep after earlier trials
    # have trained (#1699).
    if base_seed is not None and not 0 <= base_seed <= MAX_SEED - (n_trials - 1):
        raise ValueError(
            f"Trial seeds base_seed + [0, {n_trials - 1}] must lie in "
            f"[0, 2**32 - 1], got base_seed={base_seed}"
        )

    config = custom_config or ExperimentConfig()
    effective_experiment_name = experiment_name or config.experiment_name
    setup_mlflow_experiment(effective_experiment_name, config.tracking.tracking_uri)

    logger = get_project_logger(__name__)
    progress_context = Progress() if show_progress else None
    experiment_start = time.time()
    sweep_dir = Path(config.logging.log_dir)
    sweep_seeds: list[int] = []

    # Guardrails depend only on the config, and trials differ only in seed and
    # log_dir, so ask once here. Otherwise every trial re-prompts, and an
    # unattended sweep blocks after trial 1 or dies on "n"/EOF (#1696).
    run_guardrail_check(config)

    with progress_context if progress_context else contextlib.nullcontext() as progress:
        for trial_number in range(n_trials):
            if (
                max_total_seconds is not None
                and (time.time() - experiment_start) >= max_total_seconds
            ):
                logger.warning(
                    "experiment sweep stopped max_total_seconds={} elapsed_s={:.1f} "
                    "completed_trials={} skipped_trials={}",
                    max_total_seconds,
                    time.time() - experiment_start,
                    trial_number,
                    n_trials - trial_number,
                )
                break

            if on_trial_start is not None:
                on_trial_start(trial_number, n_trials)

            logger.info("run trial trial={} n_trials={}", trial_number + 1, n_trials)

            if custom_config is not None:
                trial_config = copy.deepcopy(custom_config)
            else:
                trial_config = ExperimentConfig()

            if base_seed is not None:
                trial_config.seed = base_seed + trial_number
            else:
                trial_config.seed = random.randint(1, 100000)  # noqa: S311

            # Rewritten per trial so an interrupted sweep still lists only the
            # seeds it actually started; the reports average exactly these.
            sweep_seeds.append(trial_config.seed)
            sweep_dir.mkdir(parents=True, exist_ok=True)
            (sweep_dir / SEED_SWEEP_MANIFEST).write_text(
                json.dumps({"seeds": sweep_seeds})
            )

            trial_config.experiment_name = effective_experiment_name
            # Already answered above; the per-trial check should only log.
            trial_config.training.skip_guardrail_prompts = True
            # One directory per trial. In a shared one each trial overwrote the
            # previous trial's periodic checkpoints, results.json and rollouts.
            # seed_<N> is the layout the sensitivity reports aggregate over.
            trial_config.logging.log_dir = str(
                Path(trial_config.logging.log_dir) / f"seed_{trial_config.seed}"
            )

            # Seeds repeat across sweeps (base_seed+i), so a rerun reuses old
            # seed_<N> dirs. The manifest already names this seed; drop the old
            # results so a trial that crashes or skips final eval cannot leave
            # the previous sweep's numbers to be averaged in as current (#1391).
            for stale in ("results.json", "evaluated_checkpoint.json"):
                (Path(trial_config.logging.log_dir) / stale).unlink(missing_ok=True)

            with mlflow.start_run(run_name=f"trial_{trial_number}"):
                result = run_single_experiment(
                    custom_config=trial_config,
                    progress_bar=progress if show_progress else None,
                )

            # A single run saves its plots in TrainingCommand; do the same per
            # trial so logging.save_plots is honored for sweeps too (#1399).
            if trial_config.logging.save_plots and isinstance(result, dict):
                plots_dir = Path(trial_config.logging.log_dir) / "plots"
                for plot_name, plot in (result.get("plots") or {}).items():
                    if plot is None:
                        continue
                    plots_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        plot.save(str(plots_dir / f"{plot_name}.png"), verbose=False)
                    except Exception as exc:
                        logger.warning(
                            "save plot failed name={} err={}", plot_name, exc
                        )

            # "interrupted" is about training; final_metrics also covers Ctrl-C
            # during the checkpoint save or the final evaluation.
            interrupted = isinstance(result, dict) and bool(
                result.get("interrupted")
                or (result.get("final_metrics") or {}).get("interrupted")
            )
            # result carries the trainer (replay buffer, envs, collector). Drop
            # it before collecting, or it stays resident through the next
            # trial and the sweep peaks at two trials' memory (#1697).
            del result

            # Trial teardown (#363): each trial allocates a fresh trainer,
            # environments, and (off-policy) a buffer_size-capacity replay
            # buffer. CPython does not guarantee prompt collection of cyclic
            # references in a long-lived process -- force a collection at
            # the trial boundary so later trials don't run under rising
            # memory/GC pressure.
            import gc

            gc.collect()
            logger.info(
                "trial teardown complete trial={} collected",
                trial_number,
            )

            if interrupted:
                logger.warning(
                    "experiment sweep interrupted completed_trials={} skipped_trials={}",
                    trial_number,
                    n_trials - trial_number - 1,
                )
                # The trial's results.json describes a partially trained
                # policy; keep it on disk for inspection but drop the seed
                # from the manifest so the reports do not average it in as a
                # completed seed (#1678).
                sweep_seeds.remove(trial_config.seed)
                (sweep_dir / SEED_SWEEP_MANIFEST).write_text(
                    json.dumps({"seeds": sweep_seeds})
                )
                if on_trial_interrupted is not None:
                    on_trial_interrupted(trial_number)
                break

    return effective_experiment_name


@trace_calls(show_return=True)
def run_experiment_from_config(config_path: str, n_trials: int = 1) -> str:
    """Load experiment config from YAML file and run experiment(s).

    Args:
        config_path: Path to YAML configuration file.
        n_trials: Number of trials to run (defaults to 1).

    Returns:
        MLflow experiment name.
    """
    p = Path(config_path)
    config = ExperimentConfig.load(p)
    setup_mlflow_experiment(config.experiment_name, config.tracking.tracking_uri)

    if n_trials == 1:
        with mlflow.start_run():
            run_single_experiment(custom_config=config)
        return config.experiment_name
    else:
        return run_multiple_experiments(
            n_trials=n_trials,
            base_seed=config.seed,  # without it every trial drew a random seed
            custom_config=config,
            max_total_seconds=config.max_total_seconds,
        )
