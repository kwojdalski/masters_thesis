#!/usr/bin/env python3
"""
Refactored command-line interface using command classes.
"""

import os
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.progress import ProgressColumn
from rich.table import Table
from rich.text import Text

# Command classes and `trading_rl` are imported lazily inside each callback, so
# a lightweight subcommand (dashboard, checkpoints, scenarios, ...) does not load
# the training/evaluation stack (torch, torchrl, the statistical-test registry).
from cli.legacy import (
    OVERRIDE,
    POSITIONAL,
    SCENARIO,
    RenamedGroup,
    renamed,
    warn_deprecated,
)
from logger import setup_logging as _setup_root_logging

# One font cache per user, not per cwd: ./.cache/matplotlib was created
# wherever the CLI started, even for --help (#1954). Matplotlib creates the
# directory itself on first use and falls back to a temp dir if it cannot.
if "MPLCONFIGDIR" in os.environ:
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
else:
    _xdg_cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    os.environ["MPLCONFIGDIR"] = str(Path(_xdg_cache) / "masters_thesis" / "matplotlib")

# Configure project logging for the CLI component before creating loggers
app = typer.Typer(
    help="CLI tools for trading data science project",
    add_completion=True,
    cls=RenamedGroup,
)


def _group(name: str, help_text: str) -> typer.Typer:
    group = typer.Typer(help=help_text, no_args_is_help=True)
    app.add_typer(group, name=name)
    return group


# Commands are a singular noun followed by a verb.
data_app = _group("data", "Generate, prepare, check and preview data")
config_app = _group("config", "List and check configuration files")
guardrail_app = _group("guardrail", "Check training parameters before a run")
scenario_app = _group("scenario", "List and remove scenarios")
feature_app = _group("feature", "Score and select features")
run_app = _group("run", "Inspect live training runs")
checkpoint_app = _group("checkpoint", "List and remove checkpoints")
experiment_app = _group("experiment", "List, remove and prune MLflow experiments")
artifact_app = _group("artifact", "List and remove MLflow artifacts")
result_app = _group("result", "Collect evaluation results")

# -s was the scenario everywhere except in evaluate, where it is the split.
_SCENARIO = {**SCENARIO, "-s": POSITIONAL}
_REMOVE = {"--delete": POSITIONAL, "--delete-all": "--all", "--force": "--yes"}

PatternArgument = Annotated[
    str | None,
    typer.Argument(metavar="[PATTERN]", help="Regex selecting what to remove"),
]
AllOption = Annotated[
    bool, typer.Option("--all", help="Select everything instead of a PATTERN")
]
YesOption = Annotated[
    bool, typer.Option("--yes", "-y", help="Do not ask for confirmation")
]
DryRunOption = Annotated[
    bool, typer.Option("--dry-run", help="Show what would be removed")
]
TrackingUriOption = Annotated[
    str | None,
    typer.Option(
        "--tracking-uri",
        help="MLflow tracking URI (default sqlite:///mlflow.db)",
        show_default=False,
    ),
]
LogDirOption = Annotated[
    Path | None,
    typer.Option(
        "--log-dir",
        help="Root directory to scan for checkpoints "
        "(default: EXPERIMENT_OUTPUT_DIR, where runs are written)",
    ),
]
ScenarioArgument = Annotated[
    str | None,
    typer.Argument(
        metavar="SCENARIO",
        help="Scenario name under src/configs/scenarios, or a path to a config",
        show_default=False,
    ),
]
OverrideOption = Annotated[
    list[str] | None,
    typer.Option("--config-override", help="OmegaConf override key=value (repeatable)"),
]


def _require_selection(pattern: str | None, everything: bool) -> None:
    """Removing needs exactly one of PATTERN and --all."""
    if bool(pattern) == everything:
        raise typer.BadParameter("Give either a PATTERN or --all.")


def _find_scenario(scenario: str) -> Path:
    """Return the config a scenario name or path refers to."""
    root = Path("src/configs/scenarios")
    candidates = [Path(scenario), root / scenario, root / f"{scenario}.yaml"]
    found = next((path for path in candidates if path.exists()), None)
    if found is None:
        raise typer.BadParameter(f"Scenario '{scenario}' not found.")
    return found


def _require_scenario(scenario: str | None) -> str:
    if not scenario:
        raise typer.BadParameter("Give a SCENARIO.")
    return scenario


class _HHMMSSElapsedColumn(ProgressColumn):
    """Time-elapsed column that always zero-pads hours (HH:MM:SS, not H:MM:SS)."""

    def render(self, task) -> Text:
        elapsed = task.finished_time if task.finished else task.elapsed
        if elapsed is None:
            return Text("--:--:--", style="progress.elapsed")
        hours, remainder = divmod(max(0, int(elapsed)), 3600)
        minutes, seconds = divmod(remainder, 60)
        return Text(
            f"{hours:02d}:{minutes:02d}:{seconds:02d}", style="progress.elapsed"
        )


# What the global options last asked for, so that the hidden per-command copies
# add to it instead of resetting it.
_requested_logging: dict[str, Any] = {"verbose": False, "log_regex": None}


def _configure_logging(verbose: bool, log_regex: str | None) -> None:
    """Configure logging based on CLI context."""
    _requested_logging.update(verbose=verbose, log_regex=log_regex)
    env_level = os.environ.get("LOG_LEVEL", "").upper()
    if env_level not in {"TRACE", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        env_level = ""
    if verbose:
        level = "DEBUG"
    elif env_level:
        level = env_level
    else:
        level = "INFO"
    if log_regex:
        os.environ["LOG_REGEX"] = log_regex
    else:
        os.environ.pop("LOG_REGEX", None)
    _setup_root_logging(
        level=level,
        log_regex=log_regex,
    )
    # Export only what the user asked for (--verbose or an existing LOG_LEVEL);
    # exporting the 'INFO' fallback would override logging.log_level from the
    # config in the training pipeline (#1301).
    if verbose:
        os.environ["LOG_LEVEL"] = level


# Add global options
@app.callback()
def main(
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose logging"
    ),
    log_regex: str | None = typer.Option(
        None,
        "--log-regex",
        help="Only show log lines that match this regex",
    ),
):
    """Global CLI options."""
    _configure_logging(verbose, log_regex)


console = Console()


def _checkpoints(log_dir: Path | None, **options) -> None:
    from cli.commands import CheckpointsCommand, CheckpointsParams

    if log_dir is None:
        # Read here rather than copied to module level: a copy kept pointing at
        # logs/ after #821 moved runs, so removing everything hit the old ones.
        from trading_rl.config import EXPERIMENT_OUTPUT_DIR

        log_dir = EXPERIMENT_OUTPUT_DIR
    CheckpointsCommand(console).execute(CheckpointsParams(log_dir=log_dir, **options))


@checkpoint_app.command("list")
def checkpoint_list(log_dir: LogDirOption = None):
    """List checkpoints grouped by experiment with size, mtime, and step."""
    _checkpoints(log_dir)


@checkpoint_app.command("remove", cls=renamed(_REMOVE))
def checkpoint_remove(
    pattern: PatternArgument = None,
    everything: AllOption = False,
    log_dir: LogDirOption = None,
    yes: YesOption = False,
    dry_run: DryRunOption = False,
):
    """Delete checkpoints whose file name matches PATTERN."""
    _require_selection(pattern, everything)
    _checkpoints(
        log_dir, delete=pattern, delete_all=everything, force=yes, dry_run=dry_run
    )


@run_app.command("list")
def run_list():
    """List live trainer processes started with training.ipc_enabled=true."""
    from cli.commands import PsCommand, PsParams

    PsCommand(console).execute(PsParams())


@run_app.command("status")
def run_status(
    run_id: str = typer.Argument(..., help="run_id from `run list` (prefix accepted)"),
    watch: bool = typer.Option(
        False, "--watch", help="Live-refresh instead of printing once"
    ),
    interval: float = typer.Option(
        1.0,
        "--interval",
        min=0.1,
        help="Seconds between refreshes with --watch",
    ),
    path: str | None = typer.Option(
        None, "--path", help="Dotted attribute path to fetch instead of the status view"
    ),
):
    """Inspect one live trainer's status view (or a specific attribute with --path)."""
    from cli.commands import AttachCommand, AttachParams

    AttachCommand(console).execute(
        AttachParams(run_id=run_id, watch=watch, interval=interval, path=path)
    )


_GENERATE = {
    "--scenario": POSITIONAL,
    "-s": POSITIONAL,
    "--sine-wave": ("--kind", "sine-wave"),
    "--upward-drift": ("--kind", "upward-drift"),
    "--samples-per_period": "--samples-per-period",
}

InputOption = Annotated[
    Path | None,
    typer.Option("--input", help="Source parquet file", show_default=False),
]
OutputOption = Annotated[
    Path | None,
    typer.Option(
        "--output",
        "-o",
        help="File (*.parquet) or directory to write to",
        show_default=False,
    ),
]


def _old_path_option(name: str, use: str):
    """An option replaced by --input or --output, which take a whole path."""
    return typer.Option(None, name, hidden=True, help=f"Deprecated, use {use}")


def _split_file(path: Path | None) -> tuple[str | None, str | None]:
    """Return (directory, file name); a path without a suffix is a directory."""
    if path is None:
        return None, None
    if path.suffix:
        return str(path.parent), path.name
    return str(path), None


def _data_locations(
    input_path: Path | None,
    output_path: Path | None,
    source_dir: str | None,
    source_file: str | None,
    output_dir: str | None,
    output_file: str | None,
) -> dict[str, str | None]:
    """Combine --input and --output with the options they replaced."""
    old = {
        "--source-dir": source_dir,
        "--source-file": source_file,
        "--output-dir": output_dir,
        "--output-file": output_file,
    }
    for name, value in old.items():
        if value is None:
            continue
        new = "--input" if name.startswith("--source") else "--output"
        if (input_path if new == "--input" else output_path) is not None:
            raise typer.BadParameter(f"Use {new} instead of {name}, not both.")
        warn_deprecated(name, new)
    input_dir, input_file = _split_file(input_path)
    new_output_dir, new_output_file = _split_file(output_path)
    return {
        "source_dir": input_dir or source_dir,
        "source_file": input_file or source_file,
        "output_dir": new_output_dir or output_dir,
        "output_file": new_output_file or output_file,
    }


def _generate(params, sine_wave=None, upward_drift=None) -> None:
    from cli.commands import DataGeneratorCommand, SineWaveParams, UpwardDriftParams

    DataGeneratorCommand(console).execute(
        params,
        sine_wave or SineWaveParams(),
        upward_drift or UpwardDriftParams(),
        params.start_date,
    )


@data_app.command("list", cls=renamed({"--list": (), "--source-dir": "--input"}))
def data_list(
    input_dir: Annotated[
        Path | None,
        typer.Option("--input", help="Directory to list", show_default=False),
    ] = None,
):
    """List the parquet files that `data generate` can sample from."""
    from cli.commands import DataGenerationParams

    _generate(
        DataGenerationParams(
            source_dir=str(input_dir) if input_dir else None, list_files=True
        )
    )


@data_app.command("copy", cls=renamed({"--copy": ()}))
def data_copy(
    input_path: InputOption = None,
    output_path: OutputOption = None,
    source_dir: str | None = _old_path_option("--source-dir", "--input"),
    source_file: str | None = _old_path_option("--source-file", "--input"),
    output_dir: str | None = _old_path_option("--output-dir", "--output"),
    output_file: str | None = _old_path_option("--output-file", "--output"),
):
    """Copy a parquet file without changing it."""
    from cli.commands import DataGenerationParams

    locations = _data_locations(
        input_path, output_path, source_dir, source_file, output_dir, output_file
    )
    _generate(DataGenerationParams(copy=True, **locations))


def _check_pullback_floor(value: float | None) -> float | None:
    """Reject a pullback floor outside (0, 1].

    The floor is a fraction of the running peak; above 1 every close is lifted
    over the peak and the series becomes a monotone ramp (#1934).
    """
    if value is not None and not 0 < value <= 1:
        raise typer.BadParameter(f"pullback floor must be in (0, 1], got {value}")
    return value


class SyntheticKind(StrEnum):
    """Patterns that can be generated without a config file."""

    SINE_WAVE = "sine-wave"
    UPWARD_DRIFT = "upward-drift"


@data_app.command("generate", cls=renamed(_GENERATE))
def data_generate(
    scenario: Annotated[
        str | None,
        typer.Argument(
            metavar="[SCENARIO]",
            help="Scenario or generator config (name or path) defining defaults",
            show_default=False,
        ),
    ] = None,
    kind: Annotated[
        SyntheticKind | None,
        typer.Option("--kind", help="Pattern to generate", show_default=False),
    ] = None,
    input_path: InputOption = None,
    output_path: OutputOption = None,
    source_dir: str | None = _old_path_option("--source-dir", "--input"),
    source_file: str | None = _old_path_option("--source-file", "--input"),
    output_dir: str | None = _old_path_option("--output-dir", "--output"),
    output_file: str | None = _old_path_option("--output-file", "--output"),
    start_date: str | None = typer.Option(
        None, "--start-date", help="First day to keep (YYYY-MM-DD)"
    ),
    end_date: str | None = typer.Option(
        None, "--end-date", help="Last day to keep, included (YYYY-MM-DD)"
    ),
    sample_size: int | None = typer.Option(
        None, "--sample-size", min=1, help="Number of rows to sample randomly"
    ),
    n_periods: int | None = typer.Option(
        None,
        "--n-periods",
        min=1,
        help="Number of sine wave periods",
        show_default=False,
    ),
    samples_per_period: int | None = typer.Option(
        None,
        "--samples-per-period",
        min=1,
        help="Samples per sine wave period",
        show_default=False,
    ),
    base_price: float | None = typer.Option(
        None, "--base-price", help="Base price level", show_default=False
    ),
    amplitude: float | None = typer.Option(
        None, "--amplitude", help="Sine wave amplitude", show_default=False
    ),
    trend_slope: float | None = typer.Option(
        None, "--trend-slope", help="Linear trend slope per step", show_default=False
    ),
    volatility: float | None = typer.Option(
        None, "--volatility", help="Random noise factor", show_default=False
    ),
    drift_samples: int | None = typer.Option(
        None,
        "--drift-samples",
        min=1,
        help="Number of samples for drift pattern",
        show_default=False,
    ),
    drift_rate: float | None = typer.Option(
        None, "--drift-rate", help="Exponential drift rate per step", show_default=False
    ),
    drift_volatility: float | None = typer.Option(
        None,
        "--drift-volatility",
        help="Volatility factor for drift pattern",
        show_default=False,
    ),
    drift_floor: float | None = typer.Option(
        None,
        "--drift-floor",
        callback=_check_pullback_floor,
        help="Pullback floor multiplier for drift pattern, in (0, 1]",
        show_default=False,
    ),
):
    """Generate synthetic price data from existing parquet files."""
    from cli.commands import DataGenerationParams, SineWaveParams, UpwardDriftParams

    # Create parameter objects
    params = DataGenerationParams(
        scenario=scenario,
        **_data_locations(
            input_path, output_path, source_dir, source_file, output_dir, output_file
        ),
        start_date=start_date,
        end_date=end_date,
        sample_size=sample_size,
    )

    sine_wave_params = SineWaveParams(
        enabled=kind == SyntheticKind.SINE_WAVE,
        n_periods=n_periods,
        samples_per_period=samples_per_period,
        base_price=base_price,
        amplitude=amplitude,
        trend_slope=trend_slope,
        volatility=volatility,
    )

    upward_drift_params = UpwardDriftParams(
        enabled=kind == SyntheticKind.UPWARD_DRIFT,
        base_price=base_price,
        drift_samples=drift_samples,
        drift_rate=drift_rate,
        drift_volatility=drift_volatility,
        drift_floor=drift_floor,
    )

    _generate(params, sine_wave_params, upward_drift_params)


@app.command(cls=renamed(SCENARIO, OVERRIDE, {"-n": "--name"}))
def train(
    config_file: ScenarioArgument = None,
    trials: int = typer.Option(
        1, "--trials", "-t", min=1, help="Number of trials to run (1 = single run)"
    ),
    experiment_name: str | None = typer.Option(
        None,
        "--name",
        help="MLflow experiment name (defaults to config's experiment_name)",
    ),
    config_override: OverrideOption = None,
    clear_cache: bool = typer.Option(
        False,
        "--clear-cache",
        help="Clear cached datasets and models before running experiments",
    ),
    from_checkpoint: Path | None = typer.Option(  # noqa: B008
        None,
        "--from-checkpoint",
        help="Path to checkpoint file to resume training from",
    ),
    from_last_checkpoint: bool = typer.Option(
        False,
        "--from-last-checkpoint",
        help="Resume from the most recent checkpoint for the experiment",
    ),
    additional_steps: int | None = typer.Option(
        None,
        "--additional-steps",
        min=1,
        help=(
            "Additional steps to train when resuming "
            "(requires --from-checkpoint or --from-last-checkpoint)"
        ),
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", hidden=True, help="Use the global option instead"
    ),
    log_regex: str | None = typer.Option(
        None,
        "--log-regex",
        hidden=True,
        help="Use the global option instead",
    ),
    interactive: bool = typer.Option(
        False, "--interactive", "-i", help="Ask setup questions before training starts"
    ),
):
    """Train trading agents (single run or multiple trials).

    Single run is the default. Use --trials > 1 to run multiple trials.
    You can resume single-run training from a checkpoint by providing
    --from-checkpoint flag.

    Examples:
        # Basic training
        python src/cli.py train

        # With custom config (full path or group/name shorthand)
        python src/cli.py train src/configs/scenarios/sine_wave/ppo_no_trend.yaml
        python src/cli.py train sine_wave/ppo_no_trend

        # Override config parameters
        python src/cli.py train sine_wave/ppo_no_trend --config-override training.max_steps=10000

        # Custom experiment name
        python src/cli.py train sine_wave/ppo_no_trend --name my_experiment

        # Multiple trials
        python src/cli.py train sine_wave/ppo_no_trend --trials 5

        # Resume from last checkpoint
        python src/cli.py train sine_wave/ppo_no_trend --from-last-checkpoint --additional-steps 5000

        # Resume from specific checkpoint
        python src/cli.py train sine_wave/ppo_no_trend --from-checkpoint logs/my_exp/my_exp_checkpoint_step_1000.pt --additional-steps 10000

        # Verbose logging
        python src/cli.py --verbose train sine_wave/ppo_no_trend

        # Interactive setup (guided prompts)
        python src/cli.py train --interactive
        python src/cli.py train sine_wave/ppo_no_trend --interactive
    """

    if verbose or log_regex:
        _configure_logging(
            verbose or _requested_logging["verbose"],
            log_regex or _requested_logging["log_regex"],
        )

    if additional_steps is not None and not (from_checkpoint or from_last_checkpoint):
        raise typer.BadParameter(
            "--additional-steps needs --from-checkpoint or --from-last-checkpoint."
        )

    if trials > 1:
        if from_checkpoint or from_last_checkpoint or additional_steps is not None:
            raise typer.BadParameter(
                "Checkpoint resume options are only supported for single-run training."
            )
        if interactive:
            raise typer.BadParameter(
                "--interactive is only supported for single-run training."
            )
        from cli.commands import ExperimentCommand, ExperimentParams

        params = ExperimentParams(
            experiment_name=experiment_name,
            n_trials=trials,
            config_file=Path(config_file) if config_file else None,
            clear_cache=clear_cache,
            config_overrides=config_override,
        )
        ExperimentCommand(console).execute(params)
        return

    from cli.commands import TrainingCommand, TrainingParams

    params = TrainingParams(
        config_file=Path(config_file) if config_file else None,
        config_overrides=config_override,
        experiment_name=experiment_name,
        from_checkpoint=from_checkpoint,
        from_last_checkpoint=from_last_checkpoint,
        additional_steps=additional_steps,
        interactive=interactive,
        clear_cache=clear_cache,
    )

    TrainingCommand(console).execute(params)


@app.command(
    cls=renamed(
        SCENARIO, OVERRIDE, {"--output-dir": "--output", "--data-path": "--input"}
    )
)
def evaluate(
    config_file: ScenarioArgument = None,
    checkpoint: Path | None = typer.Option(  # noqa: B008
        None,
        "--checkpoint",
        help=(
            "Path to a .pt checkpoint file. "
            "When omitted, the most recent checkpoint for the experiment is used."
        ),
    ),
    split: str = typer.Option(
        "all",
        "--split",
        "-s",
        help="Data split(s) to evaluate: train, val, test, or all",
    ),
    only: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--only",
        help=(
            "Components to run (repeatable): metrics, benchmarks, plots, stats. "
            "Default: all components."
        ),
    ),
    output_dir: Path = typer.Option(  # noqa: B008
        Path("./eval_results"),
        "--output",
        help="Directory to write results.json and plot PNGs",
    ),
    config_override: OverrideOption = None,
    tracking_uri: str | None = typer.Option(
        None,
        "--tracking-uri",
        help="MLflow tracking URI for logging results "
        "(default: the config's tracking.tracking_uri)",
    ),
    no_mlflow: bool = typer.Option(
        False,
        "--no-mlflow",
        help="Skip MLflow logging entirely (results only written to --output)",
    ),
    data_path: Path | None = typer.Option(  # noqa: B008
        None,
        "--input",
        help=(
            "Path to an arbitrary raw parquet file to evaluate on. "
            "When provided, --split is ignored and the feature pipeline from "
            "the scenario config is applied to this file before evaluation."
        ),
    ),
    save_rollout: bool = typer.Option(
        False,
        "--save-rollout",
        help=(
            "Save per-step rollout data (action, simple_return, cumulative_log_return) "
            "to <output>/<split>_rollout.parquet for offline plotting or analysis."
        ),
    ),
    save_trades: bool = typer.Option(
        False,
        "--save-trades",
        help=(
            "Export the broker trade log (one row per trade) to "
            "<output>/<split>_trades.csv. Useful for debugging execution quality."
        ),
    ),
    per_symbol: bool = typer.Option(
        False,
        "--per-symbol",
        help=(
            "For multi-symbol scenarios: evaluate each symbol independently and write "
            "artifacts to <output>/per_symbol/<SYMBOL>/. "
            "Without this flag, val/test evaluation of multi-symbol configs is refused; use --split train for the training split."
        ),
    ),
    experiment_name: str | None = typer.Option(
        None,
        "--name",
        help=(
            "Experiment name given to train --name; selects that run's latest "
            "checkpoint (defaults to the config's experiment_name)"
        ),
    ),
):
    """Evaluate a trained policy from a checkpoint without re-running training.

    Loads the experiment config to locate data and build the evaluation
    environment, then loads the actor from a checkpoint (auto-discovered
    from the config's log directory when --checkpoint is omitted).

    Results are written to --output as results.json + plot PNGs and are
    also logged to MLflow under the same experiment as the training run.
    Use --no-mlflow to skip MLflow logging.

    Examples:
        # Evaluate the latest checkpoint on train, val and test (default)
        python src/cli.py evaluate sine_wave/ppo_no_trend

        # Evaluate only one split
        python src/cli.py evaluate sine_wave/ppo_no_trend --split test

        # Only compute metrics and plots, skip benchmarks and stats
        python src/cli.py evaluate sine_wave/ppo_no_trend --only metrics --only plots

        # Use a specific checkpoint
        python src/cli.py evaluate sine_wave/ppo_no_trend \\
            --checkpoint logs/my_exp/my_exp_checkpoint_step_5000.pt

        # Skip MLflow, write results locally only
        python src/cli.py evaluate sine_wave/ppo_no_trend --no-mlflow

        # Use a remote MLflow server
        python src/cli.py evaluate sine_wave/ppo_no_trend \\
            --tracking-uri http://localhost:5000

        # Evaluate on an arbitrary parquet file (feature pipeline applied automatically)
        python src/cli.py evaluate pooled/td3_hft_lob_state_space_pooled_streaming_selected \\
            --checkpoint logs/my_exp/checkpoint.pt \\
            --input data/raw/stocks/daily/AAPL/AAPL_2026-03-10_raw_mbp-10_us_hours.parquet \\
            --no-mlflow

        # Evaluate each symbol independently (results in eval_results/per_symbol/<SYMBOL>/)
        python src/cli.py evaluate pooled/td3_hft_lob_state_space_pooled_streaming_selected \\
            --per-symbol --split test --no-mlflow
    """
    from cli.commands import EvaluateCommand, EvaluateParams

    params = EvaluateParams(
        config_file=Path(_require_scenario(config_file)),
        checkpoint=checkpoint,
        split=split,
        only=only or None,
        output_dir=output_dir,
        config_overrides=config_override,
        tracking_uri=tracking_uri,
        no_mlflow=no_mlflow,
        data_path=data_path,
        save_rollout=save_rollout,
        save_trades=save_trades,
        per_symbol=per_symbol,
        experiment_name=experiment_name,
    )
    EvaluateCommand(console).execute(params)


@result_app.command("collect", cls=renamed({"--output-dir": "--output"}))
def result_collect(
    algorithms: list[str] = typer.Option(  # noqa: B008
        ...,
        "--algorithm",
        "-a",
        help="Algorithm name (repeat for each, e.g. -a TD3 -a DDPG -a PPO)",
    ),
    dirs: list[str] = typer.Option(  # noqa: B008
        ...,
        "--dir",
        "-d",
        help="Path to eval_results directory for the corresponding algorithm (same order as --algorithm)",
    ),
    output_dir: Path = typer.Option(  # noqa: B008
        Path("masters_thesis_results"),
        "--output",
        "-o",
        help="Destination directory for aggregated thesis results",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Overwrite existing output"
    ),
) -> None:
    """Merge per-algorithm evaluation results into a single thesis results directory.

    Example:

        python src/cli.py result collect \\
            -a TD3 -d ./eval_results/td3 \\
            -a DDPG -d ./eval_results/ddpg \\
            -a PPO -d ./eval_results/ppo \\
            -o masters_thesis_results/
    """
    from cli.commands import CollectResultsCommand, CollectResultsParams

    params = CollectResultsParams(
        algorithms=algorithms,
        dirs=dirs,
        output_dir=output_dir,
        overwrite=overwrite,
    )
    CollectResultsCommand(console).execute(params)


@data_app.command("prepare", cls=renamed(_SCENARIO, OVERRIDE))
def data_prepare(
    scenario: ScenarioArgument = None,
    config_override: OverrideOption = None,
):
    """Materialise features and populate the data cache without training.

    Loads the experiment config, runs the full data-preparation pipeline
    (raw parquet → LOB filter → feature computation → memmap/parquet cache),
    then exits.  Run this once after changing hft_lob_features_all.yaml so
    that subsequent feature-research and train runs hit the cache immediately.
    """
    from logger import get_logger as _get_logger
    from trading_rl import ExperimentConfig
    from trading_rl.data_utils import build_prepared_dataset

    _log = _get_logger(__name__)
    console = Console()

    config_path = _find_scenario(_require_scenario(scenario))

    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
    )

    config = ExperimentConfig.load(config_path, overrides=config_override)
    console.print(f"[blue]Config loaded: {config_path}[/blue]")

    data_paths = getattr(config.data, "data_paths", None) or []
    val_data_paths = getattr(config.data, "val_data_paths", None) or []
    n_symbols = len({Path(p).name.split("_")[0] for p in data_paths})
    total_steps = n_symbols + len(data_paths) + len(val_data_paths)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}", justify="left"),
        BarColumn(),
        MofNCompleteColumn(),
        _HHMMSSElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Preparing data…", total=total_steps)

        def _on_step(label: str) -> None:
            progress.update(task, advance=1, description=label)

        dataset = build_prepared_dataset(config, _log, progress_callback=_on_step)

    console.print(
        f"[green]Done.[/green] "
        f"train={dataset.train_rows:,} val={len(dataset.val_df):,} "
        f"test={len(dataset.test_df):,} rows (val/test: eval-symbol frame), "
        f"{len(dataset.feature_columns)} feature columns"
    )


@data_app.command("preview", cls=renamed(_SCENARIO, OVERRIDE, {"--top": "--limit"}))
def data_preview(
    scenario: ScenarioArgument = None,
    config_override: OverrideOption = None,
    n_features: int = typer.Option(
        20, "--limit", "-n", min=0, help="Max feature rows to show in stats table"
    ),
    skip_rows: int | None = typer.Option(
        None,
        "--skip",
        min=0,
        help=(
            "Skip first N rows before computing feature stats. Omit to skip the "
            "auto-detected indicator warm-up; --skip 0 keeps every row."
        ),
    ),
    show_correlations: bool = typer.Option(
        False,
        "--corr",
        help="Show feature–reward correlation table (Pearson + Spearman)",
    ),
    export: bool = typer.Option(
        False, "--export", help="Export tables as CSV files to reports/peek/<scenario>/"
    ),
):
    """Show a summary of the prepared dataset for a scenario.

    Loads from cache when available (instant after `data prepare`).  Displays
    split sizes, date ranges, per-feature statistics, and memmap file inventory.
    """
    from cli.commands import PeekCommand, PeekParams

    PeekCommand(console).execute(
        PeekParams(
            scenario=_require_scenario(scenario),
            config_override=config_override,
            n_features=n_features,
            skip_rows=skip_rows,
            show_correlations=show_correlations,
            export=export,
        )
    )


@config_app.command("list", cls=renamed({"--top": "--limit", "-f": "--filter"}))
def config_list(
    n: int = typer.Option(20, "--limit", "-n", min=0, help="Number of configs to show"),
    search_dir: Path | None = typer.Option(  # noqa: B008
        None, "--dir", "-d", help="Directory to search (default: src/configs)"
    ),
    pattern: str | None = typer.Option(
        None, "--filter", help="Filter by substring in path"
    ),
) -> None:
    """List config YAML files sorted by most recently modified.

    Shows algorithm, reward type, and other key fields so you know which
    scenario to run next.
    """
    import yaml

    # Anchored at the package, not the cwd, as for the guardrail (#1655, #1950).
    base = search_dir or Path(__file__).resolve().parent / "configs"
    if not base.is_dir():
        raise typer.BadParameter(f"not a directory: {base}", param_hint="--dir")
    yamls = sorted(base.rglob("*.yaml"), key=lambda p: p.stat().st_mtime, reverse=True)

    if pattern:
        yamls = [p for p in yamls if pattern in str(p)]

    yamls = yamls[:n]

    tbl = Table(
        title=f"Recent configs (top {len(yamls)} of {base})",
        show_header=True,
        header_style="bold",
    )
    tbl.add_column("modified", style="dim")
    tbl.add_column("scenario")
    tbl.add_column("algorithm")
    tbl.add_column("reward")
    tbl.add_column("backend")

    for p in yamls:
        mtime = (
            datetime.fromtimestamp(p.stat().st_mtime, tz=UTC)
            .astimezone()
            .strftime("%m-%d %H:%M")
        )
        rel = p.relative_to(base)
        # For train.yaml show just the parent dir; strip leading scenarios/ prefix
        label = rel.parent if p.name == "train.yaml" else rel
        parts = label.parts
        scenario_label = (
            str(Path(*parts[1:])) if parts and parts[0] == "scenarios" else str(label)
        )
        try:
            with p.open() as f:
                cfg = yaml.safe_load(f) or {}
        except Exception:
            cfg = {}

        algorithm = (cfg.get("training") or {}).get("algorithm", "")
        reward = (cfg.get("env") or {}).get("reward_type", "")
        backend = (cfg.get("env") or {}).get("backend", "")
        tbl.add_row(mtime, scenario_label, algorithm, reward, backend)

    console.print(tbl)


@config_app.command("check", cls=renamed(_SCENARIO, OVERRIDE))
def config_check(
    scenario: ScenarioArgument = None,
    config_override: OverrideOption = None,
):
    """Validate experiment config, data dependencies, and feature wiring."""
    from cli.commands import ValidationCommand, ValidationParams

    ValidationCommand(console).execute(
        ValidationParams(scenario=scenario, config_overrides=config_override)
    )


_DATA_CHECK = {
    "--no-nan": "--no-nan-check",
    "--no-inf": "--no-inf-check",
    "--no-duplicates": "--no-duplicate-check",
    "--no-zero-variance": "--no-zero-variance-check",
    "--no-lob-deltas": "--no-lob-delta-check",
    "--no-temporal-order": "--no-temporal-order-check",
    "--no-overlap": "--no-overlap-check",
    "--no-sizes": "--no-size-check",
    "--verbose": "--details",
    "-v": "--details",
}


@data_app.command("check", cls=renamed(_SCENARIO, OVERRIDE, _DATA_CHECK))
def data_check(
    scenario: ScenarioArgument = None,
    config_override: OverrideOption = None,
    no_nan: bool = typer.Option(False, "--no-nan-check", help="Skip NaN check"),
    no_inf: bool = typer.Option(False, "--no-inf-check", help="Skip inf check"),
    no_duplicates: bool = typer.Option(
        False, "--no-duplicate-check", help="Skip duplicate index check"
    ),
    no_zero_variance: bool = typer.Option(
        False, "--no-zero-variance-check", help="Skip zero-variance feature check"
    ),
    no_lob_deltas: bool = typer.Option(
        False, "--no-lob-delta-check", help="Skip LOB delta check"
    ),
    no_temporal_order: bool = typer.Option(
        False, "--no-temporal-order-check", help="Skip temporal ordering check"
    ),
    no_overlap: bool = typer.Option(
        False, "--no-overlap-check", help="Skip index overlap / data-leakage check"
    ),
    no_sizes: bool = typer.Option(
        False, "--no-size-check", help="Skip split-size vs config check"
    ),
    lob_levels: int = typer.Option(
        5,
        "--lob-levels",
        min=1,
        help="Number of LOB levels to check for deltas",
    ),
    details: bool = typer.Option(
        False, "--details", help="Show description for each check"
    ),
    transpose: bool = typer.Option(
        False,
        "--transpose",
        "-t",
        help="Transpose data glimpse table (shows all columns)",
    ),
):
    """Validate the prepared dataset for a scenario using DataValidator."""
    from cli.commands import ValidateDataCommand, ValidateDataParams

    ValidateDataCommand(console).execute(
        ValidateDataParams(
            scenario=_require_scenario(scenario),
            config_override=config_override,
            check_nan=not no_nan,
            check_inf=not no_inf,
            check_duplicates=not no_duplicates,
            check_zero_variance=not no_zero_variance,
            check_lob_deltas=not no_lob_deltas,
            check_temporal_order=not no_temporal_order,
            check_overlap=not no_overlap,
            check_sizes=not no_sizes,
            lob_levels=lob_levels,
            verbose=details,
            transpose=transpose,
        )
    )


@guardrail_app.command("check", cls=renamed(_SCENARIO, OVERRIDE))
def guardrail_check(
    scenario: ScenarioArgument = None,
    config_override: OverrideOption = None,
    all_scenarios: bool = typer.Option(
        False,
        "--all",
        help="Check every scenario directory under src/configs/scenarios",
    ),
):
    """Run pre-flight config guardrails (parameter consistency checks).

    Checks training parameter relationships like sample_size vs buffer_size,
    sample_size vs init_rand_steps, and algorithm-specific constraints.
    Reports FATAL and WARN findings without running training.

    Use --all to validate every scenario in src/configs/scenarios at once.
    """
    if all_scenarios and scenario:
        raise typer.BadParameter("Give a SCENARIO or --all, not both.")

    from rich.markup import escape as _escape

    from trading_rl import ExperimentConfig
    from trading_rl.config_guardrails_checks import (
        Finding,
        Severity,
        check_config_guardrails,
    )

    def _check_one(config_path: Path) -> tuple[list, list, str]:
        """Return (fatals, warns, scenario_name) for a single config path."""
        command = "train" if config_path.is_dir() else None
        try:
            cfg = ExperimentConfig.load(
                config_path, command=command, overrides=config_override
            )
        except Exception as exc:
            # A config that does not load has not passed.
            load_error = Finding(
                severity=Severity.FATAL,
                parameter="config",
                message=f"Config does not load: {exc}",
                suggestion="Fix the config or the override, then check again.",
            )
            return [load_error], [], str(config_path)
        findings = check_config_guardrails(cfg)
        fatals = [f for f in findings if f.severity == Severity.FATAL]
        warns = [f for f in findings if f.severity == Severity.WARN]
        name = getattr(cfg, "experiment_name", None) or str(config_path)
        return fatals, warns, name

    def _print_findings(fatals: list, warns: list, scenario_name: str) -> None:
        tag = f"  [dim]{_escape(f'[{scenario_name}]')}[/dim]"
        if fatals:
            console.print(f"\n[bold red]FATAL ({len(fatals)})[/bold red]{tag}")
            for i, f in enumerate(fatals, 1):
                console.print(
                    f"  [cyan][{i}][/cyan] [yellow]{_escape(f.parameter)}[/yellow]"
                )
                console.print(f"       Problem: {_escape(f.message)}")
                console.print(f"       Fix:     [cyan]{_escape(f.suggestion)}[/cyan]")
        if warns:
            console.print(f"\n[bold yellow]WARN ({len(warns)})[/bold yellow]{tag}")
            for i, f in enumerate(warns, 1):
                console.print(
                    f"  [cyan][{i}][/cyan] [yellow]{_escape(f.parameter)}[/yellow]"
                )
                console.print(f"       Problem:    {_escape(f.message)}")
                console.print(
                    f"       Suggestion: [cyan]{_escape(f.suggestion)}[/cyan]"
                )

    if all_scenarios:
        # Resolved next to this file, not the cwd: from another directory the
        # relative path matched nothing and the gate passed unchecked (#1655).
        scenarios_root = Path(__file__).resolve().parent / "configs" / "scenarios"
        # Every directory that contains a train.yaml is a scenario
        scenario_dirs = sorted(p.parent for p in scenarios_root.rglob("train.yaml"))
        if not scenario_dirs:
            # Nothing checked is not a pass: a pre-flight gate must not succeed.
            console.print(
                f"[red]No scenarios found under {_escape(str(scenarios_root))}[/red]"
            )
            raise typer.Exit(1)

        console.print(f"Checking [bold]{len(scenario_dirs)}[/bold] scenario(s)...\n")
        passed = failed = warned = 0
        for sdir in scenario_dirs:
            fatals, warns, name = _check_one(sdir)
            rel = sdir.relative_to(scenarios_root)
            if fatals:
                console.print(f"[red][FAIL][/red] {_escape(str(rel))}")
                _print_findings(fatals, warns, name)
                failed += 1
            elif warns:
                console.print(f"[yellow][WARN][/yellow] {_escape(str(rel))}")
                _print_findings([], warns, name)
                warned += 1
            else:
                console.print(f"[green][PASS][/green] {_escape(str(rel))}")
                passed += 1

        console.print(
            f"\nSummary: "
            f"[green]passed={passed}[/green]  "
            f"[yellow]warned={warned}[/yellow]  "
            f"[{'red' if failed else 'green'}]failed={failed}[/{'red' if failed else 'green'}]"
        )
        if failed:
            raise typer.Exit(code=1)
        return

    if not scenario:
        raise typer.BadParameter("Give a SCENARIO or --all.")
    config_path = _find_scenario(scenario)

    fatals, warns, scenario_name = _check_one(config_path)

    if not fatals and not warns:
        console.print("[green]Guardrails passed — no issues found[/green]")
        return

    _print_findings(fatals, warns, scenario_name)

    if fatals:
        raise typer.Exit(code=1)


@feature_app.command(
    "select", cls=renamed({"--scenario": POSITIONAL, "--experiment-config": POSITIONAL})
)
def feature_select(
    scenario: ScenarioArgument = None,
    config_file: Annotated[
        Path | None,
        typer.Option(
            "--config",
            help="Feature research config YAML, instead of a SCENARIO",
            show_default=False,
        ),
    ] = None,
    config_override: OverrideOption = None,
):
    """Score features offline and select a shortlist."""
    from cli.commands import FeatureResearchCommand, FeatureResearchParams

    FeatureResearchCommand(console).execute(
        FeatureResearchParams(
            config_file=config_file,
            scenario=scenario,
            config_overrides=config_override,
        )
    )


@app.command()
def dashboard(
    port: int = typer.Option(5000, "--port", "-p", help="Port for MLflow UI"),
    host: str = typer.Option("localhost", "--host", help="Host for MLflow UI"),
    tracking_uri: str | None = typer.Option(
        None,
        "--tracking-uri",
        help="MLflow tracking URI (default sqlite:///mlflow.db)",
        show_default=False,
    ),
):
    """Launch MLflow UI for viewing experiments."""
    from cli.commands import DashboardCommand, DashboardParams

    params = DashboardParams(port=port, host=host, tracking_uri=tracking_uri)
    DashboardCommand(console, default_tracking_uri="sqlite:///mlflow.db").execute(
        params
    )


def _experiments(**options) -> None:
    from cli.commands import ExperimentsCommand, ExperimentsParams

    ExperimentsCommand(console).execute(ExperimentsParams(**options))


@experiment_app.command("list")
def experiment_list(tracking_uri: TrackingUriOption = None):
    """List MLflow experiments."""
    _experiments(tracking_uri=tracking_uri)


@experiment_app.command("remove", cls=renamed(_REMOVE))
def experiment_remove(
    pattern: PatternArgument = None,
    everything: AllOption = False,
    tracking_uri: TrackingUriOption = None,
    yes: YesOption = False,
    dry_run: DryRunOption = False,
):
    """Permanently delete MLflow experiments whose name matches PATTERN."""
    _require_selection(pattern, everything)
    _experiments(
        tracking_uri=tracking_uri,
        delete=pattern,
        delete_all=everything,
        force=yes,
        dry_run=dry_run,
    )


@experiment_app.command(
    "prune", cls=renamed({**_REMOVE, "--purge": (), "--delete-all": ()})
)
def experiment_prune(
    pattern: PatternArgument = None,
    tracking_uri: TrackingUriOption = None,
    yes: YesOption = False,
    dry_run: DryRunOption = False,
):
    """Erase experiments already deleted in MLflow (all, or those matching PATTERN).

    Requires a sqlite:/// tracking URI.
    """
    _experiments(
        tracking_uri=tracking_uri,
        delete=pattern,
        purge=True,
        force=yes,
        dry_run=dry_run,
    )


def _scenarios(**options) -> None:
    from cli.commands import ScenariosCommand, ScenariosParams

    ScenariosCommand(console).execute(ScenariosParams(**options))


@scenario_app.command("list")
def scenario_list():
    """List available scenario configurations."""
    _scenarios()


@scenario_app.command("remove", cls=renamed(_REMOVE))
def scenario_remove(
    pattern: PatternArgument = None,
    everything: AllOption = False,
    yes: YesOption = False,
    dry_run: DryRunOption = False,
):
    """Delete scenario configurations matching PATTERN."""
    _require_selection(pattern, everything)
    _scenarios(delete=pattern, delete_all=everything, force=yes, dry_run=dry_run)


ExperimentFilter = Annotated[
    str | None, typer.Option("--experiment", help="Filter experiments by regex")
]
PrefixOption = Annotated[
    str | None, typer.Option("--prefix", help="Only artifacts under this path prefix")
]
RunLimit = Annotated[
    int, typer.Option("--limit", "-n", min=1, help="Maximum runs per experiment")
]


def _artifacts(**options) -> None:
    from cli.commands import ArtifactsCommand, ArtifactsParams

    ArtifactsCommand(console).execute(ArtifactsParams(**options))


@artifact_app.command(
    "list", cls=renamed({"--run-id": POSITIONAL, "--max-runs": "--limit"})
)
def artifact_list(
    run_id: Annotated[
        str | None,
        typer.Argument(metavar="[RUN_ID]", help="Only the artifacts of this run"),
    ] = None,
    experiment: ExperimentFilter = None,
    prefix: PrefixOption = None,
    tracking_uri: TrackingUriOption = None,
    limit: RunLimit = 50,
):
    """List MLflow artifacts grouped by experiment and run."""
    _artifacts(
        run_id=run_id,
        experiment=experiment,
        prefix=prefix,
        tracking_uri=tracking_uri,
        max_runs=limit,
    )


@artifact_app.command("remove", cls=renamed(_REMOVE, {"--max-runs": "--limit"}))
def artifact_remove(
    pattern: PatternArgument = None,
    everything: AllOption = False,
    run_id: Annotated[
        str | None, typer.Option("--run-id", help="Only the artifacts of this run")
    ] = None,
    experiment: ExperimentFilter = None,
    prefix: PrefixOption = None,
    tracking_uri: TrackingUriOption = None,
    # Unlimited by default: removing from only the newest runs would silently
    # leave the artifacts of older runs behind.
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            "-n",
            min=1,
            help="Only the newest N runs per experiment (default: all runs)",
            show_default=False,
        ),
    ] = None,
    yes: YesOption = False,
    dry_run: DryRunOption = False,
):
    """Delete MLflow artifacts whose path matches PATTERN."""
    _require_selection(pattern, everything)
    _artifacts(
        run_id=run_id,
        experiment=experiment,
        prefix=prefix,
        tracking_uri=tracking_uri,
        max_runs=limit,
        delete=pattern,
        delete_all=everything,
        force=yes,
        dry_run=dry_run,
    )


if __name__ == "__main__":
    app()
