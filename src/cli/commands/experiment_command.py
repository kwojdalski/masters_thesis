"""Experiment command implementation."""

from dataclasses import dataclass
from pathlib import Path

import typer
from rich.progress import Progress, SpinnerColumn, TextColumn

from trading_rl.config import ExperimentConfig

from ..services import validate_experiment_config
from .base_command import BaseCommand


@dataclass
class ExperimentParams:
    """Parameters for running multiple experiments."""

    experiment_name: str | None = None
    n_trials: int = 5
    config_file: Path | None = None
    scenario: str | None = None
    config_overrides: list[str] | None = None
    clear_cache: bool = False

    def __post_init__(self) -> None:
        # range(n_trials) runs nothing for 0 or negatives yet reports success.
        # Checked here so the CLI and the MCP tool both reject it (#1433).
        if self.n_trials < 1:
            raise ValueError(f"n_trials must be >= 1, got {self.n_trials}")


class ExperimentCommand(BaseCommand):
    """Command for running multiple experiments with MLflow tracking."""

    def execute(self, params: ExperimentParams) -> None:
        """Execute multiple experiments."""
        try:
            # Load and configure experiments
            config = self._load_experiment_config(params)

            # Cleared after loading so the scenario's own cache dir is targeted.
            if params.clear_cache:
                self._clear_caches(config)
            base_seed = self.resolve_seed(config.seed)

            # Same fail-fast validation as a single `train` run (#1392).
            self._display_validation(validate_experiment_config(config))

            # Display experiment info
            self._display_experiment_info(config, params, base_seed)

            # Run experiments
            self._run_experiments_with_progress(config, params, base_seed)

        except Exception as e:
            self.handle_error(e, "Experiments")

    def _clear_caches(self, config) -> None:
        """Clear the feature cache the loaded config uses."""
        self.console.print("[blue]Clearing caches before experiments...[/blue]")
        from trading_rl.cache_utils import clear_configured_caches

        cleared = clear_configured_caches(config)
        self.console.print(
            f"[green]Caches cleared: {', '.join(cleared) or 'none'}[/green]"
        )

    def _load_experiment_config(self, params: ExperimentParams):
        """Load and configure experiment parameters."""
        # Validate that only one of config_file or scenario is provided
        if params.config_file and params.scenario:
            raise typer.BadParameter("Give a scenario or a config file, not both.")

        # Create config and override with CLI parameters
        if params.config_file:
            config = super()._load_experiment_config(
                params.config_file, command="train", overrides=params.config_overrides
            )
            self.console.print(
                f"[blue]Loaded config from file: {params.config_file}[/blue]"
            )
        elif params.scenario:
            config = super()._load_experiment_config(
                params.scenario, command="train", overrides=params.config_overrides
            )
            self.console.print(
                f"[blue]Loaded config from scenario: {params.scenario}[/blue]"
            )
        else:
            if params.config_overrides:
                raise typer.BadParameter("--config-override needs a SCENARIO.")
            config = ExperimentConfig()

        # Determine effective experiment name (CLI override wins, otherwise config file)
        effective_experiment_name = params.experiment_name or config.experiment_name
        config.experiment_name = effective_experiment_name

        return config

    def _display_experiment_info(
        self, config, params: ExperimentParams, base_seed: int
    ) -> None:
        """Display experiment configuration info."""
        self.console.print(
            f"[bold blue]Running {params.n_trials} experiments[/bold blue]"
        )
        self.console.print(f"Experiment: [green]{config.experiment_name}[/green]")

        self.console.print(
            f"[blue]Using base seed: {base_seed} (each trial will use seed+trial_number)[/blue]"
        )
        self.console.print(
            "[dim]Tracking losses, position changes, rewards, and all parameters in MLflow[/dim]"
        )

    def _run_experiments_with_progress(
        self, config, params: ExperimentParams, base_seed: int
    ) -> str:
        """Run experiments with progress tracking."""
        from trading_rl import run_multiple_experiments

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console,
        ) as progress:
            task = progress.add_task(
                f"Running 1/{params.n_trials} trials...", total=None
            )

            started = {"n": 0}
            interrupted: dict[str, int | None] = {"trial": None}

            def _on_trial_interrupted(trial_number: int) -> None:
                interrupted["trial"] = trial_number

            def _on_trial_start(trial_number: int, n_trials: int) -> None:
                started["n"] = trial_number + 1
                progress.update(
                    task, description=f"Running {trial_number + 1}/{n_trials} trials..."
                )

            try:
                # Run experiments with unified tracking (always plot positions)
                experiment_result = run_multiple_experiments(
                    n_trials=params.n_trials,
                    base_seed=base_seed,
                    custom_config=config,
                    experiment_name=config.experiment_name,
                    max_total_seconds=config.max_total_seconds,
                    on_trial_start=_on_trial_start,
                    on_trial_interrupted=_on_trial_interrupted,
                )
                progress.update(task, description="Experiments complete!")

                self._display_experiment_results(
                    experiment_result,
                    params.n_trials,
                    started["n"],
                    interrupted["trial"],
                )
                return experiment_result

            except Exception as e:
                progress.update(task, description="Experiments failed!")
                raise e

    def _display_experiment_results(
        self,
        experiment_result: str,
        n_trials: int,
        n_started: int | None = None,
        interrupted_trial: int | None = None,
    ) -> None:
        """Display experiment results.

        The sweep stops early on a time budget or Ctrl-C, so report the trials
        actually run rather than the requested count (#1295). An interrupted
        trial is only partially trained, so it is not counted as completed
        even when it was the last one started (#1491).
        """
        n_run = n_trials if n_started is None else n_started
        if interrupted_trial is not None:
            n_run = min(n_run, interrupted_trial)
            self.console.print(
                f"\n[bold yellow]Stopped early: ran {n_run} of {n_trials} "
                f"trials (trial {interrupted_trial + 1} interrupted)[/bold yellow]"
            )
        elif n_run < n_trials:
            self.console.print(
                f"\n[bold yellow]Stopped early: ran {n_run} of {n_trials} "
                "trials[/bold yellow]"
            )
        else:
            self.console.print("\n[bold green]All experiments completed![/bold green]")
        self.console.print(f"MLflow experiment: [green]{experiment_result}[/green]")
        self.console.print(f"Total trials: [green]{n_run}[/green]")
        self.console.print(
            "\n[dim]Check MLflow UI for detailed metrics and comparisons[/dim]"
        )
