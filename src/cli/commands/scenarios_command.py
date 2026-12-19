"""Scenarios command — list and delete scenario YAML configs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from .base_command import BaseCommand


@dataclass
class ScenariosParams:
    delete: str | None = None
    delete_all: bool = False
    force: bool = False
    dry_run: bool = False


# The files ExperimentConfig.load reads from a scenario directory.
_COMPONENT_STEMS = {"train", "evaluate", "experiment", "observation"}


def _scenario_name(path: Path, root: Path) -> str:
    """Name a config by its scenario: ``btc/td3`` for ``btc/td3/train.yaml``.

    Every scenario uses the same file names, so matching on those deleted the
    ``train.yaml`` of all scenarios or of none. Any other file is a scenario of
    its own: ``btc/flat`` for ``btc/flat.yaml``.
    """
    relative = path.relative_to(root)
    if relative.parent != Path() and path.stem in _COMPONENT_STEMS:
        return str(relative.parent)
    return str(relative.with_suffix(""))


def _scenario_pattern(config: dict[str, Any], config_file: Path) -> str:
    """Name the generator pattern a scenario's data comes from.

    Shipped scenarios name their generator config in ``data.data_config``
    rather than in a top-level ``data_generator`` section; reading only the
    latter listed every synthetic scenario as "N/A" (#1985).

    Args:
        config: Parsed scenario YAML.
        config_file: Path of that YAML, for resolving a relative data_config.

    Returns:
        The ``pattern_type``, or ``"N/A"`` for a scenario without a generator.
    """
    import yaml

    from trading_rl.config import REPO_ROOT

    generator = config.get("data_generator") or {}
    data_config = (config.get("data") or {}).get("data_config")
    if not generator and data_config:
        # Relative to the repo root in shipped scenarios; the cwd and the
        # scenario's own folder are accepted as in DataGeneratorCommand.
        candidate = Path(str(data_config))
        for path in (candidate, REPO_ROOT / candidate, config_file.parent / candidate):
            if path.is_file():
                with path.open("r", encoding="utf-8") as f:
                    generator = (yaml.safe_load(f) or {}).get("data_generator") or {}
                break
    return str(generator.get("pattern_type") or "N/A")


class ScenariosCommand(BaseCommand):
    """List available scenario configurations or delete them."""

    def execute(self, params: ScenariosParams) -> None:
        import yaml

        config_dir = Path("src/configs/scenarios")
        if not config_dir.exists():
            # The root is cwd-relative; outside the repo root (e.g. an MCP
            # server started elsewhere) a normal return read as "ok, nothing
            # there" (#1740). Fail like the checkpoints command does.
            self.console.print(
                "[red]Config directory not found: src/configs/scenarios "
                f"(cwd: {Path.cwd()}); run from the repository root.[/red]"
            )
            raise typer.Exit(1)

        config_files = sorted(config_dir.glob("**/*.yaml"))

        if not config_files:
            self.console.print("[yellow]No configuration files found[/yellow]")
            return

        if params.delete_all or params.delete:
            pattern = re.compile(params.delete) if params.delete else None
            targets = [
                f
                for f in config_files
                if params.delete_all
                or (pattern and pattern.search(_scenario_name(f, config_dir)))
            ]
            if not targets:
                self.console.print(
                    "[yellow]No scenarios matched for deletion.[/yellow]"
                )
                raise typer.Exit(0)
            if params.dry_run:
                self.console.print("[yellow]Dry run: scenarios to delete[/yellow]")
                for path in targets:
                    self.console.print(f"  {path}")
                raise typer.Exit(0)
            if not self._confirm_delete([str(f) for f in targets], params.force):
                self.console.print("[yellow]Deletion cancelled.[/yellow]")
                raise typer.Exit(0)
            for path in targets:
                path.unlink(missing_ok=True)
            names = {_scenario_name(f, config_dir) for f in targets}
            self.console.print(f"[green]Deleted {len(names)} scenarios.[/green]")
            raise typer.Exit(0)

        self.console.print(
            "[bold blue]Available Scenario Configurations:[/bold blue]\n"
        )
        # One entry per scenario: its directory holds train/evaluate/observation
        # YAMLs; list the train file (what the other commands derive from).
        by_scenario: dict[str, Path] = {}
        for config_file in config_files:
            name = _scenario_name(config_file, config_dir)
            if name not in by_scenario or config_file.stem == "train":
                by_scenario[name] = config_file
        for config_file in by_scenario.values():
            try:
                with config_file.open("r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}

                # YAMLs rarely set experiment_name; it is derived from the path.
                from trading_rl.config import _derive_experiment_name

                experiment_name = config.get(
                    "experiment_name", _derive_experiment_name(config_file)
                )
                algorithm = config.get("training", {}).get("algorithm", "N/A")
                data_path = config.get("data", {}).get("data_path", "N/A")
                pattern_type = _scenario_pattern(config, config_file)

                name = _scenario_name(config_file, config_dir)
                self.console.print(f"[green]{name}[/green] ({config_file.name}):")
                self.console.print(f"  Experiment: {experiment_name}")
                self.console.print(f"  Algorithm: {algorithm}")
                self.console.print(f"  Pattern: {pattern_type}")
                self.console.print(
                    f"  Data: {Path(data_path).name if data_path != 'N/A' else 'N/A'}"
                )
                self.console.print()

            except Exception as e:
                self.console.print(
                    f"[red]{config_file}[/red]: Error reading file ({e})"
                )
                self.console.print()

    def _confirm_delete(self, items: list[str], force: bool) -> bool:
        if force:
            return True
        self.console.print("[yellow]Delete the following items?[/yellow]")
        for item in items:
            self.console.print(f"  {item}")
        return typer.confirm("Proceed with deletion?", default=False)
