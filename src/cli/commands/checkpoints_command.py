"""Checkpoints command — list and delete .pt checkpoint files."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import typer
from rich.table import Table

from trading_rl.evaluation.asset_meta import meta_path

from .base_command import BaseCommand


@dataclass
class CheckpointsParams:
    log_dir: Path
    delete: str | None = None
    delete_all: bool = False
    force: bool = False
    dry_run: bool = False


# Anchored on the checkpoint part: run names such as resumed_step_N also contain "_step_".
_STEP_IN_NAME = re.compile(r"checkpoint_(?:interrupt_)?step_(\d+)")


def _parse_checkpoint_step(filename: str) -> int | None:
    # Same rule as checkpoint_progress (periodic and interrupt names); not
    # imported because that module loads torch.
    match = _STEP_IN_NAME.search(filename)
    return int(match.group(1)) if match else None


def _final_checkpoint_meta(path: Path) -> tuple[str | None, int | None]:
    """(experiment name, trained steps) stored inside a final checkpoint.

    Final files are named after the MLflow run, so the name says nothing about
    the experiment. torch is imported here only, so listing periodic checkpoints
    stays light; an unreadable file just stays ungrouped.
    """
    try:
        import torch

        data = torch.load(path, weights_only=True, map_location="cpu")
        total = data.get("total_count")
        return (
            data.get("mlflow_experiment_name"),
            None if total is None else int(total),
        )
    except Exception:
        return None, None


def _buffer_dir(path: Path) -> Path:
    # Mirrors CheckpointManager.buffer_dir; importing it would load torch, which
    # this command deliberately avoids.
    return path.with_name(f"{path.stem}_buffer")


class CheckpointsCommand(BaseCommand):
    """List checkpoints grouped by experiment with size, mtime, and step."""

    def execute(self, params: CheckpointsParams) -> None:
        checkpoints: dict[str, list[dict[str, str]]] = {}
        checkpoint_paths: list[Path] = []

        if not params.log_dir.exists():
            self.console.print(f"[red]Log directory not found: {params.log_dir}[/red]")
            raise typer.Exit(1)

        for root, _dirs, files in os.walk(params.log_dir):
            for name in files:
                if not name.endswith(".pt") or "_checkpoint" not in name:
                    continue
                experiment = name.split("_checkpoint", 1)[0]
                path = Path(root) / name
                checkpoint_paths.append(path)
                stat = path.stat()
                size_kb = f"{stat.st_size / 1024:.1f} KB"
                modified = (
                    datetime.fromtimestamp(stat.st_mtime, tz=UTC)
                    .astimezone()
                    .strftime("%Y-%m-%d %H:%M:%S")
                )
                step = _parse_checkpoint_step(name)
                if step is None:
                    recorded, step = _final_checkpoint_meta(path)
                    experiment = recorded or experiment
                elif experiment != path.parent.name:
                    # A resumed run's final file is "{run_name}_checkpoint_step_N",
                    # the same shape as a periodic one, so only the recorded
                    # experiment tells them apart. Periodic files in the default
                    # log_dir (named after the experiment) skip the torch load.
                    recorded, _ = _final_checkpoint_meta(path)
                    experiment = recorded or experiment
                checkpoints.setdefault(experiment, []).append(
                    {
                        "path": str(path),
                        "size": size_kb,
                        "modified": modified,
                        "step": str(step) if step is not None else "-",
                    }
                )

        if not checkpoint_paths:
            self.console.print("[yellow]No checkpoints found.[/yellow]")
            raise typer.Exit(0)

        if params.delete_all or params.delete:
            pattern = re.compile(params.delete) if params.delete else None
            targets = [
                p
                for p in checkpoint_paths
                if params.delete_all or (pattern and pattern.search(p.name))
            ]
            if not targets:
                self.console.print(
                    "[yellow]No checkpoints matched for deletion.[/yellow]"
                )
                raise typer.Exit(0)
            if params.dry_run:
                self.console.print("[yellow]Dry run: checkpoints to delete[/yellow]")
                for path in targets:
                    self.console.print(f"  {path}")
                    if meta_path(path).is_file():
                        self.console.print(f"  {meta_path(path)}")
                    if _buffer_dir(path).is_dir():
                        self.console.print(f"  {_buffer_dir(path)}")
                raise typer.Exit(0)
            to_confirm = []
            for p in targets:
                to_confirm.append(str(p))
                if meta_path(p).is_file():
                    to_confirm.append(str(meta_path(p)))
                if _buffer_dir(p).is_dir():
                    to_confirm.append(str(_buffer_dir(p)))
            if not self._confirm_delete(to_confirm, params.force):
                self.console.print("[yellow]Deletion cancelled.[/yellow]")
                raise typer.Exit(0)
            failed = 0
            for path in targets:
                try:
                    # The replay buffer is the largest part of an off-policy run.
                    # It goes first: only a surviving .pt lets a rerun find it.
                    if _buffer_dir(path).is_dir():
                        shutil.rmtree(_buffer_dir(path))
                    # Provenance sidecar describes a file that no longer exists.
                    meta_path(path).unlink(missing_ok=True)
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    failed += 1
                    self.console.print(f"[red]Could not delete {path}: {exc}[/red]")
            if failed:
                self.console.print(
                    f"[yellow]Deleted {len(targets) - failed} of {len(targets)} "
                    "checkpoints.[/yellow]"
                )
                raise typer.Exit(1)
            self.console.print(f"[green]Deleted {len(targets)} checkpoints.[/green]")
            raise typer.Exit(0)

        for experiment, items in sorted(checkpoints.items()):
            table = Table(title=f"Experiment: {experiment}")
            table.add_column("Checkpoint")
            table.add_column("Step", justify="right")
            table.add_column("Size", justify="right")
            table.add_column("Modified", justify="right")
            for item in sorted(items, key=lambda x: x["path"]):
                table.add_row(
                    item["path"], item["step"], item["size"], item["modified"]
                )
            self.console.print(table)

    def _confirm_delete(self, items: list[str], force: bool) -> bool:
        if force:
            return True
        self.console.print("[yellow]Delete the following items?[/yellow]")
        for item in items:
            self.console.print(f"  {item}")
        return typer.confirm("Proceed with deletion?", default=False)
