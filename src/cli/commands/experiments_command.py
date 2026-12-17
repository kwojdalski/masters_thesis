"""Experiments command — list and delete MLflow experiments."""

from __future__ import annotations

import contextlib
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse
from urllib.request import url2pathname

import typer

from ..services.mlflow_uri import require_existing_store, resolve_tracking_uri
from .base_command import BaseCommand

if TYPE_CHECKING:
    pass


@dataclass
class ExperimentsParams:
    tracking_uri: str | None = None
    delete: str | None = None
    delete_all: bool = False
    purge: bool = False
    force: bool = False
    dry_run: bool = False


class ExperimentsCommand(BaseCommand):
    """List available MLflow experiments or permanently delete them."""

    def execute(self, params: ExperimentsParams) -> None:
        if params.purge:
            db_path = self._resolve_sqlite_path(params.tracking_uri)
            pattern = re.compile(params.delete) if params.delete else None
            self._purge_experiments_sqlite(
                db_path,
                pattern,
                params.delete_all or not params.delete,
                params.dry_run,
                params.force,
            )
            return

        # Opening a missing sqlite store would create it and list it as empty.
        require_existing_store(resolve_tracking_uri(params.tracking_uri))
        if not params.delete and not params.delete_all:
            self._list_experiments(params.tracking_uri)
            return

        from mlflow.tracking import MlflowClient

        uri = resolve_tracking_uri(params.tracking_uri)
        client = MlflowClient(tracking_uri=uri)
        experiments_list = client.search_experiments()
        pattern = re.compile(params.delete) if params.delete else None
        targets = [
            exp
            for exp in experiments_list
            if params.delete_all or (pattern and pattern.search(exp.name))
        ]
        if not targets:
            self.console.print("[yellow]No experiments matched for deletion.[/yellow]")
            raise typer.Exit(0)
        # Resolve before deleting anything so a non-sqlite URI cannot leave the
        # experiments soft-deleted but not purged.
        db_path = self._resolve_sqlite_path(uri)
        if params.dry_run:
            self.console.print(
                "[yellow]Dry run: experiments to permanently delete[/yellow]"
            )
            for exp in targets:
                self.console.print(f"  {exp.name}")
            raise typer.Exit(0)
        if not self._confirm_delete([exp.name for exp in targets], params.force):
            self.console.print("[yellow]Deletion cancelled.[/yellow]")
            raise typer.Exit(0)
        for exp in targets:
            client.delete_experiment(exp.experiment_id)
        # Purge only what the user confirmed; re-matching by pattern would also
        # wipe previously trashed (restorable) experiments they never listed.
        self._purge_experiments_sqlite(
            db_path,
            None,
            False,
            dry_run=False,
            force=True,
            experiment_ids={str(exp.experiment_id) for exp in targets},
        )

    def _list_experiments(self, tracking_uri: str | None) -> None:
        from mlflow.entities import ViewType
        from mlflow.tracking import MlflowClient
        from rich.table import Table

        # ALL, not the default ACTIVE_ONLY: trashed experiments are exactly what
        # `experiment prune` erases, so the list must show them (#1742).
        experiments_list = MlflowClient(
            tracking_uri=resolve_tracking_uri(tracking_uri)
        ).search_experiments(view_type=ViewType.ALL)
        if not experiments_list:
            self.console.print("[yellow]No experiments found.[/yellow]")
            return
        table = Table(title="MLflow Experiments")
        table.add_column("ID")
        table.add_column("Name")
        table.add_column("Lifecycle")
        for exp in experiments_list:
            table.add_row(exp.experiment_id, exp.name, exp.lifecycle_stage)
        self.console.print(table)

    def _resolve_sqlite_path(self, tracking_uri: str | None) -> str:
        # Same resolution the delete/list paths use, so the purge hits the
        # store that was trashed and never mlflow's mutable global URI.
        uri = resolve_tracking_uri(tracking_uri)
        if uri.startswith("sqlite:///"):
            db_path = uri[len("sqlite:///") :]
            # sqlite3.connect would create an empty file for a mistyped path,
            # which later commands then take for the store (#1933).
            if not Path(db_path).is_file():
                raise typer.BadParameter(f"Tracking store {db_path} not found")
            return db_path
        raise typer.BadParameter(
            f"Pruning only supports sqlite:/// tracking URIs, got: {uri}"
        )

    def _purge_experiments_sqlite(
        self,
        db_path: str,
        pattern: re.Pattern | None,
        delete_all: bool,
        dry_run: bool,
        force: bool,
        experiment_ids: set[str] | None = None,
    ) -> None:
        import sqlite3

        con = sqlite3.connect(db_path)
        rows = con.execute(
            "SELECT experiment_id, name FROM experiments WHERE lifecycle_stage = 'deleted'"
        ).fetchall()

        targets = [
            (exp_id, name)
            for exp_id, name in rows
            if (
                str(exp_id) in experiment_ids
                if experiment_ids is not None
                else delete_all or (pattern and pattern.search(name))
            )
        ]

        if not targets:
            self.console.print(
                "[yellow]No soft-deleted experiments matched. "
                "Use `experiment remove` for active ones.[/yellow]"
            )
            con.close()
            raise typer.Exit(0)

        if dry_run:
            self.console.print(
                "[yellow]Dry run: experiments to permanently delete[/yellow]"
            )
            for exp_id, name in targets:
                run_count = con.execute(
                    "SELECT COUNT(*) FROM runs WHERE experiment_id = ?", (exp_id,)
                ).fetchone()[0]
                self.console.print(f"  [{exp_id}] {name}  ({run_count} run(s))")
            con.close()
            raise typer.Exit(0)

        labels = [f"[{exp_id}] {name}" for exp_id, name in targets]
        self.console.print(
            "[bold red]This will PERMANENTLY remove the following experiments "
            "and all their runs from the database:[/bold red]"
        )
        for label in labels:
            self.console.print(f"  {label}")

        if not self._confirm_delete(labels, force):
            self.console.print("[yellow]Purge cancelled.[/yellow]")
            con.close()
            raise typer.Exit(0)

        existing = {
            r[0]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }

        def _delete(table: str, where: str, args: tuple) -> None:
            # Tables differ between MLflow schema versions; a missing one is
            # skipped, but any other error must surface rather than leave orphans.
            if table in existing:
                con.execute(f"DELETE FROM {table} WHERE {where}", args)  # noqa: S608

        n_purged = 0
        # Collected before the rows go: like `mlflow gc`, a permanent delete
        # must also drop the runs' artifacts. SQLite reuses the experiment id,
        # so leftovers would show up under the next experiment's mlruns/<id>/
        # and be read as live configs by the thesis export (#1737).
        run_artifacts: list[tuple[str, str | None]] = []
        exp_locations: list[str | None] = []
        for exp_id, _name in targets:
            runs = con.execute(
                "SELECT run_uuid, artifact_uri FROM runs WHERE experiment_id = ?",
                (exp_id,),
            ).fetchall()
            run_artifacts.extend(runs)
            loc = con.execute(
                "SELECT artifact_location FROM experiments WHERE experiment_id = ?",
                (exp_id,),
            ).fetchone()
            exp_locations.append(loc[0] if loc else None)
            for run_uuid, _uri in runs:
                for tbl in ("params", "metrics", "latest_metrics", "tags"):
                    _delete(tbl, "run_uuid = ?", (run_uuid,))
                # inputs link a run (destination) to a dataset; they have no
                # run_uuid column, and input_tags hang off input_uuid.
                if "inputs" in existing:
                    _delete(
                        "input_tags",
                        "input_uuid IN (SELECT input_uuid FROM inputs "
                        "WHERE destination_type = 'RUN' AND destination_id = ?)",
                        (run_uuid,),
                    )
                    _delete(
                        "inputs",
                        "destination_type = 'RUN' AND destination_id = ?",
                        (run_uuid,),
                    )
                _delete("runs", "run_uuid = ?", (run_uuid,))
            # Experiment ids are reused by SQLite, so a new experiment would
            # inherit leftover tags and datasets.
            _delete("experiment_tags", "experiment_id = ?", (exp_id,))
            _delete("datasets", "experiment_id = ?", (exp_id,))
            _delete("experiments", "experiment_id = ?", (exp_id,))
            n_purged += 1

        con.commit()
        con.close()
        n_removed = _remove_artifact_dirs(run_artifacts, exp_locations)
        self.console.print(
            f"[green]Permanently deleted {n_purged} experiment(s) "
            f"and {n_removed} local run artifact folder(s).[/green]"
        )

    def _confirm_delete(self, items: list[str], force: bool) -> bool:
        if force:
            return True
        self.console.print("[yellow]Delete the following items?[/yellow]")
        for item in items:
            self.console.print(f"  {item}")
        return typer.confirm("Proceed with deletion?", default=False)


def _local_path(uri: str | None) -> Path | None:
    """Filesystem path of a ``file:`` or plain-path URI, else None."""
    if not uri:
        return None
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return Path(url2pathname(parsed.path))
    if parsed.scheme == "" or len(parsed.scheme) == 1:  # plain or Windows drive
        return Path(uri)
    return None


def _remove_artifact_dirs(
    run_artifacts: list[tuple[str, str | None]], exp_locations: list[str | None]
) -> int:
    """Delete the local artifact folders of purged runs.

    Only ``<location>/<run_id>/artifacts`` folders are removed, so a malformed
    URI cannot delete anything outside a run's own folder. Remote artifact
    stores are left alone. The run folder and the experiment folder are
    removed too once empty.

    Args:
        run_artifacts: ``(run_uuid, artifact_uri)`` of every purged run.
        exp_locations: ``artifact_location`` of every purged experiment.

    Returns:
        Number of artifact folders removed.
    """
    removed = 0
    for run_uuid, uri in run_artifacts:
        path = _local_path(uri)
        if path is None or path.name != "artifacts" or path.parent.name != run_uuid:
            continue
        if path.is_dir():
            shutil.rmtree(path)
            removed += 1
        # rmdir only succeeds on an empty folder; anything else is kept.
        with contextlib.suppress(OSError):
            path.parent.rmdir()
    for location in exp_locations:
        path = _local_path(location)
        if path is not None:
            with contextlib.suppress(OSError):
                path.rmdir()
    return removed
