"""Artifacts command — list and delete MLflow artifacts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer
from rich.table import Table

from ..services.mlflow_uri import (
    local_path,
    require_existing_store,
    resolve_tracking_uri,
    search_all_experiments,
)
from .base_command import BaseCommand


@dataclass
class ArtifactsParams:
    tracking_uri: str | None = None
    experiment: str | None = None
    run_id: str | None = None
    prefix: str | None = None
    delete: str | None = None
    delete_all: bool = False
    force: bool = False
    dry_run: bool = False
    max_runs: int | None = 50  # None: every run

    def __post_init__(self) -> None:
        # 0 would read as "no limit" on the server path but as "no run" on the
        # file-store path; a negative value crashes search_runs (#1650).
        if self.max_runs is not None and self.max_runs < 1:
            raise ValueError(f"max_runs must be >= 1 or None, got {self.max_runs}")


class ArtifactsCommand(BaseCommand):
    """List MLflow artifacts grouped by experiment and run."""

    def execute(self, params: ArtifactsParams) -> None:
        import mlflow
        from mlflow.tracking import MlflowClient

        # Explicit URI: never read or write mlflow's process-global tracking URI.
        params.tracking_uri = resolve_tracking_uri(params.tracking_uri)
        # Opening a missing sqlite store would create it and list it as empty.
        require_existing_store(params.tracking_uri)

        if params.run_id:
            try:
                client = MlflowClient(tracking_uri=params.tracking_uri)
            except Exception as exc:
                self.handle_error(exc, "artifact")
            self._handle_single_run(client, mlflow, params)
            return

        # The client is built only once the store is known to open: MLflow 3
        # refuses a ./mlruns file store in the constructor, which used to crash
        # before the file-store fallback below could run (#1736).
        self._handle_all_experiments(None, mlflow, params)

    def _handle_single_run(
        self, client: Any, mlflow: Any, params: ArtifactsParams
    ) -> None:
        run = client.get_run(params.run_id)
        experiment_obj = client.get_experiment(run.info.experiment_id)
        exp_name = experiment_obj.name if experiment_obj else run.info.experiment_id
        if params.experiment and not re.search(params.experiment, exp_name):
            self.console.print(
                f"[yellow]Run {params.run_id} is in experiment {exp_name}, which does "
                "not match the experiment filter.[/yellow]"
            )
            raise typer.Exit(0)
        artifacts_list = self._list_run_artifacts(client, params.run_id, params.prefix)
        if params.delete_all or params.delete:
            pattern = re.compile(params.delete) if params.delete else None
            targets = [
                entry
                for entry in artifacts_list
                if params.delete_all or (pattern and pattern.search(entry.path))
            ]
            if not targets:
                self.console.print(
                    "[yellow]No artifacts matched for deletion.[/yellow]"
                )
                raise typer.Exit(0)
            if params.dry_run:
                self.console.print("[yellow]Dry run: artifacts to delete[/yellow]")
                for entry in targets:
                    self.console.print(f"  {params.run_id}:{entry.path}")
                raise typer.Exit(0)
            if not self._confirm_delete(
                [f"{params.run_id}:{e.path}" for e in targets], params.force
            ):
                self.console.print("[yellow]Deletion cancelled.[/yellow]")
                raise typer.Exit(0)
            deleted = sum(
                self._delete_artifact_path(
                    client,
                    params.run_id,
                    entry.path,
                    getattr(run.info, "artifact_uri", None),
                )
                for entry in targets
            )
            if not self._report_deleted(deleted, len(targets)):
                raise typer.Exit(1)
            return
        self._print_run_artifacts(exp_name, run, artifacts_list)

    def _handle_all_experiments(
        self, client: Any | None, mlflow: Any, params: ArtifactsParams
    ) -> None:
        from mlflow.utils import get_results_from_paginated_fn

        experiments_list, file_store_fallback, mlruns_dir = (
            self._safe_search_experiments(params.tracking_uri)
        )
        if client is None and not file_store_fallback:
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=params.tracking_uri)
        exp_pattern = re.compile(params.experiment) if params.experiment else None
        targets = [
            exp
            for exp in experiments_list
            if not exp_pattern or exp_pattern.search(exp["name"])
        ]
        if not targets:
            self.console.print("[yellow]No experiments matched.[/yellow]")
            raise typer.Exit(0)

        delete_any = params.delete_all or params.delete
        exit_code = 0
        for exp in sorted(targets, key=lambda e: e["name"]):
            delete_targets = []
            if file_store_fallback:
                runs = self._safe_list_runs_file_store(mlruns_dir, exp["experiment_id"])
                if not runs:
                    self.console.print(
                        f"[yellow]No runs for experiment {exp['name']}.[/yellow]"
                    )
                    continue
                for run in runs[: params.max_runs]:
                    artifacts_list = self._list_artifacts_file_store(
                        run.get("artifact_uri"), params.prefix
                    )
                    if delete_any:
                        pattern = re.compile(params.delete) if params.delete else None
                        delete_targets.extend(
                            (run["run_id"], run.get("artifact_uri"), entry)
                            for entry in artifacts_list
                            if params.delete_all
                            or (pattern and pattern.search(entry["path"]))
                        )
                    else:
                        title = f"Run: {run['run_id']}"
                        if run.get("run_name"):
                            title += f" ({run['run_name']})"
                        table = Table(title=f"Experiment: {exp['name']} | {title}")
                        table.add_column("Artifact")
                        table.add_column("Size", justify="right")
                        if not artifacts_list:
                            self.console.print(
                                f"[yellow]No artifacts for run {run['run_id']}[/yellow]"
                            )
                        else:
                            for entry in sorted(
                                artifacts_list, key=lambda e: e["path"]
                            ):
                                size = (
                                    f"{entry['file_size'] / 1024:.1f} KB"
                                    if entry["file_size"]
                                    else "-"
                                )
                                table.add_row(entry["path"], size)
                            self.console.print(table)
            else:
                # Every page: one search_runs call returns at most 50,000 runs.
                runs = get_results_from_paginated_fn(
                    lambda size, token, exp_id=exp["experiment_id"]: client.search_runs(
                        experiment_ids=[exp_id],
                        max_results=size,
                        order_by=["start_time DESC"],
                        page_token=token,
                    ),
                    1000,
                    params.max_runs,
                )
                if not runs:
                    self.console.print(
                        f"[yellow]No runs for experiment {exp['name']}.[/yellow]"
                    )
                    continue
                for run in runs:
                    artifacts_list = self._list_run_artifacts(
                        client, run.info.run_id, params.prefix
                    )
                    if delete_any:
                        pattern = re.compile(params.delete) if params.delete else None
                        delete_targets.extend(
                            (run.info.run_id, None, entry)
                            for entry in artifacts_list
                            if params.delete_all
                            or (pattern and pattern.search(entry.path))
                        )
                    else:
                        self._print_run_artifacts(exp["name"], run, artifacts_list)
            if delete_any:
                if not delete_targets:
                    self.console.print(
                        "[yellow]No artifacts matched for deletion.[/yellow]"
                    )
                    continue
                if params.dry_run:
                    self.console.print("[yellow]Dry run: artifacts to delete[/yellow]")
                    for run_id_val, _artifact_uri, entry in delete_targets:
                        path = entry["path"] if isinstance(entry, dict) else entry.path
                        self.console.print(f"  {run_id_val}:{path}")
                    continue
                if not self._confirm_delete(
                    [
                        f"{rid}:{(e['path'] if isinstance(e, dict) else e.path)}"
                        for rid, _artifact_uri, e in delete_targets
                    ],
                    params.force,
                ):
                    self.console.print("[yellow]Deletion cancelled.[/yellow]")
                    raise typer.Exit(exit_code)
                deleted = 0
                for run_id_val, artifact_uri, entry in delete_targets:
                    if not artifact_uri:
                        run_info = client.get_run(run_id_val)
                        artifact_uri = getattr(run_info.info, "artifact_uri", None)
                    entry_path = (
                        entry["path"] if isinstance(entry, dict) else entry.path
                    )
                    deleted += self._delete_artifact_path(
                        client, run_id_val, entry_path, artifact_uri
                    )
                if not self._report_deleted(deleted, len(delete_targets)):
                    exit_code = 1
        if exit_code:
            raise typer.Exit(exit_code)

    def _report_deleted(self, deleted: int, requested: int) -> bool:
        """Print the outcome; False when some artifacts are still there."""
        if deleted == requested:
            self.console.print(f"[green]Deleted {deleted} artifacts.[/green]")
            return True
        self.console.print(
            f"[yellow]Deleted {deleted} of {requested} artifacts; the rest "
            "could not be removed (unsupported backend or already gone).[/yellow]"
        )
        return False

    def _print_run_artifacts(
        self, exp_name: str, run: Any, artifacts_list: list
    ) -> None:
        run_name = run.data.tags.get("mlflow.runName", "") if run else ""
        title = f"Run: {run.info.run_id}"
        if run_name:
            title += f" ({run_name})"
        table = Table(title=f"Experiment: {exp_name} | {title}")
        table.add_column("Artifact")
        table.add_column("Size", justify="right")
        if not artifacts_list:
            self.console.print(
                f"[yellow]No artifacts for run {run.info.run_id}[/yellow]"
            )
            return
        for entry in sorted(artifacts_list, key=lambda e: e.path):
            size = f"{entry.file_size / 1024:.1f} KB" if entry.file_size else "-"
            table.add_row(entry.path, size)
        self.console.print(table)

    def _list_run_artifacts(
        self, client: Any, run_id: str, prefix: str | None = None
    ) -> list:
        artifacts = []
        stack = [prefix or ""]
        while stack:
            path = stack.pop()
            for entry in client.list_artifacts(run_id, path):
                if entry.is_dir:
                    stack.append(entry.path)
                else:
                    artifacts.append(entry)
        return artifacts

    def _safe_search_experiments(
        self,
        tracking_uri: str | None = None,
    ) -> tuple[list[dict[str, str]], bool, Path | None]:
        import yaml
        from mlflow.tracking import MlflowClient

        uri = resolve_tracking_uri(tracking_uri)
        try:
            experiments_list = search_all_experiments(MlflowClient(tracking_uri=uri))
            return (
                [
                    {"experiment_id": exp.experiment_id, "name": exp.name}
                    for exp in experiments_list
                ],
                False,
                None,
            )
        except Exception as exc:  # pragma: no cover - fallback for malformed stores
            self.console.print(
                f"[yellow]Warning: failed to list experiments via MLflow ({exc}). "
                "Falling back to scanning the file store.[/yellow]"
            )

        base_path = local_path(uri)
        if base_path is None:
            self.console.print(
                "[red]Unable to recover experiments from non-file tracking URI.[/red]"
            )
            raise typer.Exit(1)

        mlruns_dir = base_path if base_path.name == "mlruns" else base_path / "mlruns"
        if not mlruns_dir.exists():
            self.console.print(f"[red]MLflow directory not found: {mlruns_dir}[/red]")
            raise typer.Exit(1)

        experiments = []
        for exp_dir in sorted(mlruns_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            meta_path = exp_dir / "meta.yaml"
            if not meta_path.exists():
                continue
            try:
                meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
                exp_id = meta.get("experiment_id")
                exp_name = meta.get("name")
                if exp_id and exp_name:
                    experiments.append({"experiment_id": exp_id, "name": exp_name})
            except Exception as e:
                self.logger.debug(
                    "skip unreadable experiment meta path={} err={}", meta_path, e
                )
                continue
        return experiments, True, mlruns_dir

    def _safe_list_runs_file_store(
        self, mlruns_dir: Path, experiment_id: str
    ) -> list[dict[str, str]]:
        import yaml

        runs = []
        exp_dir = mlruns_dir / experiment_id
        if not exp_dir.exists():
            return runs
        for run_dir in exp_dir.iterdir():
            if not run_dir.is_dir():
                continue
            meta_path = run_dir / "meta.yaml"
            if not meta_path.exists():
                continue
            try:
                meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
                run_id = meta.get("run_id") or meta.get("run_uuid")
                if not run_id:
                    continue
                # Match the server path, which lists active runs only (#1736).
                if meta.get("lifecycle_stage") == "deleted":
                    continue
                # A file store keeps the name as run_name in meta.yaml (and in
                # tags/mlflow.runName), not in a "tags" list (#1736).
                run_name = meta.get("run_name") or ""
                if not run_name:
                    tag_file = run_dir / "tags" / "mlflow.runName"
                    if tag_file.is_file():
                        run_name = tag_file.read_text(encoding="utf-8").strip()
                runs.append(
                    {
                        "run_id": run_id,
                        "run_name": run_name,
                        "artifact_uri": meta.get("artifact_uri"),
                        "start_time": meta.get("start_time") or 0,
                    }
                )
            except Exception as e:
                self.logger.debug(
                    "skip unreadable run meta path={} err={}", meta_path, e
                )
                continue
        # Newest first, like the server path's order_by, so --limit keeps the
        # most recent runs instead of whatever iterdir() yields (#1736).
        runs.sort(key=lambda r: r["start_time"], reverse=True)
        return runs

    def _list_artifacts_file_store(
        self, artifact_uri: str | None, prefix: str | None
    ) -> list[dict[str, str | int]]:
        artifact_root = local_path(artifact_uri)
        if artifact_root is None:
            return []
        scan_root = artifact_root / prefix if prefix else artifact_root
        if not scan_root.exists():
            return []
        artifacts = []
        for path in scan_root.rglob("*"):
            if path.is_dir():
                continue
            rel_path = path.relative_to(artifact_root)
            artifacts.append({"path": str(rel_path), "file_size": path.stat().st_size})
        return artifacts

    def _delete_artifacts_file_store(
        self, artifact_uri: str | None, entries: list[dict[str, str | int]]
    ) -> int:
        """Delete files under a local artifact root; returns how many were removed."""
        base_path = local_path(artifact_uri)
        if base_path is None:
            return 0
        removed = 0
        for entry in entries:
            path = base_path / entry["path"]
            if not path.exists():
                continue
            path.unlink()
            removed += 1
            # Only the folders this file sat in; other empty ones are not ours.
            for parent in path.relative_to(base_path).parents[:-1]:
                try:
                    (base_path / parent).rmdir()
                except OSError:
                    break
        return removed

    def _delete_artifact_path(
        self,
        client: Any,
        run_id: str,
        artifact_path: str,
        artifact_uri: str | None = None,
    ) -> bool:
        """Delete one artifact; False when nothing was actually removed."""
        import mlflow

        if hasattr(client, "delete_artifacts"):
            client.delete_artifacts(run_id, artifact_path)
            return True
        # No client means the file-store fallback: mlflow.artifacts would
        # resolve the run through the global tracking URI, not this store.
        if (
            client is not None
            and hasattr(mlflow, "artifacts")
            and hasattr(mlflow.artifacts, "delete_artifacts")
        ):
            mlflow.artifacts.delete_artifacts(run_id, artifact_path)
            return True
        if artifact_uri and self._delete_artifacts_file_store(
            artifact_uri, [{"path": artifact_path}]
        ):
            return True
        self.console.print(
            f"[yellow]Skipping delete for {run_id}:{artifact_path} "
            "(unsupported backend or artifact missing).[/yellow]"
        )
        return False

    def _confirm_delete(self, items: list[str], force: bool) -> bool:
        if force:
            return True
        self.console.print("[yellow]Delete the following items?[/yellow]")
        for item in items:
            self.console.print(f"  {item}")
        return typer.confirm("Proceed with deletion?", default=False)
