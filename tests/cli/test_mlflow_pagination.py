"""The MLflow housekeeping commands follow every results page."""

from __future__ import annotations

from types import SimpleNamespace

import mlflow.tracking
import pytest
import typer
from mlflow.store.entities import PagedList
from rich.console import Console

from cli.commands.artifacts_command import ArtifactsCommand, ArtifactsParams
from cli.commands.experiments_command import ExperimentsCommand, ExperimentsParams


class _TwoPageClient:
    """Serves experiments and runs one per page, whatever size is asked for."""

    def __init__(self, tracking_uri: str | None = None) -> None:
        pass

    def search_experiments(self, page_token=None, **_kwargs) -> PagedList:
        n = int(page_token or 1)
        exp = SimpleNamespace(
            experiment_id=str(n), name=f"exp{n}", lifecycle_stage="active"
        )
        return PagedList([exp], token="2" if n == 1 else None)

    def search_runs(self, experiment_ids, page_token=None, **_kwargs) -> PagedList:
        n = int(page_token or 1)
        run = SimpleNamespace(
            info=SimpleNamespace(run_id=f"run{experiment_ids[0]}{n}"),
            data=SimpleNamespace(tags={}),
        )
        return PagedList([run], token="2" if n == 1 else None)

    def list_artifacts(self, run_id, path) -> list:
        return []


@pytest.fixture
def paged(monkeypatch, tmp_path) -> str:
    monkeypatch.setattr(mlflow.tracking, "MlflowClient", _TwoPageClient)
    db = tmp_path / "mlflow.db"
    db.touch()
    return f"sqlite:///{db}"


def test_experiment_list_and_remove_see_the_second_page(paged: str) -> None:
    """#2040"""
    console = Console(record=True, width=200)
    ExperimentsCommand(console).execute(ExperimentsParams(tracking_uri=paged))
    assert "exp2" in console.export_text()

    with pytest.raises(typer.Exit):
        ExperimentsCommand(console).execute(
            ExperimentsParams(tracking_uri=paged, delete="exp2", dry_run=True)
        )
    assert "exp2" in console.export_text()


@pytest.mark.parametrize(("limit", "older_seen"), [(None, True), (1, False)])
def test_artifacts_reach_every_experiment_and_run(
    paged: str, limit: int | None, older_seen: bool
) -> None:
    """#2037, #2038"""
    console = Console(record=True, width=200)
    ArtifactsCommand(console).execute(
        ArtifactsParams(tracking_uri=paged, experiment="exp2", max_runs=limit)
    )
    out = console.export_text()
    assert "run21" in out
    assert ("run22" in out) is older_seen
