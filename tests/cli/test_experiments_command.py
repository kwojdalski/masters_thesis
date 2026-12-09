"""Regression tests for ``experiment remove`` (uses a temporary sqlite store)."""

from __future__ import annotations

import mlflow
import pytest
import typer
from rich.console import Console

from cli.commands.experiments_command import ExperimentsCommand, ExperimentsParams


@pytest.fixture
def store(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient(uri)
    old = client.create_experiment("foo_old")
    client.create_experiment("foo_new")
    client.delete_experiment(old)  # restorable, not listed by search_experiments
    yield uri
    mlflow.set_tracking_uri("sqlite:///:memory:")


def _names(uri):
    return {
        e.name
        for e in mlflow.MlflowClient(uri).search_experiments(
            view_type=mlflow.entities.ViewType.ALL
        )
    }


def test_remove_does_not_purge_unlisted_soft_deleted(store):
    ExperimentsCommand(Console()).execute(
        ExperimentsParams(tracking_uri=store, delete="foo", force=True)
    )
    names = _names(store)
    assert "foo_old" in names
    assert "foo_new" not in names


def test_non_sqlite_uri_fails_before_soft_delete(tmp_path):
    uri = f"file://{tmp_path / 'mlruns'}"
    client = mlflow.MlflowClient(uri)
    client.create_experiment("foo_new")
    with pytest.raises(typer.BadParameter):
        ExperimentsCommand(Console()).execute(
            ExperimentsParams(tracking_uri=uri, delete="foo", force=True)
        )
    assert [e.name for e in client.search_experiments()].count("foo_new") == 1


def test_purge_follows_mlflow_resolved_tracking_uri(store):
    # No --tracking-uri: MLflow resolves the store (env var / set_tracking_uri),
    # and the purge must open that same store, not ./mlflow.db.
    ExperimentsCommand(Console()).execute(ExperimentsParams(delete="foo", force=True))
    names = _names(store)
    assert "foo_new" not in names
    assert "foo_old" in names


def test_resolve_sqlite_path_uses_mlflow_uri(store, tmp_path):
    cmd = ExperimentsCommand(Console())
    assert cmd._resolve_sqlite_path(None) == str(tmp_path / "mlflow.db")
