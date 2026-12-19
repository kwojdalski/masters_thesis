"""Regression tests for ``experiment remove`` (uses a temporary sqlite store)."""

from __future__ import annotations

import mlflow
import pytest
import typer
from rich.console import Console

from cli.commands.experiments_command import ExperimentsCommand, ExperimentsParams
from cli.services import mlflow_uri


@pytest.fixture
def store(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setattr(mlflow_uri, "_STARTUP_ENV_URI", uri)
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


def test_purge_removes_inputs_and_experiment_rows(tmp_path):
    """Purge left inputs, input_tags, experiment_tags and datasets behind (#1182)."""
    import sqlite3

    import pandas as pd

    db = tmp_path / "mlflow.db"
    uri = f"sqlite:///{db}"
    mlflow.set_tracking_uri(uri)
    try:
        client = mlflow.MlflowClient(uri)
        exp = client.create_experiment("gone", tags={"k": "v"})
        with mlflow.start_run(experiment_id=exp):
            mlflow.log_input(
                mlflow.data.from_pandas(pd.DataFrame({"a": [1]})), context="train"
            )
            mlflow.log_param("p", 1)
        client.delete_experiment(exp)

        con = sqlite3.connect(db)
        assert con.execute("SELECT COUNT(*) FROM inputs").fetchone()[0] > 0
        con.close()

        ExperimentsCommand(Console()).execute(
            ExperimentsParams(tracking_uri=uri, delete="gone", purge=True, force=True)
        )

        con = sqlite3.connect(db)
        for table, where in (
            ("inputs", "1=1"),
            ("input_tags", "1=1"),
            ("datasets", "1=1"),
            ("experiment_tags", f"experiment_id = {exp}"),
            ("runs", "1=1"),
            ("params", "1=1"),
        ):
            n = con.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}").fetchone()[0]  # noqa: S608
            assert n == 0, table
        con.close()
    finally:
        mlflow.set_tracking_uri("sqlite:///:memory:")


def test_default_uri_ignores_global_set_by_other_job(store, tmp_path):
    """A job flipping mlflow's global URI must not redirect default tool calls (#1349)."""
    other = f"sqlite:///{tmp_path / 'other.db'}"
    mlflow.MlflowClient(other).create_experiment("only_in_other")
    mlflow.set_tracking_uri(other)
    cmd = ExperimentsCommand(Console(record=True, width=120))
    cmd._list_experiments(None)
    out = cmd.console.export_text()
    assert "foo_new" in out
    assert "only_in_other" not in out
    assert mlflow.get_tracking_uri() == other  # not modified by the command


def test_list_shows_trashed_experiments(store):
    """#1742: list hid the trashed experiments that prune erases."""
    cmd = ExperimentsCommand(Console(record=True, width=120))
    cmd._list_experiments(store)
    out = cmd.console.export_text()
    assert "foo_new" in out
    assert any("foo_old" in line and "deleted" in line for line in out.splitlines())


def test_remove_deletes_run_artifacts(tmp_path, monkeypatch):
    """#1737: purge dropped DB rows but kept every run's artifact folder."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setattr(mlflow_uri, "_STARTUP_ENV_URI", uri)
    client = mlflow.MlflowClient(uri)
    exp = client.create_experiment(
        "h2_run", artifact_location=(tmp_path / "mlruns" / "x").as_uri()
    )
    run = client.create_run(exp)
    cfg = tmp_path / "effective_config_x.yaml"
    cfg.write_text("experiment_name: h2_run\n")
    client.log_artifact(run.info.run_id, str(cfg), "config")
    run_dir = tmp_path / "mlruns" / "x" / run.info.run_id
    assert (run_dir / "artifacts" / "config" / cfg.name).exists()

    ExperimentsCommand(Console()).execute(
        ExperimentsParams(tracking_uri=uri, delete="h2_run", force=True)
    )

    assert not run_dir.exists()
    assert not (tmp_path / "mlruns" / "x").exists()


@pytest.mark.parametrize("dry_run", [True, False])
def test_prune_missing_store_errors_without_creating_it(tmp_path, dry_run):
    """#1933: a mistyped sqlite path left a 0-byte database behind."""
    db = tmp_path / "typo.db"
    with pytest.raises(typer.BadParameter, match="not found"):
        ExperimentsCommand(Console()).execute(
            ExperimentsParams(
                tracking_uri=f"sqlite:///{db}", purge=True, dry_run=dry_run
            )
        )
    assert not db.exists()


def test_resolve_sqlite_path_drops_query_options(tmp_path):
    """#2005: ?timeout=30 became part of the file name."""
    db = tmp_path / "mlflow.db"
    db.touch()
    cmd = ExperimentsCommand(Console())
    assert cmd._resolve_sqlite_path(f"sqlite:///{db}?timeout=30") == str(db)


def test_purge_removes_logged_models_of_that_experiment_only(tmp_path):
    """#2014: logged_models rows outlived their experiment."""
    import sqlite3

    from mlflow.entities import LoggedModelOutput

    db = tmp_path / "mlflow.db"
    uri = f"sqlite:///{db}"
    client = mlflow.MlflowClient(uri)
    for name in ("gone", "kept"):
        exp = client.create_experiment(name, artifact_location=str(tmp_path / name))
        run = client.create_run(exp)
        model = client.create_logged_model(
            exp, name="m", source_run_id=run.info.run_id, tags={"k": "v"}
        )
        client.log_outputs(run.info.run_id, [LoggedModelOutput(model.model_id, 0)])
    client.delete_experiment(client.get_experiment_by_name("gone").experiment_id)

    ExperimentsCommand(Console()).execute(
        ExperimentsParams(tracking_uri=uri, delete="gone", purge=True, force=True)
    )

    con = sqlite3.connect(db)
    for table in ("logged_models", "logged_model_tags", "inputs", "runs"):
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608
        assert n == 1, table
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    con.close()
