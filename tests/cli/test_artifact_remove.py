"""``artifact remove`` scope and reporting."""

from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

import cli.commands
from cli.commands.artifacts_command import ArtifactsCommand, ArtifactsParams

_CLI_SCRIPT = Path(__file__).resolve().parents[2] / "src" / "cli.py"


@pytest.mark.parametrize(("extra", "expected"), [([], None), (["--limit", "7"], 7)])
def test_remove_covers_every_run_unless_limited(
    monkeypatch: pytest.MonkeyPatch, extra: list[str], expected: int | None
) -> None:
    seen = []
    monkeypatch.setattr(
        cli.commands.ArtifactsCommand,
        "execute",
        lambda self, params: seen.append(params.max_runs),
    )
    app = runpy.run_path(str(_CLI_SCRIPT))["app"]

    result = CliRunner().invoke(app, ["artifact", "remove", "--all", *extra])

    assert result.exit_code == 0, result.output
    assert seen == [expected]


def test_unsupported_scheme_is_not_reported_as_deleted() -> None:
    command = ArtifactsCommand(Console(record=True))
    client = object()  # no delete_artifacts

    done = command._delete_artifact_path(
        client, "run1", "a/b.txt", "s3://bucket/run1/artifacts"
    )

    assert done is False


def test_file_store_delete_reports_the_removed_file(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b.txt").write_text("x")
    command = ArtifactsCommand(Console(record=True))

    assert command._delete_artifact_path(object(), "run1", "a/b.txt", str(tmp_path))
    assert not (tmp_path / "a" / "b.txt").exists()


@pytest.mark.parametrize("command", ["list", "remove"])
@pytest.mark.parametrize("limit", ["0", "-1"])
def test_non_positive_limit_is_rejected(command: str, limit: str) -> None:
    """#1650: --limit 0 used to select every run on the server path."""
    app = runpy.run_path(str(_CLI_SCRIPT))["app"]
    argv = ["artifact", command, "--limit", limit]
    if command == "remove":
        argv.insert(2, "--all")

    result = CliRunner().invoke(app, argv)

    assert result.exit_code == 2, result.output


def test_params_reject_non_positive_max_runs() -> None:
    with pytest.raises(ValueError, match="max_runs"):
        ArtifactsParams(max_runs=0)


def test_file_store_list_reaches_fallback_newest_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1736: MlflowClient() raised for a file store before the fallback ran."""
    import time

    import mlflow

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    client = mlflow.MlflowClient((tmp_path / "mlruns").as_uri())
    exp = client.create_experiment("e")
    for i in range(3):
        run = client.create_run(exp, run_name=f"run{i}")
        note = tmp_path / "note.txt"
        note.write_text(str(i))
        client.log_artifact(run.info.run_id, str(note))
        client.set_terminated(run.info.run_id)
        time.sleep(0.01)
    client.delete_run(client.search_runs([exp], filter_string="")[-1].info.run_id)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "false")

    command = ArtifactsCommand(Console(record=True, width=200))
    # A plain path, not the file:// URI above: MLflow caches the opened store.
    command.execute(ArtifactsParams(tracking_uri=str(tmp_path / "mlruns"), max_runs=1))
    out = command.console.export_text()
    assert "Falling back" in out
    assert "(run2)" in out
    assert "run0" not in out and "run1" not in out

    runs = command._safe_list_runs_file_store(tmp_path / "mlruns", exp)
    assert [r["run_name"] for r in runs] == ["run2", "run1"]


def test_file_uri_is_decoded_for_listing_and_removal(tmp_path: Path) -> None:
    """#2088: ``%20`` in a file URI was looked up as a literal path."""
    root = tmp_path / "my runs"
    root.mkdir()
    (root / "b.txt").write_text("x")
    command = ArtifactsCommand(Console(record=True))

    listed = command._list_artifacts_file_store(root.as_uri(), None)
    assert [entry["path"] for entry in listed] == ["b.txt"]
    assert command._delete_artifact_path(object(), "run1", "b.txt", root.as_uri())
    assert not (root / "b.txt").exists()


class _OneRunClient:
    """One run in experiment ``exp_a`` holding a single artifact."""

    def __init__(self, artifact_uri: str, entry: SimpleNamespace) -> None:
        self._uri, self._entry = artifact_uri, entry

    def get_run(self, run_id: str) -> SimpleNamespace:
        info = SimpleNamespace(run_id=run_id, experiment_id="1", artifact_uri=self._uri)
        return SimpleNamespace(info=info, data=SimpleNamespace(tags={}))

    def get_experiment(self, _experiment_id: str) -> SimpleNamespace:
        return SimpleNamespace(name="exp_a")

    def search_runs(self, **_kwargs) -> list[SimpleNamespace]:
        return [self.get_run("run1")]

    def list_artifacts(self, _run_id: str, _path: str) -> list[SimpleNamespace]:
        return [self._entry]


def _entry(path: str, size: int | None = 1) -> SimpleNamespace:
    return SimpleNamespace(path=path, file_size=size, is_dir=False)


def test_conflicting_experiment_filter_spares_the_run(tmp_path: Path) -> None:
    """#2003: --run-id ignored --experiment."""
    (tmp_path / "b.txt").write_text("x")
    command = ArtifactsCommand(Console(record=True, width=200))
    client = _OneRunClient(str(tmp_path), _entry("b.txt"))

    def _remove(experiment: str) -> None:
        command._handle_single_run(
            client,
            None,
            ArtifactsParams(
                run_id="run1", experiment=experiment, delete_all=True, force=True
            ),
        )

    with pytest.raises(typer.Exit):
        _remove("exp_b")
    assert (tmp_path / "b.txt").exists()
    _remove("exp_a")
    assert not (tmp_path / "b.txt").exists()


def test_removal_prunes_only_the_folders_it_emptied(tmp_path: Path) -> None:
    """#2148: every empty folder of the artifact tree was removed."""
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "c.txt").write_text("x")
    (tmp_path / "unrelated").mkdir()
    command = ArtifactsCommand(Console(record=True))

    assert command._delete_artifact_path(object(), "run1", "a/b/c.txt", str(tmp_path))

    assert [p.name for p in tmp_path.rglob("*")] == ["unrelated"]


@pytest.mark.parametrize("run_id", ["run1", None])
def test_incomplete_removal_exits_nonzero(
    run_id: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2149: a partial removal was reported but returned success."""
    command = ArtifactsCommand(Console(record=True, width=200))
    client = _OneRunClient("s3://bucket/run1/artifacts", _entry("b.txt"))
    monkeypatch.setattr(
        command,
        "_safe_search_experiments",
        lambda _uri: ([{"experiment_id": "1", "name": "exp_a"}], False, None),
    )
    params = ArtifactsParams(run_id=run_id, delete_all=True, force=True)
    handler = command._handle_single_run if run_id else command._handle_all_experiments

    with pytest.raises(typer.Exit) as exc:
        handler(client, None, params)

    assert exc.value.exit_code == 1
    assert "Deleted 0 of 1" in command.console.export_text()


@pytest.mark.parametrize(("size", "shown"), [(0, "0.0 KB"), (None, "-")])
def test_zero_byte_artifact_has_a_known_size(size: int | None, shown: str) -> None:
    """#2186"""
    command = ArtifactsCommand(Console(record=True, width=200))
    client = _OneRunClient("", _entry("b.txt", size))

    command._handle_single_run(client, None, ArtifactsParams(run_id="run1"))

    [row] = [x for x in command.console.export_text().splitlines() if "b.txt" in x]
    assert shown in row
