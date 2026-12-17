"""Guards the contract that lets one export command work everywhere.

The registry exists so ``uv run thesis-export`` can run on a machine holding
the MLflow store and the prepared data, and on CI, which has neither. That
only holds if two things stay true: a stage whose inputs are absent is
skipped rather than failed, and the stages that read the snapshot run after
the ones that write it. Both are easy to break by adding a stage without
thinking about where it can run, so they are asserted here.
"""

from __future__ import annotations

import sys
from pathlib import Path

from masters_thesis.export import stages as _stages  # noqa: F401  (registers stages)
from masters_thesis.export.registry import (
    Requirement,
    Stage,
    ThesisExportRegistry,
)


def test_stages_are_registered() -> None:
    names = ThesisExportRegistry.names()
    assert "eval" in names
    assert "value-macros" in names


def test_snapshot_consumers_run_after_producers() -> None:
    """A stage reading the snapshot must not run before one writing it."""
    by_name = {s.name: s for s in ThesisExportRegistry.stages()}
    producers = [s for s in by_name.values() if Requirement.SNAPSHOT not in s.requires]
    consumers = [s for s in by_name.values() if Requirement.SNAPSHOT in s.requires]
    assert consumers, "expected at least one snapshot-derived stage"
    assert max(p.order for p in producers) < min(c.order for c in consumers)


def test_absent_requirement_skips_rather_than_fails(tmp_path: Path) -> None:
    """The CI case: no mlruns/, no data/ -- the stage must skip, not fail.

    A failure here would break the published build, since the render's
    pre-render hook calls this runner.
    """
    stage = Stage(
        name="needs-everything",
        description="test double",
        command=("false",),  # would fail if it were ever executed
        requires=frozenset({Requirement.MLFLOW, Requirement.PREPARED_DATA}),
    )
    result = stage.run(repo_root=tmp_path)
    assert result.status == "skipped"
    assert result.ok
    assert "mlflow" in result.detail


def test_satisfied_requirement_runs_the_command(tmp_path: Path) -> None:
    (tmp_path / "thesis" / "qmd" / "results").mkdir(parents=True)
    stage = Stage(
        name="snapshot-only",
        description="test double",
        command=("true",),
        requires=frozenset({Requirement.SNAPSHOT}),
    )
    assert stage.run(repo_root=tmp_path).status == "ok"


def test_failing_command_is_reported_as_failed(tmp_path: Path) -> None:
    (tmp_path / "thesis" / "qmd" / "results").mkdir(parents=True)
    stage = Stage(
        name="broken",
        description="test double",
        command=("false",),
        requires=frozenset({Requirement.SNAPSHOT}),
    )
    result = stage.run(repo_root=tmp_path)
    assert result.status == "failed"
    assert not result.ok


def test_duplicate_registration_is_rejected() -> None:
    existing = ThesisExportRegistry.stages()[0]
    try:
        ThesisExportRegistry.register(existing)
    except ValueError as exc:
        assert existing.name in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected duplicate registration to raise")


def test_peek_runs_before_the_stages_that_recompute_its_files() -> None:
    """peek copies correlations.csv / feature_stats.csv; two stages recompute them.

    export_peek_to_thesis.py copies four files out of the gitignored
    reports/peek/ scratch, two of which -- correlations.csv and
    feature_stats.csv -- are also written, from the memmaps, by the
    feature-correlations and feature-stats stages. Whichever runs last wins.
    The computed pair is authoritative (the checked-in correlations.csv is
    2,370 bytes against the scratch copy's 740), so peek has to run first.

    At equal order the tie breaks alphabetically and "peek" sorts after both
    "feature-correlations" and "feature-stats", which would silently publish
    stale scratch. Hence the explicit lower order, guarded here.
    """
    by_name = {s.name: s for s in ThesisExportRegistry.stages()}
    peek = by_name["peek"]
    for recomputes in ("feature-correlations", "feature-stats"):
        assert peek.order < by_name[recomputes].order, (
            f"peek must run before {recomputes}, or its copy of that file "
            "overwrites the freshly computed one"
        )


def test_eval_stage_needs_experiment_output_not_mlflow(tmp_path: Path) -> None:
    """Issue #1028: the eval exporter reads results.json, never MLflow."""
    from trading_rl.config import EXPERIMENT_OUTPUT_DIR

    eval_stage = next(s for s in ThesisExportRegistry.stages() if s.name == "eval")
    assert eval_stage.requires == frozenset({Requirement.EXPERIMENT_OUTPUT})

    assert not Requirement.EXPERIMENT_OUTPUT.satisfied(tmp_path)
    run_dir = tmp_path / EXPERIMENT_OUTPUT_DIR / "td3_x"
    run_dir.mkdir(parents=True)
    assert not Requirement.EXPERIMENT_OUTPUT.satisfied(tmp_path)
    (run_dir / "results.json").write_text("{}")
    assert Requirement.EXPERIMENT_OUTPUT.satisfied(tmp_path)


def test_eval_stage_runs_on_seed_sweep_only_output(tmp_path: Path) -> None:
    """#1787: a sweep dir with only seed_*/results.json satisfies the gate."""
    from trading_rl.config import EXPERIMENT_OUTPUT_DIR

    sweep_dir = tmp_path / EXPERIMENT_OUTPUT_DIR / "td3_sweep"
    for seed in (1, 2, 3):
        (sweep_dir / f"seed_{seed}").mkdir(parents=True)
        (sweep_dir / f"seed_{seed}" / "results.json").write_text("{}")
    assert Requirement.EXPERIMENT_OUTPUT.satisfied(tmp_path)


def test_dataset_stages_are_gated_on_the_tree_they_read(tmp_path: Path) -> None:
    """X18: prepared parquet alone must not run the memmap/raw-data stages."""
    (tmp_path / "data" / "prepared").mkdir(parents=True)
    for name in ("feature-stats", "feature-correlations", "tick-breakeven"):
        assert ThesisExportRegistry.get(name).run(repo_root=tmp_path).status == (
            "skipped"
        )
    # The feature stages need the scenario's own shard dir, not just data/memmap.
    (tmp_path / "data" / "memmap" / "pooled_daily_6sym_selected").mkdir(parents=True)
    assert ThesisExportRegistry.get("feature-stats").missing(tmp_path) == []
    assert ThesisExportRegistry.get("tick-breakeven").missing(tmp_path) == [
        Requirement.RAW_DATA
    ]


def test_dry_run_reports_runnable_stage_as_would_run(tmp_path: Path) -> None:
    """X24: a runnable stage in a dry run is not a skip for --strict."""
    (tmp_path / "thesis" / "qmd" / "results").mkdir(parents=True)
    stage = Stage(
        name="snapshot-only",
        description="test double",
        command=("false",),  # must not execute in a dry run
        requires=frozenset({Requirement.SNAPSHOT}),
    )
    result = stage.run(repo_root=tmp_path, dry_run=True)
    assert result.status == "would-run"
    assert result.ok


def test_dry_run_strict_exits_zero_when_everything_is_runnable(monkeypatch) -> None:
    from typer.testing import CliRunner

    from masters_thesis import export

    monkeypatch.setattr(Requirement, "satisfied", lambda self, repo_root=None: True)
    # Peek stages also check their own scenario directory (#1506).
    monkeypatch.setattr(
        "masters_thesis.export.registry.Stage._requirement_met",
        lambda self, req, repo_root: True,
    )
    result = CliRunner().invoke(export.app, ["--dry-run", "--strict"])
    assert result.exit_code == 0, result.output
    assert "would run" in result.output


def test_peek_stage_copies_only_the_files_it_owns() -> None:
    """The scratch feature tables come from the staging frame (#1180)."""
    command = {s.name: s for s in ThesisExportRegistry.stages()}["peek"].command
    files = command[command.index("--files") + 1 :]
    assert set(files) == {"splits.json", "raw_file_inventory.json"}


def test_peek_stage_skips_when_only_another_scenarios_scratch_exists(tmp_path):
    """#1506: reports/peek/ is shared; a stage needs its own scenario dir."""
    from masters_thesis.export.registry import ThesisExportRegistry

    (tmp_path / "reports" / "peek" / "other").mkdir(parents=True)
    for name in ("peek", "peek-inventory"):
        stage = ThesisExportRegistry.get(name)
        result = stage.run(tmp_path, dry_run=True)
        assert result.status == "skipped", (name, result)

    stage = ThesisExportRegistry.get("peek")
    (tmp_path / "reports" / "peek" / stage.peek_dir).mkdir()
    assert stage.run(tmp_path, dry_run=True).status == "would-run"


def test_data_and_mlflow_stages_skip_when_specific_inputs_absent(tmp_path, monkeypatch):
    """#1527: coarse directory existence must not make a stage runnable."""
    import sqlite3

    import trading_rl.config as trl_config
    from masters_thesis.export.registry import ThesisExportRegistry

    # The store is <repo_root>/mlflow.db when MLFLOW_TRACKING_URI is unset;
    # conftest points it at a hermetic store instead (#1949).
    monkeypatch.setattr(trl_config, "DEFAULT_TRACKING_URI", "sqlite:///mlflow.db")

    (tmp_path / "data" / "memmap" / "other").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "stocks" / "daily" / "AAPL").mkdir(parents=True)
    (tmp_path / "mlruns").mkdir()
    conn = sqlite3.connect(tmp_path / "mlflow.db")
    conn.execute("CREATE TABLE experiments (name TEXT, lifecycle_stage TEXT)")
    conn.execute("INSERT INTO experiments VALUES ('unrelated', 'active')")
    conn.commit()
    conn.close()
    names = (
        "feature-stats",
        "feature-correlations",
        "tick-breakeven",
        "algo-comparison-plots",
        "rollout-plots",
    )
    for name in names:
        stage = ThesisExportRegistry.get(name)
        assert stage.run(tmp_path, dry_run=True).status == "skipped", name

    # Supplying the specific inputs makes each stage runnable.
    for name in names:
        stage = ThesisExportRegistry.get(name)
        for rel in stage.input_paths:
            path = tmp_path / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.mkdir(exist_ok=True) if "." not in path.name else path.touch()
        if stage.mlflow_experiment:
            conn = sqlite3.connect(tmp_path / "mlflow.db")
            conn.execute(
                "INSERT INTO experiments VALUES (?, 'active')",
                (stage.mlflow_experiment,),
            )
            conn.commit()
            conn.close()
        assert stage.run(tmp_path, dry_run=True).status == "would-run", name


def test_failed_stage_detail_ignores_trailing_warnings(tmp_path):
    from masters_thesis.export.registry import Stage

    code = (
        "import sys; sys.stderr.write('error: no run found\\n'); "
        "sys.stderr.write('ResourceWarning: unclosed db\\n'); sys.exit(1)"
    )
    stage = Stage(name="x", description="", command=(sys.executable, "-c", code))
    result = stage.run(tmp_path)
    assert result.status == "failed"
    assert result.detail == "error: no run found"


def _store_with_experiment(db: Path, name: str) -> None:
    import sqlite3

    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE experiments (name TEXT, lifecycle_stage TEXT)")
        conn.execute("INSERT INTO experiments VALUES (?, 'active')", (name,))


def test_mlflow_requirement_honors_tracking_uri_env(
    tmp_path: Path, monkeypatch
) -> None:
    """#1949: export stages must read the store train/evaluate log to."""
    import trading_rl.config as trl_config
    from masters_thesis.export.registry import _mlflow_has_experiment

    repo = tmp_path / "repo"
    (repo / "mlruns").mkdir(parents=True)
    store = tmp_path / "elsewhere" / "mlflow.db"
    _store_with_experiment(store, "sine_ppo")
    monkeypatch.setattr(trl_config, "DEFAULT_TRACKING_URI", f"sqlite:///{store}")

    assert Requirement.MLFLOW.satisfied(repo)
    assert _mlflow_has_experiment(repo, "sine_ppo")

    # Unset variable: the repo-root default, which here holds nothing.
    monkeypatch.setattr(trl_config, "DEFAULT_TRACKING_URI", "sqlite:///mlflow.db")
    assert not Requirement.MLFLOW.satisfied(repo)
    assert not _mlflow_has_experiment(repo, "sine_ppo")
