"""Issue #976: a plot export must leave exactly one evaluation in its dir."""

from pathlib import Path

import pytest

from scripts import export_algo_comparison_plots, export_rollout_plots_to_thesis


@pytest.mark.parametrize(
    "module", [export_rollout_plots_to_thesis, export_algo_comparison_plots]
)
def test_clear_previous_export_removes_older_evaluations(module, tmp_path: Path):
    old = "2026-09-05T00-00-00"
    for name in (f"{old}_equity_data.parquet", f"{old}_plot_meta.json"):
        (tmp_path / name).write_text("x")
    (tmp_path / "provenance.json").write_text("{}")

    module._clear_previous_export(tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["provenance.json"]


@pytest.mark.parametrize(
    "module", [export_rollout_plots_to_thesis, export_algo_comparison_plots]
)
def test_clear_snapshot_removes_other_splits(module, tmp_path: Path):
    """Issue #1434: frames from another split must not survive an export."""
    for split in ("test", "val"):
        (tmp_path / split).mkdir()
        (tmp_path / split / "old_equity_data.parquet").write_text("x")
        (tmp_path / split / "old_plot_meta.json").write_text("{}")
    (tmp_path / "provenance.json").write_text("{}")

    module._clear_snapshot(tmp_path)

    assert not list(tmp_path.rglob("*_data.parquet"))
    assert not list(tmp_path.rglob("*_plot_meta.json"))
    assert not (tmp_path / "provenance.json").exists()


def test_rollout_export_leaves_only_its_own_split(tmp_path: Path, monkeypatch):
    """Issue #1434: a val export must not leave an earlier run's test frames."""
    import json
    import sys

    import pandas as pd

    module = export_rollout_plots_to_thesis
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)

    def make_run(run_id: str, split: str, prefix: str, steps: int) -> None:
        d = tmp_path / "mlruns" / "1" / run_id / "artifacts" / "evaluation_plots"
        d = d / split
        d.mkdir(parents=True)
        pd.DataFrame(
            {"Steps": range(10), "Portfolio_Value": [1.0] * 10, "Run": ["X"] * 10}
        ).to_parquet(d / f"{prefix}_equity_data.parquet")
        (d / f"{prefix}_plot_meta.json").write_text(
            json.dumps({"training_steps": steps})
        )

    make_run("runA", "test", "20260101_000000", 200_000)
    make_run("runB", "val", "20260201_000000", 3_000_000)
    for run_id, split in (("runA", "test"), ("runB", "val")):
        monkeypatch.setattr(
            sys,
            "argv",
            ["x", "--experiment-name", "exp", run_id, "--splits", split],
        )
        assert module.main() == 0

    root = tmp_path / "thesis" / "qmd" / "results" / "exp" / "evaluation_plots"
    assert not list((root / "test").glob("*"))
    assert len(list((root / "val").glob("*"))) == 2
    provenance = json.loads((root / "provenance.json").read_text())
    assert provenance["run_id"] == "runB"
    assert provenance["split"] == "val"
    assert provenance["training_steps"] == 3_000_000


def test_comparison_reads_only_the_per_symbol_rollout(tmp_path: Path, monkeypatch):
    """Issue #1474: training's test/ rollout must not stand in for test_AAPL/."""
    import json
    import sys
    import types

    def make(run: str, dname: str) -> None:
        d = tmp_path / run / "evaluation_plots" / dname
        d.mkdir(parents=True)
        (d / "2026-01-01T00-00-00_plot_meta.json").write_text(
            json.dumps({"n_obs": 10, "symbols": ["AAPL"], "training_steps": 0})
        )

    make("train_run", "test")
    make("eval_run", "test_AAPL")

    def run(run_id: str, start: int) -> types.SimpleNamespace:
        info = types.SimpleNamespace(
            run_id=run_id, start_time=start, artifact_uri=str(tmp_path / run_id)
        )
        return types.SimpleNamespace(info=info)

    class Client:
        def get_experiment_by_name(self, name):
            return types.SimpleNamespace(experiment_id="1")

        def search_runs(self, ids, max_results):
            return [run("train_run", 2), run("eval_run", 1)]

    fake = types.ModuleType("mlflow")
    fake.set_tracking_uri = lambda uri: None
    fake.tracking = types.SimpleNamespace(MlflowClient=Client)
    monkeypatch.setitem(sys.modules, "mlflow", fake)

    hit = export_algo_comparison_plots._find_rollout("Random", "test", None, "AAPL")
    assert hit[2] == "eval_run"
    assert hit[0].name == "test_AAPL"
    assert (
        export_algo_comparison_plots._find_rollout("Random", "test", None, "MSFT")
        is None
    )


def test_comparison_stage_passes_the_table_symbol():
    """Issue #1474: the registered stage must request the per-symbol rollout."""
    from masters_thesis.export import stages  # noqa: F401
    from masters_thesis.export.registry import ThesisExportRegistry

    command = ThesisExportRegistry.get("algo-comparison-plots").command
    assert command[command.index("--symbol") + 1] == "AAPL"


def test_rollout_export_without_the_split_keeps_the_snapshot(
    tmp_path: Path, monkeypatch
):
    """Issue #1475: a failed export must not wipe the committed frames."""
    import sys

    module = export_rollout_plots_to_thesis
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    plots = tmp_path / "mlruns" / "1" / "runX" / "artifacts" / "evaluation_plots"
    (plots / "test_AAPL").mkdir(parents=True)
    root = tmp_path / "thesis" / "qmd" / "results" / "exp" / "evaluation_plots"
    (root / "test").mkdir(parents=True)
    kept = [root / "test" / "old_equity_data.parquet", root / "provenance.json"]
    for path in kept:
        path.write_text("x")
    monkeypatch.setattr(
        sys, "argv", ["x", "--experiment-name", "exp", "runX", "--splits", "test"]
    )

    assert module.main() == 1
    assert all(path.exists() for path in kept)


def _stub_comparison_rollouts(tmp_path: Path, monkeypatch, random_label: str) -> Path:
    """Write one rollout per algorithm and point the exporter at them."""
    import json

    import pandas as pd

    found = {}
    for algo in export_algo_comparison_plots.ALGORITHMS:
        d = tmp_path / "runs" / algo
        d.mkdir(parents=True)
        label = random_label if algo == "Random" else "Deterministic"
        runs = [label, "Buy-and-Hold"]
        df = pd.DataFrame(
            {
                "Steps": list(range(10)) * len(runs),
                "Value": range(10 * len(runs)),
                "Run": [r for r in runs for _ in range(10)],
            }
        )
        for frame in export_algo_comparison_plots.FRAMES:
            df.to_parquet(d / f"p_{frame}_data.parquet", index=False)
        meta = {"training_steps": 3_000_000, "n_obs": 10, "symbols": ["AAPL"]}
        (d / "p_plot_meta.json").write_text(json.dumps(meta))
        found[algo] = (d, meta, f"run_{algo}", "p")
    monkeypatch.setattr(
        export_algo_comparison_plots,
        "_find_rollout",
        lambda algo, split, step, symbol=None: found[algo],
    )
    monkeypatch.setattr(export_algo_comparison_plots, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr("sys.argv", ["x"])
    return (
        tmp_path
        / "repo/thesis/qmd/results"
        / export_algo_comparison_plots.DEST_EXPERIMENT
        / "evaluation_plots_comparison/test"
    )


@pytest.mark.parametrize("random_label", ["Random", "Deterministic"])
def test_comparison_keeps_the_random_arm(tmp_path: Path, monkeypatch, random_label):
    """Issue #1579: the Random arm is labelled "Random" since #1522."""
    import pandas as pd

    out = _stub_comparison_rollouts(tmp_path, monkeypatch, random_label)
    assert export_algo_comparison_plots.main() == 0
    eq = pd.read_parquet(out / "p_equity_data.parquet")
    assert set(eq["Run"]) == {"TD3", "DDPG", "PPO", "Random", "Buy-and-Hold"}


def test_comparison_fails_when_an_arm_has_no_policy(tmp_path: Path, monkeypatch):
    """Issue #1579: an arm whose policy series is missing must not be dropped."""
    out = _stub_comparison_rollouts(tmp_path, monkeypatch, "Something-else")
    assert export_algo_comparison_plots.main() == 1
    assert not out.exists()


def test_rollout_resolve_requires_the_requested_split(tmp_path: Path, monkeypatch):
    """Issue #1780: a val-only run with more n_obs must not beat the test run."""
    import json
    import sys

    import pandas as pd
    import thesis_mlflow_results as tmr

    module = export_rollout_plots_to_thesis
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)

    def make_run(run_id: str, split: str, n_obs: int) -> str:
        artifacts = tmp_path / "mlruns" / "7" / run_id / "artifacts"
        d = artifacts / "evaluation_plots" / split
        d.mkdir(parents=True)
        pd.DataFrame(
            {"Steps": range(n_obs), "Cumulative_Reward": 0.0, "Run": "X"}
        ).to_parquet(d / "p_rewards_data.parquet")
        meta = {"n_obs": n_obs, "training_steps": 3_000_000}
        (d / "p_plot_meta.json").write_text(json.dumps(meta))
        return str(artifacts)

    runs = pd.DataFrame(
        [
            {
                "run_id": "valonly",
                "status": "FINISHED",
                "artifact_uri": make_run("valonly", "val", 60),
            },
            {
                "run_id": "trainrun",
                "status": "FINISHED",
                "artifact_uri": make_run("trainrun", "test", 40),
            },
        ]
    )
    monkeypatch.setattr(
        tmr, "get_experiment_by_name", lambda name: {"experiment_id": 7}
    )
    monkeypatch.setattr(tmr, "get_runs", lambda eid: runs)

    assert module._resolve_run("exp", 3_000_000, ["test"]) == "trainrun"
    assert module._resolve_run("exp", 3_000_000, ["val"]) == "valonly"
    assert module._resolve_run("exp", 200_000, ["test"]) is None

    monkeypatch.setattr(
        sys, "argv", ["x", "--experiment-name", "exp", "--checkpoint-step", "3000000"]
    )
    assert module.main() == 0
    root = tmp_path / "thesis" / "qmd" / "results" / "exp" / "evaluation_plots"
    assert json.loads((root / "provenance.json").read_text())["run_id"] == "trainrun"


def test_comparison_fails_when_an_arm_lacks_a_frame(tmp_path: Path, monkeypatch):
    """Issue #1781: a missing frame must not drop that arm from the figure."""
    module = export_algo_comparison_plots
    out = _stub_comparison_rollouts(tmp_path, monkeypatch, "Random")
    other = next(a for a in module.ALGORITHMS if a != module.REFERENCE)
    (tmp_path / "runs" / other / "p_equity_data.parquet").unlink()

    assert module.main() == 1
    assert not out.exists()


def test_comparison_skips_a_frame_the_reference_lacks(tmp_path: Path, monkeypatch):
    """Issue #1781: a frame the reference arm lacks is left out for every arm."""
    module = export_algo_comparison_plots
    out = _stub_comparison_rollouts(tmp_path, monkeypatch, "Random")
    (tmp_path / "runs" / module.REFERENCE / "p_equity_data.parquet").unlink()

    assert module.main() == 0
    assert not (out / "p_equity_data.parquet").exists()
    assert (out / "p_rewards_data.parquet").exists()


@pytest.mark.parametrize(
    "module", [export_rollout_plots_to_thesis, export_algo_comparison_plots]
)
@pytest.mark.parametrize("stride", ["0", "-25"])
def test_export_rejects_a_stride_below_one(module, stride, monkeypatch):
    """Issue #1782: a stride < 1 skipped downsampling and was recorded as used."""
    argv = ["x", "--stride", stride]
    if module is export_rollout_plots_to_thesis:
        argv += ["--experiment-name", "exp", "runX"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
