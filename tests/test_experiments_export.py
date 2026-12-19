"""Issue #937: export reads the experiment set's output root."""

from pathlib import Path

import masters_thesis.experiments as ex


def _args(tmp_path: Path, dev: bool = False) -> ex.RunArgs:
    exp_set = ex.ExperimentSet(
        name="t",
        output_root=tmp_path,
        export_to_thesis=True,
        hypotheses={},
        overrides=[],
    )
    return ex.RunArgs(dev=dev, experiment_set=exp_set)


def test_export_uses_the_set_output_root(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ex, "_run_simple", lambda cmd, *a, **k: calls.append(cmd))
    ex._export_all(["pooled/td3_x"], _args(tmp_path))
    (cmd,) = calls
    assert cmd[cmd.index("--input") + 1] == str(
        tmp_path / ex._scenario_name("pooled/td3_x")
    )
    assert cmd[cmd.index("--experiment-name") + 1] == "pooled_td3_x"
    # Issue #975: the scenario rides along so hyperparams.json is exported.
    assert "pooled/td3_x" in cmd


def test_dev_run_is_not_exported(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ex, "_run_simple", lambda cmd, *a, **k: calls.append(cmd))
    ex._export_all(["pooled/td3_x"], _args(tmp_path, dev=True))
    assert calls == []


def test_h5e_runs_its_own_baseline_arm():
    """Issue #923."""
    assert "pooled/td3_h5_events_k0_dsr" in ex._H5_EVENT_SCENARIOS
    # Issue #1335: h5 and h5e must not share an output directory.
    assert not set(ex._H5_EVENT_SCENARIOS) & set(ex._H5_SCENARIOS)


def test_shipped_sets_run_the_h5e_baseline_arm():
    """Issue #953: a set's h5e list takes precedence over _H5_EVENT_SCENARIOS."""
    for name in ("full", "debug"):
        hypotheses = ex._load_experiment_set(name).hypotheses
        h5e = hypotheses["h5e"]
        assert "pooled/td3_h5_events_k0_dsr" in h5e, name
        assert not set(h5e) & set(hypotheses["h5"]), name


def test_dev_run_output_root_is_separate_from_canonical():
    """Issue #1526: --dev must not write where thesis-export reads."""
    canonical = ex._apply_experiment_set(ex.RunArgs(), "full").experiment_set
    dev = ex._apply_experiment_set(ex.RunArgs(dev=True), "full").experiment_set
    assert dev.output_root != canonical.output_root
    assert dev.output_root.parent.name == "dev"
    assert dev.output_root.name == canonical.output_root.name


def test_training_extras_suppress_prompts_after_preflight(monkeypatch, tmp_path):
    """Issue #1525: subprocesses must not re-prompt after pre-flight passed."""
    seen = []
    monkeypatch.setattr(ex, "_check_guardrails", lambda *a, **k: None)
    monkeypatch.setattr(
        ex, "_train_all", lambda sc, args, extra_overrides: seen.extend(extra_overrides)
    )
    ex.run_hypothesis(
        "h1", ex.RunArgs(skip_eval=True, experiment_set=_args(tmp_path).experiment_set)
    )
    assert "training.skip_guardrail_prompts=true" in seen
    assert "training.skip_guardrails=true" not in seen


def test_scenario_spellings_map_to_one_directory_1865():
    """Issue #1865: a trailing slash or train.yaml must not change the directory."""
    for spelling in (
        "pooled/td3_h4_reward_dsr",
        "pooled/td3_h4_reward_dsr/",
        "pooled/td3_h4_reward_dsr/train.yaml",
        "src/configs/scenarios/pooled/td3_h4_reward_dsr/train.yml",
    ):
        assert ex._scenario_name(spelling) == "td3_h4_reward_dsr", spelling
    assert ex._scenario_name("pooled/td3_fee_0.5bp/") == "td3_fee_0.5bp"


def test_export_name_ignores_trailing_slash_1865(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ex, "_run_simple", lambda cmd, *a, **k: calls.append(cmd))
    ex._export_all(["pooled/td3_x/"], _args(tmp_path))
    (cmd,) = calls
    assert cmd[cmd.index("--input") + 1] == str(tmp_path / "td3_x")
    assert cmd[cmd.index("--experiment-name") + 1] == "pooled_td3_x"


def test_duplicate_scenario_directories_are_rejected_1865(tmp_path):
    import pytest
    import typer

    args = _args(tmp_path)
    args.experiment_set = ex.ExperimentSet(
        name="t",
        output_root=tmp_path,
        export_to_thesis=False,
        hypotheses={"h4": ["pooled/td3_x/", "pooled/td3_x/train.yaml"]},
        overrides=[],
    )
    with pytest.raises(typer.BadParameter, match="unique directory names"):
        ex.run_hypothesis("h4", args)


def test_dev_run_logs_to_a_separate_mlflow_store_1867():
    """Issue #1867: dev runs must not reach the canonical MLflow store."""
    canonical = ex._apply_experiment_set(ex.RunArgs(), "full")
    dev = ex._apply_experiment_set(
        ex.RunArgs(dev=True, overrides=["tracking.tracking_uri=sqlite:///mlflow.db"]),
        "full",
    )
    assert not any(o.startswith("tracking.tracking_uri") for o in canonical.overrides)
    last = [o for o in dev.overrides if o.startswith("tracking.tracking_uri=")][-1]
    expected = (dev.experiment_set.output_root / "mlflow.db").as_posix()
    assert last == f"tracking.tracking_uri=sqlite:///{expected}"


def test_log_dir_override_is_rejected_1866():
    """Issue #1866: a shared log_dir would merge every arm's output."""
    import pytest
    import typer

    for override in ("logging.log_dir=/tmp/shared", "+logging.log_dir=/tmp/shared"):
        with pytest.raises(typer.BadParameter, match="output_root"):
            ex._apply_experiment_set(ex.RunArgs(overrides=[override]), "full")
    # Other logging keys still pass through.
    args = ex._apply_experiment_set(
        ex.RunArgs(overrides=["logging.log_level=DEBUG"]), "full"
    )
    assert "logging.log_level=DEBUG" in args.overrides
