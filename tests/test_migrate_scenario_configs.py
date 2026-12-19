"""Issue #1029: evaluate.yaml feature keys are moved, not deleted."""

from pathlib import Path

import pytest
import yaml

from scripts import migrate_scenario_configs as mig


def test_evaluate_feature_keys_move_to_observation(tmp_path: Path) -> None:
    (tmp_path / "train.yaml").write_text(yaml.safe_dump({"env": {"mode": "x"}}))
    (tmp_path / "evaluate.yaml").write_text(
        yaml.safe_dump(
            {"env": {"feature_columns": ["a", "b"], "mode": "y"}, "benchmarks": {}}
        )
    )

    mig.migrate_split_dir(tmp_path)

    obs = yaml.safe_load((tmp_path / "observation.yaml").read_text())
    # observation.yaml also feeds training, so only train.yaml's keys go there.
    assert obs["env"] == {"mode": "x"}
    ev = yaml.safe_load((tmp_path / "evaluate.yaml").read_text())
    # Differing and evaluate-only values stay as the evaluation's overrides.
    assert ev == {
        "env": {"feature_columns": ["a", "b"], "mode": "y"},
        "benchmarks": {},
    }


def test_split_migration_preserves_effective_configs(tmp_path: Path) -> None:
    """Issue #1711: evaluate-only feature keys must not leak into training."""
    from trading_rl.config import ExperimentConfig

    (tmp_path / "train.yaml").write_text(
        yaml.safe_dump({"env": {"feature_columns": ["feature_a"]}})
    )
    (tmp_path / "evaluate.yaml").write_text(
        yaml.safe_dump({"env": {"feature_columns": ["feature_a"], "mode": "eval_mode"}})
    )

    mig.migrate_split_dir(tmp_path)

    obs = yaml.safe_load((tmp_path / "observation.yaml").read_text())
    assert obs == {"env": {"feature_columns": ["feature_a"]}}
    ev = yaml.safe_load((tmp_path / "evaluate.yaml").read_text())
    # An equal value is redundant; an evaluate-only key stays an override.
    assert ev == {"env": {"mode": "eval_mode"}}
    train = ExperimentConfig.from_scenario(tmp_path, "train")
    assert train.env.feature_columns == ["feature_a"]


def test_flat_migration_keeps_benchmarks_for_training(tmp_path: Path) -> None:
    """Issue #1712: the train command must still see benchmarks after migration."""
    from trading_rl.config import ExperimentConfig

    flat = tmp_path / "scen.yaml"
    flat.write_text(
        yaml.safe_dump(
            {
                "benchmarks": {"enabled": ["buy_and_hold", "twap", "vwap"]},
                "env": {"feature_columns": ["feature_a"]},
            }
        )
    )
    before = ExperimentConfig.from_yaml(flat).benchmarks.enabled

    mig.migrate_flat_yaml(flat)

    after = ExperimentConfig.from_scenario(tmp_path / "scen", "train")
    assert after.benchmarks.enabled == before
    assert after.env.feature_columns == ["feature_a"]


@pytest.mark.parametrize("failing", ["train.yaml", "evaluate.yaml"])
def test_failed_split_migration_can_be_rerun(
    tmp_path: Path, monkeypatch, failing: str
) -> None:
    """Issue #2101: a half-done migration was skipped by every rerun."""
    (tmp_path / "train.yaml").write_text("env: {mode: x, fee: 1}\n")
    (tmp_path / "evaluate.yaml").write_text("env: {mode: y}\n")
    _fail_once_on(monkeypatch, failing)

    with pytest.raises(OSError, match="disk full"):
        mig.migrate_split_dir(tmp_path)
    mig.migrate_split_dir(tmp_path)

    result = {p.name: yaml.safe_load(p.read_text()) for p in tmp_path.glob("*.yaml")}
    assert result == {
        "observation.yaml": {"env": {"mode": "x"}},
        "train.yaml": {"env": {"fee": 1}},
        "evaluate.yaml": {"env": {"mode": "y"}},
    }


def test_failed_flat_migration_can_be_rerun(tmp_path: Path, monkeypatch) -> None:
    """Issue #2101: the leftover directory made reruns skip the flat file."""
    flat = tmp_path / "s.yaml"
    flat.write_text("env: {mode: x, fee: 1}\n")
    _fail_once_on(monkeypatch, "train.yaml")

    with pytest.raises(OSError, match="disk full"):
        mig.migrate_flat_yaml(flat)
    assert flat.exists()
    mig.migrate_flat_yaml(flat)

    assert not flat.exists()
    assert yaml.safe_load((tmp_path / "s/train.yaml").read_text()) == {
        "env": {"fee": 1}
    }


def _fail_once_on(monkeypatch, name: str) -> None:
    """Make the first write of *name* fail."""
    real = mig.write_yaml
    pending = [name]

    def write(path: Path, data: dict) -> None:
        if path.name in pending:
            pending.clear()
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(mig, "write_yaml", write)


def test_supporting_yaml_in_a_scenario_is_left_alone(
    tmp_path: Path, monkeypatch
) -> None:
    """Issue #2035: a file beside train.yaml was migrated and unlinked."""
    scenario = tmp_path / "g" / "s"
    (scenario / "extra").mkdir(parents=True)
    (scenario / "train.yaml").write_text("env: {mode: x}\n")
    supporting = [scenario / "notes.yaml", scenario / "extra" / "more.yaml"]
    for path in supporting:
        path.write_text("a: 1\n")
    flat = tmp_path / "g" / "flat.yaml"
    flat.write_text("env: {mode: y}\n")
    monkeypatch.setattr(mig, "SCENARIOS_DIR", tmp_path)

    mig.main()

    assert all(p.read_text() == "a: 1\n" for p in supporting)
    assert not flat.exists()
    assert (tmp_path / "g/flat/observation.yaml").exists()


def test_scenarios_dir_does_not_depend_on_cwd(tmp_path: Path, monkeypatch) -> None:
    """Issue #2146: running outside the repository processed nothing."""
    monkeypatch.chdir(tmp_path)
    assert mig.SCENARIOS_DIR.is_dir()
    monkeypatch.setattr(mig, "SCENARIOS_DIR", tmp_path / "absent")
    with pytest.raises(SystemExit, match="not found"):
        mig.main()
