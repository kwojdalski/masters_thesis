"""Issue #1029: evaluate.yaml feature keys are moved, not deleted."""

from pathlib import Path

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
