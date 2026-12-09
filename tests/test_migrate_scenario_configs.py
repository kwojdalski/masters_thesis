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
    assert obs["env"] == {"mode": "x", "feature_columns": ["a", "b"]}
    ev = yaml.safe_load((tmp_path / "evaluate.yaml").read_text())
    # A differing value is kept as the evaluation's own override.
    assert ev == {"env": {"mode": "y"}, "benchmarks": {}}
