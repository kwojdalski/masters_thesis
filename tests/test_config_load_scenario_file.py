"""ExperimentConfig.load of a command file inside a scenario directory (#1252)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from trading_rl import ExperimentConfig

SCENARIO = (
    Path(__file__).resolve().parents[1]
    / "src/configs/scenarios/pooled/td3_h3_features_minimal"
)


def _as_dict(config: ExperimentConfig) -> dict:
    out = dataclasses.asdict(config)
    out["data"].pop("download_since")  # defaults to now()
    return out


def test_train_yaml_path_loads_like_the_scenario_directory() -> None:
    from_dir = ExperimentConfig.load(SCENARIO)
    from_file = ExperimentConfig.load(SCENARIO / "train.yaml")

    assert from_file.env.mode == from_dir.env.mode
    assert from_file.data.feature_config == from_dir.data.feature_config
    assert from_file.env.feature_columns == from_dir.env.feature_columns
    assert _as_dict(from_file) == _as_dict(from_dir)


def test_evaluate_yaml_path_loads_the_evaluate_overlay() -> None:
    from_dir = ExperimentConfig.load(SCENARIO, command="evaluate")
    from_file = ExperimentConfig.load(SCENARIO / "evaluate.yaml")

    assert _as_dict(from_file) == _as_dict(from_dir)


def test_standalone_yaml_still_loads_on_its_own(tmp_path) -> None:
    path = tmp_path / "train.yaml"
    path.write_text("experiment_name: solo\n")

    assert ExperimentConfig.load(path).experiment_name == "solo"
