"""Experiment names derived from scenario paths given in any form."""

from __future__ import annotations

from pathlib import Path

import pytest

from trading_rl.config import _derive_experiment_name


@pytest.fixture
def scenario_dir(tmp_path: Path) -> Path:
    d = tmp_path / "src" / "configs" / "scenarios" / "pooled" / "td3_h3_fees_1e4"
    d.mkdir(parents=True)
    (d / "train.yaml").write_text("{}\n")
    return d


@pytest.mark.parametrize(
    "form", [".", "./", "train.yaml", "evaluate.yaml", "../td3_h3_fees_1e4"]
)
def test_relative_path_from_inside_scenario_keeps_group_prefix_1668(
    scenario_dir: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    monkeypatch.chdir(scenario_dir)
    assert _derive_experiment_name(Path(form)) == "pooled_td3_h3_fees_1e4"


def test_relative_path_from_repo_root_is_unchanged_1668(
    scenario_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(scenario_dir.parents[4])
    rel = Path("src/configs/scenarios/pooled/td3_h3_fees_1e4")
    assert _derive_experiment_name(rel) == "pooled_td3_h3_fees_1e4"
    assert _derive_experiment_name(rel / "train.yaml") == "pooled_td3_h3_fees_1e4"


def test_out_of_tree_dot_uses_directory_name_1668(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = tmp_path / "my_td3"
    d.mkdir()
    monkeypatch.chdir(d)
    assert _derive_experiment_name(Path(".")) == "my_td3"
    assert _derive_experiment_name(Path("train.yaml")) == "my_td3"


def test_filesystem_root_raises_instead_of_empty_name_1668() -> None:
    with pytest.raises(ValueError, match="Cannot derive an experiment name"):
        _derive_experiment_name(Path("/"))


def test_load_from_inside_scenario_dir_names_the_experiment_1668(
    scenario_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trading_rl.config import ExperimentConfig

    (scenario_dir / "train.yaml").write_text("env:\n  backend: tradingenv\n")
    monkeypatch.chdir(scenario_dir)
    cfg = ExperimentConfig.load(".")
    assert cfg.experiment_name == "pooled_td3_h3_fees_1e4"
    assert Path(cfg.logging.log_dir).name == "pooled_td3_h3_fees_1e4"


@pytest.mark.parametrize(
    "scenario",
    [
        "pooled/td3_h3_fees_1e4",
        "pooled/td3_h3_fees_1e4/",
        "pooled/td3_h3_fees_1e4/train.yaml",
        "pooled/td3_h3_fees_1e4/evaluate.yaml",
        "src/configs/scenarios/pooled/td3_h3_fees_1e4/train.yaml",
    ],
)
def test_scenario_name_drops_command_file_1671(scenario: str) -> None:
    from trading_rl.config import scenario_experiment_name

    assert scenario_experiment_name(scenario) == "pooled_td3_h3_fees_1e4"


def test_scenario_name_keeps_dotted_directory_1671() -> None:
    from trading_rl.config import scenario_experiment_name

    assert scenario_experiment_name("pooled/td3_fee_0.5bp") == "pooled_td3_fee_0.5bp"


def test_out_of_tree_scenario_matches_training_name_1671(tmp_path: Path) -> None:
    from trading_rl.config import ExperimentConfig, scenario_experiment_name

    d = tmp_path / "scen" / "td3"
    d.mkdir(parents=True)
    (d / "train.yaml").write_text("env:\n  backend: tradingenv\n")
    expected = ExperimentConfig.load(d).experiment_name
    assert expected == "td3"
    assert scenario_experiment_name(str(d)) == expected
    assert scenario_experiment_name(str(d / "train.yaml")) == expected
