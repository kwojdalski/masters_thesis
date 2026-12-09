from trading_rl import ExperimentConfig
from trading_rl.callbacks.artifacts_config import log_training_parameters


def test_log_training_parameters_supports_unbounded_train_size(monkeypatch):
    logged = {}
    monkeypatch.setattr(
        "trading_rl.callbacks.artifacts_config.mlflow.log_param",
        lambda key, value: logged.__setitem__(key, value),
    )
    config = ExperimentConfig()
    config.seed = 42
    config.data.train_size = None

    log_training_parameters(config)

    assert logged["data_train_size"] == "all"


def test_log_training_parameters_logs_nested_algorithm_settings(monkeypatch):
    """Issue #914: PPO/TD3/SAC settings live in nested configs."""
    logged = {}
    monkeypatch.setattr(
        "trading_rl.callbacks.artifacts_config.mlflow.log_param",
        lambda key, value: logged.__setitem__(key, value),
    )
    config = ExperimentConfig()
    config.seed = 1
    config.training.ppo.entropy_bonus = 0.05

    log_training_parameters(config)

    assert logged["training_ppo_entropy_bonus"] == 0.05
    assert "training_gamma" in logged
    assert any(key.startswith("training_td3_") for key in logged)


def test_artifacts_are_staged_in_a_private_directory():
    """Issue #948: concurrent runs must not share fixed temp file names."""
    import tempfile
    from pathlib import Path

    from trading_rl.callbacks._tmp import private_tmp_dir

    path = Path(private_tmp_dir())
    assert path.is_dir()
    assert path != Path(tempfile.gettempdir())
    assert private_tmp_dir() == str(path)


def test_source_scenario_yaml_is_logged(monkeypatch):
    """X12: the train.yaml stem kept the source scenario from ever matching."""
    from trading_rl.callbacks import artifacts_config

    logged: list[tuple[str, str]] = []
    monkeypatch.setattr(
        artifacts_config.mlflow,
        "log_artifact",
        lambda path, artifact_path=None: logged.append((str(path), artifact_path)),
    )
    config = ExperimentConfig.from_yaml(
        "src/configs/scenarios/pooled/td3_hft_lob_state_space_pooled_streaming_selected/train.yaml"
    )
    config.logging.log_dir = None

    artifacts_config.log_config_artifact(config)

    sources = [path for path, dest in logged if dest == "config/source"]
    assert sources == [
        "src/configs/scenarios/pooled/td3_hft_lob_state_space_pooled_streaming_selected/train.yaml"
    ]
