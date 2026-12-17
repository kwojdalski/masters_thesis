from pathlib import Path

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
        str(
            Path(
                "src/configs/scenarios/pooled/td3_hft_lob_state_space_pooled_streaming_selected/train.yaml"
            ).resolve()
        )
    ]


def test_source_yaml_is_the_file_loaded_not_a_cwd_name_match(tmp_path, monkeypatch):
    """#1953: an out-of-tree scenario logged the cwd checkout's same-named file."""
    from trading_rl.callbacks import artifacts_config

    logged: list[tuple[str, str]] = []
    monkeypatch.setattr(
        artifacts_config.mlflow,
        "log_artifact",
        lambda path, artifact_path=None: logged.append((str(path), artifact_path)),
    )
    scenario = tmp_path / "scenarios" / "aapl_minimal"
    scenario.mkdir(parents=True)
    (scenario / "train.yaml").write_text("seed: 7\n")

    config = ExperimentConfig.load(scenario)
    config.logging.log_dir = None
    artifacts_config.log_config_artifact(config)

    sources = [path for path, dest in logged if dest == "config/source"]
    assert sources == [str((scenario / "train.yaml").resolve())]

    # A config built in memory has no source file and logs none.
    logged.clear()
    bare = ExperimentConfig()
    bare.logging.log_dir = None
    artifacts_config.log_config_artifact(bare)
    assert not [path for path, dest in logged if dest == "config/source"]


def test_log_training_parameters_survives_changed_resumed_param(tmp_path):
    """#1151: a changed training_max_steps must not abort the later params."""
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'm.db'}")
    mlflow.set_experiment("t")
    config = ExperimentConfig()
    config.seed = 1
    config.training.max_steps = 1000
    with mlflow.start_run() as run:
        log_training_parameters(config)
    config.training.max_steps = 1500
    with mlflow.start_run(run_id=run.info.run_id):
        log_training_parameters(config)
    params = mlflow.get_run(run.info.run_id).data.params
    assert params["training_max_steps"] == "1000"
    assert "logging_log_dir" in params


def test_log_training_parameters_logs_trained_symbols_not_crypto_defaults(
    monkeypatch,
):
    """#1330: pooled stock runs must not log BTC/USDT / bitfinex2 / 1m."""
    logged = {}
    monkeypatch.setattr(
        "trading_rl.callbacks.artifacts_config.mlflow.log_param",
        lambda key, value: logged.__setitem__(key, value),
    )
    config = ExperimentConfig()
    config.seed = 1
    config.data.download_data = False
    config.data.data_paths = [
        "stocks/AAPL/AAPL_2026-02-25.parquet",
        "stocks/MSFT/MSFT_2026-02-25.parquet",
    ]

    log_training_parameters(config)

    assert logged["data_symbols"] == '["AAPL", "MSFT"]'
    assert "data_exchange_names" not in logged
    assert "data_timeframe" not in logged
