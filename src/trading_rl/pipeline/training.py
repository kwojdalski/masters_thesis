"""Training/runtime orchestration helpers for the main RL pipeline."""

from __future__ import annotations

import datetime
import logging
import os
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torchrl.envs import TransformedEnv

from logger import get_logger as get_project_logger
from logger import is_level_enabled, log_banner, print_df_head
from logger import setup_logging as configure_root_logging
from trading_rl.callbacks import MLflowTrainingCallback
from trading_rl.callbacks.tracking import MLflowExperimentTracker
from trading_rl.config import (
    ExperimentConfig,
    LoggingParams,
    MLflowCallbackParams,
    TrainerConstructionParams,
)
from trading_rl.data_utils import PreparedDataset, build_prepared_dataset
from trading_rl.envs import AlgorithmicEnvironmentBuilder, EnvBuildParams
from trading_rl.envs.trading_envs import EnvBackend
from trading_rl.profiler import get_profiler
from trading_rl.trainers.base import BaseTrainer
from trading_rl.trainers.checkpointing import (
    action_mapping,
    observed_feature_columns,
    observes_in_frame_order,
)
from trading_rl.trainers.registry import TrainerRegistry


@dataclass(frozen=True)
class TrainingBundle:
    """Constructed training runtime objects derived from config and dataset."""

    train_env: TransformedEnv
    trainer: BaseTrainer
    mlflow_callback: MLflowTrainingCallback | None
    algorithm: str
    n_obs: int
    n_act: int


@dataclass(frozen=True)
class ExperimentRuntime:
    """Top-level runtime bundle for one experiment execution."""

    logger: logging.Logger
    effective_experiment_name: str
    prepared_dataset: PreparedDataset
    training_bundle: TrainingBundle


@dataclass(frozen=True)
class ExperimentEnvironment:
    """Process-level state configured before runtime object construction."""

    logger: logging.Logger
    effective_experiment_name: str


# Loguru id of the per-run file sink added under an embedding host (#1986).
_run_sink_id: int | None = None


def release_run_log_sink() -> None:
    """Remove the per-run file sink :func:`setup_logging` added, if any.

    Only used when an embedding host owns the sinks (TRADING_RL_LOGGING_OWNED);
    the host calls this when a job ends so the run's file stops collecting
    unrelated output.
    """
    global _run_sink_id
    if _run_sink_id is not None:
        try:
            logger.remove(_run_sink_id)
        except ValueError:
            pass  # already removed, e.g. by a later full reconfiguration
        _run_sink_id = None


def setup_logging(
    params: LoggingParams, experiment_name: str | None = None
) -> logging.Logger:
    """Setup logging configuration."""
    global _run_sink_id
    log_level = os.getenv("LOG_LEVEL") or params.log_level
    Path(params.log_dir).mkdir(parents=True, exist_ok=True)
    log_file_path = (
        str(Path(params.log_dir) / params.log_file) if params.log_to_file else None
    )

    # An embedding host (the MCP server) owns the sinks; reconfiguring would
    # drop its log file for the rest of the process.
    if not os.environ.get("TRADING_RL_LOGGING_OWNED"):
        configure_root_logging(
            level=log_level,
            log_file=log_file_path,
            console_output=True,
            colored_output=True,
        )
    else:
        # Keep the host's sinks but still honor the run's own log file and
        # level; skipping them silently left no run log (#1986). A previous
        # run's sink (an earlier trial) is replaced, not stacked.
        release_run_log_sink()
        if log_file_path is not None:
            _run_sink_id = get_project_logger(__name__).add(
                log_file_path, level=log_level.upper(), encoding="utf-8"
            )
        elif log_level.upper() != "INFO":
            get_project_logger(__name__).warning(
                "log_level={} applies only to the run log file under a host that "
                "owns logging; set logging.log_to_file=true to keep that output",
                log_level,
            )

    import warnings

    from plotnine.exceptions import PlotnineWarning

    logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", category=PlotnineWarning)

    logger = get_project_logger(__name__)
    if experiment_name:
        logger.info("start experiment name={}", experiment_name)
    return logger


def set_seed(seed: int | None) -> int:
    """Set random seeds for reproducibility."""
    import os
    import random

    if seed is None:
        seed = random.randint(1, 100000)  # noqa: S311
        logger.info("Generated random seed: {}", seed)

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def _select_trainer_class(algorithm: str, backend: str):
    is_continuous_env = backend in {
        EnvBackend.TRADINGENV,
        EnvBackend.GYM_TRADING_CONTINUOUS,
    }
    return TrainerRegistry.get(algorithm, is_continuous=is_continuous_env)


def _build_train_env(
    dataset: PreparedDataset,
    config: ExperimentConfig,
    logger: logging.Logger,
) -> Any:
    logger.info("build environment")
    env = AlgorithmicEnvironmentBuilder().create(
        dataset.train_df, EnvBuildParams.from_config(config)
    )
    logger.trace(
        "environment obs_spec={} action_spec={} reward_spec={}",
        env.observation_spec,
        env.action_spec,
        env.reward_spec,
    )
    return env


def config_feature_definitions(config: Any, logger: Any) -> dict[str, str] | None:
    """Definition fingerprints of the features a config computes.

    Stored in checkpoints so evaluate --input / --per-symbol, which restore the
    scaler state by feature name, can refuse an edited feature (#1974).
    """
    if getattr(config, "data", None) is None:
        return None
    from trading_rl.data.loading import feature_definition_fingerprints
    from trading_rl.data.preparation import resolve_feature_pipeline
    from trading_rl.features import create_default_pipeline

    pipeline = resolve_feature_pipeline(config, logger) or create_default_pipeline()
    return feature_definition_fingerprints(pipeline) or None


def _build_trainer(
    env: Any,
    config: ExperimentConfig,
    algorithm: str,
    effective_experiment_name: str,
    logger: logging.Logger,
    *,
    eval_env: Any | None = None,
    eval_data_len: int | None = None,
    frame_columns: Any | None = None,
) -> Any:
    import math

    n_obs = math.prod(env.observation_spec["observation"].shape)
    n_act = env.action_spec.shape[-1]
    logger.info("build environment n_obs={} n_act={}", n_obs, n_act)

    backend = getattr(config.env, "backend", "")
    logger.info("build models algorithm={} backend={}", algorithm, backend)
    trainer_cls = _select_trainer_class(algorithm, backend)
    logger.info("select trainer cls={}", trainer_cls.__name__)

    trainer_params = TrainerConstructionParams.from_config(
        config, n_obs, n_act, effective_experiment_name
    )
    actor, value_net = trainer_cls.build_models(n_obs, n_act, config, env)
    trainer = trainer_cls(
        actor=actor,
        value_net=value_net,
        env=env,
        config=trainer_params.config,
        n_obs=trainer_params.n_obs,
        n_act=trainer_params.n_act,
        actor_hidden_dims=trainer_params.actor_hidden_dims,
        value_hidden_dims=trainer_params.value_hidden_dims,
        eval_config=trainer_params.eval_config,
        eval_env=eval_env,
        eval_data_len=eval_data_len,
        checkpoint_dir=trainer_params.checkpoint_dir,
        checkpoint_prefix=trainer_params.checkpoint_prefix,
    )
    trainer.seed = config.seed
    # gym_trading_env observes the selection in frame order, so the stored list
    # has to come from the frame the env was built from (#1967).
    trainer.feature_columns = observed_feature_columns(config.env, frame_columns)
    trainer.action_mapping = action_mapping(config.env)
    trainer.feature_definitions = config_feature_definitions(config, logger)
    return trainer


def _build_mlflow_callback(
    *,
    params: MLflowCallbackParams,
    effective_experiment_name: str,
    progress_bar: Any,
    config_for_run_name: ExperimentConfig,
) -> MLflowTrainingCallback:
    return MLflowTrainingCallback(
        effective_experiment_name,
        tracking_uri=params.tracking_uri,
        progress_bar=progress_bar,
        total_episodes=params.total_episodes if progress_bar else None,
        price_series=params.price_series,
        initial_portfolio_value=params.initial_portfolio_value,
        reward_type=params.reward_type,
        reward_scale=params.reward_scale,
        action_positions=params.action_positions,
        action_backend=params.action_backend,
        action_thresholds=params.action_thresholds,
        config_for_run_name=config_for_run_name,
    )


def _build_training_bundle(
    *,
    config: ExperimentConfig,
    dataset: PreparedDataset,
    effective_experiment_name: str,
    logger: logging.Logger,
    progress_bar: Any,
    create_mlflow_callback: bool,
) -> TrainingBundle:
    algorithm = getattr(config.training, "algorithm", "PPO").upper()
    train_env = _build_train_env(dataset, config, logger)
    eval_env = None
    if getattr(config.training, "eval_interval", 0) > 0:
        # Only the rows the periodic rollout can actually reach. Building this
        # over the full val split held a 666 MB DataFrame plus the env's derived
        # arrays resident for the whole run to serve a bounded pulse-check
        # (#514). The full split is reserved for final evaluation, which builds
        # its own env per split. +1 row so the env can take the final step.
        _n_eval = config.evaluation.periodic_eval_steps
        # head_rows, not .iloc: .iloc goes through LazyDataFrame.__getattr__ and
        # materialises (and caches) the whole split first, which is the load
        # this slice exists to avoid.
        _val_df = dataset.val_df
        _eval_df = (
            _val_df.head_rows(_n_eval + 1)
            if hasattr(_val_df, "head_rows")
            else _val_df.iloc[: _n_eval + 1]
        )
        eval_env = AlgorithmicEnvironmentBuilder().create(
            _eval_df, EnvBuildParams.from_config(config), use_memmap=False
        )
    trainer = _build_trainer(
        train_env,
        config,
        algorithm,
        effective_experiment_name,
        logger,
        eval_env=eval_env,
        # Row count only -- len() would materialise the split. Since the
        # periodic eval budget stopped deriving from it, this value is used
        # solely in a log line.
        eval_data_len=getattr(dataset.val_df, "n_rows", None) or len(dataset.val_df),
        # Only read where the order matters: .columns loads a lazy split.
        frame_columns=dataset.train_df.columns
        if observes_in_frame_order(getattr(config, "env", None))
        else None,
    )

    mlflow_callback = None
    if create_mlflow_callback:
        try:
            mlflow_params = MLflowCallbackParams.from_config(config, dataset)
            mlflow_callback = _build_mlflow_callback(
                params=mlflow_params,
                effective_experiment_name=effective_experiment_name,
                progress_bar=progress_bar,
                config_for_run_name=config,
            )
        except BaseException:
            # The trainer constructor already started its IPC server (#1683).
            _teardown_after_failed_setup(trainer)
            raise

    return TrainingBundle(
        train_env=train_env,
        trainer=trainer,
        mlflow_callback=mlflow_callback,
        algorithm=algorithm,
        n_obs=trainer.n_obs,
        n_act=trainer.n_act,
    )


def _print_config_debug(config: ExperimentConfig, logger: logging.Logger) -> None:
    if not is_level_enabled("TRACE"):
        return

    def format_key(key: str) -> str:
        return key.replace("_", " ").title()

    def format_value(value: Any) -> str:
        if isinstance(value, datetime.datetime):
            return value.isoformat()
        if isinstance(value, list):
            return str(value)
        return str(value)

    def print_dataclass(obj: Any, indent: int = 0) -> None:
        if not is_dataclass(obj):
            return

        prefix = "  " * indent
        for field in fields(obj):
            key = field.name
            value = getattr(obj, key)
            formatted_key = format_key(key)

            if is_dataclass(value):
                logger.trace("{}{}:", prefix, formatted_key)
                print_dataclass(value, indent + 1)
            else:
                logger.trace("{}{}: {}", prefix, formatted_key, format_value(value))

    logger.trace("=" * 60)
    logger.trace("configuration values")
    logger.trace("=" * 60)
    print_dataclass(config)
    logger.trace("=" * 60)


def setup_mlflow_experiment(
    experiment_name: str,
    tracking_uri: str | None = None,
) -> str:
    """Configure the MLflow tracking URI and set the active experiment.

    Args:
        experiment_name: The MLflow experiment name to activate.
        tracking_uri: Optional tracking server URI; uses MLflow default when None.

    Returns:
        experiment_name unchanged.
    """
    return MLflowExperimentTracker().configure_experiment(experiment_name, tracking_uri)


def _row_count(frame: Any) -> int:
    """Row count that does not materialize a ``LazyDataFrame``."""
    n = getattr(frame, "n_rows", None)
    return int(n) if n is not None else len(frame)


def _teardown_after_failed_setup(trainer: Any) -> None:
    """Stop the trainer's IPC server and hook envs when setup fails after it.

    The trainer constructor starts an IPC server (socket, sidecar file, accept
    thread). Without this, a failure later in runtime setup leaves it running
    and registered as a live trainer in a long-lived process (#1683). A
    teardown error is logged rather than raised so it cannot mask the
    original failure.
    """
    teardown = getattr(trainer, "teardown_runtime_hooks", None)
    if teardown is None:
        return
    try:
        teardown()
    except Exception:
        logger.opt(exception=True).warning("runtime hook teardown failed")


def _log_data_diagnostics(
    prepared_dataset: PreparedDataset,
    logger: logging.Logger,
) -> None:
    """Log data shape and feature diagnostics after preparation."""
    train_df = prepared_dataset.train_df
    val_df = prepared_dataset.val_df
    test_df = prepared_dataset.test_df

    if is_level_enabled("INFO"):
        feature_cols = [c for c in train_df.columns if str(c).startswith("feature_")]
        other_cols = [c for c in train_df.columns if not str(c).startswith("feature_")]
        print_df_head(
            train_df[feature_cols + other_cols],
            title=f"Prepared Training Split  ({len(feature_cols)} feature_* cols used as observations, {len(train_df.columns)} total)",
            max_columns=7,
            paginate=True,
        )

    # Row counts only: ``.shape``/``len()`` on a LazyDataFrame val/test split
    # loads and caches the whole split for the rest of training, undoing
    # #514/#519 (#1681). ``n_rows`` reads the parquet footer instead.
    val_rows = _row_count(val_df)
    test_rows = _row_count(test_df)

    logger.debug(
        "Data loaded - train: {}, val rows: {}, test rows: {}, columns: {}",
        train_df.shape,
        val_rows,
        test_rows,
        list(train_df.columns),
    )

    if is_level_enabled("TRACE"):
        logger.trace("training data statistics")
        if "close" in train_df.columns:
            logger.trace(
                "  Close price - min: {}, max: {}, mean: {}",
                train_df["close"].min(),
                train_df["close"].max(),
                train_df["close"].mean(),
            )
            logger.trace("  Close price std: {:.2f}", train_df["close"].std())
        feature_cols = [col for col in train_df.columns if "feature" in col.lower()]
        logger.trace(
            "  Features found: {}"
            if feature_cols
            else "  No feature_* columns found in prepared data",
            feature_cols or "",
        )

    n_feat = len([c for c in train_df.columns if str(c).startswith("feature_")])
    log_banner(
        logger,
        f"DATA PREPARATION END  train={prepared_dataset.train_rows:,}  val={val_rows:,}  test={test_rows:,}  features={n_feat}",
    )


def _log_mlflow_artifacts(
    config: ExperimentConfig,
    prepared_dataset: PreparedDataset,
    callback: MLflowTrainingCallback | None,
) -> None:
    """Log static MLflow artifacts (config, FAQs, optional data overviews)."""
    if callback is None or not callback.is_tracking_active():
        return
    MLflowTrainingCallback.log_parameter_faq_artifact()
    MLflowTrainingCallback.log_training_parameters(config)
    MLflowTrainingCallback.log_config_artifact(config)
    if getattr(getattr(config, "logging", None), "log_data_overviews", False):
        train_df = prepared_dataset.train_df
        MLflowTrainingCallback.log_raw_data_overview(train_df, config)
        MLflowTrainingCallback.log_transformed_data_overview(train_df, config)


def _configure_experiment_environment(
    config: ExperimentConfig,
    experiment_name: str | None,
) -> ExperimentEnvironment:
    """Configure process-level logging and RNG state for one experiment.

    Extracted from build_experiment_runtime so this phase can be called
    independently (e.g. in resumed runs or tests that need a configured logger
    without building the full training bundle).
    """
    effective_experiment_name = experiment_name or config.experiment_name
    logging_params = LoggingParams.from_config(config)
    logger = setup_logging(logging_params, effective_experiment_name)
    config.seed = set_seed(config.seed)
    _print_config_debug(config, logger)
    return ExperimentEnvironment(
        logger=logger,
        effective_experiment_name=effective_experiment_name,
    )


def build_experiment_runtime(
    config: ExperimentConfig,
    environment: ExperimentEnvironment,
    progress_bar: Any = None,
    create_mlflow_callback: bool = True,
) -> ExperimentRuntime:
    """Build typed runtime state without configuring global process state."""
    logger = environment.logger
    effective_experiment_name = environment.effective_experiment_name

    profiler = get_profiler()

    logger.info("prepare data")
    logger.debug(
        "data path={} train_size={} feature_config={}",
        config.data.data_path,
        config.data.train_size,
        getattr(config.data, "feature_config", None),
    )

    log_banner(logger, "DATA PREPARATION START")
    with profiler.stage("data_preparation", 2):
        prepared_dataset = build_prepared_dataset(config, logger)
    _log_data_diagnostics(prepared_dataset, logger)

    with profiler.stage("train_env_build", 2):
        training_bundle = _build_training_bundle(
            config=config,
            dataset=prepared_dataset,
            effective_experiment_name=effective_experiment_name,
            logger=logger,
            progress_bar=progress_bar,
            create_mlflow_callback=create_mlflow_callback,
        )

    try:
        _log_mlflow_artifacts(config, prepared_dataset, training_bundle.mlflow_callback)
    except BaseException:
        # The trainer constructor already started its IPC server (#1683).
        _teardown_after_failed_setup(training_bundle.trainer)
        raise

    return ExperimentRuntime(
        logger=logger,
        effective_experiment_name=effective_experiment_name,
        prepared_dataset=prepared_dataset,
        training_bundle=training_bundle,
    )
