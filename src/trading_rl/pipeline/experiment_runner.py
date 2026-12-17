"""High-level experiment execution orchestration."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow

from logger import get_logger as _get_logger
from trading_rl.config_guardrails import run_guardrail_check
from trading_rl.evaluation.asset_meta import meta_path, write_asset_meta
from trading_rl.pipeline.checkpoint import setup_checkpoint_resumption
from trading_rl.pipeline.evaluation import (
    EvaluationInterrupted,
    build_evaluation_context_for_split,
    build_final_metrics,
    enabled_metric_names,
    evaluate_all_splits,
    evaluate_per_symbol,
    resolve_primary_split_result,
    run_primary_split_explainability,
)
from trading_rl.pipeline.finalization import (
    build_experiment_result,
    log_final_metrics,
    save_final_checkpoint,
)
from trading_rl.pipeline.training import (
    ExperimentEnvironment,
    ExperimentRuntime,
    _configure_experiment_environment,
    build_experiment_runtime,
    setup_mlflow_experiment,
)
from trading_rl.profiler import init_profiler
from trading_rl.trainers.checkpointing import record_evaluated_checkpoint

_logger = _get_logger(__name__)


def _json_default(obj: Any) -> Any:
    import numpy as np

    from trading_rl.evaluation.metrics import MetricReport

    if isinstance(obj, MetricReport):
        return obj.to_dict()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _sanitise(obj: Any) -> Any:
    """Replace NaN/Inf with None so json.dumps produces valid JSON."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitise(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitise(v) for v in obj]
    return obj


def save_training_results_json(
    config: Any,
    final_metrics: dict[str, Any],
    checkpoint: Path | None = None,
) -> Path | None:
    """Write results.json to log_dir in the same format the evaluate command produces.

    ``checkpoint`` is the final checkpoint whose policy produced the metrics.
    It is recorded in evaluated_checkpoint.json, as ``evaluate`` does, so the
    thesis exporter can find the exact run's config and refuse an
    effective_config.yaml written by a later run in the same log dir (#1679).

    This lets export_eval_to_thesis.py work after a training run without
    needing a separate evaluate step.
    """
    try:
        from trading_rl.evaluation.metrics import MetricReport

        split_results: dict[str, Any] = final_metrics.get("split_results", {})
        if not split_results:
            # log_dir is per scenario, so a re-run reuses it. Leaving an older
            # run's results next to this run's checkpoint would let the
            # exporter report those numbers as current (#1726).
            log_dir = Path(config.logging.log_dir)
            for stale in ("results.json", "evaluated_checkpoint.json"):
                stale_path = log_dir / stale
                stale_path.unlink(missing_ok=True)
                meta_path(stale_path).unlink(missing_ok=True)
            _logger.info(
                "save_training_results_json: no split_results; removed stale "
                "results.json/evaluated_checkpoint.json in log_dir={}",
                log_dir,
            )
            return None

        payload: dict[str, Any] = {}
        for split_key, entry in split_results.items():
            evaluation_report = entry.get("evaluation_report")
            last_positions = entry.get("last_positions") or []
            metrics_dict: dict[str, Any] | None = None
            if isinstance(evaluation_report, MetricReport):
                metrics_dict = {
                    k: v
                    for k, v in evaluation_report.to_filtered_dict(
                        enabled_metric_names(config)
                    ).items()
                    if isinstance(v, int | float) and math.isfinite(float(v))
                }
            elif isinstance(evaluation_report, dict):
                metrics_dict = evaluation_report

            payload[split_key] = {
                "split": entry.get("split", split_key),
                "final_reward": entry.get("final_reward"),
                "n_steps": len(last_positions),
                "metrics": metrics_dict or {},
            }

        out_path = Path(config.logging.log_dir) / "results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(_sanitise(payload), indent=2, default=_json_default),
            encoding="utf-8",
        )
        write_asset_meta(out_path, generator="pipeline/experiment_runner.py")
        record_evaluated_checkpoint(
            out_path.parent,
            checkpoint,
            final_metrics.get("total_env_steps"),
            identity={
                "experiment_name": getattr(config, "experiment_name", None),
                "seed": getattr(config, "seed", None),
            },
        )
        _logger.info("results.json written path={}", out_path)
        return out_path
    except Exception:
        _logger.opt(exception=True).warning(
            "save_training_results_json failed — results.json NOT written; "
            "thesis export will use stale data",
        )
        return None


@dataclass(frozen=True)
class TrainingExecutionResult:
    """Outcome of the training phase before final evaluation/finalization."""

    logs: dict[str, Any]
    interrupted: bool


def _teardown_trainer_hooks(runtime: Any) -> None:
    """Stop the trainer's IPC server and hook envs after a failed setup (#1337)."""
    trainer = getattr(getattr(runtime, "training_bundle", None), "trainer", None)
    teardown = getattr(trainer, "teardown_runtime_hooks", None)
    if teardown is not None:
        try:
            teardown()
        except Exception:
            _logger.opt(exception=True).warning("runtime hook teardown failed")


def _resolve_runtime(
    *,
    config: Any,
    environment: ExperimentEnvironment,
    progress_bar: Any,
    checkpoint_path: str | None,
    additional_steps: int | None,
    build_experiment_runtime_fn: Any = build_experiment_runtime,
) -> ExperimentRuntime:
    """Build runtime and optionally resume it from checkpoint metadata."""
    runtime = build_experiment_runtime_fn(
        config=config,
        environment=environment,
        progress_bar=progress_bar,
        create_mlflow_callback=not checkpoint_path,
    )
    if not checkpoint_path:
        return runtime

    train_df = runtime.prepared_dataset.train_df
    try:
        result = setup_checkpoint_resumption(
            checkpoint_path=checkpoint_path,
            trainer=runtime.training_bundle.trainer,
            config=config,
            train_df=train_df,
            effective_experiment_name=runtime.effective_experiment_name,
            additional_steps=additional_steps,
            logger=runtime.logger,
            setup_mlflow_experiment_fn=setup_mlflow_experiment,
            feature_pipeline_state=getattr(
                runtime.prepared_dataset, "feature_pipeline_state", None
            ),
        )
    except BaseException:
        _teardown_trainer_hooks(runtime)
        raise
    return ExperimentRuntime(
        logger=runtime.logger,
        effective_experiment_name=result.effective_experiment_name,
        prepared_dataset=runtime.prepared_dataset,
        training_bundle=runtime.training_bundle.__class__(
            train_env=runtime.training_bundle.train_env,
            trainer=runtime.training_bundle.trainer,
            mlflow_callback=result.mlflow_callback,
            algorithm=runtime.training_bundle.algorithm,
            n_obs=runtime.training_bundle.n_obs,
            n_act=runtime.training_bundle.n_act,
        ),
    )


def _configure_periodic_hooks(
    *,
    runtime: ExperimentRuntime,
    config: Any,
) -> None:
    """Wire periodic mid-training evaluation and explainability hooks.

    Environments are built lazily: only for hooks whose interval is actually
    enabled, so the default config (both intervals None) never pays env
    construction cost nor leaks abandoned envs (#366).
    """
    from trading_rl.trainers.runtime_hooks import SplitEvalContext

    dataset = runtime.prepared_dataset
    trainer = runtime.training_bundle.trainer

    temp_eval_cfg = config.training.temp_eval
    temp_eval_enabled = (
        temp_eval_cfg.interval is not None and temp_eval_cfg.interval > 0
    )
    explainability_interval = getattr(
        config.explainability, "temp_explainability_interval", None
    )
    explainability_enabled = (
        config.explainability.enabled
        and explainability_interval is not None
        and explainability_interval > 0
    )

    if temp_eval_enabled:
        split_map = {
            "train": dataset.train_df,
            "val": dataset.val_df,
            "test": dataset.test_df,
        }

        configured_splits: list[str] = list(temp_eval_cfg.splits)
        temp_eval_max_steps: int = temp_eval_cfg.max_steps

        split_contexts: list[SplitEvalContext] = []
        for split_name in configured_splits:
            df = split_map.get(split_name)
            # len() on a LazyDataFrame loads and caches the whole split for
            # the rest of training; the footer row count is enough here and
            # only the head_rows prefix below is ever read (#1682).
            n_rows = None if df is None else getattr(df, "n_rows", None)
            if df is None or (n_rows if n_rows is not None else len(df)) < 2:
                _logger.warning(
                    "periodic eval: split '{}' not available or too small, skipping",
                    split_name,
                )
                continue
            # Slice df to temp_eval_max_steps rows so the env is small and fast to
            # build; the full split is reserved for final evaluation.
            # +1 row so the env can take the final step; head_rows avoids
            # materialising a lazy split just to slice it.
            temp_df = (
                df.head_rows(temp_eval_max_steps + 1)
                if hasattr(df, "head_rows")
                else df.iloc[: temp_eval_max_steps + 1]
            )
            ctx = build_evaluation_context_for_split(
                split=split_name, df=temp_df, config=config
            )
            split_contexts.append(
                SplitEvalContext(
                    split=split_name,
                    df=ctx.df,
                    # Not ctx.max_steps: that applies eval_fraction, which sizes
                    # only the final evaluation, to the already truncated frame.
                    max_steps=min(len(ctx.df) - 1, temp_eval_max_steps),
                    eval_env=ctx.env,
                )
            )

        trainer.setup_periodic_evaluation(
            splits=split_contexts,
            config=config,
            algorithm=runtime.training_bundle.algorithm,
        )
    else:
        # Keep the trainer-side hook state explicitly disabled even if a
        # previous run on this trainer object configured it.
        trainer.setup_periodic_evaluation(
            splits=[], config=config, algorithm=runtime.training_bundle.algorithm
        )

    if explainability_enabled:
        # Explainability hook continues to use train data only
        train_ctx = build_evaluation_context_for_split(
            split="train", df=dataset.train_df, config=config
        )
        trainer.setup_periodic_explainability(
            df=train_ctx.df,
            max_steps=config.explainability.n_steps,
            config=config,
            eval_env=train_ctx.env,
        )
    else:
        trainer.setup_periodic_explainability(
            df=None, max_steps=0, config=config, eval_env=None
        )


def _tag_interrupted(interrupted: bool) -> None:
    """Record on the MLflow run whether it was cut short.

    Such a run still ends as FINISHED, and a resumed one continues the same run,
    so the tag is reset when training starts.
    """
    if mlflow.active_run() is not None:
        mlflow.set_tag("interrupted", str(interrupted).lower())


def _run_training_phase(
    *,
    runtime: ExperimentRuntime,
) -> TrainingExecutionResult:
    """Run training and normalize interruption handling."""
    logger = runtime.logger
    trainer = runtime.training_bundle.trainer
    mlflow_callback = runtime.training_bundle.mlflow_callback

    trainer.feature_pipeline_state = getattr(
        runtime.prepared_dataset, "feature_pipeline_state", None
    )

    logger.info("start training")
    _tag_interrupted(False)
    interrupted = False
    t0 = time.time()
    try:
        logs = trainer.train(callback=mlflow_callback)
    except KeyboardInterrupt:
        interrupted = True
        _tag_interrupted(True)
        logger.warning(
            "Training interrupted by user (Ctrl-C). "
            "Running final evaluation on current model state..."
        )
        logs = dict(trainer.logs)
        # train() appends the duration only on a normal return, and a resumed
        # run restores the earlier segment's entry, which would be reported as
        # this segment's. Copy the list so the trainer's own logs stay as saved.
        logs["training_duration_s"] = [
            *logs.get("training_duration_s", []),
            time.time() - t0,
        ]
    except Exception:
        # The post-training teardown is never reached when training raises;
        # release the IPC socket and hook eval envs for in-process callers.
        trainer.teardown_runtime_hooks()
        raise
    return TrainingExecutionResult(logs=logs, interrupted=interrupted)


def execute_single_experiment(
    *,
    config: Any,
    experiment_name: str | None = None,
    progress_bar: Any = None,
    checkpoint_path: str | None = None,
    additional_steps: int | None = None,
    build_experiment_runtime_fn: Any = build_experiment_runtime,
) -> dict[str, Any]:
    """Run the end-to-end experiment flow and return the public result payload."""
    run_guardrail_check(config, progress_bar=progress_bar)

    profiler = init_profiler(
        level=config.profiling.level if getattr(config, "profiling", None) else 0
    )

    with profiler.stage("runtime_build"):
        environment = _configure_experiment_environment(config, experiment_name)
        runtime = _resolve_runtime(
            config=config,
            environment=environment,
            progress_bar=progress_bar,
            checkpoint_path=checkpoint_path,
            additional_steps=additional_steps,
            build_experiment_runtime_fn=build_experiment_runtime_fn,
        )
        try:
            _configure_periodic_hooks(runtime=runtime, config=config)
        except BaseException:
            _teardown_trainer_hooks(runtime)
            raise

    with profiler.stage("training"):
        training_result = _run_training_phase(runtime=runtime)

    trainer = runtime.training_bundle.trainer
    prepared_dataset = runtime.prepared_dataset
    logger = runtime.logger

    split_results = {}
    primary_split = None
    final_reward = float("nan")
    last_positions = []
    evaluation_report = {}
    final_checkpoint_path = None

    skip_final_eval = getattr(
        getattr(config, "evaluation", None), "skip_final_eval", False
    )
    if skip_final_eval:
        logger.info(
            "evaluation.skip_final_eval=True: skipping the unconditional "
            "post-training evaluate_all_splits() pass (train/val/test) and "
            "per-symbol/explainability steps that depend on it"
        )

    # A single Ctrl-C anywhere in the post-training phase -- hook teardown,
    # checkpoint save, or evaluation -- degrades to "save partial results and
    # exit cleanly" instead of unwinding past the CLI (which only catches
    # Exception, not KeyboardInterrupt) and killing the process mid-write.
    try:
        # Save before teardown: teardown drops the hooks whose schedule state
        # (eval cadence, progression history) the checkpoint must carry so a
        # resume from the final file keeps the periodic-eval phase (#1657).
        try:
            with profiler.stage("checkpoint_save"):
                final_checkpoint_path = save_final_checkpoint(
                    config=config,
                    effective_experiment_name=runtime.effective_experiment_name,
                    trainer=trainer,
                    checkpoint_path=checkpoint_path,
                    feature_pipeline_state=prepared_dataset.feature_pipeline_state,
                )
        finally:
            # Hook-owned evaluation envs are only needed during training; close
            # them deterministically before final evaluation (#366, #363).
            trainer.teardown_runtime_hooks()

        if not skip_final_eval:
            with profiler.stage("eval_all_splits"):
                split_results = evaluate_all_splits(
                    trainer=trainer,
                    train_df=prepared_dataset.train_df,
                    val_df=prepared_dataset.val_df,
                    test_df=prepared_dataset.test_df,
                    config=config,
                    algorithm=runtime.training_bundle.algorithm,
                    logs=training_result.logs,
                    logger=logger,
                )
            primary_split, final_reward, last_positions, evaluation_report = (
                resolve_primary_split_result(split_results)
            )

            if getattr(getattr(config, "evaluation", None), "per_symbol_eval", False):
                with profiler.stage("eval_per_symbol"):
                    try:
                        per_symbol_results = evaluate_per_symbol(
                            trainer=trainer,
                            config=config,
                            feature_pipeline_state=prepared_dataset.feature_pipeline_state,
                            algorithm=runtime.training_bundle.algorithm,
                            logs=training_result.logs,
                            logger=logger,
                        )
                    except EvaluationInterrupted as interrupt:
                        # Keep the main splits next to the finished symbols;
                        # the handler below only sees the carried results.
                        split_results.update(interrupt.split_results)
                        raise EvaluationInterrupted(split_results) from None
                    split_results.update(per_symbol_results)

            with profiler.stage("explainability"):
                run_primary_split_explainability(
                    primary_split=primary_split,
                    trainer=trainer,
                    train_df=prepared_dataset.train_df,
                    val_df=prepared_dataset.val_df,
                    test_df=prepared_dataset.test_df,
                    config=config,
                    logger=logger,
                )

        with profiler.stage("finalization"):
            final_metrics = build_final_metrics(
                config=config,
                effective_experiment_name=runtime.effective_experiment_name,
                interrupted=training_result.interrupted,
                logs=training_result.logs,
                train_df=prepared_dataset.train_df,
                val_df=prepared_dataset.val_df,
                test_df=prepared_dataset.test_df,
                n_obs=runtime.training_bundle.n_obs,
                n_act=runtime.training_bundle.n_act,
                primary_split=primary_split,
                final_reward=final_reward,
                last_positions=last_positions,
                evaluation_report=evaluation_report,
                split_results=split_results,
                total_env_steps=int(trainer.total_count),
                total_episodes=int(trainer.total_episodes),
                train_rows=prepared_dataset.train_rows,
            )
            log_final_metrics(
                logs=training_result.logs,
                final_metrics=final_metrics,
                mlflow_callback=runtime.training_bundle.mlflow_callback,
            )
    except KeyboardInterrupt as interrupt:
        _tag_interrupted(True)
        split_results = getattr(interrupt, "split_results", split_results)
        logger.warning(
            "Post-training phase interrupted by user (Ctrl-C). "
            "Saving partial results and exiting cleanly..."
        )
        if split_results:
            primary_split, final_reward, last_positions, evaluation_report = (
                resolve_primary_split_result(split_results)
            )
        final_metrics = build_final_metrics(
            config=config,
            effective_experiment_name=runtime.effective_experiment_name,
            interrupted=True,
            logs=training_result.logs,
            train_df=prepared_dataset.train_df,
            val_df=prepared_dataset.val_df,
            test_df=prepared_dataset.test_df,
            n_obs=runtime.training_bundle.n_obs,
            n_act=runtime.training_bundle.n_act,
            primary_split=primary_split,
            final_reward=final_reward,
            last_positions=last_positions,
            evaluation_report=evaluation_report,
            split_results=split_results,
            total_env_steps=int(trainer.total_count),
            total_episodes=int(trainer.total_episodes),
            train_rows=prepared_dataset.train_rows,
        )
        log_final_metrics(
            logs=training_result.logs,
            final_metrics=final_metrics,
            mlflow_callback=runtime.training_bundle.mlflow_callback,
        )
        logger.info("evaluation interrupted results_saved")

    if training_result.interrupted:
        logger.info("training interrupted final_eval=complete")
    else:
        logger.info("training complete")
    logger.info("final reward={:.4f}", final_reward)
    logger.info("save checkpoint path={}", final_checkpoint_path)

    save_training_results_json(config, final_metrics, checkpoint=final_checkpoint_path)

    profiler.print_table()

    return build_experiment_result(
        trainer=trainer,
        logs=training_result.logs,
        interrupted=training_result.interrupted,
        final_metrics=final_metrics,
    )
