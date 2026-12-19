"""Evaluation helpers for the main RL training pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from logger import log_banner
from trading_rl.callbacks import ArtifactPaths, MLflowTrainingCallback
from trading_rl.config import DataConfig, ExperimentConfig
from trading_rl.constants import (
    EnvBackend,
    EnvMode,
    EvalSymbolSelection,
    RewardType,
    SplitName,
)
from trading_rl.data.hft import _deduplicate_hft_index_single, _derive_close_hft_single
from trading_rl.data.loading import (
    build_feature_pipeline_with_state,
    load_trading_data,
)
from trading_rl.data.preparation import (
    _drop_incomplete_rows,
    _stamp_dataset_periods_per_year,
    resolve_feature_pipeline,
    symbol_from_path,
)
from trading_rl.envs import AlgorithmicEnvironmentBuilder, EnvBuildParams
from trading_rl.envs.latency import latency_price_frame
from trading_rl.evaluation import (
    EvaluationContext,
    MetricReport,
    build_evaluation_report_for_trainer,
    compute_random_returns_from_prices,
    periods_per_year_from_timeframe,
    run_all_statistical_tests,
)
from trading_rl.evaluation.benchmark_table import (
    build_bench_out,
    save_benchmark_table_artifact,
)
from trading_rl.evaluation.benchmarks import BenchmarkEngine
from trading_rl.evaluation.evaluator import StrategyEvaluatorConfig
from trading_rl.evaluation.report import _periods_per_year_from_index
from trading_rl.evaluation.returns import (
    extract_anytrading_return_series,
    extract_tradingenv_return_series,
    first_traded_row,
    is_anytrading_backend,
    is_broker_backend,
)
from trading_rl.evaluation.statistical_benchmarks import (
    random_policy_positions,
    resolve_random_benchmark_seed,
)
from trading_rl.features import create_default_pipeline
from trading_rl.pipeline.explainability import run_explainability_analysis
from trading_rl.profiler import get_profiler


class EvaluationInterrupted(KeyboardInterrupt):
    """Ctrl-C during evaluation, carrying the splits that were finished."""

    def __init__(self, split_results: dict[str, dict[str, Any]]) -> None:
        super().__init__()
        self.split_results = split_results


@dataclass(frozen=True)
class PipelineSplitResult:
    """Evaluation outputs for one data split."""

    final_reward: float
    last_positions: list[Any]
    evaluation_report: MetricReport
    # Ctrl-C arrived during the optional statistical tests.
    interrupted: bool = False
    # Rollout length actually used for this split (split_ctx.max_steps).
    eval_steps: int | None = None
    # First and last bar the rollout actually covered; the split frame runs far
    # past it whenever eval_steps/eval_fraction cap the horizon.
    eval_window: tuple[Any, Any] | None = None


def build_evaluation_context_for_split(
    *,
    split: str,
    df: pd.DataFrame,
    config: ExperimentConfig,
) -> EvaluationContext:
    """Build an evaluation context for a given data split.

    Args:
        split: Split name ("train", "val", or "test").
        df: DataFrame for this split.
        config: Experiment configuration.
    """
    eval_env = AlgorithmicEnvironmentBuilder().create(
        df, EnvBuildParams.from_config(config), use_memmap=False
    )
    if start := first_traded_row(eval_env):
        df = df.iloc[start:]
    eval_max_steps = min(config.evaluation.resolve_eval_steps(len(df)), len(df) - 1)
    return EvaluationContext(
        split=split,
        df=df,
        env=eval_env,
        max_steps=eval_max_steps,
    )


def compute_strategy_simple_returns_for_split(
    *,
    rollout: Any,
    split_ctx: EvaluationContext,
    config: ExperimentConfig,
) -> np.ndarray:
    from trading_rl.evaluation.returns import (
        RewardSeries,
        extract_tradingenv_return_series,
    )

    reward_type = config.env.reward_type
    backend = config.env.backend

    # Broker values first, as in StrategyEvaluator: a tradingenv reward carries
    # env.reward_scale and clipping, so it is not a return even for log_return.
    if str(backend).lower() == EnvBackend.TRADINGENV:
        return_series = extract_tradingenv_return_series(
            split_ctx.env,
            split_ctx.max_steps,
        )
        if return_series is not None:
            return return_series.to_simple().values

    if is_anytrading_backend(backend):
        return_series = extract_anytrading_return_series(
            split_ctx.env, split_ctx.max_steps
        )
        if return_series is not None:
            return return_series.to_simple().values

    if reward_type == RewardType.LOG_RETURN and not is_broker_backend(backend):
        strategy_log_returns = (
            rollout["next", "reward"]
            .detach()
            .cpu()
            .reshape(-1)
            .numpy()[: split_ctx.max_steps]
        )
        return (
            RewardSeries(
                strategy_log_returns,
                RewardType.LOG_RETURN,
                ruined=rollout["next", "terminated"]
                .cpu()
                .reshape(-1)
                .numpy()[: split_ctx.max_steps],
            )
            .to_return_series()
            .to_simple()
            .values
        )

    return np.array([], dtype=float)


def _make_rollout_progress_callback(max_steps: int) -> Any:
    """Return a tqdm-backed callback for env.rollout(), or None if tqdm is absent."""
    try:
        from tqdm import tqdm
    except ImportError:
        return None, None

    bar = tqdm(
        total=max_steps,
        desc="rollout",
        unit="step",
        dynamic_ncols=True,
        leave=False,
    )

    def _callback(_env: Any, _td: Any) -> None:
        bar.update(1)

    return bar, _callback


def _run_rollout(
    trainer: Any, split_ctx: EvaluationContext, max_steps: int | None = None
) -> Any:
    """Execute a deterministic rollout, falling back from MODE to DETERMINISTIC."""
    from tensordict.nn import InteractionType
    from torchrl.envs.utils import set_exploration_type

    max_steps = split_ctx.max_steps if max_steps is None else max_steps
    bar, callback = _make_rollout_progress_callback(max_steps)
    try:
        with torch.no_grad():
            try:
                with set_exploration_type(InteractionType.MODE):
                    return split_ctx.env.rollout(
                        max_steps=max_steps,
                        policy=trainer.actor,
                        callback=callback,
                    )
            except (NotImplementedError, RuntimeError) as exc:
                if not (
                    isinstance(exc, NotImplementedError)
                    or "does not have a mode" in str(exc)
                    or "analytical mode" in str(exc).lower()
                ):
                    raise
                with set_exploration_type(InteractionType.DETERMINISTIC):
                    return split_ctx.env.rollout(
                        max_steps=max_steps,
                        policy=trainer.actor,
                        callback=callback,
                    )
    finally:
        if bar is not None:
            bar.close()


def _evaluation_strategy_returns(result: Any | None) -> np.ndarray | None:
    simple_returns = getattr(result, "simple_returns", None)
    if simple_returns is None:
        return None
    arr = np.asarray(simple_returns, dtype=float)
    # Return None for empty arrays so build_evaluation_report_for_trainer falls
    # through to TradingEnv broker extraction instead of using an empty array
    # that would produce all-NaN metrics.
    return arr if arr.size > 0 else None


def _evaluation_rollout(result: Any | None) -> Any | None:
    return getattr(result, "rollout", None)


def _scored_steps(
    split_ctx: EvaluationContext,
    strategy_simple_returns: np.ndarray | None,
    rollout: Any | None = None,
) -> int:
    """Number of steps the rollout actually scored, capped at the planned horizon.

    A rollout that ends early (e.g. bankruptcy) scores fewer than
    ``split_ctx.max_steps`` steps; reporting the planned horizon labeled a
    1-2 step result with the full eval_steps window (#1859). Same count as
    ``evaluate``'s ``len(result.simple_returns)``.
    """
    planned = int(split_ctx.max_steps)
    n: int | None = None
    if strategy_simple_returns is not None:
        n = len(strategy_simple_returns)
    elif rollout is not None:
        batch_size = getattr(rollout, "batch_size", None)
        if batch_size is not None and len(batch_size) > 0:
            n = int(batch_size[-1])
    return planned if n is None else max(0, min(n, planned))


def _eval_window(
    split_ctx: EvaluationContext, scored_steps: int | None = None
) -> tuple[Any, Any] | None:
    """Timestamps of the first and last bar the rollout scored."""
    df = split_ctx.df
    if df is None or len(df) == 0:
        return None
    steps = split_ctx.max_steps if scored_steps is None else scored_steps
    last = min(int(steps), len(df) - 1)
    return df.index[0], df.index[last]


def _random_baseline_trials(
    split_ctx: EvaluationContext, config: ExperimentConfig, price_column: str
) -> list[np.ndarray]:
    """One random-policy baseline definition for tables and significance tests.

    Same function the evaluate CLI uses, so the benchmark table's random row, the
    training-time tests and `evaluate` agree for the same split.
    """
    positions, position_probs = random_policy_positions(config.env)
    return compute_random_returns_from_prices(
        latency_price_frame(split_ctx.df, config.env)[price_column],
        split_ctx.max_steps,
        n_trials=config.benchmarks.n_random_trials,
        seed=resolve_random_benchmark_seed(config),
        trading_fees=config.env.trading_fees,
        positions=positions,
        position_probs=position_probs,
        every_n=getattr(config.env, "action_every_n_steps", 1),
        broker_returns=is_broker_backend(getattr(config.env, "backend", None)),
        flat_start=is_anytrading_backend(getattr(config.env, "backend", None)),
    )


def run_statistical_tests_for_split(
    *,
    trainer: Any,
    split_ctx: EvaluationContext,
    config: ExperimentConfig,
    logger: Any,
    strategy_simple_returns: np.ndarray | None = None,
) -> None:
    logger.info("run statistical significance tests split={}", split_ctx.split)
    try:
        if strategy_simple_returns is None:
            rollout = _run_rollout(trainer, split_ctx)
            strategy_simple_returns = compute_strategy_simple_returns_for_split(
                rollout=rollout,
                split_ctx=split_ctx,
                config=config,
            )
        else:
            strategy_simple_returns = np.asarray(strategy_simple_returns, dtype=float)

        price_column = config.env.price_column or "close"
        benchmarks, _bench_meta = BenchmarkEngine.build(
            latency_price_frame(split_ctx.df, config.env),
            config.benchmarks,
            price_column,
            backend=config.env.backend,
        )

        random_trials = None
        if config.benchmarks.is_random:
            logger.info(
                "compute random baseline n_trials={}", config.benchmarks.n_random_trials
            )
            # Isolated so a random-baseline failure drops only that comparison,
            # not the buy-and-hold/TWAP/VWAP tests of the split (#1676).
            try:
                random_trials = _random_baseline_trials(split_ctx, config, price_column)
            except Exception as rand_err:
                logger.warning(
                    "statistical tests: random baseline failed split={} err={}",
                    split_ctx.split,
                    rand_err,
                )

        periods_per_year = _periods_per_year_from_index(
            split_ctx.df
        ) or periods_per_year_from_timeframe(getattr(config.data, "timeframe", "1d"))
        statistical_test_results = run_all_statistical_tests(
            strategy_returns=strategy_simple_returns,
            benchmarks=benchmarks,
            max_steps=split_ctx.max_steps,
            config=config.statistical_testing,
            random_baseline_trials=random_trials,
            periods_per_year=periods_per_year,
            broker_returns=is_broker_backend(config.env.backend),
            flat_start=is_anytrading_backend(config.env.backend),
        )
        MLflowTrainingCallback.log_statistical_tests(
            statistical_test_results,
            split_prefix=split_ctx.split,
            log_to_research_artifacts=config.statistical_testing.log_to_research_artifacts,
            research_artifact_subdir=config.statistical_testing.research_artifact_subdir,
        )
        logger.info("statistical significance tests complete split={}", split_ctx.split)
        import mlflow

        # A resume reopens the run; without an explicit 0 an earlier segment's
        # failure flag would stay the run's latest value (#1942).
        if mlflow.active_run():
            mlflow.log_metric(f"{split_ctx.split}_statistical_tests_failed", 0)
    except Exception:
        logger.opt(exception=True).error(
            "statistical tests failed split={}", split_ctx.split
        )
        try:
            import mlflow

            mlflow.log_metric(f"{split_ctx.split}_statistical_tests_failed", 1)
        except Exception:
            logger.debug(
                "mlflow.log_metric for statistical_tests_failed also failed split={}",
                split_ctx.split,
            )


def _save_benchmark_table_for_split(
    *,
    split: str,
    split_ctx: EvaluationContext,
    config: ExperimentConfig,
    evaluation_report: MetricReport,
    logger: Any,
    strategy_simple_returns: np.ndarray | None = None,
) -> None:
    """Build benchmarks and save the benchmark comparison table artifact."""
    price_column = getattr(config.env, "price_column", None) or "close"
    periods_per_year = _periods_per_year_from_index(
        split_ctx.df
    ) or periods_per_year_from_timeframe(getattr(config.data, "timeframe", "1d"))
    benchmarks, _ = BenchmarkEngine.build(
        latency_price_frame(split_ctx.df, config.env),
        config.benchmarks,
        price_column,
        backend=config.env.backend,
    )

    random_trials: list[np.ndarray] | None = None
    if config.benchmarks.is_random:
        try:
            logger.info(
                "benchmark table: computing random baseline n_trials={} split={}",
                config.benchmarks.n_random_trials,
                split,
            )
            random_trials = _random_baseline_trials(split_ctx, config, price_column)
        except Exception as _rand_err:
            logger.warning(
                "benchmark table: random baseline failed split={} err={}",
                split,
                _rand_err,
            )

    if not benchmarks and not random_trials:
        return

    if strategy_simple_returns is None:
        return_series = extract_tradingenv_return_series(
            split_ctx.env, split_ctx.max_steps
        )
        if return_series is None:
            logger.warning(
                "benchmark table: no strategy returns available for split={}", split
            )
            return
        strategy_simple_returns = return_series.to_simple().values
    else:
        strategy_simple_returns = np.asarray(strategy_simple_returns, dtype=float)

    if strategy_simple_returns.size == 0:
        logger.warning("benchmark table: empty strategy returns for split={}", split)
        return

    bench_out = build_bench_out(
        strategy_simple_returns=strategy_simple_returns,
        benchmarks=benchmarks,
        max_steps=split_ctx.max_steps,
        periods_per_year=periods_per_year,
        random_trials=random_trials,
        broker_returns=is_broker_backend(config.env.backend),
        flat_start=is_anytrading_backend(config.env.backend),
    )
    enabled_metrics = enabled_metric_names(config)
    if enabled_metrics is not None:
        for entry in bench_out.values():
            entry["benchmark_metrics"] = {
                k: v
                for k, v in entry["benchmark_metrics"].items()
                if k in enabled_metrics
            }

    output_dir = Path(config.logging.log_dir) / "benchmark_tables"
    save_benchmark_table_artifact(
        split=split,
        split_df=split_ctx.df.iloc[
            : _scored_steps(split_ctx, strategy_simple_returns) + 1
        ],
        bench_out=bench_out,
        strategy_metrics=filter_metric_report(evaluation_report, enabled_metrics),
        output_dir=output_dir,
    )
    logger.info("benchmark table saved split={} dir={}", split, output_dir)


def enabled_metric_names(config: Any) -> frozenset[str] | None:
    """Metric names the config allows in reports; None keeps every metric.

    The evaluate CLI filters with ``config.metrics.enabled_set``; the
    training-time writers must apply the same filter or the two producers of
    results.json and the benchmark tables disagree on which metrics exist.
    """
    metrics_cfg = getattr(config, "metrics", None)
    return getattr(metrics_cfg, "enabled_set", None)


def filter_metric_report(
    report: MetricReport | dict[str, Any], enabled: frozenset[str] | None
) -> dict[str, Any]:
    """Return the report as a dict holding only ``enabled`` metrics."""
    if isinstance(report, MetricReport):
        return report.to_filtered_dict(enabled)
    if enabled is None:
        return dict(report)
    return {k: v for k, v in report.items() if k in enabled}


def evaluate_split(
    *,
    split: str,
    split_df: pd.DataFrame,
    trainer: Any,
    config: ExperimentConfig,
    algorithm: str,
    logs: dict[str, Any],
    logger: Any,
) -> PipelineSplitResult | None:
    if len(split_df) < 2:
        logger.warning(
            "Skipping {} split evaluation: insufficient data ({} rows)",
            split,
            len(split_df),
        )
        return None

    profiler = get_profiler()
    log_banner(
        logger, f"EVALUATION START  split={split.upper()}  rows={len(split_df):,}"
    )

    with profiler.stage(f"eval_env_build_{split}"):
        split_ctx = build_evaluation_context_for_split(
            split=split, df=split_df, config=config
        )

    # first_traded_row trims the frame (e.g. by the anytrading window), so the
    # untrimmed length check above does not catch a split left with no steps.
    if split_ctx.max_steps < 1:
        logger.warning(
            "Skipping {} split evaluation: no evaluable steps after trimming "
            "({} rows in, {} rows left). The split is shorter than the "
            "backend's observation window.",
            split,
            len(split_df),
            len(split_ctx.df),
        )
        return None

    try:
        with profiler.stage(f"eval_observation_sample_{split}"):
            sample_path = MLflowTrainingCallback.save_observation_sample_artifact(
                split=split,
                df=split_ctx.df,
                output_dir=Path(config.logging.log_dir) / ArtifactPaths.EVAL_DATA,
            )
            logger.info("observation sample saved split={} path={}", split, sample_path)
    except Exception as sample_error:
        logger.warning(
            "observation sample artifact failed split={} err={}", split, sample_error
        )

    # RANDOM samples from the global torch RNG, so its rollout would depend on
    # whatever ran before; `evaluate` reseeds per split, and so must this path
    # for both to produce the same rollout (#1532).
    if str(algorithm).upper() == "RANDOM" and config.seed is not None:
        torch.manual_seed(config.seed)

    with profiler.stage(f"eval_rollout_{split}"):
        eval_output = trainer.evaluate(
            split_ctx.df,
            max_steps=split_ctx.max_steps,
            config=config,
            algorithm=algorithm,
            eval_env=split_ctx.env,
        )
        (
            reward_plot,
            action_plot,
            action_probs_plot,
            split_final_reward,
            split_last_positions,
            equity_curve_plot,
            merged_plot,
        ) = eval_output
    last_eval_result = getattr(eval_output, "result", None)
    strategy_simple_returns = _evaluation_strategy_returns(last_eval_result)
    rollout = _evaluation_rollout(last_eval_result)

    if config.evaluation.log_data and last_eval_result is not None:
        try:
            from trading_rl.callbacks.artifacts import save_eval_rollout_artifact

            save_eval_rollout_artifact(
                split=split,
                last_positions=getattr(last_eval_result, "last_positions", []),
                simple_returns=getattr(
                    last_eval_result, "simple_returns", np.array([])
                ),
                cumulative_returns=getattr(
                    last_eval_result, "cumulative_returns", None
                ),
                df_index=split_ctx.df.index,
                output_dir=Path(config.logging.log_dir) / ArtifactPaths.EVAL_DATA,
                artifact_path_prefix=ArtifactPaths.eval_data(split),
            )
        except Exception as _rd_err:
            logger.warning(
                "rollout data artifact failed split={} err={}", split, _rd_err
            )

    # Merge rollout and equity plot DataFrames so the QMD can re-render at any
    # figure size without re-running the rollout.
    _eval_plots_dict = getattr(last_eval_result, "plots", None) or {}
    _plot_data: dict = {
        **((_eval_plots_dict.get("_rollout_plot_data")) or {}),
        **((_eval_plots_dict.get("_equity_plot_data")) or {}),
    }

    with profiler.stage(f"eval_mlflow_plots_{split}"):
        MLflowTrainingCallback.log_evaluation_plots(
            reward_plot=reward_plot,
            action_plot=action_plot,
            action_probs_plot=action_probs_plot,
            equity_curve_plot=equity_curve_plot,
            logs=logs,
            merged_plot=merged_plot,
            artifact_path_prefix=ArtifactPaths.eval_plots(split),
            debug=getattr(config.logging, "debug_plots", False),
            plot_data=_plot_data or None,
        )

    with profiler.stage(f"eval_report_{split}"):
        split_evaluation_report = build_evaluation_report_for_trainer(
            trainer=trainer,
            df_prices=split_ctx.df,
            max_steps=split_ctx.max_steps,
            config=config,
            eval_env=split_ctx.env,
            rollout=rollout,
            strategy_simple_returns=strategy_simple_returns,
        )
        MLflowTrainingCallback.log_evaluation_report(
            filter_metric_report(split_evaluation_report, enabled_metric_names(config)),
            split_prefix=split,
        )

    try:
        import os
        import tempfile

        import mlflow as _mlflow

        from trading_rl.evaluation.plots import create_metrics_table_figure

        if _mlflow.active_run():
            fig = create_metrics_table_figure(
                split_evaluation_report,
                split=split,
                df=split_ctx.df,
                max_steps=_scored_steps(split_ctx, strategy_simple_returns, rollout),
                enabled=enabled_metric_names(config),
            )
            with tempfile.TemporaryDirectory() as _td:
                _tbl_path = os.path.join(_td, "metrics_table.png")
                fig.savefig(_tbl_path, dpi=150, bbox_inches="tight")
                import matplotlib.pyplot as plt

                plt.close(fig)
                _mlflow.log_artifact(_tbl_path, ArtifactPaths.eval_plots(split))
    except Exception as _mt_err:
        logger.warning("metrics table artifact failed split={} err={}", split, _mt_err)

    try:
        with profiler.stage(f"eval_benchmark_table_{split}"):
            _save_benchmark_table_for_split(
                split=split,
                split_ctx=split_ctx,
                config=config,
                evaluation_report=split_evaluation_report,
                logger=logger,
                strategy_simple_returns=strategy_simple_returns,
            )
    except Exception as _bt_err:
        logger.warning(
            "benchmark table artifact failed split={} err={}", split, _bt_err
        )

    interrupted = False
    if config.statistical_testing.enabled:
        try:
            with profiler.stage(f"eval_statistical_tests_{split}"):
                run_statistical_tests_for_split(
                    trainer=trainer,
                    split_ctx=split_ctx,
                    config=config,
                    logger=logger,
                    strategy_simple_returns=strategy_simple_returns,
                )
        except KeyboardInterrupt:
            interrupted = True
            logger.warning(
                "Statistical tests interrupted for {} split. "
                "Returning main evaluation results without statistical tests...",
                split,
            )

    log_banner(
        logger,
        f"EVALUATION END  split={split.upper()}  reward={split_final_reward:.4f}",
    )
    try:
        return PipelineSplitResult(
            final_reward=split_final_reward,
            last_positions=split_last_positions,
            evaluation_report=split_evaluation_report,
            interrupted=interrupted,
            eval_steps=split_ctx.max_steps,
            eval_window=_eval_window(
                split_ctx,
                _scored_steps(split_ctx, strategy_simple_returns, rollout),
            ),
        )
    finally:
        try:
            split_ctx.env.close()
        except Exception:
            logger.opt(exception=True).debug("eval env close failed split={}", split)


def evaluate_per_symbol(
    *,
    trainer: Any,
    config: ExperimentConfig,
    feature_pipeline_state: dict[str, Any] | None,
    algorithm: str,
    logs: dict[str, Any],
    logger: Any,
) -> dict[str, dict[str, Any]]:
    """Evaluate the pooled-trained model on each symbol independently.

    Loads each file in ``config.data.val_data_paths``, applies the already-fitted
    pooled pipeline (state restored from ``feature_pipeline_state``), and calls
    ``evaluate_split`` with a ``val__<symbol>`` split key per symbol.

    Args:
        trainer: Trained model.
        config: Experiment configuration.
        feature_pipeline_state: Scaler state saved during training (pooled fit).
        algorithm: Algorithm label string.
        logs: Mutable logs dict passed through to evaluate_split.
        logger: Logger instance.

    Returns:
        Dict mapping ``"val__<symbol>"`` to the per-symbol split result dicts.
    """
    val_data_paths = getattr(config.data, "val_data_paths", None) or []
    if not val_data_paths:
        logger.warning("per_symbol_eval=True but val_data_paths is empty — skipping")
        return {}

    filter_lob_levels = getattr(config.data, "filter_lob_levels", None)
    filter_lob_keep_trades = getattr(config.data, "filter_lob_keep_trades", False)
    max_rows_per_file = getattr(config.data, "max_rows_per_file", None)
    mode = str(getattr(config.env, "mode", "")).lower().strip()

    results: dict[str, dict[str, Any]] = {}
    for raw_path in val_data_paths:
        data_path = Path(raw_path)
        # The per-symbol scaler states are keyed by filename prefix (#1603).
        symbol = symbol_from_path(data_path)
        split_key = f"val__{symbol}"
        logger.info("per-symbol eval symbol={} path={}", symbol, data_path)
        try:
            # Same loader as data preparation, which also accepts pickles (#1893).
            df = load_trading_data(str(data_path))
            if max_rows_per_file is not None:
                df = df.iloc[:max_rows_per_file]
            df = _drop_incomplete_rows(df, str(data_path), logger)

            if filter_lob_levels is not None:
                from trading_rl.data.lob_filters import filter_unchanged_lob

                df = filter_unchanged_lob(
                    df, levels=filter_lob_levels, keep_trades=filter_lob_keep_trades
                )

            # Without a feature file, per-day preparation trains on the default
            # pipeline, so the policy expects its columns (#1891, as #1626).
            pipeline = (
                resolve_feature_pipeline(config, logger) or create_default_pipeline()
            )
            restored = build_feature_pipeline_with_state(
                pipeline,
                feature_pipeline_state=feature_pipeline_state,
                symbol=symbol,
            )
            if not restored.restored:
                raise RuntimeError(
                    "pooled feature pipeline state unavailable — refusing to "
                    "fit a fresh pipeline on validation data (would leak "
                    "eval-set statistics into GLOBAL-normalized features)"
                )
            df = pd.concat([df, pipeline.transform(df)], axis=1)

            if mode == EnvMode.HFT:
                df = _derive_close_hft_single(df, data_path.stem, logger)
                if is_broker_backend(config.env.backend):
                    df = _deduplicate_hft_index_single(df, data_path.stem, logger)

            # Data preparation cuts every val file 50/50 into val (first half)
            # and test (second half); scoring the whole file would leak the
            # held-out test rows into the "val" metrics.
            # The cold-start warm-up rows are dropped as in data preparation.
            # Annualized with the factor of the whole file, as the prepared
            # per-symbol files are; the half alone infers too small a factor
            # for 24/7 data (#1874).
            _stamp_dataset_periods_per_year(df)
            df = df.iloc[: len(df) // 2]
            warmup_rows = getattr(config.data, "warmup_rows", 0) or 0
            if warmup_rows:
                df = df.iloc[warmup_rows:]
            validation_size = getattr(config.data, "validation_size", None)
            if validation_size is not None:
                df = df.iloc[:validation_size]

            result = evaluate_split(
                split=split_key,
                split_df=df,
                trainer=trainer,
                config=config,
                algorithm=algorithm,
                logs=logs,
                logger=logger,
            )
            if result is not None:
                results[split_key] = {
                    "final_reward": result.final_reward,
                    "last_positions": result.last_positions,
                    "evaluation_report": result.evaluation_report,
                    "eval_steps": result.eval_steps,
                    "eval_window": result.eval_window,
                }
                if result.interrupted:
                    # Ctrl-C in the statistical tests: keep this symbol's
                    # result but do not carry on with the remaining symbols.
                    raise EvaluationInterrupted(results)
        except EvaluationInterrupted:
            raise
        except KeyboardInterrupt:
            # Carry the finished symbols so the runner can still save them
            # (same contract as evaluate_all_splits, #1145). Caught for the
            # whole iteration: loading and transforming a day file takes most
            # of each symbol's wall time, so a Ctrl-C usually lands there (#1628).
            raise EvaluationInterrupted(results) from None
        except Exception:
            logger.opt(exception=True).error("per-symbol eval failed symbol={}", symbol)

    return results


def evaluate_all_splits(
    *,
    trainer: Any,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: ExperimentConfig,
    algorithm: str,
    logs: dict[str, Any],
    logger: Any,
) -> dict[str, dict[str, Any]]:
    # Project ExperimentConfig to the narrow evaluation config at this boundary.
    # Deeper call chains still receive the full config until those layers are similarly narrowed.
    _eval_config = StrategyEvaluatorConfig.from_experiment_config(config)
    logger.debug(
        "evaluate_all_splits eval_config reward_type={} backend={} periods_per_year={}",
        _eval_config.reward_type,
        _eval_config.backend,
        _eval_config.periods_per_year,
    )

    split_frames = {
        SplitName.TRAIN: train_df,
        SplitName.VAL: val_df,
        SplitName.TEST: test_df,
    }
    split_results: dict[str, dict[str, Any]] = {}

    for split, split_df in split_frames.items():
        try:
            result = evaluate_split(
                split=split,
                split_df=split_df,
                trainer=trainer,
                config=config,
                algorithm=algorithm,
                logs=logs,
                logger=logger,
            )
        except KeyboardInterrupt:
            # A Ctrl-C in this split's rollout must not discard the splits
            # already evaluated; the runner saves whatever is carried.
            raise EvaluationInterrupted(split_results) from None
        if result is None:
            continue
        split_results[split] = {
            "final_reward": result.final_reward,
            "last_positions": result.last_positions,
            "evaluation_report": result.evaluation_report,
            "eval_steps": result.eval_steps,
            "eval_window": result.eval_window,
        }
        if result.interrupted:
            raise EvaluationInterrupted(split_results)

    return split_results


def resolve_primary_split_result(
    split_results: dict[str, dict[str, Any]],
) -> tuple[str | None, float, list[Any], MetricReport]:
    primary_split = next(
        (
            split
            for split in (SplitName.TEST, SplitName.VAL, SplitName.TRAIN)
            if split in split_results
        ),
        None,
    )
    final_reward = (
        split_results[primary_split]["final_reward"] if primary_split else float("nan")
    )
    last_positions = (
        split_results[primary_split]["last_positions"] if primary_split else []
    )
    evaluation_report = (
        split_results[primary_split]["evaluation_report"]
        if primary_split
        else MetricReport.all_nan()
    )
    return primary_split, final_reward, last_positions, evaluation_report


def run_primary_split_explainability(
    *,
    primary_split: str | None,
    trainer: Any,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: ExperimentConfig,
    logger: Any,
) -> None:
    if not primary_split:
        return

    split_frames = {
        SplitName.TRAIN: train_df,
        SplitName.VAL: val_df,
        SplitName.TEST: test_df,
    }
    explainability_ctx = build_evaluation_context_for_split(
        split=primary_split,
        df=split_frames[primary_split],
        config=config,
    )
    try:
        run_explainability_analysis(
            config=config,
            trainer=trainer,
            eval_ctx=explainability_ctx,
            train_df=train_df,
            logger=logger,
            artifact_path_prefix=ArtifactPaths.explainability(primary_split),
        )
    except Exception:
        # A failed explainability pass must not kill the final evaluation.
        logger.opt(exception=True).error(
            "explainability failed split={}", primary_split
        )
    finally:
        try:
            explainability_ctx.env.close()
        except Exception:
            logger.opt(exception=True).debug(
                "explainability env close failed split={}", primary_split
            )


def _pooled_split_rows(data_cfg: Any, split: str) -> int | None:
    """Rows of ``split`` summed over every symbol's prepared file.

    In memmap/pooled mode the train count spans all symbols while the val/test
    frames hold one eval symbol, so adding them mixed bases (#1531). This sums
    the per-symbol prepared files capped at ``<split>_size``, as ``data
    preview`` does. Returns None when the files are unavailable.
    """
    prepared = getattr(data_cfg, "prepared_data_dir", None)
    paths = getattr(data_cfg, "val_data_paths", None) or []
    if not prepared or not paths:
        return None
    import pandas as pd

    cap = getattr(data_cfg, f"{'validation' if split == 'val' else split}_size", None)
    total = 0
    for sym in dict.fromkeys(Path(str(p)).stem.split("_")[0] for p in paths):
        f = Path(prepared) / f"{split}_{sym}_prepared.parquet"
        if not f.exists():
            return None
        n = len(pd.read_parquet(f, columns=[]))
        total += min(n, int(cap)) if cap else n
    return total


def _single_file_symbols(data_cfg: Any) -> list[str]:
    """Symbol label for a run that trains on one ``data_path``.

    ``DataConfig.symbols`` defaults to the BTC/USDT download symbol, so a
    scenario that points ``data_path`` elsewhere without naming its symbols
    would be reported as BTC/USDT. Label it by the file it trains on instead.
    """
    defaults = DataConfig()
    symbols = list(data_cfg.symbols) if data_cfg.symbols else []
    data_path = getattr(data_cfg, "data_path", None)
    if (
        symbols == list(defaults.symbols)
        and data_path
        and data_path != defaults.data_path
    ):
        return [Path(data_path).stem]
    return symbols


def build_final_metrics(
    *,
    config: ExperimentConfig,
    effective_experiment_name: str,
    interrupted: bool,
    logs: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_obs: int,
    n_act: int,
    primary_split: str | None,
    final_reward: float,
    last_positions: list[Any],
    evaluation_report: MetricReport,
    split_results: dict[str, dict[str, Any]],
    total_env_steps: int = 0,
    total_episodes: int = 0,
    train_rows: int | None = None,
) -> dict[str, Any]:
    is_portfolio_backend = config.env.backend == EnvBackend.TRADINGENV
    duration_entries = logs.get("training_duration_s", [])
    training_duration_s = duration_entries[-1] if duration_entries else None

    if config.data.data_paths:
        # Filename prefix, as data preparation groups files (#1895).
        unique_symbols = sorted({symbol_from_path(p) for p in config.data.data_paths})
    else:
        unique_symbols = _single_file_symbols(config.data)

    val_data_paths = getattr(config.data, "val_data_paths", None) or []
    memmap_dir_cfg = getattr(config.data, "memmap_dir", None)
    # Without val_data_paths the streaming build takes every split from one
    # representative training file, picked over data_paths with the same
    # resolver; labelling it with all pooled symbols published a one-symbol
    # score as a pooled one (#1627).
    eval_paths = val_data_paths or list(config.data.data_paths or [])
    if eval_paths and memmap_dir_cfg:
        # Recompute the index rather than reading it back from disk. The
        # resolver is pure in (strategy, n_symbols, seed), so this is the same
        # symbol the dataset was built with -- and it cannot be clobbered by a
        # concurrent run the way the shared .eval_symbol_used file was (#518).
        from trading_rl.data.preparation import _resolve_symbol_index

        strategy = getattr(
            config.data, "eval_symbol_selection", EvalSymbolSelection.FIRST
        )
        idx = _resolve_symbol_index(
            strategy, len(eval_paths), seed=getattr(config, "seed", None)
        )
        val_test_symbols = [symbol_from_path(eval_paths[min(idx, len(eval_paths) - 1)])]
    elif val_data_paths:
        val_test_symbols = sorted({symbol_from_path(p) for p in val_data_paths})
    else:
        val_test_symbols = unique_symbols

    def _row_count(frame: Any) -> int:
        """Row count that does not materialise a LazyDataFrame.

        len() loads the whole split and, with cache_after_load=True, pins it for
        the process lifetime. These sizes are reporting metadata, so they must
        not force a 666 MB load of a split this run may never evaluate -- H4
        sets skip_final_eval=true and still reached here (#519).
        """
        n = getattr(frame, "n_rows", None)
        return int(n) if n is not None else len(frame)

    # Put val/test on the same all-symbol basis as the memmap train count.
    val_rows = _row_count(val_df)
    test_rows = _row_count(test_df)
    if train_rows is not None:
        val_rows = _pooled_split_rows(config.data, "val") or val_rows
        test_rows = _pooled_split_rows(config.data, "test") or test_rows

    def _fmt_ts(ts: Any) -> str:
        if hasattr(ts, "strftime"):
            return ts.strftime("%Y-%m-%d %H:%M:%S UTC")
        return str(ts)[:19]

    split_frames = {
        SplitName.TRAIN: train_df,
        SplitName.VAL: val_df,
        SplitName.TEST: test_df,
    }
    split_symbols = {
        # Streaming (memmap) runs evaluate one day of the eval symbol on train.
        SplitName.TRAIN: val_test_symbols if memmap_dir_cfg else unique_symbols,
        SplitName.VAL: val_test_symbols,
        SplitName.TEST: val_test_symbols,
    }
    enriched_split_results: dict[str, dict[str, Any]] = {}
    for split, result in split_results.items():
        df = split_frames.get(split)
        entry = dict(result)
        window = entry.pop("eval_window", None)
        if window is not None:
            entry["date_start"] = _fmt_ts(window[0])
            entry["date_end"] = _fmt_ts(window[1])
        elif df is not None and not df.empty:
            entry["date_start"] = _fmt_ts(df.index[0])
            entry["date_end"] = _fmt_ts(df.index[-1])
        if split in split_symbols:
            entry["symbols"] = split_symbols[split]
        elif "__" in split:
            # Per-symbol keys (val__AAPL) cover exactly that one symbol.
            entry["symbols"] = [split.split("__", 1)[1]]
        else:
            entry["symbols"] = unique_symbols
        enriched_split_results[split] = entry

    _end_frame = split_frames.get(primary_split) if primary_split else None
    _primary_window = (
        split_results.get(primary_split, {}).get("eval_window")
        if primary_split
        else None
    )

    return {
        "final_reward": final_reward,
        "optimizer_steps": len(logs.get("loss_value", [])),
        "total_env_steps": total_env_steps,
        "total_episodes": int(total_episodes),
        "training_duration_s": training_duration_s,
        # Report the horizon of the split these metrics come from; the val
        # split's resolve_eval_steps ignores the -1 cap and differs per split
        # under eval_fraction.
        "eval_steps": (
            split_results.get(primary_split, {}).get("eval_steps")
            if primary_split
            else None
        )
        or config.evaluation.resolve_eval_steps(_row_count(val_df)),
        # streaming_episode_length always exists on EnvConfig but only applies
        # to memmap streaming; otherwise one episode is the whole train split.
        "episode_length": (
            config.env.streaming_episode_length
            if getattr(config.data, "memmap_dir", None)
            else _row_count(train_df)
        ),
        "interrupted": interrupted,
        (
            "portfolio_weights" if is_portfolio_backend else "last_position_per_episode"
        ): last_positions,
        "data_start_date": str(train_df.index[0]) if not train_df.empty else "unknown",
        # Read the end date off the split that was actually evaluated. Reaching
        # into test_df unconditionally materialised it even when it was never
        # scored (#519); train_df is already resident, so it is a free fallback.
        "data_end_date": (
            str(_primary_window[1])
            if _primary_window is not None
            else str(_end_frame.index[-1])
            if _end_frame is not None and not _end_frame.empty
            else (str(train_df.index[-1]) if not train_df.empty else "unknown")
        ),
        "data_size_total": (
            (_row_count(train_df) if train_rows is None else train_rows)
            + val_rows
            + test_rows
        ),
        "train_size": _row_count(train_df) if train_rows is None else train_rows,
        "validation_size": val_rows,
        "test_size": test_rows,
        "trading_fees": config.env.trading_fees,
        "borrow_interest_rate": config.env.borrow_interest_rate,
        "positions": str(config.env.positions),
        "actor_hidden_dims": config.network.actor_hidden_dims,
        "value_hidden_dims": config.network.value_hidden_dims,
        "n_observations": n_obs,
        "n_actions": n_act,
        "unique_symbols": unique_symbols,
        "experiment_name": effective_experiment_name,
        "evaluation_split": primary_split or "none",
        "seed": config.seed,
        "actor_lr": config.training.actor_lr,
        "value_lr": config.training.value_lr,
        "buffer_size": config.training.buffer_size,
        "evaluation_report": evaluation_report,
        "split_results": enriched_split_results,
    }
