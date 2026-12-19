"""Runtime hook orchestration for periodic trainer side effects."""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch

from logger import get_logger
from trading_rl.callbacks.artifacts import ArtifactPaths
from trading_rl.ipc import IpcServer

logger = get_logger(__name__)


@contextmanager
def preserved_global_rng() -> Iterator[None]:
    """Restore the global torch, NumPy and ``random`` RNG states on exit.

    Read-only diagnostics run mid-training (permutation importance shuffles
    with ``torch.randperm``) draw from the same global generators as
    exploration noise and replay sampling. Without this, enabling a
    diagnostic changes the training trajectory for a fixed seed (#1727).
    """
    torch_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    )
    np_state = np.random.get_state()
    py_state = random.getstate()
    try:
        yield
    finally:
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        np.random.set_state(np_state)
        random.setstate(py_state)


class RuntimeTracker(Protocol):
    """Tracking port required by periodic runtime hooks."""

    def is_tracking_active(self) -> bool: ...

    def log_metric(
        self, key: str, value: float, *, step: int | None = None
    ) -> None: ...

    def log_artifact(self, path: str, artifact_dir: str | None = None) -> None: ...

    def log_evaluation_plots(self, **kwargs: Any) -> None: ...


def log_periodic_eval_metrics(
    tracker: RuntimeTracker,
    metric_report: Any,
    *,
    split: str,
    step: int,
    enabled: frozenset[str] | None,
) -> None:
    """Log a periodic evaluation's finite metrics as ``eval_<split>_<key>``.

    Only ``enabled`` metrics are logged, the filter the final evaluation and
    the evaluate CLI apply; logging every report field put metrics the config
    turned off into the periodic MLflow series (#1931).

    Args:
        tracker: Tracking port receiving the metrics.
        metric_report: ``MetricReport`` of the evaluation rollout.
        split: Split name used in the metric key.
        step: Training step the metrics are logged at.
        enabled: Metric names to keep; None keeps every metric.
    """
    import math

    for key, value in metric_report.to_filtered_dict(enabled).items():
        if isinstance(value, float) and math.isfinite(value):
            tracker.log_metric(f"eval_{split}_{key}", value, step=step)


@dataclass
class SplitEvalContext:
    """One split's data and environment for periodic evaluation."""

    split: str
    df: Any
    max_steps: int
    eval_env: Any = None


@dataclass
class PeriodicEvaluationHook:
    """Periodic evaluation configuration."""

    splits: list[SplitEvalContext]
    config: Any
    algorithm: str
    last_step: int = 0
    effective_interval: int = 0  # current eval cadence (may be shortened in dense mode)
    dense_reward_history: dict = field(default_factory=dict)  # split → [(step, reward)]


@dataclass
class PeriodicExplainabilityHook:
    """Periodic explainability configuration."""

    df: Any
    max_steps: int
    config: Any
    eval_env: Any = None
    last_step: int = 0


# Cap on retained progression checkpoints per split. Each holds a full
# ReturnSeries, and the plot re-renders the whole history at every periodic
# eval, so an unbounded list costs both memory and render time (#516).
_MAX_PROGRESSION_CHECKPOINTS = 25


_DENSE_EVAL_MIN_BASELINE = 1e-3


class TrainerRuntimeHooks:
    """Manage optional periodic work triggered from the training loop."""

    _MAX_HOOK_FAILURES = 3

    def __init__(self, trainer: Any):
        self.trainer = trainer
        self._evaluation: PeriodicEvaluationHook | None = None
        self._explainability: PeriodicExplainabilityHook | None = None
        # Per split: one split always failing while another succeeded reset a
        # shared counter every pass, so the abort never fired.
        self._eval_consecutive_failures: dict[str, int] = {}
        self._explainability_consecutive_failures = 0
        self._progression_history: dict[str, list[tuple[int, Any]]] = {}
        self._price_plots_logged: set[str] = set()
        self._resume_schedule: dict[str, Any] = {}
        self._resume_step: int | None = None
        self._ipc: IpcServer | None = None
        if getattr(getattr(trainer, "config", None), "ipc_enabled", False):
            self._ipc = IpcServer(trainer)
            try:
                self._ipc.start()
            except OSError as exc:
                # IPC is a read-only convenience; a socket that cannot be
                # bound (permissions, full /tmp) must not abort training.
                logger.warning("ipc server disabled err={}", exc)
                self._ipc.stop()
                self._ipc = None

    def _current_step(self) -> int:
        return int(getattr(self.trainer, "total_count", 0) or 0)

    def resume_at(self, step: int, schedule: dict | None = None) -> None:
        """Count the hook cadence from a restored step, not from zero.

        Otherwise the first batch after a resume always ran a full evaluation
        and explainability pass, whatever the configured interval. ``schedule``
        carries the checkpointed last fire steps; the restored step is only the
        fallback (it equals the last fire step for a periodic checkpoint of the
        same interval, not for a final or interrupt one).
        """
        self._resume_step = step
        self._resume_schedule = dict(schedule or {})
        if self._evaluation is not None:
            self._evaluation.last_step = self._initial_last_step("evaluation")
            interval = self._restored_effective_interval(
                getattr(
                    getattr(self._evaluation.config, "training", None),
                    "temp_eval",
                    None,
                )
            )
            if interval > 0:
                self._evaluation.effective_interval = interval
            self._restore_dense_history(self._evaluation)
        if self._explainability is not None:
            self._explainability.last_step = self._initial_last_step("explainability")
        self._restore_progression_history()

    def _initial_last_step(self, name: str) -> int:
        """Last fire step of a hook: the checkpointed one, else the resume step."""
        saved = self._resume_schedule.get(name)
        if saved is not None:
            return int(saved)
        if self._resume_step is not None:
            return self._resume_step
        return self._current_step()

    def _restored_effective_interval(self, temp_eval_cfg: Any) -> int:
        """Saved dense-eval cadence, or 0 when it must not carry over.

        The saved interval is only a dense-eval decision made under the same
        configuration. With dense eval off, or a changed ``temp_eval.interval``,
        the configured interval has to win; otherwise the old cadence sticks.
        """
        interval = int(self._resume_schedule.get("effective_interval") or 0)
        if interval <= 0 or not getattr(temp_eval_cfg, "dense_enabled", False):
            return 0
        saved_base = self._resume_schedule.get("base_interval")
        if saved_base is not None and int(saved_base) != int(temp_eval_cfg.interval):
            return 0
        return interval

    def _restore_dense_history(self, hook: PeriodicEvaluationHook) -> None:
        """Continue the dense-eval trend from the checkpoint, not from empty.

        Otherwise no density vote happens after a resume until ``dense_min_evals``
        new evaluations have accumulated.
        """
        saved = self._resume_schedule.get("dense_history")
        if not saved:
            return
        hook.dense_reward_history = {
            # Checkpoints written before #1816 hold SplitName keys.
            str(split): [(int(step), float(signal)) for step, signal in entries]
            for split, entries in saved.items()
        }

    def _restore_progression_history(self) -> None:
        """Rebuild the equity-progression history saved in the checkpoint.

        Without it a resumed run re-uploads the progression plots from the
        post-resume evaluations only, overwriting the earlier ones (#1451).
        Checkpoints without the field start from an empty history.
        """
        saved = self._resume_schedule.get("progression_history")
        if not saved:
            return
        from trading_rl.evaluation.returns import ReturnSeries

        self._progression_history = {
            # Checkpoints written before #1816 hold SplitName keys.
            str(split): [
                (
                    int(entry["step"]),
                    ReturnSeries(
                        np.asarray(entry["values"], dtype=float),
                        entry["kind"],
                        name=str(entry.get("name", "strategy")),
                        includes_initial=bool(entry.get("includes_initial", False)),
                    ),
                )
                for entry in entries[-_MAX_PROGRESSION_CHECKPOINTS:]
            ]
            for split, entries in saved.items()
        }

    def _progression_history_state(self) -> dict[str, list[dict[str, Any]]]:
        """Progression history as plain types, readable with weights_only=True."""
        return {
            # str keys: in memory they are SplitName members, which
            # weights_only=True refuses to unpickle (#1816).
            str(split): [
                {
                    "step": int(step),
                    # A float64 tensor keeps the values exact and loads under
                    # weights_only=True, unlike a pickled ReturnSeries.
                    "values": torch.as_tensor(np.asarray(rs.values, dtype=np.float64)),
                    "kind": str(rs.kind.value),
                    "name": str(rs.name),
                    "includes_initial": bool(rs.includes_initial),
                }
                for step, rs in entries[-_MAX_PROGRESSION_CHECKPOINTS:]
            ]
            for split, entries in self._progression_history.items()
            if entries
        }

    def schedule_state(self) -> dict[str, Any]:
        """Hook state persisted so a resume keeps the cadence and plot history."""
        state: dict[str, Any] = {}
        if self._evaluation is not None:
            state["evaluation"] = int(self._evaluation.last_step)
            state["effective_interval"] = int(self._evaluation.effective_interval)
            base = getattr(
                getattr(
                    getattr(self._evaluation.config, "training", None),
                    "temp_eval",
                    None,
                ),
                "interval",
                None,
            )
            if base:
                state["base_interval"] = int(base)
            if self._evaluation.dense_reward_history:
                # Lists, not tuples, and str keys, not SplitName members:
                # checkpoints are read with weights_only=True (#1816).
                state["dense_history"] = {
                    str(split): [[int(step), float(signal)] for step, signal in entries]
                    for split, entries in self._evaluation.dense_reward_history.items()
                }
        if self._explainability is not None:
            state["explainability"] = int(self._explainability.last_step)
        progression = self._progression_history_state()
        if progression:
            state["progression_history"] = progression
        return state

    def _tracker(self) -> RuntimeTracker | None:
        tracker = getattr(self.trainer, "callback", None)
        if tracker is None or not hasattr(tracker, "is_tracking_active"):
            return None
        return tracker

    def _active_tracker(self) -> RuntimeTracker | None:
        tracker = self._tracker()
        return tracker if tracker is not None and tracker.is_tracking_active() else None

    def configure_periodic_evaluation(
        self,
        *,
        splits: list[SplitEvalContext],
        config: Any,
        algorithm: str,
    ) -> None:
        """Enable or disable temporary periodic evaluation.

        Args:
            splits: One SplitEvalContext per split to evaluate (e.g. train, val).
            config: Full experiment config.
            algorithm: Algorithm label used in plot titles.
        """
        temp_eval_cfg = config.training.temp_eval
        eval_interval = temp_eval_cfg.interval
        if eval_interval is None or eval_interval <= 0:
            logger.info("periodic evaluation disabled (temp_eval.interval not set)")
            self._evaluation = None
            return

        self._evaluation = PeriodicEvaluationHook(
            splits=splits,
            config=config,
            algorithm=algorithm,
            effective_interval=eval_interval,
            last_step=self._initial_last_step("evaluation"),
        )
        restored = self._restored_effective_interval(temp_eval_cfg)
        if restored > 0:
            self._evaluation.effective_interval = restored
        self._restore_dense_history(self._evaluation)
        split_names = [s.split for s in splits]
        logger.info(
            "periodic evaluation enabled interval={} splits={} dense_eval={}",
            eval_interval,
            split_names,
            temp_eval_cfg.dense_enabled,
        )

    def configure_periodic_explainability(
        self,
        *,
        df: Any,
        max_steps: int,
        config: Any,
        eval_env: Any = None,
    ) -> None:
        """Enable or disable temporary periodic explainability."""
        explainability_interval = getattr(
            config.explainability, "temp_explainability_interval", None
        )
        if explainability_interval is None or explainability_interval <= 0:
            logger.info(
                "periodic explainability disabled (temp_explainability_interval not set)"
            )
            self._explainability = None
            return
        if not config.explainability.enabled:
            logger.info(
                "periodic explainability disabled (explainability.enabled is False)"
            )
            self._explainability = None
            return

        self._explainability = PeriodicExplainabilityHook(
            df=df,
            max_steps=max_steps,
            config=config,
            eval_env=eval_env,
            last_step=self._initial_last_step("explainability"),
        )
        logger.info(
            "Periodic explainability enabled: will analyze every {} training steps",
            explainability_interval,
        )

    def maybe_run(self, step_number: int) -> None:
        """Run any configured hooks whose cadence has been reached."""
        self._maybe_run_evaluation(step_number)
        self._maybe_run_explainability(step_number)

    @staticmethod
    def _close_env_safely(env: Any) -> None:
        """Close an evaluation environment, tolerating envs without close()."""
        if env is None:
            return
        try:
            env.close()
        except Exception:
            logger.debug("hook eval env close raised; continuing teardown")

    def teardown(self) -> None:
        """Deterministically close hook-owned evaluation environments.

        These envs are separate from the training environment and would
        otherwise be reclaimed only by garbage collection, which compounds
        across sequential in-process trials (#363, #366).
        """
        if self._ipc is not None:
            self._ipc.stop()
            self._ipc = None
        if self._evaluation is not None:
            for ctx in self._evaluation.splits:
                self._close_env_safely(ctx.eval_env)
            self._evaluation = None
        if self._explainability is not None:
            self._close_env_safely(self._explainability.eval_env)
            self._explainability = None
        # Release the retained ReturnSeries arrays too, not just the envs (#516).
        self._progression_history.clear()
        self._price_plots_logged.clear()

    def _maybe_run_evaluation(self, step_number: int) -> None:
        hook = self._evaluation
        if hook is None:
            return

        if step_number - hook.last_step < hook.effective_interval:
            return

        # Evaluation diagnostics (e.g. PPO's action-probability rollout) sample
        # from the global generators the collector also uses; without this,
        # enabling temp_eval changes training for a fixed seed (#1817, #1727).
        with preserved_global_rng():
            self._run_temporary_evaluation(step_number, hook)
        hook.last_step = step_number

    def _maybe_run_explainability(self, step_number: int) -> None:
        hook = self._explainability
        if hook is None:
            return

        explainability_interval = (
            hook.config.explainability.temp_explainability_interval
        )
        if step_number - hook.last_step < explainability_interval:
            return

        self._run_temporary_explainability(step_number, hook)
        hook.last_step = step_number

    def _log_price_plot_once(
        self, split_ctx: SplitEvalContext, hook: PeriodicEvaluationHook
    ) -> None:
        """Save the underlying close price plot to evaluation_plots_temp/{split}/ once."""
        import os
        import tempfile

        tracker = self._active_tracker()
        if tracker is None:
            return
        try:
            from trading_rl.callbacks.artifacts import ArtifactPaths
            from trading_rl.evaluation.plots import create_price_plot
            from trading_rl.evaluation.thesis_theme import (
                FIGURE_HEIGHT,
                FIGURE_WIDTH,
                PLOT_DPI,
            )
            from trading_rl.evaluation.thesis_theme import (
                save_plot as _save_plot,
            )

            price_column = (
                getattr(getattr(hook.config, "env", None), "price_column", None)
                or "close"
            )
            plot = create_price_plot(split_ctx.df, price_column=price_column)
            if plot is None:
                logger.warning(
                    "price plot: column {} not found in split={} df (columns={})",
                    price_column,
                    split_ctx.split,
                    list(split_ctx.df.columns)[:10],
                )
                return
            artifact_dir = f"{ArtifactPaths.EVAL_PLOTS_TEMP}/{split_ctx.split}"
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "close_price.png")
                _save_plot(
                    plot,
                    path,
                    width=FIGURE_WIDTH * 2,
                    height=FIGURE_HEIGHT * 1.5,
                    dpi=PLOT_DPI,
                )
                tracker.log_artifact(path, artifact_dir)
            logger.info(
                "price plot logged split={} column={}", split_ctx.split, price_column
            )
        except Exception:
            logger.opt(exception=True).warning(
                "price plot failed split={}", split_ctx.split
            )

    def _run_temporary_evaluation(
        self,
        step_number: int,
        hook: PeriodicEvaluationHook,
    ) -> None:
        """Run evaluation during training and log artifacts without affecting control flow."""
        import math
        import time

        _t_total = time.monotonic()
        split_names = [s.split for s in hook.splits]
        logger.info(
            "run temporary evaluation step={} splits={}",
            step_number,
            split_names,
        )

        density_votes: list[bool | None] = []
        for split_ctx in hook.splits:
            _t_split = time.monotonic()
            logger.info(
                "temp eval split={} max_steps={} df_rows={}",
                split_ctx.split,
                split_ctx.max_steps,
                len(split_ctx.df),
            )
            try:
                _t = time.monotonic()
                eval_output = self.trainer.evaluate(
                    df=split_ctx.df,
                    max_steps=split_ctx.max_steps,
                    config=hook.config,
                    algorithm=hook.algorithm,
                    eval_env=split_ctx.eval_env,
                )
                (
                    reward_plot,
                    action_plot,
                    action_probs_plot,
                    final_reward,
                    _last_positions,
                    equity_curve_plot,
                    merged_plot,
                ) = eval_output
                last_eval_result = getattr(eval_output, "result", None)
                logger.info(
                    "temp eval: trainer.evaluate split={} elapsed_s={:.3f}",
                    split_ctx.split,
                    time.monotonic() - _t,
                )

                # Compute full MetricReport from the completed rollout
                try:
                    from trading_rl.evaluation.report import (
                        build_evaluation_report_for_trainer,
                    )
                    from trading_rl.pipeline.evaluation import (
                        _evaluation_rollout,
                        _evaluation_strategy_returns,
                    )

                    metric_report = build_evaluation_report_for_trainer(
                        trainer=self.trainer,
                        df_prices=split_ctx.df,
                        max_steps=split_ctx.max_steps,
                        config=hook.config,
                        eval_env=split_ctx.eval_env,
                        rollout=_evaluation_rollout(last_eval_result),
                        strategy_simple_returns=_evaluation_strategy_returns(
                            last_eval_result
                        ),
                    )
                except Exception:
                    logger.opt(exception=True).warning(
                        "temp eval: MetricReport failed split={}", split_ctx.split
                    )
                    metric_report = None

                if metric_report is not None:
                    _sharpe = metric_report.sharpe_ratio
                    _sortino = metric_report.sortino_ratio
                    _tot_ret = metric_report.total_return
                    logger.info(
                        "temp eval metrics split={} sharpe={:.3f} sortino={:.3f} total_return={:.3f}",
                        split_ctx.split,
                        _sharpe if math.isfinite(_sharpe) else float("nan"),
                        _sortino if math.isfinite(_sortino) else float("nan"),
                        _tot_ret if math.isfinite(_tot_ret) else float("nan"),
                    )
                else:
                    logger.warning(
                        "temp eval: metric report unavailable split={} (Sharpe/Sortino will not be logged)",
                        split_ctx.split,
                    )

                # Collect a ReturnSeries for the equity progression plot.
                # Stage in a local variable — only committed to shared
                # _progression_history in the else-clause below so that a
                # failure anywhere in the outer try leaves history unmodified.
                _staged_prog_entry: tuple | None = None
                try:
                    from trading_rl.evaluation.returns import ReturnKind, ReturnSeries

                    _eval_result = last_eval_result
                    if _eval_result is not None:
                        _rs = getattr(_eval_result, "return_series", None)
                        if _rs is None:
                            _simple = getattr(_eval_result, "simple_returns", None)
                            if _simple is not None and len(_simple) > 0:
                                _rs = ReturnSeries(_simple, ReturnKind.SIMPLE)
                        if _rs is not None:
                            _staged_prog_entry = (step_number, _rs)
                            logger.debug(
                                "temp eval: progression entry staged split={} step={}",
                                split_ctx.split,
                                step_number,
                            )
                except Exception:
                    logger.opt(exception=True).warning(
                        "temp eval: progression history collect failed split={}",
                        split_ctx.split,
                    )

                tracker = self._active_tracker()
                if tracker is not None:
                    # Log the underlying close price plot once per split (not per step).
                    if split_ctx.split not in self._price_plots_logged:
                        self._log_price_plot_once(split_ctx, hook)
                        self._price_plots_logged.add(split_ctx.split)

                    artifact_prefix = ArtifactPaths.eval_plots_temp(
                        split_ctx.split, step_number
                    )
                    _t = time.monotonic()
                    _plot_data = None
                    _last_result = last_eval_result
                    if _last_result is not None and _last_result.plots:
                        _rollout = _last_result.plots.get("_rollout_plot_data")
                        _equity = _last_result.plots.get("_equity_plot_data")
                        if _rollout or _equity:
                            _plot_data = {**(_rollout or {}), **(_equity or {})}
                    tracker.log_evaluation_plots(
                        reward_plot=reward_plot,
                        action_plot=action_plot,
                        action_probs_plot=action_probs_plot,
                        equity_curve_plot=equity_curve_plot,
                        logs=None,
                        merged_plot=merged_plot,
                        artifact_path_prefix=artifact_prefix,
                        debug=getattr(hook.config.logging, "debug_plots", False),
                        plot_data=_plot_data,
                    )
                    logger.trace(
                        "temp eval: mlflow upload split={} elapsed_s={:.3f}",
                        split_ctx.split,
                        time.monotonic() - _t,
                    )
                    # Upload equity progression plot (all committed checkpoints
                    # plus the staged entry for this step, without mutating history).
                    _prog_history = self._progression_history.get(
                        split_ctx.split, []
                    ) + ([_staged_prog_entry] if _staged_prog_entry is not None else [])
                    if len(_prog_history) >= 2:
                        try:
                            import os
                            import tempfile

                            from trading_rl.evaluation.plots import (
                                create_equity_progression_plot,
                            )
                            from trading_rl.evaluation.thesis_theme import (
                                FIGURE_HEIGHT,
                                FIGURE_WIDTH,
                                PLOT_DPI,
                            )
                            from trading_rl.evaluation.thesis_theme import (
                                save_plot as _save_plot,
                            )

                            # Rescale to the run's own capital, as the equity
                            # curve and train/val progression plots do (#1619).
                            _prog_plot = create_equity_progression_plot(
                                _prog_history,
                                initial_portfolio_value=hook.config.env.initial_portfolio_value,
                            )
                            if _prog_plot is not None:
                                with tempfile.TemporaryDirectory() as _tmpdir:
                                    _tmp_path = os.path.join(_tmpdir, "progression.png")
                                    _save_plot(
                                        _prog_plot,
                                        _tmp_path,
                                        width=FIGURE_WIDTH * 1.5,
                                        height=FIGURE_HEIGHT * 1.5,
                                        dpi=PLOT_DPI,
                                    )
                                    tracker.log_artifact(
                                        _tmp_path,
                                        f"evaluation_plots_temp/{split_ctx.split}",
                                    )
                                logger.trace(
                                    "temp eval: progression plot uploaded split={} checkpoints={}",
                                    split_ctx.split,
                                    len(_prog_history),
                                )
                        except Exception:
                            logger.opt(exception=True).error(
                                "temp eval: progression plot failed split={}",
                                split_ctx.split,
                            )

                    tracker.log_metric(
                        f"eval_{split_ctx.split}_reward",
                        final_reward,
                        step=step_number,
                    )
                    from trading_rl.pipeline.evaluation import enabled_metric_names

                    enabled_metrics = enabled_metric_names(hook.config)
                    if metric_report is not None:
                        log_periodic_eval_metrics(
                            tracker,
                            metric_report,
                            split=split_ctx.split,
                            step=step_number,
                            enabled=enabled_metrics,
                        )
                    if metric_report is not None:
                        try:
                            import os
                            import tempfile

                            from trading_rl.evaluation.plots import (
                                create_metrics_table_figure,
                            )

                            fig = create_metrics_table_figure(
                                metric_report,
                                step=step_number,
                                split=split_ctx.split,
                                df=split_ctx.df,
                                max_steps=split_ctx.max_steps,
                                enabled=enabled_metrics,
                            )
                            with tempfile.TemporaryDirectory() as _tmpdir:
                                _tbl_path = os.path.join(_tmpdir, "metrics_table.png")
                                fig.savefig(_tbl_path, dpi=150, bbox_inches="tight")
                                import matplotlib.pyplot as _plt

                                _plt.close(fig)
                                tracker.log_artifact(_tbl_path, artifact_prefix)
                            logger.debug(
                                "temp eval: metrics table saved split={} step={}",
                                split_ctx.split,
                                step_number,
                            )
                        except Exception:
                            logger.opt(exception=True).warning(
                                "temp eval: metrics table failed split={} step={}",
                                split_ctx.split,
                                step_number,
                            )
                    if hook.config.training.temp_eval.log_data:
                        last_result = last_eval_result
                        if last_result is not None:
                            try:
                                from pathlib import Path as _Path

                                import numpy as _np

                                from trading_rl.callbacks.artifacts import (
                                    save_eval_rollout_artifact,
                                )

                                save_eval_rollout_artifact(
                                    split=f"{split_ctx.split}_step_{step_number:08d}",
                                    last_positions=getattr(
                                        last_result, "last_positions", []
                                    ),
                                    simple_returns=getattr(
                                        last_result, "simple_returns", _np.array([])
                                    ),
                                    cumulative_returns=getattr(
                                        last_result, "cumulative_returns", None
                                    ),
                                    df_index=split_ctx.df.index,
                                    output_dir=_Path(hook.config.logging.log_dir)
                                    / ArtifactPaths.EVAL_DATA_TEMP,
                                    artifact_path_prefix=ArtifactPaths.eval_data_temp(
                                        split_ctx.split, step_number
                                    ),
                                )
                            except Exception:
                                logger.opt(exception=True).warning(
                                    "temp eval: rollout data artifact failed split={} step={}",
                                    split_ctx.split,
                                    step_number,
                                )
                    _elapsed = time.monotonic() - _t_split
                    logger.info(
                        "temp eval complete split={} reward={:.6f} artifacts={} elapsed_s={:.3f}",
                        split_ctx.split,
                        final_reward,
                        artifact_prefix,
                        _elapsed,
                    )
                else:
                    logger.warning(
                        "no active mlflow run, skip temp evaluation logging split={}",
                        split_ctx.split,
                    )
            except Exception as exc:
                failures = self._eval_consecutive_failures.get(split_ctx.split, 0) + 1
                self._eval_consecutive_failures[split_ctx.split] = failures
                logger.opt(exception=True).error(
                    "temp eval failed split={} step={} elapsed_s={:.2f} (failure {}/{})",
                    split_ctx.split,
                    step_number,
                    time.monotonic() - _t_split,
                    failures,
                    self._MAX_HOOK_FAILURES,
                )
                if failures >= self._MAX_HOOK_FAILURES:
                    raise RuntimeError(
                        f"Periodic eval hook failed {self._MAX_HOOK_FAILURES} consecutive times; "
                        "aborting training. Check logs above for the root cause."
                    ) from exc
            else:
                self._eval_consecutive_failures[split_ctx.split] = 0
                # Commit the staged progression entry now that the full
                # evaluation succeeded — history is only modified on success.
                if _staged_prog_entry is not None:
                    _hist = self._progression_history.setdefault(split_ctx.split, [])
                    _hist.append(_staged_prog_entry)
                    # Each entry holds a full ReturnSeries (up to
                    # temp_eval.max_steps float64). Append-only, this grew for
                    # the length of the run (#516). Keep the first entry as the
                    # baseline and drop the oldest interior one.
                    if len(_hist) > _MAX_PROGRESSION_CHECKPOINTS:
                        del _hist[1]
                    logger.trace(
                        "temp eval: progression entry committed split={} step={} n={}",
                        split_ctx.split,
                        step_number,
                        len(self._progression_history[split_ctx.split]),
                    )
                if metric_report is not None:
                    density_votes.append(
                        self._update_eval_density(
                            hook,
                            split_ctx.split,
                            metric_report.total_return,
                            step_number,
                        )
                    )
        self._apply_eval_density(hook, density_votes)

        # Create and upload train/val progression plot (if we have both splits)
        tracker = self._active_tracker()
        if tracker is not None:
            train_history = self._progression_history.get("train", [])
            val_history = self._progression_history.get("val", [])
            if max(len(train_history), len(val_history)) >= 2:
                try:
                    import os
                    import tempfile

                    from trading_rl.evaluation.plots import (
                        create_train_val_progression_plot,
                    )
                    from trading_rl.evaluation.thesis_theme import (
                        FIGURE_HEIGHT,
                        FIGURE_WIDTH,
                        PLOT_DPI,
                    )
                    from trading_rl.evaluation.thesis_theme import (
                        save_plot as _save_plot,
                    )

                    _prog_plot = create_train_val_progression_plot(
                        train_history,
                        val_history,
                        initial_portfolio_value=hook.config.env.initial_portfolio_value,
                        metric="total_return",
                    )
                    if _prog_plot is not None:
                        with tempfile.TemporaryDirectory() as _tmpdir:
                            _tmp_path = os.path.join(
                                _tmpdir, "train_val_progression.png"
                            )
                            _save_plot(
                                _prog_plot,
                                _tmp_path,
                                width=FIGURE_WIDTH * 2,
                                height=FIGURE_HEIGHT * 1.5,
                                dpi=PLOT_DPI,
                            )
                            tracker.log_artifact(
                                _tmp_path,
                                "evaluation_plots_temp",
                            )
                        logger.trace(
                            "temp eval: train/val progression plot uploaded train_checkpoints={} val_checkpoints={}",
                            len(train_history),
                            len(val_history),
                        )
                except Exception:
                    logger.opt(exception=True).error(
                        "temp eval: train/val progression plot failed",
                    )

        logger.info(
            "temp eval all splits done step={} total_elapsed_s={:.3f}",
            step_number,
            time.monotonic() - _t_total,
        )

    def _update_eval_density(
        self,
        hook: PeriodicEvaluationHook,
        split: str,
        signal: float,
        step: int,
    ) -> bool | None:
        """Record one split's signal and vote on the eval cadence.

        Votes True (dense) when the most recent `window` evaluations show a
        relative improvement of at least `threshold` over the preceding `window`,
        False (restore) once improvement has flattened out, None otherwise.
        `_apply_eval_density` combines the votes of all splits: applying each
        split's verdict in turn left the last split evaluated in charge.
        """
        import math

        cfg = hook.config.training.temp_eval
        if not cfg.dense_enabled:
            return None
        if not math.isfinite(signal):
            return None

        window: int = cfg.dense_window
        threshold: float = cfg.dense_improvement_threshold
        min_evals: int = cfg.dense_min_evals

        history = hook.dense_reward_history.setdefault(split, [])
        history.append((step, signal))

        if len(history) < min_evals:
            return None

        recent_vals = [r for _, r in history[-window:]]
        earlier_start = max(0, len(history) - 2 * window)
        earlier_end = max(0, len(history) - window)
        earlier_vals = [r for _, r in history[earlier_start:earlier_end]]

        if not earlier_vals:
            return None

        recent_mean = sum(recent_vals) / len(recent_vals)
        earlier_mean = sum(earlier_vals) / len(earlier_vals)
        # Floor the denominator at 0.1% total return: dividing by |0| + 1e-12
        # made a first 1e-7 move from a never-trading baseline a 1e5 change.
        denominator = max(abs(earlier_mean), _DENSE_EVAL_MIN_BASELINE)
        relative_change = (recent_mean - earlier_mean) / denominator

        if relative_change > threshold:
            logger.debug(
                "dense eval vote dense split={} improvement={:.1%} threshold={:.1%}",
                split,
                relative_change,
                threshold,
            )
            return True
        if len(history) >= 2 * window:
            return False
        return None

    def _apply_eval_density(
        self, hook: PeriodicEvaluationHook, votes: list[bool | None]
    ) -> None:
        """Dense while any split is improving; restore once all have plateaued."""
        cfg = hook.config.training.temp_eval
        if not cfg.dense_enabled:
            return
        base_interval: int = cfg.interval
        dense_interval = (
            cfg.dense_interval
            if cfg.dense_interval is not None
            else max(1, base_interval // 2)
        )
        decided = [v for v in votes if v is not None]
        if any(decided):
            target = dense_interval
        elif decided and len(decided) == len(votes):
            target = base_interval
        else:
            return
        if hook.effective_interval != target:
            logger.info(
                "dense eval: interval {} -> {}", hook.effective_interval, target
            )
            hook.effective_interval = target

    def _run_temporary_explainability(
        self,
        step_number: int,
        hook: PeriodicExplainabilityHook,
    ) -> None:
        """Run explainability during training and log artifacts without affecting control flow."""
        logger.info(
            "Running temporary explainability analysis at step {}...",
            step_number,
        )

        try:
            from trading_rl.evaluation import EvaluationContext
            from trading_rl.pipeline.explainability import (
                run_explainability_analysis,
            )

            eval_ctx = EvaluationContext(
                split="temp",
                df=hook.df,
                env=hook.eval_env if hook.eval_env else self.trainer.env,
                max_steps=hook.max_steps,
            )
            artifact_prefix = f"explainability_temp/step_{step_number:08d}"
            with preserved_global_rng():
                run_explainability_analysis(
                    config=hook.config,
                    trainer=self.trainer,
                    eval_ctx=eval_ctx,
                    train_df=hook.df,
                    logger=logger,
                    artifact_path_prefix=artifact_prefix,
                )
            logger.info(
                "Temporary explainability complete: plots saved to {}",
                artifact_prefix,
            )
        except Exception as exc:
            self._explainability_consecutive_failures += 1
            logger.opt(exception=True).error(
                "Temporary explainability failed at step {} (failure {}/{})",
                step_number,
                self._explainability_consecutive_failures,
                self._MAX_HOOK_FAILURES,
            )
            if self._explainability_consecutive_failures >= self._MAX_HOOK_FAILURES:
                raise RuntimeError(
                    f"Periodic explainability hook failed {self._MAX_HOOK_FAILURES} consecutive times; "
                    "aborting training. Check logs above for the root cause."
                ) from exc
        else:
            self._explainability_consecutive_failures = 0
