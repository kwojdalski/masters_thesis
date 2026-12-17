"""Peek command — dataset and feature statistics summary."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from logger import get_logger
from trading_rl.config import EXPERIMENT_OUTPUT_DIR
from trading_rl.data.cache import prepared_splits_match_config
from trading_rl.evaluation.asset_meta import write_asset_meta

from .base_command import BaseCommand

logger = get_logger(__name__)


def resolve_effective_skip(skip_rows: int | None, detected_warmup: int) -> int:
    """An explicit ``--skip 0`` keeps every row; only an omitted flag falls back
    to the detected warm-up."""
    if skip_rows is not None and skip_rows < 0:
        # A negative value would slice from the tail via iloc[-N:].
        raise ValueError(f"--skip must be >= 0, got {skip_rows}")
    return detected_warmup if skip_rows is None else skip_rows


def remaining_warmup(detected_warmup: int, warmup_rows: int | None) -> int:
    """Indicator warm-up rows still present in the prepared train split.

    Preparation already drops the first ``data.warmup_rows`` training rows
    (``_apply_warmup_skip``), so skipping the full detected window again would
    exclude rows the agent trains on from every statistic (#1649).

    Parameters
    ----------
    detected_warmup : int
        Longest indicator window of the feature set.
    warmup_rows : int or None
        ``config.data.warmup_rows``, the rows preparation dropped.

    Returns
    -------
    int
        Rows of the train split that are still inside the warm-up.
    """
    return max(0, detected_warmup - int(warmup_rows or 0))


@dataclass
class PeekParams:
    scenario: str | None = None
    config_file: Path | None = None
    config_override: list[str] | None = None
    n_features: int = 20
    skip_rows: int | None = None
    show_correlations: bool = False
    export: bool = False

    def __post_init__(self) -> None:
        # A negative count slices the feature list from the end and mislabels
        # the table. Checked here so the MCP tool, which bypasses the CLI's
        # min=0, rejects it too (#1735).
        if self.n_features < 0:
            raise ValueError(f"n_features must be >= 0, got {self.n_features}")
        if self.skip_rows is not None and self.skip_rows < 0:
            raise ValueError(f"skip_rows must be >= 0, got {self.skip_rows}")


def _scenario_export_name(config_path: Path) -> str:
    """Name of the scenario a config path belongs to.

    Scenarios live in ``<name>/train.yaml``; the file stem alone would map every
    scenario given as a file path onto the same export directory.
    """
    if config_path.is_file():
        return (
            config_path.parent.name if config_path.stem == "train" else config_path.stem
        )
    return config_path.name


def _train_label(config) -> str:
    """What `dataset.train_df` stands for in this scenario.

    A streaming scenario trains from the memmaps; the frame is only the first
    file, so statistics on it must not be presented as the training set.
    """
    memmap_dir = getattr(getattr(config, "data", None), "memmap_dir", None)
    if memmap_dir and Path(memmap_dir).exists():
        return "first training file only, scenario streams"
    return "train"


def _latest_training_run(
    runs: list, checkpoint_activity: tuple[str, float] | None = None
) -> Any:
    """Most recently active run that is not an evaluation run.

    ``evaluate`` logs into the same experiment, so the newest run is often an
    evaluation with no training metrics. Filtered client-side because a SQL
    ``!=`` on tags would also drop runs that carry no run_type tag.

    A resumed run keeps the ``start_time`` of its first session, so the newest
    start is not the run that trained last (#1653). Runs are ranked by their
    latest known activity instead: ``end_time``/``start_time`` and, for the run
    that wrote the newest checkpoint, that checkpoint's mtime. A crashed run
    left RUNNING does not win on its status alone. Ties keep the input order.

    Parameters
    ----------
    runs : list
        MLflow runs, newest start first.
    checkpoint_activity : tuple of (str, float), optional
        ``(mlflow_run_id, mtime in seconds)`` of the newest checkpoint.

    Returns
    -------
    Any
        The selected run, or None when every run is an evaluation run.
    """
    training = [r for r in runs if r.data.tags.get("run_type") != "evaluation"]
    if not training:
        return None

    def activity_ms(run: Any) -> float:
        info = getattr(run, "info", None)
        latest = max(
            getattr(info, "start_time", None) or 0,
            getattr(info, "end_time", None) or 0,
        )
        run_id = getattr(info, "run_id", None)
        if checkpoint_activity and run_id == checkpoint_activity[0]:
            latest = max(latest, checkpoint_activity[1] * 1000)
        return latest

    return max(training, key=activity_ms)


# Run-tag filters that together cover every run except evaluate's. A plain
# ``!=`` also drops runs without the tag, which is what training runs are.
_NON_EVALUATION_FILTERS = (
    "tags.run_type IS NULL",
    "tags.run_type != 'evaluation'",
)


def _recent_non_evaluation_runs(
    client: Any, experiment_id: str, max_results: int = 50
) -> list:
    """Newest runs of an experiment, leaving out ``evaluate`` runs server-side.

    Each ``evaluate`` call logs a run into the scenario's experiment. Fetching
    the newest runs and filtering afterwards lost the training run once
    ``max_results`` evaluation runs were newer than it (#1843).

    Parameters
    ----------
    client : MlflowClient
        Client of the scenario's tracking store.
    experiment_id : str
        Experiment to search.
    max_results : int
        Runs fetched per filter.

    Returns
    -------
    list
        Runs without duplicates, newest start first.
    """
    runs: dict[Any, Any] = {}
    for filter_string in _NON_EVALUATION_FILTERS:
        for run in client.search_runs(
            experiment_id,
            filter_string=filter_string,
            order_by=["start_time DESC"],
            max_results=max_results,
        ):
            info = getattr(run, "info", None)
            runs.setdefault(getattr(info, "run_id", None) or id(run), run)
    return sorted(
        runs.values(),
        key=lambda r: getattr(getattr(r, "info", None), "start_time", None) or 0,
        reverse=True,
    )


def _latest_checkpoint(
    log_dir: Path, experiment_name: str, algorithm: str | None = None
) -> tuple[Path, int, float] | None:
    """(path, step, mtime) of the most-trained checkpoint of the last-active run.

    Final and interrupt checkpoints have no ``_checkpoint_step_`` in their name,
    so ranking by file name alone put a finished run behind its periodic ones.
    Runs made with another ``training.algorithm`` share the experiment name and
    log_dir, so *algorithm* filters them out as ``evaluate`` does (#1936).
    """
    if not log_dir.exists():
        return None
    from trading_rl.trainers.checkpointing import (
        checkpoint_progress,
        experiment_checkpoints,
        latest_run_checkpoint,
    )

    matches = experiment_checkpoints(log_dir, experiment_name, algorithm=algorithm)
    if not matches:
        return None
    best = latest_run_checkpoint(matches)
    step, mtime = checkpoint_progress(best)
    return best, step, mtime


def _eval_boundary(config, symbol: str, raw_index: pd.Index) -> int:
    """Raw row where the test split of *symbol* begins.

    Evaluation halves the prepared frame (after LOB-level filtering and dropping
    incomplete rows), so the raw midpoint lands a few thousand events away from
    the real boundary. Locate it from the first timestamp of the prepared test
    file; fall back to the raw midpoint when that file is not available.
    """
    midpoint = len(raw_index) // 2
    prepared = getattr(getattr(config, "data", None), "prepared_data_dir", None)
    if not prepared or not isinstance(raw_index, pd.DatetimeIndex):
        return midpoint
    path = Path(prepared) / f"test_{symbol}_prepared.parquet"
    try:
        test_index = pd.read_parquet(path, columns=[]).index
        if not isinstance(test_index, pd.DatetimeIndex) or not len(test_index):
            return midpoint
        first = test_index.as_unit("ns").asi8[0]
        return int(raw_index.as_unit("ns").asi8.searchsorted(first, side="left"))
    except Exception as exc:  # diagnostic tool: never fatal
        logger.debug("no prepared test boundary for {}: {}", symbol, exc)
        return midpoint


class PeekCommand(BaseCommand):
    """Show a prepared dataset summary: splits, feature stats, memmap inventory."""

    def execute(self, params: PeekParams) -> None:
        from logger import get_logger as _get_logger
        from trading_rl import ExperimentConfig
        from trading_rl.data_utils import build_prepared_dataset

        _log = _get_logger(__name__)

        if params.scenario and params.config_file:
            raise typer.BadParameter("Give a scenario or a config file, not both.")
        if not params.scenario and not params.config_file:
            raise typer.BadParameter("Give a SCENARIO.")

        if params.scenario:
            search = [
                Path(params.scenario),
                Path("src/configs/scenarios") / params.scenario,
                Path("src/configs/scenarios") / f"{params.scenario}.yaml",
            ]
            config_path = next((p for p in search if p.exists()), None)
            if config_path is None:
                raise typer.BadParameter(f"Scenario '{params.scenario}' not found.")
        else:
            config_path = params.config_file

        config = ExperimentConfig.load(config_path, overrides=params.config_override)
        dataset = build_prepared_dataset(config, _log)

        warmup_rows = int(getattr(config.data, "warmup_rows", 0) or 0)
        detected_warmup = remaining_warmup(self._detect_warmup(config), warmup_rows)
        effective_skip = resolve_effective_skip(params.skip_rows, detected_warmup)
        n_train = len(dataset.train_df)
        if effective_skip >= n_train:
            # An empty sample would print nan statistics with nulls=0 (#1332).
            self.console.print(
                f"[yellow]Skip of {effective_skip:,} rows is not below the "
                f"{n_train:,} train rows; showing them all (skip=0).[/yellow]"
            )
            effective_skip = 0

        export_dir: Path | None = None
        if params.export:
            scenario_name = _scenario_export_name(config_path)
            export_dir = Path("reports/peek") / scenario_name
            export_dir.mkdir(parents=True, exist_ok=True)

        self.console.print(
            Panel(
                Text(str(config_path), style="bold cyan"),
                title="scenario",
                expand=False,
            )
        )
        self._print_scenario_status(config)
        splits_df = self._print_splits(dataset, config)
        feat_df = self._print_feature_stats(
            dataset,
            config,
            params.n_features,
            effective_skip,
            detected_warmup,
            warmup_rows,
            params.skip_rows,
        )
        ret_df = self._print_log_return_stats(dataset, config, effective_skip)
        corr_df: pd.DataFrame | None = None
        if params.show_correlations:
            corr_df = self._print_reward_correlations(dataset, config, effective_skip)
        inventory_df = self._print_raw_file_inventory(config)

        if export_dir is not None:
            import json

            splits_records = splits_df.to_dict(orient="records")
            _splits_path = export_dir / "splits.json"
            _splits_path.write_text(
                json.dumps(splits_records, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            write_asset_meta(_splits_path, generator="cli/commands/peek_command.py")
            if inventory_df is not None:
                _inv_path = export_dir / "raw_file_inventory.json"
                _inv_path.write_text(
                    json.dumps(inventory_df.to_dict(orient="records"), indent=2) + "\n",
                    encoding="utf-8",
                )
                write_asset_meta(_inv_path, generator="cli/commands/peek_command.py")
            _feat_path = export_dir / "feature_stats.csv"
            feat_df.to_csv(_feat_path, index=False)
            write_asset_meta(_feat_path, generator="cli/commands/peek_command.py")
            if ret_df is not None:
                _ret_path = export_dir / "log_return_stats.csv"
                ret_df.to_csv(_ret_path, index=False)
                write_asset_meta(_ret_path, generator="cli/commands/peek_command.py")
            if corr_df is not None:
                _corr_path = export_dir / "correlations.csv"
                corr_df.to_csv(_corr_path, index=False)
                write_asset_meta(_corr_path, generator="cli/commands/peek_command.py")
            self.console.print(f"\n[green]Exported to {export_dir}/[/green]")

    # ------------------------------------------------------------------

    def _print_scenario_status(self, config) -> None:
        """Print MLflow run status, latest eval metrics, and checkpoint currency."""
        from datetime import datetime

        experiment_name: str = getattr(config, "experiment_name", "") or ""
        if not experiment_name:
            return

        # ── 1. Checkpoints ─────────────────────────────────────────────
        checkpoint_info: dict | None = None
        logging_cfg = getattr(config, "logging", None)
        log_dir = Path(
            getattr(logging_cfg, "log_dir", None)
            or EXPERIMENT_OUTPUT_DIR / experiment_name
        )
        algorithm = getattr(getattr(config, "training", None), "algorithm", None)
        best = _latest_checkpoint(log_dir, experiment_name, algorithm)
        # Which run wrote the newest checkpoint, so the run rows and the
        # checkpoint row describe the same run (#1653).
        checkpoint_activity: tuple[str, float] | None = None
        if best is not None:
            best_path, best_step, best_mtime = best
            try:
                from trading_rl.trainers.checkpointing import _read_checkpoint

                ckpt_run_id = _read_checkpoint(best_path).get("mlflow_run_id")
            except Exception as exc:
                logger.debug("failed to read checkpoint run id: {}", exc)
                ckpt_run_id = None
            if ckpt_run_id:
                checkpoint_activity = (ckpt_run_id, best_mtime)
            age_s = datetime.now(UTC).timestamp() - best_mtime
            if age_s < 3600:
                age_str = f"{age_s / 60:.0f} min ago"
            elif age_s < 86400:
                age_str = f"{age_s / 3600:.1f} h ago"
            else:
                age_str = f"{age_s / 86400:.1f} d ago"
            checkpoint_info = {
                "step": best_step,
                "path": str(best_path),
                "age": age_str,
            }

        # ── 2. MLflow run ──────────────────────────────────────────────
        run = None
        try:
            from mlflow.tracking import MlflowClient

            from ..services import mlflow_uri

            # Explicit client: do not flip mlflow's process-global URI, which
            # would redirect a concurrently running MCP training job (#1348).
            # The config's store is what train/evaluate log to (#1367).
            tracking_uri = (
                getattr(getattr(config, "tracking", None), "tracking_uri", None)
                or mlflow_uri._STARTUP_ENV_URI
                or "sqlite:///mlflow.db"
            )
            if (
                tracking_uri.startswith("sqlite:///")
                and not Path(tracking_uri[len("sqlite:///") :]).exists()
            ):
                # Opening a missing sqlite store would create an empty one.
                raise FileNotFoundError(tracking_uri)
            client = MlflowClient(tracking_uri=tracking_uri)
            exp = client.get_experiment_by_name(experiment_name)
            if exp:
                runs = _recent_non_evaluation_runs(client, exp.experiment_id)
                run = _latest_training_run(runs, checkpoint_activity)
        except Exception as exc:
            logger.debug("failed to fetch latest mlflow run: {}", exc)

        if run is None and checkpoint_info is None:
            return  # nothing to show — scenario has never been run

        tbl = Table(
            title="Scenario status", show_header=False, box=None, padding=(0, 2)
        )
        tbl.add_column("key", style="dim", no_wrap=True)
        tbl.add_column("value", no_wrap=False)

        # ── run info ───────────────────────────────────────────────────
        if run is not None:
            status = run.info.status  # RUNNING / FINISHED / FAILED / KILLED
            status_color = {
                "FINISHED": "green",
                "RUNNING": "cyan",
                "FAILED": "red",
            }.get(status, "yellow")
            tbl.add_row("run status", f"[{status_color}]{status}[/{status_color}]")

            start_ms = run.info.start_time
            end_ms = run.info.end_time
            if start_ms:
                started = datetime.fromtimestamp(start_ms / 1000, tz=UTC).strftime(
                    "%Y-%m-%d %H:%M"
                )
                tbl.add_row("started", started)
            if end_ms and start_ms:
                elapsed_s = (end_ms - start_ms) / 1000
                h, rem = divmod(int(elapsed_s), 3600)
                m, s = divmod(rem, 60)
                elapsed_str = f"{h}h {m}m {s}s" if h else f"{m}m {s}s"
                tbl.add_row("duration", elapsed_str)
            elif start_ms and status == "RUNNING":
                elapsed_s = datetime.now(UTC).timestamp() - start_ms / 1000
                h, rem = divmod(int(elapsed_s), 3600)
                m_val, s = divmod(rem, 60)
                tbl.add_row(
                    "elapsed",
                    f"[cyan]{h}h {m_val}m {s}s (running)[/cyan]"
                    if h
                    else f"[cyan]{m_val}m {s}s (running)[/cyan]",
                )

            metrics = run.data.metrics
            env_steps = metrics.get("total_env_steps")
            # optimizer_steps is the gradient-update count the training summary
            # prints; total_steps_trained is only the global step-axis index
            # (0-based, advances over warm-up batches, offset on resume), so it
            # is shown separately and labelled as such (#1530).
            opt_steps = metrics.get("optimizer_steps")
            step_index = metrics.get("total_steps_trained")
            if env_steps is not None:
                tbl.add_row("env steps", f"{int(env_steps):,}")
            if opt_steps is not None:
                tbl.add_row("optimizer steps", f"{int(opt_steps):,}")
            elif step_index is not None:
                tbl.add_row("step index", f"{int(step_index):,}")
            actor_loss = metrics.get("actor_loss")
            if actor_loss is not None:
                tbl.add_row("actor loss", f"{actor_loss:.5f}")
            ep_reward = metrics.get("episode_reward")
            if ep_reward is not None:
                tbl.add_row("episode reward", f"{ep_reward:.6f}")

            # ── eval metrics ───────────────────────────────────────────
            EVAL_METRICS = [
                ("total_return", "total return", ".4%"),
                ("sharpe_ratio", "Sharpe", ".3f"),
                ("max_drawdown", "max drawdown", ".4%"),
                ("profit_factor", "profit factor", ".3f"),
            ]
            for split in ("val", "test", "train"):
                for prefix, tag in (("", ""), ("eval_", " periodic")):
                    # Final post-training metrics are logged as "{split}_{key}";
                    # "eval_{split}_{key}" is only a periodic window snapshot.
                    rows_for_split = []
                    for key, label, fmt in EVAL_METRICS:
                        v = metrics.get(f"{prefix}{split}_{key}")
                        if v is not None:
                            try:
                                rows_for_split.append(f"{label}: {v:{fmt}}")
                            except (ValueError, TypeError):
                                rows_for_split.append(f"{label}: {v}")
                    if rows_for_split:
                        tbl.add_row(f"eval \\[{split}]{tag}", "  ".join(rows_for_split))
                        break

        # ── checkpoint ─────────────────────────────────────────────────
        if checkpoint_info is not None:
            step_str = (
                f"{checkpoint_info['step']:,}" if checkpoint_info["step"] >= 0 else "?"
            )
            tbl.add_row(
                "checkpoint",
                f"step {step_str}  ({checkpoint_info['age']})  [dim]{checkpoint_info['path']}[/dim]",
            )
        elif run is not None:
            tbl.add_row("checkpoint", "[dim]none found[/dim]")

        self.console.print(tbl)
        self.console.print()

    # ------------------------------------------------------------------

    def _detect_warmup(self, config) -> int:
        detected = 0
        feature_config_path = getattr(config.data, "feature_config", None)
        if not feature_config_path:
            return detected
        try:
            from trading_rl.features.pipeline import FeaturePipeline

            pipeline = FeaturePipeline.from_yaml(feature_config_path)
            for fc in pipeline.feature_configs:
                for key in ("window", "period", "slow_period", "long_period"):
                    val = fc.params.get(key)
                    if isinstance(val, int):
                        detected = max(detected, val)
        except Exception as exc:
            logger.debug("failed to detect warmup from feature pipeline: {}", exc)
        return detected

    def _raw_span(self, data_paths) -> tuple[str, str] | None:
        """Earliest and latest ts_event across the configured raw files."""
        if not data_paths:
            return None
        import pandas as _pd

        first: _pd.Timestamp | None = None
        last: _pd.Timestamp | None = None
        for p in data_paths:
            path = Path(str(p))
            if not path.exists():
                continue
            try:
                idx = _pd.read_parquet(path, columns=["ts_event"])["ts_event"]
            except Exception as exc:  # a malformed file must not break the summary
                logger.debug("skipping {} while spanning raw files: {}", path, exc)
                continue
            if idx.empty:
                continue
            lo, hi = idx.min(), idx.max()
            first = lo if first is None or lo < first else first
            last = hi if last is None or hi > last else last
        if first is None or last is None:
            return None
        return str(first), str(last)

    @staticmethod
    def _memmap_span(indices_ns: list[np.ndarray]) -> tuple[str, str] | None:
        """Earliest and latest timestamp of the streamed memmap rows.

        Parameters
        ----------
        indices_ns : list of numpy.ndarray
            Per-file int64 nanosecond index arrays, cut to the streamed rows.

        Returns
        -------
        tuple of (str, str) or None
            None when no file has rows or an index holds row positions
            (``save_symbol_memmap`` writes ``arange`` for a non-datetime index)
            instead of timestamps.
        """
        nonempty = [idx for idx in indices_ns if len(idx)]
        if not nonempty:
            return None
        first = min(int(idx.min()) for idx in nonempty)
        last = max(int(idx.max()) for idx in nonempty)
        if first == 0:
            return None
        return str(pd.Timestamp(first, unit="ns")), str(pd.Timestamp(last, unit="ns"))

    @staticmethod
    def _gap_stats(
        indices_ns: list[np.ndarray],
    ) -> tuple[float | None, float | None]:
        """Mean and median positive gap, in seconds, pooled over several series.

        Gaps are taken within each series, never across two of them: the agent
        steps through one symbol-day at a time, so interleaving symbols or
        counting the overnight break would describe a stream nobody trades.
        """
        gaps = [np.diff(ns) for ns in indices_ns if len(ns) > 1]
        pooled = np.concatenate(gaps) if gaps else np.array([], dtype=np.int64)
        positive = pooled[pooled > 0] / 1e9
        if positive.size == 0:
            return None, None
        return float(np.mean(positive)), float(np.median(positive))

    def _streamed_split_stats(self, config) -> dict[str, Any]:
        """Rows, span and event gaps of the data each split feeds the agent.

        Everything a split row reports has to come from here together. Taking
        the gaps from the staging frame while the row count came from the
        streamed files put one symbol's timing beside six symbols' rows (#893).

        `dataset.train_df` is a staging frame used to build the env (schema,
        feature columns); when the env is a StreamingTradingEnv it reads
        `data.memmap_dir` instead and the frame's length is unrelated to the
        training set. Reporting len(train_df) understated the pooled six-asset
        training data as 50,000 rows against the 18,707,348 actually streamed.

        Val and test are summed over the per-symbol prepared files: the bare
        `val_prepared.parquet` / `test_prepared.parquet` aggregates hold one
        symbol only, so reporting their length labelled an AAPL-sized count as
        the six-asset total.

        Returns {} when the scenario is not streaming, leaving the DataFrame
        lengths as the source of truth.
        """
        from trading_rl.data_loading import load_memmap_paths, memmap_limits

        data_cfg = getattr(config, "data", None)
        memmap_dir = getattr(data_cfg, "memmap_dir", None)
        if not memmap_dir or not Path(memmap_dir).exists():
            return {}

        counts: dict[str, Any] = {}
        try:
            paths = load_memmap_paths(memmap_dir, *memmap_limits(data_cfg))
        except Exception as exc:  # diagnostic tool: never fatal
            self.console.print(f"[yellow]memmap row counts unavailable: {exc}[/yellow]")
            return {}
        if paths:
            counts["train"] = sum(int(p.n_rows) for p in paths)
            # Only the rows the env streams: a shared file may hold more.
            indices = [
                np.load(p.index_path, mmap_mode="r")[: int(p.n_rows)] for p in paths
            ]
            counts["train_gaps"] = self._gap_stats(indices)
            # The staging frame holds one day's opening minutes, so its index
            # would report a seven-minute training range. The raw files would
            # include the dropped warmup_rows and the rows past
            # data.max_rows_per_file (#1651), so take the span from the
            # streamed memmap index itself.
            span = self._memmap_span(indices)
            if span is None:
                span = self._raw_span(getattr(data_cfg, "data_paths", None))
            if span:
                counts["train_first"], counts["train_last"] = span

        prepared = getattr(data_cfg, "prepared_data_dir", None)
        # Scenarios share prepared directories: only this scenario's symbols
        # count, and not at all when the files were built with other settings.
        if (
            prepared
            and Path(prepared).exists()
            and prepared_splits_match_config(config, Path(prepared))
        ):
            import pandas as _pd

            symbols = [
                Path(str(p)).stem.split("_")[0]
                for p in getattr(data_cfg, "val_data_paths", None) or []
            ]
            sizes = {
                "val": getattr(data_cfg, "validation_size", None),
                "test": getattr(data_cfg, "test_size", None),
            }
            for split in ("val", "test"):
                per_symbol = [
                    Path(prepared) / f"{split}_{sym}_prepared.parquet"
                    for sym in dict.fromkeys(symbols)
                ]
                per_symbol = [p for p in per_symbol if p.exists()]
                if per_symbol:
                    # Training and evaluation slice each symbol to this size.
                    indices = [
                        _pd.read_parquet(p, columns=[]).index[: sizes[split]]
                        for p in per_symbol
                    ]
                    counts[split] = sum(len(idx) for idx in indices)
                    timed = [
                        idx
                        for idx in indices
                        if isinstance(idx, _pd.DatetimeIndex) and len(idx)
                    ]
                    # Set even when empty: a blank cell beats another dataset's.
                    counts[f"{split}_gaps"] = self._gap_stats(
                        [idx.as_unit("ns").asi8 for idx in timed]
                    )
                    if timed:
                        counts[f"{split}_first"] = min(idx.min() for idx in timed)
                        counts[f"{split}_last"] = max(idx.max() for idx in timed)
        return counts

    def _print_splits(self, dataset, config=None) -> pd.DataFrame:
        streamed = self._streamed_split_stats(config) if config is not None else {}

        def _frame_gaps(df: pd.DataFrame) -> tuple[float | None, float | None]:
            if not isinstance(df.index, pd.DatetimeIndex):
                return None, None
            return self._gap_stats([df.index.as_unit("ns").asi8])

        rows = []
        tbl = Table(title="Splits", show_header=True, header_style="bold")
        tbl.add_column("split")
        tbl.add_column("rows", justify="right")
        tbl.add_column("columns", justify="right")
        tbl.add_column("first timestamp")
        tbl.add_column("last timestamp")
        tbl.add_column("mean Δt", justify="right")
        tbl.add_column("median Δt", justify="right")
        for name, df in [
            ("train", dataset.train_df),
            ("val", dataset.val_df),
            ("test", dataset.test_df),
        ]:
            first = str(df.index[0]) if len(df) else ""
            last = str(df.index[-1]) if len(df) else ""
            mean_s, median_s = streamed.get(f"{name}_gaps") or _frame_gaps(df)

            def _fmt(s: float | None) -> str:
                if s is None:
                    return ""
                if s < 1e-3:
                    return f"{s * 1e6:.1f} µs"
                if s < 1.0:
                    return f"{s * 1e3:.2f} ms"
                return f"{s:.3f} s"

            n_rows = streamed.get(name, len(df))
            first = str(streamed.get(f"{name}_first", first))
            last = str(streamed.get(f"{name}_last", last))
            tbl.add_row(
                name,
                f"{n_rows:,}",
                str(df.shape[1]),
                first,
                last,
                _fmt(mean_s),
                _fmt(median_s),
            )
            rows.append(
                {
                    "split": name,
                    "rows": n_rows,
                    "columns": int(df.shape[1]),
                    "first_timestamp": first,
                    "last_timestamp": last,
                    "mean_delta_s": mean_s,
                    "median_delta_s": median_s,
                }
            )
        self.console.print(tbl)
        return pd.DataFrame(rows)

    def _print_feature_stats(
        self,
        dataset,
        config,
        n_features: int,
        effective_skip: int,
        detected_warmup: int,
        warmup_rows: int,
        skip_rows: int | None,
    ) -> pd.DataFrame:
        feat_cols = dataset.feature_columns
        env_selected = list(getattr(config.env, "feature_columns", None) or feat_cols)
        train = dataset.train_df[feat_cols].iloc[effective_skip:]

        warmup_note = f"detected warm-up={detected_warmup}"
        if warmup_rows:
            warmup_note += f" beyond warmup_rows={warmup_rows:,} already dropped"
        if skip_rows is not None:
            warmup_note += f", overridden to {skip_rows}"
        skip_note = (
            f", skip={effective_skip:,} ({warmup_note})" if effective_skip else ""
        )

        tbl = Table(
            title=f"Feature statistics ({_train_label(config)}{skip_note}, top {min(n_features, len(feat_cols))} of {len(feat_cols)})",
            show_header=True,
            header_style="bold",
        )
        tbl.add_column("feature")
        tbl.add_column("selected", justify="center")
        tbl.add_column("mean", justify="right")
        tbl.add_column("std", justify="right")
        tbl.add_column("skew", justify="right")
        tbl.add_column("kurt", justify="right")
        tbl.add_column("Q1", justify="right")
        tbl.add_column("Q2", justify="right")
        tbl.add_column("Q3", justify="right")
        tbl.add_column("min", justify="right")
        tbl.add_column("max", justify="right")
        tbl.add_column("nulls", justify="right")

        selected_set = set(env_selected)
        desc = train.describe(percentiles=[0.25, 0.50, 0.75]).T
        skewness = train.skew()
        kurtosis = train.kurt()
        export_rows = []
        # Every feature is exported; n_features (--limit) only shortens the
        # printed table. Building both in one loop over the first n_features
        # cut feature_stats.csv to the display limit (#1987).
        for idx, col in enumerate(feat_cols):
            row = desc.loc[col]
            null_count = int(train[col].isnull().sum())
            skew_val = float(skewness[col])
            kurt_val = float(kurtosis[col])
            export_rows.append(
                {
                    "feature": col,
                    "selected": col in selected_set,
                    "mean": float(row["mean"]),
                    "std": float(row["std"]),
                    "skew": skew_val,
                    "kurt": kurt_val,
                    "q1": float(row["25%"]),
                    "q2": float(row["50%"]),
                    "q3": float(row["75%"]),
                    "min": float(row["min"]),
                    "max": float(row["max"]),
                    "nulls": null_count,
                }
            )
            if idx >= n_features:
                continue
            tick = "[green]yes[/green]" if col in selected_set else ""
            tbl.add_row(
                col,
                tick,
                f"{row['mean']:.4f}",
                f"{row['std']:.4f}",
                f"{skew_val:.3f}",
                f"{kurt_val:.3f}",
                f"{row['25%']:.4f}",
                f"{row['50%']:.4f}",
                f"{row['75%']:.4f}",
                f"{row['min']:.4f}",
                f"{row['max']:.4f}",
                str(null_count) if null_count else "[green]0[/green]",
            )
        self.console.print(tbl)

        if len(feat_cols) > n_features:
            self.console.print(
                f"  [dim]… {len(feat_cols) - n_features} more features hidden (use --limit {len(feat_cols)} to show all)[/dim]"
            )

        return pd.DataFrame(export_rows)

    def _print_log_return_stats(
        self, dataset, config, effective_skip: int
    ) -> pd.DataFrame | None:
        import numpy as np

        price_col = getattr(config.env, "price_column", None) or "close"

        # Prices come from the prepared frame the features are in. Matching the
        # raw file by position is off by every row filtering or warmup removed.
        raw_train = dataset.train_df.iloc[effective_skip:]

        if price_col not in raw_train.columns:
            if {"ask_px_00", "bid_px_00"}.issubset(raw_train.columns):
                raw_train = raw_train.copy()
                raw_train[price_col] = (
                    ((raw_train["ask_px_00"] + raw_train["bid_px_00"]) / 2.0)
                    .ffill()
                    .bfill()
                )
            else:
                return None

        prices = raw_train[price_col].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_rets = np.diff(np.log(prices))
        log_rets = log_rets[np.isfinite(log_rets)]

        if len(log_rets) == 0:
            return None

        reward_type = getattr(config.env, "reward_type", "unknown")
        tbl = Table(
            title=f"Price log-returns on {_train_label(config)} (always-long proxy, price_column='{price_col}', reward_type='{reward_type}')",
            show_header=True,
            header_style="bold",
        )
        for col in (
            "n_steps",
            "mean",
            "std",
            "min",
            "p5",
            "p25",
            "p50",
            "p75",
            "p95",
            "max",
        ):
            tbl.add_column(col, justify="right")

        p = np.percentile(log_rets, [5, 25, 50, 75, 95])
        tbl.add_row(
            f"{len(log_rets):,}",
            f"{log_rets.mean():.6f}",
            f"{log_rets.std():.6f}",
            f"{log_rets.min():.6f}",
            f"{p[0]:.6f}",
            f"{p[1]:.6f}",
            f"{p[2]:.6f}",
            f"{p[3]:.6f}",
            f"{p[4]:.6f}",
            f"{log_rets.max():.6f}",
        )
        self.console.print(tbl)
        return pd.DataFrame(
            [
                {
                    "price_column": price_col,
                    "reward_type": reward_type,
                    "n_steps": len(log_rets),
                    "mean": float(log_rets.mean()),
                    "std": float(log_rets.std()),
                    "min": float(log_rets.min()),
                    "p5": float(p[0]),
                    "p25": float(p[1]),
                    "p50": float(p[2]),
                    "p75": float(p[3]),
                    "p95": float(p[4]),
                    "max": float(log_rets.max()),
                }
            ]
        )

    def _print_reward_correlations(
        self, dataset, config, effective_skip: int
    ) -> pd.DataFrame | None:
        import numpy as np
        from scipy.stats import spearmanr

        price_col = getattr(config.env, "price_column", None) or "close"
        feat_cols = list(
            getattr(config.env, "feature_columns", None) or dataset.feature_columns
        )

        # Prices come from the prepared frame the features are in. Matching the
        # raw file by position is off by every row filtering or warmup removed.
        raw_train = dataset.train_df.iloc[effective_skip:]

        if price_col not in raw_train.columns:
            if {"ask_px_00", "bid_px_00"}.issubset(raw_train.columns):
                raw_train = raw_train.copy()
                raw_train[price_col] = (
                    ((raw_train["ask_px_00"] + raw_train["bid_px_00"]) / 2.0)
                    .ffill()
                    .bfill()
                )
            else:
                self.console.print(
                    "[yellow]Cannot compute correlations: price column not found.[/yellow]"
                )
                return None

        prices = raw_train[price_col].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_rets = np.diff(np.log(prices))

        available = [c for c in feat_cols if c in dataset.train_df.columns]
        feat_df = dataset.train_df[available].iloc[effective_skip:]
        # log_rets[t] = log(p[t+1] / p[t]) is the return the agent earns after
        # observing feature[t]; pairing it with feature[t+1] would be look-ahead.
        n = min(len(log_rets), len(feat_df))
        log_rets = log_rets[:n]
        feat_aligned = feat_df.iloc[:n]

        rows = []
        for col in feat_cols:
            if col not in feat_aligned.columns:
                continue
            f = feat_aligned[col].to_numpy(dtype=float)
            mask = np.isfinite(f) & np.isfinite(log_rets)
            if mask.sum() < 10:
                pearson, spearman = float("nan"), float("nan")
            else:
                pearson = float(np.corrcoef(f[mask], log_rets[mask])[0, 1])
                spearman = float(spearmanr(f[mask], log_rets[mask]).statistic)
            rows.append((col, pearson, spearman))

        rows.sort(key=lambda r: abs(r[1]) if np.isfinite(r[1]) else 0, reverse=True)

        tbl = Table(
            title=f"Feature vs log-return correlations ({_train_label(config)}, sorted by |Pearson|)",
            show_header=True,
            header_style="bold",
        )
        tbl.add_column("feature")
        tbl.add_column("Pearson", justify="right")
        tbl.add_column("Spearman", justify="right")

        def _fmt(v: float) -> str:
            if not np.isfinite(v):
                return "n/a"
            color = "green" if abs(v) > 0.05 else ("yellow" if abs(v) > 0.01 else "red")
            return f"[{color}]{v:+.4f}[/{color}]"

        for col, p, s in rows:
            tbl.add_row(col, _fmt(p), _fmt(s))

        self.console.print(tbl)
        return pd.DataFrame(
            [{"feature": col, "pearson": p, "spearman": s} for col, p, s in rows]
        )

    def _print_raw_file_inventory(self, config) -> pd.DataFrame | None:
        """Build and print a symbol × split table with event counts and delta stats."""
        import numpy as np

        train_paths = list(getattr(config.data, "data_paths", None) or [])
        val_paths = list(getattr(config.data, "val_data_paths", None) or [])
        if not train_paths and not val_paths:
            return None

        def _symbol_of(p: str) -> str:
            return Path(p).name.split("_")[0]

        # Preparation reads only the first max_rows_per_file rows of every raw
        # file; counting the whole file overstated train events and stretched
        # the test part to the end of the file (#1651).
        max_rows = getattr(config.data, "max_rows_per_file", None)

        def _read_file(p: str) -> pd.DataFrame:
            df = pd.read_parquet(p, columns=["action"])
            return df.iloc[:max_rows] if max_rows is not None else df

        def _delta_stats(deltas_s: np.ndarray) -> tuple[float | None, float | None]:
            pos = deltas_s[deltas_s > 0]
            if pos.size == 0:
                return None, None
            return float(np.mean(pos)), float(np.median(pos))

        rows = []

        # Train: pool within-file deltas per symbol (exclude overnight gaps)
        by_sym: dict[str, list[str]] = {}
        for p in train_paths:
            by_sym.setdefault(_symbol_of(p), []).append(p)

        for sym in sorted(by_sym):
            total_rows = 0
            total_trades = 0
            all_deltas: list[np.ndarray] = []
            for p in by_sym[sym]:
                try:
                    df = _read_file(p)
                    total_rows += len(df)
                    total_trades += int((df["action"] == "T").sum())
                    if len(df) >= 2:
                        d = np.diff(df.index.as_unit("ns").asi8) / 1e9
                        all_deltas.append(d)
                except Exception as exc:
                    logger.debug("failed to read raw file {}: {}", p, exc)
            combined = np.concatenate(all_deltas) if all_deltas else np.array([])
            mean_s, median_s = _delta_stats(combined)
            rows.append(
                {
                    "symbol": sym,
                    "split": "train",
                    "rows": total_rows,
                    "trades": total_trades,
                    "mean_delta_s": mean_s,
                    "median_delta_s": median_s,
                }
            )

        # Val + test: each val file is cut where evaluation cuts it
        for p in sorted(val_paths, key=_symbol_of):
            sym = _symbol_of(p)
            try:
                df = _read_file(p)
            except Exception as exc:
                logger.debug("failed to read raw file {}: {}", p, exc)
                continue
            mid = _eval_boundary(config, sym, df.index)
            for split_name, split_df in [
                ("val", df.iloc[:mid]),
                ("test", df.iloc[mid:]),
            ]:
                if len(split_df) >= 2:
                    d = np.diff(split_df.index.as_unit("ns").asi8) / 1e9
                    mean_s, median_s = _delta_stats(d)
                else:
                    mean_s, median_s = None, None
                rows.append(
                    {
                        "symbol": sym,
                        "split": split_name,
                        "rows": len(split_df),
                        "trades": int((split_df["action"] == "T").sum()),
                        "mean_delta_s": mean_s,
                        "median_delta_s": median_s,
                    }
                )

        if not rows:
            return None

        def _fmt(s: float | None) -> str:
            if s is None:
                return "—"
            if s < 1e-3:
                return f"{s * 1e6:.1f} µs"
            if s < 1.0:
                return f"{s * 1e3:.2f} ms"
            return f"{s:.3f} s"

        flat_df = pd.DataFrame(rows)
        tbl = Table(
            title="Raw data inventory (events per symbol per split)",
            show_header=True,
            header_style="bold",
        )
        tbl.add_column("Symbol")
        tbl.add_column("Split")
        tbl.add_column("Events", justify="right")
        tbl.add_column("Trades", justify="right")
        tbl.add_column("Mean Δt", justify="right")
        tbl.add_column("Median Δt", justify="right")
        for _, r in flat_df.iterrows():
            tbl.add_row(
                r["symbol"],
                r["split"],
                f"{int(r['rows']):,}",
                f"{int(r['trades']):,}",
                _fmt(r["mean_delta_s"]),
                _fmt(r["median_delta_s"]),
            )
        self.console.print(tbl)
        return flat_df
