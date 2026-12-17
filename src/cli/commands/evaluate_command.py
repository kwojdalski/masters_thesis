"""Evaluate a trained policy from a checkpoint without running training."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from cli.services.evaluation_display_service import (
    PERF_ROWS,
    EvaluationDisplayService,
)
from cli.services.training_config_service import (
    adopt_trial_dir_seed,
    overrides_seed,
)
from trading_rl.callbacks.artifacts import (
    ArtifactPaths,
    save_observation_sample_artifact,
)
from trading_rl.data.cache import prepared_splits_match_config
from trading_rl.data.preparation import (
    _apply_warmup_skip,
    _stamp_dataset_periods_per_year,
    resolve_feature_pipeline,
    symbol_from_path,
)
from trading_rl.envs.latency import latency_price_frame
from trading_rl.evaluation.asset_meta import write_asset_meta
from trading_rl.evaluation.benchmark_table import (
    _sanitise_non_finite,
    build_bench_out,
    save_benchmark_table_artifact,
)
from trading_rl.evaluation.returns import is_anytrading_backend, is_broker_backend
from trading_rl.evaluation.statistical_benchmarks import (
    resolve_random_benchmark_seed,
)
from trading_rl.trainers.checkpointing import (
    action_mapping,
    check_action_mapping_match,
    check_feature_columns_match,
    check_frame_feature_order,
    checkpoint_algorithm_matches,
    checkpoint_fingerprint,
    observed_feature_columns,
    observes_in_frame_order,
    record_evaluated_checkpoint,
)

from .base_command import BaseCommand

if TYPE_CHECKING:
    import pandas as pd

_ALL_COMPONENTS = frozenset({"metrics", "benchmarks", "plots", "stats"})

_PERF_ROWS = PERF_ROWS


@dataclass
class EvaluateParams:
    """Parameters for the standalone evaluate command."""

    config_file: Path | None = None
    checkpoint: Path | None = None
    split: str = "all"
    only: list[str] | None = None
    output_dir: Path = field(default_factory=lambda: Path("./eval_results"))
    config_overrides: list[str] | None = None
    # None means the config's tracking.tracking_uri, the store training used.
    tracking_uri: str | None = None
    no_mlflow: bool = False
    data_path: Path | None = None
    save_rollout: bool = False
    save_trades: bool = False
    per_symbol: bool = False
    # Experiment whose checkpoints are auto-selected, as given to train --name.
    # A named run shares the scenario's log_dir, so without it the scenario's
    # default experiment was evaluated instead (#1983).
    experiment_name: str | None = None


class EvaluateCommand(BaseCommand):
    """Evaluate a saved checkpoint without re-running training."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.display = EvaluationDisplayService(self.console)

    def execute(self, params: EvaluateParams) -> None:
        unknown = sorted(set(params.only or ()) - _ALL_COMPONENTS)
        if unknown:
            # An unknown name would silently skip every component.
            raise typer.BadParameter(
                f"Unknown --only component(s) {unknown}; "
                f"valid: {sorted(_ALL_COMPONENTS)}"
            )
        try:
            self._run(params)
        except Exception as e:
            self.handle_error(e, "Evaluation")

    # ------------------------------------------------------------------
    # Main flow
    # ------------------------------------------------------------------

    def _run(self, params: EvaluateParams) -> None:
        from trading_rl.constants import EnvBackend
        from trading_rl.evaluation import PolicyLoader, periods_per_year_from_timeframe

        components = frozenset(params.only) if params.only else _ALL_COMPONENTS

        config = self._load_config(params)
        self.console.print(f"[blue]Experiment: {config.experiment_name}[/blue]")
        if params.tracking_uri is None:
            params = replace(
                params,
                tracking_uri=getattr(
                    getattr(config, "tracking", None), "tracking_uri", None
                )
                or "sqlite:///mlflow.db",
            )

        algorithm = getattr(getattr(config, "training", None), "algorithm", "").upper()
        is_random = algorithm == "RANDOM"

        if is_random:
            policy = None  # built per-split from the env action spec
            checkpoint_path = None
            meta = {}
            self.console.print("[dim]Algorithm: RANDOM (no checkpoint needed)[/dim]")
        else:
            checkpoint_path = self._resolve_checkpoint(config, params)
            self.console.print(f"[blue]Checkpoint: {checkpoint_path}[/blue]")
            self.console.print("[dim]Loading policy...[/dim]")
            policy = PolicyLoader.from_checkpoint(
                str(checkpoint_path),
                obs_ndim=2 if is_anytrading_backend(config.env.backend) else 1,
            )
            meta = PolicyLoader.inspect(str(checkpoint_path))
            # Results are written under the scenario's experiment, so scoring a
            # checkpoint of another algorithm would be recorded as this
            # scenario's result (#1841).
            if not checkpoint_algorithm_matches(
                meta.get("algorithm"), algorithm or None
            ):
                raise ValueError(
                    f"Checkpoint {checkpoint_path} was trained with algorithm "
                    f"{meta.get('algorithm')!r}, but scenario "
                    f"'{config.experiment_name}' is configured for {algorithm!r}. "
                    "Pass a checkpoint of the configured algorithm, or override "
                    "training.algorithm to match the checkpoint."
                )
            # On gym_trading_env the order is the frame's and is checked once
            # the data is prepared; only the selection is known here (#1967).
            check_feature_columns_match(
                meta.get("feature_columns"),
                observed_feature_columns(config.env),
                checkpoint_path,
                ordered=not observes_in_frame_order(config.env),
            )
            check_action_mapping_match(
                meta.get("action_mapping"),
                action_mapping(config.env),
                checkpoint_path,
            )
            self.console.print(
                f"[dim]Algorithm: {meta.get('algorithm')}  "
                f"n_obs={meta.get('n_obs')}  n_act={meta.get('n_act')}[/dim]"
            )

        # Taken before evaluation runs, so only the loaded scenario and its
        # overrides (and the adopted trial seed/log_dir) go into it.
        config_hash = _evaluation_config_hash(config)
        self.console.print("[dim]Loading data...[/dim]")

        params.output_dir.mkdir(parents=True, exist_ok=True)

        price_column = getattr(config.env, "price_column", None) or "close"
        backend = str(getattr(config.env, "backend", EnvBackend.TRADINGENV)).lower()
        reward_type = str(getattr(config.env, "reward_type", "log_return"))
        timeframe = getattr(config.data, "timeframe", "1d")
        timeframe_ppy = periods_per_year_from_timeframe(timeframe)

        splits_to_eval, split_dfs, train_symbols, val_symbols = self._resolve_splits(
            config, params, checkpoint_path
        )
        if checkpoint_path is not None and observes_in_frame_order(config.env):
            for split in splits_to_eval:
                check_frame_feature_order(
                    meta, config.env, split_dfs[split].columns, checkpoint_path
                )

        all_results: dict[str, Any] = {}

        mlflow_ctx = self._start_mlflow_run(
            config, meta, checkpoint_path, splits_to_eval, params
        )

        with mlflow_ctx as mlflow_run_id:
            for split in splits_to_eval:
                split_output = self._evaluate_one_split(
                    split,
                    split_dfs[split],
                    config=config,
                    params=params,
                    components=components,
                    policy=policy,
                    is_random=is_random,
                    meta=meta,
                    price_column=price_column,
                    backend=backend,
                    reward_type=reward_type,
                    timeframe_ppy=timeframe_ppy,
                    train_symbols=train_symbols,
                    val_symbols=val_symbols,
                    mlflow_run_id=mlflow_run_id,
                )
                if split_output is not None:
                    if params.data_path is not None:
                        split_output["source_file"] = str(params.data_path)
                    all_results[split] = split_output

            # Write and upload results.json, keeping splits evaluated earlier
            # for the same checkpoint: `--split test` then `--split val` used to
            # leave only val.
            out_json = params.output_dir / "results.json"
            # Checkpoint and steps are both None for RANDOM, so they alone let
            # any two RANDOM scenarios/seeds merge (#1293).
            # Settings edited in the scenario YAML do not show in the override
            # list; without the hash, splits evaluated under different fees
            # were merged into one results.json (#1849).
            policy_identity = {
                "experiment_name": config.experiment_name,
                "seed": config.seed,
                "config_overrides": sorted(params.config_overrides or []),
                "config_hash": config_hash,
            }
            all_results = _merge_earlier_splits(
                out_json,
                all_results,
                checkpoint_path,
                meta.get("total_count"),
                identity=policy_identity,
            )
            with out_json.open("w", encoding="utf-8") as f:
                _dump_json(all_results, f)
            write_asset_meta(out_json, generator="cli/commands/evaluate_command.py")
            record_evaluated_checkpoint(
                params.output_dir,
                checkpoint_path,
                meta.get("total_count"),
                identity=policy_identity,
            )
            self.console.print(f"[green]Results written to {out_json}[/green]")

            if mlflow_run_id:
                import mlflow

                mlflow.log_artifact(str(out_json), "evaluation_summary")
                run_url = self._mlflow_run_url(params.tracking_uri, mlflow_run_id)
                self.console.print(f"[green]MLflow run: {run_url}[/green]")

    # ------------------------------------------------------------------
    # Split resolution
    # ------------------------------------------------------------------

    def _resolve_splits(
        self,
        config: Any,
        params: EvaluateParams,
        checkpoint_path: Path | None,
    ) -> tuple[list[str], dict[str, pd.DataFrame], list[str], list[str]]:
        """Resolve which splits to evaluate and their DataFrames.

        Handles four cases: an arbitrary ``--input`` file, per-symbol val/test
        files (``--per-symbol``), a multi-symbol scenario without ``--per-symbol``
        (train-only fallback or skip), and the standard prepared train/val/test
        dataset. Returns ``(splits_to_eval, split_dfs, train_symbols, val_symbols)``.
        """
        from trading_rl.constants import SplitName
        from trading_rl.data_utils import build_prepared_dataset

        if getattr(config.data, "data_paths", None):
            # Filename prefix, as data preparation groups files (#1895).
            train_symbols = sorted(
                {symbol_from_path(p) for p in config.data.data_paths}
            )
        else:
            # Same label rule as the training pipeline: DataConfig.symbols
            # defaults to BTC/USDT, so single-file scenarios use the file stem.
            from trading_rl.pipeline.evaluation import _single_file_symbols

            train_symbols = _single_file_symbols(config.data)
        if getattr(config.data, "val_data_paths", None):
            val_symbols = sorted(
                {symbol_from_path(p) for p in config.data.val_data_paths}
            )
        else:
            val_symbols = train_symbols
        has_val_paths = bool(getattr(config.data, "val_data_paths", None))
        eval_paths = list(
            getattr(config.data, "val_data_paths", None)
            or getattr(config.data, "data_paths", None)
            or []
        )
        if eval_paths and getattr(config.data, "memmap_dir", None):
            # In memmap mode the train frame is one day file of the single eval
            # symbol, not the pooled training symbols (#1329). Without
            # val_data_paths, val and test come from that same representative
            # training file too (#1627).
            from trading_rl.constants import EvalSymbolSelection
            from trading_rl.data.preparation import _resolve_symbol_index

            idx = _resolve_symbol_index(
                getattr(
                    config.data, "eval_symbol_selection", EvalSymbolSelection.FIRST
                ),
                len(eval_paths),
                seed=getattr(config, "seed", None),
            )
            train_symbols = [
                symbol_from_path(eval_paths[min(idx, len(eval_paths) - 1)])
            ]
            if not has_val_paths:
                val_symbols = train_symbols

        val_data_paths = getattr(config.data, "val_data_paths", None)
        wants_val_or_test = params.split == "all" or params.split in {
            SplitName.VAL,
            SplitName.TEST,
        }
        if params.data_path is not None or (
            val_data_paths and wants_val_or_test and params.per_symbol
        ):
            # These paths restore the stored scaler state by feature name
            # instead of refitting it, so the refit comparison of the standard
            # path does not apply; compare the definitions instead (#1974).
            _check_feature_definitions_match_checkpoint(
                config, checkpoint_path, self.logger
            )

        if params.data_path is not None:
            if not params.data_path.exists():
                raise FileNotFoundError(f"--input not found: {params.data_path}")
            self.console.print(
                f"[dim]Preparing arbitrary data: {params.data_path}[/dim]"
            )
            arbitrary_df = self._prepare_arbitrary_df(
                params.data_path, config, checkpoint_path
            )
            # Training and --per-symbol drop the cold-start rows of each day
            # file; scoring them here would include exploded running z-scores
            # the agent never saw (#1529).
            arbitrary_df = _apply_warmup_skip(
                arbitrary_df,
                int(getattr(getattr(config, "data", None), "warmup_rows", 0) or 0),
                self.logger,
                label=f"--input {params.data_path.name}",
            )
            # Downstream parsers (result collect, the per-symbol router) read
            # '<split>_<SYMBOL>'; the raw stem 'AAPL_2026-03-10_...' made them
            # take the date as the symbol (#1404). LOB files start with the
            # symbol; the full path is kept in the entry's source_file.
            split_name = f"input_{_input_symbol(params.data_path)}"
            return [split_name], {split_name: arbitrary_df}, train_symbols, val_symbols

        if val_data_paths and wants_val_or_test and params.per_symbol:
            # Per-symbol eval: each symbol evaluated independently to avoid
            # cross-symbol price artefacts; results go to per_symbol/{SYMBOL}/.
            self.console.print(
                "[dim]--per-symbol: evaluating each symbol independently[/dim]"
            )
            splits_to_eval, split_dfs = self._resolve_per_symbol_splits(
                config, params, [str(p) for p in val_data_paths], checkpoint_path
            )
        elif val_data_paths and wants_val_or_test and not params.per_symbol:
            # Multi-symbol scenarios can only produce val/test through the
            # per-symbol path. Silently substituting the train split here made
            # in-sample metrics, benchmark tables and bootstrap significance
            # tests flow into the thesis snapshots as out-of-sample results.
            raise ValueError(
                f"Scenario '{config.experiment_name}' defines data.val_data_paths, so the "
                f"{params.split!r} split can only be evaluated per symbol. "
                "Re-run with --per-symbol, or pass --split train to evaluate the "
                "training split deliberately."
            )
        else:
            dataset = build_prepared_dataset(config, self.logger)
            _check_feature_state_matches_checkpoint(
                dataset.feature_pipeline_state, checkpoint_path, config
            )
            splits_to_eval = (
                list(SplitName) if params.split == "all" else [SplitName(params.split)]
            )
            split_dfs = {
                SplitName.TRAIN: dataset.train_df,
                SplitName.VAL: dataset.val_df,
                SplitName.TEST: dataset.test_df,
            }

        return splits_to_eval, split_dfs, train_symbols, val_symbols

    # ------------------------------------------------------------------
    # Per-split evaluation
    # ------------------------------------------------------------------

    def _evaluate_one_split(
        self,
        split: str,
        split_df: pd.DataFrame,
        *,
        config: Any,
        params: EvaluateParams,
        components: frozenset[str],
        policy: Any,
        is_random: bool,
        meta: dict,
        price_column: str,
        backend: str,
        reward_type: str,
        timeframe_ppy: float,
        train_symbols: list[str],
        val_symbols: list[str],
        mlflow_run_id: str | None,
    ) -> dict[str, Any] | None:
        """Run rollout, metrics, benchmarks, and stats for one split.

        Returns the split's result dict, or None if the split was skipped
        for having fewer than 2 rows or no evaluable steps after trimming.
        """
        from trading_rl.evaluation import (
            StrategyEvaluator,
            StrategyEvaluatorConfig,
            run_all_statistical_tests,
        )
        from trading_rl.evaluation.benchmarks import (
            BenchmarkEngine,
            benchmarks_from_config,
        )
        from trading_rl.evaluation.evaluator import (
            EvaluatorEnvConfig,
            latency_fields_from_env,
            policy_plot_identity,
        )
        from trading_rl.evaluation.report import _periods_per_year_from_index
        from trading_rl.pipeline.evaluation import build_evaluation_context_for_split

        if len(split_df) < 2:
            self.console.print(
                f"[yellow]Skipping {split} split: insufficient data[/yellow]"
            )
            return None

        self.console.print(
            f"[bold]Evaluating {split} split ({len(split_df):,} rows)...[/bold]"
        )

        # Per-symbol mode: route artifacts to per_symbol/{SYMBOL}/
        per_symbol_sym: str | None = None
        if params.per_symbol and isinstance(split, str) and "_" in split:
            per_symbol_sym = split.split("_", 1)[1]
            split_out_dir = params.output_dir / "per_symbol" / per_symbol_sym
        else:
            split_out_dir = params.output_dir
        split_out_dir.mkdir(parents=True, exist_ok=True)

        split_ctx = build_evaluation_context_for_split(
            split=split,
            df=split_df,
            config=config,
        )
        # first_traded_row trims the frame (e.g. by the anytrading window), so
        # the untrimmed length check above misses a split left with no steps.
        # Same rule as the training pipeline (#1345); without it the benchmark
        # build raises and the other splits' results are never written.
        if split_ctx.max_steps < 1:
            self.console.print(
                f"[yellow]Skipping {split} split: no evaluable steps after "
                f"trimming ({len(split_df):,} rows in, {len(split_ctx.df):,} "
                "left)[/yellow]"
            )
            close = getattr(split_ctx.env, "close", None)
            if callable(close):
                close()
            return None
        # Without the rows the environment only uses as its first observation.
        split_df = split_ctx.df
        # From the trimmed frame, as the evaluator annualizes the strategy row;
        # the untrimmed one put benchmark rows and tests on another factor (#1855).
        periods_py = _periods_per_year_from_index(split_df) or timeframe_ppy
        sample_path = save_observation_sample_artifact(
            split=split,
            df=split_ctx.df,
            output_dir=split_out_dir / ArtifactPaths.EVAL_DATA,
        )
        self.console.print(f"[dim]  Observation sample parquet → {sample_path}[/dim]")
        self.console.print(
            f"[dim]  Building environment ({split_ctx.max_steps:,} steps)...[/dim]"
        )
        eval_config = StrategyEvaluatorConfig(
            reward_type=reward_type,
            backend=backend,
            max_steps=split_ctx.max_steps,
            price_column=price_column,
            enable_plots="plots" in components,
            # The benchmark table compares against the agent's row, which is
            # built from these metrics; without them --only benchmarks wrote a
            # table with no Strategy row over the complete one (#1625).
            enable_metrics=bool({"metrics", "benchmarks"} & components),
            periods_per_year=periods_py,
            **_plot_settings(config),
            eval_plots=tuple(
                getattr(
                    config.evaluation,
                    "eval_plots",
                    ("rewards", "positions", "portfolio_value"),
                )
            ),
            training_steps=int(meta["total_count"])
            if meta.get("total_count") is not None
            else None,
            training_episodes=int(meta["total_episodes"])
            if meta.get("total_episodes") is not None
            else None,
            benchmarks=benchmarks_from_config(config.benchmarks)
            if getattr(config, "benchmarks", None)
            else None,
            # Needed to turn recorded actions into the positions they stand for.
            env=EvaluatorEnvConfig(
                name=getattr(config.env, "name", ""),
                positions=list(config.env.positions),
                # Equity plots and benchmark lines start from this value; the
                # 10,000 default disagreed with the broker's actual capital.
                trading_fees=config.env.trading_fees,
                borrow_interest_rate=config.env.borrow_interest_rate,
                initial_portfolio_value=config.env.initial_portfolio_value,
                price_column=price_column,
                continuous_action_thresholds=tuple(
                    config.env.continuous_action_thresholds
                ),
                action_every_n_steps=config.env.action_every_n_steps,
                **latency_fields_from_env(config.env),
            ),
            **policy_plot_identity("RANDOM" if is_random else None),
        )

        if is_random:
            import torch
            from torchrl.envs.utils import RandomPolicy

            split_policy = RandomPolicy(split_ctx.env.action_spec)
            if config.seed is not None:
                torch.manual_seed(config.seed)
        else:
            split_policy = policy
        evaluator = StrategyEvaluator(
            env_factory=lambda df, cfg, env=split_ctx.env: env,
            policy=split_policy,
            config=eval_config,
        )

        self.console.print("[dim]  Running policy rollout...[/dim]")
        result = evaluator.evaluate_split(split, split_df, env=split_ctx.env)
        self.console.print(
            f"[dim]  Rollout done: {len(result.simple_returns):,} steps, "
            f"final reward {result.final_reward:.4f}[/dim]"
        )

        split_output: dict[str, Any] = {
            "split": split,
            "final_reward": result.final_reward,
            "n_steps": len(result.simple_returns),
        }

        if "metrics" in components and result.metrics:
            self.console.print("[dim]  Computing metrics...[/dim]")
            from trading_rl.pipeline.evaluation import (
                enabled_metric_names,
                filter_metric_report,
            )

            # Same filter as the training-time writers (#1388).
            enabled_metrics = enabled_metric_names(config)
            filtered_metrics = filter_metric_report(result.metrics, enabled_metrics)
            split_output["metrics"] = filtered_metrics
            split_symbols = _split_symbols(
                split,
                per_symbol_sym=per_symbol_sym,
                data_path=params.data_path,
                train_symbols=train_symbols,
                val_symbols=val_symbols,
            )
            # Metrics cover only the bars the rollout stepped through
            # (evaluation.eval_steps may cap it), so report that window (#1365).
            n_scored = len(result.simple_returns)
            shown_df = split_df.iloc[: n_scored + 1] if split_df is not None else None
            self._print_metrics_table(
                split, result.metrics, split_df=shown_df, symbols=split_symbols
            )
            if mlflow_run_id:
                from trading_rl.callbacks.artifacts import log_evaluation_report

                log_evaluation_report(filtered_metrics, split_prefix=split)

        if "benchmarks" in components or "stats" in components:
            self.console.print("[dim]  Building benchmarks...[/dim]")
            # Filled-at rows: benchmarks and paired tests must match the agent's
            # latency-shifted price path.
            bench_df = latency_price_frame(split_df, config.env)
            benchmarks, _ = BenchmarkEngine.build(
                bench_df, config.benchmarks, price_column, backend=config.env.backend
            )

            random_trials: list[Any] | None = None
            if getattr(config.benchmarks, "is_random", False):
                try:
                    from trading_rl.evaluation.statistical_benchmarks import (
                        compute_random_returns_from_prices,
                        random_policy_positions,
                    )

                    self.console.print("[dim]  Computing random baseline...[/dim]")
                    _price_col = getattr(config.env, "price_column", None) or "close"
                    _pos, _probs = random_policy_positions(config.env)
                    random_trials = compute_random_returns_from_prices(
                        bench_df[_price_col],
                        split_ctx.max_steps,
                        n_trials=getattr(config.benchmarks, "n_random_trials", 10),
                        seed=resolve_random_benchmark_seed(config),
                        trading_fees=getattr(config.env, "trading_fees", 0.0),
                        positions=_pos,
                        position_probs=_probs,
                        every_n=getattr(config.env, "action_every_n_steps", 1),
                        broker_returns=is_broker_backend(config.env.backend),
                        flat_start=is_anytrading_backend(config.env.backend),
                    )
                except Exception as _rand_err:
                    self.console.print(
                        f"[dim yellow]  Random baseline failed: {_rand_err}[/dim yellow]"
                    )

            n_ready = len(benchmarks) + bool(random_trials)
            self.console.print(f"[dim]  {n_ready} benchmark(s) ready[/dim]")

            if "benchmarks" in components and n_ready:
                bench_out = build_bench_out(
                    result.simple_returns,
                    benchmarks,
                    split_ctx.max_steps,
                    periods_py,
                    random_trials=random_trials,
                    broker_returns=is_broker_backend(config.env.backend),
                    flat_start=is_anytrading_backend(config.env.backend),
                )
                _enabled = getattr(
                    getattr(config, "metrics", None), "enabled_set", None
                )
                if _enabled is not None:
                    for entry in bench_out.values():
                        entry["benchmark_metrics"] = {
                            k: v
                            for k, v in entry["benchmark_metrics"].items()
                            if k in _enabled
                        }
                split_output["benchmarks"] = bench_out
                _enabled = getattr(
                    getattr(config, "metrics", None), "enabled_set", None
                )
                strategy_dict = (
                    result.metrics.to_filtered_dict(_enabled)
                    if result.metrics
                    else None
                )
                self._print_benchmark_table(split, bench_out, strategy_dict)
                json_p, png_p = save_benchmark_table_artifact(
                    split,
                    # Only the rows the rollout scored (#1389), as the
                    # training-time writer does; an early-ended rollout
                    # scores fewer than max_steps (#1859).
                    split_df.iloc[
                        : min(len(result.simple_returns), split_ctx.max_steps) + 1
                    ],
                    bench_out,
                    strategy_dict,
                    split_out_dir,
                )
                self.console.print(f"[dim]  Benchmark table JSON → {json_p}[/dim]")
                self.console.print(f"[dim]  Benchmark table PNG  → {png_p}[/dim]")
                if mlflow_run_id:
                    self._log_benchmarks_to_mlflow(bench_out, split)

            if "stats" in components and getattr(config, "statistical_testing", None):
                stat_results = run_all_statistical_tests(
                    strategy_returns=result.simple_returns,
                    benchmarks=benchmarks,
                    max_steps=split_ctx.max_steps,
                    config=config.statistical_testing,
                    random_baseline_trials=random_trials or None,
                    periods_per_year=periods_py,
                    status_fn=lambda msg: self.console.print(f"[dim]  {msg}[/dim]"),
                    broker_returns=is_broker_backend(config.env.backend),
                    flat_start=is_anytrading_backend(config.env.backend),
                )
                split_output["statistical_tests"] = stat_results
                if mlflow_run_id:
                    from trading_rl.callbacks.artifacts import (
                        log_statistical_tests,
                    )

                    log_statistical_tests(
                        stat_results,
                        split_prefix=split,
                        log_to_research_artifacts=(
                            config.statistical_testing.log_to_research_artifacts
                        ),
                        research_artifact_subdir=(
                            config.statistical_testing.research_artifact_subdir
                        ),
                    )

        if params.save_rollout:
            self._save_rollout_data(result, split, split_df, split_out_dir)

        if params.save_trades:
            self._save_trade_log(split_ctx.env, split, split_out_dir)

        if "plots" in components and result.plots:
            self.console.print("[dim]  Saving plots...[/dim]")
            self._save_plots(result.plots, split, split_out_dir)
            if mlflow_run_id:
                from trading_rl.callbacks.artifacts import log_evaluation_plots

                _rollout = result.plots.get("_rollout_plot_data")
                _equity = result.plots.get("_equity_plot_data")
                _plot_data = (
                    {**(_rollout or {}), **(_equity or {})}
                    if (_rollout or _equity)
                    else None
                )
                log_evaluation_plots(
                    reward_plot=result.plots.get("reward_plot"),
                    action_plot=result.plots.get("action_plot"),
                    equity_curve_plot=result.plots.get("portfolio_value_plot"),
                    artifact_path_prefix=ArtifactPaths.eval_plots(split),
                    plot_data=_plot_data,
                )

        return split_output

    # ------------------------------------------------------------------
    # Arbitrary data preparation
    # ------------------------------------------------------------------

    def _prepare_arbitrary_df(
        self,
        data_path: Path,
        config: Any,
        checkpoint_path: Path | None = None,
        allow_fit: bool = True,
        anchor_test_half: bool = False,
    ) -> pd.DataFrame:
        """Load a raw parquet file, apply the scenario's feature pipeline, and return a prepared DataFrame.

        Results are cached under ``config.data.feature_cache_dir`` keyed by the file's
        modification time and all preparation settings, so repeated calls on the
        same file are cheap after the first run.

        Args:
            data_path: Path to the eval data file
            config: Experiment config
            checkpoint_path: Path to checkpoint (used to restore training pipeline state)
            allow_fit: Fit a fresh pipeline on this data when the checkpoint has no
                pipeline state. Only meant for explicit ``--input`` sanity checks;
                val/test splits must not leak their own statistics.
            anchor_test_half: The caller cuts the frame at its midpoint into
                val and test halves. Split-anchored features (trend) then restart
                at the midpoint, as training-time per-day preparation does (#1763).
        """
        import hashlib

        import pandas as pd

        from trading_rl.constants import EnvBackend, EnvMode
        from trading_rl.data.hft import (
            _deduplicate_hft_index_single,
            _derive_close_hft_single,
        )
        from trading_rl.data.loading import load_trading_data

        filter_lob_levels = getattr(config.data, "filter_lob_levels", None)
        filter_lob_keep_trades = getattr(config.data, "filter_lob_keep_trades", False)
        max_rows_per_file = getattr(config.data, "max_rows_per_file", None)
        # Groups take precedence over a feature file, as in data preparation.
        feature_config = getattr(config.data, "feature_groups", None) or getattr(
            config.data, "feature_config", None
        )
        feature_cache_dir = getattr(config.data, "feature_cache_dir", None)
        mode = str(getattr(config.env, "mode", "mft")).lower().strip()
        backend = str(getattr(config.env, "backend", "")).lower().strip()
        stem = data_path.stem
        warmup_rows = int(getattr(config.data, "warmup_rows", 0) or 0)

        # --- Cache check ---
        cache_path: Path | None = None
        if feature_cache_dir and feature_config:
            ckpt_id = ""
            if checkpoint_path is not None and checkpoint_path.exists():
                ckpt_id = str(checkpoint_path.stat().st_mtime_ns)
            # Content, not path: an edited feature file must not hit old entries.
            feature_file = Path(feature_config)
            feature_hash = (
                hashlib.md5(
                    feature_file.read_bytes(), usedforsecurity=False
                ).hexdigest()
                if feature_file.exists()
                else feature_config
            )
            trades_sig = ":trades" if filter_lob_keep_trades else ""
            if max_rows_per_file is not None:
                trades_sig += f":rows{max_rows_per_file}"
            # A corrected feature formula must not hit entries built with the old
            # one; appended only when non-empty so existing keys hold (#1385).
            from trading_rl.data.cache import (
                pipeline_formula_signature,
                pipeline_normalization_signature,
            )

            _key_pipeline = resolve_feature_pipeline(config, self.logger)
            _key_configs = getattr(_key_pipeline, "feature_configs", [])
            formulas = pipeline_formula_signature(_key_configs)
            formula_sig = f"|{sorted(formulas.items())}" if formulas else ""
            # Normalizer changes (#1394) must not hit old entries either (#1597).
            norms = pipeline_normalization_signature(_key_configs)
            formula_sig += f"|norm{sorted(norms.items())}" if norms else ""
            # Entries built before the midpoint anchor (#1763) must not be served
            # to the per-symbol path; other keys stay unchanged.
            from trading_rl.data.cache import pipeline_anchors_to_splits

            if anchor_test_half and pipeline_anchors_to_splits(
                _key_pipeline, feature_config
            ):
                formula_sig += "|anchor_mid"
                # The val half's episode starts after the warm-up (#1879).
                if warmup_rows > 0:
                    formula_sig += f"|warmup_anchor{warmup_rows}"
            sig = hashlib.md5(
                f"{data_path}:{data_path.stat().st_mtime_ns}:{filter_lob_levels}:{feature_hash}:{mode}:{backend}:{ckpt_id}{trades_sig}{formula_sig}".encode(),
                usedforsecurity=False,
            ).hexdigest()
            cache_path = Path(feature_cache_dir) / f"eval_{sig}.parquet"

        if cache_path is not None and cache_path.exists():
            self.console.print(f"[dim]  Loading from cache ({data_path.name})[/dim]")
            return pd.read_parquet(cache_path)

        # --- Compute from scratch ---
        eval_fit = False
        from trading_rl.data.preparation import _drop_incomplete_rows

        df = load_trading_data(str(data_path))
        if max_rows_per_file is not None:
            df = df.iloc[:max_rows_per_file]
        df = _drop_incomplete_rows(df, str(data_path), self.logger)
        self.console.print(
            f"[dim]  Loaded {len(df):,} rows from {data_path.name}[/dim]"
        )

        if filter_lob_levels is not None:
            from trading_rl.data.lob_filters import filter_unchanged_lob

            before = len(df)
            df = filter_unchanged_lob(
                df, levels=filter_lob_levels, keep_trades=filter_lob_keep_trades
            )
            self.console.print(
                f"[dim]  LOB filter: {before:,} → {len(df):,} rows[/dim]"
            )

        # Without a feature file, training used the default pipeline, so the
        # policy expects its columns; skipping features here left the frame
        # with no observation columns at all (#1626).
        from trading_rl.data.loading import build_feature_pipeline_with_state
        from trading_rl.features import create_default_pipeline

        restore_result = build_feature_pipeline_with_state(
            resolve_feature_pipeline(config, self.logger) or create_default_pipeline(),
            checkpoint_path=checkpoint_path,
            symbol=stem.split("_")[0],
        )
        pipeline = restore_result.pipeline

        if restore_result.restored:
            self.console.print(
                "[dim]  Restored training pipeline state from "
                f"{restore_result.source} ({restore_result.state_size} features)[/dim]"
            )
        elif not allow_fit:
            raise RuntimeError(
                "pipeline state unavailable in the checkpoint - refusing to "
                "fit a fresh pipeline on evaluation data (would leak "
                "eval-set statistics). Use --input for sanity checks."
            )
        else:
            self.logger.warning(
                "Pipeline state not available in checkpoint — normalizing eval data with eval statistics. "
                "Metrics may not reflect true out-of-sample performance. Use --input mode only for "
                "sanity checks; production eval should use prepared splits from training time."
            )
            pipeline.fit(df)
            eval_fit = True

        if anchor_test_half:
            # After the LOB filter, on the rows the caller cuts; the HFT steps
            # below keep the row count, so the midpoint stays the test start.
            # The caller drops the val half's warm-up rows, so its episode
            # starts at warmup_rows, as in per-day preparation (#1879).
            mid = len(df) // 2
            df.attrs["episode_starts"] = [
                *([warmup_rows] if 0 < warmup_rows < mid else []),
                mid,
            ]
        features = pipeline.transform(df)
        df = pd.concat([df, features], axis=1)
        self.console.print(
            f"[dim]  Features computed: {len(features.columns)} columns[/dim]"
        )

        if mode == EnvMode.HFT:
            df = _derive_close_hft_single(df, stem, self.logger)
        if mode == EnvMode.HFT and backend == EnvBackend.TRADINGENV:
            df = _deduplicate_hft_index_single(df, stem, self.logger)

        # Frames normalised with their own statistics must never be served to a
        # caller that forbids fitting (the cache key does not tell them apart).
        if cache_path is not None and not eval_fit:
            Path(feature_cache_dir).mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_path)
            self.console.print(f"[dim]  Cached → {cache_path.name}[/dim]")

        return df

    def _resolve_per_symbol_splits(
        self,
        config: Any,
        params: EvaluateParams,
        val_data_paths: list[str],
        checkpoint_path: Path | None = None,
    ) -> tuple[list[str], dict[str, pd.DataFrame]]:
        """Prepare each val file as an independent single-symbol DataFrame.

        Mirrors _build_per_day_splits: splits each file 50/50 so "val" is the
        first half and "test" is the second half. Returns a list of split-keys
        (e.g. ``["test_AAPL", "test_AMZN", ...]``) and the corresponding map.

        Fast path: if prepared_data_dir contains val_{sym}_prepared.parquet and
        test_{sym}_prepared.parquet (written by _build_per_day_splits during
        training), those are used directly — no feature recomputation.
        """
        from pathlib import Path

        import pandas as pd

        from trading_rl.constants import SplitName

        prepared_dir_str = getattr(
            getattr(config, "data", None), "prepared_data_dir", None
        )
        prepared_dir = Path(prepared_dir_str) if prepared_dir_str else None
        validation_size = getattr(
            getattr(config, "data", None), "validation_size", None
        )
        test_size = getattr(getattr(config, "data", None), "test_size", None)

        requested: set[str] = (
            {SplitName.VAL, SplitName.TEST}
            if params.split == "all"
            else {SplitName(params.split)}
        )
        splits_to_eval: list[str] = []
        split_dfs: dict[str, Any] = {}

        # Scenarios share prepared directories, so the files may have been built
        # with other features or filters than this config asks for.
        if prepared_dir is not None and not prepared_splits_match_config(
            config, prepared_dir
        ):
            self.console.print(
                f"[yellow]{prepared_dir} was prepared with different data settings; "
                "recomputing features for this config.[/yellow]"
            )
            prepared_dir = None

        for val_path in val_data_paths:
            stem = Path(val_path).stem
            symbol = stem.split("_")[0]

            # Fast path: use already-prepared per-symbol parquets from training.
            val_prepared = (
                prepared_dir / f"val_{symbol}_prepared.parquet"
                if prepared_dir
                else None
            )
            test_prepared = (
                prepared_dir / f"test_{symbol}_prepared.parquet"
                if prepared_dir
                else None
            )

            if (
                val_prepared is not None
                and val_prepared.exists()
                and test_prepared is not None
                and test_prepared.exists()
            ):
                self.console.print(
                    f"[dim]  {symbol}: loading from prepared cache ({val_prepared.parent.name}/)[/dim]"
                )
                if SplitName.VAL in requested:
                    key = f"val_{symbol}"
                    df_val = pd.read_parquet(val_prepared)
                    if validation_size is not None:
                        df_val = df_val.iloc[:validation_size]
                    split_dfs[key] = df_val
                    splits_to_eval.append(key)
                if SplitName.TEST in requested:
                    key = f"test_{symbol}"
                    df_test = pd.read_parquet(test_prepared)
                    if test_size is not None:
                        df_test = df_test.iloc[:test_size]
                    split_dfs[key] = df_test
                    splits_to_eval.append(key)
            else:
                self.console.print(
                    f"[dim]  {symbol}: computing features ({Path(val_path).name})[/dim]"
                )
                df = self._prepare_arbitrary_df(
                    Path(val_path),
                    config,
                    checkpoint_path,
                    # RANDOM has no checkpoint and ignores observations, so
                    # fitting on eval data cannot leak anything (#1428).
                    allow_fit=str(
                        getattr(getattr(config, "training", None), "algorithm", "")
                    ).upper()
                    == "RANDOM",
                    anchor_test_half=True,
                )
                # Annualize both halves with the factor of the whole file, as
                # the prepared per-symbol files are; a half-day of 24/7 data
                # alone infers too small a factor (#1874).
                _stamp_dataset_periods_per_year(df)
                mid = len(df) // 2
                # Training strips the cold-start rows from each val file before
                # evaluating; mirror that so metrics match (#1426).
                val_half = _apply_warmup_skip(
                    df.iloc[:mid],
                    int(getattr(getattr(config, "data", None), "warmup_rows", 0) or 0),
                    self.logger,
                    label=f"val file {Path(val_path).name}",
                )
                if SplitName.VAL in requested:
                    key = f"val_{symbol}"
                    split_dfs[key] = val_half.iloc[:validation_size].copy()
                    splits_to_eval.append(key)
                if SplitName.TEST in requested:
                    key = f"test_{symbol}"
                    split_dfs[key] = df.iloc[mid:].iloc[:test_size].copy()
                    splits_to_eval.append(key)

        return splits_to_eval, split_dfs

    # ------------------------------------------------------------------
    # MLflow helpers
    # ------------------------------------------------------------------

    def _start_mlflow_run(
        self,
        config: Any,
        meta: dict,
        checkpoint_path: Path,
        splits_to_eval: list[str],
        params: EvaluateParams,
    ):
        """Return a context manager that either starts a real MLflow run or is a no-op."""
        if params.no_mlflow:
            return _noop_context()

        try:
            from datetime import UTC, datetime

            import mlflow

            mlflow.set_tracking_uri(params.tracking_uri)
            mlflow.set_experiment(config.experiment_name)

            source_run_id = meta.get("mlflow_run_id") or "unknown"
            timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
            run_name = f"{config.experiment_name}_eval_{timestamp}"

            tags = {
                "eval_checkpoint": str(checkpoint_path),
                "eval_splits": ",".join(splits_to_eval),
                "source_run_id": source_run_id,
                "mlflow.runName": run_name,
                "run_type": "evaluation",
            }

            ctx = mlflow.start_run(run_name=run_name, tags=tags)

            # We need to inject param logging before entering the context —
            # do it lazily in a wrapper so params are logged inside the run.
            return _MlflowRunContext(ctx, meta, checkpoint_path, splits_to_eval)

        except Exception as exc:
            self.logger.warning("mlflow unavailable skip run creation err={}", exc)
            return _noop_context()

    def _log_benchmarks_to_mlflow(self, bench_out: dict[str, Any], split: str) -> None:
        try:
            import mlflow
            import numpy as np

            for bench_name, entry in bench_out.items():
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".json", delete=False
                ) as f:
                    _dump_json(entry, f)
                    f.flush()
                    mlflow.log_artifact(f.name, f"benchmarks/{split}/{bench_name}")
                    os.unlink(f.name)

                bench_metrics = entry.get("benchmark_metrics", entry)
                rel_metrics = entry.get("relative_metrics", {})
                for key, _, _ in _PERF_ROWS:
                    val = bench_metrics.get(key)
                    if val is not None and np.isfinite(float(val)):
                        mlflow.log_metric(
                            f"bench_{split}_{bench_name}_{key}", float(val)
                        )
                for key in ("alpha", "beta", "information_ratio", "tracking_error"):
                    val = rel_metrics.get(key)
                    if val is not None and np.isfinite(float(val)):
                        mlflow.log_metric(
                            f"bench_{split}_{bench_name}_{key}", float(val)
                        )
        except Exception as exc:
            self.logger.warning("log benchmarks to mlflow failed err={}", exc)

    @staticmethod
    def _mlflow_run_url(tracking_uri: str, run_id: str) -> str:
        if tracking_uri.startswith("sqlite:///"):
            db_path = tracking_uri[len("sqlite:///") :]
            abs_db = Path(db_path).resolve()
            return f"mlflow ui --backend-store-uri sqlite:///{abs_db}  →  run {run_id}"
        return f"{tracking_uri}  →  run {run_id}"

    # ------------------------------------------------------------------
    # Config and checkpoint helpers
    # ------------------------------------------------------------------

    def _load_config(self, params: EvaluateParams) -> Any:
        if params.config_file is None:
            raise ValueError("evaluate needs a SCENARIO.")

        config = self._load_experiment_config(
            params.config_file, command="evaluate", overrides=params.config_overrides
        )
        if params.experiment_name:
            config.experiment_name = params.experiment_name
        self.console.print(f"[dim]Config: {params.config_file}[/dim]")
        return config

    def _resolve_checkpoint(self, config: Any, params: EvaluateParams) -> Path:
        if params.checkpoint is not None:
            if not params.checkpoint.exists():
                raise FileNotFoundError(f"Checkpoint not found: {params.checkpoint}")
            adopt_trial_dir_seed(
                config,
                params.checkpoint,
                seed_overridden=overrides_seed(params.config_overrides),
            )
            return params.checkpoint

        log_dir = Path(config.logging.log_dir)
        from trading_rl.trainers.checkpointing import (
            checkpoint_progress,
            experiment_checkpoints,
            latest_run_checkpoint,
        )

        # Step counts only compare within one run; the directory may hold older
        # runs, other seeds of a sweep, or other experiments.
        algorithm = getattr(getattr(config, "training", None), "algorithm", None)
        matches = experiment_checkpoints(
            log_dir, config.experiment_name, algorithm=algorithm
        )
        if not matches:
            raise FileNotFoundError(
                f"No {algorithm or ''} checkpoints found for "
                f"'{config.experiment_name}' in {log_dir}. "
                "Provide --checkpoint explicitly."
            )
        chosen = latest_run_checkpoint(matches)
        step, _ = checkpoint_progress(chosen)
        # The trial's seed picks the rotated eval symbol and benchmark seeds (#1427).
        adopt_trial_dir_seed(
            config, chosen, seed_overridden=overrides_seed(params.config_overrides)
        )
        self.console.print(
            f"[dim]Auto-selected checkpoint: {chosen} (step {step:,})[/dim]"
        )
        self._warn_newer_other_experiment(log_dir, chosen, matches, config)
        return chosen

    def _warn_newer_other_experiment(
        self, log_dir: Path, chosen: Path, matches: list[Path], config: Any
    ) -> None:
        """Warn when *log_dir* holds a newer checkpoint of another experiment.

        A run trained with ``--name`` writes into the scenario's log_dir under
        its own experiment name, so the auto-selection above skips it and
        silently evaluates an older run (#1983).

        Args:
            log_dir: Directory searched for checkpoints.
            chosen: The auto-selected checkpoint.
            matches: Checkpoints of the configured experiment.
            config: Loaded experiment config.
        """
        from trading_rl.trainers.checkpointing import _read_checkpoint

        chosen_mtime = chosen.stat().st_mtime
        own = {p.resolve() for p in matches}
        others: set[str] = set()
        for path in log_dir.rglob("*_checkpoint*.pt"):
            if path.resolve() in own or path.stat().st_mtime <= chosen_mtime:
                continue
            name = _read_checkpoint(path).get("mlflow_experiment_name")
            if name and name != config.experiment_name:
                others.add(str(name))
        if others:
            self.console.print(
                f"[yellow]Warning: {log_dir} holds newer checkpoints of other "
                f"experiment(s) {sorted(others)}; evaluating "
                f"'{config.experiment_name}'. Pass --name (MCP: experiment_name) "
                "or --checkpoint to evaluate one of those.[/yellow]"
            )

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def _print_metrics_table(
        self,
        split: str,
        metrics: dict[str, float],
        split_df: pd.DataFrame | None = None,
        symbols: list[str] | None = None,
    ) -> None:
        self.display.print_metrics_table(split, metrics, split_df, symbols)

    def _print_benchmark_table(
        self,
        split: str,
        bench_out: dict[str, Any],
        strategy_metrics: dict[str, Any] | None = None,
    ) -> None:
        self.display.print_benchmark_table(split, bench_out, strategy_metrics)

    def _save_rollout_data(
        self,
        result: Any,
        split: str,
        split_df: pd.DataFrame,
        output_dir: Path,
    ) -> None:
        import numpy as np
        import pandas as pd

        n = min(len(result.last_positions), len(result.simple_returns), len(split_df))
        if n == 0:
            self.console.print(f"[yellow]No rollout data to save for {split}[/yellow]")
            return

        index = split_df.index[:n]
        data: dict[str, Any] = {
            "action": np.array(result.last_positions[:n], dtype=np.float32),
            "simple_return": result.simple_returns[:n].astype(np.float32),
        }
        if result.cumulative_returns is not None:
            cum = result.cumulative_returns
            # cumulative_returns is built with include_initial=True → length n+1
            if len(cum) == n + 1:
                cum = cum[1:]
            data["cumulative_log_return"] = cum[:n].astype(np.float32)

        out_df = pd.DataFrame(data, index=index)
        out_path = output_dir / f"{split}_rollout.parquet"
        out_df.to_parquet(out_path)
        write_asset_meta(out_path, generator="cli/commands/evaluate_command.py")
        self.console.print(f"[dim]Rollout data ({n:,} steps) → {out_path}[/dim]")

    def _save_trade_log(self, env: Any, split: str, output_dir: Path) -> None:
        from trading_rl.evaluation.returns import extract_trade_log

        trade_df = extract_trade_log(env)
        if trade_df is None:
            self.console.print(
                f"[yellow]Trade log unavailable for {split} (no broker found)[/yellow]"
            )
            return
        if trade_df.empty:
            self.console.print(f"[dim]  No trades recorded for {split}[/dim]")
            return

        out_path = output_dir / f"{split}_trades.csv"
        trade_df.to_csv(out_path, index=False)
        write_asset_meta(out_path, generator="cli/commands/evaluate_command.py")
        self.console.print(
            f"[dim]  Trade log ({len(trade_df):,} trades) → {out_path}[/dim]"
        )

    def _save_plots(self, plots: dict[str, Any], split: str, output_dir: Path) -> None:
        for name, fig in plots.items():
            if fig is None or name.startswith("_"):
                continue
            out_path = output_dir / f"{split}_{name}.png"
            try:
                if hasattr(fig, "save"):
                    fig.save(str(out_path), dpi=225, verbose=False)
                else:
                    fig.savefig(out_path, bbox_inches="tight", dpi=225)
                write_asset_meta(out_path, generator="cli/commands/evaluate_command.py")
                self.console.print(f"[dim]Saved plot: {out_path}[/dim]")
            except Exception as exc:
                self.logger.warning("save plot failed name={} err={}", name, exc)
                continue
            if hasattr(fig, "data") and fig.data is not None:
                data_path = output_dir / f"{split}_{name}.csv"
                try:
                    fig.data.to_csv(data_path, index=False)
                    write_asset_meta(
                        data_path, generator="cli/commands/evaluate_command.py"
                    )
                except Exception as exc:
                    self.logger.warning(
                        "save plot data failed name={} err={}", name, exc
                    )


# ------------------------------------------------------------------
# MLflow run context wrapper
# ------------------------------------------------------------------


class _MlflowRunContext:
    """Wraps mlflow.start_run(), logs params on enter, returns run_id."""

    def __init__(self, ctx, meta: dict, checkpoint_path: Path, splits: list[str]):
        self._ctx = ctx
        self._meta = meta
        self._checkpoint_path = checkpoint_path
        self._splits = splits
        self._run_id: str | None = None

    def __enter__(self) -> str | None:
        import mlflow

        active = self._ctx.__enter__()
        self._run_id = active.info.run_id

        mlflow.log_param("eval_algorithm", self._meta.get("algorithm"))
        mlflow.log_param("eval_n_obs", self._meta.get("n_obs"))
        mlflow.log_param("eval_n_act", self._meta.get("n_act"))
        mlflow.log_param(
            "eval_actor_hidden_dims", str(self._meta.get("actor_hidden_dims"))
        )
        mlflow.log_param("eval_checkpoint", str(self._checkpoint_path))
        mlflow.log_param("eval_splits", ",".join(self._splits))

        return self._run_id

    def __exit__(self, *args):
        return self._ctx.__exit__(*args)


class _NoopContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args):
        pass


def _noop_context() -> _NoopContext:
    return _NoopContext()


# ------------------------------------------------------------------
# JSON serialization helper
# ------------------------------------------------------------------


def _check_feature_state_matches_checkpoint(
    refit_state: dict[str, Any] | None,
    checkpoint_path: Path | None,
    config: Any = None,
) -> None:
    """Refuse to score a policy on features normalized unlike in training.

    The standard split path refits the feature pipeline from the current
    feature file. Feature files are shared and edited over time, so the refit
    can differ from what the policy was trained on, and the policy would be
    scored on observations it never saw (#1844). The ``--input`` and
    ``--per-symbol`` paths restore the stored state instead.

    Args:
        refit_state: Scaler state of the pipeline fitted for this evaluation.
        checkpoint_path: Evaluated checkpoint; None (RANDOM) skips the check.
        config: Experiment config. With it, only the features the policy
            observes are compared (#1973); without, all of them.

    Raises:
        ValueError: If the checkpoint's ``feature_pipeline_state`` disagrees
            with the refitted one.
    """
    from trading_rl.data.loading import feature_pipeline_state_mismatches
    from trading_rl.trainers.checkpointing import (
        _read_checkpoint,
        policy_observed_columns,
    )

    if checkpoint_path is None:
        return
    meta = _read_checkpoint(Path(checkpoint_path))
    stored = meta.get("feature_pipeline_state")
    if not stored:
        # Older checkpoints carry no state, so there is nothing to compare.
        return
    observed = (
        policy_observed_columns(meta, getattr(config, "env", None))
        if config is not None
        else None
    )
    problems = feature_pipeline_state_mismatches(stored, refit_state, observed=observed)
    if problems:
        raise ValueError(
            f"Feature normalization of this evaluation differs from the state "
            f"stored in {checkpoint_path}; the policy would be scored on "
            "observations it was not trained on. Has the feature file changed "
            "since training? Differences:\n  - " + "\n  - ".join(problems)
        )


def _check_feature_definitions_match_checkpoint(
    config: Any, checkpoint_path: Path | None, logger: Any
) -> None:
    """Refuse to restore scaler state into features defined unlike in training.

    ``--input`` and ``--per-symbol`` copy the stored statistics into whatever
    the current feature file computes under the same name, so an edited
    formula or a dropped normalization was scored without warning (#1974).

    Args:
        config: Experiment config.
        checkpoint_path: Evaluated checkpoint; None (RANDOM) skips the check.
        logger: Logger instance.

    Raises:
        ValueError: If the current feature definitions differ from the ones the
            checkpoint was trained on.
    """
    if checkpoint_path is None:
        return
    from trading_rl.data.loading import feature_definition_mismatches
    from trading_rl.features import create_default_pipeline
    from trading_rl.trainers.checkpointing import (
        _read_checkpoint,
        policy_observed_columns,
    )

    meta = _read_checkpoint(Path(checkpoint_path))
    stored_definitions = meta.get("feature_definitions")
    if not stored_definitions:
        logger.warning(
            "checkpoint records no feature definitions, only the normalized "
            "feature set is checked path={}",
            checkpoint_path,
        )
    pipeline = resolve_feature_pipeline(config, logger) or create_default_pipeline()
    problems = feature_definition_mismatches(
        stored_definitions,
        meta.get("feature_pipeline_state"),
        pipeline,
        observed=policy_observed_columns(meta, getattr(config, "env", None)),
    )
    if problems:
        raise ValueError(
            f"Features of this evaluation are not the ones {checkpoint_path} was "
            "trained on; the stored normalization would be applied to other "
            "inputs. Has the feature file changed since training? "
            "Differences:\n  - " + "\n  - ".join(problems)
        )


# Where results go, not what is evaluated; the seed is its own identity key.
_CONFIG_HASH_EXCLUDED = frozenset({"logging", "tracking", "seed"})


def _evaluation_config_hash(config: Any) -> str:
    """Hash of the resolved config that decides what an evaluation measures.

    Covers every setting that can change the numbers (fees, reward, features,
    data paths, benchmarks), whether it came from the scenario files or from
    ``--config-override``. Logging and tracking paths are left out so the same
    evaluation written from another log_dir still matches.

    Args:
        config: Loaded experiment config (a dataclass or a plain namespace).

    Returns:
        Hex SHA-256 digest of the canonical JSON of the config.
    """
    import dataclasses
    import hashlib

    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        payload = dataclasses.asdict(config)
    else:
        payload = dict(vars(config))
    payload = {k: v for k, v in payload.items() if k not in _CONFIG_HASH_EXCLUDED}
    data = payload.get("data")
    if isinstance(data, dict):
        # Defaults to now minus one day, so it would differ on every launch
        # (as in #1839); data_path already names the evaluated data.
        payload["data"] = {k: v for k, v in data.items() if k != "download_since"}
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _input_symbol(data_path: Path) -> str:
    """Symbol of an ``--input`` file: its stem up to the first underscore."""
    return data_path.stem.split("_", 1)[0] or data_path.stem


def _plot_settings(config: Any) -> dict[str, Any]:
    """Plot thinning and allocation-MA settings from ``config.training``.

    Training-time evaluation reads these from the config; without them the
    evaluate command fell back to the evaluator defaults (no thinning, a
    500-step MA), so one split of one checkpoint was drawn differently
    depending on the command that produced it (#1927).
    """
    from trading_rl.evaluation import StrategyEvaluatorConfig

    training = getattr(config, "training", None)
    defaults = StrategyEvaluatorConfig()
    return {
        "max_plot_points": getattr(
            training, "max_plot_points", defaults.max_plot_points
        ),
        "show_allocation_ma": getattr(
            training, "show_allocation_ma", defaults.show_allocation_ma
        ),
        "allocation_ma_window": getattr(
            training, "allocation_ma_window", defaults.allocation_ma_window
        ),
    }


def _split_symbols(
    split: str,
    *,
    per_symbol_sym: str | None,
    data_path: Path | None,
    train_symbols: list[str],
    val_symbols: list[str],
) -> list[str]:
    """Symbols shown in a split's metrics table.

    An ``--input`` split is evaluated on the file, not on the config's
    validation data, so falling through to ``val_symbols`` attributed its
    metrics to another instrument (#1929).
    """
    if per_symbol_sym is not None:
        return [per_symbol_sym]
    if data_path is not None:
        return [_input_symbol(Path(data_path))]
    if str(split).startswith("train"):
        return train_symbols
    return val_symbols


def _same_checkpoint(recorded: str | None, checkpoint_path: Path | None) -> bool:
    """Whether a recorded checkpoint path names the file being evaluated.

    Auto-selection yields paths relative to the default log_dir, while an
    explicit ``--checkpoint`` is often absolute; comparing the strings as
    written refused to merge two spellings of one file (#1842).
    """
    if recorded is None or checkpoint_path is None:
        return recorded is None and checkpoint_path is None
    if recorded == str(checkpoint_path):
        return True
    try:
        return Path(recorded).resolve() == Path(checkpoint_path).resolve()
    except OSError:
        return False


def _merge_earlier_splits(
    out_json: Path,
    new_results: dict[str, Any],
    checkpoint_path: Path | None,
    trained_steps: int | None,
    identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add splits from an earlier results.json of the same checkpoint.

    ``identity`` (experiment name, seed, overrides, config hash) must match the recorded
    one too; a record written without it never matches a non-empty identity.
    The checkpoint's content hash must match as well: a later training run in
    the same log dir overwrites ``<exp>_checkpoint_step_N.pt`` with another
    policy at the same path and step count (#1880). A record without a hash
    never matches an existing checkpoint file.
    """
    record = out_json.parent / "evaluated_checkpoint.json"
    if not (out_json.exists() and record.exists()):
        return new_results
    try:
        earlier_ckpt = json.loads(record.read_text())
        same = (
            _same_checkpoint(earlier_ckpt.get("checkpoint"), checkpoint_path)
            and earlier_ckpt.get("trained_steps") == trained_steps
            and earlier_ckpt.get("checkpoint_sha256")
            == checkpoint_fingerprint(checkpoint_path)
            and all(earlier_ckpt.get(k) == v for k, v in (identity or {}).items())
        )
        if not same:
            return new_results
        earlier = json.loads(out_json.read_text())
    except (OSError, ValueError):
        return new_results
    if not isinstance(earlier, dict):
        return new_results
    # One level deeper than the split: `--only stats` on an evaluated split
    # must keep the metrics and benchmarks it did not re-run (#1294).
    merged = dict(earlier)
    for key, value in new_results.items():
        old = earlier.get(key)
        # Entries from different --input files share one key (input_<SYMBOL>);
        # merging them would mix one day's metrics with another's benchmarks
        # (#1528), so the newer file replaces the entry.
        different_file = (
            isinstance(old, dict)
            and isinstance(value, dict)
            and old.get("source_file") is not None
            and value.get("source_file") is not None
            and old["source_file"] != value["source_file"]
        )
        if isinstance(old, dict) and isinstance(value, dict) and not different_file:
            merged[key] = {**old, **value}
        else:
            merged[key] = value
    return merged


def _dump_json(obj: Any, fp: Any) -> None:
    """Write strict JSON: NaN/inf become null, as in the training results.json.

    ``json.dump`` emits bare ``NaN`` tokens that other parsers reject, and it
    never offers floats to ``default``. Round-trip first so objects converted
    by ``_json_default`` (MetricReport, numpy scalars) are sanitised as well.
    """
    plain = json.loads(json.dumps(obj, default=_json_default))
    json.dump(_sanitise_non_finite(plain), fp, indent=2, allow_nan=False)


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
