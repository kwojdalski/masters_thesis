#!/usr/bin/env python3
"""Run H1, H2, H3, H4, H5, or all hypothesis experiments.

Steps for each hypothesis
-------------------------
0. Guardrails   -- validate config for all scenarios (auto-skipped with --dev)
1. Train        -- fit the agent(s)
2. Evaluate     -- compute metrics, benchmarks, plots
3. Report       -- run the hypothesis-specific summary script
4. Export       -- write thesis snapshots for Quarto rendering

Examples
--------
    uv run thesis-experiments h1
    uv run thesis-experiments h2 --no-train
    uv run thesis-experiments h3 --parallel
    uv run thesis-experiments h4 --no-train
    uv run thesis-experiments h5
    uv run thesis-experiments all
    uv run thesis-experiments h2 --max-train-seconds 300
    uv run thesis-experiments h1 -o training.max_steps=50000
    uv run thesis-experiments h2 -o evaluation.eval_steps=500
    uv run thesis-experiments h1 --dev
    uv run thesis-experiments all --dev --dev-steps 500
"""

from __future__ import annotations

import concurrent.futures
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console
from rich.markup import escape

from cli.legacy import OVERRIDE, renamed
from logger.config import get_global_config as _get_global_logging_config
from trading_rl.config import EXPERIMENT_OUTPUT_DIR, scenario_experiment_name

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CLI = ["uv", "run", "python", str(_REPO_ROOT / "src" / "cli.py")]
# Plain-text subprocess captures (guardrails/train/eval .log files) vs.
# structured evaluate output (results.json, benchmark_tables/, plots) --
# these are separately configurable (RL_LOG_DIR vs EXPERIMENT_OUTPUT_DIR)
# even though both default to "logs".
_TEXT_LOG_DIR = _REPO_ROOT / Path(_get_global_logging_config().log_dir)
_EXPERIMENT_OUTPUT_DIR = _REPO_ROOT / EXPERIMENT_OUTPUT_DIR
_EXPERIMENT_SET_DIR = _REPO_ROOT / "src" / "configs" / "experiment_sets"

_con = Console()
_err = Console(stderr=True)

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

_H1_SCENARIOS = [
    "pooled/td3_hft_lob_state_space_pooled_streaming_selected_dsr",
    "pooled/ddpg_hft_lob_state_space_pooled_streaming_selected_dsr",
    "pooled/ppo_hft_lob_state_space_pooled_streaming_selected_dsr",
    "pooled/random_hft_lob_state_space_pooled_streaming_selected_dsr",
    "pooled/linear_hft_lob_state_space_pooled_streaming_selected_dsr",
]

# Transaction-cost sensitivity. The 0 bp arm is a config-identical clone of
# the H1 scenario, trained at the sweep budget (a separate run, not the H1
# checkpoint re-priced), and each fee arm differs from it by
# `env.trading_fees` alone.
#
# The previous ladder was built on `td3_hft_lob_state_space_pooled_streaming_selected`
# (log-return reward, `train_size: 50000`). That agent holds a near-constant
# position -- turnover 5.5e-04 against the H1 agent's 0.43 -- so a per-trade fee
# had nothing to act on and the ladder was inert at every fee level and every
# training budget. It also meant the sweep did not measure the cost sensitivity
# of the agent H1 actually reports. Both are fixed by sweeping the H1 agent.
_H2_SCENARIOS = [
    "pooled/td3_h2_fees_0_dsr",  # 0 bp; config-identical clone of the H1 scenario
    "pooled/td3_h2_fees_1e6_dsr",
    "pooled/td3_h2_fees_1e5_dsr",
    "pooled/td3_h2_fees_1e4_dsr",
]

# Feature specification: minimal / selected / full state representations. All
# three arms now share the H1 train.yaml and differ only in observation.yaml, so
# the feature set is the single varying factor. Previously the minimal arm also
# carried a smaller network ([64, 32] vs [128, 64]), confounding feature count
# with model capacity.
_H3_SCENARIOS = [
    "pooled/td3_h3_features_minimal",
    "pooled/td3_h3_features_selected",
    "pooled/td3_h3_features_full",
]

# Reward-function design. Both arms are the H1 configuration; only reward_type
# and its scaling differ. The previous pair also differed in train_size (50000
# vs null), actor_weight_decay and reward_scale, so no difference could be
# attributed to the reward.
_H4_SCENARIOS = [
    "pooled/td3_h4_reward_logreturn",
    "pooled/td3_h4_reward_dsr",
]

# Execution latency. Each arm is the H1 configuration differing only by
# `env.exec_latency_us`, which delays the fill by the number of rows spanning
# that many microseconds: the agent observes rows [0 .. N-k-1] and is filled at
# rows [k .. N-1].
#
# The ladder is specified in microseconds, not ticks, because inter-event
# spacing varies roughly six-fold across the six instruments (median gap
# 26 us on TSLA against 173 us on META); a fixed tick count would mean a
# different physical delay per symbol. FixedTimedLatency resolves the value
# against each episode's own timestamps at reset.
#
# FixedTimedLatency fills an order against the last event at or before its
# arrival time (`_us_to_ticks`, side="right" stepped back one row, median over
# probe start points). A delay shorter than the typical inter-event gap
# therefore resolves to k=0: nothing happened while the order was in flight.
# Measured on random 10,000-row windows of the real memmap data (#1390): 10 us
# is sub-gap and resolves to k=0 on 53 of 54 windows across the six symbols,
# so the 0 us and 10 us arms are near-duplicates, not a "smallest non-zero
# delay" control. 100 us also resolves to k=0 on many AMZN/AVGO/META/MSFT
# windows; 1 ms and 5 ms give single-digit k. Inter-event gaps are
# heavy-tailed, so the tick offset grows far more slowly than median-gap
# arithmetic suggests. The streaming env logs the resolved k per episode and
# warns when a non-zero exec_latency_us resolves to k=0. A guaranteed one-event
# delay is the H5e tick ladder's job (`env.exec_latency_ticks`).
#
# Latency requires the `tradingenv` streaming backend -- the gym_trading
# backends raise on non-zero latency params rather than silently ignoring them
# (envs/builder.py). Every H5 arm inherits `backend: tradingenv` from H1.
_H5_SCENARIOS = [
    "pooled/td3_h5_latency_0_dsr",  # 0 us; byte-identical to the H1 scenario
    "pooled/td3_h5_latency_10us_dsr",  # sub-gap: usually resolves to k=0
    "pooled/td3_h5_latency_100us_dsr",
    "pooled/td3_h5_latency_1ms_dsr",
    "pooled/td3_h5_latency_5ms_dsr",
]

# Execution latency expressed directly in order-book events. Each arm differs
# from the H1 configuration only by `env.exec_latency_ticks`, which offsets the
# fill by exactly that many rows with no timestamp resolution involved.
#
# This complements _H5_SCENARIOS rather than replacing it. The two ladders
# answer different questions and neither substitutes for the other. Events are
# a mechanically exact unit -- k is k on every instrument -- and isolate how
# many book updates of staleness the signal survives. They are not a physical
# unit: one event is roughly 24 us on TSLA against 173 us on META, so an event
# ladder applies a different wall-clock delay per symbol and cannot on its own
# support a claim about latency budgets. Microseconds are the physical unit and
# carry that claim; events isolate the mechanism.
_H5_EVENT_SCENARIOS = [
    # The report compares every arm with this 0-event baseline. Without it the
    # row came from whatever an earlier h5 run left in the output root, trained
    # under other overrides or step budgets. It is a copy of the h5 0 us
    # scenario with its own name, so h5e and h5 do not share (and overwrite)
    # one output directory (#1335).
    "pooled/td3_h5_events_k0_dsr",
    "pooled/td3_h5_events_k1_dsr",
    "pooled/td3_h5_events_k2_dsr",
    "pooled/td3_h5_events_k4_dsr",
    "pooled/td3_h5_events_k8_dsr",
]

_SCENARIOS: dict[str, list[str]] = {
    "h1": _H1_SCENARIOS,
    "h2": _H2_SCENARIOS,
    "h3": _H3_SCENARIOS,
    "h4": _H4_SCENARIOS,
    "h5": _H5_SCENARIOS,
    "h5e": _H5_EVENT_SCENARIOS,
}

_EVAL_ONLY: dict[str, list[str]] = {
    # "stats" runs the t_test / sharpe_bootstrap / sortino_bootstrap /
    # mann_whitney declared in each h1 scenario's evaluate.yaml; without it the
    # exported statistical_tests.json is only the benchmark comparison table
    # (experiment-audit 2026-08-31 finding #9).
    "h1": ["metrics", "benchmarks", "plots", "stats"],
    # h2-h4 render no figures: every table in 06-02 reads metrics via
    # load_scenario_metrics, and the only show_plot calls in the thesis are the
    # three h1 figures in 06-03. Generating plots here wrote ~1.4 GB of per-step
    # plot CSV per scenario that nothing read. The per-step rollout is still
    # retained (--save-rollout in _evaluate_all), so any figure can be rebuilt
    # offline without re-running the policy.
    "h2": ["metrics"],
    "h3": ["metrics"],
    "h4": ["metrics"],
    "h5": ["metrics"],
    "h5e": ["metrics"],
}

# Values are argv tails for scripts/<name>; _run_report splices in the
# --results-root flag. The two sensitivity axes share one generic script with a
# per-axis --config.
_REPORT_SCRIPTS: dict[str, list[str]] = {
    "h1": ["h1_performance_report.py"],
    "h2": ["sensitivity_report.py", "--config", "src/configs/h2_transaction_cost.yaml"],
    "h3": ["h3_feature_sensitivity_report.py"],
    "h4": ["sensitivity_report.py", "--config", "src/configs/h4_reward_design.yaml"],
    "h5": [
        "sensitivity_report.py",
        "--config",
        "src/configs/h5_execution_latency.yaml",
    ],
    "h5e": [
        "sensitivity_report.py",
        "--config",
        "src/configs/h5_event_offset.yaml",
    ],
}


@dataclass(frozen=True)
class ExperimentSet:
    """A named collection of scenarios and shared pipeline settings."""

    name: str
    output_root: Path
    export_to_thesis: bool
    hypotheses: dict[str, object]
    overrides: list[str]


def _load_experiment_set(name: str) -> ExperimentSet:
    if not name or Path(name).name != name:
        raise typer.BadParameter(f"Invalid experiment set name: {name!r}")
    path = _EXPERIMENT_SET_DIR / f"{name}.yaml"
    if not path.is_file():
        available = ", ".join(
            sorted(p.stem for p in _EXPERIMENT_SET_DIR.glob("*.yaml"))
        )
        raise typer.BadParameter(
            f"Unknown experiment set {name!r}. Available sets: {available or 'none'}"
        )
    with path.open() as fh:
        raw = yaml.safe_load(fh) or {}
    hypotheses = raw.get("hypotheses")
    if not isinstance(hypotheses, dict):
        raise typer.BadParameter(f"Experiment set {name!r} has no hypotheses mapping")
    overrides = raw.get("overrides", [])
    if not isinstance(overrides, list) or not all(
        isinstance(v, str) for v in overrides
    ):
        raise typer.BadParameter(f"Experiment set {name!r} overrides must be strings")
    output_root = Path(raw.get("output_root", EXPERIMENT_OUTPUT_DIR))
    if not output_root.is_absolute():
        output_root = _REPO_ROOT / output_root
    return ExperimentSet(
        name=name,
        output_root=output_root,
        export_to_thesis=bool(raw.get("export_to_thesis", True)),
        hypotheses=hypotheses,
        overrides=overrides,
    )


# ---------------------------------------------------------------------------
# Shared run args
# ---------------------------------------------------------------------------


@dataclass
class RunArgs:
    skip_train: bool = False
    skip_eval: bool = False
    parallel: bool = False
    verbose: bool = False
    skip_guardrails: bool = False
    overrides: list[str] = field(default_factory=list)
    dev: bool = False
    dev_steps: int = 2000
    max_train_seconds: int | None = None
    # Concurrent scenario subprocesses under --parallel. Each one independently
    # loads its own copy of the val split for the periodic-eval env (~666 MB as
    # a DataFrame for the pooled data) on top of its replay buffer and torch
    # runtime, so running all of them at once (4 for H2) exhausts memory (#517).
    max_parallel: int = 2
    # When this invocation started training; None if it did not train.
    trained_since: float | None = None
    experiment_set: ExperimentSet = field(
        default_factory=lambda: _load_experiment_set("full")
    )


def _apply_experiment_set(args: RunArgs, set_name: str) -> RunArgs:
    experiment_set = _load_experiment_set(set_name)
    if args.dev:
        # Dev runs use a tiny training budget; writing them under the canonical
        # root would let thesis-export and the reports publish smoke numbers (#1526).
        experiment_set = replace(
            experiment_set,
            output_root=experiment_set.output_root.parent
            / "dev"
            / experiment_set.output_root.name,
        )
    args.experiment_set = experiment_set
    # Set defaults come first so explicit CLI overrides remain authoritative.
    args.overrides = [*experiment_set.overrides, *args.overrides]
    # Each arm trains and evaluates in output_root/<scenario>; a log_dir
    # override would send every arm into one directory and only fail after
    # all of them have trained (#1866).
    for override in args.overrides:
        if override.split("=", 1)[0].strip().lstrip("+") == "logging.log_dir":
            raise typer.BadParameter(
                f"{override!r}: thesis-experiments sets logging.log_dir per "
                "scenario; relocate output with the experiment set's output_root "
                "(--set) instead"
            )
    if args.dev:
        # The output directory alone does not hide a dev run: training and
        # evaluate still log to the canonical MLflow store under the canonical
        # experiment name, where the rollout-plots export picks the newest run
        # (#1867). Appended last so it wins over any set or CLI value.
        dev_store = (experiment_set.output_root / "mlflow.db").as_posix()
        args.overrides.append(f"tracking.tracking_uri=sqlite:///{dev_store}")
    _con.print(
        f"[dim]experiment set:[/dim] [cyan]{experiment_set.name}[/cyan]  "
        f"[dim]output:[/dim] {escape(str(experiment_set.output_root))}"
    )
    return args


# ---------------------------------------------------------------------------
# Low-level subprocess helpers
# ---------------------------------------------------------------------------


def _scenario_name(scenario: str) -> str:
    """Directory name of a scenario, whatever spelling the set uses.

    ``pooled/foo``, ``pooled/foo/`` and ``pooled/foo/train.yaml`` all name
    ``foo``. A plain ``split("/")[-1]`` gave ``""`` or ``"train.yaml"`` for the
    last two, so every arm shared one output directory and log file (#1865).
    """
    path = Path(scenario.rstrip("/"))
    if path.suffix in (".yaml", ".yml"):
        path = path.parent
    return path.name


def _log_file(scenario: str, suffix: str, args: RunArgs | None = None) -> Path:
    root = args.experiment_set.output_root if args else _TEXT_LOG_DIR
    return root / f"{_scenario_name(scenario)}_{suffix}.log"


def _override_flags(overrides: list[str]) -> list[str]:
    flags: list[str] = []
    for kv in overrides:
        flags += ["--config-override", kv]
    return flags


def _watch_hint(label: str, log_files: list[Path]) -> None:
    paths = " ".join(str(f) for f in log_files)
    _con.print()
    if shutil.which("multitail"):
        _con.print(f"[dim]Monitor {label} logs:[/dim]")
        _con.print(f"  [cyan]multitail -s {len(log_files)} {escape(paths)}[/cyan]")
    else:
        _con.print(
            f"[dim]Monitor {label} logs (install multitail for split-pane view):[/dim]"
        )
        _con.print(f"  [cyan]tail -f {escape(paths)}[/cyan]")
    _con.print()


def _run_tee(cmd: list[str], log_file: Path) -> None:
    """Run command streaming output to both terminal and log file.

    On Ctrl-C the SIGINT also reaches the child (shared process group), but we
    still terminate and reap it here: without this, KeyboardInterrupt aborts the
    read loop before ``proc.wait()``, leaving an unreaped subprocess and an
    unclosed pipe that surface as ResourceWarnings during interpreter shutdown.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    _con.print(f"  [dim]-> {escape(str(log_file))}[/dim]")
    env = os.environ.copy()
    env["FORCE_COLOR"] = "1"  # Rich detects pipe and disables colors without this
    with log_file.open("w") as fh:
        proc = subprocess.Popen(  # noqa: S603 — cmd built internally from _CLI + scenario names, not external input
            cmd,
            cwd=_REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                text = raw.decode(errors="replace")
                sys.stdout.write(text)
                sys.stdout.flush()
                fh.write(text)
            proc.wait()
        except BaseException:
            # Ctrl-C or a mid-stream error: stop the child and reap it so no
            # orphan process or unclosed pipe outlives this call.
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        finally:
            proc.stdout.close()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _run_capture(cmd: list[str], log_file: Path) -> None:
    """Run command capturing all output to log file (for parallel threads)."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    with log_file.open("w") as fh:
        subprocess.run(cmd, cwd=_REPO_ROOT, stdout=fh, stderr=fh, env=env, check=True)  # noqa: S603 — cmd built internally from _CLI + scenario names, not external input


def _run_simple(cmd: list[str]) -> None:
    _con.print(f"[dim]$ {escape(' '.join(cmd))}[/dim]")
    subprocess.run(cmd, cwd=_REPO_ROOT, check=True)  # noqa: S603 — cmd built internally from _CLI + scenario names, not external input


def _run_parallel_jobs(
    label: str, jobs: list[tuple[list[str], Path]], max_workers: int = 2
) -> None:
    for _, log in jobs:
        _con.print(
            f"  [cyan]{escape(_scenario_name(str(log.stem)))}[/cyan]  [dim]->[/dim]  [dim]{escape(str(log))}[/dim]  [dim](background)[/dim]"
        )

    n_workers = max(1, min(max_workers, len(jobs)))
    if n_workers < len(jobs):
        _con.print(
            f"[dim]running {len(jobs)} {label} job(s) {n_workers} at a time "
            f"(--max-parallel={max_workers})[/dim]"
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_run_capture, cmd, log): log for cmd, log in jobs}
        _watch_hint(label, [log for _, log in jobs])
        _con.print(f"Waiting for [bold]{len(futures)}[/bold] {label} job(s)...")
        failed: list[Path] = []
        try:
            for future in concurrent.futures.as_completed(futures):
                log = futures[future]
                try:
                    future.result()
                    _con.print(f"  [green]done:[/green] {log.name}")
                except subprocess.CalledProcessError as exc:
                    _con.print(
                        f"  [red]FAILED[/red] (rc={exc.returncode}): {escape(str(log))}"
                    )
                    failed.append(log)
        except BaseException:
            # Ctrl-C: the with-block's shutdown(wait=True) would otherwise start
            # every queued job, which never saw the SIGINT, and wait hours for
            # them (#1868). Running children got the SIGINT themselves.
            executor.shutdown(wait=False, cancel_futures=True)
            raise

    if failed:
        _err.print(
            f"\n[red]{len(failed)} {label} job(s) failed:[/red] "
            f"{escape(', '.join(f.name for f in failed))}"
        )
        raise typer.Exit(
            code=1,
        )


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------


def _cli(args: RunArgs) -> list[str]:
    """Base CLI command. --verbose is global, so it precedes the subcommand."""
    return [*_CLI, "--verbose"] if args.verbose else list(_CLI)


def _check_guardrails(scenarios: list[str], args: RunArgs) -> None:
    _con.print(
        f"\n[bold]Pre-flight:[/bold] checking guardrails for [cyan]{len(scenarios)}[/cyan] scenario(s)"
    )
    passed: list[str] = []
    failed: list[str] = []

    for scenario in scenarios:
        log = _log_file(scenario, "guardrails", args)
        log.parent.mkdir(parents=True, exist_ok=True)
        _con.print(f"  Checking [cyan]{escape(scenario)}[/cyan]...")
        cmd = [
            *_cli(args),
            "guardrail",
            "check",
            scenario,
            # Check the config that will be trained, not the bare scenario.
            *_override_flags(list(args.overrides)),
        ]
        with log.open("w") as fh:
            result = subprocess.run(  # noqa: S603 — cmd built internally from _CLI + scenario names, not external input
                cmd, cwd=_REPO_ROOT, stdout=fh, stderr=fh, check=False
            )
        if result.returncode == 0:
            _con.print(f"    [green][PASS][/green] {escape(scenario)}")
            passed.append(scenario)
        else:
            _con.print(
                f"    [red][FAIL][/red] {escape(scenario)}  [dim](see {escape(str(log))})[/dim]"
            )
            failed.append(scenario)

    _con.print(
        f"\nGuardrails summary:  "
        f"passed=[green]{len(passed)}[/green]  "
        f"failed=[{'red' if failed else 'green'}]{len(failed)}[/{'red' if failed else 'green'}]"
    )

    if failed:
        _con.print("\n[red]Failed scenarios:[/red]")
        for s in failed:
            _con.print(
                f"  [dim]-[/dim] {escape(s)}  [dim](logs: {escape(str(_log_file(s, 'guardrails', args)))})[/dim]"
            )
        _err.print(
            "\n[red]Fix the guardrail issues or run with --no-guardrails to proceed anyway.[/red]"
        )
        raise typer.Exit(code=1)

    _con.print("[green]All scenarios passed guardrails.[/green]\n")


def _last_int_override(overrides: list[str], key: str) -> int | None:
    """Value of the last ``key=<int>`` in *overrides*, or None if absent."""
    for item in reversed(overrides):
        name, sep, value = item.partition("=")
        if sep and name.strip().lstrip("+") == key:
            try:
                return int(value.strip())
            except ValueError:
                return None
    return None


def _dev_overrides(dev_steps: int, overrides: list[str] | None = None) -> list[str]:
    """Overrides for a ``--dev`` run.

    ``init_rand_steps`` is capped alongside ``max_steps`` because off-policy
    trainers only optimize after the random warmup; with the shipped 5000 a
    2000-step dev run would never reach the update path.

    ``--dev`` caps the budget rather than setting it: these are appended after
    *overrides* (experiment-set defaults plus explicit CLI values), so a smaller
    ``training.max_steps`` there is kept and an explicit
    ``training.init_rand_steps`` is not replaced by the derived warmup (#1680).
    Scenario YAML values are not inspected; they are far above any dev budget.
    """
    overrides = overrides or []
    configured = _last_int_override(overrides, "training.max_steps")
    max_steps = dev_steps if configured is None else min(configured, dev_steps)
    result = [f"training.max_steps={max_steps}"]
    if _last_int_override(overrides, "training.init_rand_steps") is None:
        result.append(f"training.init_rand_steps={max(1, max_steps // 10)}")
    return result


def _train_all(
    scenarios: list[str], args: RunArgs, extra_overrides: list[str] | None = None
) -> None:
    overrides = list(args.overrides) + (extra_overrides or [])

    def _cmd(scenario: str) -> list[str]:
        scenario_overrides = [
            f"logging.log_dir={args.experiment_set.output_root / _scenario_name(scenario)}",
            *overrides,
        ]
        return [
            *_cli(args),
            "train",
            scenario,
            *_override_flags(scenario_overrides),
        ]

    if args.parallel:
        _run_parallel_jobs(
            "training",
            [(_cmd(s), _log_file(s, "train", args)) for s in scenarios],
            max_workers=args.max_parallel,
        )
    else:
        for scenario in scenarios:
            log = _log_file(scenario, "train", args)
            _con.print(f"Training [cyan]{escape(scenario)}[/cyan]")
            _run_tee(_cmd(scenario), log)
            _con.print("  [green]done.[/green]")


def _checkpoint_flags(output_dir: Path, args: RunArgs) -> list[str]:
    """Name the checkpoint this invocation just trained.

    The directory is reused between runs and ``evaluate`` picks the most-trained
    file in it, which after a shorter run is an older policy.
    """
    if args.trained_since is None:
        return []
    fresh = [
        path
        for path in output_dir.rglob("*_checkpoint*.pt")
        if path.stat().st_mtime >= args.trained_since
    ]
    if not fresh:
        raise typer.BadParameter(f"Training left no checkpoint in {output_dir}")
    newest = max(fresh, key=lambda path: path.stat().st_mtime)
    return ["--checkpoint", str(newest)]


def _evaluate_all(scenarios: list[str], eval_only: list[str], args: RunArgs) -> None:
    overrides = list(args.overrides)

    def _cmd(scenario: str) -> list[str]:
        output_dir = str(args.experiment_set.output_root / _scenario_name(scenario))
        scenario_overrides = [f"logging.log_dir={output_dir}", *overrides]
        return [
            *_cli(args),
            "evaluate",
            scenario,
            "--output",
            output_dir,
            *_checkpoint_flags(Path(output_dir), args),
            # Every pooled scenario sets data.val_data_paths, and without this
            # flag `evaluate` skips val/test entirely and reports the TRAIN
            # split instead -- silently turning in-sample numbers into the
            # thesis's out-of-sample results.
            "--per-symbol",
            # The complete per-step trace (action, simple_return,
            # cumulative_log_return) per split, ~10 MB. Every metric in the
            # results tables can be recomputed from it offline via
            # build_metric_report, so a metrics bug no longer costs a re-run of
            # the policy -- which is hours per scenario at pooled sizes.
            "--save-rollout",
            *[flag for only in eval_only for flag in ("--only", only)],
            *_override_flags(scenario_overrides),
        ]

    if args.parallel:
        _run_parallel_jobs(
            "evaluation",
            [(_cmd(s), _log_file(s, "eval", args)) for s in scenarios],
            max_workers=args.max_parallel,
        )
    else:
        for scenario in scenarios:
            log = _log_file(scenario, "eval", args)
            output_dir = args.experiment_set.output_root / _scenario_name(scenario)
            _con.print(
                f"Evaluating [cyan]{escape(scenario)}[/cyan]  [dim]->[/dim]  [dim]{escape(str(output_dir))}[/dim]"
            )
            _run_tee(_cmd(scenario), log)
            _con.print("  [green]done.[/green]")


def _run_report(hypothesis: str, args: RunArgs) -> None:
    script_args = _REPORT_SCRIPTS[hypothesis]
    script = _REPO_ROOT / "scripts" / script_args[0]
    _con.print(f"\n[bold cyan]=== {hypothesis.upper()}: Report ===[/bold cyan]")
    _run_simple(
        [
            "uv",
            "run",
            "python",
            str(script),
            *script_args[1:],
            "--results-root",
            str(args.experiment_set.output_root),
        ]
    )


def _export_all(scenarios: list[str], args: RunArgs) -> None:
    """Publish this run's results: read from the set's output root, not the default.

    Given only the scenario, the export script read output/experiments/<name>,
    which for a set with its own output_root holds an earlier run's results.
    """
    if args.dev:
        _con.print("[yellow][dev][/yellow] export to thesis skipped for a dev run")
        return
    export_script = str(_REPO_ROOT / "scripts" / "export_eval_to_thesis.py")
    for scenario in scenarios:
        _con.print(f"  Exporting [cyan]{escape(scenario)}[/cyan] ...")
        _run_simple(
            [
                "uv",
                "run",
                "python",
                export_script,
                # The scenario supplies hyperparams.json; without it the macros
                # kept reading the previous export's file.
                scenario,
                "--input",
                str(args.experiment_set.output_root / _scenario_name(scenario)),
                "--experiment-name",
                # A trailing slash or train.yaml must not leak into the
                # snapshot name (#1865).
                scenario_experiment_name(scenario),
            ]
        )
    _con.print("[green]Thesis snapshots updated.[/green]")


# ---------------------------------------------------------------------------
# Hypothesis runner
# ---------------------------------------------------------------------------


def run_hypothesis(hypothesis: str, args: RunArgs) -> None:
    configured = args.experiment_set.hypotheses.get(hypothesis, _SCENARIOS[hypothesis])
    if not isinstance(configured, list) or not all(
        isinstance(value, str) for value in configured
    ):
        raise typer.BadParameter(
            f"Experiment set {args.experiment_set.name!r} must define "
            f"{hypothesis} as a list of scenarios"
        )
    scenarios = configured
    # Each arm trains and evaluates in output_root/<name>; two scenarios with
    # the same name would share a directory and evaluate each other's
    # checkpoint (#1865).
    names = [_scenario_name(scenario) for scenario in scenarios]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates or "" in names:
        raise typer.BadParameter(
            f"Experiment set {args.experiment_set.name!r} lists {hypothesis} "
            f"scenarios that do not map to unique directory names: "
            f"{', '.join(repr(name) for name in duplicates or [''])}"
        )
    eval_only = _EVAL_ONLY[hypothesis]
    skip_guardrails = args.skip_guardrails or args.dev

    args.experiment_set.output_root.mkdir(parents=True, exist_ok=True)

    if args.dev:
        _con.print(
            f"[yellow][dev][/yellow] guardrails skipped, "
            f"training capped at [bold]{args.dev_steps}[/bold] steps per scenario"
        )

    # Step 0 — Guardrails
    if not skip_guardrails:
        _check_guardrails(scenarios, args)

    # Step 1 — Train
    if not args.skip_train:
        _con.print(f"\n[bold cyan]=== {hypothesis.upper()}: Training ===[/bold cyan]")
        extra: list[str] = []
        if args.max_train_seconds:
            extra.append(f"training.max_train_seconds={args.max_train_seconds}")
        if args.dev:
            extra.extend(_dev_overrides(args.dev_steps, args.overrides))
        if skip_guardrails:
            extra.append("training.skip_guardrails=true")
        else:
            # The pre-flight check above already showed any warnings. Without
            # this, each training subprocess re-prompts on stdin, which hangs
            # under --parallel (prompt lands in the log file) (#1525).
            extra.append("training.skip_guardrail_prompts=true")
        args.trained_since = time.time()
        _train_all(scenarios, args, extra_overrides=extra)
        _con.print()

    # Steps 2–4 — Evaluate, Report, Export
    if not args.skip_eval:
        _con.print(f"\n[bold cyan]=== {hypothesis.upper()}: Evaluating ===[/bold cyan]")
        _evaluate_all(scenarios, eval_only, args)

        _run_report(hypothesis, args)

        if args.experiment_set.export_to_thesis:
            _con.print(
                f"\n[bold cyan]=== {hypothesis.upper()}: Export to thesis ===[/bold cyan]"
            )
            _export_all(scenarios, args)
    else:
        _con.print(
            f"[dim]=== {hypothesis.upper()}: skipping evaluate, report, and export (--no-evaluate) ===[/dim]"
        )


# ---------------------------------------------------------------------------
# Typer app
# ---------------------------------------------------------------------------

app = typer.Typer(
    help="Run H1, H2, H3, H4, or all hypothesis experiments.",
    rich_markup_mode="rich",
    no_args_is_help=True,
)

# Reusable option type aliases
_SkipTrain = Annotated[
    bool, typer.Option("--no-train", help="Do not train; use existing checkpoints.")
]
_SkipEval = Annotated[
    bool, typer.Option("--no-evaluate", help="Do not evaluate, report or export.")
]
_Parallel = Annotated[
    bool, typer.Option("--parallel", help="Run scenarios concurrently.")
]
_MaxParallel = Annotated[
    int,
    typer.Option(
        "--max-parallel",
        min=1,
        metavar="N",
        help="Max concurrent scenarios under [bold]--parallel[/bold] (default: 2). "
        "Each holds its own copy of the val split, so raise with care.",
    ),
]
_Verbose = Annotated[
    bool, typer.Option("--verbose", "-v", help="Enable debug logging in subcommands.")
]
_SkipGuardrails = Annotated[
    bool,
    typer.Option("--no-guardrails", help="Do not run the pre-flight guardrail check."),
]
_Overrides = Annotated[
    list[str] | None,
    typer.Option(
        "--config-override",
        help="OmegaConf dotlist override forwarded to both train and evaluate. Repeatable.",
    ),
]
_Dev = Annotated[
    bool,
    typer.Option(
        "--dev",
        help="Dev mode: skip guardrails and cap training at [bold]--dev-steps[/bold] steps.",
    ),
]
_DevSteps = Annotated[
    int,
    typer.Option(
        "--dev-steps",
        help="Training steps per scenario in [bold]--dev[/bold] mode (default: 2000).",
    ),
]
_MaxTrainSeconds = Annotated[
    int | None,
    typer.Option(
        "--train-timeout",
        metavar="SECONDS",
        help="Cap training wall-clock time per scenario (forwarded as training.max_train_seconds=N).",
    ),
]
_SetName = Annotated[
    str,
    typer.Option(
        "--set",
        metavar="NAME",
        help="Named experiment set from src/configs/experiment_sets (default: full).",
    ),
]
# Names used before the options followed one convention; see cli.legacy.
_Renamed = renamed(
    OVERRIDE,
    {
        "--skip-train": "--no-train",
        "--skip-eval": "--no-evaluate",
        "--skip-guardrails": "--no-guardrails",
        "--max-train-seconds": "--train-timeout",
        "--debug": ("--set", "debug"),
    },
)


@app.command(cls=_Renamed)
def h1(
    skip_train: _SkipTrain = False,
    skip_eval: _SkipEval = False,
    parallel: _Parallel = False,
    max_parallel: _MaxParallel = 2,
    verbose: _Verbose = False,
    skip_guardrails: _SkipGuardrails = False,
    overrides: _Overrides = None,
    dev: _Dev = False,
    dev_steps: _DevSteps = 2000,
    set_name: _SetName = "full",
    max_train_seconds: _MaxTrainSeconds = None,
) -> None:
    """Test whether continuous-control agents beat a random-policy baseline.

    Trains and evaluates TD3, DDPG, PPO, and Random with the selected LOB state
    space and differential-Sharpe reward, then generates the H1 performance
    comparison. The learners are not expected to separate from each other; the
    comparison tests the learned-versus-unlearned boundary.
    """
    run_hypothesis(
        "h1",
        _apply_experiment_set(
            RunArgs(
                skip_train=skip_train,
                skip_eval=skip_eval,
                parallel=parallel,
                max_parallel=max_parallel,
                verbose=verbose,
                skip_guardrails=skip_guardrails,
                overrides=overrides or [],
                dev=dev,
                dev_steps=dev_steps,
                max_train_seconds=max_train_seconds,
            ),
            set_name,
        ),
    )


@app.command(cls=_Renamed)
def h2(
    skip_train: _SkipTrain = False,
    skip_eval: _SkipEval = False,
    parallel: _Parallel = False,
    max_parallel: _MaxParallel = 2,
    verbose: _Verbose = False,
    skip_guardrails: _SkipGuardrails = False,
    overrides: _Overrides = None,
    dev: _Dev = False,
    dev_steps: _DevSteps = 2000,
    set_name: _SetName = "full",
    max_train_seconds: _MaxTrainSeconds = None,
) -> None:
    """Test how the transaction-cost assumption affects TD3 performance.

    Sweeps proportional fee levels from 0 bp to 1 bp on the shared baseline,
    holding the algorithm, feature set, and reward fixed, then reports where
    the learned edge changes sign.
    """
    run_hypothesis(
        "h2",
        _apply_experiment_set(
            RunArgs(
                skip_train=skip_train,
                skip_eval=skip_eval,
                parallel=parallel,
                max_parallel=max_parallel,
                verbose=verbose,
                skip_guardrails=skip_guardrails,
                overrides=overrides or [],
                dev=dev,
                dev_steps=dev_steps,
                max_train_seconds=max_train_seconds,
            ),
            set_name,
        ),
    )


@app.command(cls=_Renamed)
def h3(
    skip_train: _SkipTrain = False,
    skip_eval: _SkipEval = False,
    parallel: _Parallel = False,
    max_parallel: _MaxParallel = 2,
    verbose: _Verbose = False,
    skip_guardrails: _SkipGuardrails = False,
    overrides: _Overrides = None,
    dev: _Dev = False,
    dev_steps: _DevSteps = 2000,
    set_name: _SetName = "full",
    max_train_seconds: _MaxTrainSeconds = None,
) -> None:
    """Test how the observation feature set affects TD3 performance.

    Compares minimal, selected, and full feature specifications while holding
    the learning algorithm, reward, and transaction cost fixed.
    """
    run_hypothesis(
        "h3",
        _apply_experiment_set(
            RunArgs(
                skip_train=skip_train,
                skip_eval=skip_eval,
                parallel=parallel,
                max_parallel=max_parallel,
                verbose=verbose,
                skip_guardrails=skip_guardrails,
                overrides=overrides or [],
                dev=dev,
                dev_steps=dev_steps,
                max_train_seconds=max_train_seconds,
            ),
            set_name,
        ),
    )


@app.command(cls=_Renamed)
def h4(
    skip_train: _SkipTrain = False,
    skip_eval: _SkipEval = False,
    parallel: _Parallel = False,
    max_parallel: _MaxParallel = 2,
    verbose: _Verbose = False,
    skip_guardrails: _SkipGuardrails = False,
    overrides: _Overrides = None,
    dev: _Dev = False,
    dev_steps: _DevSteps = 2000,
    set_name: _SetName = "full",
    max_train_seconds: _MaxTrainSeconds = None,
) -> None:
    """Test how the reward function changes the learned policy.

    Compares the log-return baseline against the Differential Sharpe Ratio
    reward on an otherwise identical configuration, then reports the effect on
    performance and policy behaviour.
    """
    run_hypothesis(
        "h4",
        _apply_experiment_set(
            RunArgs(
                skip_train=skip_train,
                skip_eval=skip_eval,
                parallel=parallel,
                max_parallel=max_parallel,
                verbose=verbose,
                skip_guardrails=skip_guardrails,
                overrides=overrides or [],
                dev=dev,
                dev_steps=dev_steps,
                max_train_seconds=max_train_seconds,
            ),
            set_name,
        ),
    )


@app.command(cls=_Renamed)
def h5(
    skip_train: _SkipTrain = False,
    skip_eval: _SkipEval = False,
    parallel: _Parallel = False,
    max_parallel: _MaxParallel = 2,
    verbose: _Verbose = False,
    skip_guardrails: _SkipGuardrails = False,
    overrides: _Overrides = None,
    dev: _Dev = False,
    dev_steps: _DevSteps = 2000,
    set_name: _SetName = "full",
    max_train_seconds: _MaxTrainSeconds = None,
) -> None:
    """Test how execution latency affects TD3 performance.

    Sweeps the delay between observing the order book and reaching the market
    from 0 to 5 ms on an otherwise identical configuration, then reports the
    effect on performance and policy behaviour.
    """
    run_hypothesis(
        "h5",
        _apply_experiment_set(
            RunArgs(
                skip_train=skip_train,
                skip_eval=skip_eval,
                parallel=parallel,
                max_parallel=max_parallel,
                verbose=verbose,
                skip_guardrails=skip_guardrails,
                overrides=overrides or [],
                dev=dev,
                dev_steps=dev_steps,
                max_train_seconds=max_train_seconds,
            ),
            set_name,
        ),
    )


@app.command(cls=_Renamed)
def h5e(
    skip_train: _SkipTrain = False,
    skip_eval: _SkipEval = False,
    parallel: _Parallel = False,
    max_parallel: _MaxParallel = 2,
    verbose: _Verbose = False,
    skip_guardrails: _SkipGuardrails = False,
    overrides: _Overrides = None,
    dev: _Dev = False,
    dev_steps: _DevSteps = 2000,
    set_name: _SetName = "full",
    max_train_seconds: _MaxTrainSeconds = None,
) -> None:
    """Test how staleness measured in order-book events affects TD3.

    Offsets the fill by a fixed number of events rather than a wall-clock
    delay, so the offset is identical on every instrument. Complements the
    microsecond ladder in `h5`, which carries the physical-latency claim.
    """
    run_hypothesis(
        "h5e",
        _apply_experiment_set(
            RunArgs(
                skip_train=skip_train,
                skip_eval=skip_eval,
                parallel=parallel,
                max_parallel=max_parallel,
                verbose=verbose,
                skip_guardrails=skip_guardrails,
                overrides=overrides or [],
                dev=dev,
                dev_steps=dev_steps,
                max_train_seconds=max_train_seconds,
            ),
            set_name,
        ),
    )


@app.command(name="all", cls=_Renamed)
def run_all(
    skip_train: _SkipTrain = False,
    skip_eval: _SkipEval = False,
    parallel: _Parallel = False,
    max_parallel: _MaxParallel = 2,
    verbose: _Verbose = False,
    skip_guardrails: _SkipGuardrails = False,
    overrides: _Overrides = None,
    dev: _Dev = False,
    dev_steps: _DevSteps = 2000,
    set_name: _SetName = "full",
    max_train_seconds: _MaxTrainSeconds = None,
) -> None:
    """Run [bold]H1[/bold] through [bold]H5[/bold] in sequence."""
    args = _apply_experiment_set(
        RunArgs(
            skip_train=skip_train,
            skip_eval=skip_eval,
            parallel=parallel,
            max_parallel=max_parallel,
            verbose=verbose,
            skip_guardrails=skip_guardrails,
            overrides=overrides or [],
            dev=dev,
            dev_steps=dev_steps,
            max_train_seconds=max_train_seconds,
        ),
        set_name,
    )
    for hyp in ("h1", "h2", "h3", "h4", "h5"):
        run_hypothesis(hyp, args)
    _con.print("\n[bold green]All done.[/bold green]")


if __name__ == "__main__":
    app()
