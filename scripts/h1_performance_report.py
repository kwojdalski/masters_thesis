"""H1 performance vs benchmarks report.

For each trained agent, shows test-split metrics alongside each benchmark's
metrics and the agent-vs-benchmark relative metrics (alpha, information ratio).

H1: A TD3-based agent using order-book-derived HFT features can achieve
stronger out-of-sample risk-adjusted performance than selected benchmark
strategies under the assumptions of the simulated environment.

Usage:
    uv run python scripts/h1_performance_report.py
    uv run python scripts/h1_performance_report.py --split val
    uv run python scripts/h1_performance_report.py --config src/configs/h1_performance.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from trading_rl.evaluation.results_io import (
    SplitEntry,
    basis_warning,
    load_run_entry,
    load_seed_entries,
    metric_distribution,
)

_DEFAULT_CONFIG = Path("src/configs/h1_performance.yaml")

_AGENT_METRICS: list[tuple[str, str, str]] = [
    ("sharpe_ratio", "Sharpe", ".3f"),
    ("sortino_ratio", "Sortino", ".3f"),
    ("total_return", "Return", ".2%"),
    ("max_drawdown", "Max DD", ".2%"),
    ("win_rate", "Win Rate", ".2%"),
    ("profit_factor", "PF", ".3f"),
]

_BENCH_METRICS: list[tuple[str, str, str]] = [
    ("sharpe_ratio", "Sharpe", ".3f"),
    ("total_return", "Return", ".2%"),
    ("max_drawdown", "Max DD", ".2%"),
]

_REL_METRICS: list[tuple[str, str, str]] = [
    ("alpha", "Alpha", ".4f"),
    ("information_ratio", "IR", ".3f"),
    ("tracking_error", "Tr. Err", ".4f"),
]


def load_results(log_dir: Path, split: str) -> SplitEntry:
    """Resolve the split entry, averaging per-symbol runs across symbols.

    The whole entry is averaged, not just ``metrics``, so the ``benchmarks``
    sub-tree the agent is scored against is on the same basis as the agent row.
    """
    return load_run_entry(log_dir, split)


def fmt(key: str, val: Any, fmt_str: str) -> str:
    if val is None or not isinstance(val, int | float):
        return "—"
    try:
        return f"{val:{fmt_str}}"
    except (ValueError, TypeError):
        return "—"


def beats(agent_val: Any, bench_val: Any, higher_is_better: bool = True) -> str:
    """Return a win/lose indicator."""
    if not isinstance(agent_val, int | float) or not isinstance(bench_val, int | float):
        return " "
    if higher_is_better:
        return "[green]+[/green]" if agent_val > bench_val else "[red]-[/red]"
    return "[green]+[/green]" if agent_val < bench_val else "[red]-[/red]"


def build_agent_table(
    agent_label: str,
    resolved: SplitEntry | dict[str, Any],
    bench_specs: list[dict[str, str]],
) -> Table:
    # Accepts a bare results entry as well as a SplitEntry. Provenance is only
    # needed for the title suffix, so requiring callers to wrap a plain entry
    # just to render a table would couple the two for no benefit.
    if not isinstance(resolved, SplitEntry):
        resolved = SplitEntry(resolved, "", [])
    agent_data = resolved.entry
    agent_metrics = agent_data.get("metrics") or {}
    benchmarks = agent_data.get("benchmarks") or {}

    if resolved.kind == "per_symbol" and len(resolved.symbols) > 1:
        basis = f" [{', '.join(resolved.symbols)}, equal-weight mean]"
    elif resolved.kind == "per_symbol":
        basis = f" [{resolved.symbols[0]} only]"
    elif resolved.kind == "pooled":
        basis = " [pooled]"
    elif resolved.kind == "training":
        basis = " [training-written, first file only]"
    elif resolved.kind == "mixed":
        basis = f" [{resolved.label}]"
    else:
        basis = ""

    # Rich parses titles as markup, so a lowercase bracketed basis such as
    # " [pooled]" was swallowed as an unknown style tag and never shown (#1976).
    t = Table(
        title=escape(f"{agent_label} vs Benchmarks{basis}"),
        show_header=True,
        header_style="bold",
    )
    t.add_column("", style="cyan", no_wrap=True)
    for _, col, _ in _AGENT_METRICS:
        t.add_column(col, justify="right")
    for _, col, _ in _REL_METRICS:
        t.add_column(col, justify="right")

    # Agent row
    agent_vals = [fmt(k, agent_metrics.get(k), f) for k, _, f in _AGENT_METRICS]
    rel_placeholders = ["—"] * len(_REL_METRICS)
    t.add_row(agent_label, *agent_vals, *rel_placeholders, style="bold green")

    # One row per benchmark
    # Every reported metric is better when larger on the scale it is stored on.
    # max_drawdown looks like an exception but is not: metrics.py records it as
    # np.min(equity / running_max - 1), i.e. signed-negative, so the shallower
    # drawdown is the greater value (-0.02 beats -0.10). Marking it
    # lower-is-better while comparing the raw signed values inverted the
    # win/loss verdict in both directions (#498).
    higher_better = {k: True for k, _, _ in _AGENT_METRICS}

    for spec in bench_specs:
        bench_name = spec["name"]
        bench_label = spec.get("label", bench_name)
        bench_data = benchmarks.get(bench_name) or {}
        bench_m = bench_data.get("benchmark_metrics") or {}
        rel_m = bench_data.get("relative_metrics") or {}

        if not bench_m:
            continue

        bench_vals = []
        for key, _, f in _AGENT_METRICS:
            bv = bench_m.get(key)
            av = agent_metrics.get(key)
            indicator = beats(av, bv, higher_better.get(key, True))
            bench_vals.append(f"{fmt(key, bv, f)} {indicator}")

        rel_vals = [fmt(k, rel_m.get(k), f) for k, _, f in _REL_METRICS]
        t.add_row(f"  {bench_label}", *bench_vals, *rel_vals)

    return t


def build_seed_table(
    agent_label: str, seed_entries: list[tuple[str, SplitEntry]]
) -> Table:
    """Distribution of the agent metrics across the seeds of a sweep.

    The agent table above reports the seed mean only, which hides whether the
    seeds agree; #859 asks for the spread of every metric, not one number.

    Args:
        agent_label: Row label of the agent.
        seed_entries: ``(seed_label, entry)`` pairs from ``load_seed_entries``.

    Returns:
        One row per metric with n, mean, sample std, 95% t-interval, min, max.
    """
    seeds = ", ".join(label for label, _ in seed_entries)
    t = Table(
        title=f"{agent_label} seed distribution ({len(seed_entries)} seeds: {seeds})",
        show_header=True,
        header_style="bold",
    )
    t.add_column("Metric", style="cyan", no_wrap=True)
    for col in ("n", "Mean", "Std", "95% CI", "Min", "Max"):
        t.add_column(col, justify="right")
    for key, col, f in _AGENT_METRICS:
        dist = metric_distribution(
            [(entry.entry.get("metrics") or {}).get(key) for _, entry in seed_entries]
        )
        ci = (
            f"[{fmt(key, dist['ci_low'], f)}, {fmt(key, dist['ci_high'], f)}]"
            if dist["ci_low"] is not None
            else "—"
        )
        t.add_row(
            col,
            str(dist["n"]),
            fmt(key, dist["mean"], f),
            fmt(key, dist["std"], f),
            ci,
            fmt(key, dist["min"], f),
            fmt(key, dist["max"], f),
        )
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description="H1 performance vs benchmarks report")
    parser.add_argument("--config", "-c", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Read scenario result directories from this root.",
    )
    args = parser.parse_args()

    console = Console()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        console.print(f"[red]Config not found: {cfg_path}[/red]")
        sys.exit(1)

    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)

    agents = cfg.get("agents", [])
    bench_specs = cfg.get("benchmarks", [])
    split = args.split

    console.print()
    console.print(f"[bold]H1 Performance Report[/bold]  [dim](split: {split})[/dim]")
    console.print(
        "[dim]H1: TD3 achieves stronger risk-adjusted performance than benchmarks.[/dim]"
    )
    console.print()

    found_any = False
    resolved_rows: list[SplitEntry] = []
    for agent in agents:
        label = agent.get("label", "?")
        log_dir = Path(agent.get("log_dir", ""))
        if args.results_root is not None:
            log_dir = args.results_root / log_dir.name
        resolved = load_results(log_dir, split)
        if not resolved.entry:
            console.print(f"[yellow]  {label}: no results.json — skipping[/yellow]")
            continue
        found_any = True
        resolved_rows.append(resolved)
        table = build_agent_table(label, resolved, bench_specs)
        console.print(table)
        console.print()
        seed_entries = load_seed_entries(log_dir, split)
        if len(seed_entries) > 1:
            console.print(build_seed_table(label, seed_entries))
            console.print()

    if not found_any:
        console.print(
            "[yellow]No results found. Run `cli.py evaluate --components metrics benchmarks` "
            "for each agent scenario first.[/yellow]"
        )
        sys.exit(0)

    # The agent tables are read against each other, so an inconsistent basis
    # invalidates the cross-algorithm ranking H1 rests on.
    warning = basis_warning(resolved_rows)
    if warning:
        console.print(f"[bold red]  {warning}[/bold red]")
        console.print()

    console.print("[dim]Legend[/dim]")
    console.print(
        "  [dim]Agent row is [bold green]bold green[/bold green]. "
        "Benchmark rows show [green]+[/green] where agent beats benchmark, "
        "[red]-[/red] where it does not.[/dim]"
    )
    console.print(
        "  [dim]Alpha = annualised excess return vs benchmark. "
        "IR = information ratio. Tr. Err = tracking error.[/dim]"
    )


if __name__ == "__main__":
    main()
