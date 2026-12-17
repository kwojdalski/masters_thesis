"""Aggregate per-algorithm evaluation results into a unified thesis results directory."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from trading_rl.evaluation.asset_meta import write_asset_meta

from .base_command import BaseCommand


@dataclass
class CollectResultsParams:
    algorithms: list[str]
    dirs: list[str]
    output_dir: Path = field(default_factory=lambda: Path("masters_thesis_results"))
    overwrite: bool = False


_METRIC_KEYS = [
    "total_return",
    "annualized_volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown",
    "win_rate",
    "profit_factor",
    "pct_long",
    "pct_short",
    "var_95",
    "cvar_95",
]


class CollectResultsCommand(BaseCommand):
    """Merge per-algorithm evaluation results into masters_thesis_results/."""

    def __init__(self, console: Console) -> None:
        super().__init__(console)

    def execute(self, params: CollectResultsParams) -> None:
        # The CLI requires at least one --algorithm/--dir, but the MCP tool
        # takes plain lists; an empty request passed every check below and
        # then cleared the previous collection (#1980).
        if not params.algorithms and not params.dirs:
            self.handle_error(
                ValueError("give at least one --algorithm/--dir pair"),
                "result collect",
            )
        if len(params.algorithms) != len(params.dirs):
            self.handle_error(
                ValueError(
                    f"--algorithm and --dir must have equal length "
                    f"(got {len(params.algorithms)} vs {len(params.dirs)})"
                ),
                "result collect",
            )
        # Each source is stored under algo.lower(); a repeated name would make
        # the later source overwrite the earlier one's files (#1633).
        keys = [a.lower() for a in params.algorithms]
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        if duplicates:
            self.handle_error(
                ValueError(
                    "--algorithm names must be unique (case-insensitive); "
                    f"repeated: {duplicates}"
                ),
                "result collect",
            )
        # The label becomes a folder name under the output dir and is later
        # passed to rmtree by --overwrite, so "..", "." or "a/b" would write
        # outside the collection and then delete the parent folder (#1823).
        bad = sorted(
            {
                a
                for a, k in zip(params.algorithms, keys, strict=False)
                if k in {"", ".", ".."} or "/" in k or "\\" in k or Path(k).name != k
            }
        )
        if bad:
            self.handle_error(
                ValueError(
                    "--algorithm names must be a single folder name without path "
                    f"separators and not '.' or '..'; invalid: {bad}"
                ),
                "result collect",
            )

        out = params.output_dir
        if out.exists() and not params.overwrite:
            self.console.print(
                f"[red]Output dir already exists: {out}. Use --overwrite to replace.[/red]"
            )
            raise typer.Exit(1)
        # Parse and validate every source before clearing anything: a typo in
        # --dir (#1352) or a truncated results.json (#1733) used to wipe the
        # previous collection and leave a half-written one behind.
        sources = self._load_sources(params.algorithms, params.dirs)
        with tempfile.TemporaryDirectory(prefix="collect_staging_") as staging:
            self._collect(params, sources, Path(staging))

    def _collect(
        self,
        params: CollectResultsParams,
        sources: list[tuple[str, Path, str, dict[str, Any]]],
        staging: Path,
    ) -> None:
        """Clear the previous output and write the new collection.

        Args:
            params: Command parameters.
            sources: Validated sources from :meth:`_load_sources`.
            staging: Scratch directory outside the output folder.
        """
        out = params.output_dir
        # A source may live inside the previous collection (e.g. re-collecting
        # out/td3 next to a new PPO run). Its results.json is already in memory;
        # stage its plots outside `out` so _clear_previous cannot delete them
        # before they are copied (#1739).
        plot_dirs = [src_dir for _, src_dir, _, _ in sources]
        if out.exists():
            out_resolved = out.resolve()
            for i, src_dir in enumerate(plot_dirs):
                if src_dir.resolve().is_relative_to(out_resolved):
                    stage_dir = staging / str(i)
                    self._copy_plots(src_dir, stage_dir)
                    plot_dirs[i] = stage_dir
            self._clear_previous(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "comparison").mkdir(exist_ok=True)

        all_rows: list[dict[str, Any]] = []
        all_benchmarks: list[dict[str, Any]] = []
        algo_results: dict[str, dict[str, Any]] = {}

        for (algo, src_dir, raw, results), plot_dir in zip(
            sources, plot_dirs, strict=True
        ):
            self.console.print(f"[green]  Loading {algo} from {src_dir}[/green]")

            algo_key = algo.lower()
            algo_results[algo_key] = results

            # Copy results + plots into per-algo subdir
            algo_out = out / algo_key
            algo_out.mkdir(exist_ok=True)
            (algo_out / "results.json").write_text(raw)
            self._copy_plots(plot_dir, algo_out / "plots")

            # Extract per-split rows for comparison table
            for split_key, split_data in results.items():
                symbol = _symbol_from_split_key(split_key)
                metrics = split_data.get("metrics") or {}

                row: dict[str, Any] = {
                    "algorithm": algo,
                    "symbol": symbol,
                    "split": split_key,
                    "n_steps": split_data.get("n_steps"),
                }
                for k in _METRIC_KEYS:
                    row[k] = metrics.get(k)
                all_rows.append(row)

                # Benchmark comparisons
                # Iterate what results.json holds, not a fixed list: any enabled
                # benchmark (short_and_hold, max_profit, ...) must get a row.
                for bench_name, bench in (split_data.get("benchmarks") or {}).items():
                    if not isinstance(bench, dict):
                        continue
                    bench_metrics = bench.get("benchmark_metrics") or {}
                    relative = bench.get("relative_metrics") or {}
                    bench_row: dict[str, Any] = {
                        "algorithm": algo,
                        "symbol": symbol,
                        "split": split_key,
                        "benchmark": bench_name,
                    }
                    for k in _METRIC_KEYS:
                        bench_row[f"strategy_{k}"] = metrics.get(k)
                        bench_row[f"benchmark_{k}"] = bench_metrics.get(k)
                    strat_ret = metrics.get("total_return")
                    bench_ret = bench_metrics.get("total_return")
                    bench_row["excess_return"] = (
                        strat_ret - bench_ret
                        if strat_ret is not None and bench_ret is not None
                        else None
                    )
                    bench_row["information_ratio"] = relative.get("information_ratio")
                    all_benchmarks.append(bench_row)

        # Write comparison tables
        comp = out / "comparison"
        _write_json(comp / "metrics_table.json", all_rows)
        _write_csv(comp / "metrics_table.csv", all_rows)
        _write_json(comp / "benchmark_table.json", all_benchmarks)
        _write_csv(comp / "benchmark_table.csv", all_benchmarks)
        for _p in [
            comp / "metrics_table.json",
            comp / "metrics_table.csv",
            comp / "benchmark_table.json",
            comp / "benchmark_table.csv",
        ]:
            write_asset_meta(_p, generator="cli/commands/collect_results_command.py")

        # Write manifest
        manifest = {
            "exported_at": datetime.now(UTC).isoformat(),
            "algorithms": list(algo_results.keys()),
            "n_splits": len(all_rows),
            "sources": {
                algo.lower(): str(Path(d).resolve())
                for algo, d in zip(params.algorithms, params.dirs, strict=False)
            },
        }
        _write_json(out / "manifest.json", manifest)
        write_asset_meta(
            out / "manifest.json", generator="cli/commands/collect_results_command.py"
        )

        self.console.print(f"\n[bold green]Results collected → {out}[/bold green]")
        self.console.print(f"  Algorithms : {', '.join(algo_results.keys())}")
        self.console.print(f"  Splits     : {len(all_rows)}")
        self.console.print(f"  Benchmarks : {len(all_benchmarks)} rows")

    def _load_sources(
        self, algorithms: list[str], dirs: list[str]
    ) -> list[tuple[str, Path, str, dict[str, Any]]]:
        """Read and parse every source's results.json.

        Args:
            algorithms: Algorithm labels, one per source.
            dirs: Source directories holding results.json.

        Returns:
            One ``(algo, src_dir, raw_text, parsed)`` tuple per source.

        Raises:
            typer.Exit: If any source is missing, unreadable, or not a JSON
                object of per-split dicts. Nothing in the output is touched.
        """
        loaded: list[tuple[str, Path, str, dict[str, Any]]] = []
        problems: list[str] = []
        for algo, d in zip(algorithms, dirs, strict=False):
            src_dir = Path(d)
            results_json = src_dir / "results.json"
            if not results_json.exists():
                problems.append(f"{algo}: {results_json} not found")
                continue
            try:
                raw = results_json.read_text()
                results = json.loads(raw)
            except (OSError, ValueError) as exc:
                problems.append(f"{algo}: cannot read {results_json} ({exc})")
                continue
            # An empty object has no splits to collect; accepting it would
            # clear the previous output for nothing (#1980).
            if (
                not isinstance(results, dict)
                or not results
                or not all(isinstance(v, dict) for v in results.values())
            ):
                problems.append(
                    f"{algo}: {results_json} is not a JSON object of split dicts"
                )
                continue
            loaded.append((algo, src_dir, raw, results))
        if problems:
            self.handle_error(
                ValueError("invalid results.json for " + "; ".join(problems)),
                "result collect",
            )
        return loaded

    def _clear_previous(self, out: Path) -> None:
        """Drop what an earlier collect wrote, so old algorithm folders do not
        linger next to tables that no longer include them. Other files in a
        user-chosen directory are left alone."""
        manifest = out / "manifest.json"
        try:
            old_algos = json.loads(manifest.read_text()).get("algorithms", [])
        except (OSError, ValueError):
            old_algos = []
        out_resolved = out.resolve()
        for name in [*old_algos, "comparison"]:
            target = out / str(name)
            # A manifest written before #1823 (or edited by hand) may name
            # "..", "." or a nested path; only ever delete direct children.
            if not str(name) or target.resolve().parent != out_resolved:
                continue
            shutil.rmtree(target, ignore_errors=True)
        manifest.unlink(missing_ok=True)
        manifest.with_name(manifest.name + ".meta.json").unlink(missing_ok=True)

    def _copy_plots(self, src_dir: Path, plots_dir: Path) -> None:
        # evaluate --per-symbol writes its PNGs under per_symbol/<SYM>/ (#1298);
        # keep that layout so same-named files from two symbols cannot collide.
        pngs = [*src_dir.glob("*.png"), *src_dir.glob("per_symbol/*/*.png")]
        if not pngs:
            return
        for p in pngs:
            dest = plots_dir / p.relative_to(src_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            sidecar = p.with_name(p.name + ".meta.json")
            if sidecar.exists():
                shutil.copy2(sidecar, dest.with_name(sidecar.name))


def _symbol_from_split_key(key: str) -> str:
    """'test_AAPL' → 'AAPL', 'val__MSFT' → 'MSFT', 'test' → 'test'."""
    parts = key.split("_", 1)
    # Training-written results.json uses a double underscore ("val__MSFT").
    return parts[1].lstrip("_") if len(parts) == 2 else key


def _write_json(path: Path, data: Any) -> None:
    with path.open("w") as f:
        json.dump(data, f, indent=2, default=str)
        f.write("\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    import csv

    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
