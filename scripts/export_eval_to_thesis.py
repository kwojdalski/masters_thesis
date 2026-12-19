#!/usr/bin/env python3
"""Export evaluate CLI output into a thesis result snapshot.

Reads results.json (and plots if available) from the evaluate CLI output directory
and writes a thesis/qmd/results/{experiment_name}/latest_finished/ snapshot that
Quarto chapters can render without querying the MLflow database.

Usage:
    # Derive eval dir from scenario name (strips the config prefix, e.g. pooled/)
    uv run python scripts/export_eval_to_thesis.py \\
        pooled/td3_hft_lob_state_space_pooled_streaming_selected_dsr

    # Explicit paths
    uv run python scripts/export_eval_to_thesis.py \\
        --input logs/td3_hft_lob_state_space_pooled_streaming_selected_dsr \\
        --experiment-name pooled_td3_hft_lob_state_space_pooled_streaming_selected_dsr

    # Multi-seed sweep (cli.py train --trials N, each seed_<N>/ evaluated):
    # point --input at the sweep directory. The snapshot keeps the reference
    # (lowest) seed in the usual fields and adds __seed_distribution__ with
    # per-seed values and per-metric n, mean, std, min, max and a 95% t-interval.
    uv run python scripts/export_eval_to_thesis.py \\
        pooled/td3_hft_lob_state_space_pooled_streaming_selected_dsr \\
        --input output/experiments/td3_hft_lob_state_space_pooled_streaming_selected_dsr

    # Include plots from a specific directory (produced by evaluate without --only)
    uv run python scripts/export_eval_to_thesis.py \\
        pooled/td3_hft_lob_state_space_pooled_streaming_selected_dsr \\
        --plots-dir eval_results
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

from cli.legacy import POSITIONAL, rename_options
from logger import get_logger, setup_logging
from trading_rl.config import EXPERIMENT_OUTPUT_DIR
from trading_rl.evaluation.asset_meta import load_asset_meta
from trading_rl.evaluation.results_io import (
    latest_sweep_seed_files,
    load_split_entry,
    seed_label,
    seed_sort_key,
    summarize_seed_metrics,
)
from trading_rl.trainers.checkpointing import _read_checkpoint, evaluated_steps

_RENAMED = {"--scenario": POSITIONAL, "--output-dir": "--input"}


logger = get_logger(__name__)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _sanitise_for_json(obj: object) -> object:
    """Replace NaN/Inf floats with None so json.dumps produces valid JSON."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitise_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitise_for_json(v) for v in obj]
    return obj


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Trailing newline: without it every re-export rewrites the closing brace
    # line, so a one-field timestamp change shows up as a whole-file diff and
    # collides with pre-commit's end-of-file-fixer.
    path.write_text(
        json.dumps(_sanitise_for_json(payload), indent=2, default=str) + "\n"
    )


# Distinguishes "nothing evaluated yet" from a failed export.
EXIT_NO_RESULTS = 3

# results.json generators (the "generator" field of its .meta.json sidecar).
# Training writes a results.json into the same directory as evaluate, holding
# one pooled series per split from its own final evaluation; it is not the
# per-symbol evaluate output the thesis tables are built from.
_TRAINING_RESULTS_GENERATOR = "pipeline/experiment_runner.py"


def _load_results_json(path: Path) -> dict:
    """Load results.json, tolerating Python-style NaN/Infinity tokens."""
    raw = path.read_text(encoding="utf-8")
    return json.loads(raw, parse_constant=lambda _token: None)


# Split preference, most-preferred first.  Anything other than "test" is a
# fallback that must be reported, never silently published as an out-of-sample
# result.
_SPLIT_PREFERENCE: tuple[str, ...] = ("test", "val", "train")


def _split_entries(results: dict, prefix: str) -> tuple[dict, dict]:
    """Return ``(pooled, per_symbol)`` metric entries for one split prefix.

    A pooled entry is keyed by the bare split name (``"test"``).  Per-symbol
    entries carry a symbol suffix and appear in two shapes depending on which
    code path produced them: ``"test_AAPL"`` from
    ``EvaluateCommand._resolve_per_symbol_splits`` and ``"val__AAPL"`` from
    ``pipeline.evaluation.evaluate_per_symbol``.  Matching on the ``_``
    boundary covers both without letting ``"test"`` swallow unrelated keys.
    """
    pooled: dict = {}
    per_symbol: dict = {}
    for key, entry in results.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("metrics"), dict):
            continue
        if key == prefix:
            pooled[key] = entry
        elif key.startswith(f"{prefix}_"):
            per_symbol[key] = entry
    # Both spellings of one symbol: evaluate's wins, as in results_io (#2008).
    for key in list(per_symbol):
        symbol = key[len(prefix) :].lstrip("_")
        if key != f"{prefix}_{symbol}" and f"{prefix}_{symbol}" in per_symbol:
            del per_symbol[key]
    return pooled, per_symbol


def _aggregate_split_metrics(results: dict) -> tuple[dict, str | None, list[str]]:
    """Average metrics for the most preferred split present in results.json.

    Returns ``(metrics, source_split, source_keys)``.  ``source_split`` is
    None when nothing usable was found; callers must check it rather than
    assuming the numbers are test-split metrics.

    Per-symbol entries are averaged among themselves and a pooled entry is
    used on its own -- the two are never mixed, because a pooled figure is
    already an aggregate over the same symbols and averaging it alongside its
    own components double-counts them.

    A metric is None unless every entry carries a finite value for it, so the
    mean always covers the symbols listed in ``source_keys``.
    """
    entries: dict = {}
    source_split: str | None = None
    for prefix in _SPLIT_PREFERENCE:
        pooled, per_symbol = _split_entries(results, prefix)
        # A pooled entry wins when both are present, matching
        # trading_rl.evaluation.results_io.load_split_entry: the report scripts
        # resolve splits through that function, so any other precedence put
        # different numbers in the thesis snapshot than in the reports.
        entries = pooled or per_symbol
        if entries:
            source_split = prefix
            break

    if not entries or source_split is None:
        return {}, None, []

    all_keys: set[str] = set()
    for entry in entries.values():
        all_keys.update(entry["metrics"].keys())

    aggregated: dict = {}
    for key in sorted(all_keys):
        vals = [
            entry["metrics"][key]
            for entry in entries.values()
            if key in entry["metrics"]
            and isinstance(entry["metrics"][key], int | float)
            and math.isfinite(entry["metrics"][key])
        ]
        # The snapshot is read as a mean over every source key. Averaging only
        # the finite subset published e.g. one symbol's Sortino as the mean of
        # six (#1320), so a metric missing or non-finite anywhere is None.
        aggregated[key] = (
            sum(vals) / len(vals) if vals and len(vals) == len(entries) else None
        )

    return aggregated, source_split, sorted(entries)


# Key of the multi-seed block in evaluation_report.json. Like __per_symbol__,
# consumers address it explicitly, so it is inert for every other reader.
SEED_DISTRIBUTION_KEY = "__seed_distribution__"
_SEED_CONFIDENCE_LEVEL = 0.95


class SeedSweepError(Exception):
    """A seed of a sweep cannot be exported on the reference seed's basis."""


def _results_group(directories: tuple[Path, ...]) -> tuple[list[Path], bool]:
    """Results files of the evaluation to export and whether they are a sweep.

    ``cli.py train --trials N`` writes one ``seed_<N>`` directory per seed and
    no results.json of its own, so a sweep directory used to fail the export
    with "results.json not found". The candidate groups (each directory's
    manifest sweep and its single-run results.json) are compared across all
    directories and the most recently written one wins, the rule
    ``results_io.seed_result_files`` applies for the report scripts, so the
    snapshot and the reports describe the same runs (#1753). Groups holding a
    test split are preferred, as the reports resolve the test split: a later
    ``evaluate --split train`` must not hide the test-evaluated runs (#1379).

    Returns
    -------
    tuple[list[Path], bool]
        The chosen files, reference seed first for a sweep, and True when they
        are ``seed_*`` results of a sweep. ``([], False)`` when nothing exists.
    """
    groups: list[tuple[list[Path], bool]] = []
    for directory in dict.fromkeys(directories):
        seed_files = latest_sweep_seed_files(directory)
        if seed_files:
            groups.append((seed_files, True))
        single = directory / "results.json"
        if single.exists():
            groups.append(([single], False))
    with_test = [
        group
        for group in groups
        if any(load_split_entry(f, "test").entry for f in group[0])
    ]
    # Without any test-split group the export's own split-fallback check
    # decides whether the best available split may be published.
    groups = with_test or groups
    if not groups:
        return [], False
    files, is_sweep = max(
        groups, key=lambda group: max(f.stat().st_mtime for f in group[0])
    )
    if is_sweep:
        files = sorted(files, key=lambda f: seed_sort_key(seed_label(f)))
    return files, is_sweep


def _seed_value(label: str) -> int | str:
    return int(label) if label.lstrip("-").isdigit() else label


def _seed_distribution(
    sweep_files: list[Path],
    source_split: str,
    source_keys: list[str],
    *,
    allow_stale: bool,
    allow_training: bool,
) -> dict:
    """Per-seed metric values and their per-metric summary across the sweep.

    Every seed is aggregated exactly as the reference seed (the first file):
    same split, same symbols. A seed on another basis would make the spread a
    mix of basis and seed effects, so it is refused rather than summarized.

    Args:
        sweep_files: ``seed_*/results.json`` paths, reference seed first.
        source_split: Split the reference seed's metrics were resolved from.
        source_keys: results.json entries the reference metrics average.
        allow_stale: Accept a seed whose results.json predates a checkpoint.
        allow_training: Accept a training-written seed results.json.

    Returns:
        The ``__seed_distribution__`` block.

    Raises:
        SeedSweepError: When a seed is stale, training-written, unreadable or
            resolved on a different split or symbol set.
    """
    per_seed: dict[str, dict] = {}
    for index, path in enumerate(sweep_files):
        label = seed_label(path)
        # The reference seed has already passed these checks in main().
        if index > 0:
            newer = _newer_checkpoint(path, _evaluated_checkpoint(path.parent))
            if newer is not None and not allow_stale:
                raise SeedSweepError(
                    f"seed {label}: {path} predates checkpoint {newer}; re-run "
                    "evaluate for that seed or pass --allow-stale-results"
                )
            generator = (load_asset_meta(path) or {}).get("generator")
            if generator == _TRAINING_RESULTS_GENERATOR and not allow_training:
                raise SeedSweepError(
                    f"seed {label}: {path} was written by training, not evaluate; "
                    "run evaluate for that seed or pass --allow-training-results"
                )
        try:
            results = _load_results_json(path)
        except json.JSONDecodeError as exc:
            raise SeedSweepError(f"seed {label}: cannot parse {path}: {exc}") from exc
        metrics, split, keys = _aggregate_split_metrics(results)
        if split != source_split or keys != source_keys:
            raise SeedSweepError(
                f"seed {label} resolves {split!r} from {keys}, but the reference "
                f"seed resolves {source_split!r} from {source_keys}; evaluate "
                "every seed with the same --split and --per-symbol settings"
            )
        per_seed[label] = metrics
    labels = list(per_seed)
    return {
        "n_seeds": len(labels),
        "seeds": [_seed_value(label) for label in labels],
        "reference_seed": _seed_value(labels[0]),
        "source_split": source_split,
        "source_keys": source_keys,
        "confidence_level": _SEED_CONFIDENCE_LEVEL,
        "per_seed": per_seed,
        "summary": summarize_seed_metrics(per_seed, _SEED_CONFIDENCE_LEVEL),
    }


def _per_symbol_summary(results: dict) -> dict:
    """Compact per-symbol summary (split, final_reward, n_steps)."""
    return {
        k: {
            "split": v.get("split"),
            "final_reward": v.get("final_reward"),
            "n_steps": v.get("n_steps"),
        }
        for k, v in results.items()
    }


def _load_statistical_tests(results: dict, source_split: str | None) -> dict | None:
    """Significance tests evaluate ran on the exported split, per baseline.

    evaluate stores them in each split entry's ``statistical_tests``; the export
    used to keep only the benchmark comparison table, so the t-test,
    Mann-Whitney and bootstrap results never reached the thesis. Per-symbol
    results stay separate, tagged with their symbol: a mean of p-values is not
    a p-value. Adapted from #707.
    """
    if source_split is None:
        return None
    pooled, per_symbol = _split_entries(results, source_split)
    # Same precedence as _aggregate_split_metrics: the tests describe the entry
    # the exported metric row comes from (#1413).
    entries = pooled or per_symbol
    use_per_symbol = not pooled
    baselines: list[dict] = []
    tests_configured: list[str] = []
    source_keys: list[str] = []
    for source_key, entry in sorted(entries.items()):
        payload = entry.get("statistical_tests") if isinstance(entry, dict) else None
        if not isinstance(payload, dict) or not payload.get("enabled", False):
            continue
        source_keys.append(source_key)
        for name in payload.get("tests_configured", []):
            if name not in tests_configured:
                tests_configured.append(name)
        symbol = source_key[len(source_split) :].lstrip("_") if use_per_symbol else None
        for baseline in payload.get("baselines", []):
            if isinstance(baseline, dict):
                baselines.append({**baseline, **({"symbol": symbol} if symbol else {})})
    if not baselines:
        return None
    return {
        "enabled": True,
        "tests_configured": tests_configured,
        "baselines": baselines,
        "__source_split__": source_split,
        "__source_keys__": source_keys,
    }


def _benchmark_file_symbol(path: Path, split: str) -> str:
    """Symbol encoded in ``<split>_<SYMBOL>_benchmark_table.json``."""
    return path.name[len(split) + 1 :].removesuffix("_benchmark_table.json")


def _load_benchmark_table(
    eval_dir: Path,
    *,
    include_training_tables: bool = False,
    source_split: str | None = None,
    source_keys: list[str] | None = None,
) -> tuple[dict | None, str | None]:
    """Load benchmark table(s) and convert to the statistical_tests format.

    Handles two layouts produced by different versions of the evaluate CLI:

    Old (aggregated):  eval_dir/benchmark_tables/test_benchmark_table.json
    New (per-symbol):  eval_dir/test_AAPL_benchmark_table.json
                       eval_dir/test_AMZN_benchmark_table.json  …
    Pooled evaluate:   eval_dir/test_benchmark_table.json

    For the per-symbol layout, numeric metrics are averaged across all symbols.
    format_benchmark_comparison_table() expects a 'strategy' key and a top-level
    'benchmark_comparison_table' list.

    Returns ``(table, source_split)``.  ``source_split`` lets the caller refuse
    to publish a train-split benchmark comparison as an out-of-sample one.

    ``benchmark_tables/`` is written only by training's final evaluation, over
    one pooled series. It is read only when ``include_training_tables`` is set,
    i.e. when results.json came from the same training run; beside evaluate
    output it is an older table describing different data. Conversely, when
    ``include_training_tables`` is set, only ``benchmark_tables/`` is read,
    ``source_split`` first.

    ``source_split`` and ``source_keys`` name the results.json entries the
    exported metric row was built from. When given, the table for that split is
    built from the same entries with the same pooled-first precedence: a pooled
    metric row reads only ``<split>_benchmark_table.json``, and a per-symbol one
    averages only the files of its own symbols. Without this, files left by an
    earlier evaluate (a symbol since dropped, or a pooled run beside a
    per-symbol one) were averaged into a table published next to metrics that
    never included them (#1436).
    """

    def _convert_rows(rows: list[dict]) -> list[dict]:
        converted = []
        for row in rows:
            new_row = {"strategy": row.get("name", "?")}
            for k, v in row.items():
                if k not in ("name", "is_strategy"):
                    new_row[k] = v
            converted.append(new_row)
        return converted

    def _load_json(path: Path) -> dict | None:
        try:
            raw = path.read_text(encoding="utf-8")
            return json.loads(raw, parse_constant=lambda _token: None)
        except Exception:
            return None

    if include_training_tables:
        # results.json is training's own, so any evaluate-layout table beside it
        # was written by an earlier evaluate that training's results.json has
        # since replaced. Reading those first returned an old evaluate's val
        # tables in place of training's test table (#1583).
        splits = list(_SPLIT_PREFERENCE)
        if source_split in splits:
            splits.remove(source_split)
            splits.insert(0, source_split)
        for split in splits:
            bench_path = eval_dir / "benchmark_tables" / f"{split}_benchmark_table.json"
            rows = (_load_json(bench_path) or {}).get("rows", [])
            if rows:
                return {"benchmark_comparison_table": _convert_rows(rows)}, split
        return None, None

    # --- Try the per-symbol layout first: it is what `evaluate --per-symbol`
    # produces now, and a stale aggregated benchmark_tables/ file from an
    # earlier run must not shadow a fresh per-symbol re-evaluation. Files land
    # either at the eval-dir top level or under per_symbol/<SYMBOL>/.
    for split_prefix in _SPLIT_PREFERENCE:
        # The two locations are alternatives, never a union: per_symbol/ is
        # what the current evaluate writes, so a top-level file beside it is
        # left from an older run and would be averaged in a second time for
        # the same symbol.
        per_symbol_files = sorted(
            eval_dir.glob(f"per_symbol/*/{split_prefix}_*_benchmark_table.json")
        ) or sorted(eval_dir.glob(f"{split_prefix}_*_benchmark_table.json"))
        if split_prefix == source_split and source_keys is not None:
            if source_keys == [source_split]:
                per_symbol_files = []
            else:
                wanted = {key[len(source_split) :].lstrip("_") for key in source_keys}
                per_symbol_files = [
                    path
                    for path in per_symbol_files
                    if _benchmark_file_symbol(path, split_prefix) in wanted
                ]
        if not per_symbol_files:
            # A pooled `evaluate` (no --per-symbol) writes
            # <eval_dir>/<split>_benchmark_table.json, which the per-symbol
            # glob above cannot match. Training writes under benchmark_tables/,
            # so this top-level file is always evaluate output.
            pooled = _load_json(eval_dir / f"{split_prefix}_benchmark_table.json")
            rows = (pooled or {}).get("rows", [])
            if rows:
                return {"benchmark_comparison_table": _convert_rows(rows)}, split_prefix
            continue

        # Collect rows keyed by strategy name, accumulating numeric values
        strategy_accum: dict[str, dict[str, list[float]]] = {}
        strategy_order: list[str] = []
        n_files = 0

        for path in per_symbol_files:
            data = _load_json(path)
            if not data:
                continue
            n_files += 1
            for row in data.get("rows", []):
                name = row.get("name", "?")
                if name not in strategy_accum:
                    strategy_accum[name] = {}
                    strategy_order.append(name)
                for k, v in row.items():
                    if k in ("name", "is_strategy"):
                        continue
                    # A null (NaN/inf parse to None) still names the metric,
                    # so it counts against the cell below; labels do not.
                    if v is not None and not isinstance(v, int | float):
                        continue
                    vals = strategy_accum[name].setdefault(k, [])
                    if v is not None and math.isfinite(v):
                        vals.append(float(v))

        if not strategy_accum:
            continue

        converted = []
        for name in strategy_order:
            row_out: dict = {"strategy": name}
            for k, vals in strategy_accum[name].items():
                # Same rule as the metric row (_aggregate_split_metrics): a
                # cell is the mean over every symbol file or None, never one
                # symbol's value published as the cross-symbol mean (#1756).
                row_out[k] = sum(vals) / len(vals) if len(vals) == n_files else None
            converted.append(row_out)

        return {"benchmark_comparison_table": converted}, split_prefix

    return None, None


def _strategy_row_mismatches(
    table: dict, metrics: dict, *, rel_tol: float = 1e-6
) -> list[str]:
    """Metric names on which the table's Strategy row disagrees with ``metrics``.

    evaluate fills the Strategy row from the same metrics dict it writes to
    results.json, so the two agree whenever they come from one evaluation.
    """
    row = next(
        (
            r
            for r in table.get("benchmark_comparison_table", [])
            if r.get("strategy") == "Strategy"
        ),
        None,
    )
    if row is None:
        return []
    mismatched = []
    for key, value in row.items():
        expected = metrics.get(key)
        if (
            isinstance(value, int | float)
            and isinstance(expected, int | float)
            and math.isfinite(value)
            and math.isfinite(expected)
            and not math.isclose(value, expected, rel_tol=rel_tol, abs_tol=1e-9)
        ):
            mismatched.append(key)
    return sorted(mismatched)


def _find_plots(
    search_dirs: list[Path], not_before: float | None = None
) -> dict[str, Path]:
    """Find reward, position, and portfolio value plots in the given directories.

    Checks directories in order and returns as soon as both mandatory plots
    ('rewards' and 'positions') are found. Evaluate writes the pooled plot as
    ``test_<name>_plot.png``; ``test_<SYM>_<name>_plot.png`` is one symbol's and
    would stand, unlabelled, for the pooled scenario, so it is only taken from a
    directory that was pointed at a single symbol (``per_symbol/<SYM>``).

    Args:
        search_dirs: Directories to search, in order of preference.
        not_before: When given, a plot whose mtime is earlier than this (the
            evaluated checkpoint's mtime) is skipped. ``evaluate --only
            metrics`` leaves an earlier evaluation's PNGs in place, and they
            show a policy that did not produce the exported metrics (#1582).

    Returns:
        Mapping from plot kind to the path found for it.
    """
    kinds = {
        "rewards": "reward",
        "positions": "action",
        "portfolio_value": "portfolio_value",
    }

    def _current(path: Path) -> bool:
        if not_before is None or path.stat().st_mtime >= not_before:
            return True
        logger.warning(
            "ignoring {}: it is older than the evaluated checkpoint, so an "
            "earlier evaluation wrote it",
            path,
        )
        return False

    found: dict[str, Path] = {}
    for d in search_dirs:
        if not d.exists():
            continue
        single_symbol_dir = d.parent.name == "per_symbol"
        for key, name in kinds.items():
            if key in found:
                continue
            pooled = d / f"test_{name}_plot.png"
            if pooled.exists():
                if _current(pooled):
                    found[key] = pooled
            elif single_symbol_dir:
                candidates = [
                    c for c in sorted(d.glob(f"test_*_{name}_plot.png")) if _current(c)
                ]
                if candidates:
                    found[key] = candidates[0]
        if "rewards" in found and "positions" in found:
            break
    return found


def _copy_plots(plots: dict[str, Path], dest_dir: Path) -> dict[str, str]:
    """Copy plots into dest_dir/plots/ and return relative paths."""
    plots_dir = dest_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for key, src in plots.items():
        if not src.exists():
            continue
        dst = plots_dir / f"{key}{src.suffix}"
        shutil.copy2(src, dst)
        copied[key] = str(dst.relative_to(dest_dir))
    return copied


# Written by training beside its checkpoints (callbacks/artifacts_config.py).
_EFFECTIVE_CONFIG_FILE = "effective_config.yaml"


def _read_yaml(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return raw if isinstance(raw, dict) else None


def _evaluated_checkpoint(eval_dir: Path) -> Path | None:
    record = eval_dir / "evaluated_checkpoint.json"
    try:
        checkpoint = json.loads(record.read_text()).get("checkpoint")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    if not checkpoint:
        return None
    path = Path(checkpoint)
    # The record stores 'output/experiments/...' relative to the repo root;
    # resolving it against the cwd made checkpoint.exists() cwd-dependent.
    if not path.is_absolute() and (_repo_root() / path).exists():
        path = _repo_root() / path
    if not path.exists():
        # Records written before #1951 may hold a path relative to evaluate's
        # cwd; without the file the newer-checkpoint guard cannot run.
        logger.warning(
            "evaluated checkpoint {} recorded in {} not found; cannot check "
            "for a newer checkpoint",
            checkpoint,
            record,
        )
    return path


def _effective_config_path(eval_dir: Path) -> Path | None:
    """Effective config of the evaluated run: beside its checkpoint if recorded.

    The file is rewritten at the start of every run in that log dir, so one
    newer than the evaluated checkpoint belongs to a later run and is refused.
    Returns None when the refused file is also the eval-dir fallback (the
    default layout, where evaluate writes into the training log dir), so the
    caller moves on to the next tier instead of using it anyway (#1409).
    """
    checkpoint = _evaluated_checkpoint(eval_dir)
    if checkpoint is not None:
        candidate = checkpoint.parent / _EFFECTIVE_CONFIG_FILE
        if candidate.exists():
            if checkpoint.exists() and (
                candidate.stat().st_mtime > checkpoint.stat().st_mtime
            ):
                logger.warning(
                    "{} is newer than the evaluated checkpoint {}; ignoring it",
                    candidate,
                    checkpoint,
                )
                fallback = eval_dir / _EFFECTIVE_CONFIG_FILE
                if fallback.exists() and fallback.resolve() == candidate.resolve():
                    return None
            else:
                return candidate
    return eval_dir / _EFFECTIVE_CONFIG_FILE


def _mlflow_config_for_run(run_id: str, repo_root: Path) -> Path | None:
    """The effective config MLflow logged for exactly this run, if present."""
    paths = sorted(
        repo_root.glob(f"mlruns/*/{run_id}/artifacts/config/effective_config_*.yaml"),
        key=lambda p: p.stat().st_mtime,
    )
    return paths[-1] if paths else None


def _evaluated_run_id(eval_dir: Path) -> str | None:
    """MLflow run id stored inside the evaluated checkpoint."""
    checkpoint = _evaluated_checkpoint(eval_dir)
    if checkpoint is None or not checkpoint.exists():
        return None
    return _read_checkpoint(checkpoint).get("mlflow_run_id")


def _find_mlflow_effective_config(
    experiment_name: str, repo_root: Path, trained_steps: int | None
) -> tuple[Path, str] | None:
    """The effective config MLflow logged for this experiment, if any.

    ``log_config_artifact()`` has always uploaded the resolved config (CLI
    overrides included) as ``config/effective_config_*.yaml``; only runs from
    after #1024 also leave a copy beside their checkpoints. Several runs of one
    experiment can disagree (#816), so prefer one whose ``max_steps`` equals
    the steps actually trained, then the most recent. Returns (path, run_id).
    Adapted from #818.
    """
    candidates: list[tuple[float, Path, str, object]] = []
    for path in repo_root.glob("mlruns/*/*/artifacts/config/effective_config_*.yaml"):
        raw = _read_yaml(path)
        if raw is None or raw.get("experiment_name") != experiment_name:
            continue
        max_steps = (raw.get("training") or {}).get("max_steps")
        # mlruns/<experiment_id>/<run_id>/artifacts/config/<file>
        candidates.append((path.stat().st_mtime, path, path.parents[2].name, max_steps))
    if not candidates:
        return None
    matching = [
        c for c in candidates if trained_steps is not None and c[3] == trained_steps
    ]
    pool = sorted(matching or candidates, key=lambda c: c[0])
    if len(pool) > 1:
        logger.warning(
            "{} MLflow effective configs match {!r}; using the most recent (run {})",
            len(pool),
            experiment_name,
            pool[-1][2],
        )
    return pool[-1][1], pool[-1][2]


def _load_run_hyperparams(
    scenario: str | None,
    repo_root: Path,
    eval_dir: Path,
    experiment_name: str | None = None,
    trained_steps: int | None = None,
) -> dict | None:
    """Hyperparameters the evaluated run was trained with.

    In order: the config MLflow logged for the evaluated checkpoint's own run id;
    the effective config training saved beside its checkpoints; the
    effective config MLflow logged for the experiment (the only record for runs
    trained before the first existed); the scenario train.yaml as it is now,
    which can differ from what ran. ``hyperparams_source`` records which.
    """
    run_id = _evaluated_run_id(eval_dir)
    if run_id:
        logged = _mlflow_config_for_run(run_id, repo_root)
        raw = _read_yaml(logged) if logged else None
        if raw is not None:
            hyperparams = _hyperparams_from_config(raw)
            hyperparams["hyperparams_source"] = f"mlflow_effective_config:{run_id}"
            return hyperparams
    effective = _effective_config_path(eval_dir)
    raw = _read_yaml(effective) if effective is not None else None
    if raw is not None:
        hyperparams = _hyperparams_from_config(raw)
        hyperparams["hyperparams_source"] = str(effective)
        return hyperparams
    if experiment_name:
        found = _find_mlflow_effective_config(experiment_name, repo_root, trained_steps)
        if found is not None:
            path, run_id = found
            raw = _read_yaml(path)
            if raw is not None:
                hyperparams = _hyperparams_from_config(raw)
                hyperparams["hyperparams_source"] = f"mlflow_effective_config:{run_id}"
                return hyperparams
    hyperparams = _load_scenario_hyperparams(scenario, repo_root)
    if hyperparams is not None:
        logger.warning(
            "no {} for the evaluated run; hyperparams come from the current "
            "scenario train.yaml and miss any launch-time overrides",
            _EFFECTIVE_CONFIG_FILE,
        )
        hyperparams["hyperparams_source"] = "scenario_train_yaml"
    return hyperparams


def _load_scenario_hyperparams(scenario: str | None, repo_root: Path) -> dict | None:
    """Extract training hyperparameters from the scenario train.yaml.

    Returns a flat dict of the key parameters used in the main experiment table,
    or None if the YAML cannot be found or read.
    """
    if scenario is None:
        return None
    yaml_path = repo_root / "src" / "configs" / "scenarios" / scenario / "train.yaml"
    raw = _read_yaml(yaml_path)
    return None if raw is None else _hyperparams_from_config(raw)


def _hyperparams_from_config(raw: dict) -> dict:
    """Flat dict of the key parameters used in the main experiment table."""
    training = raw.get("training", {})
    env = raw.get("env", {})
    network = raw.get("network", {})
    data = raw.get("data", {})

    # TD3-specific knobs live in a nested `training.td3` block in the scenario
    # schema; older/other configs put them flat under `training`. Prefer the
    # nested value and fall back to the flat one so neither layout returns None.
    algorithm = str(training.get("algorithm", "")).lower()
    algo_block = training.get(algorithm) or {}
    # DDPG has no block of its own: its trainer reads the exploration noise
    # from training.td3 (#1098). The TD3-only knobs stay null for DDPG.
    td3_block = training.get("td3") or {}

    def _algo_param(key: str) -> object:
        nested = algo_block.get(key)
        return nested if nested is not None else training.get(key)

    def _exploration_noise_std() -> object:
        value = _algo_param("exploration_noise_std")
        if value is None and algorithm == "ddpg":
            value = td3_block.get("exploration_noise_std")
        return value

    return {
        "algorithm": training.get("algorithm"),
        "actor_hidden_dims": network.get("actor_hidden_dims"),
        "value_hidden_dims": network.get("value_hidden_dims"),
        "actor_lr": training.get("actor_lr"),
        "value_lr": training.get("value_lr"),
        "actor_weight_decay": training.get("actor_weight_decay"),
        "value_weight_decay": training.get("value_weight_decay"),
        "loss_function": training.get("loss_function"),
        "gamma": training.get("gamma"),
        "tau": training.get("tau"),
        "policy_delay": _algo_param("policy_delay"),
        "policy_noise": _algo_param("policy_noise"),
        "noise_clip": _algo_param("noise_clip"),
        "exploration_noise_std": _exploration_noise_std(),
        "max_steps": training.get("max_steps"),
        "init_rand_steps": training.get("init_rand_steps"),
        "frames_per_batch": training.get("frames_per_batch"),
        "optim_steps_per_batch": training.get("optim_steps_per_batch"),
        "sample_size": training.get("sample_size"),
        "buffer_size": training.get("buffer_size"),
        "reward_type": env.get("reward_type"),
        "reward_eta": env.get("reward_eta"),
        "trading_fees": env.get("trading_fees"),
        "streaming_episode_length": env.get("streaming_episode_length"),
        "train_size": data.get("train_size"),
    }


def _resolve_eval_dir(
    scenario: str | None, output_dir: Path | None, repo_root: Path
) -> tuple[Path, Path]:
    """Return (primary_eval_dir, fallback_eval_dir) for locating results.json.

    Primary:  logs/{last_component_of_scenario}  (evaluate CLI --output)
    Fallback: logs/{scenario_with_slashes_as_underscores}  (training log dir)
    """
    if output_dir is None:
        assert scenario is not None
        log_name = scenario.split("/")[-1]
        primary = repo_root / EXPERIMENT_OUTPUT_DIR / log_name
        fallback = repo_root / EXPERIMENT_OUTPUT_DIR / scenario.replace("/", "_")
    else:
        primary = output_dir.resolve()
        fallback = primary
    return primary, fallback


def _newer_checkpoint(
    results_file: Path, evaluated_checkpoint: Path | None = None
) -> Path | None:
    """Return the newest checkpoint when it is newer than ``results.json``.

    Args:
        results_file: The results.json being exported.
        evaluated_checkpoint: The checkpoint evaluate recorded as scored. Its
            directory is searched too, since ``evaluate --output`` may write
            to a directory that holds no checkpoints, where the check could
            never fire (#1584).

    Returns:
        The newest checkpoint if it postdates ``results_file``, else None.
    """
    checkpoints = list(results_file.parent.rglob("*_checkpoint*.pt"))
    if evaluated_checkpoint is not None and evaluated_checkpoint.exists():
        # Training writes later checkpoints beside the evaluated one.
        checkpoints += evaluated_checkpoint.parent.glob("*_checkpoint*.pt")
    if not checkpoints:
        return None
    newest = max(checkpoints, key=lambda path: path.stat().st_mtime_ns)
    return (
        newest if newest.stat().st_mtime_ns > results_file.stat().st_mtime_ns else None
    )


_CHECKPOINT_STEP_RE = re.compile(r"_checkpoint_step_(\d+)\.pt$")


def _trained_steps_from_checkpoints(eval_dir: Path) -> int | None:
    """Highest ``_checkpoint_step_N.pt`` in ``eval_dir``, i.e. steps actually run.

    ``training.max_steps`` in the scenario YAML is the *requested* budget. A run
    launched with a `--config-override training.max_steps=...` — how the H2/H3/H4
    sweeps were run at 500k against configs that still say 3,000,000 — leaves no
    trace in the YAML, so exporting the YAML value alone publishes a budget the
    run never used (#797). Checkpoint filenames are written by the training loop
    itself and are the one on-disk record of how far it actually got.

    Returns None when no step-stamped checkpoint exists, in which case callers
    keep the configured value rather than guessing.
    """
    steps = [
        int(m.group(1))
        for path in eval_dir.rglob("*_checkpoint_step_*.pt")
        if (m := _CHECKPOINT_STEP_RE.search(path.name))
    ]
    return max(steps) if steps else None


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export evaluate CLI output into a thesis result snapshot.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "scenario",
        nargs="?",
        help=(
            "Config scenario path (e.g. pooled/td3_hft_lob_state_space_pooled_streaming_selected_dsr). "
            "The eval output dir is inferred as logs/<last-component-of-scenario> "
            "unless --input is given; the scenario also supplies hyperparams.json."
        ),
    )
    p.add_argument(
        "--input",
        type=Path,
        metavar="DIR",
        help="Explicit path to the directory written by evaluate (contains results.json).",
    )
    p.add_argument(
        "--experiment-name",
        metavar="NAME",
        help=(
            "Override the thesis experiment name written to thesis/qmd/results/. "
            "Defaults to scenario with '/' replaced by '_'."
        ),
    )
    p.add_argument(
        "--plots-dir",
        type=Path,
        metavar="DIR",
        help=(
            "Additional directory to scan for plots. "
            "Checked before the default eval_results/ fallback."
        ),
    )
    p.add_argument(
        "--thesis-results-root",
        type=Path,
        metavar="DIR",
        help="Override the thesis/qmd/results root directory.",
    )
    p.add_argument(
        "--allow-split-fallback",
        action="store_true",
        help=(
            "Publish val- or train-split metrics when no test split exists. "
            "Off by default: the thesis presents these snapshots as "
            "out-of-sample results, so a substituted split must be deliberate."
        ),
    )
    p.add_argument(
        "--allow-stale-results",
        action="store_true",
        help=(
            "Export even when results.json predates a checkpoint in its directory. "
            "Use only for a deliberate historical-checkpoint export."
        ),
    )
    p.add_argument(
        "--allow-training-results",
        action="store_true",
        help=(
            "Export a results.json written by training's final evaluation "
            "rather than by the evaluate command. Off by default: it is one "
            "pooled series, not the per-symbol evaluation the other snapshots hold."
        ),
    )
    p.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    args = p.parse_args(rename_options(sys.argv[1:], _RENAMED))
    if args.scenario is None and args.input is None:
        p.error("give a scenario, --input DIR, or both")
    return args


def _canonical_scenario(scenario: str) -> str:
    """Return ``scenario`` relative to ``src/configs/scenarios`` (``pooled/foo``).

    The eval dir, snapshot name and hyperparams path are all derived from the
    scenario string, so a path form (``src/configs/scenarios/pooled/foo/``, or
    its ``train.yaml``) exported to ``src_configs_scenarios_pooled_foo`` and
    found no hyperparams, and a trailing slash made the eval dir the whole
    output tree (#1477). Normalizing once keeps every derivation on the form
    the other exporters use (trading_rl.config.scenario_experiment_name).
    """
    parts = list(Path(scenario).parts)
    if "scenarios" in parts:
        parts = parts[len(parts) - parts[::-1].index("scenarios") :]
    if parts and parts[-1].endswith((".yaml", ".yml")):
        parts = parts[:-1]
    return "/".join(parts) if parts else scenario.strip("/")


def main() -> int:
    args = _parse_args()
    if args.scenario:
        args.scenario = _canonical_scenario(args.scenario)

    env_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    if env_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        env_level = "INFO"
    level = "DEBUG" if args.verbose else env_level
    setup_logging(level=level)
    os.environ["LOG_LEVEL"] = level

    repo_root = _repo_root()

    # --------------------------------------------------------------------------
    # Resolve directories and experiment name
    # --------------------------------------------------------------------------
    primary_dir, fallback_dir = _resolve_eval_dir(args.scenario, args.input, repo_root)

    if args.experiment_name:
        experiment_name = args.experiment_name
    elif args.scenario:
        experiment_name = args.scenario.replace("/", "_")
    else:
        assert args.input is not None
        experiment_name = primary_dir.name

    logger.info(
        "exporting scenario={} experiment={}",
        args.scenario or args.input,
        experiment_name,
    )

    # --------------------------------------------------------------------------
    # Locate results.json
    # --------------------------------------------------------------------------
    results_file: Path | None = None
    group, is_sweep = _results_group((primary_dir, fallback_dir))
    sweep_files = group if is_sweep else []
    if sweep_files:
        # Everything a single-run export reads (plots, benchmark tables,
        # hyperparams, per-symbol entries) comes from one reference seed, so
        # those fields stay mutually consistent; the other seeds contribute
        # only their metrics to the seed-distribution block.
        results_file = sweep_files[0]
        eval_dir = results_file.parent
        logger.info(
            "seed sweep of {} seed(s) in {}; reference seed {}",
            len(sweep_files),
            eval_dir.parent,
            seed_label(results_file),
        )
    elif group:
        results_file = group[0]
        eval_dir = results_file.parent

    if results_file is None:
        logger.error("results.json not found")
        logger.error("  checked: {}", primary_dir / "results.json")
        if fallback_dir != primary_dir:
            logger.error("  checked: {}", fallback_dir / "results.json")
        logger.error(
            "run evaluate first:  uv run python src/cli.py evaluate {} "
            "--output {} --only metrics --only benchmarks --only plots",
            args.scenario or args.input,
            primary_dir,
        )
        return EXIT_NO_RESULTS

    logger.info("reading results from {}", results_file)

    newer_checkpoint = _newer_checkpoint(results_file, _evaluated_checkpoint(eval_dir))
    if newer_checkpoint is not None:
        results_time = datetime.fromtimestamp(
            results_file.stat().st_mtime, UTC
        ).isoformat()
        checkpoint_time = datetime.fromtimestamp(
            newer_checkpoint.stat().st_mtime, UTC
        ).isoformat()
        if not args.allow_stale_results:
            logger.error("results.json predates a checkpoint; refusing stale export")
            logger.error("  results: {} ({})", results_file, results_time)
            logger.error("  checkpoint: {} ({})", newer_checkpoint, checkpoint_time)
            logger.error(
                "re-run evaluate for the current checkpoint, or pass "
                "--allow-stale-results for a deliberate historical export"
            )
            return 1
        logger.warning(
            "exporting stale results by explicit override: results={} ({}) "
            "newer_checkpoint={} ({})",
            results_file,
            results_time,
            newer_checkpoint,
            checkpoint_time,
        )

    results_generator = (load_asset_meta(results_file) or {}).get("generator")
    from_training = results_generator == _TRAINING_RESULTS_GENERATOR
    if from_training:
        if not args.allow_training_results:
            logger.error(
                "results.json in {} was written by training ({}), not by evaluate; "
                "refusing to export it as an evaluation snapshot",
                eval_dir,
                results_generator,
            )
            logger.error(
                "run evaluate first:  uv run python src/cli.py evaluate {} "
                "--output {} --per-symbol, or pass --allow-training-results",
                args.scenario or args.input,
                primary_dir,
            )
            return 1
        logger.warning(
            "exporting training-written results.json by explicit override: it is "
            "one pooled series and NOT comparable with per-symbol evaluate snapshots"
        )

    try:
        results = _load_results_json(results_file)
    except json.JSONDecodeError as e:
        logger.error("failed to parse results.json: {}", e)
        return 1

    # --------------------------------------------------------------------------
    # Aggregate metrics across test splits
    # --------------------------------------------------------------------------
    metrics, source_split, source_keys = _aggregate_split_metrics(results)
    if not metrics:
        # `evaluate --only plots|benchmarks|stats` leaves entries without a
        # metrics dict. Publishing {} would overwrite a good snapshot and still
        # count as a successful export, so refuse before touching snapshot_dir.
        logger.error(
            "no metrics in {}; refusing to overwrite the thesis snapshot",
            results_file,
        )
        logger.error(
            "re-run evaluate with metrics:  uv run python src/cli.py evaluate {} "
            "--output {} --per-symbol",
            args.scenario or args.input,
            primary_dir,
        )
        return 1
    else:
        logger.info(
            "aggregated {} metrics from {} {!r} entr{} ({})",
            len(metrics),
            len(source_keys),
            source_split,
            "y" if len(source_keys) == 1 else "ies",
            ", ".join(source_keys),
        )

    if source_split is not None and source_split != "test":
        if not args.allow_split_fallback:
            logger.error(
                "results.json has no 'test' entry; the best available split is {!r} ({}).",
                source_split,
                ", ".join(source_keys),
            )
            logger.error(
                "refusing to publish {}-split numbers as the out-of-sample thesis "
                "snapshot for {!r}.",
                source_split,
                experiment_name,
            )
            logger.error(
                "produce a test split first:  uv run python src/cli.py evaluate {} "
                "--output {} --per-symbol",
                args.scenario or args.input,
                primary_dir,
            )
            logger.error("or pass --allow-split-fallback to publish it deliberately.")
            return 1
        logger.warning(
            "publishing {!r}-split metrics as the thesis snapshot for {!r} "
            "(--allow-split-fallback). These are NOT out-of-sample results.",
            source_split,
            experiment_name,
        )

    seed_distribution: dict | None = None
    if len(sweep_files) > 1 and source_split is not None:
        try:
            seed_distribution = _seed_distribution(
                sweep_files,
                source_split,
                source_keys,
                allow_stale=args.allow_stale_results,
                allow_training=args.allow_training_results,
            )
        except SeedSweepError as exc:
            logger.error("{}; refusing to export the seed sweep", exc)
            return 1

    # Provenance travels with the numbers so downstream readers can tell which
    # split produced them. Consumers address metrics by explicit key, so the
    # extra entries are inert for the result tables.
    if metrics:
        metrics["__source_split__"] = source_split
        metrics["__source_keys__"] = source_keys
        # _aggregate_split_metrics collapses the per-symbol splits into one
        # unweighted mean, so the exported snapshot held only pooled numbers.
        # Table 5 needs the splits intact: locally it fell through to
        # logs/<scenario>/results.json and rendered, but logs/ is gitignored,
        # so on CI the loader found nothing and the table printed "No
        # per-instrument Hypothesis 1 results available". Carry the raw
        # per-symbol entries alongside the aggregate; they are addressed by
        # explicit key, so they are inert for every other consumer.
        # Built from source_keys, not a prefix scan: when a pooled entry and
        # per-symbol entries coexist the pooled one is exported, and stashing
        # the per-symbol entries beside it made Table 4's benchmark rows and
        # Table 5 describe different rollouts than the headline row (#1473).
        per_symbol = {
            key: results[key]
            for key in source_keys
            if key != source_split and isinstance(results.get(key), dict)
        }
        if per_symbol:
            metrics["__per_symbol__"] = per_symbol
        # Added only for a real sweep, so a single-run snapshot is unchanged.
        # The fields above stay the reference seed's: Table 4 reads the seed
        # mean and spread from this block, the benchmark rows and Table 5 keep
        # reading the one rollout the plots and benchmark tables come from.
        if seed_distribution is not None:
            metrics[SEED_DISTRIBUTION_KEY] = seed_distribution

    # --------------------------------------------------------------------------
    # Find plots
    # --------------------------------------------------------------------------
    plot_search_dirs: list[Path] = [eval_dir]
    if args.plots_dir:
        plot_search_dirs.insert(0, args.plots_dir.resolve())
    # The shared eval_results/ directory is not searched: it holds whichever
    # scenario was evaluated last, and three snapshots got the same scenario's
    # plots from it. per_symbol/<SYM>/ is not searched either: the first
    # symbol in sort order (AAPL) would stand, unlabelled, for a scenario whose
    # metrics are the mean over every symbol.

    evaluated = _evaluated_checkpoint(eval_dir)
    plots = _find_plots(
        plot_search_dirs,
        not_before=(
            evaluated.stat().st_mtime
            if evaluated is not None and evaluated.exists()
            else None
        ),
    )
    if plots:
        logger.info("found plots: {}", list(plots))
    elif any((eval_dir / "per_symbol").glob("*/test_*_plot.png")):
        logger.warning(
            "only per-symbol plots exist under {}; not exporting one symbol's "
            "plots as the scenario's evaluation figures",
            eval_dir / "per_symbol",
        )
    else:
        logger.warning(
            "no plots found — run evaluate without --only to include them: "
            "uv run python src/cli.py evaluate {}",
            args.scenario or args.input,
        )

    benchmark_table, benchmark_split = _load_benchmark_table(
        eval_dir,
        include_training_tables=from_training,
        source_split=source_split,
        source_keys=source_keys,
    )
    if (
        benchmark_table is not None
        and benchmark_split != "test"
        and not args.allow_split_fallback
    ):
        # H5 is evaluated for metrics only, so its directories hold just the
        # train/val tables left by training. The metrics are still exportable.
        logger.warning(
            "benchmark tables in {} are {!r}-split; leaving them out because they "
            "are not the out-of-sample comparison. Evaluate with --per-symbol and "
            "benchmarks, or pass --allow-split-fallback, to include them.",
            eval_dir,
            benchmark_split,
        )
        benchmark_table = None

    # --------------------------------------------------------------------------
    # Write thesis snapshot
    # --------------------------------------------------------------------------
    thesis_results_root = (
        args.thesis_results_root.resolve()
        if args.thesis_results_root
        else repo_root / "thesis" / "qmd" / "results"
    )
    experiment_dir = thesis_results_root / experiment_name
    snapshot_dir = experiment_dir / "latest_finished"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(UTC).isoformat()
    # The eval CLI wrote results.json when the rollout finished; that mtime is
    # the only real run timing this script can see. Do not synthesise a run
    # start time or a FINISHED status we cannot verify (experiment-audit #11).
    results_mtime = datetime.fromtimestamp(
        results_file.stat().st_mtime, UTC
    ).isoformat()

    _write_json(snapshot_dir / "evaluation_report.json", metrics)

    # Written fresh every time: run.json lists both as this run's files, and a
    # copy kept from an older MLflow export would mix two runs' provenance.
    # The evaluate CLI has nothing to put in them, hence {}.
    _write_json(snapshot_dir / "params.json", {})
    _write_json(snapshot_dir / "latest_metrics.json", {})

    # The directory may also hold a longer run than the evaluated one.
    trained_steps = evaluated_steps(eval_dir)
    if trained_steps is None:
        trained_steps = _trained_steps_from_checkpoints(eval_dir)
    hyperparams = _load_run_hyperparams(
        args.scenario, repo_root, eval_dir, experiment_name, trained_steps
    )
    hyperparams_file: str | None = None
    if hyperparams is not None:
        # max_steps from the YAML is the requested budget; a launch-time
        # override leaves no trace there. Record what the run actually reached
        # so the snapshot cannot contradict the prose (#797).
        hyperparams["max_steps_configured"] = hyperparams.get("max_steps")
        hyperparams["trained_steps"] = trained_steps
        if trained_steps is not None:
            hyperparams["max_steps"] = trained_steps
            if hyperparams["max_steps_configured"] not in (None, trained_steps):
                logger.warning(
                    "trained steps ({}) differ from the configured max_steps ({}): "
                    "the run was launched with an override. Exporting the trained "
                    "value; max_steps_configured keeps the YAML figure.",
                    trained_steps,
                    hyperparams["max_steps_configured"],
                )
        _write_json(snapshot_dir / "hyperparams.json", hyperparams)
        hyperparams_file = "hyperparams.json"
        logger.info("exported hyperparams from {}", hyperparams["hyperparams_source"])
    else:
        # The macro script reads hyperparams.json directly, so one left by an
        # earlier export would outlive this run unnoticed.
        (snapshot_dir / "hyperparams.json").unlink(missing_ok=True)
        logger.warning(
            "no effective config or scenario train.yaml to read; hyperparams.json "
            "not exported (pass the scenario alongside --input)"
        )

    plot_relpaths = _copy_plots(plots, snapshot_dir) if plots else {}

    statistical_tests = _load_statistical_tests(results, source_split)
    statistical_tests_file: str | None = None
    if benchmark_table is not None:
        if benchmark_split != source_split:
            logger.warning(
                "benchmark table split {!r} does not match the metrics split {!r} — "
                "the comparison table and the metric row describe different data.",
                benchmark_split,
                source_split,
            )
        # An `evaluate --only metrics` re-run leaves the previous evaluation's
        # benchmark tables in place; their Strategy row is the old agent, so
        # disagreement with the metric row means the table is stale.
        stale_keys = _strategy_row_mismatches(benchmark_table, metrics)
        if stale_keys:
            logger.warning(
                "benchmark table Strategy row disagrees with the exported metrics "
                "on {} — the benchmark tables in {} are likely left from an "
                "earlier evaluation; re-run evaluate with benchmarks.",
                ", ".join(stale_keys),
                eval_dir,
            )
        benchmark_table["__source_split__"] = benchmark_split
        _write_json(snapshot_dir / "statistical_tests.json", benchmark_table)
        statistical_tests_file = "statistical_tests.json"
        n_rows = len(benchmark_table.get("benchmark_comparison_table", []))
        logger.info(
            "benchmark table: {} strategies from {!r} split", n_rows, benchmark_split
        )
    if statistical_tests is not None:
        # The benchmark rows stay embedded: the thesis formatter reads them here.
        if benchmark_table is not None:
            statistical_tests["benchmark_comparison_table"] = benchmark_table.get(
                "benchmark_comparison_table", []
            )
        _write_json(snapshot_dir / "statistical_tests.json", statistical_tests)
        statistical_tests_file = "statistical_tests.json"
        logger.info(
            "statistical tests: {} baseline comparisons from {} entries",
            len(statistical_tests["baselines"]),
            len(statistical_tests["__source_keys__"]),
        )
    elif benchmark_table is None:
        # A table from an earlier export would otherwise sit beside new metrics.
        (snapshot_dir / "statistical_tests.json").unlink(missing_ok=True)

    source_type = "training_final_eval" if from_training else "evaluate_cli"
    # The MLflow run is known only when its logged effective config supplied
    # the hyperparameters; record it so the snapshot traces back to it (#816).
    source = (hyperparams or {}).get("hyperparams_source") or ""
    mlflow_prefix = "mlflow_effective_config:"
    source_run_id = (
        source[len(mlflow_prefix) :] if source.startswith(mlflow_prefix) else None
    )
    run_json: dict = {
        "run_id": source_run_id,
        "run_name": experiment_name,
        # Not "FINISHED": this script exports an evaluate-CLI results file and
        # has no way to confirm the training run completed. start_time is
        # unknown; end_time is when results.json was written (experiment-audit #11).
        "status": "EXPORTED",
        "start_time": None,
        "end_time": results_mtime,
        "artifact_uri": None,
        "experiment_name": experiment_name,
        "experiment_id": None,
        "source": {
            "type": source_type,
            "results_generator": results_generator,
            "eval_output_dir": str(eval_dir),
            "results_file": str(results_file),
            "results_file_mtime_utc": results_mtime,
            "exported_at_utc": now,
        },
        "files": {
            "params": "params.json",
            "latest_metrics": "latest_metrics.json",
            "evaluation_report": "evaluation_report.json",
            "statistical_tests": statistical_tests_file,
            "hyperparams": hyperparams_file,
        },
        "evaluation_plots": plot_relpaths,
        "per_symbol_results": _per_symbol_summary(results),
    }
    if seed_distribution is not None:
        run_json["seed_sweep"] = {
            "n_seeds": seed_distribution["n_seeds"],
            "seeds": seed_distribution["seeds"],
            "reference_seed": seed_distribution["reference_seed"],
            "results_files": [str(path) for path in sweep_files],
        }
    _write_json(snapshot_dir / "run.json", run_json)

    manifest: dict = {
        "schema_version": 1,
        "experiment_name": experiment_name,
        "exported_at_utc": now,
        "source": {
            "type": source_type,
            "eval_output_dir": str(eval_dir),
        },
        "files": {},
        "runs": {
            "latest_running": None,
            "latest_finished": "latest_finished/run.json",
        },
    }
    _write_json(experiment_dir / "manifest.json", manifest)

    logger.info(
        "exported thesis snapshot  experiment={}  location={}",
        experiment_name,
        snapshot_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
