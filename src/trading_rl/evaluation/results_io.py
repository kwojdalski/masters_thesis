"""Shared results.json split resolution for the hypothesis report scripts.

Every scenario writes one results.json. Its layout depends on how the evaluate
step ran: a pooled run stores a single ``<split>`` entry, while a --per-symbol
run stores one ``<split>_<SYMBOL>`` entry per instrument and no pooled entry.

The report scripts previously resolved a split by trying the exact key and then
falling through to the first ``<split>_*`` key in JSON order. With --per-symbol
runs that silently returned AAPL alone, labelled as the scenario result, and it
mixed bases inside one table whenever only some arms had a pooled entry (#668).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

from trading_rl.evaluation.asset_meta import load_asset_meta

# "generator" of the .meta.json sidecar of a results.json written by training.
_TRAINING_RESULTS_GENERATOR = "pipeline/experiment_runner.py"

# Written by run_multiple_experiments into the sweep's base log dir. Seed dirs
# from earlier sweeps are never deleted (they hold checkpoints), so without this
# list a 3-seed rerun would be averaged together with an older 5-seed sweep.
SEED_SWEEP_MANIFEST = "seed_sweep.json"


def latest_sweep_seed_files(directory: Path) -> list[Path]:
    """``seed_*/results.json`` files of the most recent sweep in ``directory``.

    Uses the sweep manifest when present; directories written before the
    manifest existed fall back to every ``seed_*`` result. A manifest that
    exists but cannot be read raises: falling back would average stale seeds
    from an earlier sweep in as current (#2015).
    """
    files = sorted(directory.glob("seed_*/results.json"))
    manifest = directory / SEED_SWEEP_MANIFEST
    if not files or not manifest.exists():
        return files
    try:
        seeds = json.loads(manifest.read_text())["seeds"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"malformed seed sweep manifest {manifest}: {exc!r}") from exc
    if not isinstance(seeds, list):
        raise ValueError(f"malformed seed sweep manifest {manifest}: seeds={seeds!r}")
    wanted = {f"seed_{seed}" for seed in seeds}
    return [f for f in files if f.parent.name in wanted]


class SplitEntry(NamedTuple):
    """One split's results entry plus the provenance it was derived from.

    ``kind`` is "pooled", "per_symbol", "training" (the bare entry of a
    training-written results.json, which covers only the first evaluated file,
    not a pooled series, #1373), "mixed" when the seeds averaged by
    :func:`load_run_entry` were resolved on different bases (#1585), or ""
    when nothing was found.
    ``symbols`` lists the instruments averaged for a per-symbol entry; for a
    mixed entry it lists the distinct per-seed basis labels.
    ``n_seeds`` counts the runs averaged by :func:`load_run_entry`.
    """

    entry: dict[str, Any]
    kind: str
    symbols: list[str]
    n_seeds: int = 1

    @property
    def label(self) -> str:
        """Short provenance label for a table cell."""
        seeds = f", {self.n_seeds} seeds" if self.n_seeds > 1 else ""
        return self._basis_label + seeds

    @property
    def _basis_label(self) -> str:
        if self.kind == "pooled":
            return "pooled"
        if self.kind == "training":
            return "train-eval (first file)"
        if self.kind == "mixed":
            return f"mixed seeds ({'; '.join(self.symbols)})"
        if self.kind == "per_symbol":
            if len(self.symbols) == 1:
                return self.symbols[0]
            return f"mean({len(self.symbols)})"
        return "—"

    @property
    def key(self) -> str:
        """Comparison key: two rows are comparable only when these match."""
        if self.kind in ("per_symbol", "mixed"):
            return f"{self.kind}:" + ",".join(self.symbols)
        return self.kind


def _mean_numeric(entries: list[Any], *, require_all: bool = False) -> Any:
    """Recursively average a list of identically-shaped metric structures.

    Numeric leaves are averaged over the finite values; non-numeric leaves
    (labels, provenance strings) keep the first non-null value; a leaf with
    only non-finite numbers has no mean and is None. Nested dicts
    are walked so an entry's ``benchmarks`` sub-tree is averaged alongside its
    ``metrics``.

    Parameters
    ----------
    entries : list
        Structures to average.
    require_all : bool, default False
        When True, a numeric leaf is averaged only if every entry carries a
        finite value for it, and is dropped otherwise. Per-symbol means use
        this so a row labelled as the mean of N symbols never holds the mean
        of a finite subset (#1320).
    """
    if not entries:
        return None
    if any(isinstance(e, dict) for e in entries):
        dicts = [e for e in entries if isinstance(e, dict)]
        merged: dict[str, Any] = {}
        for key in {k for d in dicts for k in d}:
            if require_all:
                # Keep one slot per entry: an entry lacking the key must count
                # against the leaf, not silently shrink the denominator.
                children = [
                    e.get(key) if isinstance(e, dict) else None for e in entries
                ]
            else:
                children = [d[key] for d in dicts if key in d]
            value = _mean_numeric(children, require_all=require_all)
            if value is not None:
                merged[key] = value
        return merged
    numbers = [
        float(e)
        for e in entries
        if isinstance(e, int | float) and not isinstance(e, bool) and math.isfinite(e)
    ]
    if numbers:
        if require_all and len(numbers) < len(entries):
            return None
        total = sum(numbers)
        if math.isinf(total):
            # Dividing first avoids the overflow; only then, to keep usual bits.
            return sum(x / len(numbers) for x in numbers)
        return total / len(numbers)
    non_null = [
        e
        for e in entries
        if e is not None and not (isinstance(e, float) and not math.isfinite(e))
    ]
    return non_null[0] if non_null else None


def _has_metrics(entry: object) -> bool:
    """Return True when ``entry`` is a split entry with a metrics dict."""
    return isinstance(entry, dict) and isinstance(entry.get("metrics"), dict)


def _per_symbol_entries(
    data: dict[str, Any], split: str
) -> list[tuple[str, dict[str, Any]]]:
    """``(symbol, entry)`` pairs of the ``<split>_<SYMBOL>`` entries with metrics."""
    prefix = f"{split}_"
    by_symbol: dict[str, dict[str, Any]] = {}
    for key, entry in data.items():
        if not key.startswith(prefix) or not _has_metrics(entry):
            continue
        # Training writes "<split>__SYM", evaluate writes "<split>_SYM"; both
        # must name the same symbol or basis_warning flags comparable rows.
        # When both exist evaluate wins, so no symbol is averaged twice (#2008).
        symbol = key[len(prefix) :].lstrip("_")
        if symbol not in by_symbol or key == f"{prefix}{symbol}":
            by_symbol[symbol] = entry
    return list(by_symbol.items())


def raw_split_entries(
    results_json: Path, split: str
) -> list[tuple[str, dict[str, Any]]]:
    """Entries :func:`load_split_entry` resolves a split from, before averaging.

    Returns ``[("", pooled_entry)]`` when a pooled entry with metrics exists,
    otherwise one ``(symbol, entry)`` pair per per-symbol entry, sorted by
    symbol. Callers use this to tell which instrument lacks a sub-tree that
    the averaged entry dropped (#1977).
    """
    try:
        with results_json.open() as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(data, dict):
        return []
    pooled = data.get(split)
    if _has_metrics(pooled):
        return [("", pooled)]
    return sorted(_per_symbol_entries(data, split), key=lambda pair: pair[0])


def load_split_entry(results_json: Path, split: str) -> SplitEntry:
    """Resolve one split from a results.json, averaging per-symbol entries.

    A pooled ``<split>`` entry wins when present. Otherwise every
    ``<split>_<SYMBOL>`` entry is averaged equally, which is the right weighting
    for an agent trained on the pooled symbol set. Picking whichever symbol
    happened to be serialised first is never correct: on the H3 arms the
    per-symbol total returns straddle zero, so that choice decided the sign of
    the reported result.
    """
    if not results_json.exists():
        return SplitEntry({}, "", [])
    try:
        with results_json.open() as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return SplitEntry({}, "", [])

    # An entry counts only when it carries a metrics dict, matching
    # export_eval_to_thesis._split_entries: `evaluate --only plots` merged into
    # a results.json with per-symbol entries leaves a metrics-less pooled
    # entry, which won here and gave the reports empty rows while the thesis
    # snapshot averaged the per-symbol metrics (#1476).
    pooled = data.get(split)
    if _has_metrics(pooled):
        generator = (load_asset_meta(results_json) or {}).get("generator")
        kind = "training" if generator == _TRAINING_RESULTS_GENERATOR else "pooled"
        return SplitEntry(pooled, kind, [])

    per_symbol = _per_symbol_entries(data, split)
    if not per_symbol:
        return SplitEntry({}, "", [])

    symbols = sorted(symbol for symbol, _ in per_symbol)
    if len(per_symbol) == 1:
        return SplitEntry(per_symbol[0][1], "per_symbol", symbols)
    averaged = _mean_numeric([entry for _, entry in per_symbol], require_all=True)
    return SplitEntry(averaged or {}, "per_symbol", symbols)


def seed_result_files(log_dir: Path, split: str | None = None) -> list[Path]:
    """Results files of the latest evaluation of a scenario.

    Multi-trial training writes one ``seed_<N>`` directory per seed beside a
    single run's results.json, and plain ``cli.py train`` prefixes the directory
    with the scenario group. Whichever set was written last is returned whole;
    seed dirs left over from an earlier sweep are excluded via the sweep
    manifest.

    With ``split`` set, rank each group by the newest file holding that split.
    This keeps updates to other splits from changing the selected group.
    """
    groups = [
        files
        for directory in (log_dir, log_dir.with_name(f"pooled_{log_dir.name}"))
        for files in (
            latest_sweep_seed_files(directory),
            sorted(directory.glob("results.json")),
        )
        if files
    ]
    ranked = []
    for files in groups:
        relevant = [
            path
            for path in files
            if split is None or load_split_entry(path, split).entry
        ]
        if relevant:
            ranked.append((max(path.stat().st_mtime for path in relevant), files))
    newest = max(ranked, key=lambda group: group[0], default=None)
    return newest[1] if newest is not None else []


def seeds_basis(entries: list[SplitEntry]) -> SplitEntry:
    """Return the basis shared by a scenario's seeds, or a "mixed" one.

    The first seed's provenance stands for all of them only when every seed
    was resolved the same way. A training-written seed (first file only)
    beside a per-symbol one (six-symbol mean) would otherwise be averaged and
    labelled as the first seed's basis, so ``basis_warning`` never saw the
    disagreement (#1585). The returned entry's ``entry`` is the first seed's;
    callers replace it with their average.
    """
    first = entries[0]
    if len({entry.key for entry in entries}) <= 1:
        return first
    bases = sorted({entry._basis_label for entry in entries})
    return SplitEntry(first.entry, "mixed", bases, first.n_seeds)


def seed_label(results_json: Path) -> str:
    """Seed label of a results.json: ``"42"`` for ``seed_42/results.json``.

    A results.json outside a ``seed_<N>`` directory is a single run and is
    labelled by its directory name.
    """
    name = results_json.parent.name
    return name.removeprefix("seed_") if name.startswith("seed_") else name


def seed_sort_key(label: str) -> tuple[int, int | str]:
    """Order seed labels numerically, so seed 100 follows seed 99, not seed 1."""
    return (0, int(label)) if label.lstrip("-").isdigit() else (1, label)


def load_seed_entries(log_dir: Path, split: str) -> list[tuple[str, SplitEntry]]:
    """Resolve a split for every run of the latest evaluation, one per seed.

    Returns ``(seed_label, entry)`` pairs in seed order, skipping runs without
    the split. A single run (no ``seed_*`` directories) yields one pair.
    """
    pairs = [
        (seed_label(path), load_split_entry(path, split))
        for path in seed_result_files(log_dir, split)
    ]
    pairs = [(label, entry) for label, entry in pairs if entry.entry]
    return sorted(pairs, key=lambda pair: seed_sort_key(pair[0]))


def _finite_number(value: object) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def metric_distribution(
    values: Sequence[object], confidence: float = 0.95
) -> dict[str, float | int | None]:
    """Summary statistics of one metric across seeds.

    Non-numeric and non-finite values are dropped, and ``n`` counts the values
    that remain, so a seed that produced no value for the metric is visible as
    ``n`` below the sweep's seed count rather than silently shrinking it.

    Parameters
    ----------
    values : sequence
        One value per seed.
    confidence : float, default 0.95
        Coverage of the two-sided Student-t interval for the mean.

    Returns
    -------
    dict
        ``n``, ``mean``, ``std`` (sample, ddof=1), ``min``, ``max``,
        ``ci_low`` and ``ci_high``. ``std`` and the interval are None for
        fewer than two values, since one seed says nothing about dispersion.
    """
    numbers = [n for n in (_finite_number(v) for v in values) if n is not None]
    n = len(numbers)
    result: dict[str, float | int | None] = {
        "n": n,
        "mean": None,
        "std": None,
        "min": None,
        "max": None,
        "ci_low": None,
        "ci_high": None,
    }
    if n == 0:
        return result
    mean = sum(numbers) / n
    result.update(mean=mean, min=min(numbers), max=max(numbers))
    if n < 2:
        return result
    # Deferred: scipy is only needed here, and the report scripts that import
    # this module for split resolution alone should not pay for loading it.
    from scipy import stats

    std = math.sqrt(sum((x - mean) ** 2 for x in numbers) / (n - 1))
    # A t rather than a normal quantile: with ten seeds the normal interval
    # would understate the uncertainty of the mean by about 15 percent.
    half_width = float(stats.t.ppf(0.5 + confidence / 2, n - 1)) * std / math.sqrt(n)
    result.update(std=std, ci_low=mean - half_width, ci_high=mean + half_width)
    return result


def summarize_seed_metrics(
    per_seed: dict[str, dict[str, Any]], confidence: float = 0.95
) -> dict[str, dict[str, float | int | None]]:
    """Per-metric :func:`metric_distribution` over ``{seed: {metric: value}}``.

    Only metrics that are numeric in at least one seed are summarized; labels
    and provenance strings have no distribution.
    """
    keys = sorted(
        {
            key
            for metrics in per_seed.values()
            for key, value in metrics.items()
            if _finite_number(value) is not None
        }
    )
    return {
        key: metric_distribution(
            [metrics.get(key) for metrics in per_seed.values()], confidence
        )
        for key in keys
    }


def load_run_entry(log_dir: Path, split: str) -> SplitEntry:
    """Resolve a split of a run directory, averaging over seeds when present.

    A numeric metric that is not finite in every seed is omitted from the
    averaged entry, so it reads as missing instead of as a subset mean.
    """
    entries = [entry for _, entry in load_seed_entries(log_dir, split)]
    if not entries:
        return SplitEntry({}, "", [])
    if len(entries) == 1:
        return entries[0]
    # A row labelled "N seeds" must hold the N-seed mean of every metric; a
    # metric missing in any seed is dropped rather than averaged over the
    # seeds that have it, the same rule as the per-symbol mean (#1752).
    averaged = _mean_numeric([entry.entry for entry in entries], require_all=True)
    return seeds_basis(entries)._replace(entry=averaged, n_seeds=len(entries))


def basis_warning(entries: list[SplitEntry]) -> str:
    """Return a warning when the rows in one table are not on a common basis.

    Empty string when every populated row shares a basis (or there is nothing
    to compare). A mixed table is the failure worth shouting about: the H5
    ladder had four arms reported on AAPL alone against one pooled arm, an
    apples-to-oranges comparison with nothing on screen to reveal it.
    """
    keys = {e.key for e in entries if e.kind}
    # A mixed row is not on one basis even when it is the only row.
    if len(keys) <= 1 and not any(e.kind == "mixed" for e in entries):
        return ""
    described = ", ".join(f"{e.label} ({e.key})" for e in entries if e.kind)
    return (
        "rows are not on a common basis and are NOT comparable: "
        f"{described}. Re-run the evaluate step so every scenario writes the "
        "same split layout."
    )
