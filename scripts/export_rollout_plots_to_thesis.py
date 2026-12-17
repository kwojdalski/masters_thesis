#!/usr/bin/env python3
"""Export downsampled evaluation rollout data into a thesis result snapshot.

The rollout parquets that Chapter 6's equity, reward and position figures are
drawn from live in the MLflow artifact store. Both ``mlflow.db`` and ``mlruns/``
are gitignored, so CI has neither and the figures fall back to a
"plot data not available" notice in the published PDF while rendering fine
locally.

This writes a committed copy under
``thesis/qmd/results/{experiment}/evaluation_plots/{split}/`` so the render
works with no MLflow at all. The full test-split rollout is 3.8 MB across four
frames, which is more than belongs in the repository, so the series are
downsampled on the way out. They are line charts over ~51,000 points per
series that are strided again before drawing, so a fraction of the points is
visually identical; the saving is roughly 25x.

Downsampling keeps the first and last row of every ``Run`` group. The final
point of the equity curve is the total return the results tables report, and a
plain stride would drop it whenever the series length is not a multiple of the
step.

Usage:
    # Pick the run automatically: the finished run of the experiment whose
    # plots come from the given checkpoint and cover the most observations.
    uv run python scripts/export_rollout_plots_to_thesis.py \\
        --experiment-name pooled_td3_hft_lob_state_space_pooled_streaming_selected_dsr \\
        --checkpoint-step 3000000

    # Or name the run directly.
    uv run python scripts/export_rollout_plots_to_thesis.py \\
        d7c200923b694f1c81e0ef7186ab0c00 \\
        --experiment-name pooled_td3_hft_lob_state_space_pooled_streaming_selected_dsr
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from cli.legacy import POSITIONAL, rename_options

_RENAMED = {"--run-id": POSITIONAL}


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "thesis" / "qmd" / "src"))

FRAMES = ("rewards", "actions", "actions_ma", "equity")
DEFAULT_STRIDE = 25


def _clear_previous_export(dest: Path) -> None:
    """Remove frames and sidecars left by an earlier export into ``dest``.

    The thesis reader picks the lexicographically latest timestamp prefix in
    the directory, so an older export with a later timestamp would be drawn in
    place of this one, and a frame missing from this export would be filled
    from it.
    """
    for pattern in ("*_data.parquet", "*_plot_meta.json"):
        for stale in dest.glob(pattern):
            stale.unlink()


def _clear_snapshot(dest_root: Path) -> None:
    """Remove every split's frames and the provenance left under ``dest_root``.

    Clearing only the splits being exported now is not enough: the reader
    prefers ``test/`` over ``val/`` and attributes whatever it finds to the
    run id in ``provenance.json``, so a ``val``-only export would caption an
    older run's ``test`` frames with this run's id.
    """
    if not dest_root.is_dir():
        return
    for split_dir in (p for p in dest_root.iterdir() if p.is_dir()):
        _clear_previous_export(split_dir)
    (dest_root / "provenance.json").unlink(missing_ok=True)


def _positive_int(value: str) -> int:
    """Argparse type for ``--stride``: a downsampling step must be at least 1.

    ``_downsample`` returns the frame unchanged for a stride below 2, so 0 or a
    negative value exported every row and recorded the bogus stride in
    ``provenance.json`` (#1782).
    """
    stride = int(value)
    if stride < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {stride}")
    return stride


def _downsample(df: pd.DataFrame, stride: int) -> pd.DataFrame:
    """Stride each Run series, always keeping its first and last row."""
    if stride <= 1 or df.empty:
        return df
    if "Run" not in df.columns:
        keep = set(range(0, len(df), stride)) | {0, len(df) - 1}
        return df.iloc[sorted(keep)].reset_index(drop=True)

    out = []
    for _, group in df.groupby("Run", sort=False):
        keep = set(range(0, len(group), stride)) | {0, len(group) - 1}
        out.append(group.iloc[sorted(keep)])
    return pd.concat(out).reset_index(drop=True)


def _split_meta(plot_dir: Path, split: str) -> dict | None:
    """Return the newest plot meta of ``plot_dir/split``, as ``main`` reads it."""
    metas = sorted((plot_dir / split).glob("*_plot_meta.json"))
    if not metas:
        return None
    try:
        return json.loads(metas[-1].read_text())
    except (OSError, ValueError):
        return None


def _resolve_run(
    experiment_name: str,
    checkpoint_step: int | None,
    splits: list[str] | None = None,
) -> str | None:
    """Return the run id whose plots best match the requested checkpoint.

    Only runs holding every requested split dir are considered, and they are
    ranked by that split's ``n_obs``. Ranking by whichever split the generic
    plot reader anchors on let a val-only or per-symbol evaluate run win, and
    the export then found no ``test/`` dir in it (#1780).

    Parameters
    ----------
    experiment_name : str
        MLflow experiment to search.
    checkpoint_step : int or None
        Required ``training_steps`` in each split's plot meta, if given.
    splits : list of str, optional
        Split subdirectories the export will read; defaults to ``["test"]``.

    Returns
    -------
    str or None
        The chosen run id, or None when no finished run qualifies.
    """
    from thesis_mlflow_results import (
        _artifact_dir_from_uri,
        get_experiment_by_name,
        get_runs,
    )

    splits = splits or ["test"]
    try:
        exp = get_experiment_by_name(experiment_name)
        if exp is None:
            return None
        runs = get_runs(exp["experiment_id"])
    except Exception as exc:
        print(f"could not look up {experiment_name!r}: {exc}", file=sys.stderr)
        return None

    best: tuple[tuple[int, ...], str] | None = None
    for _, run in runs.iterrows():
        if str(run.get("status", "")).upper() != "FINISHED":
            continue
        artifact_dir = _artifact_dir_from_uri(run.get("artifact_uri"))
        if artifact_dir is None:
            continue
        plot_dir = artifact_dir / "evaluation_plots"
        metas = [_split_meta(plot_dir, split) for split in splits]
        if any(meta is None for meta in metas):
            continue
        if checkpoint_step is not None and any(
            meta.get("training_steps") != checkpoint_step for meta in metas
        ):
            continue
        rank = tuple(int(meta.get("n_obs") or 0) for meta in metas)
        if best is None or rank > best[0]:
            run_id = str(run.get("run_uuid") or run.get("run_id") or "")
            best = (rank, run_id)
    return best[1] if best is not None else None


def _run_artifact_dir(run_id: str) -> Path | None:
    """Artifact directory the store records for *run_id*, if it is local."""
    from thesis_mlflow_results import _connect

    try:
        with _connect() as con:
            row = con.execute(
                "SELECT artifact_uri FROM runs WHERE run_uuid = ?", (run_id,)
            ).fetchone()
    except Exception:
        return None
    if not row or not row[0]:
        return None
    uri = str(row[0]).removeprefix("file://")
    if "://" in uri:
        return None
    path = Path(uri)
    return path if path.is_absolute() else REPO_ROOT / path


def _artifact_plot_dir(run_id: str) -> Path | None:
    from thesis_mlflow_results import mlflow_db_path

    # Ask the store first: with MLFLOW_TRACKING_URI pointing elsewhere the
    # artifacts need not be under <repo>/mlruns (#1949).
    recorded = _run_artifact_dir(run_id)
    candidates = [recorded] if recorded is not None else []
    for root in dict.fromkeys(
        (REPO_ROOT / "mlruns", mlflow_db_path().parent / "mlruns")
    ):
        candidates.extend(root.glob(f"*/{run_id}/artifacts"))
    for candidate in candidates:
        plot_dir = candidate / "evaluation_plots"
        if plot_dir.is_dir():
            return plot_dir
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment-name", required=True)
    ap.add_argument("run_id", nargs="?", help="skip lookup and use this run")
    ap.add_argument("--checkpoint-step", type=int, default=None)
    ap.add_argument("--stride", type=_positive_int, default=DEFAULT_STRIDE)
    ap.add_argument(
        "--splits", default="test", help="comma-separated split subdirectories"
    )
    args = ap.parse_args(rename_options(sys.argv[1:], _RENAMED))

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    run_id = args.run_id or _resolve_run(
        args.experiment_name, args.checkpoint_step, splits
    )
    if run_id is None:
        print("no finished run with matching rollout plots found", file=sys.stderr)
        return 1

    plot_dir = _artifact_plot_dir(run_id)
    if plot_dir is None:
        print(f"no evaluation_plots directory for run {run_id}", file=sys.stderr)
        return 1

    dest_root = (
        REPO_ROOT
        / "thesis"
        / "qmd"
        / "results"
        / args.experiment_name
        / "evaluation_plots"
    )
    # Resolve every split's source files before touching the snapshot: a run
    # that lacks the requested split used to wipe the committed frames and
    # then exit with "nothing exported", losing the figures (#1475).
    planned: list[tuple[str, Path, list[tuple[str, Path]]]] = []
    for split in splits:
        src = plot_dir / split
        if not src.is_dir():
            print(f"  {split}: absent in run {run_id[:10]}, skipped")
            continue

        # One evaluation, identified by its meta's timestamp prefix: frames and
        # sidecar taken independently could come from different evaluations.
        metas = sorted(src.glob("*_plot_meta.json"))
        if not metas:
            print(f"  {split}: no plot meta in run {run_id[:10]}, skipped")
            continue
        prefix = metas[-1].name.removesuffix("_plot_meta.json")
        frames = [
            (frame, src / f"{prefix}_{frame}_data.parquet")
            for frame in FRAMES
            if (src / f"{prefix}_{frame}_data.parquet").exists()
        ]
        planned.append((split, metas[-1], frames))

    if not any(frames for _, _, frames in planned):
        print("nothing exported", file=sys.stderr)
        return 1

    written = 0
    total_in = total_out = 0
    exported_splits: list[str] = []
    training_steps: dict[str, object] = {}
    _clear_snapshot(dest_root)

    for split, meta_path, frames in planned:
        dest = dest_root / split
        dest.mkdir(parents=True, exist_ok=True)
        for frame, frame_path in frames:
            df = pd.read_parquet(frame_path)
            small = _downsample(df, args.stride)
            out = dest / frame_path.name
            small.to_parquet(out, index=False)
            total_in += len(df)
            total_out += len(small)
            written += 1
            print(
                f"  {split}/{frame}: {len(df):,} -> {len(small):,} rows "
                f"({out.stat().st_size / 1e3:.0f} kB)"
            )

        # The figures read their axis labels, symbol list and training-step
        # count from this sidecar, so it has to travel with the parquets.
        shutil.copy2(meta_path, dest / meta_path.name)
        exported_splits.append(split)
        try:
            training_steps[split] = json.loads(meta_path.read_text()).get(
                "training_steps"
            )
        except (OSError, ValueError):
            training_steps[split] = None

    # Record which run this came from: the figures caption themselves with it,
    # and without the MLflow database there is no other way to tell.
    # The split and checkpoint let the reader caption and cross-check exactly
    # the frames written here.
    provenance: dict[str, object] = {
        "run_id": run_id,
        "splits": exported_splits,
        "stride": args.stride,
        "source_rows": total_in,
    }
    if len(exported_splits) == 1:
        provenance["split"] = exported_splits[0]
    steps = set(training_steps.values())
    if len(steps) == 1:
        provenance["training_steps"] = steps.pop()
    else:
        provenance["training_steps"] = training_steps
    (dest_root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    print(
        f"exported {written} frames from run {run_id[:10]} to {dest_root.relative_to(REPO_ROOT)} "
        f"({total_in:,} -> {total_out:,} rows)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
