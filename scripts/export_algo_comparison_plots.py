#!/usr/bin/env python3
"""Export a downsampled multi-algorithm rollout comparison for the thesis.

The rollout figures in Chapter 6 originally showed one policy against the
passive benchmarks, so they illustrated the TD3 agent's behaviour but supported
no comparison between the learners the algorithm-comparison table reports. This
builds a single set of frames in which the TD3, DDPG, PPO and random policies
appear as separate series, so the figures answer the same question the table
does.

The comparison is only meaningful if the arms are matched, so this refuses to
emit anything unless every algorithm contributes a rollout over the same split,
the same symbol and the same number of observations, from the same checkpoint
step. Random is exempt from the checkpoint check, having no trained weights.

Series are relabelled from the per-run policy label ("Deterministic" for the
trained agents, "Random" for the random arm) to the algorithm name before
concatenation. Passive benchmarks (Buy-and-Hold, TWAP, VWAP and any
other enabled benchmark series) are taken from the reference algorithm alone,
since every run scores the identical market data and repeating them once per
algorithm would draw four identical lines on top of each other.

Downsampling follows export_rollout_plots_to_thesis.py: stride each series,
always keeping its first and last row, because the final point of an equity
curve is the total return the results tables report.

Usage:
    uv run python scripts/export_algo_comparison_plots.py --checkpoint-step 3000000
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "thesis" / "qmd" / "src"))

FRAMES = ("rewards", "actions", "actions_ma", "equity")
DEFAULT_STRIDE = 25
# The per-run label for the evaluated policy, replaced by the algorithm name.
POLICY_LABEL = "Deterministic"
# Labels each arm's policy may carry, in order of preference. evaluate labels
# the RANDOM policy "Random" since #1522; rollouts written before that still
# label it "Deterministic", so both are accepted for that arm (#1579).
POLICY_LABELS: dict[str, tuple[str, ...]] = {"Random": ("Random", POLICY_LABEL)}
# Runs that are not passive benchmarks. Every other Run is one, so enabling
# e.g. Short-and-Hold or Max Profit carries it through instead of it being
# dropped by an allow-list (#1438). Random is its own comparison arm.
NON_PASSIVE = (POLICY_LABEL, "Random")

ALGORITHMS = ("TD3", "DDPG", "PPO", "Random")
REFERENCE = "TD3"
DEST_EXPERIMENT = "pooled_td3_hft_lob_state_space_pooled_streaming_selected_dsr"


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

    The reader loads ``test/`` before ``val/`` while ``provenance.json`` only
    describes the latest export, so frames left in another split would be
    drawn under this export's provenance.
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
    if stride <= 1 or df.empty or "Run" not in df.columns:
        return df
    out = []
    for _, group in df.groupby("Run", sort=False):
        keep = set(range(0, len(group), stride)) | {0, len(group) - 1}
        out.append(group.iloc[sorted(keep)])
    return pd.concat(out).reset_index(drop=True)


def _find_rollout(
    algo: str,
    split: str,
    checkpoint_step: int | None,
    symbol: str | None = None,
):
    """Return (plot_dir, meta) for the algorithm's matching rollout, or None.

    ``evaluate --per-symbol`` writes ``<split>_<SYM>/`` instead of ``<split>/``.
    When ``symbol`` is given only those directories are searched, and among
    equally long rollouts the newest run wins. ``<split>/`` is written only by
    training's own final evaluation, which for Random is a different draw from
    the one the results tables report, so falling back to it would put a line
    in the figure that no table describes (#1474); returning None instead makes
    the export fail.
    """
    import mlflow
    from thesis_mlflow_results import mlflow_db_path

    # Same store as train/evaluate, which honor MLFLOW_TRACKING_URI (#1949).
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path()}")
    client = mlflow.tracking.MlflowClient()
    name = f"pooled_{algo.lower()}_hft_lob_state_space_pooled_streaming_selected_dsr"
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        return None

    best = None
    candidates: list[tuple[int, str, Path]] = []
    for run in client.search_runs([experiment.experiment_id], max_results=200):
        plots_root = Path(run.info.artifact_uri) / "evaluation_plots"
        dname = f"{split}_{symbol}" if symbol else split
        if (plots_root / dname).is_dir():
            candidates.append(
                (run.info.start_time, run.info.run_id, plots_root / dname)
            )
    # Oldest first, so that on a tie in n_obs the newest run replaces it.
    for _, run_id, split_dir in sorted(candidates, key=lambda c: c[0]):
        for meta_path in sorted(split_dir.glob("*_plot_meta.json")):
            meta = json.loads(meta_path.read_text())
            steps = meta.get("training_steps")
            # Random has no trained weights, so its step count is 0 or absent
            # and cannot be matched against the others.
            if (
                checkpoint_step is not None
                and algo != "Random"
                and steps != checkpoint_step
            ):
                continue
            if best is None or (meta.get("n_obs") or 0) >= (best[1].get("n_obs") or 0):
                # Keep the evaluation's timestamp prefix: a directory can hold
                # several evaluations, and the frames must be the ones this
                # meta describes, not the lexicographically last.
                prefix = meta_path.name.removesuffix("_plot_meta.json")
                best = (split_dir, meta, run_id, prefix)
    return best


def _policy_labels(algo: str) -> tuple[str, ...]:
    """Return the Run labels ``algo``'s policy series may carry, preferred first."""
    return POLICY_LABELS.get(algo, (POLICY_LABEL,))


def _select_policy(df: pd.DataFrame, algo: str) -> pd.DataFrame:
    """Return ``algo``'s policy rows from a rollout frame, relabelled to ``algo``.

    The first accepted label present in the frame wins. An empty frame is
    returned when none is present, which the caller treats as an error.
    """
    for label in _policy_labels(algo):
        policy = df[df["Run"] == label]
        if not policy.empty:
            policy = policy.copy()
            policy["Run"] = algo
            return policy
    return df.iloc[0:0].copy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint-step", type=int, default=3_000_000)
    ap.add_argument("--stride", type=_positive_int, default=DEFAULT_STRIDE)
    ap.add_argument("--split", default="test")
    ap.add_argument(
        "--symbol",
        default=None,
        help=(
            "Read evaluation_plots/<split>_<SYMBOL>/ (evaluate --per-symbol) "
            "instead of training's <split>/ rollout."
        ),
    )
    args = ap.parse_args()

    found: dict[str, tuple[Path, dict, str, str]] = {}
    for algo in ALGORITHMS:
        hit = _find_rollout(algo, args.split, args.checkpoint_step, args.symbol)
        if hit is None:
            print(f"  {algo}: no rollout at the requested checkpoint", file=sys.stderr)
            return 1
        found[algo] = hit
        print(
            f"  {algo:<7} run={hit[2][:10]} steps={hit[1].get('training_steps')} "
            f"n_obs={hit[1].get('n_obs')} symbols={hit[1].get('symbols')}"
        )

    # Refuse to draw a comparison across mismatched rollouts: different symbols
    # or window lengths would put visually comparable lines on incomparable
    # data, which is worse than having no comparison at all.
    obs = {a: h[1].get("n_obs") for a, h in found.items()}
    syms = {a: tuple(h[1].get("symbols") or []) for a, h in found.items()}
    if len(set(obs.values())) != 1 or len(set(syms.values())) != 1:
        print(
            f"\nrollouts are not comparable: n_obs={obs} symbols={syms}",
            file=sys.stderr,
        )
        return 1
    # Every value is identical here -- the comparability check above returned
    # otherwise -- so take the first of each.
    matched_syms = next(iter(syms.values()))
    matched_obs = next(iter(obs.values()))
    print(f"\n  matched: {matched_syms} over {matched_obs:,} steps")

    dest = (
        REPO_ROOT
        / "thesis"
        / "qmd"
        / "results"
        / DEST_EXPERIMENT
        / "evaluation_plots_comparison"
        / args.split
    )
    # Build every frame before touching the snapshot, so a frame missing an
    # arm aborts the export without deleting the committed figures.
    frames: dict[str, tuple[str, pd.DataFrame]] = {}
    for frame in FRAMES:
        parts: list[pd.DataFrame] = []
        ref_dir, _, _, ref_prefix = found[REFERENCE]
        stem = f"{ref_prefix}_{frame}_data.parquet"
        if not (ref_dir / stem).exists():
            # Without the reference arm there is no frame to compare against;
            # it is left out for every arm alike.
            continue
        for algo in ALGORITHMS:
            split_dir, _, _, prefix = found[algo]
            frame_path = split_dir / f"{prefix}_{frame}_data.parquet"
            df = pd.read_parquet(frame_path) if frame_path.exists() else None
            if df is None or "Run" not in df.columns:
                # Skipping this arm would publish a figure without it while
                # the caption and provenance still name it (#1781).
                reason = "missing" if df is None else "has no Run column"
                print(
                    f"\n  {algo}: {frame} frame {reason} ({frame_path})",
                    file=sys.stderr,
                )
                return 1
            policy = _select_policy(df, algo)
            if policy.empty:
                # Dropping an arm silently would publish a figure whose
                # caption and provenance still name it.
                print(
                    f"\n  {algo}: no policy series in {frame_path.name} "
                    f"(looked for Run in {_policy_labels(algo)}, "
                    f"found {sorted(df['Run'].unique())})",
                    file=sys.stderr,
                )
                return 1
            parts.append(policy)
            # Passive benchmarks are identical across algorithms; take one copy.
            if algo == REFERENCE:
                passive = df[~df["Run"].isin(NON_PASSIVE)]
                if not passive.empty:
                    parts.append(passive)
        merged = _downsample(pd.concat(parts, ignore_index=True), args.stride)
        frames[frame] = (stem, merged)

    _clear_snapshot(dest.parent)
    dest.mkdir(parents=True, exist_ok=True)
    written = 0
    for frame, (stem, merged) in frames.items():
        out = dest / stem
        merged.to_parquet(out, index=False)
        written += 1
        series = ", ".join(merged["Run"].unique())
        print(
            f"  {frame:<11} {len(merged):>7,} rows  [{series}]  {out.stat().st_size / 1e3:.0f} kB"
        )

    # The figures read axis labels and the symbol list from this sidecar.
    ref_dir, _, _, ref_prefix = found[REFERENCE]
    meta = ref_dir / f"{ref_prefix}_plot_meta.json"
    shutil.copy2(meta, dest / meta.name)

    (dest.parent / "provenance.json").write_text(
        json.dumps(
            {
                "runs": {a: found[a][2] for a in ALGORITHMS},
                "checkpoint_step": args.checkpoint_step,
                "split": args.split,
                "stride": args.stride,
                "n_obs": matched_obs,
                "symbols": list(matched_syms),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nexported {written} frames to {dest.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
