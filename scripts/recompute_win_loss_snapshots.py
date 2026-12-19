#!/usr/bin/env python
"""Apply the round-off tolerance of #855 to snapshots exported before it (#1259).

The September 2026 evaluations counted broker round-off at an unchanged price as
a win, a loss or a drawdown. This recomputes the affected fields from the
per-step series those runs saved, without re-running the policies. A snapshot is
rewritten only if the old zero-tolerance definition first reproduces its
published values, which proves the saved series belongs to the published run.

Usage:
    uv run python scripts/recompute_win_loss_snapshots.py --runs-root logs [--write]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from trading_rl.evaluation.metrics import _RETURN_EPS

RESULTS_ROOT = Path("thesis/qmd/results")
INITIAL_VALUE = 10_000.0
_H1 = "_hft_lob_state_space_pooled_streaming_selected_dsr"
ARMS = [
    *(f"{algo}{_H1}" for algo in ("td3", "ddpg", "ppo", "random")),
    *(f"td3_h2_fees_{fee}_dsr" for fee in ("0", "1e6", "1e5", "1e4")),
    *(f"td3_h3_features_{name}" for name in ("minimal", "selected", "full")),
    "td3_h4_reward_dsr",
    "td3_h4_reward_logreturn",
]


def step_returns(symbol_dir: Path) -> np.ndarray:
    """Per-step simple returns of the agent on the test split."""
    stem = f"test_{symbol_dir.name}"
    rollout = symbol_dir / f"{stem}_rollout.parquet"
    if rollout.exists():
        returns = pd.read_parquet(rollout, columns=["simple_return"])
        return returns["simple_return"].dropna().to_numpy(float)
    values = pd.read_csv(symbol_dir / f"{stem}_portfolio_value_plot.csv")
    agent = values.loc[values["Run"] == "Deterministic", "Portfolio_Value"]
    equity = np.r_[INITIAL_VALUE, agent.to_numpy(float)]
    return np.diff(equity) / equity[:-1]


def drawdown_series(returns: np.ndarray) -> np.ndarray:
    equity = np.r_[1.0, np.cumprod(1.0 + returns)]
    return equity / np.maximum.accumulate(equity) - 1.0


def trade_fields(returns: np.ndarray, eps: float) -> dict[str, float]:
    """The snapshot fields that depend on the round-off tolerance."""
    wins, losses = returns[returns > eps], returns[returns < -eps]
    drawdowns = drawdown_series(returns)
    under_water = drawdowns[drawdowns < -eps]
    payoff = wins.mean() / -losses.mean() if wins.size and losses.size else np.nan
    return {
        "win_rate": float(wins.size / returns.size),
        "lose_rate": float(losses.size / returns.size),
        "payoff_ratio": float(payoff),
        "average_drawdown": float(under_water.mean()) if under_water.size else 0.0,
    }


def recompute(arm: str, runs_root: Path, write: bool) -> None:
    """Check one snapshot against its saved run, then update it."""
    snapshot = RESULTS_ROOT / f"pooled_{arm}" / "latest_finished"
    report_path = snapshot / "evaluation_report.json"
    report = json.loads(report_path.read_text())
    rows = []
    for key, entry in report["__per_symbol__"].items():
        published = entry.get("metrics", entry)
        returns = step_returns(runs_root / arm / "per_symbol" / key.split("_", 1)[1])
        check = trade_fields(returns, 0.0)
        # With zero tolerance the average drawdown averages round-off, which
        # differs between a saved series and the broker's equity. The maximum
        # does not, so it checks the drawdown path instead.
        del check["average_drawdown"]
        check["max_drawdown"] = float(drawdown_series(returns).min())
        for field, old in check.items():
            if not np.isclose(old, published[field], rtol=1e-4, atol=1e-12):
                raise SystemExit(
                    f"{arm} {key}: saved run gives {field}={old}, "
                    f"snapshot has {published[field]}"
                )
        new = trade_fields(returns, _RETURN_EPS)
        published.update(new)
        rows.append(new)
    mean = {field: float(np.mean([row[field] for row in rows])) for field in rows[0]}
    old_mean = {field: report[field] for field in mean}
    report.update(mean)
    print(arm)
    for field, value in mean.items():
        print(f"  {field:17s} {old_mean[field]: .6f} -> {value: .6f}")
    if not write:
        return

    tests_path = snapshot / "statistical_tests.json"
    tests = json.loads(tests_path.read_text())
    for row in tests["benchmark_comparison_table"]:
        if row["strategy"] == "Strategy":
            row["win_rate"] = mean["win_rate"]
    run_path = snapshot / "run.json"
    run = json.loads(run_path.read_text()) if run_path.exists() else None
    if run is not None:
        run["recomputed_fields"] = {
            "fields": sorted(mean),
            "return_tolerance": _RETURN_EPS,
            "generator": "scripts/recompute_win_loss_snapshots.py",
            "issue": 1259,
        }
    for path, data in ((report_path, report), (tests_path, tests), (run_path, run)):
        if data is not None:
            path.write_text(json.dumps(data, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("logs"))
    parser.add_argument("--write", action="store_true", help="Update the snapshots")
    args = parser.parse_args()
    for arm in ARMS:
        recompute(arm, args.runs_root, args.write)


if __name__ == "__main__":
    main()
