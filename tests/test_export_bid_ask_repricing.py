from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import export_bid_ask_repricing_to_thesis as exporter


def _write_symbol(rollout_dir: Path, prepared_dir: Path, symbol: str) -> None:
    index = pd.date_range("2026-03-02 17:00", periods=5, freq="1s")
    # Spread is 2 cents at rows 0-1 and 6 cents from row 2 on; mid is 100.
    bid = [99.99, 99.99, 99.97, 99.97, 99.97, 99.97]
    ask = [100.01, 100.01, 100.03, 100.03, 100.03, 100.03]
    prepared_index = index.append(pd.DatetimeIndex(["2026-03-02 17:00:05"]))
    pd.DataFrame({"bid_px_00": bid, "ask_px_00": ask}, index=prepared_index).to_parquet(
        prepared_dir / f"test_{symbol}_prepared.parquet"
    )
    (rollout_dir / symbol).mkdir(parents=True)
    pd.DataFrame(
        {
            # Position changes only at rows 1 (|1|) and 3 (|2|).
            "action": [0.0, 1.0, 1.0, -1.0, -1.0],
            "simple_return": [0.0, 0.001, 0.0, 0.002, 0.0],
        },
        index=index,
    ).to_parquet(rollout_dir / symbol / f"test_{symbol}_rollout.parquet")


def test_spread_cost_uses_the_half_spread_at_each_position_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #1111: the cost was test turnover times a whole-session mean half-spread.
    monkeypatch.setattr(exporter, "_SYMBOLS", ["AAPL"])
    rollout_dir, prepared_dir = tmp_path / "rollouts", tmp_path / "prepared"
    prepared_dir.mkdir()
    _write_symbol(rollout_dir, prepared_dir, "AAPL")

    (row,) = exporter.compute_rows(rollout_dir, prepared_dir)

    # Row 1 crosses a 1 bp half-spread, row 3 a 3 bp one.
    assert row["spread_cost"] == pytest.approx(1 * 1e-4 + 2 * 3e-4)
    assert row["half_spread_bp_mean"] == pytest.approx(np.mean([1, 1, 3, 3, 3]))
    assert row["net_pnl"] == pytest.approx(0.003 - 7e-4)


def test_misaligned_prepared_split_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(exporter, "_SYMBOLS", ["AAPL"])
    rollout_dir, prepared_dir = tmp_path / "rollouts", tmp_path / "prepared"
    prepared_dir.mkdir()
    _write_symbol(rollout_dir, prepared_dir, "AAPL")
    path = prepared_dir / "test_AAPL_prepared.parquet"
    shifted = pd.read_parquet(path)
    shifted.index = shifted.index + pd.Timedelta("1h")
    shifted.to_parquet(path)

    with pytest.raises(ValueError, match="does not line up"):
        exporter.compute_rows(rollout_dir, prepared_dir)
