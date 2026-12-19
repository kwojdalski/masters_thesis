"""Issue reporting of scripts/validate_raw_lob_data.py."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts import validate_raw_lob_data as vrl


def _mbp_frame(n_rows: int = 1000) -> pd.DataFrame:
    index = pd.date_range("2026-03-02 14:30", periods=n_rows, freq="10ms", tz="UTC")
    data = {"price": np.full(n_rows, 100.0)}
    for i in range(2):
        data[f"bid_px_{i:02d}"] = np.full(n_rows, 99.9 - i * 0.1)
        data[f"ask_px_{i:02d}"] = np.full(n_rows, 100.1 + i * 0.1)
        data[f"bid_sz_{i:02d}"] = np.full(n_rows, 10.0)
        data[f"ask_sz_{i:02d}"] = np.full(n_rows, 10.0)
    return pd.DataFrame(data, index=index)


def _null_issues(result: dict) -> list[str]:
    return [i for i in result["issues"] if "null rate" in i]


def test_single_null_cell_is_not_a_high_null_rate_1664() -> None:
    df = _mbp_frame()
    df.iloc[5, df.columns.get_loc("price")] = np.nan

    result = vrl.analyze_lob_data(df)

    assert result["total_null_count"] == 1
    assert _null_issues(result) == []


def test_null_rate_above_threshold_is_an_issue_1664() -> None:
    df = _mbp_frame()
    df["price"] = np.nan

    assert _null_issues(vrl.analyze_lob_data(df))


def test_time_range_uses_min_and_max_for_out_of_order_index_1665() -> None:
    df = _mbp_frame()
    true_first, true_last = df.index.min(), df.index.max()
    # Move a late record to the front, as an out-of-order file would have it.
    df = pd.concat([df.iloc[[-1]], df.iloc[:-1]])

    result = vrl.analyze_lob_data(df)

    assert "Timestamps not monotonically increasing" in result["issues"]
    assert result["first_timestamp"] == str(true_first)
    assert result["last_timestamp"] == str(true_last)
    assert result["time_span"] == str(true_last - true_first)


def test_nullable_sizes_are_checked_2109(capsys) -> None:
    df = _mbp_frame()
    sizes = df["bid_sz_00"].astype("Int64")
    sizes.iloc[:3] = -1
    sizes.iloc[3] = pd.NA
    df["bid_sz_00"] = sizes

    assert "Negative sizes in 'bid_sz_00': 3" in vrl.analyze_lob_data(df)["issues"]
    # One observed value: the nullable standard deviation is NA.
    vrl.analyze_lob_data(df.iloc[:1])
    vrl.analyze_specific_columns(df.iloc[:1], ["bid_sz_00"])
    assert "COLUMN: bid_sz_00" in capsys.readouterr().out


def test_missing_top_of_book_is_an_issue_2110() -> None:
    df = _mbp_frame()
    only_bids = df.drop(columns=["ask_px_00", "ask_sz_00"])

    assert (
        "Missing top-of-book columns: ask_px_00, ask_sz_00"
        in vrl.analyze_lob_data(only_bids)["issues"]
    )
    assert not any("Missing" in i for i in vrl.analyze_lob_data(df)["issues"])
