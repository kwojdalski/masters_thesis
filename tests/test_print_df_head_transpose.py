"""print_df_head(transpose=True) lists every column and tolerates duplicate index."""

from __future__ import annotations

import numpy as np
import pandas as pd

from logger.utils import print_df_head


def test_transpose_with_duplicate_timestamps_and_many_columns(capsys) -> None:
    """Issue #1297: a label lookup crashed on equal timestamps."""
    idx = pd.to_datetime(["2026-01-01 10:00"] * 3 + ["2026-01-01 10:01"] * 2)
    df = pd.DataFrame(np.arange(5 * 30).reshape(5, 30), index=idx).add_prefix("c")

    print_df_head(df, transpose=True, paginate=True, title="t")

    out = capsys.readouterr().out
    assert "c29" in out and "hidden" not in out


def test_non_transposed_keeps_integer_dtype(capsys) -> None:
    """Issue #1445: iterrows upcast int64 columns to float64 and lost digits."""
    df = pd.DataFrame(
        {
            "size": [100, 200],
            "sequence": [1772029800123456789, 1772029800123456790],
            "px": [1.5, 2.5],
        }
    )

    print_df_head(df, title="t")

    out = capsys.readouterr().out
    assert "1772029800123456789" in out and "1772029800123456790" in out
    assert "100.000000" not in out
    assert "1.500000" in out
