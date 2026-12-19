"""print_df_head(transpose=True) lists every column and tolerates duplicate index."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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


@pytest.mark.parametrize("transpose", [True, False])
def test_repeated_column_names_show_their_own_values(capsys, transpose) -> None:
    """#2073: both ``x`` columns printed the first one's value."""
    df = pd.DataFrame([[11, 22]], columns=["x", "x"])

    print_df_head(df, title="t", transpose=transpose)

    out = capsys.readouterr().out
    assert out.count("11") == 1 and out.count("22") == 1


@pytest.mark.parametrize("transpose", [True, False])
def test_bracketed_text_is_not_markup(capsys, transpose) -> None:
    """#2175: a cell holding ``[red]`` printed empty."""
    df = pd.DataFrame({"a[blue]": ["[red]"]}, index=["[dim]"])

    print_df_head(df, title="t", transpose=transpose)

    out = capsys.readouterr().out
    assert "[red]" in out and "a[blue]" in out and "[dim]" in out
