"""DataValidator split checks that must fail before any env is built."""

from __future__ import annotations

import pandas as pd
import pytest

from trading_rl.data.validation import DataValidator


def _frame(start: str, rows: int) -> pd.DataFrame:
    index = pd.date_range(start, periods=rows, freq="1h")
    return pd.DataFrame({"close": [100.0 + i for i in range(rows)]}, index=index)


@pytest.mark.parametrize("short", ["train", "val", "test"])
def test_one_row_split_is_rejected(short: str) -> None:
    # #1857: a one-row split passed, then the env failed on its first step.
    splits = {
        "train": _frame("2024-01-01", 5),
        "val": _frame("2024-01-02", 5),
        "test": _frame("2024-01-03", 5),
    }
    splits[short] = splits[short].iloc[:1]
    with pytest.raises(ValueError, match=rf"{short} split has 1 row"):
        DataValidator().check_empty_splits(
            splits["train"], splits["val"], splits["test"]
        )


def test_two_row_splits_pass() -> None:
    DataValidator().check_empty_splits(
        _frame("2024-01-01", 2), _frame("2024-01-02", 2), _frame("2024-01-03", 2)
    )
