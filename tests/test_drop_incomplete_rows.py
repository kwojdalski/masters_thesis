"""Rows removed for NaN are reported with their count and columns (#1021)."""

import numpy as np
import pandas as pd

from trading_rl.data.preparation import _drop_incomplete_rows


class _Log:
    def __init__(self) -> None:
        self.warnings: list[tuple] = []

    def warning(self, *args) -> None:
        self.warnings.append(args)


def test_dropped_rows_and_columns_are_logged() -> None:
    df = pd.DataFrame(
        {"bid_px_07": [1.0, np.nan, 3.0, np.nan], "price": [1.0, 2.0, 3.0, 4.0]}
    )
    log = _Log()

    out = _drop_incomplete_rows(df, "raw.parquet", log)

    assert len(out) == 2
    args = log.warnings[0]
    assert args[2:5] == (4, 2, 2)  # before, after, dropped
    assert args[5] == {"bid_px_07": 2}


def test_complete_frame_is_silent() -> None:
    log = _Log()

    out = _drop_incomplete_rows(pd.DataFrame({"a": [1.0, 2.0]}), "raw", log)

    assert len(out) == 2
    assert not log.warnings
