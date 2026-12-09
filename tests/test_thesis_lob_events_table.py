"""lob_events_table window selection (X23 from #896)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"


@pytest.fixture
def tt(monkeypatch):
    sys.path.insert(0, str(SRC))
    try:
        import thesis_tables
    finally:
        sys.path.remove(str(SRC))
    shown: list[str] = []
    monkeypatch.setattr(thesis_tables, "display", lambda obj: shown.append(obj.data))
    monkeypatch.setattr(thesis_tables, "table_note", lambda **k: None)
    return thesis_tables, shown


def _book(n: int, active_from: int) -> pd.DataFrame:
    # Quotes move only from row ``active_from`` on, so the best window is the
    # one that starts there.
    px = [100.0 if i < active_from else 100.0 + 0.01 * i for i in range(n)]
    return pd.DataFrame(
        {
            "ts_event": pd.date_range("2026-03-02 14:30", periods=n, freq="ms"),
            "bid_px_00": px,
            "ask_px_00": [p + 0.01 for p in px],
            "bid_sz_00": [100] * n,
            "ask_sz_00": [100] * n,
            "feature_hft_book_pressure_l0": [0.0] * n,
            "feature_hft_order_book_imbalance_3l": [0.0] * n,
            "feature_hft_microprice_divergence": [0.0] * n,
            "feature_hft_ofi": [0.0] * n,
        }
    )


def test_last_window_is_scored(tt):
    thesis_tables, shown = tt
    thesis_tables.lob_events_table(_book(17, active_from=5))
    assert "14:30:00.005" in shown[0]
    assert "14:30:00.000" not in shown[0]


def test_short_sample_does_not_raise(tt):
    thesis_tables, shown = tt
    thesis_tables.lob_events_table(_book(8, active_from=0))
    assert shown[0].count("<tr>") == 1 + 8


def test_window_start_off_the_stride_is_found(tt):
    # #1155: starts were scored in steps of 5, so activity from row 7 on was
    # credited to the window at row 5 or 10, never the one at row 7.
    thesis_tables, shown = tt
    book = _book(30, active_from=30)
    # Bid moves on rows 8-18 only, so only the window starting at 7 sees all 11.
    book["bid_px_00"] = [100.0 + 0.01 * min(max(i, 7), 18) for i in range(30)]
    thesis_tables.lob_events_table(book)
    assert "14:30:00.007" in shown[0]
    assert "14:30:00.006" not in shown[0]
