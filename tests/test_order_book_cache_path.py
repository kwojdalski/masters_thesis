"""Cache naming (#1143, #2012) and book state (#2093, #2094) of order_book."""

import os

import pytest

import order_book


def test_default_cache_path_matches_what_is_fetched():
    path = order_book.default_data_path("root")
    assert path == os.path.join(
        "root",
        "data",
        "raw",
        "databento",
        "20240403",
        "dbeq-basic-20240403T080000-20240403T140000-GOOG-GOOGL.mbo.dbn",
    )
    assert order_book.FETCH_DATASET == "DBEQ.BASIC"
    assert order_book.FETCH_START.startswith("2024-04-03")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("FETCH_SYMBOLS", ["GOOG"]),
        ("FETCH_START", "2024-04-03T09:00:00"),
        ("FETCH_END", "2024-04-03T15:00:00"),
    ],
)
def test_cache_path_follows_symbols_and_window(monkeypatch, name, value):
    before = order_book.default_data_path("root")
    monkeypatch.setattr(order_book, name, value)
    assert order_book.default_data_path("root") != before
