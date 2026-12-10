"""Issue #1143: the fetch cache was named after a different dataset and date."""

import os

import order_book


def test_default_cache_path_matches_what_is_fetched():
    path = order_book.default_data_path("root")
    assert path == os.path.join(
        "root", "data", "raw", "databento", "20240403", "dbeq-basic-20240403.mbo.dbn"
    )
    assert order_book.FETCH_DATASET == "DBEQ.BASIC"
    assert order_book.FETCH_START.startswith("2024-04-03")
