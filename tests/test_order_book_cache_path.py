"""Cache naming (#1143, #2012) and book state (#2093, #2094) of order_book."""

import os

import databento as db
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


def _mbo(order_id: int, action: db.Action, *, price=100, size=10, flags=0) -> db.MBOMsg:
    return db.MBOMsg(
        publisher_id=1,
        instrument_id=1,
        ts_event=0,
        order_id=order_id,
        price=price,
        size=size,
        action=action,
        side=db.Side.BID,
        ts_recv=0,
        flags=flags,
    )


@pytest.mark.parametrize("price", [db.UNDEF_PRICE, 101])
def test_side_replacement_evicts_orders_by_id(price):
    book = order_book.Book()
    book.apply(_mbo(1, db.Action.ADD))
    book.apply(_mbo(0, db.Action.ADD, price=price, flags=int(db.RecordFlags.F_TOB)))

    assert book.get_order(1) is None
    assert book.get_queue_pos(1) is None


def test_replaying_the_same_events_gives_the_same_book():
    events = [
        _mbo(1, db.Action.ADD),
        _mbo(1, db.Action.CANCEL, size=4),
        _mbo(1, db.Action.MODIFY, size=8),
        _mbo(1, db.Action.CANCEL, size=3),
    ]
    for _ in range(2):
        book = order_book.Book()
        for event in events:
            book.apply(event)
        assert book.get_bid_level().size == 5
    assert [e.size for e in events] == [10, 4, 8, 3]
