# %%
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import takewhile

import databento as db
from sortedcontainers import SortedDict

from logger import configure_logging, get_logger
from trading_rl.constants import MBOAction, MBOSide


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


logger = get_logger(__name__)

# What the script fetches when no cached file exists. The cache path is derived
# from these so a later run never loads data under a name that claims another
# dataset or date.
FETCH_DATASET = "DBEQ.BASIC"
FETCH_START = "2024-04-03T08:00:00"
FETCH_END = "2024-04-03T14:00:00"
FETCH_SYMBOLS = ["GOOG", "GOOGL"]
FETCH_SCHEMA = "mbo"


def default_data_path(base_dir: str) -> str:
    """Cache path named after every FETCH_* value the request depends on."""
    day = FETCH_START[:10].replace("-", "")
    window = "-".join(
        t.replace("-", "").replace(":", "") for t in (FETCH_START, FETCH_END)
    )
    symbols = "-".join(sorted(FETCH_SYMBOLS))
    dataset = FETCH_DATASET.lower().replace(".", "-")
    return os.path.join(
        base_dir,
        "data",
        "raw",
        "databento",
        day,
        f"{dataset}-{window}-{symbols}.{FETCH_SCHEMA}.dbn",
    )


@dataclass
class PriceLevel:
    price: int
    size: int = 0
    count: int = 0

    def __str__(self) -> str:
        price = self.price / db.FIXED_PRICE_SCALE
        return f"{self.size:4} @ {price:6.2f} | {self.count:2} order(s)"


@dataclass
class Order:
    """Resting order state, independent of the event it came from.

    A partial cancel changes the size, which must not alter the caller's record.
    """

    order_id: int
    price: int
    size: int
    side: str
    flags: int

    @classmethod
    def from_mbo(cls, mbo: db.MBOMsg) -> Order:
        return cls(mbo.order_id, mbo.price, mbo.size, mbo.side, mbo.flags)


@dataclass
class LevelOrders:
    price: int
    orders: list[Order] = field(default_factory=list, compare=False)

    def __bool__(self) -> bool:
        return bool(self.orders)

    @property
    def level(self) -> PriceLevel:
        return PriceLevel(
            price=self.price,
            count=sum(1 for o in self.orders if not o.flags & db.RecordFlags.F_TOB),
            size=sum(o.size for o in self.orders),
        )


@dataclass
class Book:
    orders_by_id: dict[int, Order] = field(default_factory=dict)
    offers: SortedDict[int, LevelOrders] = field(default_factory=SortedDict)
    bids: SortedDict[int, LevelOrders] = field(default_factory=SortedDict)

    def bbo(self) -> tuple[PriceLevel | None, PriceLevel | None]:
        return self.get_bid_level(), self.get_ask_level()

    def get_bid_level(self, idx: int = 0) -> PriceLevel | None:
        if self.bids and len(self.bids) > idx:
            # Reverse for bids to get highest prices first
            return self.bids.peekitem(-(idx + 1))[1].level
        return None

    def get_ask_level(self, idx: int = 0) -> PriceLevel | None:
        if self.offers and len(self.offers) > idx:
            return self.offers.peekitem(idx)[1].level
        return None

    def get_bid_level_by_px(self, px: int) -> PriceLevel | None:
        try:
            return self._get_level(px, MBOSide.BID).level
        except KeyError:
            return None

    def get_ask_level_by_px(self, px: int) -> PriceLevel | None:
        try:
            return self._get_level(px, MBOSide.ASK).level
        except KeyError:
            return None

    def get_order(self, id: int) -> Order | None:
        return self.orders_by_id.get(id)

    def get_queue_pos(self, id: int) -> int | None:
        order = self.get_order(id)
        if not order:
            return None
        level = self._get_level(order.price, order.side)
        return sum(
            order.size for order in takewhile(lambda o: o.order_id != id, level.orders)
        )

    def get_snapshot(self, level_count: int = 1) -> list[db.BidAskPair]:
        snapshots = []
        for level in range(level_count):
            ba_pair = db.BidAskPair()
            bid = self.get_bid_level(level)
            if bid:
                ba_pair.bid_px = bid.price
                ba_pair.bid_sz = bid.size
                ba_pair.bid_ct = bid.count
            ask = self.get_ask_level(level)
            if ask:
                ba_pair.ask_px = ask.price
                ba_pair.ask_sz = ask.size
                ba_pair.ask_ct = ask.count
            snapshots.append(ba_pair)
        return snapshots

    def apply(self, mbo: db.MBOMsg) -> None:
        # Trade, Fill, or None: no change
        if mbo.action in (MBOAction.TRADE, MBOAction.FILL, MBOAction.NONE):
            return
        # Clear book: remove all resting orders
        if mbo.action == MBOAction.CLEAR:
            self._clear()
            return
        # side=N is only valid with Trade, Fill, and Clear actions
        assert mbo.side in (MBOSide.ASK, MBOSide.BID)
        # UNDEF_PRICE indicates the book level should be removed
        if mbo.price == db.UNDEF_PRICE and mbo.flags & db.RecordFlags.F_TOB:
            self._clear_side(mbo.side)
            return
        # Add: insert a new order
        if mbo.action == MBOAction.ADD:
            self._add(mbo)
        # Cancel: partially or fully cancel some size from a resting order
        elif mbo.action == MBOAction.CANCEL:
            self._cancel(mbo)
        # Modify: change the price and/or size of a resting order
        elif mbo.action == MBOAction.MODIFY:
            self._modify(mbo)
        else:
            raise ValueError(f"Unknown action={mbo.action}")

    def _clear(self) -> None:
        self.orders_by_id.clear()
        self.offers.clear()
        self.bids.clear()

    def _clear_side(self, side: str) -> None:
        levels = self._side_levels(side)
        for level in levels.values():
            for order in level.orders:
                # TOB orders are not indexed and may reuse an indexed order's ID.
                if self.orders_by_id.get(order.order_id) is order:
                    del self.orders_by_id[order.order_id]
        levels.clear()

    def _add(self, mbo: db.MBOMsg) -> None:
        if mbo.flags & db.RecordFlags.F_TOB:
            self._clear_side(mbo.side)
            levels = self._side_levels(mbo.side)
            levels[mbo.price] = LevelOrders(
                price=mbo.price, orders=[Order.from_mbo(mbo)]
            )
        else:
            level = self._get_or_insert_level(mbo.price, mbo.side)
            assert mbo.order_id not in self.orders_by_id
            order = Order.from_mbo(mbo)
            self.orders_by_id[mbo.order_id] = order
            level.orders.append(order)

    def _cancel(self, mbo: db.MBOMsg) -> None:
        order = self.orders_by_id[mbo.order_id]
        level = self._get_level(mbo.price, mbo.side)
        assert order.size >= mbo.size
        order.size -= mbo.size
        # If the full size is cancelled, remove the order from the book
        if order.size == 0:
            self.orders_by_id.pop(mbo.order_id)
            level.orders.remove(order)
            # If the level is now empty, remove it from the book
            if not level:
                self._remove_level(mbo.price, mbo.side)

    def _modify(self, mbo: db.MBOMsg) -> None:
        order = self.orders_by_id.get(mbo.order_id)
        if order is None:
            # If order not found, treat it as an add
            logger.debug(
                "Order {} not found during modify; treating as new add", mbo.order_id
            )
            self._add(mbo)
            return
        assert order.side == mbo.side, f"Order {order} changed side to {mbo.side}"
        level = self._get_level(order.price, order.side)
        modified = Order.from_mbo(mbo)
        if order.price != mbo.price:
            # Changing price loses priority
            level.orders.remove(order)
            if not level:
                self._remove_level(order.price, mbo.side)
            level = self._get_or_insert_level(mbo.price, mbo.side)
            level.orders.append(modified)
        elif order.size < mbo.size:
            # Increasing size loses priority
            level.orders.remove(order)
            level.orders.append(modified)
        else:
            # Update in place
            level.orders[level.orders.index(order)] = modified
        self.orders_by_id[mbo.order_id] = modified

    def _side_levels(self, side: str) -> SortedDict:
        if side == MBOSide.ASK:
            return self.offers
        if side == MBOSide.BID:
            return self.bids
        raise ValueError(f"Invalid {side =}")

    def _get_level(self, price: int, side: str) -> LevelOrders:
        levels = self._side_levels(side)
        if price not in levels:
            raise KeyError(f"No price level found for {price =} and {side =}")
        return levels[price]

    def _get_or_insert_level(self, price: int, side: str) -> LevelOrders:
        levels = self._side_levels(side)
        if price in levels:
            return levels[price]
        level = LevelOrders(price=price)
        levels[price] = level
        return level

    def _remove_level(self, price: int, side: str) -> None:
        levels = self._side_levels(side)
        levels.pop(price)


@dataclass
class Market:
    books: defaultdict[int, defaultdict[int, Book]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(Book)),
    )

    def get_books_by_pub(self, instrument_id: int) -> defaultdict[int, Book]:
        return self.books[instrument_id]

    def get_book(self, instrument_id: int, publisher_id: int) -> Book:
        return self.books[instrument_id][publisher_id]

    def bbo(
        self,
        instrument_id: int,
        publisher_id: int,
    ) -> tuple[PriceLevel | None, PriceLevel | None]:
        return self.books[instrument_id][publisher_id].bbo()

    def aggregated_bbo(
        self,
        instrument_id: int,
    ) -> tuple[PriceLevel | None, PriceLevel | None]:
        agg_bbo: list[PriceLevel | None] = [None, None]
        # max for bids, min for asks
        for idx, reducer in [(0, max), (1, min)]:
            all_best = [b.bbo()[idx] for b in self.books[instrument_id].values()]
            all_best = [b for b in all_best if b]
            if not all_best:
                continue
            best_price = reducer(b.price for b in all_best)
            best = [b for b in all_best if b.price == best_price]
            agg_bbo[idx] = PriceLevel(
                price=best_price,
                size=sum(b.size for b in best),
                count=sum(b.count for b in best),
            )
        return tuple(agg_bbo)

    def apply(self, mbo: db.MBOMsg) -> None:
        book = self.books[mbo.instrument_id][mbo.publisher_id]
        book.apply(mbo)


def _log_price_level(label: str, level: PriceLevel | None) -> None:
    if level is None:
        logger.info("    {}: None", label)
    else:
        logger.info("    {}: {}", label, level)


def _log_aggregated_book(
    symbol: str, ts: str, bid: PriceLevel | None, ask: PriceLevel | None
) -> None:
    logger.info("{} Aggregated BBO | {}", symbol, ts)
    _log_price_level("Ask", ask)
    _log_price_level("Bid", bid)


# %%
if __name__ == "__main__":
    configure_logging(
        component="order_book",
        debug=_env_flag("ORDER_BOOK_DEBUG"),
        level=os.getenv("ORDER_BOOK_LOG_LEVEL", "INFO"),
        simplified=_env_flag("ORDER_BOOK_SIMPLIFIED_FORMAT", True),
        log_dir=os.getenv("ORDER_BOOK_LOG_DIR"),
        structured_logging=_env_flag("ORDER_BOOK_STRUCTURED_LOGS"),
        include_console=_env_flag("ORDER_BOOK_CONSOLE_OUTPUT", True),
    )

    # Request MBO data starting from the beginning of pre-market trading hours
    # or load the file if we've already downloaded it.
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.getenv(
        "ORDER_BOOK_DATA_PATH",
        default_data_path(os.path.join(_script_dir, "..")),
    )
    if os.path.exists(data_path):
        logger.info("load mbo data path={}", data_path)
        data = db.DBNStore.from_file(data_path)
    else:
        logger.info(
            "Fetching MBO data from Databento for symbols {}",
            FETCH_SYMBOLS,
        )
        # The key is needed only to fetch: a cached file replays offline (#1786).
        _api_key = os.getenv("DATABENTO_API_KEY")
        if not _api_key:
            raise RuntimeError(
                "DATABENTO_API_KEY environment variable is not set. "
                "Export it before running this script."
            )
        client = db.Historical(_api_key)
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        data = client.timeseries.get_range(
            dataset=FETCH_DATASET,
            start=FETCH_START,
            end=FETCH_END,
            symbols=FETCH_SYMBOLS,
            schema=FETCH_SCHEMA,
            path=data_path,
        )

    # Then we parse the symbology into a more usable format
    instrument_map = db.common.symbology.InstrumentMap()
    instrument_map.insert_metadata(data.metadata)

    # Finally, we iterate over each book update
    # %%
    market = Market()
    for mbo in data:
        # And apply it
        market.apply(mbo)
        # If it's the last update in an event, log the state of the aggregated book
        if mbo.flags & db.RecordFlags.F_LAST:
            symbol = (
                instrument_map.resolve(mbo.instrument_id, mbo.pretty_ts_recv.date())
                or ""
            )
            best_bid, best_offer = market.aggregated_bbo(mbo.instrument_id)
            _log_aggregated_book(
                symbol,
                str(mbo.pretty_ts_recv),
                best_bid,
                best_offer,
            )
