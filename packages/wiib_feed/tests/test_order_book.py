"""Tests for OrderBook, OrderBooks, parse_units, and parse_levels (verified bit-for-bit against Java tests)."""

from __future__ import annotations

import asyncio
import json

from wiib_common.redis_client import MarketBroadcaster, RedisClient
from wiib_feed.order_book import Levels, OrderBook, OrderBooks, parse_levels, parse_units


def _lv(*levels: str) -> Levels:
    px: list[int] = []
    qty: list[float] = []
    for entry in levels:
        p_str, q_str = entry.split(":")
        px.append(parse_units(p_str))
        qty.append(float(q_str))
    return Levels(px=tuple(px), qty=tuple(qty))


def _ladder(book: OrderBook, idx: int) -> dict:
    snap = book.snapshot()
    assert snap is not None
    return json.loads(snap)["ladders"][idx]


def _side_compact(book: OrderBook, idx: int, side: str) -> str:
    return json.dumps(_ladder(book, idx)[side], separators=(",", ":"))


def _book_at_100() -> OrderBook:
    book = OrderBook()
    book.on_top(_lv("100.0:1", "99.9:2", "99.8:3"), _lv("100.1:1", "100.2:2", "100.3:3"))
    return book


def test_parse_units_and_levels() -> None:
    """Exact parity with Java DepthParseTest."""
    assert parse_units("64599.20") == 6_459_920_000_000
    assert parse_units("7") == 700_000_000
    assert parse_units("0.00001234") == 1234

    raw = '{"s":"BTCUSDT","b":[["1000.00","16.628"],["6463.80","0.000"]],"a":[]}'
    b = parse_levels(raw, '"b":[')
    assert b.px == (100_000_000_000, 646_380_000_000)
    assert b.qty == (16.628, 0.0)
    assert parse_levels(raw, '"a":[').size == 0

    # Large array (>100 levels)
    items = ",".join(f'["{i}.5","{i}"]' for i in range(1, 101))
    big = f'{{"b":[{items}]}}'
    parsed = parse_levels(big, '"b":[')
    assert parsed.size == 100
    assert parsed.px[99] == 10_050_000_000
    assert parsed.qty[99] == 100.0


def test_order_book_no_snapshot_without_top_or_after_reset_top() -> None:
    book = OrderBook()
    book.on_diff(0, 10, _lv("99.5:4"), _lv())
    assert book.snapshot() is None

    cut = _book_at_100()
    cut.reset_top()
    assert cut.snapshot() is None


def test_order_book_exact_four_step_ladders_match_java() -> None:
    """Exact parity with Java OrderBookTest: bids floor-bucketed, asks ceil-bucketed."""
    book = _book_at_100()

    # Step 0 (tick = 0.1)
    assert _ladder(book, 0)["step"] == "0.1"
    assert _side_compact(book, 0, "b") == "[[100,1],[99.9,2],[99.8,3]]"
    assert _side_compact(book, 0, "a") == "[[100.1,1],[100.2,2],[100.3,3]]"

    # Step 1 (tick * 10 = 1)
    assert _ladder(book, 1)["step"] == "1"
    assert _side_compact(book, 1, "b") == "[[100,1],[99,5]]"
    assert _side_compact(book, 1, "a") == "[[101,6]]"

    # Step 2 (tick * 100 = 10)
    assert _ladder(book, 2)["step"] == "10"

    # Step 3 (tick * 1000 = 100)
    assert _ladder(book, 3)["step"] == "100"
    assert _side_compact(book, 3, "b") == "[[100,1],[0,5]]"
    assert _side_compact(book, 3, "a") == "[[200,6]]"


def test_order_book_diff_chaining_deletion_and_top_authority() -> None:
    # Levels within top-20 use top-20 only; deeper levels appended from diff
    book = _book_at_100()
    assert book.on_diff(0, 10, _lv("99.9:100", "99.5:4"), _lv("100.2:100", "100.6:5")) is True
    assert _side_compact(book, 0, "b") == "[[100,1],[99.9,2],[99.8,3],[99.5,4]]"
    assert _side_compact(book, 0, "a") == "[[100.1,1],[100.2,2],[100.3,3],[100.6,5]]"

    # Qty 0 deletes level
    assert book.on_diff(10, 20, _lv("99.5:0", "99.4:6"), _lv()) is True
    assert _side_compact(book, 0, "b") == "[[100,1],[99.9,2],[99.8,3],[99.4,6]]"

    # Broken pu != last_u clears accumulated diff and restarts from this diff
    assert book.on_diff(25, 30, _lv("99.3:7"), _lv()) is False
    assert _side_compact(book, 0, "b") == "[[100,1],[99.9,2],[99.8,3],[99.3,7]]"
    assert book.on_diff(30, 40, _lv("99.2:8"), _lv()) is True

    # reset_diff clears deeper levels and accepts any pu on next diff
    book.reset_diff()
    assert _side_compact(book, 0, "b") == "[[100,1],[99.9,2],[99.8,3]]"
    assert book.on_diff(999, 1000, _lv("99.3:7"), _lv()) is True


def test_order_book_gcd_tick_max_rows_and_40000_tick_pruning() -> None:
    # GCD tick derivation
    book = OrderBook()
    book.on_top(_lv("100.00:1", "99.50:1", "99.00:1"), _lv("100.50:1", "101.50:1"))
    assert _ladder(book, 0)["step"] == "0.5"
    book.on_top(_lv("100.00:1", "99.90:1"), _lv("100.50:1"))
    assert _ladder(book, 0)["step"] == "0.1"

    # Max 10 rows per side
    bids = _lv(*(f"{1000 - i}.0:1" for i in range(20)))
    asks = _lv(*(f"{1001 + i}.0:1" for i in range(20)))
    b2 = OrderBook()
    b2.on_top(bids, asks)
    assert len(_ladder(b2, 0)["b"]) == OrderBook.ROWS
    assert len(_ladder(b2, 0)["a"]) == OrderBook.ROWS
    assert _ladder(b2, 0)["b"][9] == [991, 1]

    # KEEP_TICKS = 40_000 pruning (tick=0.1 -> keep ±4000 around best)
    b3 = OrderBook()
    b3.on_top(_lv("10000.0:1", "9999.9:1"), _lv("10000.1:1", "10000.2:1"))
    b3.on_diff(0, 10, _lv("9990.0:7", "3000.0:9"), _lv())
    assert _side_compact(b3, 0, "b") == "[[10000,1],[9999.9,1],[9990,7]]"

    # Move price to 20000 -> 9990 pruned on snapshot, 9989 rejected on diff
    b3.on_top(_lv("20000.0:1", "19999.9:1"), _lv("20000.1:1", "20000.2:1"))
    b3.snapshot()
    b3.on_diff(10, 20, _lv("9989.0:5"), _lv())

    b3.on_top(_lv("10000.0:1", "9999.9:1"), _lv("10000.1:1", "10000.2:1"))
    assert _side_compact(b3, 0, "b") == "[[10000,1],[9999.9,1]]"


async def test_order_books_stale_gate_and_real_redis_publish(redis_client: RedisClient) -> None:
    """Exact parity with Java OrderBooksTest against real Redis Pub/Sub."""
    now = 1_700_000_010_000
    broadcaster = MarketBroadcaster(redis_client)
    books = OrderBooks(broadcaster, clock_ms=lambda: now)
    raw = '{"b":[["100.0","1"],["99.9","2"]],"a":[["100.1","1"],["100.2","2"]]}'

    ps = redis_client.pubsub()
    await ps.subscribe(MarketBroadcaster.DEPTH_CHANNEL)
    assert await ps.get_message(ignore_subscribe_messages=False, timeout=1.0) is not None

    try:
        # Stale top_at (> 2000ms) -> skipped
        books.on_top("BTCUSDT", raw, now - OrderBooks.STALE_MS - 1_000)
        await books.publish()
        assert await ps.get_message(ignore_subscribe_messages=True, timeout=0.05) is None

        # Fresh top_at on ETHUSDT -> broadcasts both BTCUSDT and ETHUSDT
        books.on_top("ETHUSDT", raw, now)
        await books.publish()

        received: dict[str, dict] = {}
        for _ in range(2):
            m = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
            assert m is not None
            sym, payload = str(m["data"]).split("|", 1)
            received[sym] = json.loads(payload)

        assert set(received.keys()) == {"BTCUSDT", "ETHUSDT"}
        assert len(received["BTCUSDT"]["ladders"]) == 4
        assert received["BTCUSDT"]["ladders"][0]["step"] == "0.1"
    finally:
        await ps.aclose()
