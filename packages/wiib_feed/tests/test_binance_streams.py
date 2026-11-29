"""Tests for all 17 Binance stream handlers, URL split, KlineStreamCache, ForceOrder, and real Redis writes."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

from wiib_common.config import Settings
from wiib_common.enums import StreamStatus
from wiib_common.market import (
    ALL_CRYPTO_SYMBOLS,
    ALL_FUTURES_SYMBOLS,
    ALL_SPOT_SYMBOLS,
    NON_CRYPTO_FUTURES_SYMBOLS,
    DepthStreamCache,
    KlineBar,
    MarketStreamChannels,
)
from wiib_common.redis_client import CacheService, MarketBroadcaster, RedisClient
from wiib_feed.binance_streams import (
    AggTradeStreamHandler,
    BinanceWsClient,
    CommodityKline5mStreamHandler,
    DepthDiffStreamHandler,
    DepthStreamHandler,
    ForceOrderStreamHandler,
    ForceOrderWriter,
    FundingRateWriter,
    FuturesMiniTickStreamHandler,
    FuturesStreamHandler,
    Kline15mStreamHandler,
    KlineStreamCache,
    KlineStreamHandler,
    SpotAggTradeStreamHandler,
    SpotDepthStreamHandler,
    SpotStreamHandler,
    TraderFuturesStreamHandler,
    TraderMiniTickStreamHandler,
    TradeStreamWriter,
    build_default_handlers,
)
from wiib_feed.order_book import OrderBooks
from wiib_feed.ws_connection import WsConnection


def _mock_conn(*, connected: bool = True, frame_received_at: int = 1_700_000_000_150, url: str = "") -> MagicMock:
    conn = MagicMock(spec=WsConnection)
    conn.is_connected = connected
    conn.frame_received_at = frame_received_at
    conn.url = url
    return conn


def test_all_17_handlers_urls_and_april_2026_split(redis_client: RedisClient) -> None:
    """Verify all 17 handlers exist with exact names, idle thresholds, and /market vs /public URL split."""
    settings = Settings()
    cache = CacheService(redis_client)
    broadcaster = MarketBroadcaster(redis_client)
    depth_cache = DepthStreamCache(redis_client)
    books = OrderBooks(broadcaster)
    kline_cache = KlineStreamCache(None, redis_client)
    fo_writer = ForceOrderWriter(None)

    handlers = build_default_handlers(
        settings,
        redis=redis_client,
        cache_service=cache,
        broadcaster=broadcaster,
        depth_cache=depth_cache,
        order_books=books,
        kline_stream_cache=kline_cache,
        force_order_writer=fo_writer,
    )
    by_name = {h.name: h for h in handlers}
    assert len(handlers) == 17
    assert set(by_name.keys()) == {
        "Spot",
        "SpotAggTrade",
        "SpotDepth",
        "Futures",
        "FuturesMiniTick",
        "AggTrade",
        "ForceOrder",
        "Depth",
        "DepthDiff",
        "Kline5m",
        "CommodityKline5m",
        "Kline15m",
        "Kline1h",
        "Kline4h",
        "Kline1d",
        "TraderFutures",
        "TraderMiniTick",
    }

    # Verify April 2026 /market vs /public split and separate markPrice/miniTicker URLs
    assert "/market/stream?streams=" in by_name["Futures"].build_url()
    assert "@markPrice@1s" in by_name["Futures"].build_url()
    assert "@miniTicker" not in by_name["Futures"].build_url()

    assert "/market/stream?streams=" in by_name["FuturesMiniTick"].build_url()
    assert "@miniTicker" in by_name["FuturesMiniTick"].build_url()
    assert "@markPrice@1s" not in by_name["FuturesMiniTick"].build_url()

    assert by_name["ForceOrder"].build_url() == "wss://fstream.binance.com/market/ws/!forceOrder@arr"
    assert "/public/stream?streams=" in by_name["Depth"].build_url()
    assert "@depth20@100ms" in by_name["Depth"].build_url()
    assert "/public/stream?streams=" in by_name["DepthDiff"].build_url()
    assert "@depth@500ms" in by_name["DepthDiff"].build_url()

    # Verify symbol pools & idle thresholds
    assert len(ALL_SPOT_SYMBOLS) == 17
    assert len(ALL_FUTURES_SYMBOLS) == 16
    assert len(ALL_CRYPTO_SYMBOLS) == 8
    assert len(NON_CRYPTO_FUTURES_SYMBOLS) == 8
    assert by_name["Kline5m"].build_url().count("@kline_5m") == 8
    assert by_name["CommodityKline5m"].build_url().count("@kline_5m") == 8
    assert by_name["Kline15m"].build_url().count("@kline_15m") == 16
    assert by_name["Spot"].max_idle_seconds == 90.0
    assert by_name["ForceOrder"].max_idle_seconds == 120.0
    assert by_name["CommodityKline5m"].max_idle_seconds == 360.0
    assert by_name["TraderFutures"].dynamic_symbols is True
    assert by_name["TraderMiniTick"].dynamic_symbols is True


async def test_spot_and_futures_handlers_real_redis_writes_and_broadcasts(redis_client: RedisClient) -> None:
    cache = CacheService(redis_client)
    broadcaster = MarketBroadcaster(redis_client)
    now = 1_700_000_000_500

    ps = redis_client.pubsub()
    await ps.subscribe(
        MarketBroadcaster.CRYPTO_CHANNEL,
        MarketBroadcaster.FUTURES_CHANNEL,
        MarketBroadcaster.FEED_PRICE_CHANNEL,
    )
    for _ in range(3):
        assert await ps.get_message(ignore_subscribe_messages=False, timeout=1.0) is not None

    try:
        # 1. Spot handler
        spot = SpotStreamHandler(
            "wss://stream.binance.com:9443/ws",
            ("BTCUSDT",),
            redis_client,
            cache,
            broadcaster,
            clock_ms=lambda: now,
        )
        spot.bind(_mock_conn(connected=True))
        await spot.on_message('{"stream":"btcusdt@miniTicker","data":{"e":"24hrMiniTicker","E":1700000000100,"s":"BTCUSDT","c":"65123.45"}}')

        assert await redis_client.get("market:price:BTCUSDT") == "65123.45"
        assert await cache.get_crypto_price("BTCUSDT") == Decimal("65123.45")
        m_spot = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
        assert m_spot is not None
        assert m_spot["data"] == 'BTCUSDT|{"price":"65123.45","ts":1700000000100,"ws":true}'

        await spot.on_disconnected()
        m_disc = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
        assert m_disc is not None
        assert json.loads(str(m_disc["data"]).split("|", 1)[1]) == {
            "price": "65123.45",
            "ts": now,
            "ws": False,
        }

        # 2. Futures + FuturesMiniTick handlers + FundingRateWriter throttle
        funding_writer = FundingRateWriter(cache, clock_ms=lambda: now)
        futures = FuturesStreamHandler(
            "wss://fstream.binance.com/ws",
            ("BTCUSDT",),
            redis_client,
            cache,
            broadcaster,
            funding_writer,
            clock_ms=lambda: now,
        )
        mini = FuturesMiniTickStreamHandler("wss://fstream.binance.com/ws", ("BTCUSDT",), futures)
        f_conn = _mock_conn(connected=True, frame_received_at=1_700_000_000_222)
        m_conn = _mock_conn(connected=True)
        futures.bind(f_conn)
        mini.bind(m_conn)

        mark_frame = (
            '{"stream":"btcusdt@markPrice@1s","data":{"e":"markPriceUpdate","E":1700000000000,'
            '"s":"BTCUSDT","p":"65200.50","r":"0.00010000","T":1700028800000}}'
        )
        await futures.on_message(mark_frame)

        assert await redis_client.get("market:markprice:BTCUSDT") == "65200.50"
        assert await redis_client.get("market:markprice-at:BTCUSDT") == "1700000000222"
        fr = await cache.get_funding_rate("BTCUSDT")
        assert fr is not None
        assert fr.rate == Decimal("0.00010000")
        assert fr.next_time == 1_700_028_800_000

        # Collect futures broadcast + feed:price markprice event
        seen = {}
        for _ in range(2):
            m = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
            assert m is not None
            seen[str(m["channel"])] = str(m["data"])
        assert seen[MarketBroadcaster.FUTURES_CHANNEL] == 'BTCUSDT|{"mp":"65200.50","fws":true}'
        assert json.loads(seen[MarketBroadcaster.FEED_PRICE_CHANNEL]) == {
            "symbol": "BTCUSDT",
            "type": "markprice",
            "price": "65200.50",
        }

        # Funding rate throttle: same nextTime within 5s does NOT rewrite; changed nextTime writes immediately
        now += 1_000
        await funding_writer.write("BTCUSDT", "0.00099999", 1_700_028_800_000)
        fr_still = await cache.get_funding_rate("BTCUSDT")
        assert fr_still is not None and fr_still.rate == Decimal("0.00010000")
        await funding_writer.write("BTCUSDT", "0.00020000", 1_700_057_600_000)
        fr_new = await cache.get_funding_rate("BTCUSDT")
        assert fr_new is not None and fr_new.rate == Decimal("0.00020000") and fr_new.next_time == 1_700_057_600_000

        # MiniTick frame when mini connection is disconnected -> fws=false
        m_conn.is_connected = False
        await mini.on_message(
            '{"stream":"btcusdt@miniTicker","data":{"e":"24hrMiniTicker","s":"BTCUSDT","c":"65205.00"}}'
        )
        assert await redis_client.get("market:futures-price:BTCUSDT") == "65205.00"
        seen2 = {}
        for _ in range(2):
            m = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
            assert m is not None
            seen2[str(m["channel"])] = str(m["data"])
        assert seen2[MarketBroadcaster.FUTURES_CHANNEL] == 'BTCUSDT|{"fp":"65205.00","fws":false}'
        assert json.loads(seen2[MarketBroadcaster.FEED_PRICE_CHANNEL]) == {
            "symbol": "BTCUSDT",
            "type": "futures",
            "price": "65205.00",
        }
    finally:
        await ps.aclose()


async def test_agg_trade_depth_spot_depth_and_force_order_handlers(redis_client: RedisClient) -> None:
    broadcaster = MarketBroadcaster(redis_client)
    depth_cache = DepthStreamCache(redis_client)
    books = OrderBooks(broadcaster)
    writer = TradeStreamWriter(redis_client)

    # 1. Futures AggTrade + Spot AggTrade -> exact 5 fields in Redis Streams
    fut_agg = AggTradeStreamHandler("wss://fstream.binance.com/ws", ("BTCUSDT",), writer, redis_client, broadcaster)
    spot_agg = SpotAggTradeStreamHandler("wss://stream.binance.com:9443/ws", ("DOGEUSDT",), fut_agg, redis_client, broadcaster)
    fut_agg.bind(_mock_conn(frame_received_at=1_700_000_000_150))
    spot_agg.bind(_mock_conn(frame_received_at=1_700_000_000_250))

    await fut_agg.on_message(
        '{"stream":"btcusdt@aggTrade","data":{"e":"aggTrade","E":1700000000130,"s":"BTCUSDT",'
        '"p":"37000.10","q":"0.005","T":1700000000123,"m":false}}'
    )
    await spot_agg.on_message(
        '{"stream":"dogeusdt@aggTrade","data":{"e":"aggTrade","E":1700000000200,"s":"DOGEUSDT",'
        '"p":"0.00001234","q":"12345678","T":1700000000199,"m":true,"M":true}}'
    )

    fut_rows = await redis_client.xrange(f"{MarketStreamChannels.FUTURES_TRADES_PREFIX}BTCUSDT")
    assert len(fut_rows) == 1
    assert fut_rows[0][1] == {
        "ts": "1700000000123",
        "p": "37000.10",
        "q": "0.005",
        "bm": "0",
        "rt": "1700000000150",
    }

    spot_rows = await redis_client.xrange(f"{MarketStreamChannels.SPOT_TRADES_PREFIX}DOGEUSDT")
    assert len(spot_rows) == 1
    assert spot_rows[0][1] == {
        "ts": "1700000000199",
        "p": "0.00001234",
        "q": "12345678",
        "bm": "1",
        "rt": "1700000000250",
    }

    # 2. Futures Depth + DepthDiff + SpotDepth
    depth_h = DepthStreamHandler("wss://fstream.binance.com/ws", ("BTCUSDT",), depth_cache, books)
    depth_h.bind(_mock_conn(frame_received_at=1_700_000_000_300))
    await depth_h.on_message(
        '{"stream":"btcusdt@depth20@100ms","data":{"e":"depthUpdate","s":"BTCUSDT",'
        '"b":[["100.0","1"],["99.9","2"]],"a":[["100.1","1"],["100.2","2"]]}}'
    )
    snap = await depth_cache.snapshot("BTCUSDT")
    assert snap is not None and snap.at_ms == 1_700_000_000_300
    parsed_depth = snap.parsed()
    assert "bids" in parsed_depth and "asks" in parsed_depth and "b" not in parsed_depth

    diff_h = DepthDiffStreamHandler("wss://fstream.binance.com/ws", ("BTCUSDT",), books)
    await diff_h.on_message(
        '{"stream":"btcusdt@depth@500ms","data":{"e":"depthUpdate","s":"BTCUSDT",'
        '"U":157,"u":160,"pu":149,"b":[["99.5","4"]],"a":[]}}'
    )
    ob_snap = books.get_book("BTCUSDT").snapshot()
    assert ob_snap is not None
    assert json.loads(ob_snap)["ladders"][0]["b"] == [[100, 1], [99.9, 2], [99.5, 4]]

    spot_depth_h = SpotDepthStreamHandler("wss://stream.binance.com:9443/ws", ("BTCUSDT",), depth_cache)
    spot_depth_h.bind(_mock_conn(frame_received_at=1_700_000_000_123))
    spot_data = '{"lastUpdateId":160,"bids":[["37000.00","1.5"]],"asks":[["37000.01","0.2"]]}'
    await spot_depth_h.on_message(f'{{"stream":"btcusdt@depth20@100ms","data":{spot_data}}}')
    s_snap = await depth_cache.spot_snapshot("BTCUSDT")
    assert s_snap is not None and s_snap.at_ms == 1_700_000_000_123 and s_snap.json_str == spot_data

    # 3. ForceOrder whitelist filter + async PG insert
    mock_db = MagicMock()
    mock_db.execute = AsyncMock()
    fo_writer = ForceOrderWriter(mock_db, tz_name="Asia/Singapore")
    fo_h = ForceOrderStreamHandler("wss://fstream.binance.com/ws", ("BTCUSDT",), fo_writer)

    # Non-whitelist ignored
    await fo_h.on_message('{"e":"forceOrder","o":{"s":"SHIBUSDT","S":"SELL","p":"0.01","ap":"0.01","q":"100","X":"FILLED","T":1700000000000}}')
    # Whitelisted inserted
    await fo_h.on_message('{"e":"forceOrder","o":{"s":"BTCUSDT","S":"SELL","p":"65000.0","ap":"64990.5","q":"0.25","X":"FILLED","T":1700000000000}}')
    await fo_h.drain()

    mock_db.execute.assert_awaited_once()
    call_args = mock_db.execute.call_args[0]
    assert "INSERT INTO force_order" in call_args[0]
    assert call_args[1] == "BTCUSDT"
    assert call_args[2] == "SELL"
    assert call_args[6] == Decimal("16247.63")  # round2(64990.5 * 0.25) = 16247.625 -> 16247.63


async def test_kline_handlers_persist_then_stream_and_secondary_broadcast_only(redis_client: RedisClient) -> None:
    """Verify 5m crypto kline persists PG -> XADD stream:kline:closed, while commodity/15m only broadcast."""
    broadcaster = MarketBroadcaster(redis_client)
    call_order: list[str] = []

    mock_store = MagicMock()

    async def fake_save(symbol: str, interval: str, bar: KlineBar) -> int:
        call_order.append(f"pg:{symbol}:{interval}:{bar.close_time}")
        return 1

    mock_store.save_closed_bar = AsyncMock(side_effect=fake_save)
    kline_cache = KlineStreamCache(mock_store, redis_client)

    orig_xadd = redis_client.xadd

    async def tracked_xadd(stream: str, fields: dict, **kwargs: object) -> str:
        call_order.append(f"stream:{stream}:{fields['symbol']}")
        return await orig_xadd(stream, fields, **kwargs)  # type: ignore[arg-type]

    redis_client.xadd = tracked_xadd  # type: ignore[method-assign]

    k5m = KlineStreamHandler("wss://fstream.binance.com/ws", ("BTCUSDT",), kline_cache, broadcaster)
    comm_5m = CommodityKline5mStreamHandler("wss://fstream.binance.com/ws", ("XAUUSDT",), k5m)
    k15m = Kline15mStreamHandler("wss://fstream.binance.com/ws", ("BTCUSDT",), k5m)

    ps = redis_client.pubsub()
    await ps.subscribe(MarketBroadcaster.KLINE_CHANNEL)
    assert await ps.get_message(ignore_subscribe_messages=False, timeout=1.0) is not None

    try:
        closed_msg = (
            '{"stream":"btcusdt@kline_5m","data":{"e":"kline","E":1700000123456,"s":"BTCUSDT",'
            '"k":{"t":1700000100000,"T":1700000399999,"s":"BTCUSDT","i":"5m",'
            '"o":"37000.10","c":"37010.50","h":"37020.00","l":"36990.00",'
            '"v":"12.345","x":true,"q":"456789.12","V":"6.1"}}}'
        )
        await k5m.on_message(closed_msg)
        await kline_cache.drain()

        # Verify exact broadcast JSON
        m1 = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
        assert m1 is not None
        assert m1["data"] == (
            'BTCUSDT|{"i":"5m","t":1700000100000,"o":"37000.10","h":"37020.00","l":"36990.00",'
            '"c":"37010.50","v":"12.345","q":"456789.12","V":"6.1","x":true}'
        )

        # Verify strict order: PG persist BEFORE Redis Stream XADD
        assert call_order == ["pg:BTCUSDT:5m:1700000399999", "stream:stream:kline:closed:BTCUSDT"]
        entries = await redis_client.xrange(MarketStreamChannels.KLINE_CLOSED_STREAM)
        assert len(entries) == 1
        assert entries[0][1] == {
            "symbol": "BTCUSDT",
            "interval": "5m",
            "openTime": "1700000100000",
            "closeTime": "1700000399999",
            "open": "37000.10",
            "high": "37020.00",
            "low": "36990.00",
            "close": "37010.50",
            "volume": "12.345",
        }

        # Secondary handlers (CommodityKline5m, Kline15m) broadcast ONLY — never touch PG or stream:kline:closed
        await comm_5m.on_message(closed_msg.replace("BTCUSDT", "XAUUSDT"))
        await k15m.on_message(closed_msg.replace('"5m"', '"15m"'))
        await kline_cache.drain()

        assert mock_store.save_closed_bar.await_count == 1
        assert await redis_client.xlen(MarketStreamChannels.KLINE_CLOSED_STREAM) == 1
    finally:
        await ps.aclose()


async def test_trader_dynamic_symbols_and_ready_check(redis_client: RedisClient) -> None:
    """Port of Java TraderFuturesStreamHandlerTest + BinanceWsReadyTest against real Redis."""
    cache = CacheService(redis_client)
    funding_writer = FundingRateWriter(cache)
    trader = TraderFuturesStreamHandler("wss://fstream.binance.com/ws", redis_client, cache, funding_writer)
    trader_mini = TraderMiniTickStreamHandler(trader)

    c1 = _mock_conn(frame_received_at=1_700_000_000_150, url="")
    c2 = _mock_conn(url="")
    trader.bind(c1)
    trader_mini.bind(c2)

    assert trader.build_url() == ""
    assert trader_mini.build_url() == ""

    # Populate Redis Set -> refresh triggers reconnect_now on both connections with sorted URLs
    await redis_client.sadd(TraderFuturesStreamHandler.SYMBOLS_KEY, "WIFUSDT", "PEPEUSDT")
    await trader.refresh()
    mark_url = "wss://fstream.binance.com/market/stream?streams=pepeusdt@markPrice@1s/wifusdt@markPrice@1s"
    mini_url = "wss://fstream.binance.com/market/stream?streams=pepeusdt@miniTicker/wifusdt@miniTicker"
    assert trader.build_url() == mark_url
    assert trader_mini.build_url() == mini_url
    assert c1.reconnect_now.call_count == 1
    assert c2.reconnect_now.call_count == 1

    # Once connections reflect the target URL, refresh does not reconnect again
    c1.url = mark_url
    c2.url = mini_url
    await trader.refresh()
    assert c1.reconnect_now.call_count == 1
    assert c2.reconnect_now.call_count == 1

    # Messages write prices + funding ONLY
    await trader.on_message(
        '{"stream":"pepeusdt@markPrice@1s","data":{"s":"PEPEUSDT","p":"0.00001234","r":"0.00010000","T":1700004800000}}'
    )
    await trader_mini.on_message(
        '{"stream":"pepeusdt@miniTicker","data":{"s":"PEPEUSDT","c":"0.00001233"}}'
    )
    assert await redis_client.get("market:markprice:PEPEUSDT") == "0.00001234"
    assert await redis_client.get("market:markprice-at:PEPEUSDT") == "1700000000150"
    assert await redis_client.get("market:futures-price:PEPEUSDT") == "0.00001233"
    fr = await cache.get_funding_rate("PEPEUSDT")
    assert fr is not None and fr.rate == Decimal("0.00010000")

    # Clearing Redis Set -> reconnect_now -> empty URL (IDLE)
    await redis_client.delete(TraderFuturesStreamHandler.SYMBOLS_KEY)
    await trader.refresh()
    assert trader.build_url() == ""
    assert c1.reconnect_now.call_count == 2
    assert c2.reconnect_now.call_count == 2

    # BinanceWsClient.is_conn_ready parity (Java BinanceWsReadyTest)
    now = 1_786_200_000_000
    for status, conn_at, last_at, expected in [
        (StreamStatus.CONNECTED, now - 800, now - 100, True),
        (StreamStatus.CONNECTED, now - 800, now - 800, False),
        (StreamStatus.CONNECTED, now - 5_000, now - 5_000, True),
        (StreamStatus.IDLE, 0, 0, True),
        (StreamStatus.CONNECTING, 0, 0, False),
        (StreamStatus.RECONNECTING, now - 9_000, now - 9_000, False),
    ]:
        mock_c = MagicMock(spec=WsConnection)
        mock_c.status = status
        mock_c.connected_at = conn_at
        mock_c.last_message_at = last_at
        assert BinanceWsClient.is_conn_ready(mock_c, now) is expected


async def test_binance_ws_client_open_all_17_streams_ready_and_clean_close(redis_client: RedisClient) -> None:
    """End-to-end BinanceWsClient test: 15 active + 2 IDLE trader streams, ready() transition, clean shutdown."""
    from conftest import FakeWebSocket

    from wiib_feed.health import StreamHealthPublisher, WsConnectionRegistry

    now = 1_700_000_000_000
    settings = Settings()
    cache = CacheService(redis_client)
    broadcaster = MarketBroadcaster(redis_client)
    depth_cache = DepthStreamCache(redis_client)
    books = OrderBooks(broadcaster, clock_ms=lambda: now)
    kline_cache = KlineStreamCache(None, redis_client)
    fo_writer = ForceOrderWriter(None)

    handlers = build_default_handlers(
        settings,
        redis=redis_client,
        cache_service=cache,
        broadcaster=broadcaster,
        depth_cache=depth_cache,
        order_books=books,
        kline_stream_cache=kline_cache,
        force_order_writer=fo_writer,
        clock_ms=lambda: now,
    )
    registry = WsConnectionRegistry(clock_ms=lambda: now)
    health_pub = StreamHealthPublisher(registry, broadcaster)
    sockets: list[FakeWebSocket] = []

    async def ws_factory(url: str) -> FakeWebSocket:
        ws = FakeWebSocket(url)
        sockets.append(ws)
        return ws

    client = BinanceWsClient(handlers, registry, health_pub, ws_factory=ws_factory, clock_ms=lambda: now)
    try:
        await client.open()
        for _ in range(100):
            if len(sockets) == 15 and sum(1 for c in client.connections if c.status == StreamStatus.CONNECTED) == 15:
                break
            await asyncio.sleep(0.01)

        snap = registry.snapshot()
        assert len(snap.streams) == 17
        by_name = {s.name: s for s in snap.streams}
        assert by_name["TraderFutures"].status == StreamStatus.IDLE
        assert by_name["TraderMiniTick"].status == StreamStatus.IDLE
        assert by_name["Futures"].status == StreamStatus.CONNECTED
        assert by_name["FuturesMiniTick"].status == StreamStatus.CONNECTED

        # Before 5s quiet grace and without frames -> not ready
        assert client.ready(now_ms=now + 100) is False
        # After 5s quiet grace -> ready (all 15 CONNECTED + 2 IDLE)
        assert client.ready(now_ms=now + 5_000) is True
    finally:
        await client.close()
        await health_pub.stop()

