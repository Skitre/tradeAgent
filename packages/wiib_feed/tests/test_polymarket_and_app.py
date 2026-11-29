"""Tests for PolymarketWsClient, health/monitor publishers, and FastAPI /internal/streams + /health."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import httpx
from conftest import FakeWebSocket

from wiib_common.config import Settings
from wiib_common.enums import StreamStatus
from wiib_common.market import GammaEventSnapshot, PolymarketCryptoPrice, PredictionStreamChannels
from wiib_common.redis_client import CacheService, MarketBroadcaster, RedisClient
from wiib_feed.app import create_app
from wiib_feed.health import ProcessMonitorPublisher, StreamHealthPublisher, WsConnectionRegistry
from wiib_feed.polymarket_client import PolymarketWsClient, RoundInfo
from wiib_feed.ws_connection import WsConnection


def test_polymarket_best_price_order_independent_and_empty() -> None:
    """Exact parity with Java PolymarketBookSnapshotTest."""
    bids = [{"price": "0.40", "size": "10"}, {"price": "0.55", "size": "3"}, {"price": "0.52", "size": "8"}]
    asks = [{"price": "0.60", "size": "5"}, {"price": "0.56", "size": "2"}, {"price": "0.70", "size": "9"}]
    assert PolymarketWsClient.best_price(bids, highest=True) == Decimal("0.55")
    assert PolymarketWsClient.best_price(asks, highest=False) == Decimal("0.56")
    assert PolymarketWsClient.best_price([], highest=True) is None


async def test_polymarket_twap_clob_normalization_rollover_and_lag_real_redis(redis_client: RedisClient) -> None:
    """End-to-end test of Polymarket LiveData TWAP, CLOB quote normalization, 5m rollover, and lag reconnect."""
    # Start at window 1_700_000_100 (multiple of 300: 1_700_000_100 % 300 == 0)
    win1 = 1_700_000_100
    win2 = win1 + 300
    now_ms = (win1 + 10) * 1000

    cache = CacheService(redis_client)
    broadcaster = MarketBroadcaster(redis_client)

    price_client = MagicMock()
    price_client.fetch_gamma_event = AsyncMock(
        side_effect=lambda slug: GammaEventSnapshot(
            event={"slug": slug, "markets": [{"slug": slug}]},
            upstream_time_ms=now_ms + 50,
            local_received_time_ms=now_ms,
            up_token_id=f"up-{slug}",
            down_token_id=f"down-{slug}",
        )
    )
    price_client.fetch_crypto_price = AsyncMock(
        side_effect=lambda ws: (
            PolymarketCryptoPrice(open_price=Decimal("95000.50"), close_price=Decimal("95120.25"), completed=True)
            if ws == win1
            else PolymarketCryptoPrice(open_price=Decimal("95120.25"), close_price=None, completed=False)
        )
    )

    ws_created: list[FakeWebSocket] = []

    async def ws_factory(url: str) -> FakeWebSocket:
        ws = FakeWebSocket(url)
        ws_created.append(ws)
        return ws

    pm = PolymarketWsClient(
        broadcaster,
        cache,
        redis_client,
        price_client,
        ws_factory=ws_factory,
        clock_ms=lambda: now_ms,
        gamma_retry_sec=0.01,
        open_price_interval_sec=0.01,
        close_price_initial_delay_sec=0.01,
        close_price_interval_sec=0.01,
        book_tick_sec=60.0,  # drive tick() manually for determinism
        live_data_ping_sec=60.0,
        clob_ping_sec=60.0,
    )

    ps = redis_client.pubsub()
    await ps.subscribe(MarketBroadcaster.PREDICTION_CHANNEL)
    assert await ps.get_message(ignore_subscribe_messages=False, timeout=1.0) is not None

    try:
        # 1. Open -> connects LiveData, prepares win1, resolves Gamma, connects CLOB, polls openPrice
        await pm.open()
        for _ in range(100):
            if (
                pm.ready()
                and pm.clob_ws is not None
                and pm.clob_ws.is_connected
                and await cache.get_polymarket_open_price(win1) is not None
            ):
                break
            await asyncio.sleep(0.01)

        assert pm.ready() is True
        assert pm.current_round == RoundInfo(win1, f"up-btc-updown-5m-{win1}", f"down-btc-updown-5m-{win1}")
        assert await cache.get_polymarket_open_price(win1) == Decimal("95000.50")

        # Verify Gamma clock calibration cached in prediction:window:{ws}
        official_win = await cache.get_prediction_official_window(win1)
        assert official_win is not None
        assert official_win.start_time_ms == win1 * 1000
        assert official_win.end_time_ms == (win1 + 300) * 1000

        # Verify LiveData subscribe JSON was sent
        live_ws = next(w for w in ws_created if "ws-live-data" in w.url)
        assert '"crypto_prices_twap_sixty"' in live_ws.sent[0]

        # 2. LiveData TWAP message -> prediction:btctwap:history ZSet + price broadcast
        # Snapshot without value is ignored
        await pm.on_live_data_message('{"topic":"crypto_prices_twap_sixty","payload":{"data":[]}}')
        assert await cache.get_btc_twap_history(0) == []

        await pm.on_live_data_message(
            f'{{"topic":"crypto_prices_twap_sixty","payload":{{"value":95050.25,"timestamp":{now_ms}}}}}'
        )
        hist = await cache.get_btc_twap_history(0)
        assert hist == [{"time": now_ms, "price": "95050.25"}]
        m_price = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
        assert m_price is not None
        assert m_price["data"] == f'price|{{"price":"95050.25","ts":{now_ms}}}'

        # 3. CLOB book + price_change (bid=0 / ask=1 -> None) + last_trade_price
        up_id = f"up-btc-updown-5m-{win1}"
        down_id = f"down-btc-updown-5m-{win1}"
        await pm.on_clob_message(
            json.dumps(
                [
                    {
                        "event_type": "book",
                        "asset_id": up_id,
                        "bids": [{"price": "0.52", "size": "10"}],
                        "asks": [{"price": "0.54", "size": "5"}],
                        "timestamp": str(now_ms),
                    },
                    {
                        "event_type": "price_change",
                        "timestamp": str(now_ms),
                        "price_changes": [{"asset_id": down_id, "best_bid": "0", "best_ask": "1"}],
                    },
                    {
                        "event_type": "last_trade_price",
                        "asset_id": up_id,
                        "price": "0.54",
                        "size": "100",
                        "timestamp": str(now_ms // 1000),  # seconds -> normalized to ms
                    },
                ]
            )
        )
        await pm.tick()

        quote = await cache.get_prediction_quote(win1)
        assert quote is not None
        assert quote.up_bid == Decimal("0.52")
        assert quote.up_ask == Decimal("0.54")
        assert quote.down_bid is None
        assert quote.down_ask is None

        # Drain activity + market broadcasts
        got_topics: dict[str, dict] = {}
        for _ in range(3):
            m = await ps.get_message(ignore_subscribe_messages=True, timeout=0.5)
            if m is None:
                break
            topic, body = str(m["data"]).split("|", 1)
            got_topics[topic] = json.loads(body)
        assert got_topics["activity"] == {"outcome": "Up", "side": "UP", "amount": 54.0, "ts": (now_ms // 1000) * 1000}
        assert got_topics["market"]["upBid"] == "0.52"
        assert got_topics["market"]["downBid"] is None
        assert got_topics["market"]["downAsk"] is None

        # 4. Lag detection after 10s life: CLOB > 3000ms triggers reconnect_now()
        assert pm.clob_ws is not None
        now_ms += 11_000  # still inside win1 (+21s of 300s)
        assert pm.reconnect_if_lagging(pm.clob_ws, pm.book_updated_at_ms, pm.CLOB_MAX_LAG_MS) is True

        # 5. 5-minute rollover into win2 -> lock(win1), create(win2), syncopen(win2), settle(win1)
        now_ms = (win2 + 1) * 1000
        await pm.tick()

        for _ in range(100):
            if (
                await cache.get_polymarket_open_price(win2) is not None
                and await cache.get_polymarket_close_price(win1) is not None
            ):
                break
            await asyncio.sleep(0.01)

        assert await cache.get_polymarket_open_price(win2) == Decimal("95120.25")
        assert await cache.get_polymarket_close_price(win1) == Decimal("95120.25")

        stream_events = await redis_client.xrange(PredictionStreamChannels.ROUND_STREAM)
        pairs = [(fields["type"], int(fields["windowStart"])) for _, fields in stream_events]
        assert ("lock", win1) in pairs
        assert ("create", win2) in pairs
        assert ("syncopen", win2) in pairs
        assert ("settle", win1) in pairs
        # Strict FIFO ordering: lock(win1) precedes create(win2) precedes settle(win1)
        assert pairs.index(("lock", win1)) < pairs.index(("create", win2)) < pairs.index(("settle", win1))
    finally:
        await pm.close()
        await ps.aclose()


async def test_health_registry_stream_publisher_and_monitor_publisher_real_redis(redis_client: RedisClient) -> None:
    """Verify monotonic health version, serialized ws:broadcast:stream-health, and ws:broadcast:monitor."""
    broadcaster = MarketBroadcaster(redis_client)
    registry = WsConnectionRegistry()
    pub = StreamHealthPublisher(registry, broadcaster)
    monitor = ProcessMonitorPublisher(broadcaster, service_code="feed")

    # Monotonic version even within the same millisecond
    v1 = registry.snapshot().version
    v2 = registry.snapshot().version
    assert v2 > v1

    c1 = WsConnection("Spot", lambda: "", lambda _m: None)
    registry.register(c1)

    ps = redis_client.pubsub()
    await ps.subscribe(MarketBroadcaster.STREAM_HEALTH_CHANNEL, MarketBroadcaster.MONITOR_CHANNEL)
    for _ in range(2):
        assert await ps.get_message(ignore_subscribe_messages=False, timeout=1.0) is not None

    try:
        pub.publish()
        pub.publish()
        await pub.flush()

        h1 = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
        h2 = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
        assert h1 is not None and h2 is not None
        snap1 = json.loads(str(h1["data"]).split("|", 1)[1])
        snap2 = json.loads(str(h2["data"]).split("|", 1)[1])
        assert snap2["version"] > snap1["version"]
        assert snap1["streams"][0]["name"] == "Spot"
        assert snap1["streams"][0]["status"] == StreamStatus.DISCONNECTED

        await monitor.publish_once()
        m_mon = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
        assert m_mon is not None
        code, payload = str(m_mon["data"]).split("|", 1)
        assert code == "feed"
        metrics = json.loads(payload)
        assert {"heap", "nonHeap", "thread", "gc", "cpuPct", "uptimeSec"} <= set(metrics.keys())
    finally:
        await pub.stop()
        await c1.shutdown()
        await ps.aclose()


async def test_fastapi_internal_streams_auth_and_health(redis_client: RedisClient) -> None:
    """Verify InternalApiMiddleware (401), /internal/streams, /retry, and direct-active /health."""
    settings = Settings(INTERNAL_API_TOKEN="feed-secret")
    app = create_app(
        settings=settings,
        redis=redis_client,
        db=None,
        connect_db=False,
        auto_connect_feeds=False,
    )
    runtime = app.state.runtime
    await runtime.startup()

    retried: list[str] = []
    dummy = WsConnection("Spot", lambda: "", lambda _m: None)
    dummy.reconnect_now = lambda: retried.append("Spot")  # type: ignore[method-assign]
    runtime.registry.register(dummy)

    try:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Missing or wrong X-Internal-Token -> 401
            r_no_tok = await client.get("/internal/streams")
            assert r_no_tok.status_code == 401
            assert r_no_tok.text == "internal api unauthorized"

            r_bad_tok = await client.get("/internal/streams", headers={"X-Internal-Token": "wrong"})
            assert r_bad_tok.status_code == 401

            # 2. Valid token -> GET /internal/streams returns raw StreamHealthSnapshot
            hdr = {"X-Internal-Token": "feed-secret"}
            r_list = await client.get("/internal/streams", headers=hdr)
            assert r_list.status_code == 200
            body = r_list.json()
            assert body["version"] > 0
            assert body["streams"] == [
                {"name": "Spot", "status": "DISCONNECTED", "lastMessageAt": 0, "reconnectAttempt": 0}
            ]

            # 3. POST /internal/streams/{name}/retry
            r_retry_ok = await client.post("/internal/streams/Spot/retry", headers=hdr)
            assert r_retry_ok.status_code == 200
            assert r_retry_ok.json() == {"ok": True, "name": "Spot"}
            assert retried == ["Spot"]

            r_retry_miss = await client.post("/internal/streams/Unknown/retry", headers=hdr)
            assert r_retry_miss.status_code == 200
            assert r_retry_miss.json() == {"ok": False, "name": "Unknown"}

            # 4. Removed /internal/handoff/** routes are not mounted (404 Result envelope)
            r_handoff = await client.get("/internal/handoff/status", headers=hdr)
            assert r_handoff.status_code == 200
            assert r_handoff.json()["code"] == 404

            # 5. Public /health endpoint reflects intake readiness directly
            r_health0 = await client.get("/health")
            assert r_health0.status_code == 200
            assert r_health0.json() == {
                "status": "ok",
                "service": "feed",
                "ready": False,
                "binanceReady": False,
                "polymarketReady": False,
            }

            binance_ready = True
            polymarket_ready = False
            runtime.binance_client.ready = lambda: binance_ready  # type: ignore[method-assign]
            runtime.polymarket_client.ready = lambda: polymarket_ready  # type: ignore[method-assign]
            r_health1 = await client.get("/health")
            assert r_health1.json()["ready"] is False
            assert r_health1.json()["binanceReady"] is True
            assert r_health1.json()["polymarketReady"] is False

            polymarket_ready = True
            r_health2 = await client.get("/health")
            assert r_health2.json() == {
                "status": "ok",
                "service": "feed",
                "ready": True,
                "binanceReady": True,
                "polymarketReady": True,
            }
    finally:
        await dummy.shutdown()
        await runtime.shutdown()
