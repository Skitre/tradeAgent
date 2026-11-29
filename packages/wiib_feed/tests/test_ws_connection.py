"""Tests for WsConnection (overflow, backoff, watchdog, PONG filtering, status, reconnect_now) and GapTracker."""

from __future__ import annotations

import asyncio
import json

from conftest import FakeWebSocket

from wiib_common.enums import StreamStatus
from wiib_common.redis_client import MarketBroadcaster, RedisClient
from wiib_feed.ws_connection import GapTracker, WsConnection


async def test_ws_connection_overflow_evicts_oldest_and_reports_range() -> None:
    """Port of Java WsConnectionDropTest: oldest frames evicted on overflow, reported once caught up."""
    blocking = asyncio.Event()
    release = asyncio.Event()
    reported: asyncio.Future[tuple[int, int]] = asyncio.get_running_loop().create_future()
    received: list[str] = []

    async def handler(msg: str) -> None:
        received.append(msg)
        if msg == "block":
            blocking.set()
            await release.wait()

    conn = WsConnection(
        "AggTrade",
        lambda: "",
        handler,
        inbox_capacity=16,
    )
    conn.set_on_dropped(lambda f, t: reported.set_result((f, t)) if not reported.done() else None)

    try:
        conn.enqueue("block", 1)
        await asyncio.wait_for(blocking.wait(), timeout=2.0)

        # Fill inbox (16 slots), then enqueue 3 more -> evicts 100, 101, 102
        for i in range(16):
            conn.enqueue(f"f{i}", 100 + i)
        for i in range(3):
            conn.enqueue(f"tail{i}", 9_000 + i)

        assert not reported.done()
        assert conn.dropped_count == 3

        release.set()
        dropped_from, dropped_to = await asyncio.wait_for(reported, timeout=2.0)
        assert (dropped_from, dropped_to) == (100, 102)
        # Strict arrival order preserved for surviving frames (f3..f15 then tail0..tail2)
        assert received[0] == "block"
        assert received[1] == "f3"
        assert received[-1] == "tail2"
    finally:
        await conn.shutdown()


async def test_ws_connection_handler_error_marks_dropped_and_throttles_30s() -> None:
    now = 1_700_000_000_000
    reports: list[tuple[int, int]] = []
    report_ev = asyncio.Event()

    async def handler(msg: str) -> None:
        if msg == "bad":
            raise RuntimeError("XADD failed")

    def on_dropped(f: int, t: int) -> None:
        reports.append((f, t))
        report_ev.set()

    conn = WsConnection(
        "AggTrade",
        lambda: "",
        handler,
        clock_ms=lambda: now,
        drop_report_interval_ms=30_000,
    )
    conn.set_on_dropped(on_dropped)

    try:
        # First failing frame followed by ok frame -> immediate report (100, 100)
        conn.enqueue("bad", 100)
        conn.enqueue("ok", 200)
        await asyncio.wait_for(report_ev.wait(), timeout=2.0)
        assert reports == [(100, 100)]

        # Second failure within 30s -> coalesced / throttled
        report_ev.clear()
        now += 10_000
        conn.enqueue("bad", 300)
        conn.enqueue("ok", 310)
        await asyncio.sleep(0.05)
        assert reports == [(100, 100)]

        # Third failure after 30s -> reports combined [300, 400]
        now += 25_000  # total +35s from first report
        conn.enqueue("bad", 400)
        conn.enqueue("ok", 410)
        await asyncio.wait_for(report_ev.wait(), timeout=2.0)
        assert reports == [(100, 100), (300, 400)]
    finally:
        await conn.shutdown()


async def test_ws_connection_idle_status_and_backoff_and_reconnect_now() -> None:
    """Verify IDLE on empty URL, exponential backoff progression, and reconnect_now() attempt reset."""
    assert WsConnection.BACKOFF_SECONDS == (1.0, 2.0, 5.0, 10.0, 30.0)
    assert WsConnection.INBOX_CAPACITY == 4096

    statuses: list[StreamStatus] = []
    target_url = ""
    attempts = 0
    connected_ev = asyncio.Event()
    sockets: list[FakeWebSocket] = []

    async def ws_factory(url: str) -> FakeWebSocket:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise OSError("connect refused")
        ws = FakeWebSocket(url)
        sockets.append(ws)
        return ws

    conn = WsConnection(
        "TestStream",
        lambda: target_url,
        lambda _msg: None,
        on_connected=lambda _ws: connected_ev.set(),
        ws_factory=ws_factory,
        backoff_seconds=(0.02, 0.04, 0.08),
    )
    conn.set_on_status_change(lambda: statuses.append(conn.status))

    try:
        # 1. Empty URL -> IDLE
        assert conn.status == StreamStatus.DISCONNECTED
        conn.connect()
        assert conn.status == StreamStatus.IDLE
        assert conn.url == ""

        # 2. Populate URL -> fails twice with backoff, succeeds on 3rd attempt
        target_url = "wss://example.test/ws"
        conn.reconnect_now()
        await asyncio.wait_for(connected_ev.wait(), timeout=2.0)
        assert conn.status == StreamStatus.CONNECTED
        assert conn.reconnect_attempt == 0
        assert attempts == 3
        assert StreamStatus.CONNECTING in statuses
        assert StreamStatus.RECONNECTING in statuses
        assert statuses[-1] == StreamStatus.CONNECTED

        # 3. reconnect_now() closes old socket and connects fresh one immediately
        connected_ev.clear()
        old_ws = sockets[-1]
        conn.reconnect_now()
        await asyncio.wait_for(connected_ev.wait(), timeout=2.0)
        assert old_ws.closed is True
        assert len(sockets) == 2
        assert conn.status == StreamStatus.CONNECTED
    finally:
        await conn.shutdown()


async def test_ws_connection_watchdog_ignores_pong_and_reconnects_when_silent() -> None:
    """Silent watchdog triggers reconnect when now - last_message_at > max_idle_ms, ignoring text PONG/ping."""
    now = 1_700_000_000_000
    received: list[str] = []
    sockets: list[FakeWebSocket] = []
    connected_count = 0
    second_connect = asyncio.Event()
    disconnected_ev = asyncio.Event()

    async def ws_factory(url: str) -> FakeWebSocket:
        ws = FakeWebSocket(url)
        sockets.append(ws)
        return ws

    def on_connected(_ws: object) -> None:
        nonlocal connected_count
        connected_count += 1
        if connected_count >= 2:
            second_connect.set()

    conn = WsConnection(
        "WatchdogStream",
        lambda: "wss://example.test/stream",
        lambda msg: received.append(msg),
        on_connected=on_connected,
        on_disconnected=lambda: disconnected_ev.set(),
        max_idle_seconds=5.0,
        watchdog_interval_sec=0.02,
        backoff_seconds=(0.02,),
        ws_factory=ws_factory,
        clock_ms=lambda: now,
    )

    try:
        conn.connect()
        # Wait until first socket connected
        for _ in range(50):
            if conn.is_connected:
                break
            await asyncio.sleep(0.01)
        assert conn.is_connected
        assert conn.last_message_at == now

        # Advance clock 6s (> 5s) and send PONG/ping: MUST NOT refresh last_message_at or enter handler!
        now += 6_000
        sockets[0].push("PONG")
        sockets[0].push("ping")
        await asyncio.wait_for(disconnected_ev.wait(), timeout=2.0)
        assert received == []
        assert sockets[0].closed is True

        # Reconnects automatically via backoff
        await asyncio.wait_for(second_connect.wait(), timeout=2.0)
        assert conn.is_connected
        sockets[1].push('{"data":"live"}')
        for _ in range(50):
            if received:
                break
            await asyncio.sleep(0.01)
        assert received == ['{"data":"live"}']
    finally:
        await conn.shutdown()


async def test_gap_tracker_real_redis_throttle_and_gap_publish(redis_client: RedisClient) -> None:
    """Verify GapTracker 5s Redis throttle, restart Redis recovery, and exact feed:price gap JSON."""
    now = 1_700_000_050_000
    broadcaster = MarketBroadcaster(redis_client)

    ps = redis_client.pubsub()
    await ps.subscribe(MarketBroadcaster.FEED_PRICE_CHANNEL)
    sub_ack = await ps.get_message(ignore_subscribe_messages=False, timeout=1.0)
    assert sub_ack is not None

    try:
        # 1. No memory and no Redis -> does NOT emit gap
        t0 = GapTracker("SpotAggTrade", "spot", redis_client, broadcaster, clock_ms=lambda: now)
        await t0.publish_gap()
        assert await ps.get_message(ignore_subscribe_messages=True, timeout=0.05) is None

        # 2. touch() writes feed:last-msg:{name} and throttles writes within 5s
        await t0.touch(1_700_000_000_000)
        assert await redis_client.get("feed:last-msg:SpotAggTrade") == "1700000000000"
        await t0.touch(1_700_000_001_000)
        await t0.touch(1_700_000_004_999)
        assert await redis_client.get("feed:last-msg:SpotAggTrade") == "1700000000000"  # still throttled
        await t0.touch(1_700_000_005_000)
        assert await redis_client.get("feed:last-msg:SpotAggTrade") == "1700000005000"  # updated at +5s

        # 3. publish_gap() uses in-memory last_ms -> emits exact JSON on feed:price
        await t0.publish_gap()
        msg = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
        assert msg is not None
        assert json.loads(str(msg["data"])) == {
            "type": "gap",
            "kind": "spot",
            "from": 1_700_000_005_000,
            "to": now,
        }

        # 4. Restarted tracker reads persisted Redis value immediately
        t_restarted = GapTracker("SpotAggTrade", "spot", redis_client, broadcaster, clock_ms=lambda: now)
        await t_restarted.publish_gap()
        msg2 = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=2.0)
        assert msg2 is not None
        assert json.loads(str(msg2["data"])) == {
            "type": "gap",
            "kind": "spot",
            "from": 1_700_000_005_000,
            "to": now,
        }
    finally:
        await ps.aclose()
