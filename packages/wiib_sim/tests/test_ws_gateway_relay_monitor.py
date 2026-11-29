"""Comprehensive tests for wiib_sim.ws: gateway, broadcast relay (all 7 channels), notifications, and monitor proxy."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from wiib_common.auth import DEFAULT_USER_ID
from wiib_common.config import Settings
from wiib_common.exceptions import register_exception_handlers
from wiib_common.i18n import RequestLangMiddleware
from wiib_common.redis_client import MarketBroadcaster, RedisClient
from wiib_feed.app import create_app as create_feed_app
from wiib_feed.ws_connection import WsConnection
from wiib_sim.ws import (
    WS_POLICY_VIOLATION_CODE,
    FeedInternalClient,
    FeedStreamMonitorRouter,
    NotificationPushService,
    QuoteWsManager,
    SimMonitorTask,
    WsBroadcastRelay,
    create_ws_router,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_tcp(host: str, port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for {host}:{port}")


@pytest.fixture(scope="module")
def ws_redis_url() -> Iterator[str]:
    """Ephemeral local redis-server isolated to test_ws_* tests."""
    redis_bin = shutil.which("redis-server") or "/opt/homebrew/bin/redis-server"
    port = _find_free_port()
    proc = subprocess.Popen(
        [
            redis_bin,
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
            "--save",
            "",
            "--appendonly",
            "no",
            "--loglevel",
            "warning",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_tcp("127.0.0.1", port, timeout=5.0)
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@pytest_asyncio.fixture
async def ws_redis(ws_redis_url: str) -> AsyncIterator[RedisClient]:
    client = RedisClient.from_url(ws_redis_url)
    await client.raw.flushdb()
    try:
        yield client
    finally:
        await client.close()


class _FakeClientSocket:
    """In-memory WebSocket double for fast async fanout, isolation, and dead-socket pruning tests."""

    def __init__(self, *, fail_on_send: bool = False) -> None:
        self.sent: list[dict[str, Any]] = []
        self.fail_on_send = fail_on_send
        self.received_event = asyncio.Event()

    async def send_text(self, text: str) -> None:
        if self.fail_on_send:
            raise RuntimeError("broken pipe")
        self.sent.append(json.loads(text))
        self.received_event.set()


async def test_quote_ws_manager_sub_unsub_ping_pong_and_dead_socket_pruning() -> None:
    manager = QuoteWsManager(max_connections=2)
    s1 = _FakeClientSocket()
    s2 = _FakeClientSocket()
    s3 = _FakeClientSocket()

    assert manager.register(s1, user_id=None) is True  # type: ignore[arg-type]
    assert manager.register(s2, user_id=42) is True  # type: ignore[arg-type]
    # Exceeds max_connections=2
    assert manager.register(s3, user_id=None) is False  # type: ignore[arg-type]
    assert manager.connection_count == 2

    # Ping -> Pong
    await manager.handle_client_message(s1, '{"op":"ping"}')  # type: ignore[arg-type]
    assert s1.sent == [{"op": "pong"}]
    s1.sent.clear()

    # Malformed frames safely ignored
    await manager.handle_client_message(s1, "not-json")  # type: ignore[arg-type]
    await manager.handle_client_message(s1, '["array"]')  # type: ignore[arg-type]

    # Subscribe / Broadcast / Unsubscribe
    await manager.handle_client_message(s1, '{"op":"sub","dest":"/topic/crypto/BTCUSDT"}')  # type: ignore[arg-type]
    await manager.handle_client_message(s2, '{"op":"sub","dest":"/topic/crypto/BTCUSDT"}')  # type: ignore[arg-type]
    assert manager.subscriber_count("/topic/crypto/BTCUSDT") == 2

    delivered = await manager.broadcast("/topic/crypto/BTCUSDT", '{"price":"65000","ws":true}')
    assert delivered == 2
    assert s1.sent == [{"dest": "/topic/crypto/BTCUSDT", "body": '{"price":"65000","ws":true}'}]
    assert s2.sent == [{"dest": "/topic/crypto/BTCUSDT", "body": '{"price":"65000","ws":true}'}]

    # Unsubscribe s1 -> only s2 receives next frame
    s1.sent.clear()
    s2.sent.clear()
    await manager.handle_client_message(s1, '{"op":"unsub","dest":"/topic/crypto/BTCUSDT"}')  # type: ignore[arg-type]
    assert manager.subscriber_count("/topic/crypto/BTCUSDT") == 1
    assert await manager.broadcast("/topic/crypto/BTCUSDT", {"price": "65001"}) == 1
    assert s1.sent == []
    assert s2.sent == [{"dest": "/topic/crypto/BTCUSDT", "body": '{"price":"65001"}'}]

    # Dead socket automatically pruned on send failure
    s2.fail_on_send = True
    assert await manager.broadcast("/topic/crypto/BTCUSDT", '{"price":"65002"}') == 0
    assert manager.subscriber_count("/topic/crypto/BTCUSDT") == 0
    assert manager.user_connection_count(42) == 0
    assert manager.connection_count == 1


async def test_anonymous_vs_authenticated_notification_isolation() -> None:
    """Anonymous sockets can subscribe to /topic/**, NEVER receive /user/queue/notification; users are isolated."""
    manager = QuoteWsManager()
    notif = NotificationPushService(manager)

    anon = _FakeClientSocket()
    user1_tab1 = _FakeClientSocket()
    user1_tab2 = _FakeClientSocket()
    user2 = _FakeClientSocket()

    manager.register(anon, user_id=None)  # type: ignore[arg-type]
    manager.register(user1_tab1, user_id=1)  # type: ignore[arg-type]
    manager.register(user1_tab2, user_id=1)  # type: ignore[arg-type]
    manager.register(user2, user_id=2)  # type: ignore[arg-type]

    # Anonymous attempts to subscribe to /user/queue/notification -> rejected & never enters topic subs
    assert manager.subscribe(anon, "/user/queue/notification") is False  # type: ignore[arg-type]
    assert manager.subscribe(user1_tab1, "/user/queue/notification") is True  # type: ignore[arg-type]
    assert "/user/queue/notification" not in manager.active_destinations()

    # Push unread to user 1 -> reaches BOTH tabs of user 1 ONLY
    delivered = await notif.push_unread(1, 7)
    assert delivered == 2
    expected = [{"dest": "/user/queue/notification", "body": '{"unread":7}'}]
    assert user1_tab1.sent == expected
    assert user1_tab2.sent == expected
    assert anon.sent == []
    assert user2.sent == []

    # Even a stray broadcast to /user/queue/notification leaks to nobody
    assert await manager.broadcast("/user/queue/notification", '{"unread":999}') == 0
    assert anon.sent == []


async def test_ws_broadcast_relay_real_redis_all_7_channels(ws_redis: RedisClient) -> None:
    """Real Redis Pub/Sub -> WsBroadcastRelay -> QuoteWsManager fanout across all 7 channels."""
    manager = QuoteWsManager()
    broadcaster = MarketBroadcaster(ws_redis)
    relay = WsBroadcastRelay(ws_redis, manager)

    # Map each expected destination to its own dedicated fake client socket
    expected_routes = [
        ("/topic/crypto/BTCUSDT", lambda: broadcaster.broadcast_crypto_quote("BTCUSDT", {"price": "65000", "ws": True})),
        ("/topic/futures/ETHUSDT", lambda: broadcaster.broadcast_futures_quote("ETHUSDT", {"mp": "3200", "fws": True})),
        ("/topic/kline/BTCUSDT", lambda: broadcaster.broadcast_kline("BTCUSDT", {"i": "5m", "x": False})),
        ("/topic/depth/BTCUSDT", lambda: broadcaster.broadcast_depth("BTCUSDT", {"ladders": []})),
        ("/topic/prediction/price", lambda: broadcaster.broadcast_prediction("price", {"price": "95000", "ts": 1})),
        ("/topic/prediction/market", lambda: broadcaster.broadcast_prediction("market", {"upBid": "0.51"})),
        ("/topic/prediction/round", lambda: broadcaster.broadcast_prediction("round", {"status": "OPEN"})),
        ("/topic/prediction/activity", lambda: broadcaster.broadcast_prediction("activity", {"side": "UP"})),
        ("/topic/feed/streams", lambda: broadcaster.broadcast_stream_health({"version": 99, "streams": []})),
        ("/topic/monitor/feed", lambda: broadcaster.broadcast_monitor("feed", {"cpuPct": 12})),
        ("/topic/monitor/agent", lambda: broadcaster.broadcast_monitor("agent", {"cpuPct": 25})),
    ]

    sockets: dict[str, _FakeClientSocket] = {}
    for dest, _ in expected_routes:
        sock = _FakeClientSocket()
        manager.register(sock, user_id=None)  # type: ignore[arg-type]
        manager.subscribe(sock, dest)  # type: ignore[arg-type]
        sockets[dest] = sock

    await relay.start()
    try:
        # Also publish a malformed payload (no '|') to ensure listener survives cleanly
        await ws_redis.publish(MarketBroadcaster.CRYPTO_CHANNEL, "malformed-without-pipe")

        for _, publish_fn in expected_routes:
            await publish_fn()

        for dest, sock in sockets.items():
            await asyncio.wait_for(sock.received_event.wait(), timeout=2.0)
            assert len(sock.sent) == 1
            assert sock.sent[0]["dest"] == dest
            assert isinstance(sock.sent[0]["body"], str)
            json.loads(sock.sent[0]["body"])  # valid JSON string

        assert json.loads(sockets["/topic/feed/streams"].sent[0]["body"])["version"] == 99
        assert json.loads(sockets["/topic/monitor/feed"].sent[0]["body"])["cpuPct"] == 12
        assert json.loads(sockets["/topic/monitor/agent"].sent[0]["body"])["cpuPct"] == 25
    finally:
        await relay.stop()


async def test_sim_monitor_task_publishes_process_metrics_to_topic_monitor_sim() -> None:
    manager = QuoteWsManager()
    sock = _FakeClientSocket()
    manager.register(sock, user_id=None)  # type: ignore[arg-type]
    manager.subscribe(sock, SimMonitorTask.DESTINATION)  # type: ignore[arg-type]

    task = SimMonitorTask(manager, interval_sec=0.03)
    task.start()
    try:
        await asyncio.wait_for(sock.received_event.wait(), timeout=2.0)
        frame = sock.sent[0]
        assert frame["dest"] == "/topic/monitor/sim"
        metrics = json.loads(frame["body"])
        assert {"heap", "nonHeap", "thread", "gc", "cpuPct", "uptimeSec"} <= set(metrics.keys())
    finally:
        await task.stop()


def test_fastapi_ws_quotes_endpoint_protocol_auto_user_relay_and_connection_limit(ws_redis_url: str) -> None:
    """Full ASGI WebSocket test: /ws/quotes ping/pong, sub/unsub, auto-bound user_id=1, real Redis relay, notifications, and 1008 limit."""
    manager = QuoteWsManager(max_connections=2)
    notif = NotificationPushService(manager)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        redis_conn = RedisClient.from_url(ws_redis_url)
        await redis_conn.raw.flushdb()
        fastapi_app.state.redis = redis_conn
        relay = WsBroadcastRelay(redis_conn, manager)
        await relay.start()
        try:
            yield
        finally:
            await relay.stop()
            await redis_conn.close()

    app = FastAPI(lifespan=lifespan)
    app.include_router(create_ws_router(manager))

    @app.post("/_test/publish-btc")
    async def _publish_btc() -> dict[str, bool]:
        await MarketBroadcaster(app.state.redis).broadcast_crypto_quote("BTCUSDT", {"price": "66000", "ws": True})
        return {"ok": True}

    @app.post("/_test/push-notif")
    async def _push_notif() -> dict[str, int]:
        return {"delivered": await notif.push_unread(DEFAULT_USER_ID, 5)}

    with TestClient(app) as client, client.websocket_connect("/ws/quotes") as ws_tab1:
        # Auto-bound to DEFAULT_USER_ID=1 without ?token=
        ws_tab1.send_text('{"op":"ping"}')
        assert ws_tab1.receive_json() == {"op": "pong"}
        ws_tab1.send_text('{"op":"sub","dest":"/topic/crypto/BTCUSDT"}')
        ws_tab1.send_text('{"op":"sub","dest":"/user/queue/notification"}')

        # Second tab also auto-binds to DEFAULT_USER_ID=1
        with client.websocket_connect("/ws/quotes") as ws_tab2:
            ws_tab2.send_text('{"op":"sub","dest":"/topic/crypto/BTCUSDT"}')
            ws_tab2.send_text('{"op":"sub","dest":"/user/queue/notification"}')
            ws_tab2.send_text('{"op":"ping"}')
            assert ws_tab2.receive_json() == {"op": "pong"}
            assert manager.connection_count == 2
            assert manager.user_connection_count(DEFAULT_USER_ID) == 2

            # 3rd socket exceeds max_connections=2 -> closed with RFC 6455 Policy Violation (1008)
            with pytest.raises(WebSocketDisconnect) as exc_info, client.websocket_connect("/ws/quotes") as ws_over:
                ws_over.receive_text()
            assert exc_info.value.code == WS_POLICY_VIOLATION_CODE

            # Push notification to user 1 -> BOTH tabs receive it
            assert client.post("/_test/push-notif").json() == {"delivered": 2}
            expected_notif = {"dest": "/user/queue/notification", "body": '{"unread":5}'}
            assert ws_tab1.receive_json() == expected_notif
            assert ws_tab2.receive_json() == expected_notif

            # Publish BTCUSDT quote over real Redis Pub/Sub -> WsBroadcastRelay -> BOTH sockets receive it
            assert client.post("/_test/publish-btc").json() == {"ok": True}
            expected_btc = {"dest": "/topic/crypto/BTCUSDT", "body": '{"price":"66000","ws":true}'}
            assert ws_tab1.receive_json() == expected_btc
            assert ws_tab2.receive_json() == expected_btc

    assert manager.connection_count == 0


async def test_notification_push_from_db_helper() -> None:
    manager = QuoteWsManager()
    sock = _FakeClientSocket()
    manager.register(sock, user_id=9)  # type: ignore[arg-type]

    db = MagicMock()
    db.fetchval = AsyncMock(return_value=4)
    svc = NotificationPushService(manager, db=db)

    delivered = await svc.push_unread_from_db(9)
    assert delivered == 1
    assert sock.sent == [{"dest": "/user/queue/notification", "body": '{"unread":4}'}]


async def test_feed_stream_monitor_router_live_feed_proxy(ws_redis: RedisClient) -> None:
    """Verify /api/monitor/streams & /{name}/retry proxy to wiib_feed directly in single-user mode and wrap Result."""
    # 1. Spin up real wiib_feed ASGI app as upstream target (zero network)
    feed_settings = Settings(INTERNAL_API_TOKEN="shared-internal-tok")
    feed_app = create_feed_app(
        settings=feed_settings,
        redis=ws_redis,
        db=None,
        connect_db=False,
        auto_connect_feeds=False,
    )
    feed_runtime = feed_app.state.runtime
    await feed_runtime.startup()
    retried: list[str] = []
    dummy = WsConnection("Futures", lambda: "", lambda _m: None)
    dummy.reconnect_now = lambda: retried.append("Futures")  # type: ignore[method-assign]
    feed_runtime.registry.register(dummy)

    # 2. Wire wiib_sim FastAPI app with FeedStreamMonitorRouter pointing at feed_app via ASGITransport
    sim_app = FastAPI()
    register_exception_handlers(sim_app)
    sim_app.add_middleware(RequestLangMiddleware)

    feed_http = httpx.AsyncClient(transport=httpx.ASGITransport(app=feed_app), base_url="http://feed.internal")
    feed_client = FeedInternalClient("http://feed.internal", "shared-internal-tok", http_client=feed_http)
    sim_app.include_router(FeedStreamMonitorRouter(feed_client))

    try:
        transport = httpx.ASGITransport(app=sim_app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://sim.test") as client:
            # GET /api/monitor/streams -> proxies GET /internal/streams & wraps in Result.ok(...)
            r_ok = await client.get("/api/monitor/streams")
            assert r_ok.status_code == 200
            body = r_ok.json()
            assert body["code"] == 0
            assert body["data"]["version"] > 0
            assert body["data"]["streams"] == [
                {"name": "Futures", "status": "DISCONNECTED", "lastMessageAt": 0, "reconnectAttempt": 0}
            ]

            # POST /api/monitor/streams/Futures/retry -> invokes reconnect_now()
            r_retry = await client.post("/api/monitor/streams/Futures/retry")
            assert r_retry.status_code == 200
            assert r_retry.json() == {"code": 0, "msg": None, "data": {"ok": True, "name": "Futures"}}
            assert retried == ["Futures"]

            # Upstream failure (wrong internal token -> 401 from feed) -> localized Result.fail(500, ...)
            feed_client.internal_api_token = "bad-token"
            r_fail_en = await client.get("/api/monitor/streams", headers={"X-Lang": "en"})
            assert r_fail_en.status_code == 200
            assert r_fail_en.json()["code"] == 500
            assert "Could not read the feed stream status" in r_fail_en.json()["msg"]

            r_fail_zh = await client.post(
                "/api/monitor/streams/Futures/retry",
                headers={"X-Lang": "zh"},
            )
            assert r_fail_zh.status_code == 200
            assert r_fail_zh.json()["code"] == 500
            assert r_fail_zh.json()["msg"] is not None
    finally:
        await feed_http.aclose()
        await dummy.shutdown()
        await feed_runtime.shutdown()
