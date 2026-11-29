"""Real-Redis integration tests + FastAPI end-to-end middleware/single-user auth/exception tests."""

from __future__ import annotations

import asyncio
from decimal import Decimal

import httpx
import pytest
from fastapi import Depends, FastAPI
from pydantic import BaseModel

from wiib_common.auth import (
    DEFAULT_USER_ID,
    INTERNAL_TOKEN_HEADER,
    InternalApiMiddleware,
    get_current_user_id,
    get_optional_user_id,
    require_admin,
)
from wiib_common.config import DEFAULT_DEV_INTERNAL_API_TOKEN
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException, register_exception_handlers
from wiib_common.i18n import RequestLangMiddleware
from wiib_common.market import DepthStreamCache, MarketStreamChannels, OrderFlowAggregator, TradeRecord
from wiib_common.redis_client import (
    CacheService,
    MarketBroadcaster,
    PredictionQuote,
    RedisClient,
    RedisLockUtil,
)
from wiib_common.runtime import PacedJobGuard, collect_process_metrics
from wiib_common.schemas import Result


async def test_redis_lock_util_real_redis(redis_client: RedisClient) -> None:
    locker = RedisLockUtil(redis_client)

    tok = await locker.try_lock("order:123", timeout_sec=10)
    assert tok is not None
    # Second caller cannot acquire
    assert await locker.try_lock("order:123", timeout_sec=10) is None
    # Wrong owner cannot unlock
    assert await locker.unlock("order:123", "wrong-uuid") is False
    assert await locker.try_lock("order:123", timeout_sec=10) is None
    # Right owner unlocks cleanly
    assert await locker.unlock("order:123", tok) is True

    # Context manager works & raises ACQUIRE_LOCK_FAILED on contention
    async with locker.lock("order:123", lock_timeout_sec=10):
        with pytest.raises(BizException) as exc:
            async with locker.lock("order:123", lock_timeout_sec=10):
                pass
        assert exc.value.code == ErrorCode.ACQUIRE_LOCK_FAILED

    # Released after exiting context
    tok2 = await locker.try_lock("order:123", timeout_sec=10)
    assert tok2 is not None
    await locker.unlock("order:123", tok2)


async def test_zrange_by_score_and_remove_real_redis(redis_client: RedisClient) -> None:
    key = "futures:sl:long:BTCUSDT"
    await redis_client.zadd(key, {"10:sl1": 60000.0, "11:sl2": 62000.0, "12:sl3": 65000.0})

    claimed = await redis_client.zrange_by_score_and_remove(key, 61000.0, "+inf")
    assert claimed == {"11:sl2": 62000.0, "12:sl3": 65000.0}

    # Atomic claim-on-read: second call gets empty dict; 10:sl1 remains untouched
    assert await redis_client.zrange_by_score_and_remove(key, 61000.0, "+inf") == {}
    remaining = await redis_client.zrangebyscore(key, "-inf", "+inf", withscores=True)
    assert remaining == [("10:sl1", 60000.0)]


async def test_market_broadcaster_and_cache_service_real_redis(redis_client: RedisClient) -> None:
    broadcaster = MarketBroadcaster(redis_client)
    cache = CacheService(redis_client)

    ps = redis_client.pubsub()
    await ps.subscribe(
        MarketBroadcaster.CRYPTO_CHANNEL,
        MarketBroadcaster.STREAM_HEALTH_CHANNEL,
        MarketBroadcaster.FEED_PRICE_CHANNEL,
    )
    # Drain initial subscribe acks
    for _ in range(3):
        msg = await ps.get_message(ignore_subscribe_messages=False, timeout=1.0)
        assert msg is not None

    await broadcaster.broadcast_crypto_quote("BTCUSDT", {"price": "65000.5", "ws": True})
    await broadcaster.broadcast_stream_health({"version": 1, "streams": []})
    await broadcaster.publish_feed_price("BTCUSDT", "markprice", Decimal("65001.25"))

    received: dict[str, str] = {}
    for _ in range(3):
        m = await asyncio.wait_for(ps.get_message(ignore_subscribe_messages=True, timeout=2.0), timeout=3.0)
        assert m is not None
        received[str(m["channel"])] = str(m["data"])
    await ps.aclose()

    assert received[MarketBroadcaster.CRYPTO_CHANNEL] == 'BTCUSDT|{"price":"65000.5","ws":true}'
    assert received[MarketBroadcaster.STREAM_HEALTH_CHANNEL] == 'streams|{"version":1,"streams":[]}'
    assert received[MarketBroadcaster.FEED_PRICE_CHANNEL] == '{"symbol":"BTCUSDT","type":"markprice","price":"65001.25"}'

    # CacheService roundtrips
    await cache.set_mark_price("BTCUSDT", Decimal("65100.5"), 1700000123000)
    assert await cache.get_mark_price("BTCUSDT") == Decimal("65100.5")
    assert await cache.get_mark_price_at("BTCUSDT") == 1700000123000

    await cache.put_funding_rate("BTCUSDT", Decimal("0.0001"), 1700008000000, 1700000123000)
    fr = await cache.get_funding_rate("BTCUSDT")
    assert fr is not None and fr.rate == Decimal("0.0001") and fr.next_time == 1700008000000

    await cache.put_prediction_quote(
        PredictionQuote(
            window_start=1700000100,
            up_bid=Decimal("0.51"),
            up_ask=Decimal("0.52"),
            down_bid=Decimal("0.47"),
            down_ask=Decimal("0.48"),
        )
    )
    assert await cache.get_prediction_ask(1700000100, "UP") == Decimal("0.52")
    assert await cache.get_prediction_bid(1700000100, "DOWN") == Decimal("0.47")
    assert await cache.get_prediction_ask(1700000400, "UP") is None

    # BTC TWAP history & 6m pruning
    await cache.add_btc_twap_point(1_000_000, Decimal("90000"))
    await cache.add_btc_twap_point(1_500_000, Decimal("91000"))
    hist = await cache.get_btc_twap_history(0)
    assert hist == [{"time": 1_500_000, "price": "91000"}]


async def test_depth_cache_orderflow_streams_and_paced_guard_real_redis(redis_client: RedisClient) -> None:
    depth_cache = DepthStreamCache(redis_client)
    now_ms = 1_700_000_500_000
    await depth_cache.on_depth_update("BTCUSDT", '{"bids":[["65000","1"]],"asks":[["65001","2"]]}', now_ms - 500)
    assert await depth_cache.get_fresh_depth("BTCUSDT", max_age_ms=1000, now_ms=now_ms) is not None
    assert await depth_cache.get_fresh_depth("BTCUSDT", max_age_ms=200, now_ms=now_ms) is None

    # OrderFlowAggregator & Redis Streams consumer group helpers
    stream_key = f"{MarketStreamChannels.FUTURES_TRADES_PREFIX}BTCUSDT"
    await redis_client.xadd(
        stream_key,
        {"ts": now_ms - 10_000, "p": "60000", "q": "1.0", "bm": "0", "rt": now_ms - 9_990},
        maxlen=1000,
        stream_id=f"{now_ms - 10_000}-0",
    )
    await redis_client.xadd(
        stream_key,
        {"ts": now_ms - 5_000, "p": "60000", "q": "0.5", "bm": "1", "rt": now_ms - 4_990},
        maxlen=1000,
        stream_id=f"{now_ms - 5_000}-0",
    )
    agg = OrderFlowAggregator(redis_client)
    assert await agg.get_last_update_ms("BTCUSDT") == now_ms - 5_000
    metrics = await agg.get_metrics("BTCUSDT", window_seconds=180, now_ms=now_ms)
    assert metrics is not None
    assert metrics.buy_usdt == 60_000.0
    assert metrics.sell_usdt == 30_000.0
    assert metrics.large_buy_usdt == 60_000.0
    assert metrics.large_sell_usdt == 0.0
    assert metrics.cvd == 30_000.0
    assert abs(metrics.imbalance - (1.0 / 3.0)) < 1e-9
    assert metrics.trade_count == 2

    rec = TradeRecord.from_fields({"ts": "1000", "p": "50.5", "rt": "1005"})
    assert rec.price == Decimal("50.5") and rec.received_at == 1005

    # Stream consumer group create (idempotent), xreadgroup, xack
    assert await redis_client.xgroup_create("stream:test:events", "sim", id="0", mkstream=True) is True
    assert await redis_client.xgroup_create("stream:test:events", "sim", id="0", mkstream=True) is False
    msg_id = await redis_client.xadd("stream:test:events", {"type": "create", "windowStart": "100"}, maxlen=100)
    batch = await redis_client.xreadgroup("sim", "c1", {"stream:test:events": ">"}, count=10)
    assert len(batch) == 1 and batch[0][1][0][0] == msg_id
    assert await redis_client.xack("stream:test:events", "sim", msg_id) == 1

    # PacedJobGuard
    guard = PacedJobGuard(redis_client)
    runs = 0

    async def job() -> str:
        nonlocal runs
        runs += 1
        return "ok"

    ran1, res1 = await guard.run_if_due("agent:econ", interval_ms=60_000, fn=job, now_ms=100_000)
    assert ran1 is True and res1 == "ok" and runs == 1
    assert await redis_client.get(PacedJobGuard.redis_key("agent:econ")) == "100000"
    ran2, res2 = await guard.run_if_due("agent:econ", interval_ms=60_000, fn=job, now_ms=130_000)
    assert ran2 is False and res2 is None and runs == 1
    ran3, res3 = await guard.run_if_due("agent:econ", interval_ms=60_000, fn=job, now_ms=160_000)
    assert ran3 is True and res3 == "ok" and runs == 2


async def test_fastapi_single_user_auth_internal_middleware_and_exceptions() -> None:
    app = FastAPI()
    register_exception_handlers(app)

    class _ItemBody(BaseModel):
        qty: int

    @app.get("/api/biz-err")
    async def biz_err() -> Result[None]:
        raise BizException(ErrorCode.BALANCE_NOT_ENOUGH)

    @app.post("/api/validate")
    async def validate(body: _ItemBody) -> Result[int]:
        return Result.ok(body.qty)

    @app.get("/api/crash")
    async def crash() -> Result[None]:
        raise RuntimeError("boom")

    @app.get("/api/me")
    async def me(user_id: int = Depends(get_current_user_id)) -> Result[int]:
        return Result.ok(user_id)

    @app.get("/api/optional")
    async def optional(user_id: int = Depends(get_optional_user_id)) -> Result[int]:
        return Result.ok(user_id)

    @app.get("/api/admin")
    async def admin(user_id: int = Depends(require_admin)) -> Result[int]:
        return Result.ok(user_id)

    @app.get("/internal/ping")
    async def internal_ping() -> dict[str, bool]:
        return {"ok": True}

    app_with_mw = InternalApiMiddleware(
        RequestLangMiddleware(app),
        internal_api_token=DEFAULT_DEV_INTERNAL_API_TOKEN,
    )

    transport = httpx.ASGITransport(app=app_with_mw, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Internal API middleware enforces X-Internal-Token & blocks encoded path bypasses
        r401 = await client.get("/internal/ping")
        assert r401.status_code == 401
        assert r401.text == "internal api unauthorized"

        r401_wrong = await client.get("/internal/ping", headers={INTERNAL_TOKEN_HEADER: "wrong"})
        assert r401_wrong.status_code == 401

        r401_enc = await client.get("/%69nternal/ping")
        assert r401_enc.status_code == 401

        r_int_ok = await client.get("/internal/ping", headers={INTERNAL_TOKEN_HEADER: DEFAULT_DEV_INTERNAL_API_TOKEN})
        assert r_int_ok.status_code == 200 and r_int_ok.json() == {"ok": True}

        # 2. Single-user auth always resolves to DEFAULT_USER_ID (1) without any token
        r_me = await client.get("/api/me")
        assert r_me.status_code == 200 and r_me.json() == {"code": 0, "msg": None, "data": DEFAULT_USER_ID}

        r_opt = await client.get("/api/optional")
        assert r_opt.status_code == 200 and r_opt.json() == {"code": 0, "msg": None, "data": DEFAULT_USER_ID}

        r_admin = await client.get("/api/admin")
        assert r_admin.status_code == 200 and r_admin.json() == {"code": 0, "msg": None, "data": DEFAULT_USER_ID}

        # 3. Localized BizException (HTTP 200 Result envelope)
        r_zh = await client.get("/api/biz-err")
        assert r_zh.status_code == 200
        assert r_zh.json() == {"code": 1003, "msg": "余额不足", "data": None}

        r_en = await client.get("/api/biz-err", headers={"X-Lang": "en"})
        assert r_en.status_code == 200
        assert r_en.json() == {"code": 1003, "msg": "Not enough balance", "data": None}

        # 4. Validation error -> HTTP 200 code=400; unhandled error -> HTTP 200 code=500
        r_val = await client.post("/api/validate", json={"qty": "not-an-int"})
        assert r_val.status_code == 200 and r_val.json()["code"] == 400

        r_500 = await client.get("/api/crash", headers={"X-Lang": "en"})
        assert r_500.status_code == 200
        assert r_500.json() == {"code": 500, "msg": "Something went wrong", "data": None}

    # 5. ProcessMetricsLite shape matches JvmMetricsLite
    pm = collect_process_metrics().to_camel_dict()
    assert set(pm.keys()) == {"heap", "nonHeap", "thread", "gc", "cpuPct", "uptimeSec"}
    assert set(pm["heap"].keys()) == {"used", "committed", "max"}
    assert set(pm["thread"].keys()) == {"current", "peak", "daemon"}
    assert len(pm["gc"]) >= 3


async def test_unhandled_exception_respects_x_lang_with_add_middleware() -> None:
    """Regression: ServerErrorMiddleware runs outside app.add_middleware(RequestLangMiddleware)."""
    app = FastAPI()
    register_exception_handlers(app)
    app.add_middleware(RequestLangMiddleware)

    @app.get("/api/crash")
    async def crash() -> Result[None]:
        raise RuntimeError("boom")

    @app.get("/api/biz")
    async def biz() -> Result[None]:
        raise BizException(ErrorCode.BALANCE_NOT_ENOUGH)

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_en = await client.get("/api/crash", headers={"X-Lang": "en"})
        assert r_en.status_code == 200
        assert r_en.json() == {"code": 500, "msg": "Something went wrong", "data": None}

        r_zh = await client.get("/api/crash")
        assert r_zh.status_code == 200
        assert r_zh.json() == {"code": 500, "msg": "系统错误", "data": None}

        r_biz_en = await client.get("/api/biz", headers={"X-Lang": "en"})
        assert r_biz_en.status_code == 200
        assert r_biz_en.json() == {"code": 1003, "msg": "Not enough balance", "data": None}
