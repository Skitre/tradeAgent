"""Real-Redis tests for FairLockRegistry, InternalOrderIdempotency, PositionIndex, TraderSymbolService, and Consumers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from decimal import Decimal
from typing import Any

import pytest
import pytest_asyncio
from test_futures_harness import InMemoryFuturesRepo, connect_real_redis, ephemeral_redis_server

from wiib_common.enums import ErrorCode, OrderStatus
from wiib_common.exceptions import BizException
from wiib_common.market.binance_rest import KlineBar
from wiib_common.market.symbols import MarketStreamChannels
from wiib_common.redis_client import CacheService, RedisClient
from wiib_common.schemas import FuturesOrderResponse, SlTpItem, TradeEvent
from wiib_sim.futures.brackets import FuturesLeverageBracketRegistry
from wiib_sim.futures.consumers import MatchPriceConsumer, TraderSymbolService, TradeStreamConsumer
from wiib_sim.futures.helpers import TradeEventPublisher
from wiib_sim.futures.locks import FairLockRegistry, InternalOrderIdempotency
from wiib_sim.futures.models import FuturesPositionRow, TradeHit
from wiib_sim.futures.position_index import FuturesPositionIndexService


@pytest.fixture(scope="module")
def _redis_url() -> Iterator[str]:
    with ephemeral_redis_server() as url:
        yield url


@pytest_asyncio.fixture
async def real_redis(_redis_url: str) -> AsyncIterator[RedisClient]:
    async with connect_real_redis(_redis_url) as client:
        yield client


class TestFairLockRegistry:
    @pytest.mark.asyncio
    async def test_user_lock_fails_immediately_with_1105_and_respects_fifo_queue(self) -> None:
        reg = FairLockRegistry(system_wait_seconds=2.0)

        # User acquires freely
        lease1 = reg.try_lock_as_user("futures:pos:1")
        assert lease1 is not None

        # Second user fails immediately with 1105
        with pytest.raises(BizException) as exc:
            async with reg.user_lock("futures:pos:1"):
                pass
        assert exc.value.code == ErrorCode.ORDER_PROCESSING.code

        # Queue two system waiters in order
        order: list[str] = []

        async def sys_worker(label: str) -> None:
            lease = await reg.try_lock_as_system("futures:pos:1")
            assert lease is not None
            order.append(f"enter-{label}")
            await asyncio.sleep(0.02)
            order.append(f"exit-{label}")
            lease.release()

        t1 = asyncio.create_task(sys_worker("s1"))
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(sys_worker("s2"))
        await asyncio.sleep(0.01)

        # Even as lease1 releases, a user cannot barge ahead of queued system tasks
        lease1.release()
        assert reg.try_lock_as_user("futures:pos:1") is None

        await asyncio.gather(t1, t2)
        assert order == ["enter-s1", "exit-s1", "enter-s2", "exit-s2"]

        # Once queue drains, user can acquire again
        lease_after = reg.try_lock_as_user("futures:pos:1")
        assert lease_after is not None
        lease_after.release()

    @pytest.mark.asyncio
    async def test_system_lock_timeout_and_ordered_helpers(self) -> None:
        reg = FairLockRegistry(system_wait_seconds=0.05)
        lease = reg.try_lock_as_user("futures:pos:9")
        assert lease is not None
        assert await reg.try_lock_as_system("futures:pos:9") is None
        lease.release()

        # Lock ordering helpers acquire sorted ascending pos IDs
        async with reg.lock_symbol_and_positions(1, "BTCUSDT", [5, 2, 5]) as leases:
            assert [lk.key for lk in leases] == [
                "futures:sym:1:BTCUSDT",
                "futures:pos:2",
                "futures:pos:5",
            ]
        async with reg.lock_cross_and_positions(7, [10, 3]) as leases:
            assert [lk.key for lk in leases] == [
                "futures:cross:liq:7",
                "futures:pos:3",
                "futures:pos:10",
            ]


class TestInternalOrderIdempotency:
    @pytest.mark.asyncio
    async def test_replay_in_flight_1106_and_delete_on_error(self, real_redis: RedisClient) -> None:
        idem = InternalOrderIdempotency(real_redis)
        calls = 0

        async def make_order() -> FuturesOrderResponse:
            nonlocal calls
            calls += 1
            return FuturesOrderResponse(
                order_id=42,
                user_id=7,
                symbol="BTCUSDT",
                order_side="OPEN_LONG",
                order_type="MARKET",
                margin_mode="CROSS",
                quantity=Decimal("0.1"),
                leverage=10,
                filled_price=Decimal("60000"),
                filled_amount=Decimal("6000"),
                status=OrderStatus.FILLED.value,
            )

        # First call executes and caches with 10m TTL
        r1 = await idem.execute(7, "req-1", make_order)
        assert r1.code == 0 and r1.data is not None and r1.data.order_id == 42
        assert calls == 1
        ttl = await real_redis.raw.ttl("idem:futures:7:req-1")
        assert 500 <= ttl <= 600

        # Second call replays cached response without re-executing
        r2 = await idem.execute(7, "req-1", make_order)
        assert r2.code == 0 and r2.data is not None and r2.data.order_id == 42
        assert calls == 1

        # Concurrent in-flight request returns code=1106 ORDER_IN_FLIGHT
        gate = asyncio.Event()

        async def slow_action() -> FuturesOrderResponse:
            await gate.wait()
            return await make_order()

        t_slow = asyncio.create_task(idem.execute(7, "req-slow", slow_action))
        await asyncio.sleep(0.03)
        r_inflight = await idem.execute(7, "req-slow", make_order)
        assert r_inflight.code == ErrorCode.ORDER_IN_FLIGHT.code
        assert r_inflight.data is None
        gate.set()
        r_done = await t_slow
        assert r_done.code == 0 and r_done.data is not None and r_done.data.order_id == 42

        # Exception deletes key so caller can retry
        async def failing_action() -> FuturesOrderResponse:
            raise BizException(ErrorCode.FUTURES_INSUFFICIENT_BALANCE)

        with pytest.raises(BizException):
            await idem.execute(7, "req-fail", failing_action)
        assert await real_redis.get("idem:futures:7:req-fail") is None
        r_retry = await idem.execute(7, "req-fail", make_order)
        assert r_retry.code == 0

        # Blank clientRequestId bypasses idempotency
        await idem.execute(7, None, make_order)
        await idem.execute(7, "   ", make_order)
        assert calls == 5


class TestPositionIndexAndRedisConsumers:
    @pytest.mark.asyncio
    async def test_position_index_zset_lifecycle_and_atomic_claim(self, real_redis: RedisClient) -> None:
        repo = InMemoryFuturesRepo()
        cache = CacheService(real_redis)
        idx = FuturesPositionIndexService(repo, cache, FuturesLeverageBracketRegistry())

        pos = await repo.insert_position(
            FuturesPositionRow(
                id=0,
                user_id=1,
                symbol="BTCUSDT",
                side="LONG",
                margin_mode="ISOLATED",
                leverage=10,
                quantity=Decimal("1"),
                entry_price=Decimal("100000"),
                margin=Decimal("10000"),
                stop_losses=[SlTpItem(id="sl1", price=Decimal("95000"), quantity=Decimal("0.5"), created_at=100)],
                take_profits=[SlTpItem(id="tp1", price=Decimal("110000"), quantity=Decimal("0.5"), created_at=100)],
            )
        )
        ok, failed = await idx.reconcile_position_index()
        assert (ok, failed) == (1, 0)

        # Verify LIQ, SL, TP keys exist
        liq_score = await cache.zscore("futures:liq:long:BTCUSDT", str(pos.id))
        assert liq_score is not None and abs(liq_score - 90361.44578313) < 1e-4
        assert await cache.zscore("futures:sl:long:BTCUSDT", f"{pos.id}:sl1") == 95000.0
        assert await cache.zscore("futures:tp:long:BTCUSDT", f"{pos.id}:tp1") == 110000.0

        # Atomic claim removes entry on read
        claimed = await idx.claim_sl_long("BTCUSDT", Decimal("94000"))
        assert f"{pos.id}:sl1" in claimed
        assert await cache.zscore("futures:sl:long:BTCUSDT", f"{pos.id}:sl1") is None

        # Update liq price & unregister all
        await idx.update_liquidation_price(pos.id, "BTCUSDT", "LONG", Decimal("88000"))
        assert await cache.zscore("futures:liq:long:BTCUSDT", str(pos.id)) == 88000.0
        await idx.unregister_all(pos)
        assert await cache.zscore("futures:liq:long:BTCUSDT", str(pos.id)) is None
        assert await cache.zscore("futures:tp:long:BTCUSDT", f"{pos.id}:tp1") is None

    @pytest.mark.asyncio
    async def test_trader_symbol_service_watch_ttl_and_pruning(self, real_redis: RedisClient) -> None:
        repo = InMemoryFuturesRepo()
        clock = [1_000_000]
        svc = TraderSymbolService(real_redis, repo, now_ms_fn=lambda: clock[0])

        # Watch a base symbol (BTCUSDT -> ignored in trader:symbols) + dynamic symbol (WIFUSDT)
        await svc.watch(["BTCUSDT", "WIFUSDT", "PEPEUSDT"])
        syms = await real_redis.smembers(TraderSymbolService.SYMBOLS_KEY)
        assert syms == {"WIFUSDT", "PEPEUSDT"}
        assert "WIFUSDT" in await svc.all_futures_symbols()

        # Open a dynamic position on ARBUSDT; advance clock past 2h watch TTL -> watches pruned, open pos kept!
        await repo.insert_position(
            FuturesPositionRow(
                id=0,
                user_id=1,
                symbol="ARBUSDT",
                side="LONG",
                margin_mode="CROSS",
                leverage=5,
                quantity=Decimal("100"),
                entry_price=Decimal("1"),
                margin=Decimal("20"),
            )
        )
        clock[0] += TraderSymbolService.WATCH_TTL_MS + 1
        wanted = await svc.refresh()
        assert wanted == {"ARBUSDT"}
        assert await real_redis.smembers(TraderSymbolService.SYMBOLS_KEY) == {"ARBUSDT"}

    @pytest.mark.asyncio
    async def test_trade_event_publisher_and_consumers(self, real_redis: RedisClient) -> None:
        # TradeEventPublisher writes to stream:trade-event
        pub = TradeEventPublisher(real_redis)
        await pub.publish(
            TradeEvent(
                type=TradeEvent.LIMIT_FILLED,
                user_id=9,
                position_id=3,
                order_id=11,
                symbol="BTCUSDT",
                side="LONG",
                quantity=Decimal("0.1"),
                price=Decimal("60000"),
                pnl=None,
                at=123456,
            )
        )
        entries = await real_redis.xrange(TradeEvent.STREAM)
        assert len(entries) == 1
        payload = json.loads(entries[0][1]["json"])
        assert payload["type"] == "LIMIT_FILLED"
        assert payload["userId"] == 9
        assert payload["orderId"] == 11

        # MatchPriceConsumer dispatches markprice, gap <= 1h, skips gap > 1h, and updates sim:match:last-tick-ms
        calls: list[tuple[Any, ...]] = []

        class StubLiq:
            async def check_on_price_update(self, sym: str, mp: Decimal) -> None:
                calls.append(("iso_tick", sym, mp))

            async def recover_gap(self, sym: str, bars: Any) -> None:
                calls.append(("iso_gap", sym, len(bars)))

            async def stop_hits(self, sym: str, ticks: Any) -> list[TradeHit]:
                return [
                    TradeHit(tick=0, stop_loss=False, user_id=1, run=lambda: _rec("tp")),
                    TradeHit(tick=0, stop_loss=True, user_id=1, run=lambda: _rec("sl")),
                ]

        class StubCrossLiq:
            async def on_price_tick(self, sym: str, mp: Decimal) -> None:
                calls.append(("cross_tick", sym, mp))

            async def recover_gap(self, sym: str, bars: Any) -> None:
                calls.append(("cross_gap", sym, len(bars)))

        class StubRest:
            async def mark_bars_1m(self, sym: str, f: int, t: int) -> list[KlineBar]:
                return [KlineBar(f, t, Decimal("100"), Decimal("105"), Decimal("95"), Decimal("102"), Decimal("10"))]

            async def futures_bars_1m(self, sym: str, f: int, t: int) -> list[KlineBar]:
                return []

            async def spot_bars_1m(self, sym: str, f: int, t: int) -> list[KlineBar]:
                return []

        class StubSettlement:
            async def limit_hits(self, sym: str, ticks: Any) -> list[TradeHit]:
                return [TradeHit(tick=0, stop_loss=False, user_id=1, run=lambda: _rec("limit"))]

        exec_order: list[str] = []

        async def _rec(tag: str) -> None:
            exec_order.append(tag)

        clock = [500_000]
        consumer = MatchPriceConsumer(
            real_redis,
            StubLiq(),  # type: ignore[arg-type]
            StubCrossLiq(),  # type: ignore[arg-type]
            StubRest(),  # type: ignore[arg-type]
            futures_symbols=("BTCUSDT",),
            now_ms_fn=lambda: clock[0],
        )
        consumer._recovered = True
        await consumer.dispatch(json.dumps({"type": "markprice", "symbol": "BTCUSDT", "price": "65000.5"}))
        assert ("iso_tick", "BTCUSDT", Decimal("65000.5")) in calls
        assert ("cross_tick", "BTCUSDT", Decimal("65000.5")) in calls
        assert await real_redis.get(MatchPriceConsumer.LAST_TICK_KEY) == "500000"

        # Gap <= 1h triggers recovery; gap > 1h skipped
        await consumer.dispatch(json.dumps({"type": "gap", "kind": "mark", "from": 100_000, "to": 200_000}))
        assert ("iso_gap", "BTCUSDT", 1) in calls
        assert ("cross_gap", "BTCUSDT", 1) in calls
        calls.clear()
        await consumer.dispatch(json.dumps({"type": "gap", "kind": "mark", "from": 0, "to": 4_000_000}))
        assert calls == []

        # TradeStreamConsumer: process batch from market:orderflow:BTCUSDT -> SL runs before TP on same tick + XACK
        stream_key = f"{MarketStreamChannels.FUTURES_TRADES_PREFIX}BTCUSDT"
        await real_redis.xgroup_create(stream_key, TradeStreamConsumer.GROUP, id="0", mkstream=True)
        await real_redis.xadd(stream_key, {"ts": "1000", "p": "65000", "q": "1", "bm": "0", "rt": "1000"})
        res = await real_redis.xreadgroup(TradeStreamConsumer.GROUP, TradeStreamConsumer.CONSUMER, {stream_key: ">"}, count=200)
        tsc = TradeStreamConsumer(
            real_redis,
            CacheService(real_redis),
            StubRest(),  # type: ignore[arg-type]
            StubSettlement(),  # type: ignore[arg-type]
            StubLiq(),  # type: ignore[arg-type]
            TraderSymbolService(real_redis, InMemoryFuturesRepo()),
            futures_symbols=("BTCUSDT",),
            spot_symbols=(),
        )
        await tsc.process_and_ack(stream_key, res[0][1])
        # SL executes strictly before TP and limit on tick 0
        assert exec_order[0] == "sl"
        assert set(exec_order) == {"sl", "tp", "limit"}
        # Verified ACKed (0 pending)
        pending = await real_redis.raw.xpending(stream_key, TradeStreamConsumer.GROUP)
        assert pending["pending"] == 0
