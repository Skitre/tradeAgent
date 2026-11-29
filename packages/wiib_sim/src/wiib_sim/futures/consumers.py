"""Real-time market consumers and dynamic trader symbol registry for perpetual futures.

Exact parity with:
- `TraderSymbolService.java`
- `MatchPriceConsumer.java`
- `TradeStreamConsumer.java`
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable, Collection, Sequence
from decimal import Decimal
from typing import Any

from redis.exceptions import ResponseError

from wiib_common.market.binance_rest import BinanceRestClient
from wiib_common.market.depth_cache import TradeRecord
from wiib_common.market.symbols import (
    ALL_FUTURES_SYMBOLS,
    ALL_SPOT_SYMBOLS,
    MarketStreamChannels,
)
from wiib_common.redis_client import CacheService, RedisClient
from wiib_sim.futures.cross_margin import CrossLiquidationService
from wiib_sim.futures.models import PriceTick, TradeHit, now_ms
from wiib_sim.futures.protocols import SpotLimitHitsProtocol
from wiib_sim.futures.settlement import FuturesLiquidationService, FuturesSettlementService

logger = logging.getLogger(__name__)


class TraderSymbolService:
    """Manages dynamic AI Trader watched futures symbols (`futures:trader:watch` & `futures:trader:symbols`).

    - `futures:trader:watch`: ZSet (`member=symbol`, `score=expire_at_ms`), 2-hour TTL window.
    - `futures:trader:symbols`: Set of non-default symbols with open positions OR active watches.
    """

    SYMBOLS_KEY = "futures:trader:symbols"
    WATCH_KEY = "futures:trader:watch"
    WATCH_TTL_MS = 2 * 3_600_000

    def __init__(
        self,
        redis: RedisClient,
        repo: Any,
        *,
        base_futures_symbols: Sequence[str] = ALL_FUTURES_SYMBOLS,
        now_ms_fn: Callable[[], int] | None = None,
    ) -> None:
        self.redis = redis
        self.repo = repo
        self.base_futures_symbols = tuple(base_futures_symbols)
        self._base_set = frozenset(self.base_futures_symbols)
        self._now_ms = now_ms_fn or now_ms
        self._lock = asyncio.Lock()

    async def watch(self, symbols: Collection[str]) -> None:
        expire_at = float(self._now_ms() + self.WATCH_TTL_MS)
        if symbols:
            mapping = {s: expire_at for s in symbols if s}
            if mapping:
                await self.redis.zadd(self.WATCH_KEY, mapping)
        await self.refresh()

    async def all_futures_symbols(self) -> list[str]:
        dynamic = await self.redis.smembers(self.SYMBOLS_KEY)
        ordered = list(self.base_futures_symbols)
        for sym in sorted(dynamic):
            if sym not in self._base_set:
                ordered.append(sym)
        return ordered

    async def refresh(self) -> set[str]:
        """Prune expired watches and sync `futures:trader:symbols` against DB open positions."""
        async with self._lock:
            now = self._now_ms()
            await self.redis.zremrangebyscore(self.WATCH_KEY, "-inf", float(now))
            watched = list(await self.redis.raw.zrange(self.WATCH_KEY, 0, -1))
            open_syms = await self.repo.select_open_symbols()

            wanted = (set(watched) | set(open_syms)) - self._base_set
            current = await self.redis.smembers(self.SYMBOLS_KEY)
            if wanted == current:
                return wanted

            added = sorted(wanted - current)
            removed = sorted(current - wanted)
            if added:
                await self.redis.sadd(self.SYMBOLS_KEY, *added)
            if removed:
                await self.redis.srem(self.SYMBOLS_KEY, *removed)
            logger.info("Trader symbols count=%d +%s -%s", len(wanted), added, removed)
            return wanted


class MatchPriceConsumer:
    """Subscribes to `feed:price` Pub/Sub for `markprice` & `gap` events, with 1m mark K-line gap recovery.

    Persists `sim:match:last-tick-ms` throttled every 5s (and on graceful close after recovery completes).
    """

    LAST_TICK_KEY = "sim:match:last-tick-ms"
    LAST_TICK_WRITE_INTERVAL_MS = 5_000
    MAX_GAP_MS = 60 * 60_000

    def __init__(
        self,
        redis: RedisClient,
        futures_liquidation: FuturesLiquidationService,
        cross_liquidation: CrossLiquidationService,
        rest_client: BinanceRestClient,
        *,
        trade_stream_consumer: TradeStreamConsumer | None = None,
        futures_symbols: Sequence[str] = ALL_FUTURES_SYMBOLS,
        now_ms_fn: Callable[[], int] | None = None,
    ) -> None:
        self.redis = redis
        self.futures_liquidation = futures_liquidation
        self.cross_liquidation = cross_liquidation
        self.rest_client = rest_client
        self.trade_stream_consumer = trade_stream_consumer
        self.futures_symbols = tuple(futures_symbols)
        self._now_ms = now_ms_fn or now_ms

        self._last_tick_write_ms: int = 0
        self._recovered: bool = False
        self._running: bool = False
        self._pubsub: Any | None = None
        self._task: asyncio.Task[None] | None = None
        self._recovery_task: asyncio.Task[None] | None = None
        self._in_flight: set[asyncio.Task[Any]] = set()

    @classmethod
    async def last_alive(cls, redis: RedisClient) -> int:
        try:
            v = await redis.get(cls.LAST_TICK_KEY)
            return int(v) if v is not None else 0
        except Exception as exc:
            logger.warning("[MatchPrice] Failed reading last-tick: %s", exc)
            return 0

    async def open(self) -> None:
        """Subscribe to `feed:price` and optionally trigger startup mark K-line gap recovery."""
        last = await self.last_alive(self.redis)
        self._running = True
        self._pubsub = self.redis.pubsub(ignore_subscribe_messages=True)
        await self._pubsub.subscribe(MarketStreamChannels.PRICE)
        self._task = asyncio.create_task(self._listen_loop(), name="sim-match-price")

        now = self._now_ms()
        if last <= 0 or (now - last) > self.MAX_GAP_MS:
            self._recovered = True
            logger.info("[MatchPrice] Started on %s without gap recovery (last=%s)", MarketStreamChannels.PRICE, last)
            return

        async def _recover() -> None:
            try:
                await self.recover_gap("mark", last, now)
            finally:
                self._recovered = True

        self._recovery_task = asyncio.create_task(_recover(), name="sim-match-gap-recovery")
        logger.info("[MatchPrice] Started with gap recovery window=%dms", now - last)

    async def close(self) -> None:
        self._running = False
        if self._pubsub is not None:
            with contextlib.suppress(Exception):
                await self._pubsub.unsubscribe(MarketStreamChannels.PRICE)
                await self._pubsub.aclose()
            self._pubsub = None
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._recovery_task is not None:
            with contextlib.suppress(Exception):
                await self._recovery_task
            self._recovery_task = None
        if self._in_flight:
            await asyncio.gather(*self._in_flight, return_exceptions=True)
            self._in_flight.clear()
        if self._recovered:
            with contextlib.suppress(Exception):
                await self.redis.set(self.LAST_TICK_KEY, str(self._now_ms()))

    async def _listen_loop(self) -> None:
        assert self._pubsub is not None
        try:
            async for msg in self._pubsub.listen():
                if not self._running:
                    break
                if msg.get("type") != "message":
                    continue
                data = msg.get("data")
                if not isinstance(data, str):
                    continue
                task = asyncio.create_task(self.dispatch(data))
                self._in_flight.add(task)
                task.add_done_callback(self._in_flight.discard)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._running:
                logger.warning("[MatchPrice] Listen loop error: %s", exc)

    async def dispatch(self, body: str) -> None:
        """Process one JSON message from `feed:price` (`markprice` or `gap`)."""
        try:
            obj = json.loads(body)
            msg_type = obj.get("type")
            if msg_type == "markprice":
                symbol = obj.get("symbol")
                price_raw = obj.get("price")
                if not symbol or price_raw is None:
                    return
                mp = Decimal(str(price_raw))
                await self.futures_liquidation.check_on_price_update(symbol, mp)
                await self.cross_liquidation.on_price_tick(symbol, mp)
            elif msg_type == "gap":
                kind = obj.get("kind")
                from_ms = int(obj.get("from", 0))
                to_ms = int(obj.get("to", 0))
                await self.recover_gap(kind, from_ms, to_ms)
            await self.touch_last_tick()
        except Exception as exc:
            logger.warning("[MatchPrice] Dispatch failed body=%s err=%s", body, exc)

    async def recover_gap(self, kind: str | None, from_ms: int, to_ms: int) -> None:
        if to_ms - from_ms > self.MAX_GAP_MS:
            logger.info("[MatchPrice] Gap %s %dms exceeds 1h, skipping", kind, to_ms - from_ms)
            return
        if kind == "mark":
            await self._recover_mark(from_ms, to_ms)
        elif kind == "futures" and self.trade_stream_consumer is not None:
            await self.trade_stream_consumer.recover_gap(True, from_ms, to_ms)
        elif kind == "spot" and self.trade_stream_consumer is not None:
            await self.trade_stream_consumer.recover_gap(False, from_ms, to_ms)
        else:
            logger.warning("[MatchPrice] Unknown or unconfigured gap kind=%s", kind)

    async def _recover_mark(self, from_ms: int, to_ms: int) -> None:
        for symbol in self.futures_symbols:
            try:
                bars = await self.rest_client.mark_bars_1m(symbol, from_ms, to_ms)
                await self.futures_liquidation.recover_gap(symbol, bars)
                await self.cross_liquidation.recover_gap(symbol, bars)
            except Exception as exc:
                logger.warning("[MatchPrice] Mark gap recovery failed symbol=%s err=%s", symbol, exc)

    async def touch_last_tick(self, *, force: bool = False) -> None:
        if not self._recovered and not force:
            return
        now = self._now_ms()
        if not force and (now - self._last_tick_write_ms) < self.LAST_TICK_WRITE_INTERVAL_MS:
            return
        self._last_tick_write_ms = now
        await self.redis.set(self.LAST_TICK_KEY, str(now))


class TradeStreamConsumer:
    """Consumes `market:orderflow:{sym}` and `market:spot-trade:{sym}` (group `sim`, batch 200).

    Triggers SL/TP (non-strict touch, SL before TP) and resting limit orders (strict crossing).
    """

    GROUP = "sim"
    CONSUMER = "sim"
    BATCH = 200
    IDLE_SEC = 0.05
    RETRY_SEC = 1.0
    MAX_GAP_MS = 60 * 60_000

    def __init__(
        self,
        redis: RedisClient,
        cache: CacheService,
        rest_client: BinanceRestClient,
        settlement_service: FuturesSettlementService,
        liquidation_service: FuturesLiquidationService,
        trader_symbol_service: TraderSymbolService,
        *,
        spot_limit_hits: SpotLimitHitsProtocol | None = None,
        futures_symbols: Sequence[str] = ALL_FUTURES_SYMBOLS,
        spot_symbols: Sequence[str] = ALL_SPOT_SYMBOLS,
        now_ms_fn: Callable[[], int] | None = None,
    ) -> None:
        self.redis = redis
        self.cache = cache
        self.rest_client = rest_client
        self.settlement_service = settlement_service
        self.liquidation_service = liquidation_service
        self.trader_symbol_service = trader_symbol_service
        self.spot_limit_hits = spot_limit_hits
        self.futures_symbols = tuple(futures_symbols)
        self.spot_symbols = tuple(spot_symbols)
        self._now_ms = now_ms_fn or now_ms

        self._busy: set[str] = set()
        self._running: bool = False
        self._keys: list[str] = []
        self._group_from: str = "$"
        self._loop_task: asyncio.Task[None] | None = None
        self._batch_tasks: set[asyncio.Task[Any]] = set()

    async def open(self) -> None:
        last = await MatchPriceConsumer.last_alive(self.redis)
        await self.start(last)

    async def start(self, last_alive_ms: int) -> None:
        self._keys = [
            *(f"{MarketStreamChannels.FUTURES_TRADES_PREFIX}{s}" for s in self.futures_symbols),
            *(f"{MarketStreamChannels.SPOT_TRADES_PREFIX}{s}" for s in self.spot_symbols),
        ]
        resume = last_alive_ms > 0 and (self._now_ms() - last_alive_ms) <= self.MAX_GAP_MS
        self._group_from = f"{last_alive_ms}-0" if resume else "$"
        self._running = True

        async def _runner() -> None:
            for key in self._keys:
                existed = await self._ensure_group(key)
                if resume:
                    await self._recover_trimmed(key)
                elif existed:
                    await self._restart_group(key)
            await self._replay_pending()
            await self._read_loop()

        self._loop_task = asyncio.create_task(_runner(), name="sim-trade-stream")

    async def close(self) -> None:
        self._running = False
        if self._loop_task is not None:
            self._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop_task
            self._loop_task = None
        if self._batch_tasks:
            await asyncio.gather(*self._batch_tasks, return_exceptions=True)
            self._batch_tasks.clear()

    async def _ensure_group(self, key: str) -> bool:
        """Create consumer group idempotently; returns True if group already existed."""
        try:
            created = await self.redis.xgroup_create(key, self.GROUP, id=self._group_from, mkstream=True)
            return not created
        except Exception as exc:
            logger.warning("[TradeStream] Failed creating group key=%s err=%s", key, exc)
            return False

    async def _restart_group(self, key: str) -> None:
        try:
            await self.redis.raw.xgroup_destroy(key, self.GROUP)
            await self.redis.xgroup_create(key, self.GROUP, id="$", mkstream=True)
        except Exception as exc:
            logger.warning("[TradeStream] Failed restarting group key=%s err=%s", key, exc)

    async def _recover_trimmed(self, key: str) -> None:
        try:
            groups = await self.redis.raw.xinfo_groups(key)
            last_delivered = None
            for g in groups:
                if g.get("name") == self.GROUP:
                    last_delivered = g.get("last-delivered-id")
                    break
            first = await self.redis.xrange(key, min_id="-", max_id="+", count=1)
            if not last_delivered or not first:
                return
            from_ms = int(str(last_delivered).split("-", 1)[0])
            to_ms = int(str(first[0][0]).split("-", 1)[0])
            if from_ms == 0 or to_ms <= from_ms:
                return
            if to_ms - from_ms > self.MAX_GAP_MS:
                logger.info("[TradeStream] Trimmed gap %dms exceeds 1h key=%s", to_ms - from_ms, key)
                return
            is_fut = key.startswith(MarketStreamChannels.FUTURES_TRADES_PREFIX)
            await self._recover_symbol(is_fut, self._symbol_of(key), from_ms, to_ms)
        except Exception as exc:
            logger.warning("[TradeStream] Trimmed check failed key=%s err=%s", key, exc)

    async def _replay_pending(self) -> None:
        for key in self._keys:
            after = "0"
            while self._running:
                try:
                    res = await self.redis.xreadgroup(self.GROUP, self.CONSUMER, {key: after}, count=self.BATCH)
                except Exception as exc:
                    logger.warning("[TradeStream] Pending replay read failed key=%s err=%s", key, exc)
                    break
                if not res or not res[0][1]:
                    break
                batch = res[0][1]
                await self.process_and_ack(key, batch)
                after = batch[-1][0]

    async def _read_loop(self) -> None:
        while self._running:
            idle = [k for k in self._keys if k not in self._busy]
            if not idle:
                await asyncio.sleep(self.IDLE_SEC)
                continue
            try:
                streams = {k: ">" for k in idle}
                res = await self.redis.xreadgroup(self.GROUP, self.CONSUMER, streams, count=self.BATCH)
            except ResponseError as exc:
                if not self._running:
                    return
                if "NOGROUP" in str(exc):
                    for key in self._keys:
                        await self._ensure_group(key)
                await asyncio.sleep(self.RETRY_SEC)
                continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not self._running:
                    return
                logger.warning("[TradeStream] Read error: %s", exc)
                await asyncio.sleep(self.RETRY_SEC)
                continue

            if not res:
                await asyncio.sleep(self.IDLE_SEC)
                continue

            for key, batch in res:
                if not batch:
                    continue
                self._busy.add(key)

                async def _run_batch(
                    _key: str = key,
                    _batch: list[tuple[str, dict[str, str]]] = batch,
                ) -> None:
                    try:
                        await self.process_and_ack(_key, _batch)
                    finally:
                        self._busy.discard(_key)

                task = asyncio.create_task(_run_batch())
                self._batch_tasks.add(task)
                task.add_done_callback(self._batch_tasks.discard)

    async def process_and_ack(self, key: str, batch: Sequence[tuple[str, dict[str, str]]]) -> None:
        try:
            ticks = [PriceTick.of_trade(TradeRecord.from_fields(fields)) for _, fields in batch if fields]
            if ticks:
                is_fut = key.startswith(MarketStreamChannels.FUTURES_TRADES_PREFIX)
                sym = self._symbol_of(key)
                await TradeHit.run_by_user(await self.hits(is_fut, sym, ticks))
        except Exception as exc:
            logger.error("[TradeStream] Batch failed key=%s count=%d err=%s", key, len(batch), exc, exc_info=exc)

        ids = [record_id for record_id, _ in batch]
        if ids:
            try:
                await self.redis.xack(key, self.GROUP, *ids)
            except Exception as exc:
                logger.warning("[TradeStream] XACK failed key=%s err=%s", key, exc)

    async def recover_gap(self, futures: bool, from_ms: int, to_ms: int) -> None:
        symbols = self.futures_symbols if futures else self.spot_symbols
        for sym in symbols:
            await self._recover_symbol(futures, sym, from_ms, to_ms)

    async def _recover_symbol(self, futures: bool, symbol: str, from_ms: int, to_ms: int) -> None:
        try:
            bars = (
                await self.rest_client.futures_bars_1m(symbol, from_ms, to_ms)
                if futures
                else await self.rest_client.spot_bars_1m(symbol, from_ms, to_ms)
            )
            if not bars:
                return
            ticks = [PriceTick.of_bar(b) for b in bars]
            await TradeHit.run_by_user(await self.hits(futures, symbol, ticks))
        except Exception as exc:
            logger.warning("[TradeStream] Gap recovery failed futures=%s symbol=%s err=%s", futures, symbol, exc)

    async def sweep(self) -> None:
        """30s fallback check (also primary trigger path for dynamic trader symbols without trade streams)."""
        now = self._now_ms()
        for sym in await self.trader_symbol_service.all_futures_symbols():
            price = await self.cache.get_futures_price(sym)
            if price is not None:
                await self._sweep_symbol(True, sym, price, now)
        for sym in self.spot_symbols:
            price = await self.cache.get_crypto_price(sym)
            if price is not None:
                await self._sweep_symbol(False, sym, price, now)

    async def _sweep_symbol(self, futures: bool, symbol: str, price: Decimal, now: int) -> None:
        try:
            await TradeHit.run_by_user(await self.hits(futures, symbol, [PriceTick.of_price(price, now)]))
        except Exception as exc:
            logger.error("[TradeStream] Sweep failed symbol=%s err=%s", symbol, exc)

    async def hits(self, futures: bool, symbol: str, ticks: Sequence[PriceTick]) -> list[TradeHit]:
        if not futures:
            if self.spot_limit_hits is None:
                return []
            return list(await self.spot_limit_hits.limit_hits(symbol, ticks))

        out: list[TradeHit] = list(await self.liquidation_service.stop_hits(symbol, ticks))
        try:
            out.extend(await self.settlement_service.limit_hits(symbol, ticks))
        except Exception as exc:
            logger.error("[TradeStream] Futures limit hit evaluation failed symbol=%s err=%s", symbol, exc)
        return out

    @staticmethod
    def _symbol_of(key: str) -> str:
        if key.startswith(MarketStreamChannels.FUTURES_TRADES_PREFIX):
            return key[len(MarketStreamChannels.FUTURES_TRADES_PREFIX) :]
        return key[len(MarketStreamChannels.SPOT_TRADES_PREFIX) :]
