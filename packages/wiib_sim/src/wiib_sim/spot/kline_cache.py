"""Slim 10-column Binance K-line proxy with Redis v2 bar-aligned caching and singleflight coalescing."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Protocol

from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.market.binance_rest import BinanceRestClient
from wiib_common.redis_client import RedisClient
from wiib_sim.spot.trade_filters import TradeFilterRegistry

logger = logging.getLogger(__name__)


class BStockChecker(Protocol):
    async def is_bstock_symbol(self, symbol: str) -> bool: ...


class KlineOrigin:
    """Origin gateway to Binance REST K-lines with upstream circuit-breaker awareness."""

    def __init__(self, binance_rest: BinanceRestClient) -> None:
        self.binance_rest = binance_rest

    @property
    def blocked(self) -> bool:
        return self.binance_rest.blocked

    async def fetch(
        self,
        *,
        futures: bool,
        symbol: str,
        interval: str,
        limit: int,
        end_time: int | None = None,
    ) -> str | None:
        if futures:
            return await self.binance_rest.get_futures_klines_light(symbol, interval, limit, end_time)
        return await self.binance_rest.get_klines_light(symbol, interval, limit, end_time)


class KlineCacheService:
    """Port of KlineCacheService.java with `kline:v2:...` caching and singleflight coalescing."""

    HISTORY_TTL_MS = 3_600_000  # 1 hour
    EDGE_MS = 2_000
    SMALL = 100
    FULL = 500
    INTERVAL_MS: dict[str, int] = {
        "1m": 60_000,
        "5m": 300_000,
        "15m": 900_000,
        "1h": 3_600_000,
        "4h": 14_400_000,
        "1d": 86_400_000,
    }

    def __init__(
        self,
        kline_origin: KlineOrigin,
        redis: RedisClient,
        trade_filter_registry: TradeFilterRegistry,
        bstock_service: BStockChecker | None = None,
        *,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.origin = kline_origin
        self.redis = redis
        self.trade_filter_registry = trade_filter_registry
        self.bstock_service = bstock_service
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._in_flight: dict[str, asyncio.Future[str | None]] = {}

    async def spot_klines(
        self,
        symbol: str,
        interval: str,
        limit: int = 500,
        end_time: int | None = None,
    ) -> str | None:
        sym = symbol.upper()
        known = sym in self.trade_filter_registry.all_spot()
        if not known and self.bstock_service is not None:
            known = await self.bstock_service.is_bstock_symbol(sym)
        self._check(interval, known)
        return await self._klines(
            futures=False,
            symbol=sym,
            interval=interval,
            limit=limit,
            end_time=end_time,
        )

    async def futures_klines(
        self,
        symbol: str,
        interval: str,
        limit: int = 500,
        end_time: int | None = None,
    ) -> str | None:
        sym = symbol.upper()
        known = sym in self.trade_filter_registry.all_futures()
        self._check(interval, known)
        return await self._klines(
            futures=True,
            symbol=sym,
            interval=interval,
            limit=limit,
            end_time=end_time,
        )

    @classmethod
    def _check(cls, interval: str, symbol_known: bool) -> None:
        if not symbol_known or interval not in cls.INTERVAL_MS:
            raise BizException(ErrorCode.PARAM_ERROR)

    async def _klines(
        self,
        *,
        futures: bool,
        symbol: str,
        interval: str,
        limit: int,
        end_time: int | None,
    ) -> str | None:
        n = min(max(int(limit), 1), self.FULL)
        size = self.SMALL if (futures and n <= self.SMALL) else self.FULL
        sizes = [self.SMALL, self.FULL] if size == self.SMALL else [self.FULL]
        keys = [self._key(futures, symbol, interval, s, end_time) for s in sizes]

        try:
            hits = list(await self.redis.raw.mget(keys))
        except Exception as exc:
            logger.warning("[KlineCache] Redis read failed, falling through keys=%s err=%s", keys, exc)
            hits = []

        for hit, hit_size in zip(hits, sizes, strict=False):
            if hit is not None:
                return self._tail(hit, n, hit_size)

        # Skip upstream fetch & cache write while Binance circuit breaker is open
        if self.origin.blocked:
            return None

        fetch_key = keys[0]
        existing = self._in_flight.get(fetch_key)
        if existing is not None:
            try:
                shared = await asyncio.shield(existing)
                return self._tail(shared, n, size)
            except Exception:
                fresh = await self._fetch(
                    futures=futures,
                    symbol=symbol,
                    interval=interval,
                    size=size,
                    end_time=end_time,
                    key=fetch_key,
                )
                return self._tail(fresh, n, size)

        loop = asyncio.get_running_loop()
        mine: asyncio.Future[str | None] = loop.create_future()
        self._in_flight[fetch_key] = mine
        try:
            fresh = await self._fetch(
                futures=futures,
                symbol=symbol,
                interval=interval,
                size=size,
                end_time=end_time,
                key=fetch_key,
            )
            if not mine.done():
                mine.set_result(fresh)
            return self._tail(fresh, n, size)
        except BaseException as exc:
            if not mine.done():
                mine.set_exception(exc)
            raise
        finally:
            if self._in_flight.get(fetch_key) is mine:
                del self._in_flight[fetch_key]

    async def _fetch(
        self,
        *,
        futures: bool,
        symbol: str,
        interval: str,
        size: int,
        end_time: int | None,
        key: str,
    ) -> str | None:
        fresh = await self.origin.fetch(
            futures=futures,
            symbol=symbol,
            interval=interval,
            limit=size,
            end_time=end_time,
        )
        if fresh is not None:
            ttl_ms = self._ttl_ms(interval, end_time)
            try:
                await self.redis.set(key, fresh, px=max(1, ttl_ms))
            except Exception as exc:
                logger.warning("[KlineCache] Redis write failed key=%s err=%s", key, exc)
        return fresh

    @staticmethod
    def _key(futures: bool, symbol: str, interval: str, size: int, end_time: int | None) -> str:
        kind = "fut" if futures else "spot"
        tail = "latest" if end_time is None else str(end_time)
        return f"kline:v2:{kind}:{symbol}:{interval}:{size}:{tail}"

    def _ttl_ms(self, interval: str, end_time: int | None) -> int:
        ms = self.INTERVAL_MS[interval]
        now = self._now_ms()
        at = now if end_time is None else min(end_time, now)
        close_at = (at // ms + 1) * ms
        edge = (close_at - ms) if close_at > now else close_at
        if (now - edge) < self.EDGE_MS:
            return self.EDGE_MS
        return (close_at - now) if close_at > now else self.HISTORY_TTL_MS

    @staticmethod
    def _tail(raw_json: str | None, n: int, size: int) -> str | None:
        if raw_json is None or n >= size:
            return raw_json
        pos = len(raw_json)
        for _ in range(n):
            pos = raw_json.rfind("],[", 0, pos)
            if pos < 0:
                return raw_json
        return "[" + raw_json[pos + 2 :]
