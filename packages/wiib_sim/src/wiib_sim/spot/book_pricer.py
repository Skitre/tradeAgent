"""Order book VWAP fill pricer with stale-book clamp against latest trade stream."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any

from wiib_common.market.depth_cache import DepthSnapshot, DepthStreamCache, TradeRecord
from wiib_common.market.symbols import MarketStreamChannels, round8, to_decimal
from wiib_common.redis_client import RedisClient

logger = logging.getLogger(__name__)
_ZERO = Decimal("0")


class BookFillPricer:
    """Port of BookFillPricer.java for both spot and perpetual futures fill pricing.

    - Walks top-20 depth snapshot (`market:spot-depth:{sym}` or `market:depth:{sym}`) when <= 1000ms old.
    - Overflow beyond 20 levels fills at the 20th (last) level's price.
    - Returns VWAP rounded to scale 8 HALF_UP.
    - Stale-book clamp: compares book timestamp (`book["E"]` vs `latest.ts` for futures;
      `snap.at_ms` vs `latest.received_at` for spot) against latest `XREVRANGE ... COUNT 1` trade;
      if book is older, clamps worse-for-taker (`max` for buy, `min` for sell).
    """

    MAX_AGE_MS = 1_000
    PRICE_SCALE = 8

    def __init__(
        self,
        depth_cache: DepthStreamCache,
        redis: RedisClient,
        *,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.depth_cache = depth_cache
        self.redis = redis
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))

    async def futures(
        self,
        symbol: str,
        buy: bool,
        qty: Decimal,
        fallback: Decimal,
        price_at: int | None = None,
    ) -> Decimal:
        """Compute futures market/triggered fill price."""
        fb = to_decimal(fallback)
        if price_at is not None and (self._now_ms() - price_at) > self.MAX_AGE_MS:
            return fb
        snap = await self.depth_cache.snapshot(symbol)
        return await self._fill(snap, f"{MarketStreamChannels.FUTURES_TRADES_PREFIX}{symbol}", buy, to_decimal(qty), fb)

    async def futures_triggered(
        self,
        symbol: str,
        buy: bool,
        qty: Decimal,
        price: Decimal,
        price_at: int,
    ) -> Decimal:
        """Convenience alias for triggered SL/TP/liquidation orders with trigger timestamp."""
        return await self.futures(symbol, buy, qty, price, price_at=price_at)

    async def spot(
        self,
        symbol: str,
        buy: bool,
        qty: Decimal,
        fallback: Decimal,
    ) -> Decimal:
        """Compute spot/bStock market fill price."""
        fb = to_decimal(fallback)
        snap = await self.depth_cache.spot_snapshot(symbol)
        return await self._fill(snap, f"{MarketStreamChannels.SPOT_TRADES_PREFIX}{symbol}", buy, to_decimal(qty), fb)

    async def futures_within_limit(
        self,
        symbol: str,
        buy: bool,
        qty: Decimal,
        limit: Decimal,
        fallback: Decimal,
    ) -> Decimal | None:
        """Return immediate fill price if book fills full `qty` within `limit`, else None (rests on book)."""
        snap = await self.depth_cache.snapshot(symbol)
        return await self._within_limit(
            snap,
            f"{MarketStreamChannels.FUTURES_TRADES_PREFIX}{symbol}",
            buy,
            to_decimal(qty),
            to_decimal(limit),
            to_decimal(fallback),
        )

    async def spot_within_limit(
        self,
        symbol: str,
        buy: bool,
        qty: Decimal,
        limit: Decimal,
        fallback: Decimal,
    ) -> Decimal | None:
        """Return immediate spot fill price if book fills full `qty` within `limit`, else None."""
        snap = await self.depth_cache.spot_snapshot(symbol)
        return await self._within_limit(
            snap,
            f"{MarketStreamChannels.SPOT_TRADES_PREFIX}{symbol}",
            buy,
            to_decimal(qty),
            to_decimal(limit),
            to_decimal(fallback),
        )

    async def _fill(
        self,
        snap: DepthSnapshot | None,
        trades_key: str,
        buy: bool,
        qty: Decimal,
        fallback: Decimal,
    ) -> Decimal:
        try:
            book = self._fresh_book(snap)
            vwap = self._walk(book, buy, qty, None) if book is not None else None
            if vwap is None or snap is None or book is None:
                return fallback
            return await self._cap_by_latest(book, snap.at_ms, trades_key, buy, vwap)
        except Exception as exc:
            logger.warning("[BookFill] Walk failed, using fallback trades=%s err=%s", trades_key, exc)
            return fallback

    async def _within_limit(
        self,
        snap: DepthSnapshot | None,
        trades_key: str,
        buy: bool,
        qty: Decimal,
        limit: Decimal,
        fallback: Decimal,
    ) -> Decimal | None:
        try:
            book = self._fresh_book(snap)
            if book is not None and snap is not None:
                vwap = self._walk(book, buy, qty, limit)
                if vwap is None:
                    return None
                capped = await self._cap_by_latest(book, snap.at_ms, trades_key, buy, vwap)
                return self._reachable(capped, buy, limit)
        except Exception as exc:
            logger.warning("[BookFill] Limit walk failed, checking fallback trades=%s err=%s", trades_key, exc)
        return self._reachable(fallback, buy, limit)

    @staticmethod
    def _reachable(price: Decimal, buy: bool, limit: Decimal) -> Decimal | None:
        if buy:
            return price if price <= limit else None
        return price if price >= limit else None

    def _fresh_book(self, snap: DepthSnapshot | None) -> dict[str, Any] | None:
        if snap is None or (self._now_ms() - snap.at_ms) > self.MAX_AGE_MS:
            return None
        parsed = snap.parsed()
        return parsed if isinstance(parsed, dict) else None

    @classmethod
    def _walk(
        cls,
        book: dict[str, Any],
        buy: bool,
        qty: Decimal,
        limit: Decimal | None,
    ) -> Decimal | None:
        if qty <= 0:
            return None
        levels = book.get("asks" if buy else "bids")
        if not levels:
            return None

        left = qty
        amount = _ZERO
        last_price: Decimal | None = None
        for level in levels:
            level_price = to_decimal(level[0])
            if limit is not None and cls._reachable(level_price, buy, limit) is None:
                return None
            last_price = level_price
            level_qty = to_decimal(level[1])
            take = min(left, level_qty)
            amount += take * level_price
            left -= take
            if left == 0:
                break

        if last_price is None:
            return None
        if left > 0:
            amount += left * last_price
        return round8(amount / qty)

    async def _cap_by_latest(
        self,
        book: dict[str, Any],
        snap_at: int,
        trades_key: str,
        buy: bool,
        vwap: Decimal,
    ) -> Decimal:
        latest = await self._latest_trade(trades_key)
        if latest is None:
            return vwap
        if "E" in book and book["E"] is not None:
            book_older = int(book["E"]) < latest.ts
        else:
            book_older = snap_at < latest.received_at
        if not book_older:
            return vwap
        return max(vwap, latest.price) if buy else min(vwap, latest.price)

    async def _latest_trade(self, key: str) -> TradeRecord | None:
        try:
            records = await self.redis.xrevrange(key, count=1)
            if not records:
                return None
            _, fields = records[0]
            return TradeRecord.from_fields(fields)
        except Exception:
            return None
