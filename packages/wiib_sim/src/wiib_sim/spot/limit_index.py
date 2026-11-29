"""Redis ZSet limit-order price index shared by spot/bStock and perpetual futures."""

from __future__ import annotations

import inspect
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from wiib_common.enums import OrderSide
from wiib_common.market.symbols import to_decimal
from wiib_common.redis_client import CacheService
from wiib_sim.spot.price_tick import PriceTick


@dataclass(frozen=True, slots=True)
class CrossedOrder[OrderT]:
    """A resting limit order strictly crossed by tick index `tick` at `price`."""

    order: OrderT
    tick: int
    price: Decimal


def _attr(obj: Any, *names: str) -> Any:
    if isinstance(obj, Mapping):
        for n in names:
            if n in obj and obj[n] is not None:
                return obj[n]
        return None
    for n in names:
        val = getattr(obj, n, None)
        if val is not None:
            return val
    return None


class LimitOrderIndex:
    """Port of LimitOrderIndex.java managing Redis ZSet indexes for spot & futures limit orders.

    Keys:
      - `crypto:limit:buy:{sym}`, `crypto:limit:sell:{sym}`
      - `futures:limit:open_long:{sym}`, `futures:limit:open_short:{sym}`,
        `futures:limit:close_long:{sym}`, `futures:limit:close_short:{sym}`

    Matching rule: strict crossing (`tradePrice < limitPrice` for buys; `tradePrice > limitPrice`
    for sells) AND `tick.at >= order.created_at`. Exact equality never fills a resting limit order.
    """

    SPOT_BUY = "crypto:limit:buy:"
    SPOT_SELL = "crypto:limit:sell:"
    FUTURES_OPEN_LONG = "futures:limit:open_long:"
    FUTURES_OPEN_SHORT = "futures:limit:open_short:"
    FUTURES_CLOSE_LONG = "futures:limit:close_long:"
    FUTURES_CLOSE_SHORT = "futures:limit:close_short:"

    def __init__(self, cache_service: CacheService) -> None:
        self.cache = cache_service

    # ==================== Key Helpers ====================

    @classmethod
    def spot_key(cls, order_side: str, symbol: str) -> str:
        prefix = cls.SPOT_BUY if order_side == OrderSide.BUY.value else cls.SPOT_SELL
        return f"{prefix}{symbol}"

    @classmethod
    def futures_key(cls, order_side: str, symbol: str) -> str:
        if order_side in ("OPEN_LONG", "INCREASE_LONG"):
            prefix = cls.FUTURES_OPEN_LONG
        elif order_side in ("OPEN_SHORT", "INCREASE_SHORT"):
            prefix = cls.FUTURES_OPEN_SHORT
        elif order_side == "CLOSE_LONG":
            prefix = cls.FUTURES_CLOSE_LONG
        elif order_side == "CLOSE_SHORT":
            prefix = cls.FUTURES_CLOSE_SHORT
        else:
            raise ValueError(f"Invalid futures order_side: {order_side}")
        return f"{prefix}{symbol}"

    # ==================== Add / Remove / Clear ====================

    async def add_spot(self, order: Any) -> None:
        order_id = _attr(order, "id", "order_id")
        side = _attr(order, "order_side", "orderSide")
        symbol = _attr(order, "symbol")
        limit_price = _attr(order, "limit_price", "limitPrice")
        await self.cache.zadd(self.spot_key(str(side), str(symbol)), str(order_id), float(limit_price))

    async def remove_spot(self, order: Any) -> None:
        order_id = _attr(order, "id", "order_id")
        side = _attr(order, "order_side", "orderSide")
        symbol = _attr(order, "symbol")
        await self.cache.zrem(self.spot_key(str(side), str(symbol)), str(order_id))

    async def add_futures(self, order: Any) -> None:
        order_id = _attr(order, "id", "order_id")
        side = _attr(order, "order_side", "orderSide")
        symbol = _attr(order, "symbol")
        limit_price = _attr(order, "limit_price", "limitPrice")
        await self.cache.zadd(self.futures_key(str(side), str(symbol)), str(order_id), float(limit_price))

    async def remove_futures(self, order: Any) -> None:
        order_id = _attr(order, "id", "order_id")
        side = _attr(order, "order_side", "orderSide")
        symbol = _attr(order, "symbol")
        await self.cache.zrem(self.futures_key(str(side), str(symbol)), str(order_id))

    async def add(self, order: Any) -> None:
        """Generic add dispatching on order_side (BUY/SELL -> spot, OPEN_*/CLOSE_* -> futures)."""
        side = str(_attr(order, "order_side", "orderSide"))
        if side in (OrderSide.BUY.value, OrderSide.SELL.value):
            await self.add_spot(order)
        else:
            await self.add_futures(order)

    async def remove(self, order: Any) -> None:
        """Generic remove dispatching on order_side."""
        side = str(_attr(order, "order_side", "orderSide"))
        if side in (OrderSide.BUY.value, OrderSide.SELL.value):
            await self.remove_spot(order)
        else:
            await self.remove_futures(order)

    async def clear_spot(self, symbol: str) -> None:
        await self.cache.delete(f"{self.SPOT_BUY}{symbol}")
        await self.cache.delete(f"{self.SPOT_SELL}{symbol}")

    async def clear_futures(self, symbol: str) -> None:
        await self.cache.delete(f"{self.FUTURES_OPEN_LONG}{symbol}")
        await self.cache.delete(f"{self.FUTURES_OPEN_SHORT}{symbol}")
        await self.cache.delete(f"{self.FUTURES_CLOSE_LONG}{symbol}")
        await self.cache.delete(f"{self.FUTURES_CLOSE_SHORT}{symbol}")

    # ==================== Strict Crossing Queries ====================

    async def crossed_spot[OrderT](
        self,
        symbol: str,
        ticks: Sequence[PriceTick],
        load: Callable[[int], OrderT | None | Awaitable[OrderT | None]],
    ) -> list[CrossedOrder[OrderT]]:
        if not ticks:
            return []
        out: list[CrossedOrder[OrderT]] = []
        out.extend(await self._crossed(f"{self.SPOT_BUY}{symbol}", ticks, buy=True, load=load))
        out.extend(await self._crossed(f"{self.SPOT_SELL}{symbol}", ticks, buy=False, load=load))
        return out

    async def crossed_futures[OrderT](
        self,
        symbol: str,
        ticks: Sequence[PriceTick],
        load: Callable[[int], OrderT | None | Awaitable[OrderT | None]],
    ) -> list[CrossedOrder[OrderT]]:
        if not ticks:
            return []
        out: list[CrossedOrder[OrderT]] = []
        out.extend(await self._crossed(f"{self.FUTURES_OPEN_LONG}{symbol}", ticks, buy=True, load=load))
        out.extend(await self._crossed(f"{self.FUTURES_CLOSE_SHORT}{symbol}", ticks, buy=True, load=load))
        out.extend(await self._crossed(f"{self.FUTURES_OPEN_SHORT}{symbol}", ticks, buy=False, load=load))
        out.extend(await self._crossed(f"{self.FUTURES_CLOSE_LONG}{symbol}", ticks, buy=False, load=load))
        return out

    async def _crossed[OrderT](
        self,
        key: str,
        ticks: Sequence[PriceTick],
        *,
        buy: bool,
        load: Callable[[int], OrderT | None | Awaitable[OrderT | None]],
    ) -> list[CrossedOrder[OrderT]]:
        low, high = PriceTick.low_high(ticks)
        if buy:
            min_score: float | str = math.nextafter(float(low), math.inf)
            max_score: float | str = "+inf"
        else:
            min_score = 0.0
            max_score = math.nextafter(float(high), -math.inf)
            if max_score < 0.0:
                return []

        candidates = await self.cache.zrange_by_score_with_scores(key, min_score, max_score)
        out: list[CrossedOrder[OrderT]] = []
        for member, _score in candidates:
            try:
                order_id = int(member)
            except ValueError:
                await self.cache.zrem(key, member)
                continue
            loaded = load(order_id)
            order = await loaded if inspect.isawaitable(loaded) else loaded
            if order is None:
                await self.cache.zrem(key, member)
                continue
            limit_price = to_decimal(_attr(order, "limit_price", "limitPrice"))
            created_at = _attr(order, "created_at", "createdAt")
            since_ms = PriceTick.to_epoch_ms(created_at)
            idx = PriceTick.first_touch(ticks, since_ms, limit_price, below=buy, strict=True)
            if idx < 0:
                continue
            out.append(CrossedOrder(order=order, tick=idx, price=ticks[idx].touch_price(limit_price, below=buy)))
        return out
