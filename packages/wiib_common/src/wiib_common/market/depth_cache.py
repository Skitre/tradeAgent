"""Redis depth snapshot cache ({receivedAtMs}|{rawJson}) and order-flow stream aggregator."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from wiib_common.market.symbols import MarketStreamChannels
from wiib_common.redis_client import RedisClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DepthSnapshot:
    """Order book snapshot: feed receipt epoch ms + raw JSON payload."""

    at_ms: int
    json_str: str

    def parsed(self) -> dict[str, Any]:
        return json.loads(self.json_str, parse_float=Decimal)


class DepthStreamCache:
    """Reads/writes `{receivedAtMs}|{rawJson}` depth20 snapshots in Redis."""

    KEY_PREFIX = "market:depth:"
    SPOT_KEY_PREFIX = "market:spot-depth:"
    REDIS_TTL_SEC = 5 * 60

    def __init__(self, redis: RedisClient) -> None:
        self.redis = redis

    async def on_depth_update(self, symbol: str, raw_json: str, received_at_ms: int) -> None:
        await self._write(self.KEY_PREFIX, symbol, raw_json, received_at_ms)

    async def on_spot_depth_update(self, symbol: str, raw_json: str, received_at_ms: int) -> None:
        await self._write(self.SPOT_KEY_PREFIX, symbol, raw_json, received_at_ms)

    async def _write(self, prefix: str, symbol: str, raw_json: str, at_ms: int) -> None:
        try:
            await self.redis.set(f"{prefix}{symbol}", f"{at_ms}|{raw_json}", ex=self.REDIS_TTL_SEC)
        except Exception as exc:
            logger.warning("[DepthStream] Failed to write Redis key=%s%s: %s", prefix, symbol, exc)

    async def snapshot(self, symbol: str) -> DepthSnapshot | None:
        return await self._read(self.KEY_PREFIX, symbol)

    async def spot_snapshot(self, symbol: str) -> DepthSnapshot | None:
        return await self._read(self.SPOT_KEY_PREFIX, symbol)

    async def get_fresh_depth(
        self,
        symbol: str,
        max_age_ms: int,
        *,
        now_ms: int | None = None,
    ) -> str | None:
        snap = await self.snapshot(symbol)
        if snap is None:
            return None
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        if now - snap.at_ms > max_age_ms:
            return None
        return snap.json_str

    async def get_fresh_spot_depth(
        self,
        symbol: str,
        max_age_ms: int,
        *,
        now_ms: int | None = None,
    ) -> str | None:
        snap = await self.spot_snapshot(symbol)
        if snap is None:
            return None
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        if now - snap.at_ms > max_age_ms:
            return None
        return snap.json_str

    async def _read(self, prefix: str, symbol: str) -> DepthSnapshot | None:
        try:
            value = await self.redis.get(f"{prefix}{symbol}")
            if value is None:
                return None
            sep = value.find("|")
            if sep < 0:
                return None
            return DepthSnapshot(at_ms=int(value[:sep]), json_str=value[sep + 1 :])
        except Exception:
            return None


@dataclass(frozen=True, slots=True)
class TradeRecord:
    """Single aggTrade entry parsed from Redis Stream fields (ts, p, q, bm, rt)."""

    price: Decimal
    ts: int
    received_at: int

    @classmethod
    def from_fields(cls, fields: Mapping[str, Any]) -> TradeRecord:
        ts = int(fields[MarketStreamChannels.TRADE_TS])
        rt_raw = fields.get(MarketStreamChannels.TRADE_RECEIVED_AT)
        received_at = ts if rt_raw is None else int(rt_raw)
        return cls(
            price=Decimal(str(fields[MarketStreamChannels.TRADE_PRICE])),
            ts=ts,
            received_at=received_at,
        )


@dataclass(frozen=True, slots=True)
class OrderFlowMetrics:
    """Windowed futures aggTrade order-flow metrics (USDT buy/sell volume, large trades, CVD, imbalance)."""

    buy_usdt: float
    sell_usdt: float
    large_buy_usdt: float
    large_sell_usdt: float
    trade_count: int

    @property
    def total_usdt(self) -> float:
        return self.buy_usdt + self.sell_usdt

    @property
    def cvd(self) -> float:
        """Cumulative volume delta (buy_usdt - sell_usdt)."""
        return self.buy_usdt - self.sell_usdt

    @property
    def imbalance(self) -> float:
        """Normalized buy/sell imbalance in [-1, 1]."""
        total = self.total_usdt
        return (self.buy_usdt - self.sell_usdt) / total if total > 0 else 0.0


class OrderFlowAggregator:
    """Computes windowed buy/sell volume, CVD, and imbalance from `market:orderflow:{symbol}` Stream."""

    KEY_PREFIX = MarketStreamChannels.FUTURES_TRADES_PREFIX
    LARGE_TRADE_USDT = 50_000.0
    CLOCK_SKEW_MS = 5_000

    def __init__(self, redis: RedisClient) -> None:
        self.redis = redis

    async def get_last_update_ms(self, symbol: str) -> int:
        try:
            records = await self.redis.xrevrange(f"{self.KEY_PREFIX}{symbol}", count=1)
            if not records:
                return 0
            _, fields = records[0]
            ts = fields.get(MarketStreamChannels.TRADE_TS)
            return int(ts) if ts is not None else 0
        except Exception:
            return 0

    async def get_metrics(
        self,
        symbol: str,
        window_seconds: int = 180,
        *,
        now_ms: int | None = None,
    ) -> OrderFlowMetrics | None:
        """Aggregate buy/sell/large volume and trade count over the trailing window_seconds."""
        try:
            now = now_ms if now_ms is not None else int(time.time() * 1000)
            cutoff = now - window_seconds * 1000
            start_id = f"{max(0, cutoff - self.CLOCK_SKEW_MS)}-0"
            records = await self.redis.xrange(f"{self.KEY_PREFIX}{symbol}", min_id=start_id, max_id="+")
            if not records:
                return None

            buy_vol = 0.0
            sell_vol = 0.0
            large_buy_vol = 0.0
            large_sell_vol = 0.0
            count = 0

            for _, fields in records:
                ts = int(fields[MarketStreamChannels.TRADE_TS])
                if ts < cutoff:
                    continue
                price = float(fields[MarketStreamChannels.TRADE_PRICE])
                qty = float(fields[MarketStreamChannels.TRADE_QTY])
                usdt = price * qty
                is_sell = str(fields.get(MarketStreamChannels.TRADE_BUYER_MAKER, "0")) == "1"
                if is_sell:
                    sell_vol += usdt
                    if usdt > self.LARGE_TRADE_USDT:
                        large_sell_vol += usdt
                else:
                    buy_vol += usdt
                    if usdt > self.LARGE_TRADE_USDT:
                        large_buy_vol += usdt
                count += 1

            return OrderFlowMetrics(
                buy_usdt=buy_vol,
                sell_usdt=sell_vol,
                large_buy_usdt=large_buy_vol,
                large_sell_usdt=large_sell_vol,
                trade_count=count,
            )
        except Exception:
            return None

    async def has_data(self, symbol: str) -> bool:
        try:
            return await self.redis.xlen(f"{self.KEY_PREFIX}{symbol}") >= 10
        except Exception:
            return False
