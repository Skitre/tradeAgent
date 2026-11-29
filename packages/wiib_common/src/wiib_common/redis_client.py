"""Async standalone Redis client, L1+Redis CacheService, MarketBroadcaster, and RedisLockUtil."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic import BaseModel
from redis.asyncio import Redis
from redis.exceptions import ResponseError

from wiib_common.config import Settings
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException

logger = logging.getLogger(__name__)

# Atomic claim-on-read for SL/TP ZSets (matches CacheService.zRangeByScoreAndRemove)
ZRANGE_BY_SCORE_AND_REMOVE_LUA = """
local hits = redis.call('ZRANGEBYSCORE', KEYS[1], ARGV[1], ARGV[2])
if #hits == 0 then return {} end
local result = {}
for i, m in ipairs(hits) do
    result[#result + 1] = m
    result[#result + 1] = redis.call('ZSCORE', KEYS[1], m)
end
local idx = 1
while idx <= #hits do
    local last = math.min(idx + 999, #hits)
    redis.call('ZREM', KEYS[1], unpack(hits, idx, last))
    idx = last + 1
end
return result
"""

# Safe distributed unlock: delete only if lock token matches owner
REDIS_UNLOCK_LUA = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
else
    return 0
end
"""


def _serialize_payload(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, BaseModel):
        return payload.model_dump_json(by_alias=True)
    return json.dumps(payload, default=str, ensure_ascii=False, separators=(",", ":"))


class _TTLCache:
    """Bounded in-memory L1 TTL cache (matching Caffeine maximumSize=50, expireAfterWrite=1s)."""

    def __init__(self, max_size: int = 50, ttl_sec: float = 1.0) -> None:
        self._max_size = max_size
        self._ttl_sec = ttl_sec
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() >= expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return value

    def put(self, key: str, value: Any) -> None:
        self._store[key] = (time.monotonic() + self._ttl_sec, value)
        self._store.move_to_end(key)
        while len(self._store) > self._max_size:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


class RedisClient:
    """Async standalone Redis wrapper with Lua helpers, Pub/Sub, and Redis Streams."""

    def __init__(self, client: Redis) -> None:
        self._client = client
        self._zrange_remove_script = client.register_script(ZRANGE_BY_SCORE_AND_REMOVE_LUA)
        self._unlock_script = client.register_script(REDIS_UNLOCK_LUA)

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> RedisClient:
        client = Redis.from_url(url, decode_responses=True, **kwargs)
        return cls(client)

    @classmethod
    def from_settings(cls, settings: Settings) -> RedisClient:
        password = settings.redis_password or None
        client = Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=password,
            decode_responses=True,
            socket_timeout=10.0,
        )
        return cls(client)

    @property
    def raw(self) -> Redis:
        return self._client

    async def ping(self) -> bool:
        return bool(await self._client.ping())

    async def close(self) -> None:
        await self._client.aclose()

    # ---- Basic KV / Set / ZSet ----

    async def get(self, key: str) -> str | None:
        return await self._client.get(key)

    async def set(
        self,
        key: str,
        value: str,
        *,
        ex: int | None = None,
        px: int | None = None,
        nx: bool = False,
    ) -> bool:
        res = await self._client.set(key, value, ex=ex, px=px, nx=nx)
        return bool(res)

    async def mset(self, mapping: Mapping[str, str]) -> bool:
        return bool(await self._client.mset(dict(mapping)))

    async def delete(self, *keys: str) -> int:
        if not keys:
            return 0
        return int(await self._client.delete(*keys))

    async def unlink(self, *keys: str) -> int:
        if not keys:
            return 0
        return int(await self._client.unlink(*keys))

    async def expire(self, key: str, seconds: int) -> bool:
        return bool(await self._client.expire(key, seconds))

    async def incr(self, key: str, amount: int = 1) -> int:
        return int(await self._client.incrby(key, amount))

    async def sadd(self, key: str, *values: str) -> int:
        return int(await self._client.sadd(key, *values))

    async def srem(self, key: str, *values: str) -> int:
        return int(await self._client.srem(key, *values))

    async def smembers(self, key: str) -> set[str]:
        return set(await self._client.smembers(key))

    async def sismember(self, key: str, value: str) -> bool:
        return bool(await self._client.sismember(key, value))

    async def zadd(self, key: str, mapping: Mapping[str, float]) -> int:
        return int(await self._client.zadd(key, dict(mapping)))

    async def zrem(self, key: str, *values: str) -> int:
        if not values:
            return 0
        return int(await self._client.zrem(key, *values))

    async def zscore(self, key: str, value: str) -> float | None:
        score = await self._client.zscore(key, value)
        return None if score is None else float(score)

    async def zrangebyscore(
        self,
        key: str,
        min_score: float | str,
        max_score: float | str,
        *,
        withscores: bool = False,
    ) -> list[Any]:
        return list(await self._client.zrangebyscore(key, min_score, max_score, withscores=withscores))

    async def zremrangebyscore(self, key: str, min_score: float | str, max_score: float | str) -> int:
        return int(await self._client.zremrangebyscore(key, min_score, max_score))

    async def zrange_by_score_and_remove(
        self,
        key: str,
        min_score: float | str,
        max_score: float | str,
    ) -> dict[str, float]:
        """Atomically fetch all members in [min_score, max_score] with scores and ZREM them."""
        raw: list[str] = await self._zrange_remove_script(
            keys=[key],
            args=[str(min_score), str(max_score)],
        )
        if not raw:
            return {}
        out: dict[str, float] = {}
        for i in range(0, len(raw), 2):
            out[str(raw[i])] = float(raw[i + 1])
        return out

    # ---- Pub/Sub ----

    async def publish(self, channel: str, message: str) -> int:
        return int(await self._client.publish(channel, message))

    def pubsub(self, **kwargs: Any) -> Any:
        return self._client.pubsub(**kwargs)

    # ---- Redis Streams ----

    async def xadd(
        self,
        stream: str,
        fields: Mapping[str, Any],
        *,
        maxlen: int | None = None,
        approximate: bool = True,
        stream_id: str = "*",
    ) -> str:
        str_fields = {str(k): str(v) for k, v in fields.items()}
        res = await self._client.xadd(
            stream,
            str_fields,
            id=stream_id,
            maxlen=maxlen,
            approximate=approximate,
        )
        return str(res)

    async def xgroup_create(
        self,
        stream: str,
        group: str,
        *,
        id: str = "$",
        mkstream: bool = True,
    ) -> bool:
        """Create a consumer group idempotently (returns False if BUSYGROUP)."""
        try:
            await self._client.xgroup_create(stream, group, id=id, mkstream=mkstream)
            return True
        except ResponseError as exc:
            if "BUSYGROUP" in str(exc):
                return False
            raise

    async def xreadgroup(
        self,
        group: str,
        consumer: str,
        streams: Mapping[str, str],
        *,
        count: int | None = None,
        block: int | None = None,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
        return list(
            await self._client.xreadgroup(
                groupname=group,
                consumername=consumer,
                streams=dict(streams),
                count=count,
                block=block,
            )
        )

    async def xack(self, stream: str, group: str, *ids: str) -> int:
        if not ids:
            return 0
        return int(await self._client.xack(stream, group, *ids))

    async def xrange(
        self,
        stream: str,
        min_id: str = "-",
        max_id: str = "+",
        *,
        count: int | None = None,
    ) -> list[tuple[str, dict[str, str]]]:
        return list(await self._client.xrange(stream, min=min_id, max=max_id, count=count))

    async def xrevrange(
        self,
        stream: str,
        max_id: str = "+",
        min_id: str = "-",
        *,
        count: int | None = None,
    ) -> list[tuple[str, dict[str, str]]]:
        return list(await self._client.xrevrange(stream, max=max_id, min=min_id, count=count))

    async def xlen(self, stream: str) -> int:
        return int(await self._client.xlen(stream))

    async def eval_unlock(self, lock_key: str, lock_value: str) -> int:
        return int(await self._unlock_script(keys=[lock_key], args=[lock_value]))


@dataclass(frozen=True, slots=True)
class PredictionOfficialWindow:
    window_start: int
    start_time_ms: int
    end_time_ms: int
    reference_now_ms: int
    reference_local_time_ms: int

    def to_json(self) -> str:
        return json.dumps(
            {
                "windowStart": self.window_start,
                "startTimeMs": self.start_time_ms,
                "endTimeMs": self.end_time_ms,
                "referenceNowMs": self.reference_now_ms,
                "referenceLocalTimeMs": self.reference_local_time_ms,
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, raw: str) -> PredictionOfficialWindow:
        d = json.loads(raw)
        return cls(
            window_start=int(d["windowStart"]),
            start_time_ms=int(d["startTimeMs"]),
            end_time_ms=int(d["endTimeMs"]),
            reference_now_ms=int(d["referenceNowMs"]),
            reference_local_time_ms=int(d["referenceLocalTimeMs"]),
        )


@dataclass(frozen=True, slots=True)
class PredictionQuote:
    window_start: int
    up_bid: Decimal | None
    up_ask: Decimal | None
    down_bid: Decimal | None
    down_ask: Decimal | None

    def to_json(self) -> str:
        data: dict[str, Any] = {"windowStart": self.window_start}
        if self.up_bid is not None:
            data["upBid"] = float(self.up_bid)
        if self.up_ask is not None:
            data["upAsk"] = float(self.up_ask)
        if self.down_bid is not None:
            data["downBid"] = float(self.down_bid)
        if self.down_ask is not None:
            data["downAsk"] = float(self.down_ask)
        return json.dumps(data, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> PredictionQuote:
        d = json.loads(raw, parse_float=Decimal)
        return cls(
            window_start=int(d["windowStart"]),
            up_bid=Decimal(str(d["upBid"])) if d.get("upBid") is not None else None,
            up_ask=Decimal(str(d["upAsk"])) if d.get("upAsk") is not None else None,
            down_bid=Decimal(str(d["downBid"])) if d.get("downBid") is not None else None,
            down_ask=Decimal(str(d["downAsk"])) if d.get("downAsk") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class FundingRate:
    rate: Decimal
    next_time: int
    updated_at: int

    def to_json(self) -> str:
        return json.dumps(
            {"rate": float(self.rate), "nextTime": self.next_time, "updatedAt": self.updated_at},
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, raw: str) -> FundingRate:
        d = json.loads(raw, parse_float=Decimal)
        return cls(
            rate=Decimal(str(d["rate"])),
            next_time=int(d["nextTime"]),
            updated_at=int(d["updatedAt"]),
        )


class CacheService:
    """L1 TTL + Redis cache service matching com.mawai.wiibcommon.cache.CacheService."""

    PREDICTION_TTL_SEC = 20 * 60
    PRICE_HISTORY_TTL_MS = 360_000
    BTC_TWAP_HISTORY_KEY = "prediction:btctwap:history"
    PREDICTION_QUOTE_KEY = "prediction:quote"
    PREDICTION_QUOTE_TTL_SEC = 10
    FUNDING_RATE_TTL_SEC = 10 * 60

    def __init__(self, redis: RedisClient, *, l1_max_size: int = 50, l1_ttl_sec: float = 1.0) -> None:
        self.redis = redis
        self._price_l1 = _TTLCache(max_size=l1_max_size, ttl_sec=l1_ttl_sec)

    # ---- Polymarket open/close prices & window ----

    async def put_polymarket_open_price(self, window_start: int, price: Decimal) -> None:
        await self.redis.set(
            f"prediction:openprice:{window_start}",
            format(price, "f"),
            ex=self.PREDICTION_TTL_SEC,
        )

    async def get_polymarket_open_price(self, window_start: int) -> Decimal | None:
        val = await self.redis.get(f"prediction:openprice:{window_start}")
        return Decimal(val) if val is not None else None

    async def put_polymarket_close_price(self, window_start: int, price: Decimal) -> None:
        await self.redis.set(
            f"prediction:closeprice:{window_start}",
            format(price, "f"),
            ex=self.PREDICTION_TTL_SEC,
        )

    async def get_polymarket_close_price(self, window_start: int) -> Decimal | None:
        val = await self.redis.get(f"prediction:closeprice:{window_start}")
        return Decimal(val) if val is not None else None

    async def put_prediction_official_window(
        self,
        window_start: int,
        start_time_ms: int,
        end_time_ms: int,
        reference_now_ms: int,
        reference_local_time_ms: int,
    ) -> None:
        win = PredictionOfficialWindow(
            window_start=window_start,
            start_time_ms=start_time_ms,
            end_time_ms=end_time_ms,
            reference_now_ms=reference_now_ms,
            reference_local_time_ms=reference_local_time_ms,
        )
        await self.redis.set(f"prediction:window:{window_start}", win.to_json(), ex=self.PREDICTION_TTL_SEC)

    async def get_prediction_official_window(self, window_start: int) -> PredictionOfficialWindow | None:
        raw = await self.redis.get(f"prediction:window:{window_start}")
        return PredictionOfficialWindow.from_json(raw) if raw is not None else None

    # ---- BTC TWAP history ----

    async def add_btc_twap_point(self, timestamp_ms: int, price: Decimal) -> None:
        member = f"{timestamp_ms}:{format(price, 'f')}"
        await self.redis.zadd(self.BTC_TWAP_HISTORY_KEY, {member: float(timestamp_ms)})
        await self.redis.zremrangebyscore(
            self.BTC_TWAP_HISTORY_KEY,
            0,
            float(timestamp_ms - self.PRICE_HISTORY_TTL_MS),
        )

    async def get_btc_twap_history(self, from_ms: int) -> list[dict[str, Any]]:
        tuples = await self.redis.zrangebyscore(
            self.BTC_TWAP_HISTORY_KEY,
            float(from_ms),
            "+inf",
            withscores=True,
        )
        out: list[dict[str, Any]] = []
        for member, score in tuples:
            sep = member.find(":")
            price_str = member[sep + 1 :] if sep >= 0 else member
            out.append({"time": int(score), "price": price_str})
        return out

    # ---- Polymarket UP/DOWN quote ----

    async def put_prediction_quote(self, quote: PredictionQuote) -> None:
        await self.redis.set(self.PREDICTION_QUOTE_KEY, quote.to_json(), ex=self.PREDICTION_QUOTE_TTL_SEC)

    async def get_prediction_quote(self, window_start: int) -> PredictionQuote | None:
        raw = await self.redis.get(self.PREDICTION_QUOTE_KEY)
        if raw is None:
            return None
        q = PredictionQuote.from_json(raw)
        return q if q.window_start == window_start else None

    async def get_prediction_bid(self, window_start: int, side: str) -> Decimal | None:
        q = await self.get_prediction_quote(window_start)
        if q is None:
            return None
        return q.up_bid if side == "UP" else q.down_bid

    async def get_prediction_ask(self, window_start: int, side: str) -> Decimal | None:
        q = await self.get_prediction_quote(window_start)
        if q is None:
            return None
        return q.up_ask if side == "UP" else q.down_ask

    # ---- Crypto & Futures prices (with L1 1s cache) ----

    async def get_crypto_price(self, symbol: str) -> Decimal | None:
        l1_key = f"spot:{symbol}"
        cached = self._price_l1.get(l1_key)
        if cached is not None:
            return cached
        val = await self.redis.get(f"market:price:{symbol}")
        if val is None:
            return None
        price = Decimal(val)
        self._price_l1.put(l1_key, price)
        return price

    async def get_crypto_prices(self, symbols: Sequence[str]) -> dict[str, Decimal]:
        result: dict[str, Decimal] = {}
        for sym in symbols:
            price = await self.get_crypto_price(sym)
            if price is not None:
                result[sym] = price
        return result

    def put_crypto_price_l1(self, symbol: str, price: Decimal) -> None:
        self._price_l1.put(f"spot:{symbol}", price)

    async def set_crypto_price(self, symbol: str, price: Decimal | str) -> None:
        dec = price if isinstance(price, Decimal) else Decimal(price)
        await self.redis.set(f"market:price:{symbol}", format(dec, "f"))
        self._price_l1.put(f"spot:{symbol}", dec)

    async def get_mark_price(self, symbol: str) -> Decimal | None:
        l1_key = f"mark:{symbol}"
        cached = self._price_l1.get(l1_key)
        if cached is not None:
            return cached
        val = await self.redis.get(f"market:markprice:{symbol}")
        if val is None:
            return None
        price = Decimal(val)
        self._price_l1.put(l1_key, price)
        return price

    async def set_mark_price(self, symbol: str, price: Decimal | str, received_at_ms: int) -> None:
        price_str = format(price, "f") if isinstance(price, Decimal) else str(price)
        await self.redis.mset(
            {
                f"market:markprice:{symbol}": price_str,
                f"market:markprice-at:{symbol}": str(received_at_ms),
            }
        )

    async def get_mark_price_at(self, symbol: str) -> int | None:
        val = await self.redis.get(f"market:markprice-at:{symbol}")
        return int(val) if val is not None else None

    async def get_futures_price(self, symbol: str) -> Decimal | None:
        l1_key = f"futures:{symbol}"
        cached = self._price_l1.get(l1_key)
        if cached is not None:
            return cached
        val = await self.redis.get(f"market:futures-price:{symbol}")
        if val is None:
            return None
        price = Decimal(val)
        self._price_l1.put(l1_key, price)
        return price

    async def set_futures_price(self, symbol: str, price: Decimal | str) -> None:
        price_str = format(price, "f") if isinstance(price, Decimal) else str(price)
        await self.redis.set(f"market:futures-price:{symbol}", price_str)

    # ---- Funding rate ----

    async def put_funding_rate(
        self,
        symbol: str,
        rate: Decimal,
        next_time_ms: int,
        now_ms: int,
    ) -> None:
        fr = FundingRate(rate=rate, next_time=next_time_ms, updated_at=now_ms)
        await self.redis.set(f"market:funding:{symbol}", fr.to_json(), ex=self.FUNDING_RATE_TTL_SEC)

    async def get_funding_rate(self, symbol: str) -> FundingRate | None:
        raw = await self.redis.get(f"market:funding:{symbol}")
        return FundingRate.from_json(raw) if raw is not None else None

    # ---- General cache & ZSet passthrough ----

    async def get(self, key: str) -> str | None:
        return await self.redis.get(key)

    async def set(self, key: str, value: str, *, ttl_sec: int | None = None) -> None:
        await self.redis.set(key, value, ex=ttl_sec)

    async def delete(self, key: str) -> None:
        await self.redis.unlink(key)

    async def set_json(self, key: str, obj: Any, *, ttl_sec: int | None = None) -> None:
        await self.redis.set(key, _serialize_payload(obj), ex=ttl_sec)

    async def get_json(self, key: str) -> Any | None:
        raw = await self.redis.get(key)
        return json.loads(raw, parse_float=Decimal) if raw is not None else None

    async def zadd(self, key: str, value: str, score: float) -> int:
        return await self.redis.zadd(key, {value: score})

    async def zrem(self, key: str, *values: str) -> int:
        return await self.redis.zrem(key, *values)

    async def zscore(self, key: str, value: str) -> float | None:
        return await self.redis.zscore(key, value)

    async def zrange_by_score_and_remove(
        self,
        key: str,
        min_score: float | str,
        max_score: float | str,
    ) -> dict[str, float]:
        return await self.redis.zrange_by_score_and_remove(key, min_score, max_score)

    async def zrange_by_score_with_scores(
        self,
        key: str,
        min_score: float | str,
        max_score: float | str,
    ) -> list[tuple[str, float]]:
        return await self.redis.zrangebyscore(key, min_score, max_score, withscores=True)


class MarketBroadcaster:
    """Publishes '{code}|{json}' to ws:broadcast:* and JSON events to feed:price."""

    CHANNEL_PREFIX = "ws:broadcast:"
    CRYPTO_CHANNEL = CHANNEL_PREFIX + "crypto"
    FUTURES_CHANNEL = CHANNEL_PREFIX + "futures"
    KLINE_CHANNEL = CHANNEL_PREFIX + "kline"
    DEPTH_CHANNEL = CHANNEL_PREFIX + "depth"
    PREDICTION_CHANNEL = CHANNEL_PREFIX + "prediction"
    STREAM_HEALTH_CHANNEL = CHANNEL_PREFIX + "stream-health"
    MONITOR_CHANNEL = CHANNEL_PREFIX + "monitor"
    FEED_PRICE_CHANNEL = "feed:price"

    def __init__(self, redis: RedisClient) -> None:
        self.redis = redis

    async def broadcast_crypto_quote(self, symbol: str, message: Any) -> None:
        await self._publish(self.CRYPTO_CHANNEL, symbol, message)

    async def broadcast_futures_quote(self, symbol: str, message: Any) -> None:
        await self._publish(self.FUTURES_CHANNEL, symbol, message)

    async def broadcast_kline(self, symbol: str, message: Any) -> None:
        await self._publish(self.KLINE_CHANNEL, symbol, message)

    async def broadcast_depth(self, symbol: str, message: Any) -> None:
        await self._publish(self.DEPTH_CHANNEL, symbol, message)

    async def broadcast_prediction(self, topic: str, message: Any) -> None:
        await self._publish(self.PREDICTION_CHANNEL, topic, message)

    async def broadcast_stream_health(self, snapshot: Any) -> None:
        await self._publish(self.STREAM_HEALTH_CHANNEL, "streams", snapshot)

    async def broadcast_monitor(self, process: str, snapshot: Any) -> None:
        await self._publish(self.MONITOR_CHANNEL, process, snapshot)

    async def publish_feed_price(self, symbol: str, price_type: str, price: Decimal | str) -> None:
        price_str = format(price, "f") if isinstance(price, Decimal) else str(price)
        payload = json.dumps({"symbol": symbol, "type": price_type, "price": price_str}, separators=(",", ":"))
        await self._publish_raw(self.FEED_PRICE_CHANNEL, payload)

    async def publish_feed_gap(self, kind: str, from_ms: int, to_ms: int) -> None:
        payload = json.dumps({"type": "gap", "kind": kind, "from": from_ms, "to": to_ms}, separators=(",", ":"))
        await self._publish_raw(self.FEED_PRICE_CHANNEL, payload)

    async def _publish(self, channel: str, code: str, message: Any) -> None:
        await self._publish_raw(channel, f"{code}|{_serialize_payload(message)}")

    async def _publish_raw(self, channel: str, payload: str) -> None:
        try:
            await self.redis.publish(channel, payload)
        except Exception as exc:
            logger.error("Broadcast failed channel=%s err=%s", channel, exc)


class RedisLockUtil:
    """Distributed Redis lock using SET NX EX UUID + atomic Lua compare-and-delete."""

    LOCK_PREFIX = "lock:"
    RETRY_INTERVAL_SEC = 0.05

    def __init__(self, redis: RedisClient) -> None:
        self.redis = redis

    async def try_lock(self, key: str, timeout_sec: int = 30) -> str | None:
        lock_key = self.LOCK_PREFIX + key
        token = str(uuid.uuid4())
        acquired = await self.redis.set(lock_key, token, ex=timeout_sec, nx=True)
        return token if acquired else None

    async def try_lock_with_wait(
        self,
        key: str,
        lock_timeout_sec: int = 30,
        wait_timeout_ms: int = 5000,
    ) -> str | None:
        deadline = time.monotonic() + (wait_timeout_ms / 1000.0)
        while True:
            token = await self.try_lock(key, timeout_sec=lock_timeout_sec)
            if token is not None:
                return token
            if time.monotonic() >= deadline:
                logger.warning("Lock acquisition timed out: %s", key)
                return None
            await asyncio.sleep(self.RETRY_INTERVAL_SEC)

    async def unlock(self, key: str, lock_value: str | None) -> bool:
        if not lock_value:
            return False
        lock_key = self.LOCK_PREFIX + key
        deleted = await self.redis.eval_unlock(lock_key, lock_value)
        if deleted == 1:
            return True
        logger.warning("Unlock failed (expired or owned by another holder): %s", lock_key)
        return False

    @asynccontextmanager
    async def lock(
        self,
        key: str,
        *,
        lock_timeout_sec: int = 30,
        wait_timeout_ms: int = 0,
    ) -> AsyncIterator[str]:
        token = (
            await self.try_lock_with_wait(key, lock_timeout_sec, wait_timeout_ms)
            if wait_timeout_ms > 0
            else await self.try_lock(key, lock_timeout_sec)
        )
        if token is None:
            raise BizException(ErrorCode.ACQUIRE_LOCK_FAILED)
        try:
            yield token
        finally:
            await self.unlock(key, token)
