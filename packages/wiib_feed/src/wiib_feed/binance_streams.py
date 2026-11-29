"""All Binance Spot & Perpetual Futures WebSocket stream handlers and client orchestrator.

Faithfully ports upstream Java `BinanceWsClient.java`, `KlineStreamCache.java`, and all 17
`stream/*.java` handlers including the April 2026 Binance Futures `/market` vs `/public` split
(`markPrice@1s` and `miniTicker` on separate physical connections).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from wiib_common.config import Settings
from wiib_common.db import Database
from wiib_common.enums import StreamStatus
from wiib_common.market import (
    ALL_CRYPTO_SYMBOLS,
    ALL_FUTURES_SYMBOLS,
    ALL_SPOT_SYMBOLS,
    NON_CRYPTO_FUTURES_SYMBOLS,
    DepthStreamCache,
    KlineBar,
    KlineHistoryStore,
    MarketStreamChannels,
    round2,
)
from wiib_common.redis_client import CacheService, MarketBroadcaster, RedisClient
from wiib_feed.health import StreamHealthPublisher, WsConnectionRegistry
from wiib_feed.order_book import OrderBooks
from wiib_feed.ws_connection import GapTracker, WsConnection

logger = logging.getLogger(__name__)


def _now_ms() -> int:
    return int(time.time() * 1000)


# ==================== URL & Fast Frame Parsing Helpers ====================


class StreamUrls:
    """Binance WebSocket URL builders matching upstream `StreamUrls.java`."""

    @staticmethod
    def join_streams(symbols: Sequence[str], suffix: str) -> str:
        return "/".join(f"{s.lower()}@{suffix}" for s in symbols)

    @classmethod
    def endpoint_url(cls, base_ws_url: str, endpoint: str, symbols: Sequence[str], suffix: str) -> str:
        """Futures `/market` or `/public` URL (single symbol uses `/ws/`, multiple uses `/stream?streams=`)."""
        if not symbols:
            return ""
        streams = cls.join_streams(symbols, suffix)
        if len(symbols) == 1:
            return base_ws_url.replace("/ws", f"/{endpoint}/ws/{streams}")
        return base_ws_url.replace("/ws", f"/{endpoint}/stream?streams={streams}")

    @classmethod
    def combined_url(cls, base_ws_url: str, endpoint: str, symbols: Sequence[str], suffix: str) -> str:
        """Futures combined stream URL (always `/stream?streams=` so frame carries `stream` name)."""
        if not symbols:
            return ""
        streams = cls.join_streams(symbols, suffix)
        return base_ws_url.replace("/ws", f"/{endpoint}/stream?streams={streams}")

    @classmethod
    def spot_url(cls, base_ws_url: str, symbols: Sequence[str], suffix: str) -> str:
        """Spot WS URL (single symbol uses `base/{stream}`, multiple uses `/stream?streams=`)."""
        if not symbols:
            return ""
        if len(symbols) == 1:
            return f"{base_ws_url}/{cls.join_streams(symbols, suffix)}"
        return cls.spot_combined_url(base_ws_url, symbols, suffix)

    @classmethod
    def spot_combined_url(cls, base_ws_url: str, symbols: Sequence[str], suffix: str) -> str:
        """Spot combined stream URL (always `/stream?streams=` so depth20 carries symbol in `stream`)."""
        if not symbols:
            return ""
        streams = cls.join_streams(symbols, suffix)
        return base_ws_url.replace("/ws", f"/stream?streams={streams}")

    @staticmethod
    def raw_stream_url(base_ws_url: str, endpoint: str, stream: str) -> str:
        """Futures raw market-wide stream URL (e.g. `!forceOrder@arr`)."""
        return base_ws_url.replace("/ws", f"/{endpoint}/ws/{stream}")


class StreamParse:
    """Fast substring field extractors matching upstream `StreamParse.java`."""

    @staticmethod
    def extract_quoted(raw: str, start: int) -> str:
        end = raw.find('"', start)
        if end < 0:
            raise ValueError("Unterminated quoted string")
        return raw[start:end]

    @staticmethod
    def extract_field(raw: str, key: str, start_from: int = 0) -> str | None:
        idx = raw.find(key, start_from)
        if idx < 0:
            return None
        v_start = idx + len(key)
        v_end = raw.find('"', v_start)
        return raw[v_start:v_end] if v_end > v_start else None

    @staticmethod
    def long_after(raw: str, key: str, start_from: int = 0) -> int:
        idx = raw.find(key, start_from)
        if idx < 0:
            raise ValueError(f"Key not found: {key}")
        start = idx + len(key)
        n = len(raw)
        while start < n and raw[start] == " ":
            start += 1
        end = start
        while end < n and raw[end].isdigit():
            end += 1
        return int(raw[start:end])

    @staticmethod
    def data_object(raw: str) -> str:
        data_idx = raw.find('"data":')
        if data_idx < 0:
            return raw
        data_start = data_idx + 7
        n = len(raw)
        while data_start < n and raw[data_start] in " \t\r\n":
            data_start += 1
        depth = 0
        for i in range(data_start, n):
            ch = raw[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return raw[data_start : i + 1]
        return raw[data_start:]

    @staticmethod
    def get_event_time(raw: str, idx: int, fallback: int) -> int:
        if idx >= 0:
            start = idx + 4
            end = raw.find(",", start)
            if end < 0:
                end = raw.find("}", start)
            if end > start:
                return int(raw[start:end].strip())
        return fallback


# ==================== Writers & Persistence Helpers ====================


class FundingRateWriter:
    """Throttled writer for `market:funding:{symbol}` (immediate on `nextTime` change, else 5s)."""

    WRITE_INTERVAL_MS: int = 5_000

    def __init__(self, cache_service: CacheService, *, clock_ms: Callable[[], int] = _now_ms) -> None:
        self._cache = cache_service
        self._clock_ms = clock_ms
        self._written: dict[str, tuple[int, int]] = {}  # symbol -> (next_time, written_at_ms)

    async def write(self, symbol: str, rate: str, next_time: int) -> None:
        now = self._clock_ms()
        prev = self._written.get(symbol)
        if prev is not None and prev[0] == next_time and (now - prev[1]) < self.WRITE_INTERVAL_MS:
            return
        await self._cache.put_funding_rate(symbol, Decimal(rate), next_time, now)
        self._written[symbol] = (next_time, now)


class TradeStreamWriter:
    """Appends aggTrade ticks to Redis Streams (`market:orderflow:{sym}` / `market:spot-trade:{sym}`)."""

    MAXLEN: int = 30_000

    def __init__(self, redis: RedisClient) -> None:
        self._redis = redis

    async def append(
        self,
        key_prefix: str,
        symbol: str,
        price: str,
        qty: str,
        buyer_maker: bool,
        trade_time: int,
        received_at: int,
    ) -> str:
        """XADD single trade record; raises on Redis failure so WsConnection records dropped frame."""
        fields = {
            MarketStreamChannels.TRADE_TS: str(trade_time),
            MarketStreamChannels.TRADE_PRICE: price,
            MarketStreamChannels.TRADE_QTY: qty,
            MarketStreamChannels.TRADE_BUYER_MAKER: "1" if buyer_maker else "0",
            MarketStreamChannels.TRADE_RECEIVED_AT: str(received_at),
        }
        return await self._redis.xadd(
            f"{key_prefix}{symbol}",
            fields,
            maxlen=self.MAXLEN,
            approximate=True,
        )


class KlineStreamCache:
    """Persists closed 5m crypto klines to PostgreSQL and appends them to `stream:kline:closed`."""

    STREAM_MAXLEN: int = 10_000

    def __init__(self, history_store: KlineHistoryStore | None, redis: RedisClient) -> None:
        self._history_store = history_store
        self._redis = redis
        self._tasks: set[asyncio.Task[None]] = set()

    def on_closed_bar(self, symbol: str, interval: str, bar: KlineBar) -> asyncio.Task[None]:
        """Schedule async PG persistence followed by Redis Stream publication (non-blocking to WS)."""
        norm_sym = symbol.strip().upper()
        norm_iv = interval.strip().lower()
        task = asyncio.create_task(
            self._persist_and_publish(norm_sym, norm_iv, bar),
            name=f"kline-closed-{norm_sym}-{norm_iv}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        logger.info("[KlineWS] closed symbol=%s interval=%s closeTime=%d", norm_sym, norm_iv, bar.close_time)
        return task

    async def _persist_and_publish(self, symbol: str, interval: str, bar: KlineBar) -> None:
        if interval == KlineHistoryStore.DEFAULT_INTERVAL and self._history_store is not None:
            try:
                await self._history_store.save_closed_bar(symbol, interval, bar)
            except Exception as exc:
                logger.warning(
                    "[KlineWS] 5m PG persist failed symbol=%s closeTime=%d err=%s",
                    symbol,
                    bar.close_time,
                    exc,
                )
        try:
            fields = {
                "symbol": symbol,
                "interval": interval,
                "openTime": str(bar.open_time),
                "closeTime": str(bar.close_time),
                "open": format(bar.open, "f"),
                "high": format(bar.high, "f"),
                "low": format(bar.low, "f"),
                "close": format(bar.close, "f"),
                "volume": format(bar.volume, "f"),
            }
            await self._redis.xadd(
                MarketStreamChannels.KLINE_CLOSED_STREAM,
                fields,
                maxlen=self.STREAM_MAXLEN,
                approximate=True,
            )
        except Exception as exc:
            logger.error(
                "[KlineStream] Stream XADD failed symbol=%s closeTime=%d err=%s",
                symbol,
                bar.close_time,
                exc,
            )

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)


class ForceOrderWriter:
    """Async PostgreSQL writer for Binance `!forceOrder@arr` liquidations (`force_order` table)."""

    _INSERT_SQL = """
    INSERT INTO force_order
        (symbol, side, price, avg_price, quantity, amount, status, trade_time)
    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
    """

    def __init__(self, db: Database | None, *, tz_name: str = "Asia/Singapore") -> None:
        self._db = db
        try:
            self._tz: ZoneInfo | None = ZoneInfo(tz_name)
        except Exception:
            self._tz = None

    async def handle_force_order(
        self,
        symbol: str,
        side: str,
        price: Decimal,
        avg_price: Decimal,
        qty: Decimal,
        status: str,
        trade_time_ms: int,
    ) -> None:
        if self._db is None:
            return
        amount = round2(avg_price * qty)
        if self._tz is not None:
            trade_time = datetime.fromtimestamp(trade_time_ms / 1000.0, tz=self._tz).replace(tzinfo=None)
        else:
            trade_time = datetime.fromtimestamp(trade_time_ms / 1000.0)
        await self._db.execute(
            self._INSERT_SQL,
            symbol,
            side,
            price,
            avg_price,
            qty,
            amount,
            status,
            trade_time,
        )
        logger.info("[ForceOrder] %s %s qty=%s avgPrice=%s amount=%s", symbol, side, qty, avg_price, amount)


# ==================== Stream Handler Base & Concrete Implementations ====================


@dataclass(frozen=True, slots=True)
class FuturesTick:
    """Parsed markPrice@1s or miniTicker combined stream tick."""

    symbol: str
    price: str
    mark_price: bool
    rate: str | None = None
    next_time: int = 0


class StreamHandler(ABC):
    """Base contract for a single Binance WebSocket stream handler."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def max_idle_seconds(self) -> float: ...

    @property
    def dynamic_symbols(self) -> bool:
        return False

    @abstractmethod
    def build_url(self) -> str: ...

    @abstractmethod
    async def on_message(self, raw: str) -> None: ...

    async def on_connected(self, ws: Any) -> None:
        return None

    async def on_disconnected(self) -> None:
        return None

    async def on_dropped(self, from_ms: int, to_ms: int) -> None:
        return None

    def bind(self, conn: WsConnection) -> None:
        return None

    async def close(self) -> None:
        return None


class SpotStreamHandler(StreamHandler):
    """1. Spot `@miniTicker` (7 crypto + 10 bStock): `market:price:{sym}` + `ws:broadcast:crypto`."""

    REDIS_KEY_PREFIX = "market:price:"

    def __init__(
        self,
        ws_url: str,
        symbols: Sequence[str],
        redis: RedisClient,
        cache_service: CacheService,
        broadcaster: MarketBroadcaster,
        *,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self._ws_url = ws_url
        self._symbols = tuple(symbols)
        self._redis = redis
        self._cache = cache_service
        self._broadcaster = broadcaster
        self._clock_ms = clock_ms
        self._conn: WsConnection | None = None

    @property
    def name(self) -> str:
        return "Spot"

    @property
    def max_idle_seconds(self) -> float:
        return 90.0

    def bind(self, conn: WsConnection) -> None:
        self._conn = conn

    @property
    def _is_connected(self) -> bool:
        return self._conn is not None and self._conn.is_connected

    def build_url(self) -> str:
        return StreamUrls.spot_url(self._ws_url, self._symbols, "miniTicker")

    async def on_disconnected(self) -> None:
        ts = self._clock_ms()
        for symbol in self._symbols:
            price = await self._cache.get_crypto_price(symbol)
            if price is None:
                continue
            await self._broadcaster.broadcast_crypto_quote(
                symbol,
                f'{{"price":"{format(price, "f")}","ts":{ts},"ws":false}}',
            )

    async def on_message(self, raw: str) -> None:
        s_idx = raw.find('"s":"')
        if s_idx < 0:
            return
        symbol = StreamParse.extract_quoted(raw, s_idx + 5)

        c_idx = raw.find('"c":"')
        if c_idx < 0:
            return
        price = StreamParse.extract_quoted(raw, c_idx + 5)

        e_idx = raw.find('"E":')
        ts = StreamParse.get_event_time(raw, e_idx, self._clock_ms())

        await self._redis.set(f"{self.REDIS_KEY_PREFIX}{symbol}", price)
        self._cache.put_crypto_price_l1(symbol, Decimal(price))
        ws_flag = "true" if self._is_connected else "false"
        await self._broadcaster.broadcast_crypto_quote(
            symbol,
            f'{{"price":"{price}","ts":{ts},"ws":{ws_flag}}}',
        )


class AggTradeStreamHandler(StreamHandler):
    """6. Futures `@aggTrade` (`/market`): `market:orderflow:{sym}` + `GapTracker(kind="futures")`."""

    def __init__(
        self,
        futures_ws_url: str,
        symbols: Sequence[str],
        writer: TradeStreamWriter,
        redis: RedisClient,
        broadcaster: MarketBroadcaster,
        *,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self._futures_ws_url = futures_ws_url
        self._symbols = tuple(symbols)
        self._writer = writer
        self._redis = redis
        self._broadcaster = broadcaster
        self._clock_ms = clock_ms
        self._conn: WsConnection | None = None
        self._tracker: GapTracker | None = None

    @property
    def name(self) -> str:
        return "AggTrade"

    @property
    def max_idle_seconds(self) -> float:
        return 60.0

    def bind(self, conn: WsConnection) -> None:
        self._conn = conn
        self._tracker = GapTracker(self.name, "futures", self._redis, self._broadcaster, clock_ms=self._clock_ms)

    def build_url(self) -> str:
        return StreamUrls.endpoint_url(self._futures_ws_url, "market", self._symbols, "aggTrade")

    async def on_connected(self, ws: Any) -> None:
        if self._tracker is not None:
            await self._tracker.publish_gap()

    async def on_dropped(self, from_ms: int, to_ms: int) -> None:
        if self._tracker is not None:
            await self._tracker.publish_gap_range(from_ms, to_ms)

    async def on_message(self, raw: str) -> None:
        received_at = self._conn.frame_received_at if self._conn is not None else self._clock_ms()
        if self._tracker is not None:
            await self._tracker.touch(received_at)
        await self.handle(raw, MarketStreamChannels.FUTURES_TRADES_PREFIX, received_at)

    async def handle(self, raw: str, key_prefix: str, received_at: int) -> None:
        s_idx = raw.find('"s":"')
        p_idx = raw.find('"p":"')
        q_idx = raw.find('"q":"')
        if s_idx < 0 or p_idx < 0 or q_idx < 0:
            return
        m_idx = raw.find('"m":', q_idx)
        if m_idx < 0:
            return
        val_start = m_idx + 4
        while val_start < len(raw) and raw[val_start] == " ":
            val_start += 1
        buyer_maker = val_start < len(raw) and raw[val_start] == "t"

        ts = StreamParse.get_event_time(raw, raw.find('"T":', s_idx), self._clock_ms())
        await self._writer.append(
            key_prefix,
            StreamParse.extract_quoted(raw, s_idx + 5),
            StreamParse.extract_quoted(raw, p_idx + 5),
            StreamParse.extract_quoted(raw, q_idx + 5),
            buyer_maker,
            ts,
            received_at,
        )


class SpotAggTradeStreamHandler(StreamHandler):
    """2. Spot `@aggTrade`: `market:spot-trade:{sym}` + `GapTracker(kind="spot")`."""

    def __init__(
        self,
        ws_url: str,
        symbols: Sequence[str],
        agg_trade_handler: AggTradeStreamHandler,
        redis: RedisClient,
        broadcaster: MarketBroadcaster,
        *,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self._ws_url = ws_url
        self._symbols = tuple(symbols)
        self._agg = agg_trade_handler
        self._redis = redis
        self._broadcaster = broadcaster
        self._clock_ms = clock_ms
        self._conn: WsConnection | None = None
        self._tracker: GapTracker | None = None

    @property
    def name(self) -> str:
        return "SpotAggTrade"

    @property
    def max_idle_seconds(self) -> float:
        return 60.0

    def bind(self, conn: WsConnection) -> None:
        self._conn = conn
        self._tracker = GapTracker(self.name, "spot", self._redis, self._broadcaster, clock_ms=self._clock_ms)

    def build_url(self) -> str:
        return StreamUrls.spot_combined_url(self._ws_url, self._symbols, "aggTrade")

    async def on_connected(self, ws: Any) -> None:
        if self._tracker is not None:
            await self._tracker.publish_gap()

    async def on_dropped(self, from_ms: int, to_ms: int) -> None:
        if self._tracker is not None:
            await self._tracker.publish_gap_range(from_ms, to_ms)

    async def on_message(self, raw: str) -> None:
        received_at = self._conn.frame_received_at if self._conn is not None else self._clock_ms()
        if self._tracker is not None:
            await self._tracker.touch(received_at)
        await self._agg.handle(raw, MarketStreamChannels.SPOT_TRADES_PREFIX, received_at)


class SpotDepthStreamHandler(StreamHandler):
    """3. Spot `@depth20@100ms` (combined): writes `market:spot-depth:{sym}`."""

    def __init__(
        self,
        ws_url: str,
        symbols: Sequence[str],
        depth_cache: DepthStreamCache,
        *,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self._ws_url = ws_url
        self._symbols = tuple(symbols)
        self._depth_cache = depth_cache
        self._clock_ms = clock_ms
        self._conn: WsConnection | None = None

    @property
    def name(self) -> str:
        return "SpotDepth"

    @property
    def max_idle_seconds(self) -> float:
        return 60.0

    def bind(self, conn: WsConnection) -> None:
        self._conn = conn

    def build_url(self) -> str:
        return StreamUrls.spot_combined_url(self._ws_url, self._symbols, "depth20@100ms")

    async def on_message(self, raw: str) -> None:
        stream = StreamParse.extract_field(raw, '"stream":"', 0)
        if not stream or "@" not in stream:
            return
        symbol = stream.split("@", 1)[0].upper()
        received_at = self._conn.frame_received_at if self._conn is not None else self._clock_ms()
        await self._depth_cache.on_spot_depth_update(symbol, StreamParse.data_object(raw), received_at)


class FuturesStreamHandler(StreamHandler):
    """4. Futures `@markPrice@1s` (`/market`): MSET markprice*, feed:price, funding, ws:broadcast:futures, GapTracker."""

    def __init__(
        self,
        futures_ws_url: str,
        symbols: Sequence[str],
        redis: RedisClient,
        cache_service: CacheService,
        broadcaster: MarketBroadcaster,
        funding_writer: FundingRateWriter,
        *,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self._futures_ws_url = futures_ws_url
        self._symbols = tuple(symbols)
        self._redis = redis
        self._cache = cache_service
        self._broadcaster = broadcaster
        self._funding_writer = funding_writer
        self._clock_ms = clock_ms
        self._conn: WsConnection | None = None
        self.mini_tick_conn: WsConnection | None = None
        self._tracker: GapTracker | None = None

    @property
    def name(self) -> str:
        return "Futures"

    @property
    def max_idle_seconds(self) -> float:
        return 90.0

    def bind(self, conn: WsConnection) -> None:
        self._conn = conn
        self._tracker = GapTracker(self.name, "mark", self._redis, self._broadcaster, clock_ms=self._clock_ms)

    @property
    def is_futures_connected(self) -> bool:
        return (
            self._conn is not None
            and self._conn.is_connected
            and self.mini_tick_conn is not None
            and self.mini_tick_conn.is_connected
        )

    def build_url(self) -> str:
        return StreamUrls.combined_url(self._futures_ws_url, "market", self._symbols, "markPrice@1s")

    async def on_connected(self, ws: Any) -> None:
        if self._tracker is not None:
            await self._tracker.publish_gap()

    async def on_dropped(self, from_ms: int, to_ms: int) -> None:
        if self._tracker is not None:
            await self._tracker.publish_gap_range(from_ms, to_ms)

    async def on_disconnected(self) -> None:
        await self.broadcast_futures_disconnected()

    async def broadcast_futures_disconnected(self) -> None:
        for symbol in self._symbols:
            await self._broadcaster.broadcast_futures_quote(symbol, '{"fws":false}')

    async def on_message(self, raw: str) -> None:
        received_at = self._conn.frame_received_at if self._conn is not None else self._clock_ms()
        if self._tracker is not None:
            await self._tracker.touch(received_at)
        await self.handle(raw)

    @staticmethod
    def parse(raw: str) -> FuturesTick | None:
        stream_idx = raw.find('"stream":"')
        if stream_idx < 0:
            return None
        stream_start = stream_idx + 10
        stream_end = raw.find('"', stream_start)
        if stream_end < 0:
            return None
        stream_name = raw[stream_start:stream_end]
        is_mark_price = stream_name.endswith("markPrice@1s")

        s_idx = raw.find('"s":"')
        if s_idx < 0:
            return None
        symbol = StreamParse.extract_quoted(raw, s_idx + 5)
        price_key = '"p":"' if is_mark_price else '"c":"'
        p_idx = raw.find(price_key, s_idx)
        if p_idx < 0:
            return None
        price = StreamParse.extract_quoted(raw, p_idx + 5)
        if not is_mark_price:
            return FuturesTick(symbol=symbol, price=price, mark_price=False)
        rate = StreamParse.extract_field(raw, '"r":"', s_idx)
        next_time = StreamParse.get_event_time(raw, raw.find('"T":', s_idx), 0)
        return FuturesTick(symbol=symbol, price=price, mark_price=True, rate=rate, next_time=next_time)

    async def handle(self, raw: str) -> None:
        tick = self.parse(raw)
        if tick is None:
            return
        fws = "true" if self.is_futures_connected else "false"
        if tick.mark_price:
            received_at = self._conn.frame_received_at if self._conn is not None else self._clock_ms()
            await self._cache.set_mark_price(tick.symbol, tick.price, received_at)
            await self._broadcaster.broadcast_futures_quote(
                tick.symbol,
                f'{{"mp":"{tick.price}","fws":{fws}}}',
            )
            await self._broadcaster.publish_feed_price(tick.symbol, "markprice", tick.price)
            if tick.rate is not None:
                await self._funding_writer.write(tick.symbol, tick.rate, tick.next_time)
        else:
            await self._cache.set_futures_price(tick.symbol, tick.price)
            await self._broadcaster.broadcast_futures_quote(
                tick.symbol,
                f'{{"fp":"{tick.price}","fws":{fws}}}',
            )
            await self._broadcaster.publish_feed_price(tick.symbol, "futures", tick.price)


class FuturesMiniTickStreamHandler(StreamHandler):
    """5. Futures `@miniTicker` (`/market`, separate physical WS from `markPrice@1s`)."""

    def __init__(
        self,
        futures_ws_url: str,
        symbols: Sequence[str],
        futures_handler: FuturesStreamHandler,
    ) -> None:
        self._futures_ws_url = futures_ws_url
        self._symbols = tuple(symbols)
        self._futures = futures_handler

    @property
    def name(self) -> str:
        return "FuturesMiniTick"

    @property
    def max_idle_seconds(self) -> float:
        return 90.0

    def bind(self, conn: WsConnection) -> None:
        self._futures.mini_tick_conn = conn

    def build_url(self) -> str:
        return StreamUrls.combined_url(self._futures_ws_url, "market", self._symbols, "miniTicker")

    async def on_message(self, raw: str) -> None:
        await self._futures.handle(raw)

    async def on_disconnected(self) -> None:
        await self._futures.broadcast_futures_disconnected()


class ForceOrderStreamHandler(StreamHandler):
    """7. Futures `!forceOrder@arr` (`/market`): whitelist-filtered async PG `force_order` inserts."""

    def __init__(
        self,
        futures_ws_url: str,
        symbols: Sequence[str],
        force_order_writer: ForceOrderWriter,
        *,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self._futures_ws_url = futures_ws_url
        self._whitelist = frozenset(s.upper() for s in symbols)
        self._writer = force_order_writer
        self._clock_ms = clock_ms
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def name(self) -> str:
        return "ForceOrder"

    @property
    def max_idle_seconds(self) -> float:
        return 120.0

    def build_url(self) -> str:
        return StreamUrls.raw_stream_url(self._futures_ws_url, "market", "!forceOrder@arr")

    async def on_message(self, raw: str) -> None:
        o_idx = raw.find('"o":{')
        if o_idx < 0:
            logger.warning("[ForceOrder] Missing o object: %s", raw[:300])
            return
        start_from = o_idx + 5
        symbol = StreamParse.extract_field(raw, '"s":"', start_from)
        if symbol is None or symbol.upper() not in self._whitelist:
            return

        side = StreamParse.extract_field(raw, '"S":"', start_from)
        price = StreamParse.extract_field(raw, '"p":"', start_from)
        avg_price = StreamParse.extract_field(raw, '"ap":"', start_from)
        qty = StreamParse.extract_field(raw, '"q":"', start_from)
        if side is None or price is None or avg_price is None or qty is None:
            logger.warning("[ForceOrder] Missing required fields: %s", raw[:300])
            return

        status = StreamParse.extract_field(raw, '"X":"', start_from) or "FILLED"
        trade_time = StreamParse.get_event_time(raw, raw.find('"T":', start_from), self._clock_ms())

        task = asyncio.create_task(
            self._persist(symbol, side, Decimal(price), Decimal(avg_price), Decimal(qty), status, trade_time),
            name=f"force-order-{symbol}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _persist(
        self,
        symbol: str,
        side: str,
        price: Decimal,
        avg_price: Decimal,
        qty: Decimal,
        status: str,
        trade_time: int,
    ) -> None:
        try:
            await self._writer.handle_force_order(symbol, side, price, avg_price, qty, status, trade_time)
        except Exception as exc:
            logger.warning("[ForceOrder] Insert failed %s %s: %s", symbol, side, exc)

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def close(self) -> None:
        await self.drain()


class DepthStreamHandler(StreamHandler):
    """8. Futures `@depth20@100ms` (`/public`): rewrites `b`/`a` -> `bids`/`asks` + feeds `OrderBooks.on_top`."""

    def __init__(
        self,
        futures_ws_url: str,
        symbols: Sequence[str],
        depth_cache: DepthStreamCache,
        order_books: OrderBooks,
        *,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self._futures_ws_url = futures_ws_url
        self._symbols = tuple(symbols)
        self._depth_cache = depth_cache
        self._books = order_books
        self._clock_ms = clock_ms
        self._conn: WsConnection | None = None

    @property
    def name(self) -> str:
        return "Depth"

    @property
    def max_idle_seconds(self) -> float:
        return 60.0

    def bind(self, conn: WsConnection) -> None:
        self._conn = conn

    def build_url(self) -> str:
        return StreamUrls.endpoint_url(self._futures_ws_url, "public", self._symbols, "depth20@100ms")

    async def on_disconnected(self) -> None:
        self._books.reset_top()

    async def on_message(self, raw: str) -> None:
        s_idx = raw.find('"s":"')
        if s_idx < 0:
            return
        symbol = StreamParse.extract_quoted(raw, s_idx + 5)
        depth_json = StreamParse.data_object(raw).replace('"b":', '"bids":').replace('"a":', '"asks":')
        received_at = self._conn.frame_received_at if self._conn is not None else self._clock_ms()
        await self._depth_cache.on_depth_update(symbol, depth_json, received_at)
        self._books.on_top(symbol, raw, received_at)


class DepthDiffStreamHandler(StreamHandler):
    """9. Futures `@depth@500ms` (`/public`): feeds `OrderBooks.on_diff` (resets on connect/disconnect)."""

    def __init__(
        self,
        futures_ws_url: str,
        symbols: Sequence[str],
        order_books: OrderBooks,
    ) -> None:
        self._futures_ws_url = futures_ws_url
        self._symbols = tuple(symbols)
        self._books = order_books

    @property
    def name(self) -> str:
        return "DepthDiff"

    @property
    def max_idle_seconds(self) -> float:
        return 60.0

    def build_url(self) -> str:
        return StreamUrls.endpoint_url(self._futures_ws_url, "public", self._symbols, "depth@500ms")

    async def on_connected(self, ws: Any) -> None:
        self._books.reset_diff()

    async def on_disconnected(self) -> None:
        self._books.reset_diff()

    async def on_message(self, raw: str) -> None:
        s_idx = raw.find('"s":"')
        if s_idx < 0:
            return
        symbol = StreamParse.extract_quoted(raw, s_idx + 5)
        pu = StreamParse.long_after(raw, '"pu":', s_idx)
        u = StreamParse.long_after(raw, '"u":', s_idx)
        self._books.on_diff(symbol, pu, u, raw)


class KlineStreamHandler(StreamHandler):
    """10. Crypto 5m K-line stream (`@kline_5m`, `/market`): broadcasts + persists & XADDs closed bars."""

    def __init__(
        self,
        futures_ws_url: str,
        symbols: Sequence[str],
        kline_stream_cache: KlineStreamCache,
        broadcaster: MarketBroadcaster,
    ) -> None:
        self._futures_ws_url = futures_ws_url
        self._symbols = tuple(symbols)
        self._cache = kline_stream_cache
        self._broadcaster = broadcaster

    @property
    def name(self) -> str:
        return "Kline5m"

    @property
    def max_idle_seconds(self) -> float:
        return 90.0

    def build_url(self) -> str:
        return StreamUrls.endpoint_url(self._futures_ws_url, "market", self._symbols, "kline_5m")

    async def on_message(self, raw: str) -> None:
        await self.handle(raw, publish_closed=True)

    async def handle(self, raw: str, *, publish_closed: bool) -> None:
        try:
            root = json.loads(raw)
            if not isinstance(root, dict):
                return
            data = root.get("data")
            if not isinstance(data, dict):
                data = root
            k = data.get("k")
            if not isinstance(k, dict):
                return
            symbol = data.get("s")
            if not isinstance(symbol, str) or not symbol.strip():
                symbol = k.get("s")
            interval = k.get("i")
            if not isinstance(symbol, str) or not isinstance(interval, str):
                return

            await self._broadcast_kline(symbol, k)

            if publish_closed and bool(k.get("x", False)):
                bar = KlineBar(
                    open_time=int(k.get("t", 0)),
                    close_time=int(k.get("T", 0)),
                    open=Decimal(str(k["o"])),
                    high=Decimal(str(k["h"])),
                    low=Decimal(str(k["l"])),
                    close=Decimal(str(k["c"])),
                    volume=Decimal(str(k["v"])),
                )
                self._cache.on_closed_bar(symbol, interval, bar)
        except Exception as exc:
            logger.warning("[KlineWS] Parse failed: %s", exc)

    async def _broadcast_kline(self, symbol: str, k: dict[str, Any]) -> None:
        payload = {
            "i": k.get("i"),
            "t": int(k.get("t", 0)),
            "o": str(k.get("o")) if k.get("o") is not None else None,
            "h": str(k.get("h")) if k.get("h") is not None else None,
            "l": str(k.get("l")) if k.get("l") is not None else None,
            "c": str(k.get("c")) if k.get("c") is not None else None,
            "v": str(k.get("v")) if k.get("v") is not None else None,
            "q": str(k.get("q")) if k.get("q") is not None else None,
            "V": str(k.get("V")) if k.get("V") is not None else None,
            "x": bool(k.get("x", False)),
        }
        await self._broadcaster.broadcast_kline(
            symbol,
            json.dumps(payload, separators=(",", ":")),
        )


class _BroadcastOnlyKlineHandler(StreamHandler):
    """Shared lightweight shell for non-crypto 5m and higher-timeframe kline streams (publish_closed=False)."""

    def __init__(
        self,
        stream_name: str,
        suffix: str,
        futures_ws_url: str,
        symbols: Sequence[str],
        kline_handler: KlineStreamHandler,
    ) -> None:
        self._name = stream_name
        self._suffix = suffix
        self._futures_ws_url = futures_ws_url
        self._symbols = tuple(symbols)
        self._kline = kline_handler

    @property
    def name(self) -> str:
        return self._name

    @property
    def max_idle_seconds(self) -> float:
        return 360.0

    def build_url(self) -> str:
        if not self._symbols:
            return ""
        return StreamUrls.endpoint_url(self._futures_ws_url, "market", self._symbols, self._suffix)

    async def on_message(self, raw: str) -> None:
        await self._kline.handle(raw, publish_closed=False)


class CommodityKline5mStreamHandler(_BroadcastOnlyKlineHandler):
    """11. Commodity & TradFi 5m K-line stream (broadcast only, never pollutes `stream:kline:closed`)."""

    def __init__(self, futures_ws_url: str, symbols: Sequence[str], kline_handler: KlineStreamHandler) -> None:
        super().__init__("CommodityKline5m", "kline_5m", futures_ws_url, symbols, kline_handler)


class Kline15mStreamHandler(_BroadcastOnlyKlineHandler):
    """12. Futures 15m K-line stream (16 symbols, broadcast only)."""

    def __init__(self, futures_ws_url: str, symbols: Sequence[str], kline_handler: KlineStreamHandler) -> None:
        super().__init__("Kline15m", "kline_15m", futures_ws_url, symbols, kline_handler)


class Kline1hStreamHandler(_BroadcastOnlyKlineHandler):
    """13. Futures 1h K-line stream (16 symbols, broadcast only)."""

    def __init__(self, futures_ws_url: str, symbols: Sequence[str], kline_handler: KlineStreamHandler) -> None:
        super().__init__("Kline1h", "kline_1h", futures_ws_url, symbols, kline_handler)


class Kline4hStreamHandler(_BroadcastOnlyKlineHandler):
    """14. Futures 4h K-line stream (16 symbols, broadcast only)."""

    def __init__(self, futures_ws_url: str, symbols: Sequence[str], kline_handler: KlineStreamHandler) -> None:
        super().__init__("Kline4h", "kline_4h", futures_ws_url, symbols, kline_handler)


class Kline1dStreamHandler(_BroadcastOnlyKlineHandler):
    """15. Futures 1d K-line stream (16 symbols, broadcast only)."""

    def __init__(self, futures_ws_url: str, symbols: Sequence[str], kline_handler: KlineStreamHandler) -> None:
        super().__init__("Kline1d", "kline_1d", futures_ws_url, symbols, kline_handler)


class TraderFuturesStreamHandler(StreamHandler):
    """16. Dynamic AI-trader `@markPrice@1s` stream polling Redis Set `futures:trader:symbols` every 10s.

    Writes prices and funding rates ONLY (no `feed:price`, no trade stream, no gap tracker).
    Transitions to `IDLE` when the symbol set is empty.
    """

    SYMBOLS_KEY: str = "futures:trader:symbols"
    POLL_INTERVAL_SEC: float = 10.0

    def __init__(
        self,
        futures_ws_url: str,
        redis: RedisClient,
        cache_service: CacheService,
        funding_writer: FundingRateWriter,
        *,
        poll_interval_sec: float = POLL_INTERVAL_SEC,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self._futures_ws_url = futures_ws_url
        self._redis = redis
        self._cache = cache_service
        self._funding_writer = funding_writer
        self._poll_interval_sec = poll_interval_sec
        self._clock_ms = clock_ms
        self._symbols: list[str] = []
        self._conn: WsConnection | None = None
        self.mini_tick_conn: WsConnection | None = None
        self._poll_task: asyncio.Task[None] | None = None

    @property
    def name(self) -> str:
        return "TraderFutures"

    @property
    def max_idle_seconds(self) -> float:
        return 90.0

    @property
    def dynamic_symbols(self) -> bool:
        return True

    @property
    def symbols(self) -> list[str]:
        return list(self._symbols)

    def bind(self, conn: WsConnection) -> None:
        self._conn = conn

    async def init_and_start_poll(self) -> None:
        """Read initial Redis Set before connecting, then start the 10s polling loop."""
        try:
            self._symbols = await self._read_symbols()
        except Exception as exc:
            logger.warning("[TraderFutures] Initial symbol read failed: %s", exc)
            self._symbols = []
        if self._poll_task is None or self._poll_task.done():
            self._poll_task = asyncio.create_task(self._poll_loop(), name="trader-symbols-poll")

    def build_url(self) -> str:
        return self._url("markPrice@1s")

    def mini_tick_url(self) -> str:
        return self._url("miniTicker")

    def _url(self, suffix: str) -> str:
        if not self._symbols:
            return ""
        return StreamUrls.combined_url(self._futures_ws_url, "market", self._symbols, suffix)

    async def on_message(self, raw: str) -> None:
        await self.handle(raw)

    async def handle(self, raw: str) -> None:
        tick = FuturesStreamHandler.parse(raw)
        if tick is None:
            return
        if tick.mark_price:
            received_at = self._conn.frame_received_at if self._conn is not None else self._clock_ms()
            await self._cache.set_mark_price(tick.symbol, tick.price, received_at)
            if tick.rate is not None:
                await self._funding_writer.write(tick.symbol, tick.rate, tick.next_time)
        else:
            await self._cache.set_futures_price(tick.symbol, tick.price)

    async def refresh(self) -> None:
        """Poll `futures:trader:symbols`; reconnect either connection whose target URL changed."""
        latest = await self._read_symbols()
        if latest != self._symbols:
            logger.info("Trader symbols %d -> %d, updating connections", len(self._symbols), len(latest))
            self._symbols = latest
        if self._conn is not None and self.build_url() != self._conn.url:
            self._conn.reconnect_now()
        if self.mini_tick_conn is not None and self.mini_tick_url() != self.mini_tick_conn.url:
            self.mini_tick_conn.reconnect_now()

    async def _poll_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._poll_interval_sec)
                await self.refresh()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("Failed to poll trader symbols: %s", exc)

    async def _read_symbols(self) -> list[str]:
        members = await self._redis.smembers(self.SYMBOLS_KEY)
        return sorted(members)

    async def close(self) -> None:
        if self._poll_task is not None:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None


class TraderMiniTickStreamHandler(StreamHandler):
    """17. Dynamic AI-trader `@miniTicker` companion connection."""

    def __init__(self, trader_handler: TraderFuturesStreamHandler) -> None:
        self._trader = trader_handler

    @property
    def name(self) -> str:
        return "TraderMiniTick"

    @property
    def max_idle_seconds(self) -> float:
        return 90.0

    @property
    def dynamic_symbols(self) -> bool:
        return True

    def bind(self, conn: WsConnection) -> None:
        self._trader.mini_tick_conn = conn

    def build_url(self) -> str:
        return self._trader.mini_tick_url()

    async def on_message(self, raw: str) -> None:
        await self._trader.handle(raw)


# ==================== Multi-Stream Orchestrator ====================


def build_default_handlers(
    settings: Settings,
    *,
    redis: RedisClient,
    cache_service: CacheService,
    broadcaster: MarketBroadcaster,
    depth_cache: DepthStreamCache,
    order_books: OrderBooks,
    kline_stream_cache: KlineStreamCache,
    force_order_writer: ForceOrderWriter,
    spot_symbols: Sequence[str] = ALL_SPOT_SYMBOLS,
    futures_symbols: Sequence[str] = ALL_FUTURES_SYMBOLS,
    crypto_symbols: Sequence[str] = ALL_CRYPTO_SYMBOLS,
    non_crypto_futures_symbols: Sequence[str] = NON_CRYPTO_FUTURES_SYMBOLS,
    clock_ms: Callable[[], int] = _now_ms,
) -> list[StreamHandler]:
    """Instantiate all 17 Binance WebSocket handlers in deterministic registry order."""
    spot_url = settings.binance_ws_url
    fut_url = settings.binance_futures_ws_url

    funding_writer = FundingRateWriter(cache_service, clock_ms=clock_ms)
    trade_writer = TradeStreamWriter(redis)

    spot = SpotStreamHandler(spot_url, spot_symbols, redis, cache_service, broadcaster, clock_ms=clock_ms)
    agg_trade = AggTradeStreamHandler(fut_url, futures_symbols, trade_writer, redis, broadcaster, clock_ms=clock_ms)
    spot_agg_trade = SpotAggTradeStreamHandler(spot_url, spot_symbols, agg_trade, redis, broadcaster, clock_ms=clock_ms)
    spot_depth = SpotDepthStreamHandler(spot_url, spot_symbols, depth_cache, clock_ms=clock_ms)
    futures = FuturesStreamHandler(
        fut_url,
        futures_symbols,
        redis,
        cache_service,
        broadcaster,
        funding_writer,
        clock_ms=clock_ms,
    )
    futures_mini = FuturesMiniTickStreamHandler(fut_url, futures_symbols, futures)
    force_order = ForceOrderStreamHandler(fut_url, futures_symbols, force_order_writer, clock_ms=clock_ms)
    depth = DepthStreamHandler(fut_url, futures_symbols, depth_cache, order_books, clock_ms=clock_ms)
    depth_diff = DepthDiffStreamHandler(fut_url, futures_symbols, order_books)
    kline_5m = KlineStreamHandler(fut_url, crypto_symbols, kline_stream_cache, broadcaster)
    commodity_kline_5m = CommodityKline5mStreamHandler(fut_url, non_crypto_futures_symbols, kline_5m)
    kline_15m = Kline15mStreamHandler(fut_url, futures_symbols, kline_5m)
    kline_1h = Kline1hStreamHandler(fut_url, futures_symbols, kline_5m)
    kline_4h = Kline4hStreamHandler(fut_url, futures_symbols, kline_5m)
    kline_1d = Kline1dStreamHandler(fut_url, futures_symbols, kline_5m)
    trader_futures = TraderFuturesStreamHandler(fut_url, redis, cache_service, funding_writer, clock_ms=clock_ms)
    trader_mini = TraderMiniTickStreamHandler(trader_futures)

    return [
        spot,
        spot_agg_trade,
        spot_depth,
        futures,
        futures_mini,
        agg_trade,
        force_order,
        depth,
        depth_diff,
        kline_5m,
        commodity_kline_5m,
        kline_15m,
        kline_1h,
        kline_4h,
        kline_1d,
        trader_futures,
        trader_mini,
    ]


class BinanceWsClient:
    """Orchestrates all Binance StreamHandlers as resilient WsConnections."""

    QUIET_READY_MS: int = 5_000

    def __init__(
        self,
        handlers: Sequence[StreamHandler],
        registry: WsConnectionRegistry,
        health_publisher: StreamHealthPublisher,
        *,
        ws_factory: Callable[..., Any] | None = None,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self._handlers = list(handlers)
        self._registry = registry
        self._health_publisher = health_publisher
        self._ws_factory = ws_factory
        self._clock_ms = clock_ms
        self._connections: list[WsConnection] = []
        self._opened: bool = False

    @property
    def connections(self) -> tuple[WsConnection, ...]:
        return tuple(self._connections)

    async def open(self) -> None:
        """Assemble WsConnections for every handler, register in health registry, and connect."""
        if self._opened:
            return
        self._opened = True

        # Initialize dynamic trader symbol handler before URL building
        for h in self._handlers:
            if isinstance(h, TraderFuturesStreamHandler):
                await h.init_and_start_poll()

        for h in self._handlers:
            url = h.build_url()
            if (not url or not url.strip()) and not h.dynamic_symbols:
                logger.info("Skipping %s: no subscribed symbols", h.name)
                continue
            conn = WsConnection(
                h.name,
                h.build_url,
                h.on_message,
                h.on_connected,
                h.on_disconnected,
                max_idle_seconds=h.max_idle_seconds,
                on_status_change=self._health_publisher.publish,
                on_dropped=h.on_dropped,
                ws_factory=self._ws_factory,
                clock_ms=self._clock_ms,
            )
            self._registry.register(conn)
            h.bind(conn)
            self._connections.append(conn)

        for conn in self._connections:
            conn.connect()

    async def close(self) -> None:
        """Shut down all WebSocket connections and handler background loops."""
        for h in self._handlers:
            await h.close()
        await asyncio.gather(*(c.shutdown() for c in self._connections), return_exceptions=True)
        self._connections.clear()
        self._opened = False

    def ready(self, *, now_ms: int | None = None) -> bool:
        """True when opened and all connections are IDLE or CONNECTED with data (or connected >= 5s)."""
        if not self._opened:
            return False
        now = self._clock_ms() if now_ms is None else now_ms
        return all(self.is_conn_ready(c, now) for c in self._connections)

    @classmethod
    def is_conn_ready(cls, conn: WsConnection, now_ms: int) -> bool:
        status = conn.status
        if status == StreamStatus.IDLE:
            return True
        if status == StreamStatus.CONNECTED:
            return conn.last_message_at > conn.connected_at or (now_ms - conn.connected_at) >= cls.QUIET_READY_MS
        return False


# Re-export Awaitable-compatible convenience aliases
__all__ = [
    "AggTradeStreamHandler",
    "Awaitable",
    "BinanceWsClient",
    "CommodityKline5mStreamHandler",
    "DepthDiffStreamHandler",
    "DepthStreamHandler",
    "ForceOrderStreamHandler",
    "ForceOrderWriter",
    "FundingRateWriter",
    "FuturesMiniTickStreamHandler",
    "FuturesStreamHandler",
    "FuturesTick",
    "Kline15mStreamHandler",
    "Kline1dStreamHandler",
    "Kline1hStreamHandler",
    "Kline4hStreamHandler",
    "KlineStreamCache",
    "KlineStreamHandler",
    "SpotAggTradeStreamHandler",
    "SpotDepthStreamHandler",
    "SpotStreamHandler",
    "StreamHandler",
    "StreamParse",
    "StreamUrls",
    "TradeStreamWriter",
    "TraderFuturesStreamHandler",
    "TraderMiniTickStreamHandler",
    "build_default_handlers",
]
