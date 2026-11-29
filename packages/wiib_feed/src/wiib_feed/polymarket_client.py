"""Polymarket RTDS LiveData & CLOB Market WebSocket client with 5-minute BTC rollover.

Faithfully ports upstream Java `PolymarketWsClient.java`:
- LiveData RTDS WS (`wss://ws-live-data.polymarket.com/`): 5s text PING, 30s idle watchdog,
  5000ms lag reconnect, subscribes to `crypto_prices_twap_sixty` (`btc/usd`), writes
  `prediction:btctwap:history` ZSet (pruned 6m) and broadcasts `ws:broadcast:prediction` (`price|...`)
- CLOB Market WS (`wss://ws-subscriptions-clob.polymarket.com/ws/market`): 10s text PING,
  30s idle watchdog, 3000ms lag reconnect, subscribes to `[upId, downId]`, handles `book`,
  `price_change` (bid <= 0 / ask >= 1 normalized to None), and `last_trade_price` (`activity|...`)
- 50ms tick loop: detects 5-minute window rollover (`btc-updown-5m-{ws}`), emits
  `lock`/`create`/`syncopen`/`settle` on `stream:prediction:round` (MAXLEN ~ 1000),
  polls Gamma API (`prediction:window:{ws}` clock calibration) and `PolymarketPriceClient`
  open/close TWAP prices, flushes dirty books to `prediction:quote` + `market|...`, and
  re-pushes book every 1s as heartbeat.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from wiib_common.market import PolymarketPriceClient, PredictionStreamChannels, round2
from wiib_common.redis_client import CacheService, MarketBroadcaster, PredictionQuote, RedisClient
from wiib_feed.ws_connection import WsConnection

logger = logging.getLogger(__name__)


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass(frozen=True, slots=True)
class Top:
    """Best bid and best ask for one CLOB outcome token (`None` = empty side)."""

    bid: Decimal | None
    ask: Decimal | None


EMPTY_TOP = Top(bid=None, ask=None)


@dataclass(frozen=True, slots=True)
class RoundInfo:
    """Current 5-minute round windowStart + Polymarket CLOB token IDs."""

    window_start: int
    up_id: str
    down_id: str


def _parse_decimal(val: Any) -> Decimal | None:
    if val is None or val == "":
        return None
    try:
        return Decimal(str(val))
    except Exception:
        return None


def _quoted_decimal(val: Decimal | None) -> str:
    return "null" if val is None else f'"{format(val, "f")}"'


class PolymarketWsClient:
    """Manages Polymarket LiveData TWAP WS, CLOB Market WS, and 5-minute BTC round lifecycle."""

    LIVE_DATA_URL: str = "wss://ws-live-data.polymarket.com/"
    CLOB_URL: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    WINDOW_SECONDS: int = 300
    LIVE_DATA_PING_SECONDS: float = 5.0
    CLOB_PING_SECONDS: float = 10.0
    TWAP_TOPIC: str = "crypto_prices_twap_sixty"
    ROUND_STREAM_MAXLEN: int = 1_000
    WS_MAX_IDLE_SECONDS: float = 30.0
    CLOB_MAX_LAG_MS: int = 3_000
    LIVE_DATA_MAX_LAG_MS: int = 5_000
    WS_MIN_LIFE_MS: int = 10_000
    BOOK_TICK_SEC: float = 0.05

    def __init__(
        self,
        broadcaster: MarketBroadcaster,
        cache_service: CacheService,
        redis: RedisClient,
        price_client: PolymarketPriceClient,
        *,
        ws_factory: Callable[..., Any] | None = None,
        clock_ms: Callable[[], int] = _now_ms,
        gamma_retry_sec: float = 2.0,
        open_price_interval_sec: float = 1.0,
        open_price_max_attempts: int = 60,
        close_price_initial_delay_sec: float = 60.0,
        close_price_interval_sec: float = 10.0,
        close_price_max_attempts: int = 6,
        book_tick_sec: float = BOOK_TICK_SEC,
        live_data_ping_sec: float = LIVE_DATA_PING_SECONDS,
        clob_ping_sec: float = CLOB_PING_SECONDS,
    ) -> None:
        self._broadcaster = broadcaster
        self._cache = cache_service
        self._redis = redis
        self._price_client = price_client
        self._ws_factory = ws_factory
        self._clock_ms = clock_ms

        self._gamma_retry_sec = gamma_retry_sec
        self._open_price_interval_sec = open_price_interval_sec
        self._open_price_max_attempts = open_price_max_attempts
        self._close_price_initial_delay_sec = close_price_initial_delay_sec
        self._close_price_interval_sec = close_price_interval_sec
        self._close_price_max_attempts = close_price_max_attempts
        self._book_tick_sec = book_tick_sec
        self._live_data_ping_sec = live_data_ping_sec
        self._clob_ping_sec = clob_ping_sec

        self._shutdown: bool = False
        self._opened: bool = False
        self._live_data_ws: WsConnection | None = None
        self._clob_ws: WsConnection | None = None

        self._last_subscribed_slug: str | None = None
        self._round: RoundInfo | None = None
        self._book_updated_at_ms: int = 0
        self._tops: dict[str, Top] = {}
        self._book_dirty: bool = False
        self._last_second: int = 0
        self._twap_ts_ms: int = 0

        self._tasks: set[asyncio.Task[Any]] = set()
        self._loop_tasks: list[asyncio.Task[Any]] = []

    @property
    def live_data_ws(self) -> WsConnection | None:
        return self._live_data_ws

    @property
    def clob_ws(self) -> WsConnection | None:
        return self._clob_ws

    @property
    def current_round(self) -> RoundInfo | None:
        return self._round

    @property
    def book_updated_at_ms(self) -> int:
        return self._book_updated_at_ms

    @property
    def twap_ts_ms(self) -> int:
        return self._twap_ts_ms

    def current_window_start(self) -> int:
        now_sec = self._clock_ms() // 1000
        return now_sec - (now_sec % self.WINDOW_SECONDS)

    @staticmethod
    def event_slug(window_start: int) -> str:
        return f"btc-updown-5m-{window_start}"

    def ready(self) -> bool:
        return self._live_data_ws is not None and self._live_data_ws.is_connected and self._round is not None

    def _spawn(self, coro: Any, *, name: str) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ---- Lifecycle ----

    async def open(self) -> None:
        if self._opened:
            return
        self._shutdown = False
        self._opened = True

        self._live_data_ws = WsConnection(
            "LiveData",
            lambda: self.LIVE_DATA_URL,
            self.on_live_data_message,
            self._on_live_data_connected,
            None,
            max_idle_seconds=self.WS_MAX_IDLE_SECONDS,
            ws_factory=self._ws_factory,
            clock_ms=self._clock_ms,
        )
        self._clob_ws = WsConnection(
            "CLOB",
            lambda: self.CLOB_URL,
            self.on_clob_message,
            self._on_clob_connected,
            None,
            max_idle_seconds=self.WS_MAX_IDLE_SECONDS,
            ws_factory=self._ws_factory,
            clock_ms=self._clock_ms,
        )

        self._live_data_ws.connect()
        self._loop_tasks = [
            asyncio.create_task(
                self._ping_loop(self._live_data_ws, self._live_data_ping_sec),
                name="polymarket-ping-livedata",
            ),
            asyncio.create_task(
                self._ping_loop(self._clob_ws, self._clob_ping_sec),
                name="polymarket-ping-clob",
            ),
            asyncio.create_task(self._tick_loop(), name="polymarket-tick"),
        ]
        self._spawn(self.prepare_current_market(self.current_window_start()), name="polymarket-prepare")

    async def close(self) -> None:
        self._shutdown = True
        self._opened = False
        for task in self._loop_tasks:
            task.cancel()
        if self._loop_tasks:
            await asyncio.gather(*self._loop_tasks, return_exceptions=True)
            self._loop_tasks.clear()
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
            self._tasks.clear()
        if self._live_data_ws is not None:
            await self._live_data_ws.shutdown()
        if self._clob_ws is not None:
            await self._clob_ws.shutdown()

    # ---- Tick, Heartbeats & Lag Recovery ----

    async def _ping_loop(self, conn: WsConnection, interval_sec: float) -> None:
        while not self._shutdown:
            try:
                await asyncio.sleep(interval_sec)
                if not self._shutdown:
                    await conn.send_text("PING")
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Polymarket PING failed (%s): %s", conn.name, exc)

    async def _tick_loop(self) -> None:
        while not self._shutdown:
            try:
                await asyncio.sleep(self._book_tick_sec)
                if not self._shutdown:
                    await self.tick()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("Polymarket tick error: %s", exc)

    async def tick(self) -> None:
        """Single 50ms tick: rollover check, dirty book flush, and 1s heartbeat + lag check."""
        await self.check_round_rotation()
        try:
            await self.flush_book()
            sec = self._clock_ms() // 1000
            if sec != self._last_second:
                self._last_second = sec
                await self.repush_book()
                if self._clob_ws is not None:
                    self.reconnect_if_lagging(self._clob_ws, self._book_updated_at_ms, self.CLOB_MAX_LAG_MS)
                if self._live_data_ws is not None:
                    self.reconnect_if_lagging(self._live_data_ws, self._twap_ts_ms, self.LIVE_DATA_MAX_LAG_MS)
        except Exception as exc:
            logger.warning("Polymarket book refresh failed: %s", exc)

    async def flush_book(self) -> None:
        if not self._book_dirty:
            return
        self._book_dirty = False
        r = self._round
        if r is None:
            return
        up = self._top(r.up_id)
        down = self._top(r.down_id)
        await self._put_quote(r, up, down)
        await self._broadcast_book(up, down)

    async def repush_book(self) -> None:
        r = self._round
        if r is None or self._book_updated_at_ms <= 0:
            return
        up = self._top(r.up_id)
        down = self._top(r.down_id)
        if self._clob_ws is not None and self._clob_ws.is_connected:
            await self._put_quote(r, up, down)
        await self._broadcast_book(up, down)

    async def _put_quote(self, r: RoundInfo, up: Top, down: Top) -> None:
        await self._cache.put_prediction_quote(
            PredictionQuote(
                window_start=r.window_start,
                up_bid=up.bid,
                up_ask=up.ask,
                down_bid=down.bid,
                down_ask=down.ask,
            )
        )

    def reconnect_if_lagging(self, conn: WsConnection, data_ts_ms: int, max_lag_ms: int) -> bool:
        """Reconnect immediately if connection lived >= 10s and upstream data lags by > max_lag_ms."""
        now = self._clock_ms()
        if data_ts_ms <= 0 or not conn.is_connected or (now - conn.connected_at) < self.WS_MIN_LIFE_MS:
            return False
        lag = now - data_ts_ms
        if lag > max_lag_ms:
            logger.info("%s data lagging by %dms (> %dms); reconnecting", conn.name, lag, max_lag_ms)
            conn.reconnect_now()
            return True
        return False

    def _top(self, asset_id: str) -> Top:
        return self._tops.get(asset_id, EMPTY_TOP)

    # ---- WS Connect Callbacks ----

    @classmethod
    def build_live_data_subscribe_msg(cls) -> str:
        payload = {
            "action": "subscribe",
            "subscriptions": [
                {
                    "topic": cls.TWAP_TOPIC,
                    "type": "*",
                    "filters": '{"symbol":"btc/usd"}',
                }
            ],
        }
        return json.dumps(payload, separators=(",", ":"))

    async def _on_live_data_connected(self, ws: Any) -> None:
        await ws.send(self.build_live_data_subscribe_msg())
        logger.info("Subscribed Polymarket LiveData: %s", self.TWAP_TOPIC)

    async def _on_clob_connected(self, ws: Any) -> None:
        r = self._round
        if r is None:
            if self._clob_ws is not None:
                self._clob_ws.close()
            return
        msg = {
            "assets_ids": [r.up_id, r.down_id],
            "type": "market",
            "custom_feature_enabled": True,
        }
        await ws.send(json.dumps(msg, separators=(",", ":")))
        logger.info("Subscribed Polymarket CLOB market: up=%s down=%s", r.up_id, r.down_id)

    # ---- 5-Minute Round Rotation & Polling ----

    async def check_round_rotation(self) -> bool:
        """Detect 5-minute window rollover and drive lock/create/poll lifecycle. Returns True if rotated."""
        try:
            window_start = self.current_window_start()
            new_slug = self.event_slug(window_start)
            if new_slug == self._last_subscribed_slug:
                return False

            self._last_subscribed_slug = new_slug
            prev_window_start = window_start - self.WINDOW_SECONDS
            self._round = None

            # 1. Lock previous round (OPEN -> LOCKED in sim)
            await self.publish_round_event("lock", prev_window_start)

            # 2. Close old CLOB WS, clear stale book, broadcast empty quotes
            if self._clob_ws is not None:
                self._clob_ws.close()
            self._tops.clear()
            self._book_updated_at_ms = 0
            self._book_dirty = False
            await self._broadcast_book(EMPTY_TOP, EMPTY_TOP)

            # 3. Emit create for new round & spawn async Gamma/open/close pollers
            await self.publish_round_event("create", window_start)
            self._spawn(self.poll_market_assets(window_start), name=f"pm-gamma-{window_start}")
            self._spawn(self.poll_open_price(window_start), name=f"pm-open-{window_start}")
            self._spawn(self.poll_close_price(prev_window_start), name=f"pm-close-{prev_window_start}")
            return True
        except Exception as exc:
            logger.warning("Polymarket round rotation check failed: %s", exc)
            return False

    async def publish_round_event(self, event_type: str, window_start: int) -> str | None:
        try:
            return await self._redis.xadd(
                PredictionStreamChannels.ROUND_STREAM,
                {"type": event_type, "windowStart": str(window_start)},
                maxlen=self.ROUND_STREAM_MAXLEN,
                approximate=True,
            )
        except Exception as exc:
            logger.error(
                "[PredictionRound] XADD failed type=%s windowStart=%d err=%s",
                event_type,
                window_start,
                exc,
            )
            return None

    async def prepare_current_market(self, window_start: int) -> None:
        if window_start == self.current_window_start():
            self._last_subscribed_slug = self.event_slug(window_start)
        await self.publish_round_event("create", window_start)
        self._spawn(self.poll_open_price(window_start), name=f"pm-open-{window_start}")
        await self.poll_market_assets(window_start)

    async def poll_market_assets(self, window_start: int) -> bool:
        while not self._shutdown and window_start == self.current_window_start():
            try:
                if await self.refresh_market_assets(window_start):
                    return True
            except Exception as exc:
                logger.warning("CLOB token fetch error slug=%s err=%s", self.event_slug(window_start), exc)
            try:
                await asyncio.sleep(self._gamma_retry_sec)
            except asyncio.CancelledError:
                return False
        logger.warning("Failed to resolve CLOB tokens for slug=%s", self.event_slug(window_start))
        return False

    async def refresh_market_assets(self, window_start: int) -> bool:
        slug = self.event_slug(window_start)
        snapshot = await self._price_client.fetch_gamma_event(slug)
        if snapshot is None:
            return False

        up_id = snapshot.up_token_id
        down_id = snapshot.down_token_id
        if not up_id or not down_id:
            return False

        # Calibrate official window clock from Gamma HTTP Date header
        start_ms = window_start * 1000
        ref_now_ms = (
            snapshot.upstream_time_ms if snapshot.upstream_time_ms is not None else snapshot.local_received_time_ms
        )
        await self._cache.put_prediction_official_window(
            window_start,
            start_ms,
            start_ms + self.WINDOW_SECONDS * 1000,
            ref_now_ms,
            snapshot.local_received_time_ms,
        )
        # Re-emit create so frontend gets calibrated official window timing
        await self.publish_round_event("create", window_start)

        if window_start != self.current_window_start():
            return False

        next_round = RoundInfo(window_start=window_start, up_id=up_id, down_id=down_id)
        changed = next_round != self._round
        self._round = next_round
        if changed and self._clob_ws is not None and self._clob_ws.is_connected:
            self._clob_ws.close()
        self._maybe_connect_clob_ws()
        logger.info("Polymarket CLOB tokens ready: slug=%s up=%s down=%s", slug, up_id, down_id)
        return True

    def _maybe_connect_clob_ws(self) -> None:
        if self._round is None or self._clob_ws is None or self._clob_ws.is_connected:
            return
        self._clob_ws.connect()

    async def poll_open_price(self, window_start: int) -> bool:
        for attempt in range(1, self._open_price_max_attempts + 1):
            if self._shutdown:
                return False
            try:
                await asyncio.sleep(self._open_price_interval_sec)
            except asyncio.CancelledError:
                return False
            if await self._cache.get_polymarket_open_price(window_start) is not None:
                logger.info("openPrice already cached windowStart=%d", window_start)
                return True
            price = await self._price_client.fetch_crypto_price(window_start)
            if price is None or price.open_price is None:
                continue
            await self._cache.put_polymarket_open_price(window_start, price.open_price)
            await self.publish_round_event("syncopen", window_start)
            logger.info("openPrice fetched windowStart=%d price=%s attempt=%d", window_start, price.open_price, attempt)
            return True
        logger.warning("openPrice unavailable after %d attempts windowStart=%d", self._open_price_max_attempts, window_start)
        return False

    async def poll_close_price(self, prev_window_start: int) -> bool:
        try:
            await asyncio.sleep(self._close_price_initial_delay_sec)
        except asyncio.CancelledError:
            return False
        for attempt in range(1, self._close_price_max_attempts + 1):
            if self._shutdown:
                return False
            if attempt > 1:
                try:
                    await asyncio.sleep(self._close_price_interval_sec)
                except asyncio.CancelledError:
                    return False
            if await self._cache.get_polymarket_close_price(prev_window_start) is not None:
                logger.info("closePrice already cached windowStart=%d", prev_window_start)
                return True
            price = await self._price_client.fetch_crypto_price(prev_window_start)
            if price is None or not price.completed or price.close_price is None:
                continue
            await self._cache.put_polymarket_close_price(prev_window_start, price.close_price)
            await self.publish_round_event("settle", prev_window_start)
            logger.info(
                "closePrice fetched & settle emitted windowStart=%d price=%s attempt=%d",
                prev_window_start,
                price.close_price,
                attempt,
            )
            return True
        logger.warning(
            "closePrice unavailable after %d attempts windowStart=%d",
            self._close_price_max_attempts,
            prev_window_start,
        )
        return False

    # ---- LiveData & CLOB Message Handlers ----

    async def on_live_data_message(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
            if not isinstance(msg, dict):
                return
            if msg.get("topic") == self.TWAP_TOPIC:
                await self._on_twap_price(msg)
        except Exception as exc:
            logger.warning("Failed to parse LiveData message: %s", exc)

    async def _on_twap_price(self, msg: dict[str, Any]) -> None:
        payload = msg.get("payload")
        if not isinstance(payload, dict):
            return
        value = _parse_decimal(payload.get("value"))
        if value is None:
            return
        ts_val = payload.get("timestamp")
        if ts_val is not None:
            try:
                self._twap_ts_ms = int(ts_val)
            except (TypeError, ValueError):
                pass
        now = self._clock_ms()
        await self._cache.add_btc_twap_point(now, value)
        await self._broadcaster.broadcast_prediction(
            "price",
            f'{{"price":"{format(value, "f")}","ts":{now}}}',
        )

    async def on_clob_message(self, raw: str) -> None:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        await self._handle_clob_event(item)
            elif isinstance(parsed, dict):
                await self._handle_clob_event(parsed)
        except Exception as exc:
            logger.warning("Failed to parse CLOB message: %s", exc)

    async def _handle_clob_event(self, msg: dict[str, Any]) -> None:
        event_type = msg.get("event_type")
        if event_type == "price_change":
            self._on_price_change(msg)
        elif event_type == "last_trade_price":
            await self._on_last_trade_price(msg)
        elif event_type == "book":
            self._on_book_snapshot(msg)

    def _on_book_snapshot(self, msg: dict[str, Any]) -> None:
        asset_id = msg.get("asset_id")
        if not isinstance(asset_id, str) or self._side_for_asset(asset_id) is None:
            return
        bid = self.best_price(msg.get("bids"), highest=True)
        ask = self.best_price(msg.get("asks"), highest=False)
        event_ms = self.parse_clob_timestamp(msg.get("timestamp"), now_ms=self._clock_ms())
        self.update_top(asset_id, bid, ask, event_ms)

    def _on_price_change(self, msg: dict[str, Any]) -> None:
        event_ms = self.parse_clob_timestamp(msg.get("timestamp"), now_ms=self._clock_ms())
        changes = msg.get("price_changes")
        if not isinstance(changes, list):
            return
        for change in changes:
            if not isinstance(change, dict):
                continue
            asset_id = change.get("asset_id")
            if not isinstance(asset_id, str) or self._side_for_asset(asset_id) is None:
                continue
            bid = _parse_decimal(change.get("best_bid"))
            ask = _parse_decimal(change.get("best_ask"))
            self.update_top(asset_id, bid, ask, event_ms)

    def update_top(self, asset_id: str, bid: Decimal | None, ask: Decimal | None, event_ms: int) -> None:
        """Store normalized top-of-book: bid <= 0 -> None, ask >= 1 -> None."""
        norm_bid = bid if (bid is not None and bid > 0) else None
        norm_ask = ask if (ask is not None and ask < Decimal("1")) else None
        self._tops[asset_id] = Top(bid=norm_bid, ask=norm_ask)
        self._book_updated_at_ms = event_ms
        self._book_dirty = True

    @staticmethod
    def best_price(levels: Any, *, highest: bool) -> Decimal | None:
        """Select highest bid or lowest ask from `[{price, size}]` regardless of input ordering."""
        if not isinstance(levels, list):
            return None
        best: Decimal | None = None
        for lvl in levels:
            if not isinstance(lvl, dict):
                continue
            price = _parse_decimal(lvl.get("price"))
            if price is None:
                continue
            if best is None or (price > best if highest else price < best):
                best = price
        return best

    async def _on_last_trade_price(self, msg: dict[str, Any]) -> None:
        asset_id = msg.get("asset_id")
        if not isinstance(asset_id, str):
            return
        side = self._side_for_asset(asset_id)
        if side is None:
            return
        price = _parse_decimal(msg.get("price"))
        size = _parse_decimal(msg.get("size"))
        amount = round2(price * size) if (price is not None and size is not None) else Decimal("0.00")
        outcome = "Up" if side == "UP" else "Down"
        ts = self.parse_clob_timestamp(msg.get("timestamp"), now_ms=self._clock_ms())
        payload = f'{{"outcome":"{outcome}","side":"{side}","amount":{format(amount, "f")},"ts":{ts}}}'
        await self._broadcaster.broadcast_prediction("activity", payload)

    def _side_for_asset(self, asset_id: str | None) -> str | None:
        r = self._round
        if not asset_id or r is None:
            return None
        if asset_id == r.up_id:
            return "UP"
        if asset_id == r.down_id:
            return "DOWN"
        return None

    @staticmethod
    def parse_clob_timestamp(timestamp: Any, *, now_ms: int | None = None) -> int:
        fallback = _now_ms() if now_ms is None else now_ms
        if timestamp is None:
            return fallback
        text = str(timestamp).strip()
        if not text:
            return fallback
        try:
            ts = int(text)
            return ts * 1000 if ts < 10_000_000_000 else ts
        except ValueError:
            return fallback

    async def _broadcast_book(self, up: Top, down: Top) -> None:
        payload = (
            f'{{"upBid":{_quoted_decimal(up.bid)},"upAsk":{_quoted_decimal(up.ask)},'
            f'"downBid":{_quoted_decimal(down.bid)},"downAsk":{_quoted_decimal(down.ask)},'
            f'"ts":{self._clock_ms()}}}'
        )
        await self._broadcaster.broadcast_prediction("market", payload)
