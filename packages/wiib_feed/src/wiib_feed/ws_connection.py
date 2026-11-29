"""Resilient async WebSocket connection primitive and feed gap tracker.

Faithfully ports upstream Java `WsConnection.java` and `GapTracker.java`:
- Bounded asyncio.Queue(maxsize=4096) inbox with strict arrival-order consumer task
- Oldest-frame eviction on overflow and handler-error drop tracking [dropped_from, dropped_to]
  with 30s-throttled on_dropped callback fired once the consumer catches up
- Exponential reconnect backoff [1, 2, 5, 10, 30] seconds
- Silent-connection watchdog (now - last_message_at > max_idle_seconds * 1000, ignoring PONG/ping)
- StreamStatus state machine (CONNECTED, CONNECTING, RECONNECTING, DISCONNECTED, IDLE)
- Immediate reconnect (`reconnect_now()`) for manual retry, dynamic symbol updates, and lag recovery
- GapTracker persisting `feed:last-msg:{streamName}` (5s throttle) and publishing gap events to `feed:price`
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import websockets

from wiib_common.enums import StreamStatus
from wiib_common.redis_client import MarketBroadcaster, RedisClient

logger = logging.getLogger(__name__)


def _now_ms() -> int:
    return int(time.time() * 1000)


async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


@dataclass(frozen=True, slots=True)
class _Frame:
    text: str
    received_at: int


class WsConnection:
    """Resilient single WebSocket connection with bounded inbox, watchdog, and exponential backoff."""

    INBOX_CAPACITY: int = 4096
    DROP_REPORT_INTERVAL_MS: int = 30_000
    BACKOFF_SECONDS: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 30.0)

    def __init__(
        self,
        name: str,
        url_builder: Callable[[], str],
        message_handler: Callable[[str], Awaitable[None] | None],
        on_connected: Callable[[Any], Awaitable[None] | None] | None = None,
        on_disconnected: Callable[[], Awaitable[None] | None] | None = None,
        *,
        max_idle_seconds: float = 0.0,
        on_status_change: Callable[[], Awaitable[None] | None] | None = None,
        on_dropped: Callable[[int, int], Awaitable[None] | None] | None = None,
        ws_factory: Callable[..., Any] | None = None,
        clock_ms: Callable[[], int] = _now_ms,
        backoff_seconds: tuple[float, ...] = BACKOFF_SECONDS,
        drop_report_interval_ms: int = DROP_REPORT_INTERVAL_MS,
        inbox_capacity: int = INBOX_CAPACITY,
        connect_timeout: float = 10.0,
        watchdog_interval_sec: float | None = None,
    ) -> None:
        self._name = name
        self._url_builder = url_builder
        self._message_handler = message_handler
        self._on_connected = on_connected
        self._on_disconnected = on_disconnected
        self._max_idle_ms: int = int(max_idle_seconds * 1000)
        self._on_status_change = on_status_change
        self._on_dropped = on_dropped
        self._ws_factory = ws_factory
        self._clock_ms = clock_ms
        self._backoff_seconds = backoff_seconds
        self._drop_report_interval_ms = drop_report_interval_ms
        self._connect_timeout = connect_timeout
        self._watchdog_interval_sec = watchdog_interval_sec

        self._ws: Any | None = None
        self._connected: bool = False
        self._connecting: bool = False
        self._reconnecting: bool = False
        self._idle: bool = False
        self._shutdown: bool = False
        self._reconnect_attempt: int = 0
        self._last_message_at: int = 0
        self._connected_at: int = 0
        self._url: str = ""

        self._inbox: asyncio.Queue[_Frame] = asyncio.Queue(maxsize=inbox_capacity)
        self._dropped_count: int = 0
        self._dropped_from: int = 0
        self._dropped_to: int = 0
        self._last_drop_report_at: int = 0
        self._frame_received_at: int = 0

        self._consumer_task: asyncio.Task[None] | None = None
        self._connect_task: asyncio.Task[None] | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()

    # ---- Public Properties & Setters ----

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def ws(self) -> Any | None:
        return self._ws

    @property
    def last_message_at(self) -> int:
        return self._last_message_at

    @property
    def connected_at(self) -> int:
        return self._connected_at

    @property
    def reconnect_attempt(self) -> int:
        return self._reconnect_attempt

    @property
    def url(self) -> str:
        return self._url

    @property
    def frame_received_at(self) -> int:
        return self._frame_received_at

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def set_on_status_change(self, cb: Callable[[], Awaitable[None] | None] | None) -> None:
        self._on_status_change = cb

    def set_on_dropped(self, cb: Callable[[int, int], Awaitable[None] | None] | None) -> None:
        self._on_dropped = cb

    @property
    def status(self) -> StreamStatus:
        """Derive externally visible connection status: CONNECTED > CONNECTING > RECONNECTING > IDLE/DISCONNECTED."""
        if self._connected:
            return StreamStatus.CONNECTED
        if self._connecting:
            return StreamStatus.CONNECTING
        if self._reconnecting:
            return StreamStatus.RECONNECTING
        return StreamStatus.IDLE if self._idle else StreamStatus.DISCONNECTED

    # ---- Inbox & Consumer Drain ----

    def ensure_consumer(self) -> None:
        """Start the single arrival-order consumer task if not already running."""
        if self._shutdown:
            return
        if self._consumer_task is not None and not self._consumer_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._consumer_task = loop.create_task(self._drain(), name=f"ws-consumer-{self._name}")

    def enqueue(self, message: str, received_at_ms: int | None = None) -> None:
        """Enqueue an incoming text frame; evict oldest frame on overflow and record drop window."""
        if self._shutdown:
            return
        self.ensure_consumer()
        ts = self._clock_ms() if received_at_ms is None else received_at_ms
        frame = _Frame(message, ts)
        try:
            self._inbox.put_nowait(frame)
            return
        except asyncio.QueueFull:
            pass

        try:
            old = self._inbox.get_nowait()
            self._mark_dropped(old.received_at)
        except asyncio.QueueEmpty:
            pass

        try:
            self._inbox.put_nowait(frame)
        except asyncio.QueueFull:
            self._mark_dropped(frame.received_at)

        self._dropped_count += 1
        if self._dropped_count % 1000 == 1:
            logger.warning("%s consumer lagging; dropped %d frames so far", self._name, self._dropped_count)

    def _mark_dropped(self, received_at_ms: int) -> None:
        self._dropped_from = received_at_ms if self._dropped_from == 0 else min(self._dropped_from, received_at_ms)
        self._dropped_to = max(self._dropped_to, received_at_ms)

    async def _report_dropped(self) -> None:
        if self._dropped_from == 0:
            return
        now = self._clock_ms()
        if self._last_drop_report_at != 0 and (now - self._last_drop_report_at) < self._drop_report_interval_ms:
            return
        self._last_drop_report_at = now
        from_ms = self._dropped_from
        to_ms = max(from_ms, self._dropped_to)
        self._dropped_from = 0
        self._dropped_to = 0
        cb = self._on_dropped
        if cb is not None:
            try:
                await _maybe_await(cb(from_ms, to_ms))
            except Exception as exc:
                logger.warning("%s on_dropped callback failed: %s", self._name, exc)

    async def _drain(self) -> None:
        while not self._shutdown:
            try:
                frame = await self._inbox.get()
            except asyncio.CancelledError:
                return
            self._frame_received_at = frame.received_at
            try:
                await _maybe_await(self._message_handler(frame.text))
                if self._inbox.empty():
                    await self._report_dropped()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("%s WS message handler failed: %s", self._name, exc)
                self._mark_dropped(frame.received_at)

    # ---- Status Callback ----

    def _fire_status(self) -> None:
        cb = self._on_status_change
        if cb is None:
            return
        try:
            res = cb()
            if inspect.isawaitable(res):
                self._spawn_bg(self._await_status(res))
        except Exception as exc:
            logger.warning("%s status callback failed: %s", self._name, exc)

    async def _await_status(self, coro: Awaitable[Any]) -> None:
        try:
            await coro
        except Exception as exc:
            logger.warning("%s async status callback failed: %s", self._name, exc)

    def _spawn_bg(self, coro: Awaitable[Any]) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    # ---- Connection Lifecycle ----

    def connect(self) -> None:
        """Initiate an async WebSocket connection (or transition to IDLE if URL is empty)."""
        if self._shutdown or self._connected or self._connecting:
            return
        self._connecting = True
        self.ensure_consumer()

        target = (self._url_builder() or "").strip()
        self._idle = not bool(target)
        self._url = "" if self._idle else target
        if self._idle:
            self._connecting = False
            self._reconnecting = False
            logger.info("%s has no subscribed symbols; IDLE", self._name)
            self._fire_status()
            return

        logger.info("Connecting %s WS: %s", self._name, target)
        self._fire_status()
        self._connect_task = asyncio.create_task(self._do_connect(target), name=f"ws-connect-{self._name}")

    async def _open_ws(self, url: str) -> Any:
        if self._ws_factory is not None:
            res = self._ws_factory(url)
            if inspect.isawaitable(res):
                return await res
            return res
        return await websockets.connect(
            url,
            open_timeout=self._connect_timeout,
            ping_interval=None,
            max_size=16 * 1024 * 1024,
        )

    async def _do_connect(self, target: str) -> None:
        ws: Any | None = None
        try:
            ws = await asyncio.wait_for(self._open_ws(target), timeout=self._connect_timeout)
            if self._shutdown:
                await self._safe_close_ws(ws)
                self._connecting = False
                return

            self._ws = ws
            now = self._clock_ms()
            self._last_message_at = now
            self._connected_at = now
            self._connected = True
            self._connecting = False
            self._reconnecting = False
            self._reconnect_attempt = 0
            self._start_idle_watchdog()
            logger.info("%s WS connected", self._name)
            self._fire_status()

            if self._on_connected is not None:
                try:
                    await _maybe_await(self._on_connected(ws))
                except Exception as exc:
                    logger.warning("%s on_connected callback failed: %s", self._name, exc)

            # Start reading frames only AFTER on_connected finishes (mirrors Java ws.request(1) ordering)
            if self._ws is ws and self._connected and not self._shutdown:
                self._reader_task = asyncio.create_task(self._read_loop(ws), name=f"ws-read-{self._name}")
        except asyncio.CancelledError:
            self._connecting = False
            if ws is not None:
                await self._safe_close_ws(ws)
            return
        except Exception as exc:
            logger.error("%s WS connect failed: %s", self._name, exc)
            self._connecting = False
            self._reconnecting = False
            await self.schedule_reconnect()

    async def _read_loop(self, ws: Any) -> None:
        try:
            async for raw in ws:
                if self._ws is not ws or self._shutdown:
                    return
                text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                # Ignore text-level heartbeat frames; only business frames refresh last_message_at
                if text.lower() in ("pong", "ping"):
                    continue
                now = self._clock_ms()
                self._last_message_at = now
                self.enqueue(text, now)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if self._ws is ws and not self._shutdown:
                logger.error("%s WS read error: %s", self._name, exc)
                self._ws = None
                await self._safe_close_ws(ws)
                await self.schedule_reconnect()
            return

        if self._ws is ws and not self._shutdown:
            logger.warning("%s WS closed by remote", self._name)
            self._ws = None
            await self._safe_close_ws(ws)
            await self.schedule_reconnect()

    async def schedule_reconnect(self) -> None:
        """Transition to RECONNECTING, fire on_disconnected, and schedule next connect with backoff."""
        if self._shutdown:
            return
        if self._reconnecting:
            return
        self._reconnecting = True
        self._connected = False
        self._stop_idle_watchdog()
        self._fire_status()

        if self._on_disconnected is not None:
            try:
                await _maybe_await(self._on_disconnected())
            except Exception as exc:
                logger.warning("%s on_disconnected callback failed: %s", self._name, exc)

        attempt = self._reconnect_attempt
        self._reconnect_attempt += 1
        delay = self._backoff_seconds[min(attempt, len(self._backoff_seconds) - 1)]
        logger.info("Reconnecting %s WS in %.2fs (attempt #%d)", self._name, delay, attempt + 1)

        if self._reconnect_task is not None and not self._reconnect_task.done():
            self._reconnect_task.cancel()
        self._reconnect_task = asyncio.create_task(self._delayed_connect(delay), name=f"ws-backoff-{self._name}")

    async def _delayed_connect(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        if self._shutdown:
            return
        self.connect()

    def reconnect_now(self) -> None:
        """Cancel pending backoff, abort current socket, reset attempts, and reconnect immediately."""
        if self._shutdown:
            return
        logger.info("Reconnecting %s WS immediately", self._name)
        if self._reconnect_task is not None and not self._reconnect_task.done():
            self._reconnect_task.cancel()
            self._reconnect_task = None
        old_ws = self._ws
        self._ws = None
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            self._reader_task = None
        if old_ws is not None:
            self._spawn_bg(self._safe_close_ws(old_ws))
        self._stop_idle_watchdog()
        self._connected = False
        self._reconnecting = False
        self._reconnect_attempt = 0
        # Intentionally leave _connecting untouched so an in-flight handshake is not duplicated
        self.connect()

    def _start_idle_watchdog(self) -> None:
        if self._max_idle_ms <= 0:
            return
        self._stop_idle_watchdog()
        interval_sec = (
            self._watchdog_interval_sec
            if self._watchdog_interval_sec is not None
            else max(10.0, (self._max_idle_ms / 3.0) / 1000.0)
        )
        self._watchdog_task = asyncio.create_task(
            self._idle_watchdog_loop(interval_sec),
            name=f"ws-watchdog-{self._name}",
        )

    def _stop_idle_watchdog(self) -> None:
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            self._watchdog_task = None

    async def _idle_watchdog_loop(self, interval_sec: float) -> None:
        try:
            while self._connected and not self._shutdown:
                await asyncio.sleep(interval_sec)
                if not self._connected or self._shutdown:
                    return
                idle_ms = self._clock_ms() - self._last_message_at
                if idle_ms > self._max_idle_ms:
                    logger.warning(
                        "%s WS idle %dms exceeded threshold %dms; reconnecting",
                        self._name,
                        idle_ms,
                        self._max_idle_ms,
                    )
                    old_ws = self._ws
                    self._ws = None
                    if self._reader_task is not None and not self._reader_task.done():
                        self._reader_task.cancel()
                        self._reader_task = None
                    self._connected = False
                    if old_ws is not None:
                        await self._safe_close_ws(old_ws)
                    await self.schedule_reconnect()
                    return
        except asyncio.CancelledError:
            return

    async def send_text(self, text: str) -> bool:
        """Send an application text message on the active socket (e.g. subscribe or text PING)."""
        ws = self._ws
        if not self._connected or ws is None:
            return False
        try:
            await ws.send(text)
            return True
        except Exception as exc:
            logger.debug("%s send_text failed: %s", self._name, exc)
            return False

    def close(self) -> None:
        """Close the active socket without shutting down the consumer (reusable for later connect())."""
        self._stop_idle_watchdog()
        if self._reconnect_task is not None and not self._reconnect_task.done():
            self._reconnect_task.cancel()
            self._reconnect_task = None
        if self._connect_task is not None and not self._connect_task.done():
            self._connect_task.cancel()
            self._connect_task = None
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            self._reader_task = None
        old_ws = self._ws
        self._ws = None
        if old_ws is not None:
            try:
                self._spawn_bg(self._safe_close_ws(old_ws))
            except RuntimeError:
                pass
        self._connected = False
        self._connecting = False
        self._reconnecting = True
        self._reconnect_attempt = 0

    async def shutdown(self) -> None:
        """Permanently shut down connection, timers, and consumer task."""
        self._shutdown = True
        self.close()
        if self._consumer_task is not None and not self._consumer_task.done():
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except asyncio.CancelledError:
                pass
            self._consumer_task = None
        if self._background_tasks:
            tasks = list(self._background_tasks)
            await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    async def _safe_close_ws(ws: Any) -> None:
        try:
            close_fn = getattr(ws, "close", None)
            if close_fn is not None:
                await _maybe_await(close_fn())
        except Exception:
            pass


class GapTracker:
    """Tracks last received frame timestamp per stream and emits gap events on reconnect/drop.

    - Writes `feed:last-msg:{streamName}` to Redis throttled to once per 5 seconds.
    - Emits `{"type":"gap","kind":"mark"|"futures"|"spot","from":ms,"to":ms}` to `feed:price`.
    """

    LAST_MSG_KEY_PREFIX: str = "feed:last-msg:"
    REDIS_WRITE_INTERVAL_MS: int = 5_000

    def __init__(
        self,
        name: str,
        kind: str,
        redis: RedisClient,
        broadcaster: MarketBroadcaster,
        *,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self._name = name
        self._kind = kind
        self._redis = redis
        self._broadcaster = broadcaster
        self._clock_ms = clock_ms
        self._last_ms: int = 0
        self._last_redis_write_ms: int = 0

    @property
    def last_ms(self) -> int:
        return self._last_ms

    @property
    def redis_key(self) -> str:
        return f"{self.LAST_MSG_KEY_PREFIX}{self._name}"

    async def touch(self, received_at_ms: int) -> None:
        """Record latest received frame timestamp and persist to Redis at most once every 5s."""
        self._last_ms = received_at_ms
        if (
            self._last_redis_write_ms != 0
            and (received_at_ms - self._last_redis_write_ms) < self.REDIS_WRITE_INTERVAL_MS
        ):
            return
        self._last_redis_write_ms = received_at_ms
        await self._redis.set(self.redis_key, str(received_at_ms))

    async def publish_gap(self) -> None:
        """Publish [last_frame_ms, now_ms] gap event on reconnect (reads Redis if in-memory is 0)."""
        from_ms = self._last_ms
        if from_ms == 0:
            from_ms = await self._read_last_ms()
        if from_ms == 0:
            return
        await self.publish_gap_range(from_ms, self._clock_ms())

    async def publish_gap_range(self, from_ms: int, to_ms: int) -> None:
        """Publish explicit [from_ms, to_ms] gap event (used for inbox drop recovery too)."""
        await self._broadcaster.publish_feed_gap(self._kind, from_ms, to_ms)
        logger.info("%s gap %dms [%d..%d], emitted gap event", self._name, to_ms - from_ms, from_ms, to_ms)

    async def _read_last_ms(self) -> int:
        val = await self._redis.get(self.redis_key)
        return int(val) if val is not None else 0
