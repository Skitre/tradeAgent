"""Stream health registry, serialized health broadcaster, and process monitor publisher.

Faithfully ports upstream Java:
- `WsConnectionRegistry.java`
- `StreamHealthPublisher.java`
- `JvmMonitorPublisher.java`
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

from wiib_common.redis_client import MarketBroadcaster
from wiib_common.runtime import collect_process_metrics
from wiib_common.schemas import StreamHealthItem, StreamHealthSnapshot
from wiib_feed.ws_connection import WsConnection

logger = logging.getLogger(__name__)


def _now_ms() -> int:
    return int(time.time() * 1000)


class WsConnectionRegistry:
    """Ordered registry of Binance WsConnections providing monotonic health snapshots & manual retry."""

    def __init__(self, *, clock_ms: Callable[[], int] = _now_ms) -> None:
        self._connections: list[WsConnection] = []
        self._clock_ms = clock_ms
        self._last_version: int = 0

    @property
    def connections(self) -> tuple[WsConnection, ...]:
        return tuple(self._connections)

    def register(self, conn: WsConnection) -> None:
        self._connections.append(conn)
        logger.info("[StreamHealth] Registered WS connection: %s", conn.name)

    def clear(self) -> None:
        self._connections.clear()

    def snapshot(self) -> StreamHealthSnapshot:
        """Return full health snapshot with strictly monotonic wall-clock-seeded version."""
        self._last_version = max(self._last_version + 1, self._clock_ms())
        items = [
            StreamHealthItem(
                name=c.name,
                status=c.status,
                last_message_at=c.last_message_at,
                reconnect_attempt=c.reconnect_attempt,
            )
            for c in self._connections
        ]
        return StreamHealthSnapshot(version=self._last_version, streams=items)

    def retry(self, name: str) -> bool:
        """Trigger immediate reconnect on the named stream; returns False if unknown."""
        for conn in self._connections:
            if conn.name == name:
                conn.reconnect_now()
                return True
        logger.warning("[StreamHealth] Retry missed unknown stream name: %s", name)
        return False


class StreamHealthPublisher:
    """Event-driven serialized publisher sending full StreamHealthSnapshot to `ws:broadcast:stream-health`."""

    def __init__(self, registry: WsConnectionRegistry, broadcaster: MarketBroadcaster) -> None:
        self._registry = registry
        self._broadcaster = broadcaster
        self._queue: asyncio.Queue[None] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._task = loop.create_task(self._worker(), name="stream-health-pub")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def publish(self) -> None:
        """Non-blocking callback suitable for WsConnection.on_status_change."""
        self.start()
        self._queue.put_nowait(None)

    async def flush(self) -> None:
        """Wait until all queued health snapshots have been published (primarily for tests)."""
        await self._queue.join()

    async def publish_once(self) -> StreamHealthSnapshot:
        """Capture and immediately publish a snapshot."""
        snap = self._registry.snapshot()
        await self._broadcaster.broadcast_stream_health(snap.model_dump_json(by_alias=True))
        return snap

    async def _worker(self) -> None:
        while True:
            try:
                await self._queue.get()
            except asyncio.CancelledError:
                return
            try:
                await self.publish_once()
            except Exception as exc:
                logger.warning("[StreamHealth] Publish failed: %s", exc)
            finally:
                self._queue.task_done()


class ProcessMonitorPublisher:
    """Publishes feed process metrics every 5 seconds to `ws:broadcast:monitor` (`feed|{json}`)."""

    INTERVAL_SEC: float = 5.0

    def __init__(
        self,
        broadcaster: MarketBroadcaster,
        *,
        interval_sec: float = INTERVAL_SEC,
        service_code: str = "feed",
    ) -> None:
        self._broadcaster = broadcaster
        self._interval_sec = interval_sec
        self._service_code = service_code
        self._task: asyncio.Task[None] | None = None

    async def publish_once(self) -> None:
        try:
            metrics = collect_process_metrics()
            await self._broadcaster.broadcast_monitor(
                self._service_code,
                metrics.model_dump_json(by_alias=True),
            )
        except Exception as exc:
            logger.warning("[Monitor] %s metrics publish failed: %s", self._service_code, exc)

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._loop(), name=f"monitor-pub-{self._service_code}")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._interval_sec)
                await self.publish_once()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("[Monitor] Loop error: %s", exc)
