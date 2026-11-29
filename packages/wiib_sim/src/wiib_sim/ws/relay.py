"""Redis Pub/Sub -> local WebSocket gateway broadcast relay (`WsBroadcastRelay`).

Subscribes to all 7 `MarketBroadcaster` channels and forwards `{code}|{json}` payloads
to their exact frontend WebSocket destinations:
- `ws:broadcast:crypto`        -> `/topic/crypto/{code}`
- `ws:broadcast:futures`       -> `/topic/futures/{code}`
- `ws:broadcast:kline`         -> `/topic/kline/{code}`
- `ws:broadcast:depth`         -> `/topic/depth/{code}`
- `ws:broadcast:prediction`    -> `/topic/prediction/{code}`
- `ws:broadcast:stream-health` -> `/topic/feed/streams`
- `ws:broadcast:monitor`       -> `/topic/monitor/{code}`
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from wiib_common.redis_client import MarketBroadcaster, RedisClient
from wiib_sim.ws.gateway import QuoteWsManager

logger = logging.getLogger(__name__)


class WsBroadcastRelay:
    """Relays Redis Pub/Sub broadcasts into `QuoteWsManager` topic subscribers."""

    CHANNELS: tuple[str, ...] = (
        MarketBroadcaster.CRYPTO_CHANNEL,
        MarketBroadcaster.FUTURES_CHANNEL,
        MarketBroadcaster.KLINE_CHANNEL,
        MarketBroadcaster.DEPTH_CHANNEL,
        MarketBroadcaster.PREDICTION_CHANNEL,
        MarketBroadcaster.STREAM_HEALTH_CHANNEL,
        MarketBroadcaster.MONITOR_CHANNEL,
    )

    def __init__(
        self,
        redis: RedisClient,
        manager: QuoteWsManager,
        *,
        reconnect_delay_sec: float = 1.0,
    ) -> None:
        self._redis = redis
        self._manager = manager
        self._reconnect_delay_sec = reconnect_delay_sec
        self._pubsub: Any | None = None
        self._task: asyncio.Task[None] | None = None
        self._running: bool = False

    @staticmethod
    def parse_payload(payload: str) -> tuple[str, str] | None:
        """Split `{code}|{json}` payload; returns None if malformed."""
        sep = payload.find("|")
        if sep <= 0:
            return None
        return payload[:sep], payload[sep + 1 :]

    @staticmethod
    def resolve_destination(channel: str, code: str) -> str:
        """Map Redis Pub/Sub channel + code to exact frontend WS destination."""
        if channel == MarketBroadcaster.CRYPTO_CHANNEL:
            return f"/topic/crypto/{code}"
        if channel == MarketBroadcaster.FUTURES_CHANNEL:
            return f"/topic/futures/{code}"
        if channel == MarketBroadcaster.KLINE_CHANNEL:
            return f"/topic/kline/{code}"
        if channel == MarketBroadcaster.DEPTH_CHANNEL:
            return f"/topic/depth/{code}"
        if channel == MarketBroadcaster.PREDICTION_CHANNEL:
            return f"/topic/prediction/{code}"
        if channel == MarketBroadcaster.STREAM_HEALTH_CHANNEL:
            return "/topic/feed/streams"
        if channel == MarketBroadcaster.MONITOR_CHANNEL:
            return f"/topic/monitor/{code}"
        return f"/topic/quote/{code}"

    async def handle_message(self, channel: str, payload: str) -> int:
        """Parse a single Pub/Sub message and fan it out to local WS subscribers."""
        parsed = self.parse_payload(payload)
        if parsed is None:
            logger.warning("[WsRelay] Invalid broadcast payload on %s: %s", channel, payload[:200])
            return 0
        code, body_json = parsed
        dest = self.resolve_destination(channel, code)
        return await self._manager.broadcast(dest, body_json)

    async def start(self) -> None:
        """Subscribe to all 7 Redis channels and start background forwarding loop."""
        if self._running:
            return
        self._running = True
        self._pubsub = self._redis.pubsub(ignore_subscribe_messages=True)
        await self._pubsub.subscribe(*self.CHANNELS)
        self._task = asyncio.create_task(self._listen_loop(), name="ws-broadcast-relay")
        logger.info("[WsRelay] Subscribed to %d Redis broadcast channels", len(self.CHANNELS))

    async def stop(self) -> None:
        """Cancel relay loop and close Pub/Sub connection cleanly."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._pubsub is not None:
            try:
                await self._pubsub.unsubscribe(*self.CHANNELS)
            except Exception:
                pass
            try:
                await self._pubsub.aclose()
            except Exception:
                pass
            self._pubsub = None

    async def _listen_loop(self) -> None:
        while self._running:
            try:
                if self._pubsub is None:
                    self._pubsub = self._redis.pubsub(ignore_subscribe_messages=True)
                    await self._pubsub.subscribe(*self.CHANNELS)
                async for msg in self._pubsub.listen():
                    if not self._running:
                        return
                    if not isinstance(msg, dict) or msg.get("type") != "message":
                        continue
                    channel = msg.get("channel")
                    data = msg.get("data")
                    if isinstance(channel, bytes):
                        channel = channel.decode("utf-8", errors="replace")
                    if isinstance(data, bytes):
                        data = data.decode("utf-8", errors="replace")
                    if isinstance(channel, str) and isinstance(data, str):
                        try:
                            await self.handle_message(channel, data)
                        except Exception as exc:
                            logger.error("[WsRelay] Failed to relay %s: %s", channel, exc)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("[WsRelay] Pub/Sub listen error, reconnecting: %s", exc)
                if self._pubsub is not None:
                    try:
                        await self._pubsub.aclose()
                    except Exception:
                        pass
                    self._pubsub = None
                try:
                    await asyncio.sleep(self._reconnect_delay_sec)
                except asyncio.CancelledError:
                    return
