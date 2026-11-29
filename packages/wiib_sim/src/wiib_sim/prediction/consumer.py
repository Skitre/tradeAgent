"""Redis Stream consumer for `stream:prediction:round` (FIFO lock/create/syncopen/settle)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Mapping

from wiib_common.market.symbols import PredictionStreamChannels
from wiib_common.redis_client import RedisClient
from wiib_sim.prediction.service import PredictionService

logger = logging.getLogger(__name__)


class PredictionRoundConsumer:
    """Port of PredictionRoundConsumer.java consuming `stream:prediction:round` (group `sim`)."""

    STREAM = PredictionStreamChannels.ROUND_STREAM
    GROUP = PredictionStreamChannels.GROUP
    CONSUMER = "sim"
    POLL_INTERVAL_SEC = 0.5

    def __init__(
        self,
        redis: RedisClient,
        prediction_service: PredictionService,
        *,
        consumer_name: str = CONSUMER,
        poll_interval_sec: float = POLL_INTERVAL_SEC,
    ) -> None:
        self.redis = redis
        self.prediction = prediction_service
        self.consumer_name = consumer_name
        self.poll_interval_sec = poll_interval_sec
        self._running = False
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._running:
            return
        await self.redis.xgroup_create(self.STREAM, self.GROUP, id="$", mkstream=True)
        self._running = True
        self._task = asyncio.create_task(self._poll_loop(), name="prediction-round-consumer")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def poll_once(self, *, count: int = 50) -> int:
        """Read and process one batch from `stream:prediction:round`."""
        entries = await self.redis.xreadgroup(
            self.GROUP,
            self.consumer_name,
            {self.STREAM: ">"},
            count=count,
        )
        processed = 0
        for stream_name, records in entries:
            ack_ids: list[str] = []
            for record_id, fields in records:
                await self.process_record(fields, record_id=record_id)
                ack_ids.append(record_id)
                processed += 1
            if ack_ids:
                await self.redis.xack(stream_name, self.GROUP, *ack_ids)
        return processed

    async def process_record(self, fields: Mapping[str, str], *, record_id: str = "") -> None:
        """Dispatch single event without raising so auto-ACK never piles up pending records."""
        event_type = fields.get("type", "")
        try:
            if event_type == "lock":
                await self.prediction.lock_round(int(fields["windowStart"]))
            elif event_type == "create":
                ws = int(fields["windowStart"]) if "windowStart" in fields else None
                await self.prediction.create_new_round(ws)
            elif event_type == "syncopen":
                ws = int(fields["windowStart"]) if "windowStart" in fields else None
                await self.prediction.sync_open_price(ws)
            elif event_type == "settle":
                await self.prediction.settle_round(int(fields["windowStart"]))
            else:
                logger.warning("[PredictionRound] Unknown event type=%s fields=%s", event_type, dict(fields))
        except Exception as exc:
            logger.error("[PredictionRound] Failed id=%s fields=%s err=%s", record_id, dict(fields), exc)

    async def _poll_loop(self) -> None:
        while self._running:
            try:
                n = await self.poll_once()
                if n == 0:
                    await asyncio.sleep(self.poll_interval_sec)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("[PredictionRound] Poll error: %s", exc)
                await asyncio.sleep(1.0)
