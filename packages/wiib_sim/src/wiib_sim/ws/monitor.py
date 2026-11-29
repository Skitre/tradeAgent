"""Sim process monitor publisher (`/topic/monitor/sim`) and admin Feed stream monitor proxy."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import APIRouter, Depends, Request

from wiib_common.auth import INTERNAL_TOKEN_HEADER, require_admin
from wiib_common.config import Settings, get_settings
from wiib_common.enums import ErrorCode
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.runtime import collect_process_metrics
from wiib_common.schemas import Result
from wiib_sim.ws.gateway import QuoteWsManager

logger = logging.getLogger(__name__)


class SimMonitorTask:
    """Periodically publishes `wiib_sim` process metrics to `/topic/monitor/sim` every 5 seconds."""

    DESTINATION: str = "/topic/monitor/sim"
    INTERVAL_SEC: float = 5.0

    def __init__(
        self,
        manager: QuoteWsManager,
        *,
        interval_sec: float = INTERVAL_SEC,
    ) -> None:
        self._manager = manager
        self._interval_sec = interval_sec
        self._task: asyncio.Task[None] | None = None

    async def push_once(self) -> int:
        """Collect process metrics and broadcast JSON to `/topic/monitor/sim`."""
        try:
            payload = collect_process_metrics().model_dump_json(by_alias=True)
            return await self._manager.broadcast(self.DESTINATION, payload)
        except Exception as exc:
            logger.warning("[SimMonitor] Failed to push metrics: %s", exc)
            return 0

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._loop(), name="sim-monitor-push")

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
                await self.push_once()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("[SimMonitor] Loop error: %s", exc)


class FeedInternalClient:
    """Async HTTP client calling `wiib_feed` `/internal/streams` endpoints with `X-Internal-Token`."""

    def __init__(
        self,
        base_url: str,
        internal_api_token: str,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.internal_api_token = internal_api_token
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self.base_url,
            headers={INTERNAL_TOKEN_HEADER: self.internal_api_token},
            timeout=httpx.Timeout(5.0, connect=1.0),
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> FeedInternalClient:
        cfg = settings or get_settings()
        return cls(
            base_url=cfg.feed_internal_base_url,
            internal_api_token=cfg.internal_api_token,
            http_client=http_client,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {INTERNAL_TOKEN_HEADER: self.internal_api_token}

    async def get_streams(self) -> Any:
        resp = await self._client.get(f"{self.base_url}/internal/streams", headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    async def retry_stream(self, name: str) -> Any:
        encoded = quote(name, safe="")
        resp = await self._client.post(f"{self.base_url}/internal/streams/{encoded}/retry", headers=self._headers())
        resp.raise_for_status()
        return resp.json()


def create_feed_monitor_router(
    feed_client: FeedInternalClient | None = None,
    *,
    settings: Settings | None = None,
    messages: MessageCatalog | None = None,
) -> APIRouter:
    """Create admin-protected `/api/monitor/streams` proxy router matching `FeedStreamMonitorController.java`."""
    router = APIRouter(prefix="/api/monitor/streams", tags=["monitor"])
    catalog = messages or get_message_catalog()

    def _resolve_client(request: Request) -> FeedInternalClient:
        if feed_client is not None:
            return feed_client
        state_client = getattr(request.app.state, "feed_client", None)
        if isinstance(state_client, FeedInternalClient):
            return state_client
        cfg = settings or getattr(request.app.state, "settings", None) or get_settings()
        client = FeedInternalClient.from_settings(cfg)
        request.app.state.feed_client = client
        return client

    @router.get("")
    async def list_streams(
        request: Request,
        _admin_id: int = Depends(require_admin),
    ) -> Result[Any]:
        try:
            data = await _resolve_client(request).get_streams()
            return Result.ok(data)
        except Exception as exc:
            logger.warning("Failed to fetch feed stream health: %s", exc)
            msg = catalog.get("sim.feed.statusFailed", {"reason": str(exc)})
            return Result.fail(ErrorCode.SYSTEM_ERROR, msg)

    @router.post("/{name}/retry")
    async def retry_stream(
        name: str,
        request: Request,
        _admin_id: int = Depends(require_admin),
    ) -> Result[Any]:
        try:
            data = await _resolve_client(request).retry_stream(name)
            return Result.ok(data)
        except Exception as exc:
            logger.warning("Failed to retry feed stream %s: %s", name, exc)
            msg = catalog.get("sim.feed.retryFailed", {"reason": str(exc)})
            return Result.fail(ErrorCode.SYSTEM_ERROR, msg)

    return router


# Alias matching coordinator brief naming
FeedStreamMonitorRouter = create_feed_monitor_router
