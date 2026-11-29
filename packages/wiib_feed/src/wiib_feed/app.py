"""FastAPI application (`:8081`) and runtime wiring for `wiib_feed`.

Exposes internal-only endpoints authenticated via `X-Internal-Token`:
- `GET /internal/streams` -> raw JSON `StreamHealthSnapshot`
- `POST /internal/streams/{name}/retry` -> raw JSON `{"ok": bool, "name": str}`
- `GET /health` -> readiness summary
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI

from wiib_common.auth import InternalApiMiddleware
from wiib_common.config import Settings, get_settings
from wiib_common.db import Database
from wiib_common.exceptions import register_exception_handlers
from wiib_common.market import DepthStreamCache, KlineHistoryStore, PolymarketPriceClient
from wiib_common.redis_client import CacheService, MarketBroadcaster, RedisClient
from wiib_feed.binance_streams import (
    BinanceWsClient,
    ForceOrderWriter,
    KlineStreamCache,
    StreamHandler,
    build_default_handlers,
)
from wiib_feed.health import ProcessMonitorPublisher, StreamHealthPublisher, WsConnectionRegistry
from wiib_feed.order_book import OrderBooks
from wiib_feed.polymarket_client import PolymarketWsClient

logger = logging.getLogger(__name__)


class FeedRuntime:
    """Holds all wired runtime components and manages direct-active lifecycle for `wiib_feed`."""

    def __init__(
        self,
        settings: Settings,
        *,
        redis: RedisClient | None = None,
        db: Database | None = None,
        connect_db: bool = True,
        auto_connect_feeds: bool = True,
        ws_factory: Callable[..., Any] | None = None,
        price_client: PolymarketPriceClient | None = None,
        handlers: list[StreamHandler] | None = None,
    ) -> None:
        self.settings = settings
        self._owns_redis = redis is None
        self.redis = redis or RedisClient.from_settings(settings)

        self._connect_db = connect_db
        self._owns_db = db is None and connect_db
        self.db: Database | None = db if db is not None else (Database.from_settings(settings) if connect_db else None)

        self.auto_connect_feeds = auto_connect_feeds
        self.cache_service = CacheService(self.redis)
        self.broadcaster = MarketBroadcaster(self.redis)
        self.depth_cache = DepthStreamCache(self.redis)
        self.kline_store = KlineHistoryStore(self.db) if self.db is not None else None
        self.kline_stream_cache = KlineStreamCache(self.kline_store, self.redis)
        self.force_order_writer = ForceOrderWriter(self.db, tz_name=settings.tz)
        self.order_books = OrderBooks(self.broadcaster)
        self.registry = WsConnectionRegistry()
        self.health_publisher = StreamHealthPublisher(self.registry, self.broadcaster)
        self.monitor_publisher = ProcessMonitorPublisher(self.broadcaster, service_code="feed")

        self._owns_price_client = price_client is None
        self.price_client = price_client or PolymarketPriceClient()

        resolved_handlers = (
            handlers
            if handlers is not None
            else build_default_handlers(
                settings,
                redis=self.redis,
                cache_service=self.cache_service,
                broadcaster=self.broadcaster,
                depth_cache=self.depth_cache,
                order_books=self.order_books,
                kline_stream_cache=self.kline_stream_cache,
                force_order_writer=self.force_order_writer,
            )
        )
        self.binance_client = BinanceWsClient(
            resolved_handlers,
            self.registry,
            self.health_publisher,
            ws_factory=ws_factory,
        )
        self.polymarket_client = PolymarketWsClient(
            self.broadcaster,
            self.cache_service,
            self.redis,
            self.price_client,
            ws_factory=ws_factory,
        )
        self._started: bool = False

    async def startup(self) -> None:
        if self._owns_db and self.db is not None:
            await self.db.connect()
        self.health_publisher.start()
        if self.auto_connect_feeds:
            await self.binance_client.open()
            await self.polymarket_client.open()
            self.order_books.start()
            self.monitor_publisher.start()
        self._started = True

    async def shutdown(self) -> None:
        await self.monitor_publisher.stop()
        await self.order_books.stop()
        await self.binance_client.close()
        await self.polymarket_client.close()
        await self.health_publisher.stop()
        await self.kline_stream_cache.drain()
        if self._owns_price_client:
            await self.price_client.close()
        if self._owns_db and self.db is not None:
            await self.db.close()
        if self._owns_redis:
            await self.redis.close()
        self._started = False


def create_streams_router(registry: WsConnectionRegistry) -> APIRouter:
    """Create `/internal/streams` raw-JSON router matching upstream `FeedStreamController.java`."""
    router = APIRouter(prefix="/internal/streams", tags=["internal-streams"])

    @router.get("")
    async def list_streams() -> dict[str, Any]:
        return registry.snapshot().to_camel_dict()

    @router.post("/{name}/retry")
    async def retry_stream(name: str) -> dict[str, Any]:
        return {"ok": registry.retry(name), "name": name}

    return router


def create_app(
    settings: Settings | None = None,
    *,
    redis: RedisClient | None = None,
    db: Database | None = None,
    connect_db: bool = True,
    auto_connect_feeds: bool = True,
    ws_factory: Callable[..., Any] | None = None,
    price_client: PolymarketPriceClient | None = None,
    handlers: list[StreamHandler] | None = None,
) -> FastAPI:
    """Build configured `wiib_feed` FastAPI application."""
    cfg = settings or get_settings()
    runtime = FeedRuntime(
        cfg,
        redis=redis,
        db=db,
        connect_db=connect_db,
        auto_connect_feeds=auto_connect_feeds,
        ws_factory=ws_factory,
        price_client=price_client,
        handlers=handlers,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        fastapi_app.state.runtime = runtime
        await runtime.startup()
        try:
            yield
        finally:
            await runtime.shutdown()

    fastapi_app = FastAPI(title="wiib-feed", version="0.1.0", lifespan=lifespan)
    fastapi_app.state.runtime = runtime
    register_exception_handlers(fastapi_app)

    fastapi_app.include_router(create_streams_router(runtime.registry))

    @fastapi_app.get("/health")
    async def health() -> dict[str, Any]:
        binance_ready = runtime.binance_client.ready()
        polymarket_ready = runtime.polymarket_client.ready()
        return {
            "status": "ok",
            "service": "feed",
            "ready": binance_ready and polymarket_ready,
            "binanceReady": binance_ready,
            "polymarketReady": polymarket_ready,
        }

    fastapi_app.add_middleware(InternalApiMiddleware, internal_api_token=cfg.internal_api_token)

    return fastapi_app


app = create_app()
