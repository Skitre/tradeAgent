"""FastAPI application (`:8080`) and full runtime wiring for `wiib_sim`.

Wires:
- Core domain (`wiib_sim/{ledger,auth,spot,prediction,social,admin}`)
- Perpetual futures & cross-margin engine (`wiib_sim/futures`)
- Internal behavior analytics (`wiib_sim/behavior`)
- Realtime WebSocket gateway, Redis broadcast relay & feed stream monitor proxy (`wiib_sim/ws`)
- Direct-active scheduler & stream consumers (`wiib_sim/tasks.py`)
- `RequestLangMiddleware`, `InternalApiMiddleware`, and global HTTP 200 `Result` exception handlers.

Uvicorn entrypoint: `wiib_sim.app:app`.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from wiib_common.auth import InternalApiMiddleware
from wiib_common.config import Settings, get_settings
from wiib_common.db import Database
from wiib_common.exceptions import register_exception_handlers
from wiib_common.i18n import RequestLangMiddleware, get_message_catalog
from wiib_common.market.binance_rest import BinanceRestClient
from wiib_common.market.polymarket import PolymarketPriceClient
from wiib_common.market.symbols import to_decimal
from wiib_common.redis_client import RedisClient
from wiib_common.schemas import CryptoPositionDTO, SlTpItem, UserDTO
from wiib_sim.admin.registry import CoreServices, build_core_services, get_core_routers
from wiib_sim.behavior import BehaviorDataService, create_behavior_router
from wiib_sim.futures import (
    DEFAULT_BRACKET_REGISTRY,
    ClosedPositionCleanup,
    CrossAccount,
    CrossBandRegistry,
    CrossLiquidationService,
    CrossMarginService,
    FairLockRegistry,
    FundingRateService,
    FuturesConfig,
    FuturesLiquidationService,
    FuturesMarginService,
    FuturesPositionIndexService,
    FuturesPositionRow,
    FuturesPrices,
    FuturesQueryService,
    FuturesRepository,
    FuturesRiskService,
    FuturesSettlementService,
    FuturesTradingService,
    InternalOrderIdempotency,
    MatchPriceConsumer,
    TradeEventPublisher,
    TradeNotificationService,
    TraderSymbolService,
    TradeStreamConsumer,
    create_futures_router,
    create_internal_futures_router,
)
from wiib_sim.futures.models import TradeHit as FuturesTradeHit
from wiib_sim.futures.repository import _parse_sltp_list
from wiib_sim.spot.price_tick import PriceTick as SpotPriceTick
from wiib_sim.tasks import SimScheduler
from wiib_sim.ws import (
    DEFAULT_MAX_CONNECTIONS,
    FeedInternalClient,
    NotificationPushService,
    QuoteWsManager,
    SimMonitorTask,
    WsBroadcastRelay,
    create_feed_monitor_router,
    create_ws_router,
)

logger = logging.getLogger(__name__)


def _mapping_to_futures_position(row: Mapping[str, Any]) -> FuturesPositionRow:
    """Convert raw PG `futures_position` row mapping into a `FuturesPositionRow`."""
    if isinstance(row, FuturesPositionRow):
        return row
    raw_sl = row.get("stop_losses")
    raw_tp = row.get("take_profits")
    stop_losses: list[SlTpItem] | None = (
        raw_sl if (isinstance(raw_sl, list) and all(isinstance(x, SlTpItem) for x in raw_sl)) else _parse_sltp_list(raw_sl)
    )
    take_profits: list[SlTpItem] | None = (
        raw_tp if (isinstance(raw_tp, list) and all(isinstance(x, SlTpItem) for x in raw_tp)) else _parse_sltp_list(raw_tp)
    )
    return FuturesPositionRow(
        id=int(row["id"]),
        user_id=int(row["user_id"]),
        symbol=str(row["symbol"]),
        side=str(row["side"]),
        margin_mode=row.get("margin_mode"),
        leverage=int(row["leverage"]),
        quantity=to_decimal(row["quantity"]),
        entry_price=to_decimal(row["entry_price"]),
        margin=to_decimal(row["margin"]),
        funding_fee_total=to_decimal(row["funding_fee_total"]) if row.get("funding_fee_total") is not None else Decimal("0"),
        stop_losses=stop_losses,
        take_profits=take_profits,
        status=str(row.get("status") or "OPEN"),
        closed_price=to_decimal(row["closed_price"]) if row.get("closed_price") is not None else None,
        closed_pnl=to_decimal(row["closed_pnl"]) if row.get("closed_pnl") is not None else None,
        memo=row.get("memo"),
        created_at=row.get("created_at"),
        updated_at=row.get("updated_at"),
    )


class _SpotLimitHitsAdapter:
    """Bridges `CryptoOrderService.limit_hits` (spot `TradeHit.action`) into `TradeStreamConsumer` (`TradeHit.run`)."""

    def __init__(self, crypto_order_service: Any) -> None:
        self._spot_orders = crypto_order_service

    async def limit_hits(self, symbol: str, ticks: Sequence[Any]) -> list[FuturesTradeHit]:
        spot_ticks = [
            t
            if isinstance(t, SpotPriceTick)
            else SpotPriceTick(open=t.open, low=t.low, high=t.high, at=t.at)
            for t in ticks
        ]
        spot_hits = await self._spot_orders.limit_hits(symbol, spot_ticks)
        return [
            FuturesTradeHit(
                tick=h.tick,
                stop_loss=h.stop_loss,
                user_id=h.user_id,
                run=h.action,
            )
            for h in spot_hits
        ]


class _UserAccountHookAdapter:
    """Adapts `UserService` + `AccountResetService` to `UserAccountHookProtocol` for `/internal/futures/**`."""

    def __init__(self, core: CoreServices) -> None:
        self._core = core

    async def get_user_portfolio(self, user_id: int) -> UserDTO:
        return await self._core.user_service.get_user_portfolio(user_id)

    async def futures_equity(self, user_id: int, balance: Decimal, frozen_balance: Decimal) -> Decimal:
        return await self._core.user_service.futures_equity(user_id, balance, frozen_balance)

    async def ensure_quant_account(self, username: str, initial_balance: Decimal) -> tuple[int, Decimal]:
        row = await self._core.user_service.ensure_quant_account(username, initial_balance)
        return int(row["id"]), to_decimal(row["balance"])

    async def delete_quant_account(self, username: str) -> None:
        await self._core.account_reset_service.delete_quant_account(username)


class _BehaviorDepsAdapter:
    """Adapts `CoreServices` to `BehaviorDepsProtocol` for `/internal/behavior/{userId}/**`."""

    def __init__(self, core: CoreServices) -> None:
        self._core = core

    async def get_user_portfolio(self, user_id: int) -> UserDTO:
        return await self._core.user_service.get_user_portfolio(user_id)

    async def get_crypto_positions(self, user_id: int) -> list[CryptoPositionDTO]:
        return await self._core.crypto_position_service.get_user_positions(user_id)

    async def is_bstock_symbol(self, symbol: str) -> bool:
        return await self._core.bstock_service.is_bstock_symbol(symbol)


class SimRuntime:
    """Owns all wired services, consumers, scheduler, and direct-active lifecycle for `wiib_sim`."""

    def __init__(
        self,
        settings: Settings,
        *,
        redis: RedisClient | None = None,
        db: Database | None = None,
        connect_db: bool = True,
        start_background: bool = True,
        run_cold_start: bool = True,
        refresh_filters_on_startup: bool = True,
        binance_rest: BinanceRestClient | None = None,
        polymarket_client: PolymarketPriceClient | None = None,
        feed_client: FeedInternalClient | None = None,
        max_ws_connections: int = DEFAULT_MAX_CONNECTIONS,
    ) -> None:
        self.settings = settings
        self.messages = get_message_catalog()
        self.start_background = start_background
        self.run_cold_start = run_cold_start
        self.refresh_filters_on_startup = refresh_filters_on_startup

        self._owns_redis = redis is None
        self.redis = redis or RedisClient.from_settings(settings)

        self._owns_db = db is None and connect_db
        self.db: Database = db if db is not None else Database.from_settings(settings)
        self._connect_db = connect_db

        self._owns_binance_rest = binance_rest is None
        self.binance_rest = binance_rest or BinanceRestClient.from_settings(settings)

        self._owns_polymarket = polymarket_client is None
        self.polymarket_client = polymarket_client or PolymarketPriceClient()

        self._owns_feed_client = feed_client is None
        self.feed_client = feed_client or FeedInternalClient.from_settings(settings)

        # ---- WebSocket Gateway & Push Services ----
        self.ws_manager = QuoteWsManager(max_connections=max_ws_connections)
        self.notification_push = NotificationPushService(self.ws_manager, db=self.db)
        self.ws_relay = WsBroadcastRelay(self.redis, self.ws_manager)
        self.sim_monitor = SimMonitorTask(self.ws_manager)

        async def _push_unread(user_id: int) -> None:
            await self.notification_push.push_unread_from_db(user_id)

        # ---- Core Domain Services ----
        self.core = build_core_services(
            db=self.db,
            redis=self.redis,
            settings=settings,
            binance_rest=self.binance_rest,
            polymarket_client=self.polymarket_client,
            push_unread=_push_unread,
            messages=self.messages,
        )

        # ---- Perpetual Futures & Cross-Margin Services ----
        self.futures_repo = FuturesRepository(self.db)
        self.futures_config = FuturesConfig(
            open_maker_rate=self.core.trading_config.futures_open_commission_rate,
            close_maker_rate=self.core.trading_config.futures_close_commission_rate,
            taker_rate=self.core.trading_config.futures_taker_commission_rate,
            funding_rate_estimate=self.core.trading_config.futures.funding_rate,
            max_leverage=self.core.trading_config.futures.max_leverage,
            balance_tolerance=self.core.trading_config.futures.balance_tolerance,
        )
        self.lock_registry = FairLockRegistry()
        self.idempotency = InternalOrderIdempotency(self.redis)
        self.bracket_registry = DEFAULT_BRACKET_REGISTRY
        self.futures_prices = FuturesPrices(self.core.cache_service)
        self.position_index = FuturesPositionIndexService(
            self.futures_repo,
            self.core.cache_service,
            self.bracket_registry,
        )
        self.band_registry = CrossBandRegistry()
        self.cross_margin = CrossMarginService(
            self.futures_repo,
            self.core.ledger_repo,
            self.futures_prices,
            self.bracket_registry,
            self.position_index,
            self.redis,
            self.band_registry,
            bankruptcy_hook=self.core.bankruptcy_service,
        )
        self.cleanup = ClosedPositionCleanup(
            self.futures_repo,
            self.position_index,
            self.core.ledger_repo,
            self.core.limit_index,
        )
        self.trade_event_publisher = TradeEventPublisher(self.redis)
        self.trade_notifications = TradeNotificationService(
            self.trade_event_publisher,
            notification_hook=self.core.notification_service,
        )
        self.futures_risk = FuturesRiskService(
            self.futures_repo,
            self.core.ledger_repo,
            self.lock_registry,
            self.futures_prices,
            self.position_index,
            self.bracket_registry,
            self.cross_margin,
            self.core.book_pricer,
            self.core.trade_filters,
            self.cleanup,
            self.trade_notifications,
            config=self.futures_config,
            bankruptcy_hook=self.core.bankruptcy_service,
        )
        self.cross_liquidation = CrossLiquidationService(
            self.futures_repo,
            self.cross_margin,
            self.band_registry,
            self.lock_registry,
            self.futures_prices,
            self.core.book_pricer,
            self.core.trade_filters,
            self.core.limit_index,
            self.cleanup,
            self.trade_notifications,
            config=self.futures_config,
            bankruptcy_hook=self.core.bankruptcy_service,
            stop_loss_executor=self.futures_risk.batch_trigger_stop_loss,
        )
        self.trader_symbol_service = TraderSymbolService(self.redis, self.futures_repo)

        async def _all_futures_symbols() -> set[str]:
            return set(await self.trader_symbol_service.all_futures_symbols())

        self.futures_liquidation = FuturesLiquidationService(
            self.futures_repo,
            self.core.cache_service,
            self.futures_risk,
            self.position_index,
            self.cross_liquidation,
            self.futures_prices,
            all_symbols_fn=_all_futures_symbols,
        )
        self.futures_settlement = FuturesSettlementService(
            self.futures_repo,
            self.core.ledger_repo,
            self.lock_registry,
            self.bracket_registry,
            self.futures_prices,
            self.position_index,
            self.futures_risk,
            self.cross_margin,
            self.cross_liquidation,
            self.trade_event_publisher,
            self.core.limit_index,
            self.cleanup,
            config=self.futures_config,
        )
        self.funding_rate_service = FundingRateService(
            self.binance_rest,
            self.core.cache_service,
            self.futures_repo,
            self.futures_settlement,
        )
        self.futures_trading = FuturesTradingService(
            self.futures_repo,
            self.core.ledger_repo,
            self.lock_registry,
            self.core.cache_service,
            self.position_index,
            self.bracket_registry,
            self.cross_margin,
            self.core.trade_filters,
            self.futures_risk,
            self.core.book_pricer,
            self.futures_prices,
            self.core.limit_index,
            self.cleanup,
            config=self.futures_config,
            messages=self.messages,
        )
        self.futures_margin = FuturesMarginService(
            self.futures_repo,
            self.core.ledger_repo,
            self.lock_registry,
            self.position_index,
            self.bracket_registry,
            self.cross_margin,
            self.futures_prices,
            config=self.futures_config,
        )
        self.futures_query = FuturesQueryService(
            self.futures_repo,
            self.position_index,
            self.bracket_registry,
            self.cross_margin,
            self.futures_prices,
            config=self.futures_config,
        )
        self.trade_stream_consumer = TradeStreamConsumer(
            self.redis,
            self.core.cache_service,
            self.binance_rest,
            self.futures_settlement,
            self.futures_liquidation,
            self.trader_symbol_service,
            spot_limit_hits=_SpotLimitHitsAdapter(self.core.crypto_order_service),
        )
        self.match_price_consumer = MatchPriceConsumer(
            self.redis,
            self.futures_liquidation,
            self.cross_liquidation,
            self.binance_rest,
            trade_stream_consumer=self.trade_stream_consumer,
        )

        # ---- Late-Bind Cross-Domain Hooks into Core Services ----
        async def _assert_can_afford(conn: Any, user_id: int, cost: Decimal) -> None:
            await self.cross_margin.assert_can_afford(conn, user_id, cost)

        async def _cross_preview_provider(user_id: int, amount: Decimal) -> dict[str, Any]:
            account = await self.cross_margin.snapshot(user_id)
            max_transferable = account.max_outflow
            if max_transferable >= account.balance:
                return {"restricted": False, "allowed": True}
            equity_after = account.equity - amount
            after = CrossAccount(
                balance=account.balance - amount,
                unrealized_pnl=account.unrealized_pnl,
                used_margin=account.used_margin,
                pending_reserved=account.pending_reserved,
                maintenance_margin=account.maintenance_margin,
                positions=account.positions,
                ref_prices=account.ref_prices,
            )
            positions = [
                {
                    "positionId": pos.id,
                    "symbol": pos.symbol,
                    "side": pos.side,
                    "estLiqPrice": await self.cross_margin.estimate_liq_price(pos, after),
                }
                for pos in account.positions
            ]
            return {
                "restricted": True,
                "allowed": amount <= max_transferable,
                "maxTransferable": max_transferable,
                "equityAfter": equity_after,
                "maintenanceMargin": account.maintenance_margin,
                "positions": positions,
            }

        async def _unregister_futures_position(row: Mapping[str, Any]) -> None:
            pos = _mapping_to_futures_position(row)
            await self.position_index.unregister_all(pos)

        async def _register_futures_position(row: Mapping[str, Any]) -> None:
            pos = _mapping_to_futures_position(row)
            await self.position_index.register_position_index(pos)

        async def _refresh_cross_index(user_id: int) -> None:
            await self.cross_margin.refresh_user_index(user_id)

        self.core.wallet_service.assert_can_afford = _assert_can_afford
        self.core.wallet_service.cross_preview_provider = _cross_preview_provider
        self.core.crypto_order_service.assert_can_afford = _assert_can_afford
        self.core.bankruptcy_service.futures_position_unregister = _unregister_futures_position
        self.core.bankruptcy_service.cross_index_refresh = _refresh_cross_index
        self.core.account_reset_service.futures_index_unregister = _unregister_futures_position
        self.core.account_reset_service.futures_index_register = _register_futures_position
        self.core.account_reset_service.cross_index_refresh = _refresh_cross_index

        # ---- Internal Adapters & Behavior Service ----
        self.user_account_hook = _UserAccountHookAdapter(self.core)
        self.behavior_deps = _BehaviorDepsAdapter(self.core)
        self.behavior_service = BehaviorDataService(self.db, deps=self.behavior_deps)

        # ---- Scheduler ----
        self.scheduler = SimScheduler(
            tz_name=settings.tz,
            cross_liquidation=self.cross_liquidation,
            futures_liquidation=self.futures_liquidation,
            trade_stream_consumer=self.trade_stream_consumer,
            futures_settlement=self.futures_settlement,
            trader_symbol_service=self.trader_symbol_service,
            funding_rate_service=self.funding_rate_service,
            prediction_service=self.core.prediction_service,
            crypto_order_service=self.core.crypto_order_service,
            position_index=self.position_index,
            snapshot_service=self.core.snapshot_service,
            trade_filters=self.core.trade_filters,
            bankruptcy_service=self.core.bankruptcy_service,
            margin_service=self.core.margin_service,
            ws_relay=self.ws_relay,
            sim_monitor=self.sim_monitor,
            prediction_consumer=self.core.prediction_consumer,
            match_price_consumer=self.match_price_consumer,
        )
        self._started: bool = False

    async def startup(self) -> None:
        if self._owns_db:
            await self.db.connect()
        if self.run_cold_start:
            await self._startup_bootstrap()
            await self._rebuild_redis_indexes()
        if self.start_background:
            await self.scheduler.start()
        self._started = True

    async def shutdown(self) -> None:
        await self.scheduler.shutdown()
        if self._owns_feed_client:
            await self.feed_client.close()
        if self._owns_polymarket:
            await self.polymarket_client.close()
        if self._owns_binance_rest:
            await self.binance_rest.close()
        if self._owns_db:
            await self.db.close()
        if self._owns_redis:
            await self.redis.close()
        self._started = False

    async def _startup_bootstrap(self) -> None:
        """Unconditionally reserve default user id=1 ('admin', 'local-admin') and refresh trade filters."""
        if self._connect_db:
            try:
                await self.core.user_service.ensure_admin_user()
            except Exception as exc:
                logger.warning("[SimStartup] ensure_admin_user failed: %s", exc)

        if self.refresh_filters_on_startup:
            try:
                await self.core.trade_filters.refresh_from_binance()
            except Exception as exc:
                logger.warning("[SimStartup] Binance trade filter refresh failed (using defaults): %s", exc)

    async def _rebuild_redis_indexes(self) -> None:
        """Rebuild Redis trigger/cross/trader indexes directly on cold start."""
        if not self._connect_db:
            return

        for label, fn in (
            ("spot_limit_zsets", self.core.crypto_order_service.rebuild_limit_order_zsets),
            ("futures_limit_index", self.futures_settlement.reconcile_limit_order_index),
            ("futures_position_index", self.position_index.reconcile_position_index),
            ("cross_margin_index", self.cross_margin.rebuild_on_cold_start),
            ("trader_symbols", self.trader_symbol_service.refresh),
        ):
            try:
                await fn()
            except Exception as exc:
                logger.warning("[SimStartup] Cold-start rebuild %s failed: %s", label, exc)


def create_app(
    settings: Settings | None = None,
    *,
    redis: RedisClient | None = None,
    db: Database | None = None,
    connect_db: bool = True,
    start_background: bool = True,
    run_cold_start: bool = True,
    refresh_filters_on_startup: bool = True,
    binance_rest: BinanceRestClient | None = None,
    polymarket_client: PolymarketPriceClient | None = None,
    feed_client: FeedInternalClient | None = None,
    max_ws_connections: int = DEFAULT_MAX_CONNECTIONS,
) -> FastAPI:
    """Build and wire the complete `wiib_sim` FastAPI application."""
    cfg = settings or get_settings()
    runtime = SimRuntime(
        cfg,
        redis=redis,
        db=db,
        connect_db=connect_db,
        start_background=start_background,
        run_cold_start=run_cold_start,
        refresh_filters_on_startup=refresh_filters_on_startup,
        binance_rest=binance_rest,
        polymarket_client=polymarket_client,
        feed_client=feed_client,
        max_ws_connections=max_ws_connections,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        fastapi_app.state.runtime = runtime
        await runtime.startup()
        try:
            yield
        finally:
            await runtime.shutdown()

    fastapi_app = FastAPI(title="wiib-sim", version="0.1.0", lifespan=lifespan)
    fastapi_app.state.runtime = runtime
    fastapi_app.state.settings = cfg
    fastapi_app.state.feed_client = runtime.feed_client
    fastapi_app.state.core = runtime.core
    fastapi_app.state.scheduler = runtime.scheduler

    register_exception_handlers(fastapi_app, runtime.messages)

    # ---- Core Routers (Auth, Internal User, Spot/bStock, Prediction, Social, Admin) ----
    for router in get_core_routers(runtime.core):
        fastapi_app.include_router(router)

    # ---- Perpetual Futures & Internal Futures Routers ----
    fastapi_app.include_router(
        create_futures_router(
            trading_service=runtime.futures_trading,
            margin_service=runtime.futures_margin,
            query_service=runtime.futures_query,
            risk_service=runtime.futures_risk,
            cross_margin=runtime.cross_margin,
            funding_service=runtime.funding_rate_service,
            bracket_registry=runtime.bracket_registry,
            filter_registry=runtime.core.trade_filters,
            kline_cache=runtime.core.kline_cache,
            position_history_service=runtime.core.position_history_service,
        )
    )
    fastapi_app.include_router(
        create_internal_futures_router(
            repo=runtime.futures_repo,
            trading_service=runtime.futures_trading,
            margin_service=runtime.futures_margin,
            query_service=runtime.futures_query,
            risk_service=runtime.futures_risk,
            cross_margin=runtime.cross_margin,
            idempotency=runtime.idempotency,
            trader_symbol_service=runtime.trader_symbol_service,
            bracket_registry=runtime.bracket_registry,
            cache=runtime.core.cache_service,
            user_account_hook=runtime.user_account_hook,
            ledger_query=runtime.core.ledger_repo,
            position_history_service=runtime.core.position_history_service,
        )
    )

    # ---- Internal Behavior Router ----
    fastapi_app.include_router(create_behavior_router(runtime.behavior_service))

    # ---- Realtime WS Gateway & Admin Feed Monitor Proxy ----
    fastapi_app.include_router(create_ws_router(runtime.ws_manager))
    fastapi_app.include_router(
        create_feed_monitor_router(
            runtime.feed_client,
            settings=cfg,
            messages=runtime.messages,
        )
    )

    @fastapi_app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "sim",
            "ready": True,
            "wsConnections": runtime.ws_manager.connection_count,
            "scheduledJobs": len(runtime.scheduler.scheduled_job_ids()),
        }

    # Middleware order (added inner-to-outer):
    # RequestLangMiddleware -> InternalApiMiddleware -> CORSMiddleware
    fastapi_app.add_middleware(RequestLangMiddleware)
    fastapi_app.add_middleware(InternalApiMiddleware, internal_api_token=cfg.internal_api_token)
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    return fastapi_app


app = create_app()
