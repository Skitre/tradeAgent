"""Core service container and router factory (`CoreServices`, `build_core_services`, `get_core_routers`)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from fastapi import APIRouter

from wiib_common.config import Settings
from wiib_common.db import Database
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.market.binance_rest import BinanceRestClient
from wiib_common.market.depth_cache import DepthStreamCache
from wiib_common.market.polymarket import PolymarketPriceClient
from wiib_common.redis_client import CacheService, MarketBroadcaster, RedisClient, RedisLockUtil
from wiib_sim.admin.routes import create_admin_routers
from wiib_sim.auth.routes import create_auth_router, create_internal_user_router
from wiib_sim.auth.service import AuthService
from wiib_sim.ledger.atomic_repo import AtomicLedgerRepo
from wiib_sim.ledger.bankruptcy_service import BankruptcyService
from wiib_sim.ledger.margin_service import MarginAccountService
from wiib_sim.ledger.trading_config import TradingConfig
from wiib_sim.prediction.consumer import PredictionRoundConsumer
from wiib_sim.prediction.routes import create_prediction_router
from wiib_sim.prediction.service import PredictionService
from wiib_sim.social.notification_service import NotificationService
from wiib_sim.social.position_history_service import PositionHistoryService
from wiib_sim.social.public_trade_service import PublicTradeService
from wiib_sim.social.reset_service import AccountResetService
from wiib_sim.social.routes import create_social_routers
from wiib_sim.social.snapshot_service import AssetSnapshotService
from wiib_sim.social.valuation import AssetValuationService, UserService
from wiib_sim.social.wallet_service import WalletService
from wiib_sim.spot.book_pricer import BookFillPricer
from wiib_sim.spot.bstock_service import BStockService
from wiib_sim.spot.kline_cache import KlineCacheService, KlineOrigin
from wiib_sim.spot.limit_index import LimitOrderIndex
from wiib_sim.spot.order_service import CryptoOrderService
from wiib_sim.spot.position_service import CryptoPositionService
from wiib_sim.spot.routes import create_spot_routers
from wiib_sim.spot.trade_filters import TradeFilterRegistry


@dataclass
class CoreServices:
    """All core domain services produced by `wiib_sim/{ledger,auth,spot,prediction,social,admin}`."""

    trading_config: TradingConfig
    ledger_repo: AtomicLedgerRepo
    margin_service: MarginAccountService
    bankruptcy_service: BankruptcyService

    cache_service: CacheService
    depth_cache: DepthStreamCache
    broadcaster: MarketBroadcaster
    redis_lock: RedisLockUtil

    book_pricer: BookFillPricer
    trade_filters: TradeFilterRegistry
    limit_index: LimitOrderIndex
    kline_origin: KlineOrigin
    kline_cache: KlineCacheService
    bstock_service: BStockService
    crypto_position_service: CryptoPositionService
    crypto_order_service: CryptoOrderService

    prediction_service: PredictionService
    prediction_consumer: PredictionRoundConsumer

    valuation_service: AssetValuationService
    user_service: UserService
    snapshot_service: AssetSnapshotService
    public_trade_service: PublicTradeService
    position_history_service: PositionHistoryService
    notification_service: NotificationService
    wallet_service: WalletService
    account_reset_service: AccountResetService

    auth_service: AuthService


def build_core_services(
    *,
    db: Database,
    redis: RedisClient,
    settings: Settings,
    binance_rest: BinanceRestClient | None = None,
    polymarket_client: PolymarketPriceClient | None = None,
    assert_can_afford: Callable[[Any, int, Decimal], Awaitable[None]] | None = None,
    cross_preview_provider: Callable[[int, Decimal], Awaitable[dict[str, Any]]] | None = None,
    futures_position_unregister: Callable[[Mapping[str, Any]], Awaitable[None]] | None = None,
    futures_position_register: Callable[[Mapping[str, Any]], Awaitable[None]] | None = None,
    push_unread: Callable[[int], Awaitable[None]] | None = None,
    messages: MessageCatalog | None = None,
) -> CoreServices:
    """Assemble and wire all core services; futures hooks can also be attached post-construction."""
    catalog = messages or get_message_catalog()
    trading_config = TradingConfig.from_settings(settings)
    cache_service = CacheService(redis)
    depth_cache = DepthStreamCache(redis)
    broadcaster = MarketBroadcaster(redis)
    redis_lock = RedisLockUtil(redis)

    rest_client = binance_rest or BinanceRestClient.from_settings(settings)
    pm_client = polymarket_client or PolymarketPriceClient()

    ledger_repo = AtomicLedgerRepo(db)
    margin_service = MarginAccountService(db, ledger_repo, trading_config)

    book_pricer = BookFillPricer(depth_cache, redis)
    trade_filters = TradeFilterRegistry(rest_client)
    limit_index = LimitOrderIndex(cache_service)
    bstock_service = BStockService(db, cache_service, rest_client)
    kline_origin = KlineOrigin(rest_client)
    kline_cache = KlineCacheService(kline_origin, redis, trade_filters, bstock_service)
    crypto_position_service = CryptoPositionService(db, cache_service)
    crypto_order_service = CryptoOrderService(
        db=db,
        ledger_repo=ledger_repo,
        position_service=crypto_position_service,
        margin_service=margin_service,
        trading_config=trading_config,
        trade_filters=trade_filters,
        book_pricer=book_pricer,
        limit_index=limit_index,
        bstock_service=bstock_service,
        cache_service=cache_service,
        depth_cache=depth_cache,
        redis_lock=redis_lock,
        assert_can_afford=assert_can_afford,
    )

    prediction_service = PredictionService(
        db=db,
        ledger_repo=ledger_repo,
        cache_service=cache_service,
        redis_lock=redis_lock,
        broadcaster=broadcaster,
        price_client=pm_client,
    )
    prediction_consumer = PredictionRoundConsumer(redis, prediction_service)

    valuation_service = AssetValuationService(db, cache_service)
    user_service = UserService(
        db=db,
        ledger_repo=ledger_repo,
        position_service=crypto_position_service,
        valuation_service=valuation_service,
        trading_config=trading_config,
        messages=catalog,
    )
    bankruptcy_service = BankruptcyService(
        db=db,
        ledger_repo=ledger_repo,
        trading_config=trading_config,
        crypto_position_service=crypto_position_service,
        asset_valuation_service=valuation_service,
        limit_index=limit_index,
        futures_position_unregister=futures_position_unregister,
    )
    snapshot_service = AssetSnapshotService(
        db=db,
        position_service=crypto_position_service,
        valuation_service=valuation_service,
        trading_config=trading_config,
    )
    public_trade_service = PublicTradeService(db)
    position_history_service = PositionHistoryService(db)
    notification_service = NotificationService(db, push_unread=push_unread)
    wallet_service = WalletService(
        db=db,
        ledger_repo=ledger_repo,
        assert_can_afford=assert_can_afford,
        cross_preview_provider=cross_preview_provider,
    )
    account_reset_service = AccountResetService(
        db=db,
        ledger_repo=ledger_repo,
        limit_index=limit_index,
        trading_config=trading_config,
        futures_index_unregister=futures_position_unregister,
        futures_index_register=futures_position_register,
        messages=catalog,
    )

    auth_service = AuthService(user_service)

    return CoreServices(
        trading_config=trading_config,
        ledger_repo=ledger_repo,
        margin_service=margin_service,
        bankruptcy_service=bankruptcy_service,
        cache_service=cache_service,
        depth_cache=depth_cache,
        broadcaster=broadcaster,
        redis_lock=redis_lock,
        book_pricer=book_pricer,
        trade_filters=trade_filters,
        limit_index=limit_index,
        kline_origin=kline_origin,
        kline_cache=kline_cache,
        bstock_service=bstock_service,
        crypto_position_service=crypto_position_service,
        crypto_order_service=crypto_order_service,
        prediction_service=prediction_service,
        prediction_consumer=prediction_consumer,
        valuation_service=valuation_service,
        user_service=user_service,
        snapshot_service=snapshot_service,
        public_trade_service=public_trade_service,
        position_history_service=position_history_service,
        notification_service=notification_service,
        wallet_service=wallet_service,
        account_reset_service=account_reset_service,
        auth_service=auth_service,
    )


def get_core_routers(services: CoreServices) -> list[APIRouter]:
    """Return all FastAPI routers for Auth, Internal User, Spot/bStock, Prediction, Social, and Admin."""
    routers: list[APIRouter] = [
        create_auth_router(services.auth_service),
        create_internal_user_router(services.auth_service),
    ]
    routers.extend(
        create_spot_routers(
            cache_service=services.cache_service,
            kline_cache=services.kline_cache,
            bstock_service=services.bstock_service,
            order_service=services.crypto_order_service,
            position_service=services.crypto_position_service,
        )
    )
    routers.append(create_prediction_router(services.prediction_service))
    routers.extend(
        create_social_routers(
            user_service=services.user_service,
            snapshot_service=services.snapshot_service,
            reset_service=services.account_reset_service,
            wallet_service=services.wallet_service,
            ledger_repo=services.ledger_repo,
            public_trade_service=services.public_trade_service,
            notification_service=services.notification_service,
        )
    )
    routers.extend(
        create_admin_routers(
            trading_config=services.trading_config,
            bankruptcy_service=services.bankruptcy_service,
            margin_service=services.margin_service,
            snapshot_service=services.snapshot_service,
        )
    )
    return routers
