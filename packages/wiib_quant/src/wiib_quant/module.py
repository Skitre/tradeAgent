"""Unified `wiib_quant` integration facade wiring clients, indicators, calendar, whales, strategies, backtesting, research, and all 23 quant FastAPI endpoints."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from fastapi import APIRouter

from wiib_common.config import Settings
from wiib_common.db import Database
from wiib_common.enums import KlineInterval
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.market import (
    BinanceRestClient,
    DepthStreamCache,
    KlineHistoryStore,
    OrderFlowAggregator,
)
from wiib_common.redis_client import RedisClient
from wiib_common.runtime import PacedJobGuard
from wiib_quant.backtest.engine import BacktestOrchestrator
from wiib_quant.backtest.tasks import BacktestTaskService
from wiib_quant.calendar.econ_calendar import (
    EconCalendarCollector,
    EconCalendarRepository,
    TradingViewCalendarClient,
)
from wiib_quant.clients.binance_testnet import BinanceFuturesTestnetClient
from wiib_quant.clients.feeds import (
    BlockBeatsClient,
    CrossAssetService,
    DefiLlamaClient,
    DeribitClient,
    FundFlowService,
    HyperliquidClient,
    NewsCache,
    NewsEventRepository,
    NewsFlashLocalizer,
    TftcClient,
    YahooFinanceClient,
)
from wiib_quant.clients.sim_client import SimTradeClient
from wiib_quant.indicators.calculator import CryptoIndicatorCalculator
from wiib_quant.indicators.market_data import (
    ForceOrderStore,
    KlineClosedEvent,
    KlineFetcher,
    KlineHistoryWarmup,
    KlineStreamConsumer,
    MarketDataService,
)
from wiib_quant.indicators.structure import KlineStructureCalculator
from wiib_quant.research.eval import ResearchEvalService
from wiib_quant.research.forecast import IndicatorAdapter
from wiib_quant.routes import QuantServices, get_quant_routers
from wiib_quant.strategy.core import (
    LiquidationCascadeLeg,
    StrategyRuntime,
    StrategySignalRecorder,
    TradingStrategySpi,
)
from wiib_quant.strategy.execution import (
    ExecutionPriceConsumer,
    SimExecutionService,
    StrategyAccountRegistry,
    StrategyAccountService,
    StrategyExecutionPort,
    TestnetExecutionService,
    TestnetMonitorService,
    default_live_strategies,
)
from wiib_quant.whale.whale import (
    WhaleAddressRepository,
    WhaleConfig,
    WhalePoolTask,
    WhalePositionRepository,
    WhalePositionTask,
    WhaleQueryService,
    WhaleSnapshotRepository,
    create_whale_router,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class QuantModuleConfig:
    """Runtime feature flags & sizing knobs for `QuantModule.create(...)`."""

    strategy_runtime_enabled: bool = False
    strategy_enabled_ids: str = "FIBO,SQZMOM,TURTLE"
    sim_execution_enabled: bool = False
    sim_execution_symbols_csv: str = "BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,XRPUSDT,BNBUSDT"
    sim_execution_leverage: int = 20
    testnet_execution_enabled: bool = False
    testnet_execution_symbols_csv: str = "ETHUSDT"
    testnet_fixed_margin_usdt: float = 50.0
    testnet_leverage: int = 20
    order_timeout_bars: int = 12
    initial_strategy_balance: Decimal = Decimal("10000")
    liquidation_window_minutes: int = LiquidationCascadeLeg.DEFAULT_WINDOW_MINUTES
    liquidation_threshold: Decimal = LiquidationCascadeLeg.DEFAULT_THRESHOLD_USDT
    decision_interval: KlineInterval = KlineInterval.M5
    econ_calendar_enabled: bool = True
    whale_config: WhaleConfig = field(default_factory=WhaleConfig)
    research_write_artifacts: bool = True


@dataclass
class QuantModule:
    """Unified `wiib_quant` service graph connecting quant-data and quant-strategy components."""

    # Shared infrastructure
    settings: Settings
    db: Database
    redis: RedisClient
    messages: MessageCatalog
    config: QuantModuleConfig
    binance_rest: BinanceRestClient
    kline_history_store: KlineHistoryStore
    depth_cache: DepthStreamCache
    order_flow: OrderFlowAggregator
    paced_guard: PacedJobGuard

    # External & internal clients
    sim_client: SimTradeClient
    testnet_client: BinanceFuturesTestnetClient
    blockbeats_client: BlockBeatsClient
    news_cache: NewsCache
    news_repo: NewsEventRepository
    news_localizer: NewsFlashLocalizer
    defi_llama_client: DefiLlamaClient
    tftc_client: TftcClient
    fund_flow_service: FundFlowService
    yahoo_client: YahooFinanceClient
    cross_asset_service: CrossAssetService
    deribit_client: DeribitClient
    hyperliquid_client: HyperliquidClient

    # Indicators & market data
    indicator_calculator: CryptoIndicatorCalculator
    structure_calculator: KlineStructureCalculator
    force_order_store: ForceOrderStore
    kline_fetcher: KlineFetcher
    market_data_service: MarketDataService
    kline_stream_consumer: KlineStreamConsumer
    kline_history_warmup: KlineHistoryWarmup

    # Economic calendar
    econ_calendar_client: TradingViewCalendarClient
    econ_calendar_repo: EconCalendarRepository
    econ_calendar_collector: EconCalendarCollector

    # Hyperliquid whales
    whale_config: WhaleConfig
    whale_address_repo: WhaleAddressRepository
    whale_snapshot_repo: WhaleSnapshotRepository
    whale_position_repo: WhalePositionRepository
    whale_pool_task: WhalePoolTask
    whale_position_task: WhalePositionTask
    whale_query_service: WhaleQueryService

    # Live strategies & execution
    strategies: list[TradingStrategySpi]
    strategy_account_registry: StrategyAccountRegistry
    sim_execution_service: SimExecutionService
    testnet_execution_service: TestnetExecutionService
    execution_port: StrategyExecutionPort
    execution_price_consumer: ExecutionPriceConsumer
    signal_recorder: StrategySignalRecorder
    strategy_runtime: StrategyRuntime
    strategy_account_service: StrategyAccountService
    testnet_monitor_service: TestnetMonitorService

    # Backtesting & research
    backtest_orchestrator: BacktestOrchestrator
    backtest_task_service: BacktestTaskService
    research_eval_service: ResearchEvalService

    # Non-whale router service bundle
    quant_services: QuantServices

    # Owned async closeables cleaned up on stop()
    _owned_closeables: list[Any] = field(default_factory=list, repr=False)

    @classmethod
    def create(
        cls,
        settings: Settings,
        db: Database,
        redis: RedisClient,
        *,
        config: QuantModuleConfig | None = None,
        messages: MessageCatalog | None = None,
        binance_rest: BinanceRestClient | None = None,
        kline_history_store: KlineHistoryStore | None = None,
        depth_cache: DepthStreamCache | None = None,
        order_flow: OrderFlowAggregator | None = None,
        paced_guard: PacedJobGuard | None = None,
        sim_client: SimTradeClient | None = None,
        testnet_client: BinanceFuturesTestnetClient | None = None,
        blockbeats_client: BlockBeatsClient | None = None,
        defi_llama_client: DefiLlamaClient | None = None,
        tftc_client: TftcClient | None = None,
        yahoo_client: YahooFinanceClient | None = None,
        deribit_client: DeribitClient | None = None,
        hyperliquid_client: HyperliquidClient | None = None,
        econ_calendar_client: TradingViewCalendarClient | None = None,
        strategies: Sequence[TradingStrategySpi] | None = None,
    ) -> QuantModule:
        """Construct and wire the full `wiib_quant` module graph."""
        cfg = config or QuantModuleConfig()
        catalog = messages or get_message_catalog()
        owned: list[Any] = []

        # 1. Shared infrastructure
        if binance_rest is None:
            binance_rest = BinanceRestClient.from_settings(settings)
            owned.append(binance_rest)
        kline_store = kline_history_store or KlineHistoryStore(db, binance_rest)
        depth = depth_cache or DepthStreamCache(redis)
        flow = order_flow or OrderFlowAggregator(redis)
        guard = paced_guard or PacedJobGuard(redis)

        # 2. Clients & external feeds
        if sim_client is None:
            sim_client = SimTradeClient.from_settings(settings)
            owned.append(sim_client)
        if testnet_client is None:
            testnet_client = BinanceFuturesTestnetClient.from_settings(settings)
            owned.append(testnet_client)
        if blockbeats_client is None:
            blockbeats_client = BlockBeatsClient.from_settings(settings)
            owned.append(blockbeats_client)
        news_cache = NewsCache(blockbeats_client)
        news_repo = NewsEventRepository(db)
        news_localizer = NewsFlashLocalizer(news_repo)

        if defi_llama_client is None:
            defi_llama_client = DefiLlamaClient()
            owned.append(defi_llama_client)
        if tftc_client is None:
            tftc_client = TftcClient()
            owned.append(tftc_client)
        fund_flow_service = FundFlowService(tftc_client, defi_llama_client)

        if yahoo_client is None:
            yahoo_client = YahooFinanceClient()
            owned.append(yahoo_client)
        cross_asset_service = CrossAssetService(yahoo_client)

        if deribit_client is None:
            deribit_client = DeribitClient()
            owned.append(deribit_client)

        whale_cfg = cfg.whale_config
        if hyperliquid_client is None:
            hyperliquid_client = HyperliquidClient(
                pool_weight_per_minute=whale_cfg.pool_weight_per_minute,
                poll_weight_per_minute=whale_cfg.poll_weight_per_minute,
                max_in_flight=whale_cfg.max_in_flight,
                leaderboard_url=whale_cfg.leaderboard_url,
            )
            owned.append(hyperliquid_client)

        # 3. Indicators, structure & market data
        indicator_calculator = CryptoIndicatorCalculator()
        IndicatorAdapter.set_calculator(indicator_calculator)
        structure_calculator = KlineStructureCalculator()
        force_order_store = ForceOrderStore(db)
        kline_fetcher = KlineFetcher(binance_rest)
        market_data_service = MarketDataService(
            binance_rest,
            force_order_store=force_order_store,
            depth_cache=depth,
            deribit_client=deribit_client,
            order_flow=flow,
            decision_interval=cfg.decision_interval,
        )
        kline_history_warmup = KlineHistoryWarmup(kline_store)

        # 4. Economic calendar
        if econ_calendar_client is None:
            econ_calendar_client = TradingViewCalendarClient()
            owned.append(econ_calendar_client)
        econ_calendar_repo = EconCalendarRepository(db)
        econ_calendar_collector = EconCalendarCollector(
            econ_calendar_repo,
            econ_calendar_client,
            paced_guard=guard,
            enabled=cfg.econ_calendar_enabled,
        )

        # 5. Hyperliquid whales
        whale_address_repo = WhaleAddressRepository(db)
        whale_snapshot_repo = WhaleSnapshotRepository(db)
        whale_position_repo = WhalePositionRepository(db)
        whale_pool_task = WhalePoolTask(hyperliquid_client, whale_address_repo, whale_cfg)
        whale_position_task = WhalePositionTask(
            hyperliquid_client,
            whale_address_repo,
            whale_snapshot_repo,
            whale_position_repo,
            whale_cfg,
        )
        whale_query_service = WhaleQueryService(whale_snapshot_repo, whale_cfg)

        # 6. Strategies & execution
        live_strategies = list(strategies) if strategies is not None else default_live_strategies()
        account_registry = StrategyAccountRegistry(
            sim_client,
            live_strategies,
            initial_balance=cfg.initial_strategy_balance,
        )
        sim_execution = SimExecutionService(
            sim_client,
            account_registry,
            enabled=cfg.sim_execution_enabled,
            symbols_csv=cfg.sim_execution_symbols_csv,
            leverage=cfg.sim_execution_leverage,
            order_timeout_bars=cfg.order_timeout_bars,
        )
        testnet_execution = TestnetExecutionService(
            testnet_client,
            enabled=cfg.testnet_execution_enabled,
            symbols_csv=cfg.testnet_execution_symbols_csv,
            fixed_margin_usdt=cfg.testnet_fixed_margin_usdt,
            leverage=cfg.testnet_leverage,
            order_timeout_bars=cfg.order_timeout_bars,
        )
        exec_target = (settings.wiib_execution_target or "sim").strip().lower()
        execution_port: StrategyExecutionPort = (
            testnet_execution if exec_target == "testnet" else sim_execution
        )
        execution_price_consumer = ExecutionPriceConsumer(execution_port, redis)

        signal_recorder = StrategySignalRecorder(db)
        strategy_runtime = StrategyRuntime(
            strategies=live_strategies,
            kline_history_store=kline_store,
            recorder=signal_recorder,
            force_order_service=force_order_store,
            execution_service=execution_port,
            enabled=cfg.strategy_runtime_enabled,
            enabled_ids=cfg.strategy_enabled_ids,
            liquidation_window_minutes=cfg.liquidation_window_minutes,
            liquidation_threshold=cfg.liquidation_threshold,
        )

        # Wire Redis `stream:kline:closed` events into StrategyRuntime
        async def _dispatch_kline_closed(event: KlineClosedEvent) -> None:
            await strategy_runtime.on_kline_closed(event.symbol, event.interval, event.bar)

        kline_stream_consumer = KlineStreamConsumer(redis, listeners=(_dispatch_kline_closed,))

        strategy_account_service = StrategyAccountService(
            sim_client,
            account_registry,
            live_strategies,
            messages=catalog,
        )
        testnet_monitor_service = TestnetMonitorService(
            testnet_client,
            execution_target=exec_target,
        )

        # 7. Backtesting & research
        backtest_orchestrator = BacktestOrchestrator(kline_store)
        backtest_task_service = BacktestTaskService(backtest_orchestrator, messages=catalog)
        research_eval_service = ResearchEvalService(
            kline_store,
            write_artifacts=cfg.research_write_artifacts,
        )

        quant_services = QuantServices(
            task_service=backtest_task_service,
            kline_history_store=kline_store,
            orchestrator=backtest_orchestrator,
            strategy_account_service=strategy_account_service,
            strategy_runtime=strategy_runtime,
            testnet_monitor_service=testnet_monitor_service,
            testnet_client=testnet_client,
            research_eval_service=research_eval_service,
            messages=catalog,
        )

        return cls(
            settings=settings,
            db=db,
            redis=redis,
            messages=catalog,
            config=cfg,
            binance_rest=binance_rest,
            kline_history_store=kline_store,
            depth_cache=depth,
            order_flow=flow,
            paced_guard=guard,
            sim_client=sim_client,
            testnet_client=testnet_client,
            blockbeats_client=blockbeats_client,
            news_cache=news_cache,
            news_repo=news_repo,
            news_localizer=news_localizer,
            defi_llama_client=defi_llama_client,
            tftc_client=tftc_client,
            fund_flow_service=fund_flow_service,
            yahoo_client=yahoo_client,
            cross_asset_service=cross_asset_service,
            deribit_client=deribit_client,
            hyperliquid_client=hyperliquid_client,
            indicator_calculator=indicator_calculator,
            structure_calculator=structure_calculator,
            force_order_store=force_order_store,
            kline_fetcher=kline_fetcher,
            market_data_service=market_data_service,
            kline_stream_consumer=kline_stream_consumer,
            kline_history_warmup=kline_history_warmup,
            econ_calendar_client=econ_calendar_client,
            econ_calendar_repo=econ_calendar_repo,
            econ_calendar_collector=econ_calendar_collector,
            whale_config=whale_cfg,
            whale_address_repo=whale_address_repo,
            whale_snapshot_repo=whale_snapshot_repo,
            whale_position_repo=whale_position_repo,
            whale_pool_task=whale_pool_task,
            whale_position_task=whale_position_task,
            whale_query_service=whale_query_service,
            strategies=live_strategies,
            strategy_account_registry=account_registry,
            sim_execution_service=sim_execution,
            testnet_execution_service=testnet_execution,
            execution_port=execution_port,
            execution_price_consumer=execution_price_consumer,
            signal_recorder=signal_recorder,
            strategy_runtime=strategy_runtime,
            strategy_account_service=strategy_account_service,
            testnet_monitor_service=testnet_monitor_service,
            backtest_orchestrator=backtest_orchestrator,
            backtest_task_service=backtest_task_service,
            research_eval_service=research_eval_service,
            quant_services=quant_services,
            _owned_closeables=owned,
        )

    def routers(self) -> list[APIRouter]:
        """Return all 23 quant FastAPI endpoints (21 non-whale + 2 whale)."""
        return get_all_quant_routers(self)

    async def start(
        self,
        *,
        start_streams: bool = True,
        start_warmup: bool = False,
        ensure_accounts: bool = True,
    ) -> None:
        """Start background consumers & lifecycle hooks when instance becomes ACTIVE."""
        IndicatorAdapter.set_calculator(self.indicator_calculator)
        self.whale_pool_task.open()
        self.whale_position_task.open()
        if ensure_accounts:
            await self.strategy_account_registry.ensure_accounts_on_startup()
        if start_streams:
            await self.kline_stream_consumer.start()
            await self.execution_price_consumer.start()
        if start_warmup:
            self.kline_history_warmup.start()

    async def stop(self) -> None:
        """Stop background consumers, backtest workers, warmup, whale tasks, and close owned HTTP clients."""
        self.whale_pool_task.close()
        self.whale_position_task.close()
        await self.kline_stream_consumer.stop()
        await self.execution_price_consumer.stop()

        warmup_stop = getattr(self.kline_history_warmup, "stop", None)
        if callable(warmup_stop):
            await warmup_stop()
        else:
            warmup_task = getattr(self.kline_history_warmup, "_task", None)
            if warmup_task is not None:
                warmup_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await warmup_task
                self.kline_history_warmup._task = None

        await self.backtest_task_service.shutdown()

        for client in self._owned_closeables:
            try:
                await client.close()
            except Exception as exc:
                logger.warning("[QuantModule] close %s failed: %s", type(client).__name__, exc)


def get_all_quant_routers(module: QuantModule) -> list[APIRouter]:
    """Return all 23 quant FastAPI endpoints ready for `wiib_agent` to mount.

    Includes:
    - `backtest_routes`: `/api/ai/backtest/**` (7 endpoints)
    - `strategy_routes`: `/api/ai/strategies/**` + `/api/strategy-backtest/fibo` (4 endpoints)
    - `testnet_routes`: `/api/testnet/**` + `/api/testnet/manual/**` (8 endpoints)
    - `research_routes`: `/api/research/eval/**` (2 endpoints)
    - `whale_routes`: `/api/ai/quant/whale/{summary,{coin}}` (2 endpoints)
    """
    return [
        *get_quant_routers(module.quant_services),
        create_whale_router(module.whale_query_service),
    ]


__all__ = [
    "QuantModule",
    "QuantModuleConfig",
    "get_all_quant_routers",
]
