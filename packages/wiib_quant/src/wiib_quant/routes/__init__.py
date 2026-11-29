"""All 6 non-whale quant FastAPI routers (21 endpoints) and `get_quant_routers(services)` factory."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter

from wiib_common.i18n import MessageCatalog
from wiib_quant.backtest.engine import BacktestOrchestrator
from wiib_quant.backtest.tasks import BacktestTaskService
from wiib_quant.research.eval import ResearchEvalService
from wiib_quant.routes.backtest_routes import (
    CoverageView,
    HistoryKlines,
    RunBacktestRequest,
    create_backtest_router,
)
from wiib_quant.routes.research_routes import create_research_router
from wiib_quant.routes.strategy_routes import ClosePositionRequest, create_strategy_router
from wiib_quant.routes.testnet_routes import ManualOrderRequest, create_testnet_router
from wiib_quant.strategy.core import StrategyRuntime
from wiib_quant.strategy.execution import StrategyAccountService, TestnetMonitorService
from wiib_quant.strategy.protocols import (
    BinanceFuturesTestnetClientProtocol,
    KlineHistoryStoreProtocol,
)


@dataclass(slots=True)
class QuantServices:
    """Service container passed to `get_quant_routers(services)`."""

    task_service: BacktestTaskService | None = None
    kline_history_store: KlineHistoryStoreProtocol | None = None
    orchestrator: BacktestOrchestrator | None = None
    strategy_account_service: StrategyAccountService | None = None
    strategy_runtime: StrategyRuntime | None = None
    testnet_monitor_service: TestnetMonitorService | None = None
    testnet_client: BinanceFuturesTestnetClientProtocol | None = None
    research_eval_service: ResearchEvalService | None = None
    messages: MessageCatalog | None = None


def _get_field(services: Any, name: str) -> Any:
    if isinstance(services, Mapping):
        return services.get(name)
    return getattr(services, name, None)


def get_quant_routers(services: QuantServices | Mapping[str, Any] | Any) -> list[APIRouter]:
    """Assemble and return all non-whale quant FastAPI routers available in `services`.

    Mounts:
    - `backtest_routes`: `/api/ai/backtest/**` (7 endpoints)
    - `strategy_routes`: `/api/ai/strategies/**` + `/api/strategy-backtest/fibo` (4 endpoints)
    - `testnet_routes`: `/api/testnet/**` + `/api/testnet/manual/**` (8 endpoints)
    - `research_routes`: `/api/research/eval/**` (2 endpoints)
    """
    routers: list[APIRouter] = []
    messages: MessageCatalog | None = _get_field(services, "messages")
    kline_store = _get_field(services, "kline_history_store")
    task_service = _get_field(services, "task_service")
    orchestrator = _get_field(services, "orchestrator")
    strategy_account_service = _get_field(services, "strategy_account_service")
    strategy_runtime = _get_field(services, "strategy_runtime")
    testnet_monitor_service = _get_field(services, "testnet_monitor_service")
    testnet_client = _get_field(services, "testnet_client")
    research_eval_service = _get_field(services, "research_eval_service")

    if task_service is not None and kline_store is not None:
        routers.append(create_backtest_router(task_service, kline_store, messages=messages))

    if (
        strategy_account_service is not None
        and strategy_runtime is not None
        and kline_store is not None
        and orchestrator is not None
    ):
        routers.append(
            create_strategy_router(
                strategy_account_service,
                strategy_runtime,
                kline_store,
                orchestrator,
                messages=messages,
            )
        )

    if testnet_monitor_service is not None and testnet_client is not None:
        routers.append(create_testnet_router(testnet_monitor_service, testnet_client, messages=messages))

    if kline_store is not None and research_eval_service is not None:
        routers.append(create_research_router(kline_store, research_eval_service))

    return routers


__all__ = [
    "ClosePositionRequest",
    "CoverageView",
    "HistoryKlines",
    "ManualOrderRequest",
    "QuantServices",
    "RunBacktestRequest",
    "create_backtest_router",
    "create_research_router",
    "create_strategy_router",
    "create_testnet_router",
    "get_quant_routers",
]
