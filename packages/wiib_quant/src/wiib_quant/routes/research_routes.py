"""FastAPI router for `/api/research/eval/**` (2 admin endpoints)."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Query

from wiib_common.auth import require_admin
from wiib_common.schemas import Result
from wiib_quant.research.eval import ComparisonReport, EvalParams, ResearchEvalService
from wiib_quant.research.factors import ForecastHorizon
from wiib_quant.research.forecast import ContinuousFactorForecaster, EwmaMomentumForecaster, Forecaster
from wiib_quant.strategy.protocols import KlineHistoryStoreProtocol, maybe_await


def create_research_router(
    kline_history_store: KlineHistoryStoreProtocol,
    research_eval_service: ResearchEvalService,
) -> APIRouter:
    """Create the `/api/research/eval` router (`@RequireAdmin`, 2 endpoints)."""
    router = APIRouter(prefix="/api/research/eval", tags=["quant-research"])

    @router.post("/backfill", response_model=Result[int])
    async def research_backfill(
        symbol: str = Query(default="BTCUSDT"),
        from_days: int = Query(default=180, alias="fromDays"),
        _admin_id: int = Depends(require_admin),
    ) -> Result[int]:
        now = int(time.time() * 1000)
        from_ms = now - from_days * 86_400_000
        inserted = await maybe_await(kline_history_store.backfill(symbol, from_ms, now))
        return Result.ok(int(inserted))

    @router.post("/run", response_model=Result[ComparisonReport])
    async def research_run(
        symbol: str = Query(default="BTCUSDT"),
        horizon_hours: int = Query(default=12, alias="horizonHours"),
        from_days: int = Query(default=180, alias="fromDays"),
        _admin_id: int = Depends(require_admin),
    ) -> Result[ComparisonReport]:
        now = int(time.time() * 1000)
        from_ms = now - from_days * 86_400_000
        forecasters: list[Forecaster] = [
            EwmaMomentumForecaster(12, 26),
            ContinuousFactorForecaster.defaults(),
        ]
        report = await research_eval_service.evaluate(
            symbol,
            ForecastHorizon.from_hours(horizon_hours),
            from_ms,
            now,
            forecasters,
            EvalParams.defaults(),
        )
        return Result.ok(report)

    return router
