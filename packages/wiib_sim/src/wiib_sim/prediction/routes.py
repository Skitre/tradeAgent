"""FastAPI router for /api/prediction/** (all 8 endpoints require Login)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, Query

from wiib_common.auth import get_current_user_id
from wiib_common.schemas import (
    PageResult,
    PredictionBetLiveResponse,
    PredictionBetResponse,
    PredictionBuyRequest,
    PredictionPnlResponse,
    PredictionRoundResponse,
    Result,
)
from wiib_sim.prediction.service import PredictionService


def create_prediction_router(prediction_service: PredictionService) -> APIRouter:
    router = APIRouter(prefix="/api/prediction", tags=["prediction"])

    @router.get("/current", response_model=Result[PredictionRoundResponse])
    async def current_round(_user_id: int = Depends(get_current_user_id)) -> Result[PredictionRoundResponse]:
        return Result.ok(await prediction_service.get_current_round())

    @router.post("/buy", response_model=Result[PredictionBetResponse])
    async def buy(
        request: PredictionBuyRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[PredictionBetResponse]:
        return Result.ok(await prediction_service.buy(user_id, request))

    @router.post("/sell/{bet_id}", response_model=Result[PredictionBetResponse])
    async def sell(
        bet_id: int,
        contracts: Decimal | None = Query(default=None),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[PredictionBetResponse]:
        return Result.ok(await prediction_service.sell(user_id, bet_id, contracts))

    @router.get("/bets", response_model=Result[PageResult[PredictionBetResponse]])
    async def user_bets(
        page_num: int = Query(default=1, alias="pageNum"),
        page_size: int = Query(default=10, alias="pageSize"),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[PageResult[PredictionBetResponse]]:
        return Result.ok(await prediction_service.get_user_bets(user_id, page_num, page_size))

    @router.get("/rounds", response_model=Result[PageResult[PredictionRoundResponse]])
    async def settled_rounds(
        page_num: int = Query(default=1, alias="pageNum"),
        page_size: int = Query(default=10, alias="pageSize"),
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[PageResult[PredictionRoundResponse]]:
        return Result.ok(await prediction_service.get_settled_rounds(page_num, page_size))

    @router.get("/pnl", response_model=Result[PredictionPnlResponse])
    async def user_pnl(user_id: int = Depends(get_current_user_id)) -> Result[PredictionPnlResponse]:
        return Result.ok(await prediction_service.get_user_pnl(user_id))

    @router.get("/live", response_model=Result[list[PredictionBetLiveResponse]])
    async def live_activity(_user_id: int = Depends(get_current_user_id)) -> Result[list[PredictionBetLiveResponse]]:
        return Result.ok(await prediction_service.get_live_activity())

    @router.get("/price-history", response_model=Result[list[dict[str, Any]]])
    async def price_history(_user_id: int = Depends(get_current_user_id)) -> Result[list[dict[str, Any]]]:
        return Result.ok(await prediction_service.get_price_history())

    return router
