"""FastAPI router for all 7 `/internal/behavior/{userId}/*` raw JSON string endpoints.

Exact parity with `BehaviorDataController.java`.
Protected by `InternalApiMiddleware` (`X-Internal-Token`).
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from wiib_sim.behavior.service import BehaviorDataService


def create_behavior_router(service: BehaviorDataService) -> APIRouter:
    """Mount all 7 `/internal/behavior/{userId}/*` endpoints returning raw JSON strings."""
    router = APIRouter(prefix="/internal/behavior", tags=["internal-behavior"])

    @router.get("/{user_id}/user-profile", response_class=PlainTextResponse)
    async def get_user_profile(user_id: int) -> PlainTextResponse:
        return PlainTextResponse(content=await service.get_user_profile(user_id))

    @router.get("/{user_id}/portfolio-summary", response_class=PlainTextResponse)
    async def get_portfolio_summary(user_id: int) -> PlainTextResponse:
        return PlainTextResponse(content=await service.get_portfolio_summary(user_id))

    @router.get("/{user_id}/asset-snapshots", response_class=PlainTextResponse)
    async def get_asset_snapshots(user_id: int) -> PlainTextResponse:
        return PlainTextResponse(content=await service.get_asset_snapshots(user_id))

    @router.get("/{user_id}/crypto-stats", response_class=PlainTextResponse)
    async def get_crypto_stats(user_id: int) -> PlainTextResponse:
        return PlainTextResponse(content=await service.get_crypto_stats(user_id))

    @router.get("/{user_id}/bstock-stats", response_class=PlainTextResponse)
    async def get_bstock_stats(user_id: int) -> PlainTextResponse:
        return PlainTextResponse(content=await service.get_bstock_stats(user_id))

    @router.get("/{user_id}/futures-stats", response_class=PlainTextResponse)
    async def get_futures_stats(user_id: int) -> PlainTextResponse:
        return PlainTextResponse(content=await service.get_futures_stats(user_id))

    @router.get("/{user_id}/prediction-stats", response_class=PlainTextResponse)
    async def get_prediction_stats(user_id: int) -> PlainTextResponse:
        return PlainTextResponse(content=await service.get_prediction_stats(user_id))

    return router
