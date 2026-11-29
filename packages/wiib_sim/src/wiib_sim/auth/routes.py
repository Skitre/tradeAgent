"""FastAPI routers for `GET /api/auth/current` and `GET /internal/user/{userId}/lang`."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import PlainTextResponse

from wiib_common.auth import get_current_user_id
from wiib_common.schemas import Result, UserDTO
from wiib_sim.auth.service import AuthService


def create_auth_router(auth_service: AuthService) -> APIRouter:
    router = APIRouter(prefix="/api/auth", tags=["auth"])

    @router.get("/current", response_model=Result[UserDTO])
    async def current_user(user_id: int = Depends(get_current_user_id)) -> Result[UserDTO]:
        return Result.ok(await auth_service.get_current_user(user_id))

    return router


def create_internal_user_router(auth_service: AuthService) -> APIRouter:
    router = APIRouter(prefix="/internal/user", tags=["internal-user"])

    @router.get("/{user_id}/lang", response_class=PlainTextResponse)
    async def get_user_lang(user_id: int) -> PlainTextResponse:
        return PlainTextResponse(content=await auth_service.get_user_lang_raw(user_id))

    return router
