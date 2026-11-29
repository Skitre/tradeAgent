"""FastAPI routers for `/api/user/**`, `/api/wallet/**`, `/api/trades/public`, `/api/ledger/**`, `/api/notifications/**`."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, Query

from wiib_common.auth import get_current_user_id
from wiib_common.enums import ErrorCode, LedgerBizType
from wiib_common.exceptions import BizException
from wiib_common.schemas import (
    AssetSnapshotDTO,
    CamelModel,
    CategoryAveragesDTO,
    NotificationDTO,
    PageResult,
    Result,
    UserDTO,
    UserLedgerDTO,
    WalletTransferRequest,
)
from wiib_sim.ledger.atomic_repo import AtomicLedgerRepo
from wiib_sim.social.notification_service import NotificationService
from wiib_sim.social.public_trade_service import PublicTradeDTO, PublicTradeService
from wiib_sim.social.reset_service import AccountResetService
from wiib_sim.social.snapshot_service import AssetSnapshotService
from wiib_sim.social.valuation import UserService
from wiib_sim.social.wallet_service import WalletService


class ResetRequest(CamelModel):
    confirm_username: str | None = None


class LangRequest(CamelModel):
    lang: str | None = None


def create_social_routers(
    *,
    user_service: UserService,
    snapshot_service: AssetSnapshotService,
    reset_service: AccountResetService,
    wallet_service: WalletService,
    ledger_repo: AtomicLedgerRepo,
    public_trade_service: PublicTradeService,
    notification_service: NotificationService,
) -> list[APIRouter]:
    user_router = APIRouter(prefix="/api/user", tags=["user"])
    wallet_router = APIRouter(prefix="/api/wallet", tags=["wallet"])
    trades_router = APIRouter(prefix="/api/trades", tags=["public-trades"])
    ledger_router = APIRouter(prefix="/api/ledger", tags=["ledger"])
    notifications_router = APIRouter(prefix="/api/notifications", tags=["notifications"])

    # ==================== /api/user ====================

    @user_router.post("/reset", response_model=Result[None])
    async def reset_account(
        request: ResetRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        user = await user_service.get_by_id(user_id)
        if user is None:
            raise BizException(ErrorCode.USER_NOT_FOUND)
        await reset_service.reset_with_guard(user_id, str(user["username"]), request.confirm_username)
        return Result.ok(None)

    @user_router.get("/portfolio", response_model=Result[UserDTO])
    async def get_portfolio(user_id: int = Depends(get_current_user_id)) -> Result[UserDTO]:
        return Result.ok(await user_service.get_user_portfolio(user_id))

    @user_router.get("/asset-realtime", response_model=Result[AssetSnapshotDTO | None])
    async def asset_realtime(user_id: int = Depends(get_current_user_id)) -> Result[AssetSnapshotDTO | None]:
        return Result.ok(await snapshot_service.get_realtime_snapshot(user_id))

    @user_router.get("/asset-history", response_model=Result[list[AssetSnapshotDTO]])
    async def asset_history(
        days: int = Query(default=30),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[list[AssetSnapshotDTO]]:
        return Result.ok(await snapshot_service.get_history(user_id, days))

    @user_router.get("/asset-daily", response_model=Result[list[AssetSnapshotDTO]])
    async def asset_daily(
        month: str = Query(...),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[list[AssetSnapshotDTO]]:
        return Result.ok(await snapshot_service.get_monthly(user_id, month))

    @user_router.get("/category-averages", response_model=Result[CategoryAveragesDTO])
    async def category_averages(user_id: int = Depends(get_current_user_id)) -> Result[CategoryAveragesDTO]:
        return Result.ok(await snapshot_service.get_category_averages(user_id))

    @user_router.get("/lang", response_model=Result[str])
    async def get_lang(user_id: int = Depends(get_current_user_id)) -> Result[str]:
        return Result.ok(await user_service.get_lang(user_id))

    @user_router.put("/lang", response_model=Result[None])
    async def set_lang(
        request: LangRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        await user_service.set_lang(user_id, request.lang)
        return Result.ok(None)

    # ==================== /api/wallet ====================

    @wallet_router.post("/transfer", response_model=Result[dict[str, Decimal]])
    async def wallet_transfer(
        request: WalletTransferRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[dict[str, Decimal]]:
        return Result.ok(await wallet_service.transfer(user_id, request.direction, request.amount))

    @wallet_router.get("/transfer/preview", response_model=Result[dict[str, Any]])
    async def wallet_transfer_preview(
        direction: str = Query(...),
        amount: Decimal = Query(...),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[dict[str, Any]]:
        return Result.ok(await wallet_service.preview(user_id, direction, amount))

    # ==================== /api/trades ====================

    @trades_router.get("/public", response_model=Result[PageResult[PublicTradeDTO]])
    async def public_trades(
        symbol: str | None = Query(default=None),
        kind: str | None = Query(default=None),
        actor_type: str | None = Query(default=None, alias="actorType"),
        page_num: int = Query(default=1, alias="pageNum"),
        page_size: int = Query(default=20, alias="pageSize"),
    ) -> Result[PageResult[PublicTradeDTO]]:
        return Result.ok(
            await public_trade_service.page_all(
                symbol=symbol,
                kind=kind,
                actor_type=actor_type,
                page_num=page_num,
                page_size=page_size,
            )
        )

    # ==================== /api/ledger ====================

    @ledger_router.get("", response_model=Result[list[UserLedgerDTO]])
    async def ledger_list(
        biz_type: str | None = Query(default=None, alias="bizType"),
        before_id: int | None = Query(default=None, alias="beforeId"),
        limit: int = Query(default=30),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[list[UserLedgerDTO]]:
        parsed_bt: LedgerBizType | None = None
        if biz_type is not None and biz_type.strip():
            try:
                parsed_bt = LedgerBizType(biz_type.strip())
            except ValueError as exc:
                raise BizException(ErrorCode.PARAM_ERROR) from exc
        return Result.ok(
            await ledger_repo.list_by_cursor(
                user_id,
                biz_type=parsed_bt,
                before_id=before_id,
                limit=limit,
            )
        )

    @ledger_router.get("/biz-types", response_model=Result[list[dict[str, str]]])
    async def ledger_biz_types(_user_id: int = Depends(get_current_user_id)) -> Result[list[dict[str, str]]]:
        return Result.ok([bt.to_option() for bt in LedgerBizType])

    # ==================== /api/notifications ====================

    @notifications_router.get("", response_model=Result[list[NotificationDTO]])
    async def list_notifications(user_id: int = Depends(get_current_user_id)) -> Result[list[NotificationDTO]]:
        return Result.ok(await notification_service.recent(user_id))

    @notifications_router.get("/unread", response_model=Result[int])
    async def unread_count(user_id: int = Depends(get_current_user_id)) -> Result[int]:
        return Result.ok(await notification_service.count_unread(user_id))

    @notifications_router.post("/read-all", response_model=Result[None])
    async def read_all(user_id: int = Depends(get_current_user_id)) -> Result[None]:
        await notification_service.mark_all_read(user_id)
        return Result.ok(None)

    return [
        user_router,
        wallet_router,
        trades_router,
        ledger_router,
        notifications_router,
    ]
