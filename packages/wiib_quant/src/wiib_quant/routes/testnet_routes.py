"""FastAPI router for `/api/testnet/**` (5 admin monitor routes + 3 inline-admin manual routes)."""

from __future__ import annotations

import logging
from decimal import Decimal

from fastapi import APIRouter, Depends, Query

from wiib_common.auth import ADMIN_USER_ID, get_current_user_id, require_admin
from wiib_common.enums import ErrorCode
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.schemas import CamelModel, Result
from wiib_quant.strategy.execution import (
    DailyCell,
    EquityPoint,
    FillStats,
    OverviewView,
    TestnetMonitorService,
)
from wiib_quant.strategy.protocols import (
    BinanceFuturesTestnetClientProtocol,
    TestnetOrderResponse,
    TestnetPlaceOrderRequest,
    TestnetSimpleAck,
    TestnetUserTrade,
    maybe_await,
)

logger = logging.getLogger(__name__)

_MAX_DAYS = 365


class ManualOrderRequest(CamelModel):
    symbol: str | None = None
    side: str | None = None
    type: str | None = None
    quantity: Decimal | None = None
    price: Decimal | None = None
    leverage: int | None = None
    time_in_force: str | None = None
    reduce_only: bool | None = None


def _clamp_days(days: int) -> int:
    return max(1, min(days, _MAX_DAYS))


def _is_not_admin(user_id: int) -> bool:
    """Inline `userId == 1` check matching `TestnetTradeController.notAdmin()`.

    In single-user local mode `get_current_user_id` always resolves to `ADMIN_USER_ID` (1).
    Never raises 401/403 so frontend does not trigger a login redirect; instead returns True
    if a non-admin user ID is supplied so the route responds with HTTP 200
    `Result.fail(500, quant.testnet.adminOnly)`.
    """
    return user_id != ADMIN_USER_ID


def create_testnet_router(
    monitor_service: TestnetMonitorService,
    testnet_client: BinanceFuturesTestnetClientProtocol,
    messages: MessageCatalog | None = None,
) -> APIRouter:
    """Create the `/api/testnet` router (5 `@RequireAdmin` monitor + 3 inline-admin manual routes)."""
    router = APIRouter(prefix="/api/testnet", tags=["quant-testnet"])
    catalog = messages or get_message_catalog()
    sys_err = ErrorCode.SYSTEM_ERROR.code

    # ==================== Monitor (5 endpoints, @RequireAdmin) ====================

    @router.get("/overview", response_model=Result[OverviewView])
    async def testnet_overview(
        _admin_id: int = Depends(require_admin),
    ) -> Result[OverviewView]:
        return Result.ok(await monitor_service.overview())

    @router.get("/trades", response_model=Result[list[TestnetUserTrade]])
    async def testnet_trades(
        symbol: str | None = Query(default=None),
        days: int = Query(default=30),
        _admin_id: int = Depends(require_admin),
    ) -> Result[list[TestnetUserTrade]]:
        return Result.ok(await monitor_service.trades(symbol, _clamp_days(days)))

    @router.get("/daily-grid", response_model=Result[list[DailyCell]])
    async def testnet_daily_grid(
        symbol: str | None = Query(default=None),
        days: int = Query(default=90),
        _admin_id: int = Depends(require_admin),
    ) -> Result[list[DailyCell]]:
        return Result.ok(await monitor_service.daily_grid(symbol, _clamp_days(days)))

    @router.get("/equity", response_model=Result[list[EquityPoint]])
    async def testnet_equity(
        symbol: str | None = Query(default=None),
        days: int = Query(default=90),
        _admin_id: int = Depends(require_admin),
    ) -> Result[list[EquityPoint]]:
        return Result.ok(await monitor_service.equity(symbol, _clamp_days(days)))

    @router.get("/fill-stats", response_model=Result[FillStats])
    async def testnet_fill_stats(
        symbol: str | None = Query(default=None),
        days: int = Query(default=30),
        _admin_id: int = Depends(require_admin),
    ) -> Result[FillStats]:
        return Result.ok(await monitor_service.fill_stats(symbol, _clamp_days(days)))

    # ==================== Manual Trade (3 endpoints, inline userId == 1 -> Result.fail) ====================

    @router.post("/manual/order", response_model=Result[TestnetOrderResponse])
    async def testnet_manual_order(
        req: ManualOrderRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[TestnetOrderResponse]:
        if _is_not_admin(user_id):
            return Result.fail(sys_err, catalog.get("quant.testnet.adminOnly"))
        try:
            if not req.symbol or not req.side or not req.type:
                return Result.fail(sys_err, catalog.get("quant.testnet.fieldsRequired"))
            if req.quantity is None or req.quantity <= 0:
                return Result.fail(sys_err, catalog.get("quant.testnet.quantityPositive"))
            is_limit = req.type.upper() == "LIMIT"
            if is_limit and (req.price is None or req.price <= 0):
                return Result.fail(sys_err, catalog.get("quant.testnet.limitNeedsPrice"))

            if req.leverage is not None:
                await maybe_await(testnet_client.set_leverage(req.symbol, req.leverage))

            tif: str | None = None
            price: Decimal | None = None
            if is_limit:
                price = req.price
                tif = (
                    "GTC"
                    if (req.time_in_force is None or not req.time_in_force.strip())
                    else req.time_in_force.upper()
                )

            place_req = TestnetPlaceOrderRequest(
                symbol=req.symbol,
                side=req.side.upper(),
                type=req.type.upper(),
                quantity=req.quantity,
                price=price,
                time_in_force=tif,
                reduce_only=True if req.reduce_only is True else None,
                new_order_resp_type="RESULT",
            )
            resp = await maybe_await(testnet_client.place_order(place_req))
            return Result.ok(resp)
        except Exception as exc:
            logger.warning("[TestnetManual] order failed req=%s msg=%s", req, exc)
            return Result.fail(sys_err, str(exc))

    @router.post("/manual/close", response_model=Result[TestnetOrderResponse])
    async def testnet_manual_close(
        symbol: str = Query(...),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[TestnetOrderResponse]:
        if _is_not_admin(user_id):
            return Result.fail(sys_err, catalog.get("quant.testnet.adminOnly"))
        try:
            risks = await maybe_await(testnet_client.get_position_risk(symbol))
            amt = Decimal("0")
            for r in risks or ():
                if r.symbol == symbol and r.position_amt is not None:
                    amt = r.position_amt
                    break
            if amt == 0:
                return Result.fail(sys_err, catalog.get("quant.testnet.noPosition", vars={"symbol": symbol}))

            side = "SELL" if amt > 0 else "BUY"
            req = TestnetPlaceOrderRequest(
                symbol=symbol,
                side=side,
                type="MARKET",
                quantity=abs(amt),
                reduce_only=True,
                new_order_resp_type="RESULT",
            )
            resp = await maybe_await(testnet_client.place_order(req))
            return Result.ok(resp)
        except Exception as exc:
            logger.warning("[TestnetManual] close failed symbol=%s msg=%s", symbol, exc)
            return Result.fail(sys_err, str(exc))

    @router.post("/manual/cancel-all", response_model=Result[TestnetSimpleAck])
    async def testnet_manual_cancel_all(
        symbol: str = Query(...),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[TestnetSimpleAck]:
        if _is_not_admin(user_id):
            return Result.fail(sys_err, catalog.get("quant.testnet.adminOnly"))
        try:
            ack = await maybe_await(testnet_client.cancel_all_open_orders(symbol))
            return Result.ok(ack)
        except Exception as exc:
            logger.warning("[TestnetManual] cancel-all failed symbol=%s msg=%s", symbol, exc)
            return Result.fail(sys_err, str(exc))

    return router
