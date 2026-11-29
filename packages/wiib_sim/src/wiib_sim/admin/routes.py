"""FastAPI router for `/api/admin/task/**`."""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from fastapi import APIRouter, Depends

from wiib_common.auth import require_admin
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import to_decimal
from wiib_common.schemas import CamelModel, Result
from wiib_sim.ledger.bankruptcy_service import BankruptcyService
from wiib_sim.ledger.margin_service import MarginAccountService
from wiib_sim.ledger.trading_config import TradingConfig
from wiib_sim.social.snapshot_service import AssetSnapshotService

_Q12 = Decimal("0.000000000001")


class DailyInterestRateRequest(CamelModel):
    daily_interest_rate: Decimal | None = None


def _normalize_rate(rate: Decimal) -> Decimal:
    norm = rate.normalize()
    if norm == 0:
        return Decimal("0")
    exp = norm.as_tuple().exponent
    if isinstance(exp, int) and exp < -12:
        norm = rate.quantize(_Q12, rounding=ROUND_HALF_UP).normalize()
    return Decimal("0") if norm == 0 else norm


def create_admin_routers(
    *,
    trading_config: TradingConfig,
    bankruptcy_service: BankruptcyService,
    margin_service: MarginAccountService,
    snapshot_service: AssetSnapshotService,
) -> list[APIRouter]:
    task_router = APIRouter(
        prefix="/api/admin/task",
        tags=["admin-task"],
        dependencies=[Depends(require_admin)],
    )

    # ---- /api/admin/task ----

    @task_router.post("/bankruptcy/check", response_model=Result[None])
    async def check_bankruptcy() -> Result[None]:
        await bankruptcy_service.check_and_liquidate_all()
        return Result.ok(None)

    @task_router.post("/margin/accrue-interest", response_model=Result[None])
    async def accrue_interest() -> Result[None]:
        await margin_service.accrue_daily_interest(date.today())
        return Result.ok(None)

    @task_router.get("/margin/daily-interest-rate", response_model=Result[Decimal])
    async def get_daily_interest_rate() -> Result[Decimal]:
        return Result.ok(trading_config.margin.daily_interest_rate)

    @task_router.post("/margin/daily-interest-rate", response_model=Result[Decimal])
    async def set_daily_interest_rate(request: DailyInterestRateRequest) -> Result[Decimal]:
        if request.daily_interest_rate is None:
            raise BizException(ErrorCode.PARAM_ERROR.code, "dailyInterestRate不能为空")
        rate = to_decimal(request.daily_interest_rate)
        if rate < 0 or rate > 1:
            raise BizException(ErrorCode.PARAM_ERROR.code, "dailyInterestRate必须在[0,1]范围内")
        trading_config.margin.daily_interest_rate = _normalize_rate(rate)
        return Result.ok(trading_config.margin.daily_interest_rate)

    @task_router.post("/asset-snapshot", response_model=Result[None])
    async def trigger_asset_snapshot() -> Result[None]:
        await snapshot_service.snapshot_all()
        return Result.ok(None)

    return [task_router]
