"""FastAPI routers for Public/User `/api/futures/**` (21 endpoints) and Internal `/internal/futures/**` (19 endpoints).

Exact parity with `FuturesController.java` and `InternalFuturesTradeController.java`,
supporting both `wiib-web`, `wiib-agent`/`wiib-quant`, and `wiib-alpha`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response

from wiib_common.auth import get_current_user_id
from wiib_common.enums import ErrorCode, PositionSide
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import ALL_FUTURES_SET, TradeFilter, TradeFilterDefaults
from wiib_common.redis_client import CacheService
from wiib_common.schemas import (
    CamelModel,
    FuturesAddMarginRequest,
    FuturesAdjustLeverageRequest,
    FuturesBracketDTO,
    FuturesOrderProtectionRequest,
    FuturesOrderResponse,
    FuturesPositionDTO,
    FuturesReduceMarginRequest,
    PageResult,
    PositionHistoryDTO,
    Result,
    UserLedgerDTO,
)
from wiib_sim.futures.brackets import FuturesLeverageBracketRegistry
from wiib_sim.futures.consumers import TraderSymbolService
from wiib_sim.futures.cross_margin import CrossMarginService
from wiib_sim.futures.locks import InternalOrderIdempotency
from wiib_sim.futures.models import (
    CloseAllResult,
    ForceOrderDTO,
    FundingRateView,
    FuturesClosePayload,
    FuturesOpenPayload,
    FuturesPositionRow,
    FuturesStopLossPayload,
    FuturesTakeProfitPayload,
    ReverseResult,
)
from wiib_sim.futures.protocols import (
    ForceOrderServiceProtocol,
    KlineCacheProtocol,
    LedgerQueryProtocol,
    PositionHistoryProtocol,
    TradeFilterRegistryProtocol,
    UserAccountHookProtocol,
)
from wiib_sim.futures.settlement import FundingRateService, FuturesRiskService
from wiib_sim.futures.trading import FuturesMarginService, FuturesQueryService, FuturesTradingService

_ZERO = Decimal("0")


class CrossAccountOverviewDTO(CamelModel):
    balance: Decimal
    unrealized_pnl: Decimal
    equity: Decimal
    available: Decimal
    used_margin: Decimal
    pending_reserved: Decimal
    maintenance_margin: Decimal
    position_count: int


class InternalBalanceDTO(CamelModel):
    user_id: int
    balance: Decimal
    frozen_balance: Decimal
    available: Decimal
    equity: Decimal


class EnsureAccountDTO(CamelModel):
    user_id: int
    balance: Decimal


def _futures_position_value(fp: FuturesPositionRow, mark_price: Decimal | None) -> Decimal:
    """Exact parity with `AssetValuationService.futuresPositionValue`."""
    if mark_price is None:
        return _ZERO if fp.is_cross else fp.margin
    upnl = (
        (mark_price - fp.entry_price) * fp.quantity
        if fp.side == PositionSide.LONG.value
        else (fp.entry_price - mark_price) * fp.quantity
    )
    return upnl if fp.is_cross else fp.margin + upnl


def create_futures_router(
    *,
    trading_service: FuturesTradingService,
    margin_service: FuturesMarginService,
    query_service: FuturesQueryService,
    risk_service: FuturesRiskService,
    cross_margin: CrossMarginService,
    funding_service: FundingRateService,
    bracket_registry: FuturesLeverageBracketRegistry,
    filter_registry: TradeFilterRegistryProtocol | None = None,
    kline_cache: KlineCacheProtocol | None = None,
    force_order_service: ForceOrderServiceProtocol | None = None,
    position_history_service: PositionHistoryProtocol | None = None,
    allowed_public_symbols: frozenset[str] = ALL_FUTURES_SET,
) -> APIRouter:
    """Mount all 21 `/api/futures/**` endpoints."""
    router = APIRouter(prefix="/api/futures", tags=["futures"])

    @router.post("/open", response_model=Result[FuturesOrderResponse])
    async def open_position(
        request: FuturesOpenPayload,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[FuturesOrderResponse]:
        if request.symbol not in allowed_public_symbols:
            raise BizException(ErrorCode.CRYPTO_SYMBOL_INVALID)
        return Result.ok(await trading_service.open_position(user_id, request))

    @router.post("/close", response_model=Result[FuturesOrderResponse])
    async def close_position(
        request: FuturesClosePayload,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[FuturesOrderResponse]:
        return Result.ok(await trading_service.close_position(user_id, request))

    @router.post("/close-all", response_model=Result[CloseAllResult])
    async def close_all(user_id: int = Depends(get_current_user_id)) -> Result[CloseAllResult]:
        return Result.ok(await trading_service.close_all_positions(user_id))

    @router.post("/reverse/{position_id}", response_model=Result[ReverseResult])
    async def reverse(
        position_id: int,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[ReverseResult]:
        return Result.ok(await trading_service.reverse_position(user_id, position_id))

    @router.post("/cancel/{order_id}", response_model=Result[FuturesOrderResponse])
    async def cancel_order(
        order_id: int,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[FuturesOrderResponse]:
        return Result.ok(await trading_service.cancel_order(user_id, order_id))

    @router.post("/margin", response_model=Result[None])
    async def add_margin(
        request: FuturesAddMarginRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        await margin_service.add_margin(user_id, request)
        return Result.ok(None)

    @router.post("/margin/reduce", response_model=Result[None])
    async def reduce_margin(
        request: FuturesReduceMarginRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        await margin_service.reduce_margin(user_id, request)
        return Result.ok(None)

    @router.post("/leverage", response_model=Result[None])
    async def adjust_leverage(
        request: FuturesAdjustLeverageRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        await margin_service.adjust_leverage(user_id, request)
        return Result.ok(None)

    @router.get("/cross-account", response_model=Result[CrossAccountOverviewDTO])
    async def cross_account(
        user_id: int = Depends(get_current_user_id),
    ) -> Result[CrossAccountOverviewDTO]:
        account = await cross_margin.snapshot(user_id)
        return Result.ok(
            CrossAccountOverviewDTO(
                balance=account.balance,
                unrealized_pnl=account.unrealized_pnl,
                equity=account.equity,
                available=account.available,
                used_margin=account.used_margin,
                pending_reserved=account.pending_reserved,
                maintenance_margin=account.maintenance_margin,
                position_count=len(account.positions),
            )
        )

    @router.post("/stop-loss", response_model=Result[None])
    async def set_stop_loss(
        request: FuturesStopLossPayload,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        await risk_service.set_stop_loss(user_id, request)
        return Result.ok(None)

    @router.post("/take-profit", response_model=Result[None])
    async def set_take_profit(
        request: FuturesTakeProfitPayload,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        await risk_service.set_take_profit(user_id, request)
        return Result.ok(None)

    @router.get("/positions", response_model=Result[list[FuturesPositionDTO]])
    async def positions(
        symbol: str | None = Query(default=None),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[list[FuturesPositionDTO]]:
        return Result.ok(await query_service.get_user_positions(user_id, symbol))

    @router.get("/position-history", response_model=Result[PageResult[PositionHistoryDTO]])
    async def position_history(
        symbol: str | None = Query(default=None),
        page_num: int = Query(default=1, alias="pageNum"),
        page_size: int = Query(default=20, alias="pageSize"),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[PageResult[PositionHistoryDTO]]:
        if position_history_service is not None:
            data = await position_history_service.page(user_id, symbol, page_num, page_size)
        else:
            data = await query_service.get_position_history(user_id, symbol, page_num, page_size)
        return Result.ok(data)

    @router.get("/orders", response_model=Result[PageResult[FuturesOrderResponse]])
    async def orders(
        status: str | None = Query(default=None),
        page_num: int = Query(default=1, alias="pageNum"),
        page_size: int = Query(default=10, alias="pageSize"),
        symbol: str | None = Query(default=None),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[PageResult[FuturesOrderResponse]]:
        return Result.ok(await query_service.get_user_orders(user_id, status, page_num, page_size, symbol))

    @router.get("/live", response_model=Result[list[FuturesOrderResponse]])
    async def live() -> Result[list[FuturesOrderResponse]]:
        return Result.ok(await query_service.get_latest_orders())

    @router.get("/force-orders", response_model=Result[PageResult[ForceOrderDTO]])
    async def force_orders(
        symbol: str | None = Query(default=None),
        page_num: int = Query(default=1, alias="pageNum"),
        page_size: int = Query(default=20, alias="pageSize"),
    ) -> Result[PageResult[ForceOrderDTO]]:
        safe_page = max(1, page_num)
        safe_size = max(1, min(100, page_size))
        if force_order_service is not None:
            data = await force_order_service.get_page(symbol, safe_page, safe_size)
        else:
            data = await query_service.get_force_orders(symbol, safe_page, safe_size)
        return Result.ok(data)

    @router.get("/force-orders/latest", response_model=Result[ForceOrderDTO | None])
    async def force_orders_latest() -> Result[ForceOrderDTO | None]:
        if force_order_service is not None:
            data = await force_order_service.get_latest()
        else:
            data = await query_service.get_latest_force_order()
        return Result.ok(data)

    @router.get("/klines")
    async def klines(
        symbol: str = Query(default="BTCUSDT"),
        interval: str = Query(default="1m"),
        limit: int = Query(default=500),
        end_time: int | None = Query(default=None, alias="endTime"),
    ) -> Response:
        if kline_cache is None:
            return Response(content="null", media_type="application/json")
        raw = await kline_cache.futures_klines(symbol, interval, limit, end_time)
        if raw is None:
            return Response(content="null", media_type="application/json")
        return Response(content=raw, media_type="application/json")

    @router.get("/brackets", response_model=Result[dict[str, list[FuturesBracketDTO]]])
    async def brackets() -> Result[dict[str, list[FuturesBracketDTO]]]:
        return Result.ok(bracket_registry.get_all_brackets())

    @router.get("/funding-rate", response_model=Result[FundingRateView | None])
    async def funding_rate(symbol: str = Query(...)) -> Result[FundingRateView | None]:
        return Result.ok(await funding_service.query(symbol))

    @router.get("/trade-filters", response_model=Result[dict[str, dict[str, TradeFilter]]])
    async def trade_filters(
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[dict[str, dict[str, TradeFilter]]]:
        if filter_registry is not None:
            fut = filter_registry.all_futures()
            spot = filter_registry.all_spot()
        else:
            fut = dict(TradeFilterDefaults.FUTURES)
            spot = dict(TradeFilterDefaults.SPOT)
        return Result.ok({"futures": fut, "spot": spot})

    return router


def create_internal_futures_router(
    *,
    repo: Any,
    trading_service: FuturesTradingService,
    margin_service: FuturesMarginService,
    query_service: FuturesQueryService,
    risk_service: FuturesRiskService,
    cross_margin: CrossMarginService,
    idempotency: InternalOrderIdempotency,
    trader_symbol_service: TraderSymbolService,
    bracket_registry: FuturesLeverageBracketRegistry,
    cache: CacheService | None = None,
    user_account_hook: UserAccountHookProtocol | None = None,
    ledger_query: LedgerQueryProtocol | None = None,
    position_history_service: PositionHistoryProtocol | None = None,
) -> APIRouter:
    """Mount all 19 `/internal/futures/**` endpoints (X-Internal-Token enforced by `InternalApiMiddleware`)."""
    router = APIRouter(prefix="/internal/futures", tags=["internal-futures"])

    @router.post("/{user_id}/open", response_model=Result[FuturesOrderResponse])
    async def internal_open(
        user_id: int,
        request: FuturesOpenPayload,
    ) -> Result[FuturesOrderResponse]:
        # Unlike public /api/futures/open, any USDT perpetual is accepted via DEFAULT_BRACKETS.
        return await idempotency.execute(
            user_id,
            request.client_request_id,
            lambda: trading_service.open_position(user_id, request),
        )

    @router.post("/{user_id}/close", response_model=Result[FuturesOrderResponse])
    async def internal_close(
        user_id: int,
        request: FuturesClosePayload,
    ) -> Result[FuturesOrderResponse]:
        return await idempotency.execute(
            user_id,
            request.client_request_id,
            lambda: trading_service.close_position(user_id, request),
        )

    @router.post("/{user_id}/stop-loss", response_model=Result[None])
    async def internal_stop_loss(
        user_id: int,
        request: FuturesStopLossPayload,
    ) -> Result[None]:
        await risk_service.set_stop_loss(user_id, request)
        return Result.ok(None)

    @router.post("/{user_id}/take-profit", response_model=Result[None])
    async def internal_take_profit(
        user_id: int,
        request: FuturesTakeProfitPayload,
    ) -> Result[None]:
        await risk_service.set_take_profit(user_id, request)
        return Result.ok(None)

    @router.post("/{user_id}/cancel/{order_id}", response_model=Result[FuturesOrderResponse])
    async def internal_cancel(user_id: int, order_id: int) -> Result[FuturesOrderResponse]:
        return Result.ok(await trading_service.cancel_order(user_id, order_id))

    @router.get("/{user_id}/order/{order_id}", response_model=Result[FuturesOrderResponse])
    async def internal_get_order(user_id: int, order_id: int) -> Result[FuturesOrderResponse]:
        return Result.ok(await query_service.get_order(user_id, order_id))

    @router.get("/{user_id}/pending-orders", response_model=Result[list[FuturesOrderResponse]])
    async def internal_pending_orders(
        user_id: int,
        symbol: str | None = Query(default=None),
    ) -> Result[list[FuturesOrderResponse]]:
        return Result.ok(await query_service.get_pending_orders(user_id, symbol))

    @router.post("/{user_id}/order/{order_id}/protection", response_model=Result[None])
    async def internal_set_order_protection(
        user_id: int,
        order_id: int,
        request: FuturesOrderProtectionRequest,
    ) -> Result[None]:
        await trading_service.set_order_protection(user_id, order_id, request)
        return Result.ok(None)

    @router.get("/{user_id}/orders", response_model=Result[list[FuturesOrderResponse]])
    async def internal_group_orders(
        user_id: int,
        group_id: str = Query(..., alias="groupId"),
    ) -> Result[list[FuturesOrderResponse]]:
        return Result.ok(await query_service.get_group_orders(user_id, group_id))

    @router.get("/{user_id}/positions", response_model=Result[list[FuturesPositionDTO]])
    async def internal_positions(
        user_id: int,
        symbol: str | None = Query(default=None),
    ) -> Result[list[FuturesPositionDTO]]:
        return Result.ok(await query_service.get_user_positions(user_id, symbol))

    @router.get("/{user_id}/closed-positions", response_model=Result[list[FuturesPositionDTO]])
    async def internal_closed_positions(
        user_id: int,
        symbol: str | None = Query(default=None),
        limit: int = Query(default=100),
    ) -> Result[list[FuturesPositionDTO]]:
        return Result.ok(await query_service.get_closed_positions(user_id, symbol, limit))

    @router.get("/{user_id}/balance", response_model=Result[InternalBalanceDTO])
    async def internal_balance(user_id: int) -> Result[InternalBalanceDTO]:
        user = await repo.select_user_by_id(user_id)
        if user is None:
            raise BizException(ErrorCode.USER_NOT_FOUND)
        frozen = user.frozen_balance if user.frozen_balance is not None else _ZERO
        available = (await cross_margin.snapshot(user_id)).available

        if user_account_hook is not None:
            equity = await user_account_hook.futures_equity(user.id, user.balance, frozen)
        else:
            equity = user.balance + frozen
            open_positions = await repo.select_open_positions(user_id=user.id)
            for fp in open_positions:
                mp: Decimal | None = None
                if cache is not None:
                    mp = await cache.get_mark_price(fp.symbol)
                    if mp is None:
                        mp = await cache.get_crypto_price(fp.symbol)
                equity += _futures_position_value(fp, mp)

        return Result.ok(
            InternalBalanceDTO(
                user_id=user.id,
                balance=user.balance,
                frozen_balance=frozen,
                available=available,
                equity=equity,
            )
        )

    @router.get("/{user_id}/ledger", response_model=Result[list[UserLedgerDTO]])
    async def internal_ledger(
        user_id: int,
        before_id: int | None = Query(default=None, alias="beforeId"),
        limit: int = Query(default=30),
    ) -> Result[list[UserLedgerDTO]]:
        safe_limit = max(1, min(100, limit))
        if ledger_query is not None:
            rows = await ledger_query.select_by_cursor(user_id, None, before_id, safe_limit)
        else:
            rows = await repo.select_ledger_cursor(user_id, before_id, safe_limit)
        return Result.ok(rows)

    @router.get("/{user_id}/position-history", response_model=Result[PageResult[PositionHistoryDTO]])
    async def internal_position_history(
        user_id: int,
        page_num: int = Query(default=1, alias="pageNum"),
        page_size: int = Query(default=20, alias="pageSize"),
    ) -> Result[PageResult[PositionHistoryDTO]]:
        if position_history_service is not None:
            data = await position_history_service.page(user_id, None, page_num, page_size)
        else:
            data = await query_service.get_position_history(user_id, None, page_num, page_size)
        return Result.ok(data)

    @router.post("/watch", response_model=Result[None])
    async def internal_watch(symbols: list[str]) -> Result[None]:
        await trader_symbol_service.watch(symbols)
        return Result.ok(None)

    @router.post("/{user_id}/leverage", response_model=Result[None])
    async def internal_adjust_leverage(
        user_id: int,
        request: FuturesAdjustLeverageRequest,
    ) -> Result[None]:
        await margin_service.adjust_leverage(user_id, request)
        return Result.ok(None)

    @router.get("/brackets", response_model=Result[dict[str, list[FuturesBracketDTO]]])
    async def internal_brackets(
        symbols: list[str] = Query(...),
    ) -> Result[dict[str, list[FuturesBracketDTO]]]:
        expanded: list[str] = []
        for entry in symbols:
            for part in entry.split(","):
                s = part.strip()
                if s:
                    expanded.append(s)
        out: dict[str, list[FuturesBracketDTO]] = {}
        for sym in expanded:
            tiers = bracket_registry.get_brackets(sym)
            if tiers is not None:
                out[sym] = tiers
        return Result.ok(out)

    @router.post("/ensure-account", response_model=Result[EnsureAccountDTO])
    async def internal_ensure_account(
        username: str = Query(...),
        initial_balance: Decimal = Query(..., alias="initialBalance"),
    ) -> Result[EnsureAccountDTO]:
        if user_account_hook is None:
            raise BizException(ErrorCode.SYSTEM_ERROR, "user_account_hook is not wired")
        uid, balance = _unpack_ensure_account(await user_account_hook.ensure_quant_account(username, initial_balance))
        return Result.ok(EnsureAccountDTO(user_id=uid, balance=balance))

    @router.post("/delete-account", response_model=Result[None])
    async def internal_delete_account(username: str = Query(...)) -> Result[None]:
        if user_account_hook is None:
            raise BizException(ErrorCode.SYSTEM_ERROR, "user_account_hook is not wired")
        await user_account_hook.delete_quant_account(username)
        return Result.ok(None)

    return router


def _unpack_ensure_account(result: Any) -> tuple[int, Decimal]:
    """Normalize `ensure_quant_account` output across Mapping/Record (`id`, `balance`), `(uid, balance)` tuple, or object."""
    if isinstance(result, tuple) and len(result) == 2:
        return int(result[0]), Decimal(str(result[1]))
    if isinstance(result, Mapping) or (hasattr(result, "keys") and hasattr(result, "__getitem__")):
        keys = result.keys()
        raw_uid = result["id"] if "id" in keys else result["user_id"]
        return int(raw_uid), Decimal(str(result["balance"]))
    raw_uid = getattr(result, "id", None)
    if raw_uid is None:
        raw_uid = result.user_id
    return int(raw_uid), Decimal(str(result.balance))


def expand_symbol_query(symbols: Sequence[str]) -> list[str]:
    """Utility to normalize repeated or comma-delimited `symbols` query parameters."""
    out: list[str] = []
    for entry in symbols:
        for part in entry.split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out
