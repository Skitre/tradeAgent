"""FastAPI router for `/api/ai/backtest/**` (async strategy backtest & manual replay history)."""

from __future__ import annotations

from decimal import Decimal

from fastapi import APIRouter, Depends, Query

from wiib_common.auth import get_current_user_id
from wiib_common.enums import ErrorCode
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.market import WATCH_SYMBOLS, normalize_symbol
from wiib_common.schemas import CamelModel, Result
from wiib_quant.backtest.tasks import (
    BacktestTaskService,
    EventsPage,
    KlinesPage,
    ResultPayload,
    StatusView,
    TaskRejectedException,
)
from wiib_quant.strategy.core import BASE_INTERVAL_MILLIS, DEFAULT_INTERVAL
from wiib_quant.strategy.protocols import KlineHistoryStoreProtocol, maybe_await

_MAX_SPAN_MS = 1096 * 86_400_000  # 3 years
_HISTORY_ROWS_MAX = 20_000
_MAX_BALANCE = Decimal("1000000000")
_DEFAULT_BALANCE = Decimal("100000")


class RunBacktestRequest(CamelModel):
    strategy_id: str | None = None
    symbol: str | None = None
    from_ms: int | None = None
    to_ms: int | None = None
    initial_balance: Decimal | None = None
    leverage: int | None = None


class CoverageView(CamelModel):
    symbol: str
    earliest_ms: int
    latest_ms: int


class HistoryKlines(CamelModel):
    total: int
    rows: list[list[int | float]]


def create_backtest_router(
    task_service: BacktestTaskService,
    kline_history_store: KlineHistoryStoreProtocol,
    messages: MessageCatalog | None = None,
) -> APIRouter:
    """Create the `/api/ai/backtest` router (7 login-gated endpoints)."""
    router = APIRouter(prefix="/api/ai/backtest", tags=["quant-backtest"])
    catalog = messages or get_message_catalog()
    sys_err = ErrorCode.SYSTEM_ERROR.code

    @router.post("/run", response_model=Result[dict[str, str]])
    async def run_backtest(
        req: RunBacktestRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[dict[str, str]]:
        try:
            try:
                symbol = normalize_symbol(req.symbol)
            except ValueError:
                return Result.fail(sys_err, catalog.get("quant.backtest.symbolUnsupported"))
            if symbol not in WATCH_SYMBOLS:
                return Result.fail(sys_err, catalog.get("quant.backtest.symbolUnsupported"))
            if req.from_ms is None or req.to_ms is None or req.from_ms >= req.to_ms:
                return Result.fail(sys_err, catalog.get("quant.backtest.rangeInvalid"))
            if req.to_ms - req.from_ms > _MAX_SPAN_MS:
                return Result.fail(sys_err, catalog.get("quant.backtest.rangeTooLong"))

            balance = req.initial_balance if req.initial_balance is not None else _DEFAULT_BALANCE
            if balance <= 0 or balance > _MAX_BALANCE:
                return Result.fail(sys_err, catalog.get("quant.backtest.balanceInvalid"))

            leverage = req.leverage if req.leverage is not None else 5
            if leverage < 1 or leverage > 100:
                return Result.fail(sys_err, catalog.get("quant.backtest.leverageRange"))

            strategy_id = req.strategy_id
            if not strategy_id or not task_service.known_strategy(strategy_id):
                return Result.fail(
                    sys_err,
                    catalog.get("quant.backtest.unknownStrategy", vars={"id": str(strategy_id)}),
                )

            task_id = task_service.submit(
                user_id,
                strategy_id,
                symbol,
                req.from_ms,
                req.to_ms,
                balance,
                leverage,
            )
            return Result.ok({"taskId": task_id})
        except TaskRejectedException as exc:
            return Result.fail(sys_err, catalog.get(exc.msg_key, vars=exc.vars))

    @router.get("/tasks/{task_id}/status", response_model=Result[StatusView])
    async def task_status(
        task_id: str,
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[StatusView]:
        try:
            return Result.ok(task_service.status(task_id))
        except TaskRejectedException as exc:
            return Result.fail(sys_err, catalog.get(exc.msg_key, vars=exc.vars))

    @router.get("/tasks/{task_id}/events", response_model=Result[EventsPage])
    async def task_events(
        task_id: str,
        after: int = Query(default=-1),
        limit: int = Query(default=500),
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[EventsPage]:
        try:
            return Result.ok(task_service.events(task_id, after, limit))
        except TaskRejectedException as exc:
            return Result.fail(sys_err, catalog.get(exc.msg_key, vars=exc.vars))

    @router.get("/tasks/{task_id}/klines", response_model=Result[KlinesPage])
    async def task_klines(
        task_id: str,
        offset: int = Query(default=0),
        limit: int = Query(default=20_000),
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[KlinesPage]:
        try:
            return Result.ok(task_service.klines(task_id, offset, limit))
        except TaskRejectedException as exc:
            return Result.fail(sys_err, catalog.get(exc.msg_key, vars=exc.vars))

    @router.get("/tasks/{task_id}/result", response_model=Result[ResultPayload])
    async def task_result(
        task_id: str,
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[ResultPayload]:
        try:
            return Result.ok(task_service.result(task_id))
        except TaskRejectedException as exc:
            return Result.fail(sys_err, catalog.get(exc.msg_key, vars=exc.vars))

    @router.get("/history/coverage", response_model=Result[list[CoverageView]])
    async def history_coverage(
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[list[CoverageView]]:
        out: list[CoverageView] = []
        for sym in WATCH_SYMBOLS:
            earliest = await maybe_await(kline_history_store.earliest_open_time(sym, DEFAULT_INTERVAL))
            latest = await maybe_await(kline_history_store.latest_open_time(sym, DEFAULT_INTERVAL))
            if earliest is not None and latest is not None:
                out.append(CoverageView(symbol=sym, earliest_ms=earliest, latest_ms=latest))
        return Result.ok(out)

    @router.get("/history/klines", response_model=Result[HistoryKlines])
    async def history_klines(
        symbol: str = Query(...),
        from_ms: int = Query(..., alias="fromMs"),
        to_ms: int = Query(..., alias="toMs"),
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[HistoryKlines]:
        try:
            normalized = normalize_symbol(symbol)
        except ValueError:
            return Result.fail(sys_err, catalog.get("quant.backtest.symbolUnsupported"))
        if normalized not in WATCH_SYMBOLS:
            return Result.fail(sys_err, catalog.get("quant.backtest.symbolUnsupported"))
        if from_ms >= to_ms or (to_ms - from_ms) > _HISTORY_ROWS_MAX * BASE_INTERVAL_MILLIS:
            return Result.fail(sys_err, catalog.get("quant.backtest.rangeTooManyBars"))

        bars = await maybe_await(kline_history_store.load(normalized, DEFAULT_INTERVAL, from_ms, to_ms))
        rows: list[list[int | float]] = [
            [b.open_time, float(b.open), float(b.high), float(b.low), float(b.close), float(b.volume)]
            for b in bars
        ]
        return Result.ok(HistoryKlines(total=len(rows), rows=rows))

    return router
