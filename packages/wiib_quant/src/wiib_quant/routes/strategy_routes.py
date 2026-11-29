"""FastAPI routers for `/api/ai/strategies/**` and `POST /api/strategy-backtest/fibo`."""

from __future__ import annotations

import asyncio
import logging
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, Query

from wiib_common.auth import get_current_user_id, require_admin
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.market import WATCH_SYMBOLS, normalize_symbol
from wiib_common.schemas import CamelModel, Result
from wiib_quant.backtest.engine import (
    BacktestOrchestrator,
    BacktestResult,
    BacktestSetupException,
    BacktestTrade,
    StrategyKlineBacktestEngine,
)
from wiib_quant.strategy.core import DEFAULT_INTERVAL, StrategyRuntime, StrategySignalState
from wiib_quant.strategy.execution import StrategyAccountService, StrategyAccountView
from wiib_quant.strategy.protocols import KlineHistoryStoreProtocol, maybe_await

logger = logging.getLogger(__name__)


class ClosePositionRequest(CamelModel):
    position_id: int | None = None


def create_strategy_router(
    strategy_account_service: StrategyAccountService,
    strategy_runtime: StrategyRuntime,
    kline_history_store: KlineHistoryStoreProtocol,
    orchestrator: BacktestOrchestrator,
    messages: MessageCatalog | None = None,
) -> APIRouter:
    """Create the combined strategy account + synchronous FIBO backtest router (4 endpoints)."""
    router = APIRouter(tags=["quant-strategy"])
    catalog = messages or get_message_catalog()
    sys_err = ErrorCode.SYSTEM_ERROR.code

    @router.get("/api/ai/strategies/overview", response_model=Result[list[StrategyAccountView]])
    async def strategies_overview(
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[list[StrategyAccountView]]:
        return Result.ok(await strategy_account_service.overview())

    @router.get("/api/ai/strategies/signals", response_model=Result[list[StrategySignalState]])
    async def strategies_signals(
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[list[StrategySignalState]]:
        return Result.ok(await strategy_runtime.signal_states())

    @router.post("/api/ai/strategies/{strategy_id}/close", response_model=Result[None])
    async def close_strategy_position(
        strategy_id: str,
        request: ClosePositionRequest | None = None,
        _admin_id: int = Depends(require_admin),
    ) -> Result[None]:
        if request is None or request.position_id is None:
            return Result.fail(sys_err, catalog.get("quant.strategy.positionIdRequired"))
        try:
            await strategy_account_service.close_position(strategy_id, request.position_id)
            return Result.ok(None)
        except BizException:
            raise
        except Exception as exc:
            logger.error("[StrategyAccount] close failed strategyId=%s posId=%s", strategy_id, request.position_id, exc_info=exc)
            return Result.fail(
                sys_err,
                catalog.get("quant.strategy.closeFailed", vars={"reason": str(exc)}),
            )

    @router.post("/api/strategy-backtest/fibo", response_model=Result[dict[str, Any]])
    async def run_fibo_backtest(
        symbol: str = Query(default="BTCUSDT"),
        days: int = Query(default=730),
        initial_balance: Decimal = Query(default=Decimal("100000"), alias="initialBalance"),
        leverage: int = Query(default=5),
        _admin_id: int = Depends(require_admin),
    ) -> Result[dict[str, Any]]:
        try:
            try:
                normalized = normalize_symbol(symbol)
            except ValueError:
                return Result.fail(sys_err, catalog.get("quant.backtest.fiboSymbolUnsupported"))
            if normalized not in WATCH_SYMBOLS:
                return Result.fail(sys_err, catalog.get("quant.backtest.fiboSymbolUnsupported"))
            if days <= 0 or leverage <= 0:
                return Result.fail(sys_err, catalog.get("quant.backtest.daysLeverageInvalid"))

            latest_close_time = await maybe_await(
                kline_history_store.latest_close_time(normalized, DEFAULT_INTERVAL)
            )
            if latest_close_time is None:
                return Result.fail(
                    sys_err,
                    catalog.get("quant.backtest.noRecentKline", vars={"symbol": normalized}),
                )

            to_ms = latest_close_time
            trading_start_ms = to_ms - days * 86_400_000
            from_ms = trading_start_ms - orchestrator.warmup_ms("FIBO")

            prepared = await orchestrator.prepare("FIBO", normalized, trading_start_ms, to_ms)
            engine = StrategyKlineBacktestEngine(
                prepared.strategy,
                normalized,
                prepared.bars,
                initial_balance,
                leverage,
                prepared.warmup_bars,
                trading_start_ms,
                None,
            )
            res = await asyncio.to_thread(engine.run)
            return Result.ok(
                _fibo_response(
                    normalized,
                    days,
                    leverage,
                    from_ms,
                    trading_start_ms,
                    to_ms,
                    len(prepared.bars),
                    prepared.warmup_bars,
                    res,
                )
            )
        except BacktestSetupException as exc:
            return Result.fail(sys_err, catalog.get(exc.msg_key, vars=exc.vars))
        except Exception as exc:
            logger.error("[StrategyBacktest] fibo failed", exc_info=exc)
            return Result.fail(
                sys_err,
                catalog.get("quant.backtest.fiboFailed", vars={"reason": str(exc)}),
            )

    return router


def _fibo_response(
    symbol: str,
    days: int,
    leverage: int,
    from_ms: int,
    trading_start_ms: int,
    latest_close_time: int,
    bars: int,
    warmup_bars: int,
    result: BacktestResult,
) -> dict[str, Any]:
    return {
        "strategy": "FIBO",
        "symbol": symbol,
        "days": days,
        "leverage": leverage,
        "fromMs": from_ms,
        "tradingStartMs": trading_start_ms,
        "latestCloseTime": latest_close_time,
        "bars": bars,
        "warmupBars": warmup_bars,
        "summary": result.summary_dict(),
        "trades": [_trade_row(t) for t in result.trades[:200]],
    }


def _trade_row(t: BacktestTrade) -> dict[str, Any]:
    return {
        "openTime": t.open_time.isoformat(),
        "closeTime": t.close_time.isoformat(),
        "side": t.side,
        "entryPrice": float(t.entry_price),
        "exitPrice": float(t.exit_price),
        "quantity": float(t.quantity),
        "leverage": t.leverage,
        "pnl": float(t.pnl),
        "fee": float(t.fee),
        "rMultiple": float(t.r_multiple) if t.r_multiple is not None else None,
        "exitReason": t.exit_reason,
    }
