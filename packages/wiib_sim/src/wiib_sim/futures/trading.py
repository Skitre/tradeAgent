"""Perpetual futures trading, margin/leverage adjustment, and query services.

Exact parity with:
- `FuturesTradingServiceImpl.java`
- `FuturesMarginServiceImpl.java`
- `FuturesQueryServiceImpl.java`
"""

from __future__ import annotations

import logging
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from wiib_common.enums import (
    ErrorCode,
    LedgerBizType,
    MarginMode,
    OrderStatus,
    OrderType,
    PositionSide,
)
from wiib_common.exceptions import BizException
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.market.symbols import round2, round2_ceil, round4
from wiib_common.redis_client import CacheService
from wiib_common.schemas import (
    FuturesAddMarginRequest,
    FuturesAdjustLeverageRequest,
    FuturesOrderProtectionRequest,
    FuturesOrderResponse,
    FuturesPositionDTO,
    FuturesReduceMarginRequest,
    PageResult,
    PositionHistoryDTO,
    SlTpItem,
)
from wiib_sim.futures.brackets import FuturesLeverageBracketRegistry
from wiib_sim.futures.cross_margin import CrossMarginService
from wiib_sim.futures.helpers import ClosedPositionCleanup, FuturesPrices
from wiib_sim.futures.locks import FairLockRegistry
from wiib_sim.futures.models import (
    CloseAllResult,
    ForceOrderDTO,
    FuturesClosePayload,
    FuturesConfig,
    FuturesOpenPayload,
    FuturesOrderRow,
    FuturesPositionRow,
    ReverseResult,
    TxHooks,
    build_order_response,
    build_stop_losses,
    build_take_profits,
    calculate_pnl,
    close_fill,
    decimal_scale,
    merge_sl_list,
    merge_tp_list,
    normalize_leverage,
    normalize_margin_mode,
    now_ms,
    require_open,
    target_margin,
    validate_leverage,
    validate_open_request,
    validate_symbol_consistency,
    weighted_avg_entry,
)
from wiib_sim.futures.position_index import FuturesPositionIndexService
from wiib_sim.futures.protocols import (
    AtomicLedgerRepoProtocol,
    BookFillPricerProtocol,
    LedgerMeta,
    LimitOrderIndexProtocol,
    TradeFilterRegistryProtocol,
)
from wiib_sim.futures.settlement import FuturesRiskService

logger = logging.getLogger(__name__)

_ZERO = Decimal("0")
_HUNDRED = Decimal("100")

__all__ = [
    "ClosedPositionCleanup",
    "FuturesMarginService",
    "FuturesPrices",
    "FuturesQueryService",
    "FuturesTradingService",
]


class FuturesTradingService:
    """Open/merge, close, close-all, reverse, cancel, and limit protection updates."""

    def __init__(
        self,
        repo: Any,
        ledger_repo: AtomicLedgerRepoProtocol,
        lock_registry: FairLockRegistry,
        cache: CacheService,
        position_index: FuturesPositionIndexService,
        bracket_registry: FuturesLeverageBracketRegistry,
        cross_margin: CrossMarginService,
        filter_registry: TradeFilterRegistryProtocol,
        risk_service: FuturesRiskService,
        fill_pricer: BookFillPricerProtocol,
        prices: FuturesPrices,
        limit_index: LimitOrderIndexProtocol,
        cleanup: ClosedPositionCleanup,
        *,
        config: FuturesConfig | None = None,
        messages: MessageCatalog | None = None,
        now_ms_fn: Any | None = None,
    ) -> None:
        self.repo = repo
        self.ledger_repo = ledger_repo
        self.lock_registry = lock_registry
        self.cache = cache
        self.position_index = position_index
        self.bracket_registry = bracket_registry
        self.cross_margin = cross_margin
        self.filter_registry = filter_registry
        self.risk_service = risk_service
        self.fill_pricer = fill_pricer
        self.prices = prices
        self.limit_index = limit_index
        self.cleanup = cleanup
        self.config = config or FuturesConfig()
        self.messages = messages or get_message_catalog()
        self._now_ms = now_ms_fn or now_ms

    # ==================== Open / Merge ====================

    async def open_position(self, user_id: int, request: FuturesOpenPayload | Any) -> FuturesOrderResponse:
        validate_open_request(request)
        sym_key = FairLockRegistry.symbol_key(user_id, request.symbol)
        async with self.lock_registry.user_lock(sym_key):
            existing = await self.repo.select_open_positions(user_id=user_id, symbol=request.symbol)
            same_side = next((p for p in existing if p.side == request.side), None)
            if same_side is None:
                async with self.repo.tx() as conn:
                    return await self._do_open_position(conn, user_id, request)
            async with (
                self.lock_registry.user_lock(FairLockRegistry.position_key(same_side.id)),
                self.repo.tx() as conn,
            ):
                return await self._do_open_position(conn, user_id, request)

    async def _do_open_position(self, conn: Any, user_id: int, request: Any) -> FuturesOrderResponse:
        await self._get_and_validate_user(conn, user_id)

        leverage = normalize_leverage(request.leverage, self.config.max_leverage)
        margin_mode = normalize_margin_mode(request.margin_mode)

        existing = await self.repo.select_open_positions(user_id=user_id, symbol=request.symbol, conn=conn)
        validate_symbol_consistency(existing, margin_mode, leverage)
        same_side = next((p for p in existing if p.side == request.side), None)

        buy = request.side == PositionSide.LONG.value
        limit_price: Decimal | None = None
        qty = Decimal(request.quantity)

        if request.order_type == OrderType.MARKET.value:
            price = await self.fill_pricer.futures(
                request.symbol,
                buy,
                qty,
                await self.prices.fresh(request.symbol),
            )
        else:
            limit_price = request.limit_price
            self.config.validate_limit_price(limit_price, await self.prices.mark(request.symbol))
            assert limit_price is not None
            take_price = await self.fill_pricer.futures_within_limit(
                request.symbol,
                buy,
                qty,
                limit_price,
                await self.prices.fresh(request.symbol),
            )
            if take_price is None:
                self.filter_registry.validate_futures_order(request.symbol, qty, limit_price)
                bracket_qty = same_side.quantity + qty if same_side is not None else qty
                self._validate_leverage_by_bracket(request.symbol, leverage, limit_price * bracket_qty)
                return await self._create_limit_open_order(conn, user_id, request, leverage, margin_mode)
            price = take_price

        self.filter_registry.validate_futures_order(request.symbol, qty, price)
        if same_side is not None:
            return await self._merge_now(conn, user_id, same_side, request, price, limit_price)
        self._validate_leverage_by_bracket(request.symbol, leverage, price * qty)
        return await self._open_now(conn, user_id, request, price, leverage, margin_mode, limit_price)

    async def _merge_now(
        self,
        conn: Any,
        user_id: int,
        position: FuturesPositionRow,
        request: Any,
        price: Decimal,
        limit_price: Decimal | None,
    ) -> FuturesOrderResponse:
        add_qty = Decimal(request.quantity)
        leverage = position.leverage
        old_qty = position.quantity
        new_qty = old_qty + add_qty

        self._validate_leverage_by_bracket(position.symbol, leverage, price * new_qty)

        add_sl = build_stop_losses(request.stop_losses, position.side, price, add_qty, created_at_ms=self._now_ms())
        add_tp = build_take_profits(request.take_profits, position.side, price, add_qty, created_at_ms=self._now_ms())
        merged_sl = merge_sl_list(position.stop_losses, add_sl, old_qty, position.side)
        merged_tp = merge_tp_list(position.take_profits, add_tp, old_qty, position.side)

        add_value = round2(price * add_qty)
        add_margin = round2_ceil(add_value / Decimal(leverage))
        commission = self.config.calculate_commission(add_value, is_close=False, is_taker=True)
        total_cost = add_margin + commission

        if position.is_cross:
            await self.cross_margin.assert_can_afford(conn, user_id, total_cost)
            await self.ledger_repo.atomic_settle_balance(
                conn,
                user_id,
                -commission,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_OPEN_FEE,
                    ref_type="POSITION",
                    ref_id=position.id,
                    symbol=position.symbol,
                ),
            )
        else:
            await self.cross_margin.assert_can_afford(conn, user_id, total_cost)
            after = await self.ledger_repo.atomic_deduct_balance(
                conn,
                user_id,
                total_cost,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_OPEN_MARGIN,
                    ref_type="POSITION",
                    ref_id=position.id,
                    symbol=position.symbol,
                ),
            )
            if after is None:
                raise BizException(ErrorCode.FUTURES_INSUFFICIENT_BALANCE)

        new_entry = weighted_avg_entry(position.entry_price, old_qty, price, add_qty)
        affected = await self.repo.atomic_increase_position(
            position.id,
            new_entry,
            add_qty,
            add_margin,
            conn=conn,
        )
        if affected == 0:
            raise BizException(ErrorCode.FUTURES_POSITION_CLOSED)

        if merged_sl is not None:
            await self.repo.update_stop_losses(position.id, merged_sl, conn=conn)
        if merged_tp is not None:
            await self.repo.update_take_profits(position.id, merged_tp, conn=conn)

        await self.position_index.sync_protection_index(position, merged_sl, merged_tp)
        if not position.is_cross:
            new_margin = position.margin + add_margin
            liq_price = self.position_index.calc_static_liq_price(
                position.symbol,
                position.side,
                new_entry,
                new_margin,
                new_qty,
            )
            await self.position_index.update_liquidation_price(position.id, position.symbol, position.side, liq_price)
        else:
            await self.cross_margin.refresh_user_index(user_id)

        order = FuturesOrderRow(
            id=0,
            user_id=user_id,
            position_id=position.id,
            symbol=position.symbol,
            order_side="OPEN_LONG" if position.side == PositionSide.LONG.value else "OPEN_SHORT",
            order_type=OrderType.MARKET.value if limit_price is None else OrderType.LIMIT.value,
            margin_mode=position.margin_mode or MarginMode.ISOLATED.value,
            quantity=add_qty,
            leverage=leverage,
            limit_price=limit_price,
            filled_price=price,
            filled_amount=add_value,
            margin_amount=add_margin,
            commission=commission,
            status=OrderStatus.FILLED.value,
            group_id=request.group_id,
        )
        await self.repo.insert_order(order, conn=conn)
        return build_order_response(order)

    async def _open_now(
        self,
        conn: Any,
        user_id: int,
        request: Any,
        price: Decimal,
        leverage: int,
        margin_mode: str,
        limit_price: Decimal | None,
    ) -> FuturesOrderResponse:
        qty = Decimal(request.quantity)
        position_value = round2(price * qty)
        margin = round2_ceil(position_value / Decimal(leverage))
        commission = self.config.calculate_commission(position_value, is_close=False, is_taker=True)
        total_cost = margin + commission

        # Validate attached SL/TP before touching balances
        sls = build_stop_losses(request.stop_losses, request.side, price, qty, created_at_ms=self._now_ms())
        tps = build_take_profits(request.take_profits, request.side, price, qty, created_at_ms=self._now_ms())

        if margin_mode == MarginMode.CROSS.value:
            await self.cross_margin.assert_can_afford(conn, user_id, total_cost)
            await self.ledger_repo.atomic_settle_balance(
                conn,
                user_id,
                -commission,
                LedgerMeta(biz_type=LedgerBizType.FUTURES_OPEN_FEE, symbol=request.symbol),
            )
        else:
            await self.cross_margin.assert_can_afford(conn, user_id, total_cost)
            user = await self.repo.select_user_by_id(user_id, conn=conn)
            if user is None:
                raise BizException(ErrorCode.USER_NOT_FOUND)
            if user.balance + self.config.balance_tolerance < total_cost:
                raise BizException(ErrorCode.FUTURES_INSUFFICIENT_BALANCE)
            after = await self.ledger_repo.atomic_deduct_balance(
                conn,
                user_id,
                total_cost,
                LedgerMeta(biz_type=LedgerBizType.FUTURES_OPEN_MARGIN, symbol=request.symbol),
            )
            if after is None:
                raise BizException(ErrorCode.FUTURES_INSUFFICIENT_BALANCE)

        pos = FuturesPositionRow(
            id=0,
            user_id=user_id,
            symbol=request.symbol,
            side=request.side,
            margin_mode=margin_mode,
            leverage=leverage,
            quantity=qty,
            entry_price=price,
            margin=margin,
            funding_fee_total=_ZERO,
            stop_losses=sls,
            take_profits=tps,
            status="OPEN",
            memo=request.memo,
        )
        await self.repo.insert_position(pos, conn=conn)

        order = FuturesOrderRow(
            id=0,
            user_id=user_id,
            position_id=pos.id,
            symbol=request.symbol,
            order_side="OPEN_LONG" if request.side == PositionSide.LONG.value else "OPEN_SHORT",
            order_type=OrderType.MARKET.value if limit_price is None else OrderType.LIMIT.value,
            margin_mode=margin_mode,
            quantity=qty,
            leverage=leverage,
            limit_price=limit_price,
            filled_price=price,
            filled_amount=position_value,
            margin_amount=margin,
            commission=commission,
            status=OrderStatus.FILLED.value,
            group_id=request.group_id,
        )
        await self.repo.insert_order(order, conn=conn)

        await self.position_index.register_position_index(pos)
        if pos.is_cross:
            await self.cross_margin.refresh_user_index(user_id)
        return build_order_response(order)

    async def _create_limit_open_order(
        self,
        conn: Any,
        user_id: int,
        request: Any,
        leverage: int,
        margin_mode: str,
    ) -> FuturesOrderResponse:
        assert request.limit_price is not None
        limit_price = Decimal(request.limit_price)
        qty = Decimal(request.quantity)
        position_value = round2(limit_price * qty)
        margin = round2_ceil(position_value / Decimal(leverage))
        order_side = "OPEN_LONG" if request.side == PositionSide.LONG.value else "OPEN_SHORT"
        commission = self.config.calculate_commission(position_value, is_close=False, is_taker=False)
        frozen_amount = margin + commission

        sls = build_stop_losses(request.stop_losses, request.side, limit_price, qty, created_at_ms=self._now_ms())
        tps = build_take_profits(request.take_profits, request.side, limit_price, qty, created_at_ms=self._now_ms())

        if margin_mode == MarginMode.CROSS.value:
            await self.cross_margin.assert_can_afford(conn, user_id, frozen_amount)
        else:
            await self.cross_margin.assert_can_afford(conn, user_id, frozen_amount)
            frozen = await self.ledger_repo.atomic_freeze_balance(
                conn,
                user_id,
                frozen_amount,
                LedgerMeta(biz_type=LedgerBizType.FUTURES_LIMIT_FREEZE, symbol=request.symbol),
            )
            if frozen is None:
                raise BizException(ErrorCode.FUTURES_INSUFFICIENT_BALANCE)

        order = FuturesOrderRow(
            id=0,
            user_id=user_id,
            symbol=request.symbol,
            order_side=order_side,
            order_type=OrderType.LIMIT.value,
            margin_mode=margin_mode,
            quantity=qty,
            leverage=leverage,
            limit_price=limit_price,
            frozen_amount=frozen_amount,
            commission=commission,
            status=OrderStatus.PENDING.value,
            group_id=request.group_id,
            stop_losses=sls,
            take_profits=tps,
        )
        await self.repo.insert_order(order, conn=conn)

        async def _index() -> None:
            await self.limit_index.add_futures(order)

        await TxHooks.run_after_commit(_index)
        return build_order_response(order)

    # ==================== Close, Close-All, Reverse ====================

    async def close_position(self, user_id: int, request: FuturesClosePayload | Any) -> FuturesOrderResponse:
        async with (
            self.lock_registry.user_lock(FairLockRegistry.position_key(request.position_id)),
            self.repo.tx() as conn,
        ):
            return await self._do_close_position(conn, user_id, request)

    async def _do_close_position(self, conn: Any, user_id: int, request: Any) -> FuturesOrderResponse:
        position = require_open(await self.repo.select_position_by_id(request.position_id, conn=conn), user_id)
        close_qty = position.quantity if request.quantity is None else Decimal(request.quantity)
        if close_qty <= _ZERO or close_qty > position.quantity:
            raise BizException(ErrorCode.FUTURES_INVALID_QUANTITY)

        self.filter_registry.validate_futures_close(position.symbol, close_qty, position.quantity)

        buy = position.side == PositionSide.SHORT.value
        limit_price: Decimal | None = None
        price: Decimal | None = None

        if request.order_type != OrderType.MARKET.value:
            limit_price = request.limit_price
            self.config.validate_limit_price(limit_price, await self.prices.mark(position.symbol))
            assert limit_price is not None
            price = await self.fill_pricer.futures_within_limit(
                position.symbol,
                buy,
                close_qty,
                limit_price,
                await self.prices.fresh(position.symbol),
            )
            if price is None:
                return await self._create_limit_close_order(conn, user_id, position, close_qty, limit_price)

        if position.is_cross:
            if (await self.cross_margin.snapshot(user_id, conn=conn)).liquidatable:
                raise BizException(ErrorCode.FUTURES_LIQUIDATING)
        else:
            mark = await self.cache.get_mark_price(position.symbol)
            if mark is not None:
                liquidated = await self.risk_service.liquidate_if_reached(conn, position, mark)
                if liquidated is not None:
                    return build_order_response(liquidated)

        if limit_price is None:
            price = await self.fill_pricer.futures(
                position.symbol,
                buy,
                close_qty,
                await self.prices.latest(position.symbol),
            )
        assert price is not None
        return await self._close_now(conn, user_id, position, close_qty, price, limit_price)

    async def close_all_positions(self, user_id: int) -> CloseAllResult:
        positions = await self.repo.select_open_positions(user_id=user_id)
        closed = 0
        failures: list[str] = []
        for pos in positions:
            try:
                await self.close_position(
                    user_id,
                    FuturesClosePayload(position_id=pos.id, quantity=None, order_type=OrderType.MARKET.value),
                )
                closed += 1
            except Exception as exc:
                logger.warning("Close-all failed userId=%s posId=%s symbol=%s err=%s", user_id, pos.id, pos.symbol, exc)
                failures.append(f"{pos.symbol}#{pos.id}: {exc}")
        return CloseAllResult(closed_count=closed, failures=failures)

    async def reverse_position(self, user_id: int, position_id: int) -> ReverseResult:
        closed = await self.close_position(
            user_id,
            FuturesClosePayload(position_id=position_id, quantity=None, order_type=OrderType.MARKET.value),
        )
        if closed.status == OrderStatus.LIQUIDATED.value:
            return ReverseResult(
                closed=closed,
                opened=None,
                open_error=BizException(ErrorCode.FUTURES_LIQUIDATED).render(self.messages),
            )

        open_req = FuturesOpenPayload(
            symbol=closed.symbol,
            side=PositionSide.SHORT.value if closed.order_side == "CLOSE_LONG" else PositionSide.LONG.value,
            margin_mode=closed.margin_mode,
            quantity=closed.quantity,
            leverage=closed.leverage,
            order_type=OrderType.MARKET.value,
        )
        try:
            opened = await self.open_position(user_id, open_req)
            return ReverseResult(closed=closed, opened=opened, open_error=None)
        except Exception as exc:
            logger.warning(
                "Reverse open leg failed userId=%s posId=%s symbol=%s err=%s",
                user_id,
                position_id,
                closed.symbol,
                exc,
            )
            why = exc.render(self.messages) if isinstance(exc, BizException) else str(exc)
            return ReverseResult(closed=closed, opened=None, open_error=why)

    async def _close_now(
        self,
        conn: Any,
        user_id: int,
        position: FuturesPositionRow,
        close_qty: Decimal,
        price: Decimal,
        limit_price: Decimal | None,
    ) -> FuturesOrderResponse:
        is_full_close = close_qty == position.quantity
        margin_part = (
            position.margin
            if is_full_close
            else (position.margin * close_qty / position.quantity).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        )
        fill = close_fill(position, price, close_qty, margin_part, self.config, is_taker=True)
        close_value = fill.value(close_qty)

        if is_full_close:
            affected = await self.repo.cas_close_position(
                position.id,
                "CLOSED",
                fill.price,
                fill.pnl,
                conn=conn,
            )
            if affected == 0:
                raise BizException(ErrorCode.FUTURES_POSITION_CLOSED)
            await self.cleanup.run(conn, position)
        else:
            affected = await self.repo.atomic_partial_close(position.id, close_qty, margin_part, conn=conn)
            if affected == 0:
                raise BizException(ErrorCode.FUTURES_POSITION_CLOSED)
            if not position.is_cross:
                new_qty = position.quantity - close_qty
                new_margin = position.margin - margin_part
                liq_price = self.position_index.calc_static_liq_price(
                    position.symbol,
                    position.side,
                    position.entry_price,
                    new_margin,
                    new_qty,
                )
                await self.position_index.update_liquidation_price(
                    position.id, position.symbol, position.side, liq_price
                )

        if position.is_cross:
            await self.cross_margin.settle(
                conn,
                user_id,
                fill.pnl - fill.commission,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_CLOSE_SETTLE,
                    ref_type="POSITION",
                    ref_id=position.id,
                    symbol=position.symbol,
                ),
            )
        else:
            return_amount = fill.left(margin_part)
            if return_amount > _ZERO:
                await self.ledger_repo.atomic_add_balance(
                    conn,
                    user_id,
                    return_amount,
                    LedgerMeta(
                        biz_type=LedgerBizType.FUTURES_CLOSE_SETTLE,
                        ref_type="POSITION",
                        ref_id=position.id,
                        symbol=position.symbol,
                    ),
                )

        order = FuturesOrderRow(
            id=0,
            user_id=user_id,
            position_id=position.id,
            symbol=position.symbol,
            order_side="CLOSE_LONG" if position.side == PositionSide.LONG.value else "CLOSE_SHORT",
            order_type=OrderType.MARKET.value if limit_price is None else OrderType.LIMIT.value,
            margin_mode=position.margin_mode or MarginMode.ISOLATED.value,
            quantity=close_qty,
            leverage=position.leverage,
            limit_price=limit_price,
            filled_price=fill.price,
            filled_amount=close_value,
            commission=fill.commission,
            realized_pnl=fill.pnl,
            status=OrderStatus.FILLED.value,
        )
        await self.repo.insert_order(order, conn=conn)
        return build_order_response(order)

    async def _create_limit_close_order(
        self,
        conn: Any,
        user_id: int,
        position: FuturesPositionRow,
        close_qty: Decimal,
        limit_price: Decimal,
    ) -> FuturesOrderResponse:
        pending_closes = await self.repo.select_pending_close_orders(user_id, position.id, conn=conn)
        pending_close_qty = sum((o.quantity for o in pending_closes), _ZERO)
        if close_qty > (position.quantity - pending_close_qty):
            raise BizException(ErrorCode.FUTURES_INVALID_QUANTITY)

        order_side = "CLOSE_LONG" if position.side == PositionSide.LONG.value else "CLOSE_SHORT"
        close_value = round2(limit_price * close_qty)
        commission = self.config.calculate_commission(close_value, is_close=True, is_taker=False)

        order = FuturesOrderRow(
            id=0,
            user_id=user_id,
            position_id=position.id,
            symbol=position.symbol,
            order_side=order_side,
            order_type=OrderType.LIMIT.value,
            margin_mode=position.margin_mode or MarginMode.ISOLATED.value,
            quantity=close_qty,
            leverage=position.leverage,
            limit_price=limit_price,
            commission=commission,
            status=OrderStatus.PENDING.value,
        )
        await self.repo.insert_order(order, conn=conn)

        async def _index() -> None:
            await self.limit_index.add_futures(order)

        await TxHooks.run_after_commit(_index)
        return build_order_response(order)

    # ==================== Cancel & Limit Protection ====================

    async def cancel_order(self, user_id: int, order_id: int) -> FuturesOrderResponse:
        async with self.repo.tx() as conn:
            order = await self._do_cancel_order(conn, user_id, order_id)
        await self.limit_index.remove_futures(order)
        return build_order_response(order)

    async def _do_cancel_order(self, conn: Any, user_id: int, order_id: int) -> FuturesOrderRow:
        order = await self.repo.select_order_by_id(order_id, conn=conn)
        if order is None or order.user_id != user_id:
            raise BizException(ErrorCode.ORDER_NOT_FOUND)
        if order.status != OrderStatus.PENDING.value:
            raise BizException(ErrorCode.ORDER_CANNOT_CANCEL)

        affected = await self.repo.cas_cancel_order(order_id, OrderStatus.PENDING.value, "USER", conn=conn)
        if affected == 0:
            raise BizException(ErrorCode.ORDER_CANNOT_CANCEL)

        if (
            not order.order_side.startswith("CLOSE")
            and order.margin_mode != MarginMode.CROSS.value
            and order.frozen_amount is not None
            and order.frozen_amount > _ZERO
        ):
            await self.ledger_repo.atomic_unfreeze_balance(
                conn,
                user_id,
                order.frozen_amount,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_LIMIT_UNFREEZE,
                    ref_type="FUTURES_ORDER",
                    ref_id=order.id,
                    symbol=order.symbol,
                ),
            )

        order.status = OrderStatus.CANCELLED.value
        order.cancel_reason = "USER"
        order.updated_at = datetime.now()
        return order

    async def set_order_protection(
        self,
        user_id: int,
        order_id: int,
        request: FuturesOrderProtectionRequest,
    ) -> None:
        order = await self.repo.select_order_by_id(order_id)
        if order is None or order.user_id != user_id:
            raise BizException(ErrorCode.ORDER_NOT_FOUND)
        if (
            order.status != OrderStatus.PENDING.value
            or order.order_type != OrderType.LIMIT.value
            or order.order_side not in ("OPEN_LONG", "OPEN_SHORT")
        ):
            raise BizException(ErrorCode.ORDER_NOT_PENDING)

        assert order.limit_price is not None
        side = order.order_side[5:]
        sls: list[SlTpItem] | None
        if request.stop_losses is None:
            sls = None
        elif not request.stop_losses:
            sls = []
        else:
            sls = build_stop_losses(request.stop_losses, side, order.limit_price, order.quantity)

        tps: list[SlTpItem] | None
        if request.take_profits is None:
            tps = None
        elif not request.take_profits:
            tps = []
        else:
            tps = build_take_profits(request.take_profits, side, order.limit_price, order.quantity)

        affected = await self.repo.update_pending_protection(user_id, order_id, sls, tps)
        if affected == 0:
            raise BizException(ErrorCode.ORDER_NOT_PENDING)

    # ==================== Helpers ====================

    def _validate_leverage_by_bracket(self, symbol: str, leverage: int, notional: Decimal) -> None:
        validate_leverage(symbol, leverage, self.bracket_registry.get_effective_max_leverage(symbol, notional))

    async def _get_and_validate_user(self, conn: Any, user_id: int) -> Any:
        user = await self.repo.select_user_by_id(user_id, conn=conn)
        if user is None:
            raise BizException(ErrorCode.USER_NOT_FOUND)
        if user.is_bankrupt:
            raise BizException(ErrorCode.USER_BANKRUPT)
        return user


class FuturesMarginService:
    """Isolated margin add/reduce and symbol-wide leverage adjustment (isolated up-only, cross bidirectional)."""

    def __init__(
        self,
        repo: Any,
        ledger_repo: AtomicLedgerRepoProtocol,
        lock_registry: FairLockRegistry,
        position_index: FuturesPositionIndexService,
        bracket_registry: FuturesLeverageBracketRegistry,
        cross_margin: CrossMarginService,
        prices: FuturesPrices,
        *,
        config: FuturesConfig | None = None,
    ) -> None:
        self.repo = repo
        self.ledger_repo = ledger_repo
        self.lock_registry = lock_registry
        self.position_index = position_index
        self.bracket_registry = bracket_registry
        self.cross_margin = cross_margin
        self.prices = prices
        self.config = config or FuturesConfig()

    async def add_margin(self, user_id: int, request: FuturesAddMarginRequest) -> None:
        async with (
            self.lock_registry.user_lock(FairLockRegistry.position_key(request.position_id)),
            self.repo.tx() as conn,
        ):
            await self._do_add_margin(conn, user_id, request)

    async def _do_add_margin(self, conn: Any, user_id: int, request: FuturesAddMarginRequest) -> None:
        position = require_open(await self.repo.select_position_by_id(request.position_id, conn=conn), user_id)
        if position.is_cross:
            raise BizException(ErrorCode.FUTURES_CROSS_MARGIN_ADJUST)

        amount = request.amount
        if amount is None or amount <= _ZERO or decimal_scale(amount) > 2:
            raise BizException(ErrorCode.PARAM_ERROR)

        await self.cross_margin.assert_can_afford(conn, user_id, amount)
        after = await self.ledger_repo.atomic_deduct_balance(
            conn,
            user_id,
            amount,
            LedgerMeta(
                biz_type=LedgerBizType.FUTURES_ADD_MARGIN,
                ref_type="POSITION",
                ref_id=position.id,
                symbol=position.symbol,
            ),
        )
        if after is None:
            raise BizException(ErrorCode.FUTURES_INSUFFICIENT_BALANCE)

        affected = await self.repo.atomic_add_margin(position.id, amount, conn=conn)
        if affected == 0:
            raise BizException(ErrorCode.FUTURES_POSITION_CLOSED)

        new_margin = position.margin + amount
        liq_price = self.position_index.calc_static_liq_price(
            position.symbol,
            position.side,
            position.entry_price,
            new_margin,
            position.quantity,
        )
        await self.position_index.update_liquidation_price(position.id, position.symbol, position.side, liq_price)

    async def reduce_margin(self, user_id: int, request: FuturesReduceMarginRequest) -> None:
        async with (
            self.lock_registry.user_lock(FairLockRegistry.position_key(request.position_id)),
            self.repo.tx() as conn,
        ):
            await self._do_reduce_margin(conn, user_id, request)

    async def _do_reduce_margin(self, conn: Any, user_id: int, request: FuturesReduceMarginRequest) -> None:
        position = require_open(await self.repo.select_position_by_id(request.position_id, conn=conn), user_id)
        if position.is_cross:
            raise BizException(ErrorCode.FUTURES_CROSS_MARGIN_ADJUST)

        amount = request.amount
        if amount is None or amount <= _ZERO or decimal_scale(amount) > 2:
            raise BizException(ErrorCode.PARAM_ERROR)

        new_margin = position.margin - amount
        if new_margin < _ZERO:
            raise BizException(ErrorCode.FUTURES_MARGIN_TOO_LOW)

        mark_price = await self.prices.mark(position.symbol)
        upnl = calculate_pnl(position.side, position.entry_price, mark_price, position.quantity)
        mark_notional = mark_price * position.quantity
        mm = self.bracket_registry.calc_maintenance_margin(position.symbol, mark_notional)
        mark_im = round2_ceil(mark_notional / Decimal(position.leverage))

        # Both independent Binance constraints must hold:
        # (1) new_margin >= MM
        # (2) new_margin + uPnl >= markIM
        if new_margin < mm or (new_margin + upnl) < mark_im:
            raise BizException(ErrorCode.FUTURES_MARGIN_TOO_LOW)

        affected = await self.repo.atomic_reduce_margin(position.id, amount, conn=conn)
        if affected == 0:
            raise BizException(ErrorCode.FUTURES_MARGIN_TOO_LOW)

        credited = await self.ledger_repo.atomic_add_balance(
            conn,
            user_id,
            amount,
            LedgerMeta(
                biz_type=LedgerBizType.FUTURES_REDUCE_MARGIN,
                ref_type="POSITION",
                ref_id=position.id,
                symbol=position.symbol,
            ),
        )
        if credited is None:
            raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)

        liq_price = self.position_index.calc_static_liq_price(
            position.symbol,
            position.side,
            position.entry_price,
            new_margin,
            position.quantity,
        )
        await self.position_index.update_liquidation_price(position.id, position.symbol, position.side, liq_price)

    async def adjust_leverage(self, user_id: int, request: FuturesAdjustLeverageRequest) -> None:
        if not request.symbol or not request.symbol.strip():
            raise BizException(ErrorCode.CRYPTO_SYMBOL_INVALID)

        sym_key = FairLockRegistry.symbol_key(user_id, request.symbol)
        async with self.lock_registry.user_lock(sym_key):
            positions = await self.repo.select_open_positions(
                user_id=user_id,
                symbol=request.symbol,
                order_by="id ASC",
            )
            if not positions:
                raise BizException(ErrorCode.FUTURES_POSITION_NOT_FOUND)

            pos_leases = []
            try:
                for p in positions:
                    lease = self.lock_registry.try_lock_as_user(FairLockRegistry.position_key(p.id))
                    pos_leases.append(self.lock_registry.held(lease))
                async with self.repo.tx() as conn:
                    await self._do_adjust_leverage(conn, user_id, request)
            finally:
                for lease in reversed(pos_leases):
                    lease.release()

    async def _do_adjust_leverage(self, conn: Any, user_id: int, request: FuturesAdjustLeverageRequest) -> None:
        positions = await self.repo.select_open_positions(
            user_id=user_id,
            symbol=request.symbol,
            order_by="id ASC",
            conn=conn,
        )
        if not positions:
            raise BizException(ErrorCode.FUTURES_POSITION_NOT_FOUND)

        new_leverage = normalize_leverage(request.leverage, self.config.max_leverage)
        if all(p.leverage == new_leverage for p in positions):
            return

        mark_price = await self.prices.mark(request.symbol)

        for p in positions:
            max_allowed = self.bracket_registry.get_effective_max_leverage(p.symbol, mark_price * p.quantity)
            validate_leverage(p.symbol, new_leverage, max_allowed)
            if not p.is_cross and new_leverage < p.leverage:
                raise BizException(ErrorCode.FUTURES_LEVERAGE_ONLY_UP)

        cross_delta = _ZERO
        for p in positions:
            if p.is_cross:
                cross_delta += target_margin(p.entry_price, p.quantity, new_leverage) - p.margin
        if cross_delta > _ZERO:
            await self.cross_margin.assert_can_afford(conn, user_id, cross_delta)

        cross_adjusted = False
        for p in positions:
            if p.is_cross:
                new_margin = target_margin(p.entry_price, p.quantity, new_leverage)
                affected = await self.repo.update_leverage_and_margin(p.id, new_leverage, new_margin, conn=conn)
                if affected == 0:
                    raise BizException(ErrorCode.FUTURES_POSITION_CLOSED)
                cross_adjusted = True
            else:
                await self._adjust_isolated_leverage(conn, user_id, p, new_leverage, mark_price)

        if cross_adjusted:
            await self.cross_margin.refresh_user_index(user_id)

    async def _adjust_isolated_leverage(
        self,
        conn: Any,
        user_id: int,
        position: FuturesPositionRow,
        new_leverage: int,
        mark_price: Decimal,
    ) -> None:
        new_margin = target_margin(position.entry_price, position.quantity, new_leverage)
        release = position.margin - new_margin
        if release > _ZERO:
            upnl = calculate_pnl(position.side, position.entry_price, mark_price, position.quantity)
            mark_notional = mark_price * position.quantity
            mm = self.bracket_registry.calc_maintenance_margin(position.symbol, mark_notional)
            mark_im = round2_ceil(mark_notional / Decimal(new_leverage))
            if new_margin < mm or (new_margin + upnl) < mark_im:
                raise BizException(ErrorCode.FUTURES_MARGIN_TOO_LOW)

            affected = await self.repo.update_leverage_and_margin(position.id, new_leverage, new_margin, conn=conn)
            if affected == 0:
                raise BizException(ErrorCode.FUTURES_POSITION_CLOSED)
            await self.ledger_repo.atomic_add_balance(
                conn,
                user_id,
                release,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_LEVERAGE_RELEASE,
                    ref_type="POSITION",
                    ref_id=position.id,
                    symbol=position.symbol,
                ),
            )
            liq_price = self.position_index.calc_static_liq_price(
                position.symbol,
                position.side,
                position.entry_price,
                new_margin,
                position.quantity,
            )
            await self.position_index.update_liquidation_price(position.id, position.symbol, position.side, liq_price)
        else:
            affected = await self.repo.update_leverage_and_margin(
                position.id,
                new_leverage,
                position.margin,
                conn=conn,
            )
            if affected == 0:
                raise BizException(ErrorCode.FUTURES_POSITION_CLOSED)


class FuturesQueryService:
    """Read-only futures queries for open/closed positions, orders, live feed, history, and force orders."""

    ORDER_PAGE_MAX = 200

    def __init__(
        self,
        repo: Any,
        position_index: FuturesPositionIndexService,
        bracket_registry: FuturesLeverageBracketRegistry,
        cross_margin: CrossMarginService,
        prices: FuturesPrices,
        *,
        config: FuturesConfig | None = None,
    ) -> None:
        self.repo = repo
        self.position_index = position_index
        self.bracket_registry = bracket_registry
        self.cross_margin = cross_margin
        self.prices = prices
        self.config = config or FuturesConfig()

    async def get_user_positions(self, user_id: int, symbol: str | None = None) -> list[FuturesPositionDTO]:
        positions: list[FuturesPositionRow] = await self.repo.select_open_positions(
            user_id=user_id,
            symbol=symbol if symbol else None,
            order_by="created_at DESC",
        )
        if not positions:
            return []

        has_cross = any(p.is_cross for p in positions)
        cross_account = await self.cross_margin.snapshot(user_id) if has_cross else None
        realized_map = await self.repo.sum_realized_pnl_by_position_ids([p.id for p in positions])

        out: list[FuturesPositionDTO] = []
        for pos in positions:
            mark_price = await self.prices.mark(pos.symbol)
            current_price = await self.prices.latest(pos.symbol)
            position_value = round2(mark_price * pos.quantity)
            upnl = calculate_pnl(pos.side, pos.entry_price, mark_price, pos.quantity)
            upnl_pct = round4(upnl / pos.margin) * _HUNDRED if pos.margin > _ZERO else _ZERO
            effective_margin = pos.margin + upnl
            mm = self.bracket_registry.calc_maintenance_margin(pos.symbol, position_value)
            if pos.is_cross and cross_account is not None:
                liq_price = await self.cross_margin.estimate_liq_price(pos, cross_account)
            else:
                liq_price = self.position_index.calc_static_liq_price(
                    pos.symbol,
                    pos.side,
                    pos.entry_price,
                    pos.margin,
                    pos.quantity,
                )
            funding_fee_per_cycle = pos.entry_price * pos.quantity * self.config.funding_rate_estimate

            out.append(
                FuturesPositionDTO(
                    id=pos.id,
                    user_id=pos.user_id,
                    symbol=pos.symbol,
                    side=pos.side,
                    margin_mode=pos.margin_mode or MarginMode.ISOLATED.value,
                    leverage=pos.leverage,
                    quantity=pos.quantity,
                    entry_price=pos.entry_price,
                    margin=pos.margin,
                    funding_fee_total=pos.funding_fee_total,
                    stop_losses=pos.stop_losses,
                    take_profits=pos.take_profits,
                    memo=pos.memo,
                    status=pos.status,
                    closed_price=pos.closed_price,
                    closed_pnl=pos.closed_pnl,
                    created_at=pos.created_at,
                    updated_at=pos.updated_at,
                    realized_pnl=realized_map.get(pos.id, _ZERO),
                    current_price=current_price,
                    mark_price=mark_price,
                    position_value=position_value,
                    unrealized_pnl=upnl,
                    unrealized_pnl_pct=upnl_pct,
                    effective_margin=effective_margin,
                    maintenance_margin=mm,
                    liquidation_price=liq_price,
                    funding_fee_per_cycle=funding_fee_per_cycle,
                )
            )
        return out

    async def get_closed_positions(
        self,
        user_id: int,
        symbol: str | None = None,
        limit: int = 100,
    ) -> list[FuturesPositionDTO]:
        rows: list[FuturesPositionRow] = await self.repo.select_closed_positions(user_id, symbol, limit)
        if not rows:
            return []
        ids = [r.id for r in rows]
        realized_map = await self.repo.sum_realized_pnl_by_position_ids(ids)
        closed_by_map = await self.repo.last_close_status_by_position_ids(ids)
        opened_map = await self.repo.sum_opened_quantity_by_position_ids(ids)

        return [
            FuturesPositionDTO(
                id=pos.id,
                user_id=pos.user_id,
                symbol=pos.symbol,
                side=pos.side,
                margin_mode=pos.margin_mode or MarginMode.ISOLATED.value,
                leverage=pos.leverage,
                quantity=pos.quantity,
                opened_quantity=opened_map.get(pos.id),
                entry_price=pos.entry_price,
                margin=pos.margin,
                funding_fee_total=pos.funding_fee_total,
                stop_losses=pos.stop_losses,
                take_profits=pos.take_profits,
                memo=pos.memo,
                status=pos.status,
                closed_price=pos.closed_price,
                closed_pnl=(
                    None
                    if pos.closed_pnl is None
                    else realized_map.get(pos.id, _ZERO) - pos.funding_fee_total
                ),
                closed_by=closed_by_map.get(pos.id),
                created_at=pos.created_at,
                updated_at=pos.updated_at,
            )
            for pos in rows
        ]

    async def get_order(self, user_id: int, order_id: int) -> FuturesOrderResponse:
        order = await self.repo.select_order_by_id(order_id)
        if order is None or order.user_id != user_id:
            raise BizException(ErrorCode.ORDER_NOT_FOUND)
        return build_order_response(order)

    async def get_pending_orders(self, user_id: int, symbol: str | None = None) -> list[FuturesOrderResponse]:
        orders = await self.repo.select_pending_orders(user_id, symbol if symbol else None)
        return [build_order_response(o) for o in orders]

    async def get_group_orders(self, user_id: int, group_id: str) -> list[FuturesOrderResponse]:
        orders = await self.repo.select_group_orders(user_id, group_id)
        return [build_order_response(o) for o in orders]

    async def get_user_orders(
        self,
        user_id: int,
        status: str | None,
        page_num: int,
        page_size: int,
        symbol: str | None,
    ) -> PageResult[FuturesOrderResponse]:
        safe_page = max(1, page_num)
        safe_size = max(1, min(self.ORDER_PAGE_MAX, page_size))
        rows, total = await self.repo.select_user_orders_page(
            user_id,
            status if status else None,
            symbol if symbol else None,
            safe_page,
            safe_size,
        )
        return PageResult.of([build_order_response(r) for r in rows], total=total, current=safe_page, size=safe_size)

    async def get_latest_orders(self) -> list[FuturesOrderResponse]:
        rows = await self.repo.select_latest_filled_orders(limit=20)
        out: list[FuturesOrderResponse] = []
        for o in rows:
            resp = build_order_response(o)
            resp.user_id = None
            out.append(resp)
        return out

    async def get_position_history(
        self,
        user_id: int,
        symbol: str | None,
        page_num: int,
        page_size: int,
    ) -> PageResult[PositionHistoryDTO]:
        return await self.repo.select_position_history_page(user_id, symbol, page_num, page_size)

    async def get_force_orders(
        self,
        symbol: str | None,
        page_num: int,
        page_size: int,
    ) -> PageResult[ForceOrderDTO]:
        return await self.repo.select_force_orders_page(symbol, page_num, page_size)

    async def get_latest_force_order(self) -> ForceOrderDTO | None:
        return await self.repo.select_latest_force_order()
