"""Unified Crypto Spot + bStock order engine (market/limit buy/sell, leverage, cancel, trigger fill)."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.enums import ErrorCode, LedgerBizType, OrderSide, OrderStatus, OrderType
from wiib_common.exceptions import BizException
from wiib_common.market.depth_cache import DepthStreamCache
from wiib_common.market.symbols import round2, round2_ceil, to_decimal
from wiib_common.redis_client import CacheService, RedisLockUtil
from wiib_common.schemas import CryptoOrderRequest, CryptoOrderResponse, PageResult
from wiib_sim.ledger.atomic_repo import AtomicLedgerRepo, LedgerMeta
from wiib_sim.ledger.margin_service import MarginAccountService
from wiib_sim.ledger.trading_config import TradingConfig
from wiib_sim.spot.book_pricer import BookFillPricer
from wiib_sim.spot.bstock_service import BStockService
from wiib_sim.spot.limit_index import LimitOrderIndex
from wiib_sim.spot.position_service import CryptoPositionService
from wiib_sim.spot.price_tick import PriceTick, TradeHit
from wiib_sim.spot.trade_filters import TradeFilterRegistry

logger = logging.getLogger(__name__)
_ZERO = Decimal("0")

AffordabilityChecker = Callable[[Any, int, Decimal], Awaitable[None]]


def _affected_rows(status: str) -> int:
    try:
        return int(status.split()[-1])
    except Exception:
        return 0


def _row_to_response(row: Mapping[str, Any]) -> CryptoOrderResponse:
    return CryptoOrderResponse(
        order_id=int(row["id"]),
        symbol=str(row["symbol"]),
        order_side=str(row["order_side"]),
        order_type=str(row["order_type"]),
        quantity=to_decimal(row["quantity"]),
        leverage=int(row["leverage"]) if row.get("leverage") is not None else 1,
        limit_price=to_decimal(row["limit_price"]) if row.get("limit_price") is not None else None,
        filled_price=to_decimal(row["filled_price"]) if row.get("filled_price") is not None else None,
        filled_amount=to_decimal(row["filled_amount"]) if row.get("filled_amount") is not None else None,
        commission=to_decimal(row["commission"]) if row.get("commission") is not None else None,
        trigger_price=to_decimal(row["trigger_price"]) if row.get("trigger_price") is not None else None,
        triggered_at=row.get("triggered_at"),
        status=str(row["status"]),
        created_at=row.get("created_at"),
    )


class CryptoOrderService:
    """Port of CryptoOrderServiceImpl.java for unified spot crypto and bStock trading."""

    TRIGGERED_ORDER_BATCH_SIZE = 200
    ORDER_PAGE_MAX = 100
    BOOK_MAX_AGE_MS = 30_000

    def __init__(
        self,
        db: Database,
        ledger_repo: AtomicLedgerRepo,
        position_service: CryptoPositionService,
        margin_service: MarginAccountService,
        trading_config: TradingConfig,
        trade_filters: TradeFilterRegistry,
        book_pricer: BookFillPricer,
        limit_index: LimitOrderIndex,
        bstock_service: BStockService,
        cache_service: CacheService,
        depth_cache: DepthStreamCache,
        redis_lock: RedisLockUtil,
        *,
        assert_can_afford: AffordabilityChecker | None = None,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.db = db
        self.ledger = ledger_repo
        self.positions = position_service
        self.margin = margin_service
        self.config = trading_config
        self.filters = trade_filters
        self.pricer = book_pricer
        self.limit_index = limit_index
        self.bstock = bstock_service
        self.cache = cache_service
        self.depth_cache = depth_cache
        self.redis_lock = redis_lock
        self.assert_can_afford = assert_can_afford
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))

    # ==================== Prices ====================

    async def _get_crypto_price(self, symbol: str) -> Decimal:
        price = await self.cache.get_crypto_price(symbol)
        if price is None:
            raise BizException(ErrorCode.CRYPTO_PRICE_UNAVAILABLE)
        return price

    async def _fresh_crypto_price(self, symbol: str) -> Decimal:
        """Require spot depth snapshot <= 30s old before reading cached spot price."""
        snap = await self.depth_cache.spot_snapshot(symbol)
        if snap is None or (self._now_ms() - snap.at_ms) > self.BOOK_MAX_AGE_MS:
            raise BizException(ErrorCode.CRYPTO_PRICE_UNAVAILABLE)
        return await self._get_crypto_price(symbol)

    # ==================== Buy ====================

    async def buy(self, user_id: int, request: CryptoOrderRequest) -> CryptoOrderResponse:
        self._validate_request(request)
        symbol = request.symbol.strip().upper()
        qty = to_decimal(request.quantity)
        is_market = request.order_type == OrderType.MARKET.value

        price = await self._fresh_crypto_price(symbol)
        fill_price = await self.pricer.spot(symbol, True, qty, price) if is_market else None
        self.filters.validate_spot_buy(symbol, qty, fill_price if is_market else request.limit_price)
        leverage = self.margin.normalize_leverage_multiple(request.leverage_multiple)

        resting_order_to_index: Mapping[str, Any] | None = None

        async with self.db.transaction() as conn:
            user = await self._get_and_validate_user(conn, user_id)

            if is_market:
                assert fill_price is not None
                if leverage <= 1:
                    resp = await self._buy_now(conn, user_id, user, symbol, qty, fill_price, limit_price=None)
                else:
                    if not self.config.margin.enabled or leverage > self.config.margin.max_leverage:
                        raise BizException(ErrorCode.LEVERAGE_MULTIPLE_INVALID)
                    amount = round2(fill_price * qty)
                    commission = self.config.calculate_crypto_commission(amount)
                    margin = round2_ceil(amount / Decimal(leverage))
                    borrowed = amount - margin
                    cash_need = margin + commission
                    if to_decimal(user["balance"]) < cash_need:
                        raise BizException(ErrorCode.BALANCE_NOT_ENOUGH)
                    await self._check_afford(conn, user_id, cash_need)
                    resp = await self._execute_market_buy_with_leverage(
                        conn,
                        user_id,
                        symbol,
                        qty,
                        fill_price,
                        amount,
                        commission,
                        margin,
                        borrowed,
                        leverage,
                    )
            else:
                if leverage > 1:
                    raise BizException(ErrorCode.LEVERAGE_ONLY_FOR_MARKET_BUY)
                self.config.validate_limit_price(request.limit_price, price)
                assert request.limit_price is not None
                limit_px = to_decimal(request.limit_price)
                take_price = await self.pricer.spot_within_limit(symbol, True, qty, limit_px, price)
                if take_price is not None:
                    resp = await self._buy_now(conn, user_id, user, symbol, qty, take_price, limit_price=limit_px)
                else:
                    freeze_amount = round2(limit_px * qty)
                    est_commission = self.config.calculate_crypto_commission(freeze_amount)
                    total_freeze = freeze_amount + est_commission
                    if to_decimal(user["balance"]) < total_freeze:
                        raise BizException(ErrorCode.BALANCE_NOT_ENOUGH)
                    await self._check_afford(conn, user_id, total_freeze)
                    order_row = await self._create_limit_buy_order(
                        conn,
                        user_id,
                        symbol,
                        qty,
                        limit_px,
                        total_freeze,
                    )
                    resting_order_to_index = order_row
                    resp = _row_to_response(order_row)

        if resting_order_to_index is not None:
            await self.limit_index.add_spot(resting_order_to_index)
        return resp

    # ==================== Sell ====================

    async def sell(self, user_id: int, request: CryptoOrderRequest) -> CryptoOrderResponse:
        self._validate_request(request)
        symbol = request.symbol.strip().upper()
        qty = to_decimal(request.quantity)
        is_market = request.order_type == OrderType.MARKET.value

        # Resolve prices before opening DB transaction
        if is_market:
            # Market sell deliberately bypasses 30s depth freshness so stale/delisted assets remain sellable
            market_price = await self._get_crypto_price(symbol)
            exec_price = await self.pricer.spot(symbol, False, qty, market_price)
            take_price: Decimal | None = None
        else:
            market_price = await self._fresh_crypto_price(symbol)
            self.config.validate_limit_price(request.limit_price, market_price)
            assert request.limit_price is not None
            limit_px = to_decimal(request.limit_price)
            take_price = await self.pricer.spot_within_limit(symbol, False, qty, limit_px, market_price)
            exec_price = take_price

        resting_order_to_index: Mapping[str, Any] | None = None

        async with self.db.transaction() as conn:
            await self._get_and_validate_user(conn, user_id)
            position = await self.positions.find_by_user_and_symbol(user_id, symbol, conn=conn)
            if position is None or position.quantity < qty:
                raise BizException(ErrorCode.POSITION_NOT_ENOUGH)
            self.filters.validate_spot_sell(symbol, qty, position.quantity)

            if is_market:
                assert exec_price is not None
                resp = await self._sell_now(conn, user_id, symbol, qty, exec_price, limit_price=None)
            elif take_price is not None:
                resp = await self._sell_now(
                    conn,
                    user_id,
                    symbol,
                    qty,
                    take_price,
                    limit_price=to_decimal(request.limit_price),  # type: ignore[arg-type]
                )
            else:
                assert request.limit_price is not None
                order_row = await self._create_limit_sell_order(
                    conn,
                    user_id,
                    symbol,
                    qty,
                    to_decimal(request.limit_price),
                )
                resting_order_to_index = order_row
                resp = _row_to_response(order_row)

        if resting_order_to_index is not None:
            await self.limit_index.add_spot(resting_order_to_index)
        return resp

    # ==================== Cancel ====================

    async def cancel(self, user_id: int, order_id: int) -> CryptoOrderResponse:
        lock_key = f"crypto:order:execute:{order_id}"
        lock_token = await self.redis_lock.try_lock(lock_key, timeout_sec=30)
        if lock_token is None:
            raise BizException(ErrorCode.ORDER_PROCESSING)
        try:
            async with self.db.transaction() as conn:
                await self._get_and_validate_user(conn, user_id)
                order = await conn.fetchrow("SELECT * FROM crypto_order WHERE id = $1", order_id)
                if order is None or int(order["user_id"]) != user_id:
                    raise BizException(ErrorCode.ORDER_NOT_FOUND)
                if order["status"] != OrderStatus.PENDING.value:
                    raise BizException(ErrorCode.ORDER_CANNOT_CANCEL)

                status = await conn.execute(
                    "UPDATE crypto_order SET status = 'CANCELLED', updated_at = NOW() "
                    "WHERE id = $1 AND status = 'PENDING'",
                    order_id,
                )
                if _affected_rows(status) == 0:
                    raise BizException(ErrorCode.ORDER_CANNOT_CANCEL)

                if order["order_side"] == OrderSide.BUY.value:
                    unfrozen = await self.ledger.atomic_unfreeze_balance(
                        conn,
                        user_id,
                        to_decimal(order["frozen_amount"]),
                        LedgerMeta(
                            biz_type=LedgerBizType.SPOT_LIMIT_UNFREEZE,
                            ref_type="CRYPTO_ORDER",
                            ref_id=order_id,
                            symbol=str(order["symbol"]),
                        ),
                    )
                    if unfrozen is None:
                        raise BizException(ErrorCode.FROZEN_BALANCE_NOT_ENOUGH)
                else:
                    await self.positions.unfreeze_position(
                        user_id,
                        str(order["symbol"]),
                        to_decimal(order["quantity"]),
                        conn=conn,
                    )

                updated = dict(order)
                updated["status"] = OrderStatus.CANCELLED.value

            await self.limit_index.remove_spot(updated)
            return _row_to_response(updated)
        finally:
            await self.redis_lock.unlock(lock_key, lock_token)

    # ==================== Queries ====================

    async def get_user_orders(
        self,
        user_id: int,
        *,
        status: str | None = None,
        page_num: int = 1,
        page_size: int = 10,
        symbol: str,
    ) -> PageResult[CryptoOrderResponse]:
        safe_num = max(int(page_num), 1)
        safe_size = max(1, min(int(page_size), self.ORDER_PAGE_MAX))
        sym = symbol.strip().upper()
        offset = (safe_num - 1) * safe_size

        clauses = ["user_id = $1", "symbol = $2"]
        params: list[Any] = [user_id, sym]
        idx = 3
        if status:
            clauses.append(f"status = ${idx}")
            params.append(status)
            idx += 1
        where_sql = " AND ".join(clauses)

        total = int(await self.db.fetchval(f"SELECT COUNT(*) FROM crypto_order WHERE {where_sql}", *params) or 0)
        rows = await self.db.fetch(
            f"SELECT * FROM crypto_order WHERE {where_sql} ORDER BY created_at DESC LIMIT ${idx} OFFSET ${idx + 1}",
            *params,
            safe_size,
            offset,
        )
        return PageResult.of([_row_to_response(r) for r in rows], total, safe_num, safe_size)

    async def get_latest_orders(self) -> list[CryptoOrderResponse]:
        rows = await self.db.fetch(
            "SELECT * FROM crypto_order WHERE status = 'FILLED' ORDER BY created_at DESC LIMIT 20"
        )
        return [_row_to_response(r) for r in rows]

    # ==================== Triggering & Execution ====================

    async def limit_hits(self, symbol: str, ticks: Sequence[PriceTick]) -> list[TradeHit]:
        async def _load(oid: int) -> Mapping[str, Any] | None:
            return await self.db.fetchrow("SELECT * FROM crypto_order WHERE id = $1", oid)

        crossed = await self.limit_index.crossed_spot(symbol.upper(), ticks, _load)
        hits: list[TradeHit] = []
        for item in crossed:
            order = item.order
            trigger_price = item.price
            hits.append(
                TradeHit(
                    tick=item.tick,
                    stop_loss=False,
                    user_id=int(order["user_id"]),
                    action=lambda o=order, tp=trigger_price: self.trigger_and_execute_order(o, tp),
                )
            )
        return hits

    async def trigger_and_execute_order(self, pending: Mapping[str, Any], trigger_price: Decimal) -> bool:
        order_id = int(pending["id"])
        lock_key = f"crypto:order:execute:{order_id}"
        lock_token = await self.redis_lock.try_lock(lock_key, timeout_sec=30)
        if lock_token is None:
            return False
        try:
            await self.db.execute(
                """
                UPDATE crypto_order
                SET status = 'TRIGGERED', trigger_price = $2, triggered_at = NOW(), updated_at = NOW()
                WHERE id = $1 AND status = 'PENDING'
                """,
                order_id,
                to_decimal(trigger_price),
            )
            await self.limit_index.remove_spot(pending)
            order = await self.db.fetchrow("SELECT * FROM crypto_order WHERE id = $1", order_id)
            if order is not None and order["status"] == OrderStatus.TRIGGERED.value:
                async with self.db.transaction() as conn:
                    return await self.process_triggered_order(conn, order)
            return False
        except Exception:
            logger.exception("Failed to trigger/execute crypto limit orderId=%s", order_id)
            return False
        finally:
            await self.redis_lock.unlock(lock_key, lock_token)

    async def execute_triggered_orders(self) -> int:
        last_id = 0
        success = 0
        while True:
            batch = await self.db.fetch(
                """
                SELECT * FROM crypto_order
                WHERE status = 'TRIGGERED' AND order_type = 'LIMIT' AND id > $1
                ORDER BY id ASC
                LIMIT $2
                """,
                last_id,
                self.TRIGGERED_ORDER_BATCH_SIZE,
            )
            if not batch:
                break
            last_id = int(batch[-1]["id"])
            for order in batch:
                try:
                    async with self.db.transaction() as conn:
                        if await self.process_triggered_order(conn, order):
                            success += 1
                except Exception:
                    logger.exception("Failed executing orphan triggered crypto orderId=%s", order["id"])
        return success

    async def process_triggered_order(self, conn: Any, order: Mapping[str, Any]) -> bool:
        """Fill a TRIGGERED resting limit order at its exact maker limit_price."""
        if order["status"] != OrderStatus.TRIGGERED.value:
            return False

        order_id = int(order["id"])
        user_id = int(order["user_id"])
        symbol = str(order["symbol"])
        qty = to_decimal(order["quantity"])

        user = await conn.fetchrow('SELECT id, is_bankrupt FROM "user" WHERE id = $1', user_id)
        if user is not None and user["is_bankrupt"]:
            await conn.execute(
                "UPDATE crypto_order SET status = 'CANCELLED', updated_at = NOW() "
                "WHERE id = $1 AND status = 'TRIGGERED'",
                order_id,
            )
            return False

        # Maker fills at order.limit_price
        execute_price = to_decimal(order["limit_price"])
        amount = round2(execute_price * qty)
        commission = self.config.calculate_crypto_commission(amount)

        status = await conn.execute(
            """
            UPDATE crypto_order
            SET status = 'FILLED', filled_price = $2, filled_amount = $3, commission = $4, updated_at = NOW()
            WHERE id = $1 AND status = 'TRIGGERED'
            """,
            order_id,
            execute_price,
            amount,
            commission,
        )
        if _affected_rows(status) == 0:
            return False

        if order["order_side"] == OrderSide.BUY.value:
            frozen_amount = to_decimal(order["frozen_amount"])
            actual_cost = amount + commission
            refund = frozen_amount - actual_cost

            after_frozen = await self.ledger.atomic_consume_frozen(
                conn,
                user_id,
                frozen_amount,
                LedgerMeta(
                    biz_type=LedgerBizType.SPOT_LIMIT_DEDUCT,
                    ref_type="CRYPTO_ORDER",
                    ref_id=order_id,
                    symbol=symbol,
                    fee=commission,
                ),
            )
            if after_frozen is None:
                raise BizException(ErrorCode.FROZEN_BALANCE_NOT_ENOUGH)

            if refund > 0:
                credited = await self.ledger.atomic_add_balance(
                    conn,
                    user_id,
                    refund,
                    LedgerMeta(
                        biz_type=LedgerBizType.SPOT_LIMIT_REFUND,
                        ref_type="CRYPTO_ORDER",
                        ref_id=order_id,
                        symbol=symbol,
                    ),
                )
                if credited is None:
                    raise BizException(ErrorCode.USER_NOT_FOUND)

            await self.positions.add_position(user_id, symbol, qty, execute_price, conn=conn)
        else:
            await self.positions.deduct_frozen_position(user_id, symbol, qty, conn=conn)
            await self._settle_sell_proceeds(conn, user_id, symbol, order_id, amount - commission, fee=commission)

        return True

    async def reconcile_limit_order_index(self) -> int:
        pending = await self._pending_limit_orders()
        for order in pending:
            await self.limit_index.add_spot(order)
        return len(pending)

    async def rebuild_limit_order_zsets(self) -> int:
        pending = await self._pending_limit_orders()
        symbols = {str(o["symbol"]) for o in pending}
        for sym in symbols:
            await self.limit_index.clear_spot(sym)
        for order in pending:
            await self.limit_index.add_spot(order)
        return len(pending)

    async def _pending_limit_orders(self) -> list[Mapping[str, Any]]:
        return await self.db.fetch(
            "SELECT * FROM crypto_order WHERE status = 'PENDING' AND order_type = 'LIMIT'"
        )

    # ==================== Internal Helpers ====================

    async def _buy_now(
        self,
        conn: Any,
        user_id: int,
        user: Mapping[str, Any],
        symbol: str,
        qty: Decimal,
        price: Decimal,
        *,
        limit_price: Decimal | None,
    ) -> CryptoOrderResponse:
        amount = round2(price * qty)
        commission = self.config.calculate_crypto_commission(amount)
        total_cost = amount + commission
        if to_decimal(user["balance"]) < total_cost:
            raise BizException(ErrorCode.BALANCE_NOT_ENOUGH)
        await self._check_afford(conn, user_id, total_cost)

        order_type = OrderType.MARKET.value if limit_price is None else OrderType.LIMIT.value
        order_row = await self._insert_order(
            conn,
            user_id=user_id,
            symbol=symbol,
            order_side=OrderSide.BUY.value,
            order_type=order_type,
            quantity=qty,
            leverage=1,
            limit_price=limit_price,
            filled_price=price,
            filled_amount=amount,
            commission=commission,
            frozen_amount=None,
            status=OrderStatus.FILLED.value,
        )
        after = await self.ledger.atomic_deduct_balance(
            conn,
            user_id,
            total_cost,
            LedgerMeta(
                biz_type=LedgerBizType.SPOT_BUY,
                ref_type="CRYPTO_ORDER",
                ref_id=int(order_row["id"]),
                symbol=symbol,
                fee=commission,
            ),
        )
        if after is None:
            raise BizException(ErrorCode.BALANCE_NOT_ENOUGH)

        await self.positions.add_position(user_id, symbol, qty, price, conn=conn)
        return _row_to_response(order_row)

    async def _execute_market_buy_with_leverage(
        self,
        conn: Any,
        user_id: int,
        symbol: str,
        qty: Decimal,
        price: Decimal,
        amount: Decimal,
        commission: Decimal,
        margin: Decimal,
        borrowed: Decimal,
        leverage: int,
    ) -> CryptoOrderResponse:
        order_row = await self._insert_order(
            conn,
            user_id=user_id,
            symbol=symbol,
            order_side=OrderSide.BUY.value,
            order_type=OrderType.MARKET.value,
            quantity=qty,
            leverage=leverage,
            limit_price=None,
            filled_price=price,
            filled_amount=amount,
            commission=commission,
            frozen_amount=None,
            status=OrderStatus.FILLED.value,
        )
        order_id = int(order_row["id"])
        after = await self.ledger.atomic_deduct_balance(
            conn,
            user_id,
            margin + commission,
            LedgerMeta(
                biz_type=LedgerBizType.SPOT_BUY_LEVERAGE,
                ref_type="CRYPTO_ORDER",
                ref_id=order_id,
                symbol=symbol,
                fee=commission,
            ),
        )
        if after is None:
            raise BizException(ErrorCode.BALANCE_NOT_ENOUGH)

        await self.margin.add_loan_principal(
            user_id,
            borrowed,
            symbol=symbol,
            ref_type="CRYPTO_ORDER",
            ref_id=order_id,
            conn=conn,
        )
        await self.positions.add_position(user_id, symbol, qty, price, conn=conn)
        return _row_to_response(order_row)

    async def _sell_now(
        self,
        conn: Any,
        user_id: int,
        symbol: str,
        qty: Decimal,
        price: Decimal,
        *,
        limit_price: Decimal | None,
    ) -> CryptoOrderResponse:
        amount = round2(price * qty)
        commission = self.config.calculate_crypto_commission(amount)
        net_amount = amount - commission

        await self.positions.reduce_position(user_id, symbol, qty, conn=conn)

        order_type = OrderType.MARKET.value if limit_price is None else OrderType.LIMIT.value
        order_row = await self._insert_order(
            conn,
            user_id=user_id,
            symbol=symbol,
            order_side=OrderSide.SELL.value,
            order_type=order_type,
            quantity=qty,
            leverage=1,
            limit_price=limit_price,
            filled_price=price,
            filled_amount=amount,
            commission=commission,
            frozen_amount=None,
            status=OrderStatus.FILLED.value,
        )
        await self._settle_sell_proceeds(
            conn,
            user_id,
            symbol,
            int(order_row["id"]),
            net_amount,
            fee=commission,
        )
        return _row_to_response(order_row)

    async def _settle_sell_proceeds(
        self,
        conn: Any,
        user_id: int,
        symbol: str,
        order_id: int,
        net_amount: Decimal,
        *,
        fee: Decimal | None = None,
    ) -> bool:
        is_bstock = await self.bstock.is_bstock_symbol(symbol)
        biz_type = LedgerBizType.BSTOCK_SETTLE if is_bstock else LedgerBizType.SPOT_SETTLE
        await self.margin.apply_cash_inflow(
            user_id,
            net_amount,
            "BSTOCK_SETTLE" if is_bstock else "CRYPTO_SETTLE",
            biz_type=biz_type,
            ref_type="CRYPTO_ORDER",
            ref_id=order_id,
            symbol=symbol,
            fee=fee,
            conn=conn,
        )
        return is_bstock

    async def _create_limit_buy_order(
        self,
        conn: Any,
        user_id: int,
        symbol: str,
        qty: Decimal,
        limit_price: Decimal,
        total_freeze: Decimal,
    ) -> Mapping[str, Any]:
        order_row = await self._insert_order(
            conn,
            user_id=user_id,
            symbol=symbol,
            order_side=OrderSide.BUY.value,
            order_type=OrderType.LIMIT.value,
            quantity=qty,
            leverage=1,
            limit_price=limit_price,
            filled_price=None,
            filled_amount=None,
            commission=None,
            frozen_amount=total_freeze,
            status=OrderStatus.PENDING.value,
        )
        frozen = await self.ledger.atomic_freeze_balance(
            conn,
            user_id,
            total_freeze,
            LedgerMeta(
                biz_type=LedgerBizType.SPOT_LIMIT_FREEZE,
                ref_type="CRYPTO_ORDER",
                ref_id=int(order_row["id"]),
                symbol=symbol,
            ),
        )
        if frozen is None:
            raise BizException(ErrorCode.BALANCE_NOT_ENOUGH)
        return order_row

    async def _create_limit_sell_order(
        self,
        conn: Any,
        user_id: int,
        symbol: str,
        qty: Decimal,
        limit_price: Decimal,
    ) -> Mapping[str, Any]:
        await self.positions.freeze_position(user_id, symbol, qty, conn=conn)
        return await self._insert_order(
            conn,
            user_id=user_id,
            symbol=symbol,
            order_side=OrderSide.SELL.value,
            order_type=OrderType.LIMIT.value,
            quantity=qty,
            leverage=1,
            limit_price=limit_price,
            filled_price=None,
            filled_amount=None,
            commission=None,
            frozen_amount=None,
            status=OrderStatus.PENDING.value,
        )

    async def _insert_order(
        self,
        conn: Any,
        *,
        user_id: int,
        symbol: str,
        order_side: str,
        order_type: str,
        quantity: Decimal,
        leverage: int,
        limit_price: Decimal | None,
        filled_price: Decimal | None,
        filled_amount: Decimal | None,
        commission: Decimal | None,
        frozen_amount: Decimal | None,
        status: str,
    ) -> Mapping[str, Any]:
        row = await conn.fetchrow(
            """
            INSERT INTO crypto_order (
                user_id, symbol, order_side, order_type, quantity, leverage,
                limit_price, frozen_amount, filled_price, filled_amount, commission, status
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
            RETURNING *
            """,
            user_id,
            symbol,
            order_side,
            order_type,
            quantity,
            leverage,
            limit_price,
            frozen_amount,
            filled_price,
            filled_amount,
            commission if commission is not None else _ZERO,
            status,
        )
        assert row is not None
        return row

    async def _check_afford(self, conn: Any, user_id: int, cost: Decimal) -> None:
        if self.assert_can_afford is not None:
            await self.assert_can_afford(conn, user_id, cost)

    @staticmethod
    def _validate_request(request: CryptoOrderRequest) -> None:
        if request.quantity is None or request.quantity <= 0:
            raise BizException(ErrorCode.TRADE_QUANTITY_INVALID)
        if not request.symbol or not request.symbol.strip():
            raise BizException(ErrorCode.CRYPTO_SYMBOL_INVALID)

    @staticmethod
    async def _get_and_validate_user(conn: Any, user_id: int) -> Mapping[str, Any]:
        user = await conn.fetchrow('SELECT * FROM "user" WHERE id = $1', user_id)
        if user is None:
            raise BizException(ErrorCode.USER_NOT_FOUND)
        if user["is_bankrupt"]:
            raise BizException(ErrorCode.USER_BANKRUPT)
        return user
