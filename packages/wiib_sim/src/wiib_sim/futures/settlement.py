"""Perpetual futures risk (SL/TP & isolated liq), limit settlement, funding rate settlement, and trade events.

Exact parity with:
- `FuturesRiskServiceImpl.java`
- `FuturesLiquidationServiceImpl.java`
- `FuturesSettlementServiceImpl.java`
- `FundingRateService.java`
- `TradeEventPublisher.java`
- `TradeNotificationService.java`
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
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
from wiib_common.market.binance_rest import BinanceRestClient, KlineBar
from wiib_common.market.symbols import round2, round2_ceil
from wiib_common.redis_client import CacheService
from wiib_common.schemas import SlTpItem, TradeEvent
from wiib_sim.futures.brackets import FuturesLeverageBracketRegistry
from wiib_sim.futures.cross_margin import CrossLiquidationService, CrossMarginService
from wiib_sim.futures.helpers import (
    ClosedPositionCleanup,
    FuturesPrices,
    TradeEventPublisher,
    TradeNotificationService,
)
from wiib_sim.futures.locks import FairLockRegistry
from wiib_sim.futures.models import (
    LIQ_LONG_PREFIX,
    LIQ_SHORT_PREFIX,
    MAX_SL_TP_LEVELS,
    SL_LONG_PREFIX,
    SL_SHORT_PREFIX,
    TP_LONG_PREFIX,
    TP_SHORT_PREFIX,
    FundingRateView,
    FuturesConfig,
    FuturesOrderRow,
    FuturesPositionRow,
    FuturesStopLossPayload,
    FuturesTakeProfitPayload,
    PriceTick,
    TradeHit,
    TxHooks,
    calculate_pnl,
    close_fill,
    funding_transfer,
    gen_sltp_id,
    merge_sl_list,
    merge_tp_list,
    now_ms,
    require_open,
    to_epoch_ms,
    validate_qty,
    validate_sl_price,
    validate_tp_price,
    weighted_avg_entry,
)
from wiib_sim.futures.position_index import FuturesPositionIndexService
from wiib_sim.futures.protocols import (
    AtomicLedgerRepoProtocol,
    BankruptcyHookProtocol,
    BookFillPricerProtocol,
    LedgerMeta,
    LimitOrderIndexProtocol,
    TradeFilterRegistryProtocol,
)

logger = logging.getLogger(__name__)

_ZERO = Decimal("0")

__all__ = [
    "FundingFeeChargeResult",
    "FundingRateService",
    "FuturesLiquidationService",
    "FuturesRiskService",
    "FuturesSettlementService",
    "TradeEventPublisher",
    "TradeNotificationService",
]


@dataclass(frozen=True, slots=True)
class FundingFeeChargeResult:
    success: bool
    check_liquidation: bool


@dataclass(frozen=True, slots=True)
class _Claim:
    key: str
    member: str
    score: float
    stop_loss: bool

    @property
    def item_id(self) -> str:
        return self.member[self.member.index(":") + 1 :]


@dataclass(frozen=True, slots=True)
class _HitKey:
    tick: int
    stop_loss: bool
    price: Decimal


@dataclass(frozen=True, slots=True)
class _Level:
    price: Decimal
    since: int


class FuturesRiskService:
    """SL/TP configuration, isolated liquidation execution, and batch SL/TP trigger settlement."""

    def __init__(
        self,
        repo: Any,
        ledger_repo: AtomicLedgerRepoProtocol,
        lock_registry: FairLockRegistry,
        prices: FuturesPrices,
        position_index: FuturesPositionIndexService,
        bracket_registry: FuturesLeverageBracketRegistry,
        cross_margin: CrossMarginService,
        fill_pricer: BookFillPricerProtocol,
        filter_registry: TradeFilterRegistryProtocol,
        cleanup: ClosedPositionCleanup,
        notifications: TradeNotificationService,
        *,
        config: FuturesConfig | None = None,
        bankruptcy_hook: BankruptcyHookProtocol | None = None,
        now_ms_fn: Callable[[], int] | None = None,
    ) -> None:
        self.repo = repo
        self.ledger_repo = ledger_repo
        self.lock_registry = lock_registry
        self.prices = prices
        self.position_index = position_index
        self.bracket_registry = bracket_registry
        self.cross_margin = cross_margin
        self.fill_pricer = fill_pricer
        self.filter_registry = filter_registry
        self.cleanup = cleanup
        self.notifications = notifications
        self.config = config or FuturesConfig()
        self.bankruptcy_hook = bankruptcy_hook
        self._now_ms = now_ms_fn or now_ms

    # ==================== Set Stop-Loss & Take-Profit ====================

    async def set_stop_loss(self, user_id: int, request: FuturesStopLossPayload | Any) -> None:
        async with (
            self.lock_registry.user_lock(FairLockRegistry.position_key(request.position_id)),
            self.repo.tx() as conn,
        ):
            await self._do_set_stop_loss(conn, user_id, request)

    async def _do_set_stop_loss(self, conn: Any, user_id: int, request: Any) -> None:
        position = require_open(await self.repo.select_position_by_id(request.position_id, conn=conn), user_id)
        items = request.stop_losses
        if items is not None and len(items) > MAX_SL_TP_LEVELS:
            raise BizException(ErrorCode.FUTURES_SPLIT_LIMIT)

        new_list: list[SlTpItem] = []
        if items:
            last_price = await self.prices.latest(position.symbol)
            ts = self._now_ms()
            total_qty = _ZERO
            for item in items:
                validate_sl_price(item.price, position.side, last_price)
                qty = position.quantity if item.quantity is None else item.quantity
                validate_qty(qty)
                total_qty += qty
                new_list.append(SlTpItem(id=gen_sltp_id(), price=item.price, quantity=qty, created_at=ts))
            if total_qty > position.quantity:
                raise BizException(ErrorCode.FUTURES_INVALID_QUANTITY)

        await self.repo.update_stop_losses(position.id, new_list if new_list else None, conn=conn)
        old_sls = position.stop_losses

        async def _sync() -> None:
            await self.position_index.unregister_stop_losses(position.id, position.symbol, position.side, old_sls)
            await self.position_index.register_stop_losses(position.id, position.symbol, position.side, new_list)

        await TxHooks.run_after_commit(_sync)
        logger.info("Futures setStopLoss userId=%s posId=%s count=%d", user_id, position.id, len(new_list))

    async def set_take_profit(self, user_id: int, request: FuturesTakeProfitPayload | Any) -> None:
        async with (
            self.lock_registry.user_lock(FairLockRegistry.position_key(request.position_id)),
            self.repo.tx() as conn,
        ):
            await self._do_set_take_profit(conn, user_id, request)

    async def _do_set_take_profit(self, conn: Any, user_id: int, request: Any) -> None:
        position = require_open(await self.repo.select_position_by_id(request.position_id, conn=conn), user_id)
        items = request.take_profits
        if items is not None and len(items) > MAX_SL_TP_LEVELS:
            raise BizException(ErrorCode.FUTURES_SPLIT_LIMIT)

        new_list: list[SlTpItem] = []
        if items:
            last_price = await self.prices.latest(position.symbol)
            ts = self._now_ms()
            total_qty = _ZERO
            for item in items:
                validate_tp_price(item.price, position.side, last_price)
                validate_qty(item.quantity)
                assert item.quantity is not None
                total_qty += item.quantity
                new_list.append(SlTpItem(id=gen_sltp_id(), price=item.price, quantity=item.quantity, created_at=ts))
            if total_qty > position.quantity:
                raise BizException(ErrorCode.FUTURES_INVALID_QUANTITY)

        await self.repo.update_take_profits(position.id, new_list if new_list else None, conn=conn)
        old_tps = position.take_profits

        async def _sync() -> None:
            await self.position_index.unregister_take_profits(position.id, position.symbol, position.side, old_tps)
            await self.position_index.register_take_profits(position.id, position.symbol, position.side, new_list)

        await TxHooks.run_after_commit(_sync)
        logger.info("Futures setTakeProfit userId=%s posId=%s count=%d", user_id, position.id, len(new_list))

    # ==================== Isolated Force Close & Liquidation Check ====================

    async def force_close(self, position_id: int, price: Decimal, price_at: int) -> None:
        async with (
            self.lock_registry.system_lock(FairLockRegistry.position_key(position_id)),
            self.repo.tx() as conn,
        ):
            await self._do_force_close(conn, position_id, price, price_at)

    async def _do_force_close(self, conn: Any, position_id: int, price: Decimal, price_at: int) -> None:
        position = await self.repo.select_position_by_id(position_id, conn=conn)
        if position is None or position.status != "OPEN":
            return
        if not self.reaches_liquidation(position, price):
            await self.position_index.register_liquidation(position)
            return
        await self.force_close_in_current_tx(conn, position, price, price_at)

    def reaches_liquidation(self, position: FuturesPositionRow, price: Decimal) -> bool:
        """Isolated liquidation condition: `margin + uPnl(price) <= MM(symbol, price * qty)`."""
        upnl = calculate_pnl(position.side, position.entry_price, price, position.quantity)
        mm = self.bracket_registry.calc_maintenance_margin(position.symbol, price * position.quantity)
        return (position.margin + upnl) <= mm

    async def force_close_in_current_tx(
        self,
        conn: Any,
        position: FuturesPositionRow,
        trigger_price: Decimal,
        price_at: int,
    ) -> FuturesOrderRow | None:
        qty = position.quantity
        price = await self.fill_pricer.futures(
            position.symbol,
            position.side == PositionSide.SHORT.value,
            qty,
            trigger_price,
            price_at,
        )
        fill = close_fill(position, price, qty, position.margin, self.config, is_taker=True)
        close_value = fill.value(qty)
        left = fill.left(position.margin)
        liq_fee = min(self.filter_registry.liquidation_fee(position.symbol, close_value), left)
        return_amount = left - liq_fee

        affected = await self.repo.cas_close_position(
            position.id,
            "LIQUIDATED",
            fill.price,
            fill.pnl,
            conn=conn,
        )
        if affected == 0:
            return None

        await self.cleanup.run(conn, position)

        if return_amount > _ZERO:
            await self.ledger_repo.atomic_add_balance(
                conn,
                position.user_id,
                return_amount,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_LIQUIDATION_RETURN,
                    ref_type="POSITION",
                    ref_id=position.id,
                    symbol=position.symbol,
                ),
            )

        order = FuturesOrderRow(
            id=0,
            user_id=position.user_id,
            position_id=position.id,
            symbol=position.symbol,
            order_side="CLOSE_LONG" if position.side == PositionSide.LONG.value else "CLOSE_SHORT",
            order_type=OrderType.MARKET.value,
            margin_mode=position.margin_mode or MarginMode.ISOLATED.value,
            quantity=qty,
            leverage=position.leverage,
            filled_price=fill.price,
            filled_amount=close_value,
            commission=fill.commission,
            liquidation_fee=liq_fee,
            realized_pnl=fill.pnl,
            status=OrderStatus.LIQUIDATED.value,
        )
        await self.repo.insert_order(order, conn=conn)

        logger.warning(
            "Futures isolated liquidation posId=%s userId=%s price=%s pnl=%s liqFee=%s",
            position.id,
            position.user_id,
            fill.price,
            fill.pnl,
            liq_fee,
        )
        await self.notifications.liquidation(
            conn,
            position,
            fill.price,
            fill.pnl - fill.commission - liq_fee,
        )
        if self.bankruptcy_hook is not None:
            hook = self.bankruptcy_hook
            uid = position.user_id

            async def _check() -> None:
                await hook.bankrupt_if_nothing_left(uid)

            await TxHooks.run_after_commit(_check)
        return order

    async def liquidate_if_reached(
        self,
        conn: Any,
        position: FuturesPositionRow,
        mark_price: Decimal,
    ) -> FuturesOrderRow | None:
        if position.is_cross:
            return None
        try:
            if not self.reaches_liquidation(position, mark_price):
                return None
        except BizException:
            return None
        return await self.force_close_in_current_tx(conn, position, mark_price, self._now_ms())

    async def check_and_liquidate(self, position_id: int, current_price: Decimal) -> None:
        lease = await self.lock_registry.try_lock_as_system(FairLockRegistry.position_key(position_id))
        if lease is None:
            logger.warning("Futures liquidation recheck lock timeout posId=%s", position_id)
            return
        try:
            async with self.repo.tx() as conn:
                position = await self.repo.select_position_by_id(position_id, conn=conn)
                if position is None or position.status != "OPEN":
                    return
                try:
                    hit = self.reaches_liquidation(position, current_price)
                except BizException as exc:
                    logger.error(
                        "Skipping liquidation check posId=%s symbol=%s reason=%s",
                        position_id,
                        position.symbol,
                        exc,
                    )
                    return
                if hit:
                    await self.force_close_in_current_tx(conn, position, current_price, self._now_ms())
        finally:
            lease.release()

    # ==================== Batch SL / TP Trigger ====================

    async def batch_trigger_stop_loss(
        self,
        position_id: int,
        sl_ids: Collection[str],
        price: Decimal,
        price_at: int,
    ) -> None:
        async with (
            self.lock_registry.system_lock(FairLockRegistry.position_key(position_id)),
            self.repo.tx() as conn,
        ):
            await self._do_batch_trigger(conn, position_id, sl_ids, price, price_at, is_stop_loss=True)

    async def batch_trigger_take_profit(
        self,
        position_id: int,
        tp_ids: Collection[str],
        price: Decimal,
        price_at: int,
    ) -> None:
        async with (
            self.lock_registry.system_lock(FairLockRegistry.position_key(position_id)),
            self.repo.tx() as conn,
        ):
            await self._do_batch_trigger(conn, position_id, tp_ids, price, price_at, is_stop_loss=False)

    async def _do_batch_trigger(
        self,
        conn: Any,
        position_id: int,
        ids: Collection[str],
        trigger_price: Decimal,
        price_at: int,
        *,
        is_stop_loss: bool,
    ) -> None:
        position = await self.repo.select_position_by_id(position_id, conn=conn)
        if position is None or position.status != "OPEN":
            return

        levels = position.stop_losses if is_stop_loss else position.take_profits
        if not levels:
            return

        id_set = set(ids)
        total_close_qty = _ZERO
        for lv in levels:
            if lv.id in id_set and lv.quantity is not None:
                total_close_qty += lv.quantity
        if total_close_qty <= _ZERO:
            return

        total_close_qty = min(total_close_qty, position.quantity)
        is_full_close = total_close_qty >= position.quantity

        price = await self.fill_pricer.futures(
            position.symbol,
            position.side == PositionSide.SHORT.value,
            total_close_qty,
            trigger_price,
            price_at,
        )
        margin_part = (
            position.margin
            if is_full_close
            else (position.margin * total_close_qty / position.quantity).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        )
        fill = close_fill(position, price, total_close_qty, margin_part, self.config, is_taker=True)
        close_value = fill.value(total_close_qty)

        if is_full_close:
            affected = await self.repo.cas_close_position(
                position_id,
                "CLOSED",
                fill.price,
                fill.pnl,
                conn=conn,
            )
            if affected == 0:
                return
            await self.cleanup.run(conn, position)
        else:
            affected = await self.repo.atomic_partial_close(position_id, total_close_qty, margin_part, conn=conn)
            if affected == 0:
                return
            remaining = [lv for lv in levels if lv.id not in id_set]
            if is_stop_loss:
                await self.repo.update_stop_losses(position_id, remaining, conn=conn)
            else:
                await self.repo.update_take_profits(position_id, remaining, conn=conn)
            if not position.is_cross:
                updated = await self.repo.select_position_by_id(position_id, conn=conn)
                if updated is not None and updated.status == "OPEN":
                    liq_price = self.position_index.calc_static_liq_price(
                        updated.symbol,
                        updated.side,
                        updated.entry_price,
                        updated.margin,
                        updated.quantity,
                    )
                    await self.position_index.update_liquidation_price(
                        updated.id,
                        updated.symbol,
                        updated.side,
                        liq_price,
                    )

        if position.is_cross:
            await self.cross_margin.settle(
                conn,
                position.user_id,
                fill.pnl - fill.commission,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_CLOSE_SETTLE,
                    ref_type="POSITION",
                    ref_id=position_id,
                    symbol=position.symbol,
                ),
            )
        else:
            return_amount = fill.left(margin_part)
            if return_amount > _ZERO:
                await self.ledger_repo.atomic_add_balance(
                    conn,
                    position.user_id,
                    return_amount,
                    LedgerMeta(
                        biz_type=LedgerBizType.FUTURES_CLOSE_SETTLE,
                        ref_type="POSITION",
                        ref_id=position_id,
                        symbol=position.symbol,
                    ),
                )

        order = FuturesOrderRow(
            id=0,
            user_id=position.user_id,
            position_id=position_id,
            symbol=position.symbol,
            order_side="CLOSE_LONG" if position.side == PositionSide.LONG.value else "CLOSE_SHORT",
            order_type=OrderType.MARKET.value,
            margin_mode=position.margin_mode or MarginMode.ISOLATED.value,
            quantity=total_close_qty,
            leverage=position.leverage,
            filled_price=fill.price,
            filled_amount=close_value,
            commission=fill.commission,
            realized_pnl=fill.pnl,
            status=OrderStatus.STOP_LOSS.value if is_stop_loss else OrderStatus.TAKE_PROFIT.value,
        )
        await self.repo.insert_order(order, conn=conn)
        await self.notifications.protective_close(
            conn,
            position,
            total_close_qty,
            fill.price,
            fill.pnl - fill.commission,
            is_stop_loss=is_stop_loss,
        )


class FuturesLiquidationService:
    """Isolated mark-price liquidation scanner and last-trade SL/TP trigger matcher."""

    def __init__(
        self,
        repo: Any,
        cache: CacheService,
        risk_service: FuturesRiskService,
        position_index: FuturesPositionIndexService,
        cross_liquidation: CrossLiquidationService,
        prices: FuturesPrices,
        *,
        all_symbols_fn: Callable[[], Awaitable[set[str]]] | None = None,
        now_ms_fn: Callable[[], int] | None = None,
    ) -> None:
        self.repo = repo
        self.cache = cache
        self.risk_service = risk_service
        self.position_index = position_index
        self.cross_liquidation = cross_liquidation
        self.prices = prices
        self._all_symbols_fn = all_symbols_fn
        self._now_ms = now_ms_fn or now_ms

    # ==================== Isolated Liquidation (Mark Price) ====================

    async def check_on_price_update(self, symbol: str, mark_price: Decimal) -> None:
        now = self._now_ms()
        long_hits = await self.position_index.claim_liq_long(symbol, mark_price)
        short_hits = await self.position_index.claim_liq_short(symbol, mark_price)
        await self._liquidate_ids(list(long_hits.keys()), mark_price, now)
        await self._liquidate_ids(list(short_hits.keys()), mark_price, now)

    async def recover_gap(self, symbol: str, mark_bars: Sequence[KlineBar]) -> None:
        if not mark_bars:
            return
        lh = KlineBar.low_high_after(mark_bars, 0)
        if lh is None:
            return
        long_key = LIQ_LONG_PREFIX + symbol
        short_key = LIQ_SHORT_PREFIX + symbol
        claimed_long = await self.position_index.claim_liq_long(symbol, lh[0])
        claimed_short = await self.position_index.claim_liq_short(symbol, lh[1])
        await self._recover_liq(long_key, claimed_long, mark_bars, is_long=True)
        await self._recover_liq(short_key, claimed_short, mark_bars, is_long=False)

    async def _recover_liq(
        self,
        key: str,
        claimed: dict[str, float],
        mark_bars: Sequence[KlineBar],
        *,
        is_long: bool,
    ) -> None:
        pin_at = mark_bars[0].open_time
        for pos_id_str, score in claimed.items():
            pos = await self.repo.select_position_by_id(int(pos_id_str))
            if pos is None or pos.status != "OPEN":
                continue
            lh = KlineBar.low_high_after(mark_bars, to_epoch_ms(pos.created_at))
            score_dec = Decimal(str(score))
            hit = lh is not None and (lh[0] <= score_dec if is_long else lh[1] >= score_dec)
            if not hit:
                await self.cache.zadd(key, pos_id_str, score)
                continue
            assert lh is not None
            await self._liquidate_ids([pos_id_str], lh[0] if is_long else lh[1], pin_at)

    async def _liquidate_ids(self, pos_ids: Sequence[str], price: Decimal, price_at: int) -> None:
        if not pos_ids:
            return

        async def _run_one(pid: int) -> None:
            try:
                await self.risk_service.force_close(pid, price, price_at)
            except Exception as exc:
                logger.error("Futures isolated liquidation failed posId=%s, re-registering: %s", pid, exc)
                pos = await self.repo.select_position_by_id(pid)
                if pos is not None and pos.status == "OPEN":
                    await self.position_index.register_liquidation(pos)

        await asyncio.gather(*(_run_one(int(s)) for s in pos_ids))

    # ==================== SL / TP Trigger Matching (Last Trade Price) ====================

    async def stop_hits(self, symbol: str, ticks: Sequence[PriceTick]) -> list[TradeHit]:
        if not ticks:
            return []
        low, high = PriceTick.low_high(ticks)
        by_position: dict[int, list[_Claim]] = {}
        await self._claim(SL_LONG_PREFIX + symbol, float(low), "+inf", True, by_position)
        await self._claim(TP_SHORT_PREFIX + symbol, float(low), "+inf", False, by_position)
        await self._claim(SL_SHORT_PREFIX + symbol, 0, float(high), True, by_position)
        await self._claim(TP_LONG_PREFIX + symbol, 0, float(high), False, by_position)

        hits: list[TradeHit] = []
        for pid, claims in by_position.items():
            try:
                await self._collect_stop_hits(pid, claims, ticks, hits)
            except Exception as exc:
                logger.error("SL/TP evaluation failed posId=%s, re-adding claims: %s", pid, exc)
                for c in claims:
                    await self.cache.zadd(c.key, c.member, c.score)
        return hits

    async def _claim(
        self,
        key: str,
        min_score: float | str,
        max_score: float | str,
        stop_loss: bool,
        by_position: dict[int, list[_Claim]],
    ) -> None:
        claimed = await self.cache.zrange_by_score_and_remove(key, min_score, max_score)
        for member, score in claimed.items():
            sep = member.find(":")
            if sep <= 0:
                continue
            pid = int(member[:sep])
            by_position.setdefault(pid, []).append(_Claim(key=key, member=member, score=score, stop_loss=stop_loss))

    async def _collect_stop_hits(
        self,
        pid: int,
        claims: list[_Claim],
        ticks: Sequence[PriceTick],
        hits: list[TradeHit],
    ) -> None:
        pos = await self.repo.select_position_by_id(pid)
        if pos is None or pos.status != "OPEN":
            return
        is_long = pos.side == PositionSide.LONG.value
        pos_since = to_epoch_ms(pos.created_at)
        grouped: dict[_HitKey, list[_Claim]] = {}

        for c in claims:
            lv = self._level(pos, c, pos_since)
            if lv is None:
                continue
            below = c.stop_loss == is_long
            idx = PriceTick.first_touch(ticks, lv.since, lv.price, below=below, strict=False)
            if idx < 0:
                await self.cache.zadd(c.key, c.member, c.score)
                continue
            touch = ticks[idx].touch_price(lv.price, below=below)
            hk = _HitKey(tick=idx, stop_loss=c.stop_loss, price=touch)
            grouped.setdefault(hk, []).append(c)

        for hk, group in grouped.items():
            price_at = ticks[hk.tick].at

            async def _exec(
                _pos: FuturesPositionRow = pos,
                _hk: _HitKey = hk,
                _group: list[_Claim] = group,
                _at: int = price_at,
            ) -> None:
                await self._execute_stop_group(_pos, _hk, _group, _at)

            hits.append(TradeHit(tick=hk.tick, stop_loss=hk.stop_loss, user_id=pos.user_id, run=_exec))

    async def _execute_stop_group(
        self,
        pos: FuturesPositionRow,
        hk: _HitKey,
        group: list[_Claim],
        price_at: int,
    ) -> None:
        ids = [c.item_id for c in group]
        try:
            if not hk.stop_loss:
                await self.risk_service.batch_trigger_take_profit(pos.id, ids, hk.price, price_at)
            elif pos.is_cross:
                await self.cross_liquidation.trigger_stop_loss(pos, ids, hk.price, price_at)
            else:
                await self.risk_service.batch_trigger_stop_loss(pos.id, ids, hk.price, price_at)
        except Exception as exc:
            logger.error(
                "Futures %s trigger failed posId=%s ids=%s, re-adding: %s",
                "SL" if hk.stop_loss else "TP",
                pos.id,
                ids,
                exc,
            )
            latest = await self.repo.select_position_by_id(pos.id)
            if latest is None or latest.status != "OPEN":
                return
            for c in group:
                if self._level(latest, c, 0) is not None:
                    await self.cache.zadd(c.key, c.member, c.score)

    @staticmethod
    def _level(pos: FuturesPositionRow, claim: _Claim, pos_since: int) -> _Level | None:
        items = pos.stop_losses if claim.stop_loss else pos.take_profits
        if not items:
            return None
        for item in items:
            if item.id == claim.item_id:
                since = pos_since if item.created_at is None else max(item.created_at, pos_since)
                return _Level(price=item.price, since=since)
        return None

    async def sweep_all(self, symbols: Sequence[str] | None = None) -> None:
        target = list(symbols) if symbols is not None else (
            list(await self._all_symbols_fn()) if self._all_symbols_fn is not None else []
        )
        for symbol in target:
            try:
                mp = await self.prices.mark(symbol)
                await self.check_on_price_update(symbol, mp)
            except BizException:
                logger.debug("[FuturesLiq] Sweep skipped symbol=%s price unavailable", symbol)
            except Exception as exc:
                logger.error("[FuturesLiq] Sweep failed symbol=%s err=%s", symbol, exc)


class FuturesSettlementService:
    """Resting limit order trigger/fill settlement and funding fee charging."""

    def __init__(
        self,
        repo: Any,
        ledger_repo: AtomicLedgerRepoProtocol,
        lock_registry: FairLockRegistry,
        bracket_registry: FuturesLeverageBracketRegistry,
        prices: FuturesPrices,
        position_index: FuturesPositionIndexService,
        risk_service: FuturesRiskService,
        cross_margin: CrossMarginService,
        cross_liquidation: CrossLiquidationService,
        event_publisher: TradeEventPublisher,
        limit_index: LimitOrderIndexProtocol,
        cleanup: ClosedPositionCleanup,
        *,
        config: FuturesConfig | None = None,
        now_ms_fn: Callable[[], int] | None = None,
    ) -> None:
        self.repo = repo
        self.ledger_repo = ledger_repo
        self.lock_registry = lock_registry
        self.bracket_registry = bracket_registry
        self.prices = prices
        self.position_index = position_index
        self.risk_service = risk_service
        self.cross_margin = cross_margin
        self.cross_liquidation = cross_liquidation
        self.event_publisher = event_publisher
        self.limit_index = limit_index
        self.cleanup = cleanup
        self.config = config or FuturesConfig()
        self._now_ms = now_ms_fn or now_ms

    # ==================== Limit Order Triggers ====================

    async def limit_hits(self, symbol: str, ticks: Sequence[PriceTick]) -> list[TradeHit]:
        crossed_list = await self.limit_index.crossed_futures(
            symbol,
            ticks,
            lambda oid: self.repo.select_order_by_id(oid),
        )
        hits: list[TradeHit] = []
        for crossed in crossed_list:
            order: FuturesOrderRow = crossed.order

            async def _run(_order: FuturesOrderRow = order, _price: Decimal = crossed.price) -> None:
                await self.trigger_limit_order(_order, _price)

            hits.append(TradeHit(tick=crossed.tick, stop_loss=False, user_id=order.user_id, run=_run))
        return hits

    async def trigger_limit_order(self, pending: FuturesOrderRow, trigger_price: Decimal) -> None:
        order_id = pending.id
        try:
            affected = await self.repo.cas_update_to_triggered(order_id, trigger_price)
            await self.limit_index.remove_futures(pending)
            if affected == 0:
                return
            order = await self.repo.select_order_by_id(order_id)
            if order is not None:
                await self.process_triggered_order(order)
        except Exception as exc:
            logger.error("Futures limit trigger failed orderId=%s err=%s", order_id, exc, exc_info=exc)

    async def process_triggered_order(self, order: FuturesOrderRow) -> None:
        if order.status != OrderStatus.TRIGGERED.value:
            return

        if not order.order_side.startswith("OPEN"):
            if order.position_id is None:
                # Legacy INCREASE_* without position_id or malformed order: process directly
                await self._process_locked(order)
                return
            lease = await self.lock_registry.try_lock_as_system(FairLockRegistry.position_key(order.position_id))
            if lease is None:
                logger.warning("Futures limit close lock timeout orderId=%s posId=%s", order.id, order.position_id)
                return
            try:
                await self._process_locked(order)
            finally:
                lease.release()
            return

        sym_lease = await self.lock_registry.try_lock_as_system(
            FairLockRegistry.symbol_key(order.user_id, order.symbol)
        )
        if sym_lease is None:
            logger.warning("Futures limit open sym lock timeout orderId=%s", order.id)
            return
        try:
            side = PositionSide.LONG.value if "LONG" in order.order_side else PositionSide.SHORT.value
            existing = await self.repo.select_open_positions(user_id=order.user_id, symbol=order.symbol)
            same_side = next((p for p in existing if p.side == side), None)
            if same_side is None:
                await self._process_locked(order)
                return
            pos_lease = await self.lock_registry.try_lock_as_system(FairLockRegistry.position_key(same_side.id))
            if pos_lease is None:
                logger.warning("Futures limit open pos lock timeout orderId=%s posId=%s", order.id, same_side.id)
                return
            try:
                await self._process_locked(order)
            finally:
                pos_lease.release()
        finally:
            sym_lease.release()

    async def _process_locked(self, order: FuturesOrderRow) -> None:
        async with self.repo.tx() as conn:
            await self._do_process_triggered_order(conn, order)

    async def _do_process_triggered_order(self, conn: Any, order: FuturesOrderRow) -> None:
        if order.status != OrderStatus.TRIGGERED.value:
            return
        processing = await self.repo.cas_mark_processing(order.id, conn=conn)
        if processing == 0:
            return
        order.status = OrderStatus.PROCESSING.value

        user = await self.repo.select_user_by_id(order.user_id, conn=conn)
        if user is not None and user.is_bankrupt:
            await self.repo.cas_cancel_order(order.id, OrderStatus.PROCESSING.value, "BANKRUPT", conn=conn)
            return

        if order.order_side.startswith("INCREASE"):
            await self._cancel_triggered_and_refund(conn, order, "increase_removed")
            return

        if order.order_side.startswith("CLOSE"):
            await self._process_triggered_close_order(conn, order)
        else:
            await self._process_triggered_open_order(conn, order)

    async def _process_triggered_open_order(self, conn: Any, order: FuturesOrderRow) -> None:
        is_cross = order.margin_mode == MarginMode.CROSS.value
        side = PositionSide.LONG.value if "LONG" in order.order_side else PositionSide.SHORT.value

        same_side: FuturesPositionRow | None = None
        for p in await self.repo.select_open_positions(user_id=order.user_id, symbol=order.symbol, conn=conn):
            if p.is_cross != is_cross:
                await self._cancel_triggered_and_refund(conn, order, "margin_mode_conflict")
                return
            if p.leverage != order.leverage:
                await self._cancel_triggered_and_refund(conn, order, "leverage_mismatch")
                return
            if p.side == side:
                same_side = p

        assert order.limit_price is not None
        execute_price = order.limit_price
        quantity = order.quantity
        bracket_qty = same_side.quantity + quantity if same_side is not None else quantity
        max_lev = self.bracket_registry.get_effective_max_leverage(order.symbol, execute_price * bracket_qty)
        if order.leverage > max_lev:
            await self._cancel_triggered_and_refund(conn, order, "leverage_not_allowed")
            return

        filled_at = self._now_ms()
        if order.stop_losses:
            for sl in order.stop_losses:
                sl.created_at = filled_at
        if order.take_profits:
            for tp in order.take_profits:
                tp.created_at = filled_at

        if same_side is not None:
            await self._fill_open_order_into_position(conn, order, same_side, execute_price)
            return

        position_value = round2(execute_price * quantity)
        margin = round2_ceil(position_value / Decimal(order.leverage))
        commission = self.config.calculate_commission(position_value, is_close=False, is_taker=False)
        if not await self._charge_open_fill(conn, order, margin, commission):
            return

        pos = FuturesPositionRow(
            id=0,
            user_id=order.user_id,
            symbol=order.symbol,
            side=side,
            margin_mode=order.margin_mode,
            leverage=order.leverage,
            quantity=quantity,
            entry_price=execute_price,
            margin=margin,
            funding_fee_total=_ZERO,
            stop_losses=order.stop_losses,
            take_profits=order.take_profits,
            status="OPEN",
        )
        await self.repo.insert_position(pos, conn=conn)

        filled = await self.repo.cas_update_to_filled(
            order.id,
            pos.id,
            quantity,
            execute_price,
            position_value,
            commission,
            margin,
            None,
            conn=conn,
        )
        if filled == 0:
            raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)

        await self.position_index.register_position_index(pos)
        if is_cross:
            await self.cross_margin.refresh_user_index(order.user_id)

        await self.event_publisher.publish_after_commit(
            TradeEvent(
                type=TradeEvent.LIMIT_FILLED,
                user_id=order.user_id,
                position_id=pos.id,
                order_id=order.id,
                symbol=order.symbol,
                side=pos.side,
                quantity=quantity,
                price=execute_price,
                pnl=None,
                at=self._now_ms(),
            )
        )

    async def _fill_open_order_into_position(
        self,
        conn: Any,
        order: FuturesOrderRow,
        position: FuturesPositionRow,
        execute_price: Decimal,
    ) -> None:
        add_qty = order.quantity
        leverage = position.leverage
        old_qty = position.quantity
        new_qty = old_qty + add_qty

        try:
            merged_sl = merge_sl_list(position.stop_losses, order.stop_losses, old_qty, position.side)
            merged_tp = merge_tp_list(position.take_profits, order.take_profits, old_qty, position.side)
        except BizException:
            await self._cancel_triggered_and_refund(conn, order, "sltp_split_limit")
            return

        add_value = round2(execute_price * add_qty)
        add_margin = round2_ceil(add_value / Decimal(leverage))
        commission = self.config.calculate_commission(add_value, is_close=False, is_taker=False)
        if not await self._charge_open_fill(conn, order, add_margin, commission):
            return

        new_entry = weighted_avg_entry(position.entry_price, old_qty, execute_price, add_qty)
        affected = await self.repo.atomic_increase_position(
            position.id,
            new_entry,
            add_qty,
            add_margin,
            conn=conn,
        )
        if affected == 0:
            raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)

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
            await self.cross_margin.refresh_user_index(order.user_id)

        filled = await self.repo.cas_update_to_filled(
            order.id,
            position.id,
            add_qty,
            execute_price,
            add_value,
            commission,
            add_margin,
            None,
            conn=conn,
        )
        if filled == 0:
            raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)

    async def _charge_open_fill(
        self,
        conn: Any,
        order: FuturesOrderRow,
        margin: Decimal,
        commission: Decimal,
    ) -> bool:
        frozen_amount = order.frozen_amount or _ZERO
        extra = margin + commission - frozen_amount
        if extra > _ZERO:
            await self.repo.select_user_for_update(order.user_id, conn=conn)
            account = await self.cross_margin.snapshot(order.user_id, conn=conn)
            if account.available < extra:
                await self._cancel_triggered_and_refund(conn, order, "insufficient_available")
                return False

        if order.margin_mode == MarginMode.CROSS.value:
            await self.ledger_repo.atomic_settle_balance(
                conn,
                order.user_id,
                -commission,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_OPEN_FEE,
                    ref_type="FUTURES_ORDER",
                    ref_id=order.id,
                    symbol=order.symbol,
                ),
            )
            return True

        if extra > _ZERO:
            after_bal = await self.ledger_repo.atomic_deduct_balance(
                conn,
                order.user_id,
                extra,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_LIMIT_DEDUCT,
                    ref_type="FUTURES_ORDER",
                    ref_id=order.id,
                    symbol=order.symbol,
                ),
            )
            if after_bal is None:
                await self._cancel_triggered_and_refund(conn, order, "insufficient_balance")
                return False

        after_frozen = await self.ledger_repo.atomic_consume_frozen(
            conn,
            order.user_id,
            frozen_amount,
            LedgerMeta(
                biz_type=LedgerBizType.FUTURES_LIMIT_DEDUCT,
                ref_type="FUTURES_ORDER",
                ref_id=order.id,
                symbol=order.symbol,
            ),
        )
        if after_frozen is None:
            raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)

        if extra < _ZERO:
            await self.ledger_repo.atomic_add_balance(
                conn,
                order.user_id,
                -extra,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_LIMIT_REFUND,
                    ref_type="FUTURES_ORDER",
                    ref_id=order.id,
                    symbol=order.symbol,
                ),
            )
        return True

    async def _process_triggered_close_order(self, conn: Any, order: FuturesOrderRow) -> None:
        if order.position_id is None:
            await self.repo.cas_update_order_status(
                order.id, OrderStatus.PROCESSING.value, OrderStatus.CANCELLED.value, conn=conn
            )
            return
        position = await self.repo.select_position_by_id(order.position_id, conn=conn)
        if position is None or position.status != "OPEN":
            await self.repo.cas_update_order_status(
                order.id, OrderStatus.PROCESSING.value, OrderStatus.CANCELLED.value, conn=conn
            )
            return

        assert order.limit_price is not None
        close_qty = min(order.quantity, position.quantity)
        execute_price = order.limit_price
        is_full_close = close_qty == position.quantity

        margin_part = (
            position.margin
            if is_full_close
            else (position.margin * close_qty / position.quantity).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        )
        fill = close_fill(position, execute_price, close_qty, margin_part, self.config, is_taker=False)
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
                await self.repo.cas_update_order_status(
                    order.id, OrderStatus.PROCESSING.value, OrderStatus.CANCELLED.value, conn=conn
                )
                return
            await self.cleanup.run(conn, position)
        else:
            affected = await self.repo.atomic_partial_close(position.id, close_qty, margin_part, conn=conn)
            if affected == 0:
                await self.repo.cas_update_order_status(
                    order.id, OrderStatus.PROCESSING.value, OrderStatus.CANCELLED.value, conn=conn
                )
                return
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
                order.user_id,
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
                    order.user_id,
                    return_amount,
                    LedgerMeta(
                        biz_type=LedgerBizType.FUTURES_CLOSE_SETTLE,
                        ref_type="FUTURES_ORDER",
                        ref_id=order.id,
                        symbol=position.symbol,
                    ),
                )

        filled = await self.repo.cas_update_to_filled(
            order.id,
            None,
            close_qty,
            fill.price,
            close_value,
            fill.commission,
            None,
            fill.pnl,
            conn=conn,
        )
        if filled == 0:
            raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)

    async def _cancel_triggered_and_refund(self, conn: Any, order: FuturesOrderRow, reason: str) -> None:
        affected = await self.repo.cas_cancel_order(order.id, OrderStatus.PROCESSING.value, reason, conn=conn)
        if affected == 0:
            return
        frozen = order.frozen_amount
        if order.margin_mode != MarginMode.CROSS.value and frozen is not None and frozen > _ZERO:
            after_frozen = await self.ledger_repo.atomic_consume_frozen(
                conn,
                order.user_id,
                frozen,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_LIMIT_DEDUCT,
                    ref_type="FUTURES_ORDER",
                    ref_id=order.id,
                    symbol=order.symbol,
                ),
            )
            if after_frozen is None:
                raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)
            await self.ledger_repo.atomic_add_balance(
                conn,
                order.user_id,
                frozen,
                LedgerMeta(
                    biz_type=LedgerBizType.FUTURES_LIMIT_UNFREEZE,
                    ref_type="FUTURES_ORDER",
                    ref_id=order.id,
                    symbol=order.symbol,
                ),
            )

    async def execute_triggered_orders(self) -> int:
        triggered = await self.repo.select_triggered_limit_orders()
        if not triggered:
            return 0
        await asyncio.gather(*(self.process_triggered_order(o) for o in triggered), return_exceptions=True)
        return len(triggered)

    async def reconcile_limit_order_index(self) -> int:
        pending = await self.repo.select_pending_limit_orders()
        for order in pending:
            await self.limit_index.add_futures(order)
        return len(pending)

    # ==================== Funding Fee Settlement ====================

    async def charge_funding_fee(
        self,
        symbol: str,
        funding_time: int,
        rate: Decimal,
        positions: Sequence[FuturesPositionRow],
    ) -> tuple[int, int]:
        fail_count = 0
        for pos in positions:
            try:
                if not await self.charge_funding_fee_one(pos, rate):
                    fail_count += 1
            except Exception as exc:
                logger.error("Futures funding fee charge failed posId=%s err=%s", pos.id, exc, exc_info=exc)
                fail_count += 1
        ok_count = len(positions) - fail_count
        logger.info(
            "Funding settled symbol=%s fundingTime=%s rate=%s ok=%d failed=%d",
            symbol,
            funding_time,
            rate,
            ok_count,
            fail_count,
        )
        return ok_count, fail_count

    async def charge_funding_fee_one(self, pos: FuturesPositionRow, rate: Decimal) -> bool:
        mark_price = await self._mark_price_or_none(pos.symbol)
        lease = await self.lock_registry.try_lock_as_system(FairLockRegistry.position_key(pos.id))
        if lease is None:
            logger.warning("Futures funding lock timeout posId=%s", pos.id)
            return False

        try:
            async with self.repo.tx() as conn:
                result = await self._do_charge_funding_fee_one(conn, pos.id, rate, mark_price)
        finally:
            lease.release()

        if result.check_liquidation:
            if pos.is_cross:
                await self.cross_liquidation.check_user(pos.user_id)
            else:
                latest = await self.repo.select_position_by_id(pos.id)
                if latest is not None and latest.status == "OPEN":
                    price = await self._mark_price_or_none(latest.symbol)
                    if price is not None:
                        await self.risk_service.check_and_liquidate(latest.id, price)
        return result.success

    async def _do_charge_funding_fee_one(
        self,
        conn: Any,
        position_id: int,
        rate: Decimal,
        mark_price: Decimal | None,
    ) -> FundingFeeChargeResult:
        pos = await self.repo.select_position_by_id(position_id, conn=conn)
        if pos is None or pos.status != "OPEN":
            return FundingFeeChargeResult(success=False, check_liquidation=False)

        notional_price = mark_price if mark_price is not None else pos.entry_price
        notional = notional_price * pos.quantity
        transfer = funding_transfer(pos.side, notional, rate)
        if transfer == _ZERO:
            return FundingFeeChargeResult(success=True, check_liquidation=False)

        if pos.is_cross:
            await self.cross_margin.settle(
                conn,
                pos.user_id,
                -transfer,
                LedgerMeta(
                    biz_type=(
                        LedgerBizType.FUNDING_FEE_PAY if transfer > _ZERO else LedgerBizType.FUNDING_FEE_RECV
                    ),
                    ref_type="POSITION",
                    ref_id=pos.id,
                    symbol=pos.symbol,
                ),
            )
            added = await self.repo.atomic_add_funding_fee_total(pos.id, transfer, conn=conn)
            if added == 0:
                raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)
            return FundingFeeChargeResult(success=True, check_liquidation=(transfer > _ZERO))

        # Isolated receiver (transfer < 0)
        if transfer < _ZERO:
            await self.ledger_repo.atomic_add_balance(
                conn,
                pos.user_id,
                -transfer,
                LedgerMeta(
                    biz_type=LedgerBizType.FUNDING_FEE_RECV,
                    ref_type="POSITION",
                    ref_id=pos.id,
                    symbol=pos.symbol,
                ),
            )
            added = await self.repo.atomic_add_funding_fee_total(pos.id, transfer, conn=conn)
            if added == 0:
                raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)
            return FundingFeeChargeResult(success=True, check_liquidation=False)

        # Isolated payer 3-tier fallback: (1) balance -> (2) margin -> (3) zero remaining margin + liq check
        fee = transfer
        after_pay = await self.ledger_repo.atomic_deduct_balance(
            conn,
            pos.user_id,
            fee,
            LedgerMeta(
                biz_type=LedgerBizType.FUNDING_FEE_PAY,
                ref_type="POSITION",
                ref_id=pos.id,
                symbol=pos.symbol,
            ),
        )
        if after_pay is not None:
            added = await self.repo.atomic_add_funding_fee_total(pos.id, fee, conn=conn)
            if added == 0:
                raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)
            return FundingFeeChargeResult(success=True, check_liquidation=False)

        # Tier 2: deduct full fee from isolated position margin
        margin_after = await self.ledger_repo.atomic_deduct_funding_fee_from_margin(
            conn,
            pos.user_id,
            pos.id,
            fee,
            LedgerMeta(
                biz_type=LedgerBizType.FUNDING_FEE_FROM_MARGIN,
                ref_type="POSITION",
                ref_id=pos.id,
                symbol=pos.symbol,
            ),
        )
        if margin_after is not None:
            liq_price = self.position_index.calc_static_liq_price(
                pos.symbol,
                pos.side,
                pos.entry_price,
                margin_after,
                pos.quantity,
            )
            await self.position_index.update_liquidation_price(pos.id, pos.symbol, pos.side, liq_price)
            return FundingFeeChargeResult(success=True, check_liquidation=False)

        # Tier 3: lock margin row, zero out remaining margin, and request post-tx liquidation check
        deducted = await self.repo.select_margin_for_update(pos.id, conn=conn)
        if deducted is None or deducted <= _ZERO:
            return FundingFeeChargeResult(success=False, check_liquidation=False)

        margin_zero = await self.ledger_repo.atomic_zero_margin_for_funding(
            conn,
            pos.user_id,
            pos.id,
            deducted,
            LedgerMeta(
                biz_type=LedgerBizType.FUNDING_FEE_FROM_MARGIN,
                ref_type="POSITION",
                ref_id=pos.id,
                symbol=pos.symbol,
            ),
        )
        if margin_zero is not None:
            updated = await self.repo.select_position_by_id(pos.id, conn=conn)
            if updated is not None and updated.status == "OPEN":
                liq_price = self.position_index.calc_static_liq_price(
                    updated.symbol,
                    updated.side,
                    updated.entry_price,
                    updated.margin,
                    updated.quantity,
                )
                await self.position_index.update_liquidation_price(updated.id, updated.symbol, updated.side, liq_price)
            return FundingFeeChargeResult(success=True, check_liquidation=True)
        return FundingFeeChargeResult(success=False, check_liquidation=False)

    async def _mark_price_or_none(self, symbol: str) -> Decimal | None:
        try:
            return await self.prices.mark(symbol)
        except Exception:
            return None


class FundingRateService:
    """60s funding period rollover detector & Binance `/fapi/v1/fundingRate` settler.

    Exact parity with `FundingRateService.java`:
    - Tracks `futures:funding:next:{symbol}` (TTL 3 days) against feed's `market:funding:{symbol}`.
    - Ignores Binance funding interval changes when `now < seen_next - 60_000`.
    - Matches Binance REST `/fapi/v1/fundingRate` within ±60_000ms of `seen_next`.
    - Updates `seen_next` BEFORE charging positions with `created_at < seen_next`.
    """

    NEXT_KEY_PREFIX = "futures:funding:next:"
    NEXT_TTL_SEC = 3 * 24 * 3600
    FUNDING_TIME_MATCH_MS = 60_000
    FUNDING_HISTORY_LIMIT = 10
    FUNDING_REQUEST_GAP_SEC = 0.3

    def __init__(
        self,
        rest_client: BinanceRestClient,
        cache: CacheService,
        repo: Any,
        settlement_service: FuturesSettlementService,
        *,
        now_ms_fn: Callable[[], int] | None = None,
        request_gap_sec: float = FUNDING_REQUEST_GAP_SEC,
    ) -> None:
        self.rest_client = rest_client
        self.cache = cache
        self.repo = repo
        self.settlement_service = settlement_service
        self._now_ms = now_ms_fn or now_ms
        self._request_gap_sec = request_gap_sec
        self._settling = asyncio.Lock()

    async def query(self, symbol: str) -> FundingRateView | None:
        """Read-only funding rate lookup from feed cache (never calls Binance REST)."""
        fr = await self.cache.get_funding_rate(symbol)
        if fr is None:
            return None
        return FundingRateView(
            symbol=symbol,
            rate=fr.rate,
            fetched_at=fr.updated_at,
            next_time=fr.next_time,
        )

    async def settle_due(self) -> None:
        if self._settling.locked():
            return
        async with self._settling:
            now = self._now_ms()
            open_positions: list[FuturesPositionRow] = await self.repo.select_open_positions()
            by_symbol: dict[str, list[FuturesPositionRow]] = {}
            for pos in open_positions:
                by_symbol.setdefault(pos.symbol, []).append(pos)

            requested = False
            for symbol, sym_positions in by_symbol.items():
                funding = await self.cache.get_funding_rate(symbol)
                if funding is None:
                    continue
                next_ts = funding.next_time
                seen = await self._seen_next(symbol)
                if seen is None:
                    await self._put_seen_next(symbol, next_ts)
                    continue
                if next_ts == seen:
                    continue
                if now < seen - self.FUNDING_TIME_MATCH_MS:
                    # Interval changed by Binance before due time; not a settlement.
                    await self._put_seen_next(symbol, next_ts)
                    continue

                due_positions = self.opened_before(sym_positions, seen)
                if not due_positions:
                    await self._put_seen_next(symbol, next_ts)
                    continue

                if requested and self._request_gap_sec > 0:
                    await asyncio.sleep(self._request_gap_sec)
                requested = True

                raw_hist = await self.rest_client.get_funding_rate_history(symbol, self.FUNDING_HISTORY_LIMIT)
                history = self.parse_history(raw_hist, symbol)
                if history is None:
                    continue

                rate = self.rate_at(history, seen)
                if rate is None:
                    if not history or max(history) <= seen + self.FUNDING_TIME_MATCH_MS:
                        # Record not published yet; retry next minute.
                        continue
                    logger.warning("Funding history missing period symbol=%s seen=%s; skipping", symbol, seen)
                    await self._put_seen_next(symbol, next_ts)
                    continue

                low_miss = seen + self.FUNDING_TIME_MATCH_MS
                high_miss = max(low_miss, next_ts - self.FUNDING_TIME_MATCH_MS)
                missed = sorted(ts for ts in history if low_miss <= ts < high_miss)
                if missed:
                    logger.warning("Funding periods missed during downtime symbol=%s periods=%s", symbol, missed)

                # Advance seen_next BEFORE charging to prevent double-charge.
                await self._put_seen_next(symbol, next_ts)
                await self.settlement_service.charge_funding_fee(symbol, seen, rate, due_positions)

    async def _seen_next(self, symbol: str) -> int | None:
        val = await self.cache.get(self.NEXT_KEY_PREFIX + symbol)
        return int(val) if val is not None else None

    async def _put_seen_next(self, symbol: str, next_ts: int) -> None:
        await self.cache.set(self.NEXT_KEY_PREFIX + symbol, str(next_ts), ttl_sec=self.NEXT_TTL_SEC)

    @staticmethod
    def opened_before(positions: Sequence[FuturesPositionRow], funding_time_ms: int) -> list[FuturesPositionRow]:
        cutoff = datetime.fromtimestamp(funding_time_ms / 1000.0)
        return [p for p in positions if p.created_at is not None and p.created_at < cutoff]

    @staticmethod
    def parse_history(raw_json: str | None, symbol: str) -> dict[int, Decimal] | None:
        if raw_json is None:
            return None
        try:
            arr = json.loads(raw_json, parse_float=Decimal)
            out: dict[int, Decimal] = {}
            for item in arr:
                ft = int(item.get("fundingTime", 0))
                fr_raw = item.get("fundingRate")
                if fr_raw is not None:
                    out[ft] = Decimal(str(fr_raw))
            return out
        except Exception as exc:
            logger.warning("Failed to parse funding history symbol=%s: %s", symbol, exc)
            return None

    @classmethod
    def rate_at(cls, history: dict[int, Decimal], funding_time_ms: int) -> Decimal | None:
        lower = funding_time_ms - cls.FUNDING_TIME_MATCH_MS
        upper = funding_time_ms + cls.FUNDING_TIME_MATCH_MS
        candidates = sorted(ts for ts in history if ts >= lower)
        if not candidates:
            return None
        best = candidates[0]
        return history[best] if best < upper else None
