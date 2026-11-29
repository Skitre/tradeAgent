"""Redis ZSet index manager for isolated liquidation and SL/TP triggers + static liquidation price math.

Exact parity with `FuturesPositionIndexServiceImpl.java`.
Keys:
- `futures:liq:long:{sym}`, `futures:liq:short:{sym}` (member=`str(pos_id)`, score=`liq_price`)
- `futures:sl:long:{sym}`, `futures:sl:short:{sym}` (member=`f"{pos_id}:{sl_id}"`, score=`sl_price`)
- `futures:tp:long:{sym}`, `futures:tp:short:{sym}` (member=`f"{pos_id}:{tp_id}"`, score=`tp_price`)
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from wiib_common.enums import ErrorCode, PositionSide
from wiib_common.exceptions import BizException
from wiib_common.redis_client import CacheService
from wiib_common.schemas import FuturesBracketDTO, SlTpItem
from wiib_sim.futures.brackets import FuturesLeverageBracketRegistry
from wiib_sim.futures.models import (
    LIQ_LONG_PREFIX,
    LIQ_SHORT_PREFIX,
    SL_LONG_PREFIX,
    SL_SHORT_PREFIX,
    TP_LONG_PREFIX,
    TP_SHORT_PREFIX,
    FuturesPositionRow,
)

logger = logging.getLogger(__name__)

_Q8 = Decimal("0.00000001")
_ONE = Decimal("1")


class FuturesPositionIndexService:
    """Manages Redis ZSet indexes for isolated liquidation & SL/TP triggers, plus static liq price calculation."""

    def __init__(
        self,
        repo: Any,
        cache: CacheService,
        bracket_registry: FuturesLeverageBracketRegistry,
    ) -> None:
        self.repo = repo
        self.cache = cache
        self.bracket_registry = bracket_registry

    @staticmethod
    def liq_key(symbol: str, side: str) -> str:
        return (LIQ_LONG_PREFIX if side == PositionSide.LONG.value else LIQ_SHORT_PREFIX) + symbol

    @staticmethod
    def sl_key(symbol: str, side: str) -> str:
        return (SL_LONG_PREFIX if side == PositionSide.LONG.value else SL_SHORT_PREFIX) + symbol

    @staticmethod
    def tp_key(symbol: str, side: str) -> str:
        return (TP_LONG_PREFIX if side == PositionSide.LONG.value else TP_SHORT_PREFIX) + symbol

    @staticmethod
    def member(position_id: int, item_id: str) -> str:
        return f"{position_id}:{item_id}"

    # ==================== Cold-Start / Hourly Reconciliation ====================

    async def reconcile_position_index(self) -> tuple[int, int]:
        """Rebuild all OPEN positions' LIQ/SL/TP ZSet entries from PostgreSQL."""
        positions = await self.repo.select_open_positions()
        ok = 0
        failed = 0
        for pos in positions:
            try:
                await self.register_position_index(pos)
                ok += 1
            except Exception as exc:
                failed += 1
                logger.warning(
                    "Reconcile futures position index failed posId=%s symbol=%s side=%s: %s",
                    pos.id,
                    pos.symbol,
                    pos.side,
                    exc,
                )
        logger.info("Reconciled futures position index total=%d ok=%d failed=%d", len(positions), ok, failed)
        return ok, failed

    # ==================== Registration & Unregistration ====================

    async def register_position_index(self, position: FuturesPositionRow) -> None:
        # Must compute/register liquidation first: unconfigured symbol fails here before writing SL/TP.
        await self.register_liquidation(position)
        await self.register_stop_losses(position.id, position.symbol, position.side, position.stop_losses)
        await self.register_take_profits(position.id, position.symbol, position.side, position.take_profits)

    async def register_liquidation(self, position: FuturesPositionRow) -> None:
        """Register static isolated liquidation price; cross positions are managed by CrossLiquidationService."""
        if position.is_cross:
            return
        liq_price = self.calc_static_liq_price(
            position.symbol,
            position.side,
            position.entry_price,
            position.margin,
            position.quantity,
        )
        await self.cache.zadd(self.liq_key(position.symbol, position.side), str(position.id), float(liq_price))

    async def unregister_all(self, position: FuturesPositionRow) -> None:
        # Always remove LIQ unconditionally (resilient against legacy margin-mode migrations).
        await self.cache.zrem(self.liq_key(position.symbol, position.side), str(position.id))
        await self.unregister_stop_losses(position.id, position.symbol, position.side, position.stop_losses)
        await self.unregister_take_profits(position.id, position.symbol, position.side, position.take_profits)

    async def update_liquidation_price(
        self,
        position_id: int,
        symbol: str,
        side: str,
        liq_price: Decimal,
    ) -> None:
        key = self.liq_key(symbol, side)
        existing = await self.cache.zscore(key, str(position_id))
        if existing is not None:
            await self.cache.zadd(key, str(position_id), float(liq_price))

    async def register_stop_losses(
        self,
        position_id: int,
        symbol: str,
        side: str,
        stop_losses: Sequence[SlTpItem] | None,
    ) -> None:
        if not stop_losses:
            return
        key = self.sl_key(symbol, side)
        for sl in stop_losses:
            if sl.id is None:
                continue
            await self.cache.zadd(key, self.member(position_id, sl.id), float(sl.price))

    async def register_take_profits(
        self,
        position_id: int,
        symbol: str,
        side: str,
        take_profits: Sequence[SlTpItem] | None,
    ) -> None:
        if not take_profits:
            return
        key = self.tp_key(symbol, side)
        for tp in take_profits:
            if tp.id is None:
                continue
            await self.cache.zadd(key, self.member(position_id, tp.id), float(tp.price))

    async def unregister_stop_losses(
        self,
        position_id: int,
        symbol: str,
        side: str,
        stop_losses: Sequence[SlTpItem] | None,
    ) -> None:
        if not stop_losses:
            return
        key = self.sl_key(symbol, side)
        for sl in stop_losses:
            if sl.id is None:
                continue
            await self.cache.zrem(key, self.member(position_id, sl.id))

    async def unregister_take_profits(
        self,
        position_id: int,
        symbol: str,
        side: str,
        take_profits: Sequence[SlTpItem] | None,
    ) -> None:
        if not take_profits:
            return
        key = self.tp_key(symbol, side)
        for tp in take_profits:
            if tp.id is None:
                continue
            await self.cache.zrem(key, self.member(position_id, tp.id))

    async def sync_protection_index(
        self,
        position: FuturesPositionRow,
        sls: Sequence[SlTpItem] | None,
        tps: Sequence[SlTpItem] | None,
    ) -> None:
        """Diff and sync SL/TP trigger ZSets after same-side position merge."""
        if sls is not None:
            old_sl = position.stop_losses or []
            new_ids = {y.id for y in sls}
            old_ids = {x.id for x in old_sl}
            removed = [x for x in old_sl if x.id not in new_ids]
            added = [y for y in sls if y.id not in old_ids]
            await self.unregister_stop_losses(position.id, position.symbol, position.side, removed)
            await self.register_stop_losses(position.id, position.symbol, position.side, added)
        if tps is not None:
            old_tp = position.take_profits or []
            new_ids = {y.id for y in tps}
            old_ids = {x.id for x in old_tp}
            removed = [x for x in old_tp if x.id not in new_ids]
            added = [y for y in tps if y.id not in old_ids]
            await self.unregister_take_profits(position.id, position.symbol, position.side, removed)
            await self.register_take_profits(position.id, position.symbol, position.side, added)

    # ==================== Atomic Trigger Claim ====================

    async def claim_liq_long(self, symbol: str, min_price: Decimal) -> dict[str, float]:
        return await self.cache.zrange_by_score_and_remove(
            LIQ_LONG_PREFIX + symbol,
            float(min_price),
            "+inf",
        )

    async def claim_liq_short(self, symbol: str, max_price: Decimal) -> dict[str, float]:
        return await self.cache.zrange_by_score_and_remove(
            LIQ_SHORT_PREFIX + symbol,
            0,
            float(max_price),
        )

    async def claim_sl_long(self, symbol: str, min_price: Decimal) -> dict[str, float]:
        return await self.cache.zrange_by_score_and_remove(
            SL_LONG_PREFIX + symbol,
            float(min_price),
            "+inf",
        )

    async def claim_sl_short(self, symbol: str, max_price: Decimal) -> dict[str, float]:
        return await self.cache.zrange_by_score_and_remove(
            SL_SHORT_PREFIX + symbol,
            0,
            float(max_price),
        )

    async def claim_tp_long(self, symbol: str, max_price: Decimal) -> dict[str, float]:
        return await self.cache.zrange_by_score_and_remove(
            TP_LONG_PREFIX + symbol,
            0,
            float(max_price),
        )

    async def claim_tp_short(self, symbol: str, min_price: Decimal) -> dict[str, float]:
        return await self.cache.zrange_by_score_and_remove(
            TP_SHORT_PREFIX + symbol,
            float(min_price),
            "+inf",
        )

    # ==================== Isolated Static Liquidation Price Formula ====================

    def calc_static_liq_price(
        self,
        symbol: str,
        side: str,
        entry_price: Decimal,
        margin: Decimal,
        quantity: Decimal,
    ) -> Decimal:
        """Exact Binance static liquidation price across notional MMR brackets (scale 8 HALF_UP).

        LONG:  (entry * qty - margin - maint_amount) / (qty * (1 - mmr))
        SHORT: (entry * qty + margin + maint_amount) / (qty * (1 + mmr))
        """
        notional = entry_price * quantity
        brackets = self.bracket_registry.get_brackets(symbol)
        if not brackets:
            raise BizException(ErrorCode.FUTURES_SYMBOL_NOT_CONFIGURED)

        entry_bracket = self.bracket_registry.find_bracket(symbol, notional)
        entry_bracket_price: Decimal | None = None
        last_idx = len(brackets) - 1

        for idx, bracket in enumerate(brackets):
            liq_price = self._calc_liq_price_by_bracket(side, notional, margin, quantity, bracket)
            if entry_bracket_price is None and entry_bracket is not None and entry_bracket.tier == bracket.tier:
                entry_bracket_price = liq_price

            liq_notional = liq_price * quantity
            is_last = idx == last_idx
            if self._is_in_bracket(liq_notional, bracket, is_last):
                return liq_price

        if entry_bracket_price is not None:
            return entry_bracket_price
        return self._calc_liq_price_by_bracket(side, notional, margin, quantity, brackets[-1])

    @staticmethod
    def _calc_liq_price_by_bracket(
        side: str,
        notional: Decimal,
        margin: Decimal,
        quantity: Decimal,
        bracket: FuturesBracketDTO,
    ) -> Decimal:
        mmr = bracket.mmr
        maint = bracket.maint_amount
        if side == PositionSide.LONG.value:
            num = notional - margin - maint
            den = quantity * (_ONE - mmr)
        else:
            num = notional + margin + maint
            den = quantity * (_ONE + mmr)
        return (num / den).quantize(_Q8, rounding=ROUND_HALF_UP)

    @staticmethod
    def _is_in_bracket(notional: Decimal, bracket: FuturesBracketDTO, is_last: bool) -> bool:
        if notional < bracket.notional_floor:
            return False
        return is_last or notional < bracket.notional_cap
