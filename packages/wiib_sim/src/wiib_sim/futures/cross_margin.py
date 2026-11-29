"""Cross-margin account snapshot, safe-price band registry, and cross-margin liquidation engine.

Exact parity with:
- `CrossBandRegistry.java`
- `CrossMarginServiceImpl.java`
- `CrossLiquidationServiceImpl.java`

All calculations strictly use `decimal.Decimal`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal
from typing import Any

from wiib_common.enums import ErrorCode, LedgerBizType, MarginMode, OrderStatus, OrderType, PositionSide
from wiib_common.exceptions import BizException
from wiib_common.market.binance_rest import KlineBar
from wiib_common.market.symbols import round2
from wiib_common.redis_client import RedisClient
from wiib_sim.futures.brackets import FuturesLeverageBracketRegistry
from wiib_sim.futures.helpers import ClosedPositionCleanup, FuturesPrices, TradeNotificationService
from wiib_sim.futures.locks import FairLockRegistry
from wiib_sim.futures.models import (
    CrossAccount,
    CrossSnapshotRow,
    FuturesConfig,
    FuturesOrderRow,
    FuturesPositionRow,
    TxHooks,
    calculate_pnl,
    now_ms,
    to_epoch_ms,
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

CROSS_USERS_KEY = "futures:cross:users"
CROSS_SYM_PREFIX = "futures:cross:sym:"
CROSS_USER_SYMS_PREFIX = "futures:cross:user:"

_SAFETY = Decimal("0.7")
_TWO = Decimal("2")
_ONE = Decimal("1")
_ZERO = Decimal("0")
_Q8 = Decimal("0.00000001")
_Q2 = Decimal("0.01")


@dataclass(frozen=True, slots=True)
class _SafeBand:
    epoch: int
    ranges: dict[str, tuple[Decimal, Decimal]]


class CrossBandRegistry:
    """In-memory per-user safe-price half-width cache with monotonic epoch invalidation.

    Half-width formula:
        x = floor_8(0.7 * min(E - mm, floor_8((U - mm) / 2)) / sum_V)
    Safe range per symbol:
        [ref * (1 - x), ref * (1 + x)]
    """

    def __init__(self) -> None:
        # `epochs` is monotonically increasing and NEVER deleted so stale bands can never resurrect.
        self._epochs: dict[int, int] = {}
        self._bands: dict[int, _SafeBand] = {}

    def epoch(self, user_id: int) -> int:
        return self._epochs.get(user_id, 0)

    def bump(self, user_id: int) -> None:
        """Invalidate existing safe band immediately, plus register a second bump after tx completion."""
        self._do_bump(user_id)
        TxHooks.register_completion(lambda _committed: self._do_bump(user_id))

    def _do_bump(self, user_id: int) -> None:
        self._epochs[user_id] = self._epochs.get(user_id, 0) + 1

    def should_check(self, user_id: int, symbol: str, price: Decimal) -> bool:
        """Return True if full snapshot check is required (no band, stale epoch, missing symbol, or out of band)."""
        band = self._bands.get(user_id)
        if band is None or band.epoch != self.epoch(user_id):
            return True
        bounds = band.ranges.get(symbol)
        if bounds is None:
            return True
        low, high = bounds
        return price < low or price > high

    def put(
        self,
        user_id: int,
        expected_epoch: int,
        ranges: dict[str, tuple[Decimal, Decimal]],
    ) -> None:
        """Store band tagged with `expected_epoch` (if bumped mid-check, `should_check` rejects it naturally)."""
        self._bands[user_id] = _SafeBand(epoch=expected_epoch, ranges=ranges)

    def remove(self, user_id: int) -> None:
        """Remove band (keep epoch intact)."""
        self._bands.pop(user_id, None)

    @staticmethod
    def half_width(
        equity: Decimal,
        used_margin: Decimal,
        maintenance_margin: Decimal,
        total_notional: Decimal,
    ) -> Decimal:
        """Exact scale-8 ROUND_DOWN safe half-width ratio; returns 0 when buffer is non-positive."""
        if total_notional <= _ZERO:
            return _ZERO
        equity_buffer = equity - maintenance_margin
        outflow_floor = ((used_margin - maintenance_margin) / _TWO).quantize(_Q8, rounding=ROUND_DOWN)
        buf = min(equity_buffer, outflow_floor)
        if buf <= _ZERO:
            return _ZERO
        return ((buf * _SAFETY) / total_notional).quantize(_Q8, rounding=ROUND_DOWN)

    @staticmethod
    def ranges(
        ref_prices: Mapping[str, Decimal],
        half_width: Decimal,
    ) -> dict[str, tuple[Decimal, Decimal]]:
        """Expand safe half-width into `[ref * (1 - x), ref * (1 + x)]` per symbol (exact Decimal)."""
        low_mult = _ONE - half_width
        high_mult = _ONE + half_width
        return {sym: (ref * low_mult, ref * high_mult) for sym, ref in ref_prices.items()}


class CrossMarginService:
    """Cross-margin account snapshot, unified affordability gate, settlement, and Redis index manager."""

    def __init__(
        self,
        repo: Any,
        ledger_repo: AtomicLedgerRepoProtocol,
        prices: FuturesPrices,
        bracket_registry: FuturesLeverageBracketRegistry,
        position_index: FuturesPositionIndexService,
        redis: RedisClient,
        band_registry: CrossBandRegistry,
        bankruptcy_hook: BankruptcyHookProtocol | None = None,
    ) -> None:
        self.repo = repo
        self.ledger_repo = ledger_repo
        self.prices = prices
        self.bracket_registry = bracket_registry
        self.position_index = position_index
        self.redis = redis
        self.band_registry = band_registry
        self.bankruptcy_hook = bankruptcy_hook
        self._index_locks: dict[int, asyncio.Lock] = {}

    def _user_index_lock(self, user_id: int) -> asyncio.Lock:
        lock = self._index_locks.get(user_id)
        if lock is None:
            lock = asyncio.Lock()
            self._index_locks[user_id] = lock
        return lock

    async def rebuild_on_cold_start(self) -> int:
        """Rebuild Redis cross-margin sets from `stale_redis_users UNION db_open_cross_users`."""
        stale = await self.redis.smembers(CROSS_USERS_KEY)
        user_ids: set[int] = set(await self.repo.select_open_cross_user_ids())
        for s in stale:
            try:
                user_ids.add(int(s))
            except ValueError:
                pass
        for uid in user_ids:
            await self.refresh_user_index(uid)
        logger.info("Rebuilt cross-margin Redis index users=%d", len(user_ids))
        return len(user_ids)

    async def snapshot(
        self,
        user_id: int,
        *,
        pin_symbol: str | None = None,
        pin_price: Decimal | None = None,
        conn: Any = None,
    ) -> CrossAccount:
        """Compute cross-margin account state from single LEFT JOIN SQL."""
        rows: list[CrossSnapshotRow] = await self.repo.select_cross_snapshot(user_id, conn=conn)
        if not rows:
            raise BizException(ErrorCode.USER_NOT_FOUND)

        upnl = _ZERO
        used_margin = _ZERO
        total_mm = _ZERO
        positions: list[FuturesPositionRow] = []
        ref_prices: dict[str, Decimal] = {}

        for row in rows:
            if row.position_id is None:
                continue
            pos = self._to_position(user_id, row)
            if pos.symbol not in ref_prices:
                if pin_symbol is not None and pos.symbol == pin_symbol and pin_price is not None:
                    ref_prices[pos.symbol] = pin_price
                else:
                    ref_prices[pos.symbol] = await self._resolve_price(pos)
            price = ref_prices[pos.symbol]
            upnl += calculate_pnl(pos.side, pos.entry_price, price, pos.quantity)
            used_margin += pos.margin
            total_mm += self.bracket_registry.calc_maintenance_margin(pos.symbol, price * pos.quantity)
            positions.append(pos)

        head = rows[0]
        return CrossAccount(
            balance=head.balance,
            unrealized_pnl=upnl,
            used_margin=used_margin,
            pending_reserved=head.pending_reserved,
            maintenance_margin=total_mm,
            positions=positions,
            ref_prices=ref_prices,
        )

    @staticmethod
    def _to_position(user_id: int, row: CrossSnapshotRow) -> FuturesPositionRow:
        assert row.position_id is not None
        assert row.symbol is not None
        assert row.side is not None
        assert row.leverage is not None
        assert row.quantity is not None
        assert row.entry_price is not None
        assert row.margin is not None
        return FuturesPositionRow(
            id=row.position_id,
            user_id=user_id,
            symbol=row.symbol,
            side=row.side,
            margin_mode=MarginMode.CROSS.value,
            leverage=row.leverage,
            quantity=row.quantity,
            entry_price=row.entry_price,
            margin=row.margin,
            funding_fee_total=row.funding_fee_total or _ZERO,
            status="OPEN",
        )

    async def _resolve_price(self, pos: FuturesPositionRow) -> Decimal:
        try:
            return await self.prices.mark(pos.symbol)
        except BizException:
            return pos.entry_price

    async def assert_can_afford(self, conn: Any, user_id: int, cost: Decimal) -> CrossAccount:
        """Lock user row `FOR UPDATE`, compute cross snapshot, raise 1762 if `available < cost`."""
        user = await self.repo.select_user_for_update(user_id, conn=conn)
        if user is None:
            raise BizException(ErrorCode.USER_NOT_FOUND)
        account = await self.snapshot(user_id, conn=conn)
        if account.available < cost:
            raise BizException(ErrorCode.FUTURES_CROSS_AVAILABLE_NOT_ENOUGH)
        return account

    async def estimate_liq_price(self, position: FuturesPositionRow, account: CrossAccount) -> Decimal:
        """Estimate per-position cross liquidation price holding other cross positions fixed."""
        others_upnl = _ZERO
        others_mm = _ZERO
        for other in account.positions:
            if other.id == position.id:
                continue
            price = await self._resolve_price(other)
            others_upnl += calculate_pnl(other.side, other.entry_price, price, other.quantity)
            others_mm += self.bracket_registry.calc_maintenance_margin(other.symbol, price * other.quantity)
        backing = account.balance + others_upnl - others_mm
        return self.position_index.calc_static_liq_price(
            position.symbol,
            position.side,
            position.entry_price,
            backing,
            position.quantity,
        )

    async def settle(
        self,
        conn: Any,
        user_id: int,
        delta: Decimal,
        meta: LedgerMeta,
    ) -> None:
        """Settle cross-margin balance delta (allows negative); triggers bankruptcy if balance < 0 & 0 cross positions."""
        if delta != _ZERO:
            await self.ledger_repo.atomic_settle_balance(conn, user_id, delta, meta)
        await self.refresh_user_index(user_id)
        user = await self.repo.select_user_by_id(user_id, conn=conn)
        if user is not None and user.balance < _ZERO and not await self.has_cross_positions(user_id, conn=conn):
            logger.warning("Cross-margin underwater userId=%s balance=%s -> immediate bankruptcy", user_id, user.balance)
            if self.bankruptcy_hook is not None:
                await self.bankruptcy_hook.bankrupt_now(user_id, conn=conn)

    async def has_cross_positions(self, user_id: int, *, conn: Any = None) -> bool:
        return bool(await self.repo.has_open_cross_positions(user_id, conn=conn))

    async def refresh_user_index(self, user_id: int) -> None:
        """Invalidate CrossBandRegistry epoch and sync Redis cross sets (after commit if in tx)."""
        self.band_registry.bump(user_id)

        async def _sync() -> None:
            await self.sync_index_from_db(user_id)

        await TxHooks.run_after_commit(_sync)

    async def sync_index_from_db(self, user_id: int) -> None:
        """Rewrite user's Redis cross-margin index sets from DB state (serialized per user)."""
        async with self._user_index_lock(user_id):
            new_syms: set[str] = set(await self.repo.select_open_cross_symbols_for_user(user_id))
            uid = str(user_id)
            user_syms_key = CROSS_USER_SYMS_PREFIX + uid
            old_syms = await self.redis.smembers(user_syms_key)

            for sym in old_syms:
                if sym not in new_syms:
                    await self.redis.srem(CROSS_SYM_PREFIX + sym, uid)

            await self.redis.delete(user_syms_key)
            if not new_syms:
                await self.redis.srem(CROSS_USERS_KEY, uid)
                return

            for sym in new_syms:
                await self.redis.sadd(CROSS_SYM_PREFIX + sym, uid)
            await self.redis.sadd(user_syms_key, *sorted(new_syms))
            await self.redis.sadd(CROSS_USERS_KEY, uid)

    async def users_on_symbol(self, symbol: str) -> set[str]:
        return await self.redis.smembers(CROSS_SYM_PREFIX + symbol)

    async def all_cross_users(self) -> set[str]:
        return await self.redis.smembers(CROSS_USERS_KEY)


class CrossLiquidationService:
    """Account-level cross-margin health check, safe-band maintenance, cross SL guard, and full liquidation."""

    def __init__(
        self,
        repo: Any,
        cross_margin: CrossMarginService,
        band_registry: CrossBandRegistry,
        lock_registry: FairLockRegistry,
        prices: FuturesPrices,
        fill_pricer: BookFillPricerProtocol,
        filter_registry: TradeFilterRegistryProtocol,
        limit_index: LimitOrderIndexProtocol,
        cleanup: ClosedPositionCleanup,
        notifications: TradeNotificationService,
        *,
        config: FuturesConfig | None = None,
        bankruptcy_hook: BankruptcyHookProtocol | None = None,
        stop_loss_executor: Callable[[int, Collection[str], Decimal, int], Awaitable[None]] | None = None,
        now_ms_fn: Callable[[], int] | None = None,
    ) -> None:
        self.repo = repo
        self.cross_margin = cross_margin
        self.band_registry = band_registry
        self.lock_registry = lock_registry
        self.prices = prices
        self.fill_pricer = fill_pricer
        self.filter_registry = filter_registry
        self.limit_index = limit_index
        self.cleanup = cleanup
        self.notifications = notifications
        self.config = config or FuturesConfig()
        self.bankruptcy_hook = bankruptcy_hook
        self.stop_loss_executor = stop_loss_executor
        self._now_ms = now_ms_fn or now_ms

    def bind_stop_loss_executor(
        self,
        executor: Callable[[int, Collection[str], Decimal, int], Awaitable[None]],
    ) -> None:
        self.stop_loss_executor = executor

    async def on_price_tick(self, symbol: str, mark_price: Decimal) -> None:
        now = self._now_ms()
        uids = await self.cross_margin.users_on_symbol(symbol)
        tasks = []
        for uid_str in uids:
            user_id = int(uid_str)
            if not self.band_registry.should_check(user_id, symbol, mark_price):
                continue
            tasks.append(self.check_user(user_id, pin_symbol=symbol, pin_price=mark_price, pin_at=now))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def recover_gap(self, symbol: str, mark_bars: Sequence[KlineBar]) -> None:
        if not mark_bars:
            return
        pin_at = mark_bars[0].open_time
        uids = await self.cross_margin.users_on_symbol(symbol)
        tasks = []
        for uid_str in uids:
            user_id = int(uid_str)
            since = await self._latest_cross_open_at(user_id, symbol)
            if since == 0:
                continue
            lh = KlineBar.low_high_after(mark_bars, since)
            if lh is None:
                continue
            for pin in (lh[0], lh[1]):
                if not self.band_registry.should_check(user_id, symbol, pin):
                    continue
                tasks.append(self.check_user(user_id, pin_symbol=symbol, pin_price=pin, pin_at=pin_at))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _latest_cross_open_at(self, user_id: int, symbol: str) -> int:
        positions = await self.repo.select_open_positions(
            user_id=user_id,
            symbol=symbol,
            margin_mode=MarginMode.CROSS.value,
        )
        latest = 0
        for p in positions:
            latest = max(latest, to_epoch_ms(p.created_at))
        return latest

    async def check_user(
        self,
        user_id: int,
        *,
        pin_symbol: str | None = None,
        pin_price: Decimal | None = None,
        pin_at: int | None = None,
    ) -> bool:
        """Inspect a cross-margin account under `futures:cross:liq:{userId}` lock. Returns True if liquidated."""
        effective_pin_at = self._now_ms() if pin_at is None else pin_at
        lease = await self.lock_registry.try_lock_as_system(FairLockRegistry.cross_liq_key(user_id))
        if lease is None:
            logger.error(
                "Cross check lock timeout userId=%s pin=%s@%s",
                user_id,
                pin_symbol,
                pin_price,
            )
            return False

        try:
            # Post-lock double-check: prior check may have already rebuilt a valid safe band covering pin_price.
            if (
                pin_symbol is not None
                and pin_price is not None
                and not self.band_registry.should_check(user_id, pin_symbol, pin_price)
            ):
                return False

            epoch = self.band_registry.epoch(user_id)
            account = await self.cross_margin.snapshot(
                user_id,
                pin_symbol=pin_symbol,
                pin_price=pin_price,
            )
            if not account.positions:
                await self.cross_margin.refresh_user_index(user_id)
                self.band_registry.remove(user_id)
                return False
            if account.liquidatable:
                return await self._liquidate_with_position_locks(
                    user_id,
                    pin_symbol,
                    pin_price,
                    effective_pin_at,
                    account.positions,
                )
            self._rebuild_band(user_id, epoch, account)
            return False
        except Exception as exc:
            logger.error("Cross health check failed userId=%s err=%s", user_id, exc, exc_info=exc)
            return False
        finally:
            lease.release()

    async def trigger_stop_loss(
        self,
        position: FuturesPositionRow,
        sl_ids: Collection[str],
        price: Decimal,
        price_at: int,
    ) -> None:
        """Execute cross-margin SL under `futures:cross:liq:{userId}` lock: liquidation supersedes SL."""
        user_id = position.user_id
        async with self.lock_registry.system_lock(FairLockRegistry.cross_liq_key(user_id)):
            account = await self.cross_margin.snapshot(user_id)
            if account.liquidatable:
                liquidated = await self._liquidate_with_position_locks(
                    user_id,
                    None,
                    None,
                    self._now_ms(),
                    account.positions,
                )
                if liquidated:
                    return
            if self.stop_loss_executor is None:
                raise RuntimeError("CrossLiquidationService.stop_loss_executor is not bound")
            await self.stop_loss_executor(position.id, sl_ids, price, price_at)

    def _rebuild_band(self, user_id: int, epoch: int, account: CrossAccount) -> None:
        total_notional = _ZERO
        for pos in account.positions:
            ref = account.ref_prices[pos.symbol]
            total_notional += ref * pos.quantity
        hw = CrossBandRegistry.half_width(
            account.equity,
            account.used_margin,
            account.maintenance_margin,
            total_notional,
        )
        if hw > _ZERO:
            self.band_registry.put(user_id, epoch, CrossBandRegistry.ranges(account.ref_prices, hw))
        else:
            self.band_registry.remove(user_id)

    async def sweep_all(self) -> None:
        for uid_str in await self.cross_margin.all_cross_users():
            try:
                await self.check_user(int(uid_str))
            except Exception as exc:
                logger.error("Cross sweep failed uid=%s err=%s", uid_str, exc, exc_info=exc)

    async def _liquidate_with_position_locks(
        self,
        user_id: int,
        pin_symbol: str | None,
        pin_price: Decimal | None,
        pin_at: int,
        positions: Sequence[FuturesPositionRow],
    ) -> bool:
        """Lock all cross positions by id ASC (caller already holds `futures:cross:liq:{userId}`) and liquidate."""
        ids = sorted({p.id for p in positions})
        async with (
            self.lock_registry.lock_cross_and_positions(
                user_id,
                ids,
                already_holds_cross_lock=True,
            ),
            self.repo.tx() as conn,
        ):
            return await self.liquidate_all(conn, user_id, pin_symbol, pin_price, pin_at, ids)

    async def liquidate_all(
        self,
        conn: Any,
        user_id: int,
        pin_symbol: str | None,
        pin_price: Decimal | None,
        pin_at: int,
        position_ids: Sequence[int],
    ) -> bool:
        """Force-close all cross positions inside transaction, cap liquidation fees, cancel cross open orders, settle."""
        await self.repo.select_user_for_update(user_id, conn=conn)
        account = await self.cross_margin.snapshot(
            user_id,
            pin_symbol=pin_symbol,
            pin_price=pin_price,
            conn=conn,
        )
        if not account.liquidatable:
            return False

        now = self._now_ms()
        settle = _ZERO
        fee_total = _ZERO
        orders: list[FuturesOrderRow] = []

        for pid in position_ids:
            pos = await self.repo.select_position_by_id(pid, conn=conn)
            if pos is None or pos.status != "OPEN":
                continue
            pinned = pin_symbol is not None and pos.symbol == pin_symbol and pin_price is not None
            judge_price = pin_price if pinned and pin_price is not None else await self.prices.mark(pos.symbol)
            price = await self.fill_pricer.futures(
                pos.symbol,
                pos.side == PositionSide.SHORT.value,
                pos.quantity,
                judge_price,
                pin_at if pinned else now,
            )
            pnl = calculate_pnl(pos.side, pos.entry_price, price, pos.quantity)
            close_value = round2(price * pos.quantity)
            commission = self.config.calculate_commission(close_value, is_close=True, is_taker=True)

            affected = await self.repo.cas_close_position(
                pos.id,
                "LIQUIDATED",
                price,
                pnl,
                conn=conn,
            )
            if affected == 0:
                continue

            await self.cleanup.run(conn, pos)

            liq_fee = self.filter_registry.liquidation_fee(pos.symbol, close_value)
            order = FuturesOrderRow(
                id=0,
                user_id=user_id,
                position_id=pos.id,
                symbol=pos.symbol,
                order_side="CLOSE_LONG" if pos.side == PositionSide.LONG.value else "CLOSE_SHORT",
                order_type=OrderType.MARKET.value,
                margin_mode=MarginMode.CROSS.value,
                quantity=pos.quantity,
                leverage=pos.leverage,
                filled_price=price,
                filled_amount=close_value,
                commission=commission,
                liquidation_fee=liq_fee,
                realized_pnl=pnl,
                status=OrderStatus.LIQUIDATED.value,
            )
            orders.append(order)
            settle += pnl - commission
            fee_total += liq_fee

        if not orders:
            return False

        # Cap total liquidation fees so they never push balance below 0 (already underwater -> 0 liq fee).
        room = max(_ZERO, account.balance + settle)
        if fee_total > room:
            self.cap_fees(orders, fee_total, room)

        for order in orders:
            await self.repo.insert_order(order, conn=conn)
            assert order.liquidation_fee is not None
            settle -= order.liquidation_fee

        closed_count = len(orders)
        cancelled = await self._cancel_cross_open_orders(conn, user_id)

        logger.warning(
            "Cross liquidation userId=%s closed=%d cancelled=%d settle=%s",
            user_id,
            closed_count,
            cancelled,
            settle,
        )
        await self.notifications.cross_liquidation(conn, user_id, closed_count, settle)
        await self.cross_margin.settle(
            conn,
            user_id,
            settle,
            LedgerMeta(biz_type=LedgerBizType.CROSS_LIQUIDATION),
        )
        if self.bankruptcy_hook is not None:
            hook = self.bankruptcy_hook

            async def _check_bankrupt() -> None:
                await hook.bankrupt_if_nothing_left(user_id)

            await TxHooks.run_after_commit(_check_bankrupt)
        return True

    @staticmethod
    def cap_fees(orders: list[FuturesOrderRow], fee_total: Decimal, room: Decimal) -> None:
        """Proportionally cap liquidation fees to `room` using floor-to-cent + largest-fee cent remainder."""
        nominal = [o.liquidation_fee or _ZERO for o in orders]
        rest = room
        for idx, order in enumerate(orders):
            capped = (nominal[idx] * room / fee_total).quantize(_Q2, rounding=ROUND_DOWN)
            order.liquidation_fee = capped
            rest -= capped
        by_fee = sorted(range(len(orders)), key=lambda i: nominal[i], reverse=True)
        for i in by_fee:
            if rest == _ZERO:
                break
            order = orders[i]
            cur = order.liquidation_fee or _ZERO
            add = min(nominal[i] - cur, rest)
            order.liquidation_fee = cur + add
            rest -= add

    async def _cancel_cross_open_orders(self, conn: Any, user_id: int) -> int:
        pendings = await self.repo.select_pending_or_triggered_cross_open_orders(user_id, conn=conn)
        cancelled = 0
        for order in pendings:
            affected = await self.repo.cas_cancel_order(
                order.id,
                order.status,
                "CROSS_LIQUIDATED",
                conn=conn,
            )
            if affected == 0:
                continue
            await self.limit_index.remove_futures(order)
            cancelled += 1
        return cancelled
