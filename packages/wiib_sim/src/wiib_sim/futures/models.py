"""Domain models, request payloads, Decimal math helpers, and tick/hit types for Perpetual Futures.

All monetary/price/margin/PnL calculations strictly use `decimal.Decimal` — never `float`.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from typing import Any

from wiib_common.enums import ErrorCode, MarginMode, OrderType, PositionSide
from wiib_common.exceptions import BizException
from wiib_common.market.binance_rest import KlineBar
from wiib_common.market.depth_cache import TradeRecord
from wiib_common.market.symbols import FuturesFeeRates, round2, round2_ceil, round4, round8
from wiib_common.schemas import (
    CamelModel,
    FuturesOrderResponse,
    SlTpItem,
)

logger = logging.getLogger(__name__)

# ==================== Redis Trigger Key Prefixes ====================

LIQ_LONG_PREFIX = "futures:liq:long:"
LIQ_SHORT_PREFIX = "futures:liq:short:"
SL_LONG_PREFIX = "futures:sl:long:"
SL_SHORT_PREFIX = "futures:sl:short:"
TP_LONG_PREFIX = "futures:tp:long:"
TP_SHORT_PREFIX = "futures:tp:short:"

PRICE_SCALE = 8
MAX_SL_TP_LEVELS = 4

# ==================== Transaction After-Commit Registry ====================

_after_commit_var: ContextVar[list[Callable[[], Awaitable[Any] | Any]] | None] = ContextVar(
    "wiib_futures_after_commit", default=None
)
_after_completion_var: ContextVar[list[Callable[[bool], Awaitable[Any] | Any]] | None] = ContextVar(
    "wiib_futures_after_completion", default=None
)


class TxHooks:
    """Lightweight async transaction synchronization equivalent to Spring `AfterCommit` & `afterCompletion`.

    When inside `TxHooks.scope()`:
    - `on_commit(cb)` runs ONLY if the block commits cleanly.
    - `on_completion(cb)` runs on BOTH commit (`committed=True`) and rollback (`committed=False`).
    When outside a transaction scope, callbacks run immediately.
    """

    @staticmethod
    def is_active() -> bool:
        return _after_commit_var.get() is not None

    @staticmethod
    async def run_after_commit(cb: Callable[[], Awaitable[Any] | Any]) -> None:
        hooks = _after_commit_var.get()
        if hooks is not None:
            hooks.append(cb)
            return
        res = cb()
        if asyncio.iscoroutine(res):
            await res

    @staticmethod
    def defer_after_commit(cb: Callable[[], Awaitable[Any] | Any]) -> bool:
        """Queue `cb` if inside a tx scope and return True; else return False so caller runs it now."""
        hooks = _after_commit_var.get()
        if hooks is not None:
            hooks.append(cb)
            return True
        return False

    @staticmethod
    def register_completion(cb: Callable[[bool], Awaitable[Any] | Any]) -> bool:
        """Queue `cb(committed)` if inside a tx scope and return True; else False."""
        hooks = _after_completion_var.get()
        if hooks is not None:
            hooks.append(cb)
            return True
        return False

    @staticmethod
    def begin() -> tuple[Any, Any, list[Callable[[], Any]], list[Callable[[bool], Any]]]:
        commits: list[Callable[[], Any]] = []
        completions: list[Callable[[bool], Any]] = []
        t1 = _after_commit_var.set(commits)
        t2 = _after_completion_var.set(completions)
        return t1, t2, commits, completions

    @staticmethod
    async def finish(
        t1: Any,
        t2: Any,
        commits: list[Callable[[], Any]],
        completions: list[Callable[[bool], Any]],
        *,
        committed: bool,
    ) -> None:
        _after_commit_var.reset(t1)
        _after_completion_var.reset(t2)
        if committed:
            for cb in commits:
                try:
                    res = cb()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception as exc:
                    logger.error("AfterCommit hook failed: %s", exc, exc_info=exc)
        for cb in completions:
            try:
                res = cb(committed)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:
                logger.error("AfterCompletion hook failed: %s", exc, exc_info=exc)


# ==================== Config & Domain Entities ====================


@dataclass(slots=True)
class FuturesConfig:
    """Trading configuration matching `TradingConfig` + `TradingConfig.Futures`."""

    open_maker_rate: Decimal = FuturesFeeRates.MAKER
    close_maker_rate: Decimal = FuturesFeeRates.MAKER
    taker_rate: Decimal = FuturesFeeRates.TAKER
    funding_rate_estimate: Decimal = Decimal("0.0001")
    max_leverage: int = 150
    balance_tolerance: Decimal = Decimal("0.05")

    def calculate_commission(self, amount: Decimal, *, is_close: bool, is_taker: bool) -> Decimal:
        rate = self.taker_rate if is_taker else (self.close_maker_rate if is_close else self.open_maker_rate)
        return round2(amount * rate)

    @staticmethod
    def validate_limit_price(limit_price: Decimal | None, market_price: Decimal) -> None:
        if limit_price is None or limit_price <= 0:
            raise BizException(ErrorCode.LIMIT_PRICE_INVALID)
        ratio = round4(limit_price / market_price)
        if ratio < Decimal("0.5") or ratio > Decimal("1.5"):
            raise BizException(ErrorCode.LIMIT_PRICE_INVALID)


@dataclass(slots=True)
class FuturesPositionRow:
    """Mutable domain record mirroring PostgreSQL `futures_position`."""

    id: int
    user_id: int
    symbol: str
    side: str
    margin_mode: str | None
    leverage: int
    quantity: Decimal
    entry_price: Decimal
    margin: Decimal
    funding_fee_total: Decimal = Decimal("0")
    stop_losses: list[SlTpItem] | None = None
    take_profits: list[SlTpItem] | None = None
    status: str = "OPEN"
    closed_price: Decimal | None = None
    closed_pnl: Decimal | None = None
    memo: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def is_cross(self) -> bool:
        """Legacy rows with `margin_mode is None` are treated as ISOLATED."""
        return self.margin_mode == MarginMode.CROSS.value


@dataclass(slots=True)
class FuturesOrderRow:
    """Mutable domain record mirroring PostgreSQL `futures_order`."""

    id: int
    user_id: int
    symbol: str
    order_side: str
    order_type: str
    quantity: Decimal
    leverage: int
    status: str
    margin_mode: str = MarginMode.ISOLATED.value
    position_id: int | None = None
    limit_price: Decimal | None = None
    frozen_amount: Decimal | None = None
    filled_price: Decimal | None = None
    filled_amount: Decimal | None = None
    margin_amount: Decimal | None = None
    commission: Decimal | None = Decimal("0")
    liquidation_fee: Decimal | None = None
    realized_pnl: Decimal | None = None
    stop_losses: list[SlTpItem] | None = None
    take_profits: list[SlTpItem] | None = None
    group_id: str | None = None
    cancel_reason: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class CrossSnapshotRow:
    """Single-query LEFT JOIN row for `CrossMarginService.snapshot`."""

    balance: Decimal
    pending_reserved: Decimal
    position_id: int | None = None
    symbol: str | None = None
    side: str | None = None
    leverage: int | None = None
    quantity: Decimal | None = None
    entry_price: Decimal | None = None
    margin: Decimal | None = None
    funding_fee_total: Decimal | None = None


@dataclass(frozen=True, slots=True)
class CrossAccount:
    """Cross-margin account snapshot matching `CrossMarginService.CrossAccount`."""

    balance: Decimal
    unrealized_pnl: Decimal
    used_margin: Decimal
    pending_reserved: Decimal
    maintenance_margin: Decimal
    positions: list[FuturesPositionRow]
    ref_prices: dict[str, Decimal] = field(default_factory=dict)

    @property
    def equity(self) -> Decimal:
        return self.balance + self.unrealized_pnl

    @property
    def available(self) -> Decimal:
        return self.equity - self.used_margin - self.pending_reserved

    @property
    def max_outflow(self) -> Decimal:
        return max(Decimal("0"), min(self.available, self.balance))

    @property
    def liquidatable(self) -> bool:
        return bool(self.positions) and self.equity <= self.maintenance_margin


@dataclass(frozen=True, slots=True)
class CloseFill:
    """Computed settlement price, PnL, and commission for a futures close."""

    price: Decimal
    pnl: Decimal
    commission: Decimal

    def value(self, qty: Decimal) -> Decimal:
        return round2(self.price * qty)

    def left(self, margin_part: Decimal) -> Decimal:
        return margin_part + self.pnl - self.commission


# ==================== Route Request & Response DTOs ====================


class FuturesOpenPayload(CamelModel):
    """Permissive open request accepting optional leverage/marginMode/SL/TP."""

    symbol: str = ""
    side: str = ""
    margin_mode: str | None = None
    quantity: Decimal | None = None
    leverage: int | None = None
    order_type: str = ""
    limit_price: Decimal | None = None
    memo: str | None = None
    client_request_id: str | None = None
    group_id: str | None = None
    stop_losses: list[SlTpItem] | None = None
    take_profits: list[SlTpItem] | None = None


class FuturesClosePayload(CamelModel):
    """Permissive close request where `quantity=None` means full close (required by wiib-web & wiib-alpha)."""

    position_id: int
    quantity: Decimal | None = None
    order_type: str = OrderType.MARKET.value
    limit_price: Decimal | None = None
    client_request_id: str | None = None


class FuturesStopLossPayload(CamelModel):
    position_id: int
    stop_losses: list[SlTpItem] | None = None


class FuturesTakeProfitPayload(CamelModel):
    position_id: int
    take_profits: list[SlTpItem] | None = None


class CloseAllResult(CamelModel):
    closed_count: int
    failures: list[str]


class ReverseResult(CamelModel):
    closed: FuturesOrderResponse
    opened: FuturesOrderResponse | None = None
    open_error: str | None = None


class FundingRateView(CamelModel):
    symbol: str
    rate: Decimal
    fetched_at: int
    next_time: int


class ForceOrderDTO(CamelModel):
    id: int
    symbol: str
    side: str
    price: Decimal
    avg_price: Decimal
    quantity: Decimal
    amount: Decimal
    status: str = "FILLED"
    trade_time: datetime | None = None
    created_at: datetime | None = None


# ==================== PriceTick & TradeHit ====================


def to_epoch_ms(dt: datetime | None) -> int:
    """Convert naive local-timezone DB `datetime` to epoch milliseconds (matches Java `ZoneId.systemDefault()`)."""
    if dt is None:
        return 0
    return int(dt.timestamp() * 1000)


@dataclass(frozen=True, slots=True)
class PriceTick:
    """Single evaluation unit for SL/TP & limit matching (trade tick or 1m gap K-line)."""

    open: Decimal
    low: Decimal
    high: Decimal
    at: int

    @classmethod
    def of_trade(cls, trade: TradeRecord) -> PriceTick:
        return cls(open=trade.price, low=trade.price, high=trade.price, at=trade.received_at)

    @classmethod
    def of_bar(cls, bar: KlineBar) -> PriceTick:
        return cls(open=bar.open, low=bar.low, high=bar.high, at=bar.open_time)

    @classmethod
    def of_price(cls, price: Decimal, now_ms: int) -> PriceTick:
        return cls(open=price, low=price, high=price, at=now_ms)

    @staticmethod
    def low_high(ticks: Sequence[PriceTick]) -> tuple[Decimal, Decimal]:
        low = ticks[0].low
        high = ticks[0].high
        for t in ticks[1:]:
            if t.low < low:
                low = t.low
            if t.high > high:
                high = t.high
        return low, high

    @staticmethod
    def first_touch(
        ticks: Sequence[PriceTick],
        since: int,
        level: Decimal,
        *,
        below: bool,
        strict: bool,
    ) -> int:
        """Index of first tick at/after `since` touching (or strictly crossing) `level`, or -1."""
        for idx, t in enumerate(ticks):
            if t.at < since:
                continue
            val = t.low if below else t.high
            if below:
                touched = val < level if strict else val <= level
            else:
                touched = val > level if strict else val >= level
            if touched:
                return idx
        return -1

    def touch_price(self, level: Decimal, *, below: bool) -> Decimal:
        """Return `open` if gap already opened beyond `level`, else `level`."""
        if below:
            return self.open if self.open <= level else level
        return self.open if self.open >= level else level


@dataclass(slots=True)
class TradeHit:
    """Triggered SL/TP or limit hit scheduled per-user serially and across users concurrently."""

    tick: int
    stop_loss: bool
    user_id: int
    run: Callable[[], Awaitable[Any]]

    @staticmethod
    async def run_by_user(hits: Sequence[Any]) -> None:
        """Sort by `(tick ASC, stop_loss DESC)`, run per-user sequentially and across users concurrently.

        Accepts both `wiib_sim.futures.models.TradeHit` (`.run`) and
        `wiib_sim.spot.price_tick.TradeHit` (`.action`).
        """
        if not hits:
            return
        ordered = sorted(hits, key=lambda h: (h.tick, not h.stop_loss))
        by_user: dict[int, list[Any]] = {}
        for h in ordered:
            by_user.setdefault(h.user_id, []).append(h)

        async def _run_user(user_hits: list[Any]) -> None:
            for h in user_hits:
                try:
                    fn = getattr(h, "run", None) or h.action
                    await fn()
                except Exception as exc:
                    logger.error(
                        "TradeHit execution failed userId=%d tick=%d err=%s",
                        h.user_id,
                        h.tick,
                        exc,
                        exc_info=exc,
                    )

        await asyncio.gather(*(_run_user(uh) for uh in by_user.values()))


# ==================== Pure Financial Math & Validation Helpers ====================


def gen_sltp_id() -> str:
    return uuid.uuid4().hex[:8]


def now_ms() -> int:
    return int(time.time() * 1000)


def funding_transfer(side: str, notional: Decimal, rate: Decimal) -> Decimal:
    """Funding transfer amount (positive = position pays, negative = position receives)."""
    raw = round2(notional * rate)
    return raw if side == PositionSide.LONG.value else -raw


def calculate_pnl(side: str, entry_price: Decimal, exit_price: Decimal, quantity: Decimal) -> Decimal:
    if side == PositionSide.LONG.value:
        return round2((exit_price - entry_price) * quantity)
    return round2((entry_price - exit_price) * quantity)


def bankruptcy_price(position: FuturesPositionRow) -> Decimal:
    """Isolated bankruptcy price where 100% of position margin is lost."""
    per_unit = (position.margin / position.quantity).quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)
    if position.side == PositionSide.LONG.value:
        return position.entry_price - per_unit
    return position.entry_price + per_unit


def close_fill(
    position: FuturesPositionRow,
    price: Decimal,
    qty: Decimal,
    margin_part: Decimal,
    config: FuturesConfig,
    *,
    is_taker: bool,
) -> CloseFill:
    """Compute close settlement. Isolated loss is capped at `margin_part`; cross is uncapped."""
    commission = config.calculate_commission(round2(price * qty), is_close=True, is_taker=is_taker)
    pnl = calculate_pnl(position.side, position.entry_price, price, qty)
    if position.is_cross:
        return CloseFill(price=price, pnl=pnl, commission=commission)
    left = margin_part + pnl
    if left <= 0:
        return CloseFill(price=bankruptcy_price(position), pnl=-margin_part, commission=Decimal("0"))
    return CloseFill(price=price, pnl=pnl, commission=min(commission, left))


def target_margin(entry_price: Decimal, quantity: Decimal, leverage: int) -> Decimal:
    return (entry_price * quantity / Decimal(leverage)).quantize(Decimal("0.01"), rounding=ROUND_CEILING)


def calc_margin_from_value(position_value: Decimal, leverage: int) -> Decimal:
    return round2_ceil(position_value / Decimal(leverage))


def validate_sl_price(price: Decimal | None, side: str, ref_price: Decimal) -> None:
    if price is None or price <= 0:
        raise BizException(ErrorCode.FUTURES_INVALID_STOP_LOSS)
    if side == PositionSide.LONG.value and price >= ref_price:
        raise BizException(ErrorCode.FUTURES_INVALID_STOP_LOSS)
    if side == PositionSide.SHORT.value and price <= ref_price:
        raise BizException(ErrorCode.FUTURES_INVALID_STOP_LOSS)


def validate_tp_price(price: Decimal | None, side: str, ref_price: Decimal) -> None:
    if price is None or price <= 0:
        raise BizException(ErrorCode.FUTURES_INVALID_TAKE_PROFIT)
    if side == PositionSide.LONG.value and price <= ref_price:
        raise BizException(ErrorCode.FUTURES_INVALID_TAKE_PROFIT)
    if side == PositionSide.SHORT.value and price >= ref_price:
        raise BizException(ErrorCode.FUTURES_INVALID_TAKE_PROFIT)


def validate_qty(qty: Decimal | None) -> None:
    if qty is None or qty <= 0:
        raise BizException(ErrorCode.FUTURES_INVALID_QUANTITY)


def validate_open_request(request: FuturesOpenPayload | Any) -> None:
    if request.quantity is None or request.quantity <= 0:
        raise BizException(ErrorCode.FUTURES_INVALID_QUANTITY)
    if not request.symbol or not str(request.symbol).strip():
        raise BizException(ErrorCode.CRYPTO_SYMBOL_INVALID)
    if request.side not in (PositionSide.LONG.value, PositionSide.SHORT.value):
        raise BizException(ErrorCode.PARAM_ERROR)
    if request.order_type not in (OrderType.MARKET.value, OrderType.LIMIT.value):
        raise BizException(ErrorCode.PARAM_ERROR)


def require_open(position: FuturesPositionRow | None, user_id: int) -> FuturesPositionRow:
    if position is None or position.user_id != user_id:
        raise BizException(ErrorCode.FUTURES_POSITION_NOT_FOUND)
    if position.status != "OPEN":
        raise BizException(ErrorCode.FUTURES_POSITION_CLOSED)
    return position


def validate_leverage(symbol: str, leverage: int, max_allowed: int) -> None:
    if leverage > max_allowed:
        raise BizException(
            ErrorCode.FUTURES_INVALID_LEVERAGE.code,
            f"{symbol} 当前仓位档位最大支持 {max_allowed}x，请求 {leverage}x 超限",
        )


def normalize_leverage(leverage: int | None, max_leverage: int) -> int:
    if leverage is None or leverage < 1:
        return 1
    if leverage > max_leverage:
        raise BizException(ErrorCode.FUTURES_INVALID_LEVERAGE)
    return leverage


def normalize_margin_mode(margin_mode: str | None) -> str:
    if margin_mode is None or not margin_mode.strip():
        return MarginMode.CROSS.value
    if margin_mode not in (MarginMode.CROSS.value, MarginMode.ISOLATED.value):
        raise BizException(ErrorCode.PARAM_ERROR)
    return margin_mode


def validate_symbol_consistency(
    existing: Sequence[FuturesPositionRow],
    margin_mode: str,
    leverage: int,
) -> None:
    req_cross = margin_mode == MarginMode.CROSS.value
    for pos in existing:
        if pos.is_cross != req_cross:
            raise BizException(ErrorCode.FUTURES_MARGIN_MODE_CONFLICT)
        if pos.leverage != leverage:
            raise BizException(
                ErrorCode.FUTURES_LEVERAGE_MISMATCH.code,
                f"该币现有仓位杠杆 {pos.leverage}x，请求 {leverage}x 不一致，请先调整杠杆",
            )


def build_stop_losses(
    items: Sequence[SlTpItem] | None,
    side: str,
    ref_price: Decimal,
    quantity: Decimal,
    *,
    created_at_ms: int | None = None,
) -> list[SlTpItem] | None:
    if not items:
        return None
    if len(items) > MAX_SL_TP_LEVELS:
        raise BizException(ErrorCode.FUTURES_SPLIT_LIMIT)
    ts = created_at_ms if created_at_ms is not None else now_ms()
    total = Decimal("0")
    out: list[SlTpItem] = []
    for sl in items:
        validate_sl_price(sl.price, side, ref_price)
        validate_qty(sl.quantity)
        assert sl.quantity is not None
        total += sl.quantity
        out.append(SlTpItem(id=gen_sltp_id(), price=sl.price, quantity=sl.quantity, created_at=ts))
    if total > quantity:
        raise BizException(ErrorCode.FUTURES_INVALID_QUANTITY)
    return out


def build_take_profits(
    items: Sequence[SlTpItem] | None,
    side: str,
    ref_price: Decimal,
    quantity: Decimal,
    *,
    created_at_ms: int | None = None,
) -> list[SlTpItem] | None:
    if not items:
        return None
    if len(items) > MAX_SL_TP_LEVELS:
        raise BizException(ErrorCode.FUTURES_SPLIT_LIMIT)
    ts = created_at_ms if created_at_ms is not None else now_ms()
    total = Decimal("0")
    out: list[SlTpItem] = []
    for tp in items:
        validate_tp_price(tp.price, side, ref_price)
        validate_qty(tp.quantity)
        assert tp.quantity is not None
        total += tp.quantity
        out.append(SlTpItem(id=gen_sltp_id(), price=tp.price, quantity=tp.quantity, created_at=ts))
    if total > quantity:
        raise BizException(ErrorCode.FUTURES_INVALID_QUANTITY)
    return out


def merge_sl_list(
    existing: Sequence[SlTpItem] | None,
    added: Sequence[SlTpItem] | None,
    old_qty: Decimal,
    side: str,
) -> list[SlTpItem] | None:
    """Merge new SL levels into existing ones on same-side position merge.

    Existing levels are sorted tightest-first (LONG: price DESC; SHORT: price ASC) and capped
    to `old_qty`. New levels with equal price merge into the existing level (preserving id and createdAt);
    distinct prices append. Raises `1758 FUTURES_SPLIT_LIMIT` if combined length > 4.
    """
    if not added:
        return None
    combined: list[SlTpItem] = []
    left = old_qty
    if existing:
        tightest_first = sorted(
            existing,
            key=lambda x: x.price,
            reverse=(side == PositionSide.LONG.value),
        )
        for old in tightest_first:
            old_q = old.quantity or Decimal("0")
            qty = min(old_q, left)
            if qty <= 0:
                continue
            combined.append(
                SlTpItem(id=old.id, price=old.price, quantity=qty, created_at=old.created_at)
            )
            left -= qty

    for item in added:
        same = next((x for x in combined if x.price == item.price), None)
        if same is None:
            combined.append(
                SlTpItem(
                    id=item.id or gen_sltp_id(),
                    price=item.price,
                    quantity=item.quantity,
                    created_at=item.created_at,
                )
            )
        else:
            same.quantity = (same.quantity or Decimal("0")) + (item.quantity or Decimal("0"))

    if len(combined) > MAX_SL_TP_LEVELS:
        raise BizException(ErrorCode.FUTURES_SPLIT_LIMIT)
    return combined


def merge_tp_list(
    existing: Sequence[SlTpItem] | None,
    added: Sequence[SlTpItem] | None,
    old_qty: Decimal,
    side: str,
) -> list[SlTpItem] | None:
    """Merge new TP levels into existing ones on same-side position merge.

    Existing levels are sorted nearest-first (LONG: price ASC; SHORT: price DESC) and capped
    to `old_qty`. Equal prices merge into existing level; distinct prices append. Max 4 levels.
    """
    if not added:
        return None
    combined: list[SlTpItem] = []
    left = old_qty
    if existing:
        nearest_first = sorted(
            existing,
            key=lambda x: x.price,
            reverse=(side != PositionSide.LONG.value),
        )
        for old in nearest_first:
            old_q = old.quantity or Decimal("0")
            qty = min(old_q, left)
            if qty <= 0:
                continue
            combined.append(
                SlTpItem(id=old.id, price=old.price, quantity=qty, created_at=old.created_at)
            )
            left -= qty

    for item in added:
        same = next((x for x in combined if x.price == item.price), None)
        if same is None:
            combined.append(
                SlTpItem(
                    id=item.id or gen_sltp_id(),
                    price=item.price,
                    quantity=item.quantity,
                    created_at=item.created_at,
                )
            )
        else:
            same.quantity = (same.quantity or Decimal("0")) + (item.quantity or Decimal("0"))

    if len(combined) > MAX_SL_TP_LEVELS:
        raise BizException(ErrorCode.FUTURES_SPLIT_LIMIT)
    return combined


def build_order_response(order: FuturesOrderRow) -> FuturesOrderResponse:
    return FuturesOrderResponse(
        order_id=order.id,
        user_id=order.user_id,
        position_id=order.position_id,
        symbol=order.symbol,
        order_side=order.order_side,
        order_type=order.order_type,
        margin_mode=order.margin_mode,
        quantity=order.quantity,
        leverage=order.leverage,
        limit_price=order.limit_price,
        frozen_amount=order.frozen_amount,
        filled_price=order.filled_price,
        filled_amount=order.filled_amount,
        margin_amount=order.margin_amount,
        commission=order.commission,
        liquidation_fee=order.liquidation_fee,
        realized_pnl=order.realized_pnl,
        status=order.status,
        created_at=order.created_at,
        updated_at=order.updated_at,
        group_id=order.group_id,
        cancel_reason=order.cancel_reason,
        stop_losses=order.stop_losses,
        take_profits=order.take_profits,
    )


def weighted_avg_entry(
    old_entry: Decimal,
    old_qty: Decimal,
    fill_price: Decimal,
    add_qty: Decimal,
) -> Decimal:
    new_qty = old_qty + add_qty
    return round8((old_entry * old_qty + fill_price * add_qty) / new_qty)


def decimal_scale(value: Decimal) -> int:
    """Return effective fractional decimal digits after stripping trailing zeros (matches Java `stripTrailingZeros().scale()`)."""
    exp = value.normalize().as_tuple().exponent
    if not isinstance(exp, int):
        return 999
    return max(0, -exp)
