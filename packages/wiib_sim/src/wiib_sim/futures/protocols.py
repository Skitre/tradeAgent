"""Decoupled Protocol interfaces for concrete services owned by sim-core (ledger/spot/social).

These protocols match the exact method signatures documented in notes-sim.md and board #15
so `wiib_sim.futures` and `wiib_sim.behavior` remain 100% decoupled, testable immediately,
and wire directly into `sim-core` implementations during Wave 3 integration.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol, TypeVar, runtime_checkable

from wiib_common.enums import LedgerBizType
from wiib_common.market.symbols import TradeFilter
from wiib_common.schemas import (
    CryptoPositionDTO,
    PageResult,
    PositionHistoryDTO,
    UserDTO,
    UserLedgerDTO,
)

OrderT = TypeVar("OrderT")


@dataclass(frozen=True, slots=True)
class LedgerMeta:
    """Metadata attached to every atomic wallet mutation written to `user_ledger`."""

    biz_type: LedgerBizType
    ref_type: str | None = None
    ref_id: int | None = None
    symbol: str | None = None
    fee: Decimal | None = None
    remark: str | None = None


@dataclass(frozen=True, slots=True)
class BalanceFrozenResult:
    """Returned by atomic freeze/unfreeze SQL RETURNING balance, frozen_balance."""

    balance: Decimal
    frozen_balance: Decimal


@dataclass(frozen=True, slots=True)
class CrossedOrder[OrderT]:
    """A resting limit order crossed by a batch of price ticks."""

    order: OrderT
    tick: int
    price: Decimal


@runtime_checkable
class AtomicLedgerRepoProtocol(Protocol):
    """Contract matching `wiib_sim.ledger.atomic_repo.AtomicLedgerRepo`."""

    async def atomic_deduct_balance(
        self,
        conn: Any,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Deduct positive `amount` from `user.balance` iff `balance >= amount`; returns new balance or None."""
        ...

    async def atomic_add_balance(
        self,
        conn: Any,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Add positive `amount` to `user.balance`; returns new balance or None."""
        ...

    async def atomic_settle_balance(
        self,
        conn: Any,
        user_id: int,
        delta: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Cross-margin balance settlement allowing negative `balance`; returns new balance or None."""
        ...

    async def atomic_freeze_balance(
        self,
        conn: Any,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> BalanceFrozenResult | Any | None:
        """Move `amount` from `balance` to `frozen_balance` iff `balance >= amount`; returns result or None."""
        ...

    async def atomic_unfreeze_balance(
        self,
        conn: Any,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> BalanceFrozenResult | Any | None:
        """Move `amount` from `frozen_balance` back to `balance` iff `frozen_balance >= amount`."""
        ...

    async def atomic_consume_frozen(
        self,
        conn: Any,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Deduct `amount` from `frozen_balance` iff `frozen_balance >= amount`; returns new frozen_balance or None."""
        ...

    async def atomic_deduct_funding_fee_from_margin(
        self,
        conn: Any,
        user_id: int,
        position_id: int,
        fee: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Deduct `fee` from `futures_position.margin` (and add to `funding_fee_total`) iff `margin >= fee`."""
        ...

    async def atomic_zero_margin_for_funding(
        self,
        conn: Any,
        user_id: int,
        position_id: int,
        deducted: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Zero out remaining `futures_position.margin` into `funding_fee_total`; returns 0 or None."""
        ...


@runtime_checkable
class BookFillPricerProtocol(Protocol):
    """Contract matching `wiib_sim.spot.book_pricer.BookFillPricer`."""

    async def futures(
        self,
        symbol: str,
        buy: bool,
        qty: Decimal,
        fallback: Decimal,
        price_at: int | None = None,
    ) -> Decimal:
        """Walk top-20 futures book (<=1000ms) for VWAP scale 8 + stale-book clamp, or fallback."""
        ...

    async def futures_within_limit(
        self,
        symbol: str,
        buy: bool,
        qty: Decimal,
        limit: Decimal,
        fallback: Decimal,
    ) -> Decimal | None:
        """Return immediate fill price if book/fallback fills entire qty within `limit`, else None."""
        ...


@runtime_checkable
class TradeFilterRegistryProtocol(Protocol):
    """Contract matching `wiib_sim.spot.trade_filters.TradeFilterRegistry`."""

    def validate_futures_order(self, symbol: str, qty: Decimal, price: Decimal | None) -> None:
        """Validate minQty, stepSize, and minNotional for futures open/merge orders."""
        ...

    def validate_futures_close(self, symbol: str, close_qty: Decimal, position_qty: Decimal) -> None:
        """Validate reduce-only close (exempts minNotional; full close also exempts stepSize)."""
        ...

    def liquidation_fee(self, symbol: str, close_value: Decimal) -> Decimal:
        """Return round2(liq_fee_rate(symbol) * close_value)."""
        ...

    def all_futures(self) -> dict[str, TradeFilter]:
        ...

    def all_spot(self) -> dict[str, TradeFilter]:
        ...


@runtime_checkable
class LimitOrderIndexProtocol(Protocol):
    """Contract matching `wiib_sim.spot.limit_index.LimitOrderIndex`."""

    async def add_futures(self, order: Any) -> None:
        ...

    async def remove_futures(self, order: Any) -> None:
        ...

    async def crossed_futures(
        self,
        symbol: str,
        ticks: Sequence[Any],
        load: Callable[[int], Awaitable[Any | None]],
    ) -> list[CrossedOrder[Any]]:
        ...


@runtime_checkable
class BankruptcyHookProtocol(Protocol):
    """Contract matching `wiib_sim.ledger.bankruptcy.BankruptcyService`."""

    async def bankrupt_now(self, user_id: int, conn: Any | None = None) -> None:
        """Immediately mark user bankrupt inside current transaction (cross balance < 0 with 0 cross positions)."""
        ...

    async def bankrupt_if_nothing_left(self, user_id: int) -> None:
        """Post-commit check in a new transaction after isolated or cross liquidation."""
        ...


@runtime_checkable
class NotificationHookProtocol(Protocol):
    """Contract for persisting notifications & pushing WS unread badge updates."""

    async def insert_notification(
        self,
        conn: Any,
        *,
        user_id: int,
        notif_type: int,
        symbol: str | None = None,
        side: str | None = None,
        quantity: Decimal | None = None,
        price: Decimal | None = None,
        pnl: Decimal | None = None,
    ) -> None:
        ...

    async def push_unread_after_commit(self, user_id: int) -> None:
        ...


@runtime_checkable
class SpotLimitHitsProtocol(Protocol):
    """Contract for `TradeStreamConsumer` delegating spot trade stream ticks to spot order service."""

    async def limit_hits(self, symbol: str, ticks: Sequence[Any]) -> list[Any]:
        ...


@runtime_checkable
class KlineCacheProtocol(Protocol):
    """Contract matching `wiib_sim.spot.kline_cache.KlineCacheService`."""

    async def futures_klines(
        self,
        symbol: str,
        interval: str,
        limit: int,
        end_time: int | None,
    ) -> str | None:
        ...


@runtime_checkable
class ForceOrderServiceProtocol(Protocol):
    """Contract for querying Binance `force_order` table."""

    async def get_page(self, symbol: str | None, page_num: int, page_size: int) -> PageResult[Any]:
        ...

    async def get_latest(self) -> Any | None:
        ...


@runtime_checkable
class UserAccountHookProtocol(Protocol):
    """Contract for quant/AI sub-account lifecycle & portfolio valuation owned by sim-core."""

    async def get_user_portfolio(self, user_id: int) -> UserDTO:
        ...

    async def futures_equity(self, user_id: int, balance: Decimal, frozen_balance: Decimal) -> Decimal:
        ...

    async def ensure_quant_account(self, username: str, initial_balance: Decimal) -> Any:
        """Idempotently ensure quant/AI account; returns user row Mapping (`id`, `balance`), object, or `(user_id, balance)`."""
        ...

    async def delete_quant_account(self, username: str) -> None:
        """Idempotently delete `ai_trader_*` internal sub-account."""
        ...


@runtime_checkable
class LedgerQueryProtocol(Protocol):
    """Contract for cursor-paginated `user_ledger` query."""

    async def select_by_cursor(
        self,
        user_id: int,
        biz_type: str | None,
        before_id: int | None,
        limit: int,
    ) -> list[UserLedgerDTO]:
        ...


@runtime_checkable
class PositionHistoryProtocol(Protocol):
    """Contract for paginated closed/liquidated position history."""

    async def page(
        self,
        user_id: int,
        symbol: str | None,
        page_num: int,
        page_size: int,
    ) -> PageResult[PositionHistoryDTO]:
        ...


@runtime_checkable
class BehaviorDepsProtocol(Protocol):
    """Optional external service hooks used by `BehaviorDataService`."""

    async def get_user_portfolio(self, user_id: int) -> UserDTO:
        ...

    async def get_crypto_positions(self, user_id: int) -> list[CryptoPositionDTO]:
        ...

    async def is_bstock_symbol(self, symbol: str) -> bool:
        ...


@dataclass(frozen=True, slots=True)
class SimpleUserRow:
    """Minimal user snapshot read by futures & behavior queries."""

    id: int
    username: str
    balance: Decimal
    frozen_balance: Decimal
    is_bankrupt: bool
    bankrupt_count: int = 0
    bankrupt_at: datetime | None = None
    created_at: datetime | None = None
