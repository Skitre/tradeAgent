"""Shared in-memory fakes and real ephemeral redis-server fixture for futures & behavior tests."""

from __future__ import annotations

import copy
import math
import shutil
import socket
import subprocess
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import pytest

from wiib_common.enums import ErrorCode, LedgerBizType, LedgerWallet
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import TradeFilter, TradeFilterDefaults, round2
from wiib_common.redis_client import CacheService, RedisClient
from wiib_common.schemas import (
    PageResult,
    PositionHistoryDTO,
    SlTpItem,
    UserLedgerDTO,
)
from wiib_sim.futures.models import (
    CrossSnapshotRow,
    ForceOrderDTO,
    FuturesOrderRow,
    FuturesPositionRow,
    PriceTick,
    TxHooks,
    to_epoch_ms,
)
from wiib_sim.futures.protocols import BalanceFrozenResult, CrossedOrder, LedgerMeta, SimpleUserRow

_ZERO = Decimal("0")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_tcp(host: str, port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for {host}:{port}")


@contextmanager
def ephemeral_redis_server() -> Iterator[str]:
    """Start a real local redis-server on an ephemeral localhost port."""
    redis_bin = shutil.which("redis-server") or "/opt/homebrew/bin/redis-server"
    port = find_free_port()
    proc = subprocess.Popen(
        [
            redis_bin,
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
            "--save",
            "",
            "--appendonly",
            "no",
            "--loglevel",
            "warning",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        wait_tcp("127.0.0.1", port, timeout=5.0)
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@asynccontextmanager
async def connect_real_redis(url: str) -> AsyncIterator[RedisClient]:
    client = RedisClient.from_url(url)
    await client.raw.flushdb()
    try:
        yield client
    finally:
        await client.close()


@dataclass
class _MutableUser:
    id: int
    username: str
    balance: Decimal
    frozen_balance: Decimal = Decimal("0")
    is_bankrupt: bool = False
    bankrupt_count: int = 0
    bankrupt_at: datetime | None = None
    created_at: datetime | None = None

    def to_simple(self) -> SimpleUserRow:
        return SimpleUserRow(
            id=self.id,
            username=self.username,
            balance=self.balance,
            frozen_balance=self.frozen_balance,
            is_bankrupt=self.is_bankrupt,
            bankrupt_count=self.bankrupt_count,
            bankrupt_at=self.bankrupt_at,
            created_at=self.created_at,
        )


class InMemoryFuturesRepo:
    """Transactional in-memory PostgreSQL fake matching `FuturesRepository` with rollback & TxHooks."""

    def __init__(self, *, now_ms_fn: Callable[[], int] | None = None) -> None:
        self.users: dict[int, _MutableUser] = {}
        self.positions: dict[int, FuturesPositionRow] = {}
        self.orders: dict[int, FuturesOrderRow] = {}
        self.ledger: list[UserLedgerDTO] = []
        self.force_orders: list[ForceOrderDTO] = []
        self._next_pos_id = 1
        self._next_order_id = 1
        self._next_ledger_id = 1
        self._now_ms_fn = now_ms_fn

    def _now_dt(self) -> datetime:
        if self._now_ms_fn is not None:
            return datetime.fromtimestamp(self._now_ms_fn() / 1000.0)
        return datetime.now()

    def add_user(
        self,
        user_id: int,
        balance: Decimal,
        *,
        username: str | None = None,
        frozen_balance: Decimal = Decimal("0"),
        is_bankrupt: bool = False,
    ) -> _MutableUser:
        u = _MutableUser(
            id=user_id,
            username=username or f"user_{user_id}",
            balance=balance,
            frozen_balance=frozen_balance,
            is_bankrupt=is_bankrupt,
            created_at=datetime.now(),
        )
        self.users[user_id] = u
        return u

    @asynccontextmanager
    async def tx(self, conn: Any = None) -> AsyncIterator[Any]:
        snap = copy.deepcopy((self.users, self.positions, self.orders, self.ledger, self._next_pos_id, self._next_order_id, self._next_ledger_id))
        if conn is not None:
            try:
                yield conn
            except Exception:
                self.users, self.positions, self.orders, self.ledger, self._next_pos_id, self._next_order_id, self._next_ledger_id = snap
                raise
            return

        t1, t2, commits, completions = TxHooks.begin()
        committed = False
        try:
            yield self
            committed = True
        except Exception:
            self.users, self.positions, self.orders, self.ledger, self._next_pos_id, self._next_order_id, self._next_ledger_id = snap
            raise
        finally:
            await TxHooks.finish(t1, t2, commits, completions, committed=committed)

    # ---- User ----

    async def select_user_by_id(self, user_id: int, *, conn: Any = None) -> SimpleUserRow | None:
        u = self.users.get(user_id)
        return u.to_simple() if u is not None else None

    async def select_user_for_update(self, user_id: int, *, conn: Any) -> SimpleUserRow | None:
        return await self.select_user_by_id(user_id, conn=conn)

    # ---- Cross Snapshot ----

    async def select_cross_snapshot(self, user_id: int, *, conn: Any = None) -> list[CrossSnapshotRow]:
        u = self.users.get(user_id)
        if u is None:
            return []
        pending_reserved = sum(
            (
                o.frozen_amount or _ZERO
                for o in self.orders.values()
                if o.user_id == user_id
                and o.status in ("PENDING", "TRIGGERED", "PROCESSING")
                and o.margin_mode == "CROSS"
                and not o.order_side.startswith("CLOSE")
            ),
            _ZERO,
        )
        cross_positions = [
            p for p in self.positions.values()
            if p.user_id == user_id and p.status == "OPEN" and p.is_cross
        ]
        if not cross_positions:
            return [CrossSnapshotRow(balance=u.balance, pending_reserved=pending_reserved)]
        return [
            CrossSnapshotRow(
                balance=u.balance,
                pending_reserved=pending_reserved,
                position_id=p.id,
                symbol=p.symbol,
                side=p.side,
                leverage=p.leverage,
                quantity=p.quantity,
                entry_price=p.entry_price,
                margin=p.margin,
                funding_fee_total=p.funding_fee_total,
            )
            for p in cross_positions
        ]

    # ---- Positions ----

    async def insert_position(self, pos: FuturesPositionRow, *, conn: Any = None) -> FuturesPositionRow:
        pos.id = self._next_pos_id
        self._next_pos_id += 1
        now = self._now_dt()
        if pos.created_at is None:
            pos.created_at = now
        pos.updated_at = now
        self.positions[pos.id] = copy.deepcopy(pos)
        return copy.deepcopy(pos)

    async def select_position_by_id(self, position_id: int, *, conn: Any = None) -> FuturesPositionRow | None:
        p = self.positions.get(position_id)
        return copy.deepcopy(p) if p is not None else None

    async def select_open_positions(
        self,
        *,
        user_id: int | None = None,
        symbol: str | None = None,
        margin_mode: str | None = None,
        order_by: str = "id ASC",
        conn: Any = None,
    ) -> list[FuturesPositionRow]:
        out = [
            copy.deepcopy(p)
            for p in self.positions.values()
            if p.status == "OPEN"
            and (user_id is None or p.user_id == user_id)
            and (not symbol or p.symbol == symbol)
            and (not margin_mode or (p.margin_mode or "ISOLATED") == margin_mode)
        ]
        if order_by == "created_at DESC":
            out.sort(key=lambda p: (p.created_at or datetime.min, p.id), reverse=True)
        else:
            out.sort(key=lambda p: p.id)
        return out

    async def select_closed_positions(
        self,
        user_id: int,
        symbol: str | None,
        limit: int,
        *,
        conn: Any = None,
    ) -> list[FuturesPositionRow]:
        out = [
            copy.deepcopy(p)
            for p in self.positions.values()
            if p.user_id == user_id
            and p.status in ("CLOSED", "LIQUIDATED")
            and (not symbol or p.symbol == symbol)
        ]
        out.sort(key=lambda p: (p.updated_at or datetime.min, p.id), reverse=True)
        return out[: max(1, min(500, limit))]

    async def select_open_symbols(self, *, conn: Any = None) -> list[str]:
        return sorted({p.symbol for p in self.positions.values() if p.status == "OPEN"})

    async def select_open_cross_user_ids(self, *, conn: Any = None) -> set[int]:
        return {p.user_id for p in self.positions.values() if p.status == "OPEN" and p.is_cross}

    async def select_open_cross_symbols_for_user(self, user_id: int, *, conn: Any = None) -> set[str]:
        return {p.symbol for p in self.positions.values() if p.user_id == user_id and p.status == "OPEN" and p.is_cross}

    async def has_open_cross_positions(self, user_id: int, *, conn: Any = None) -> bool:
        return any(p.user_id == user_id and p.status == "OPEN" and p.is_cross for p in self.positions.values())

    async def update_leverage_and_margin(
        self, position_id: int, leverage: int, margin: Decimal, *, conn: Any = None
    ) -> int:
        p = self.positions.get(position_id)
        if p is None or p.status != "OPEN":
            return 0
        p.leverage = leverage
        p.margin = margin
        p.updated_at = datetime.now()
        return 1

    async def atomic_add_margin(self, position_id: int, amount: Decimal, *, conn: Any = None) -> int:
        p = self.positions.get(position_id)
        if p is None or p.status != "OPEN":
            return 0
        p.margin += amount
        p.updated_at = datetime.now()
        return 1

    async def atomic_reduce_margin(self, position_id: int, amount: Decimal, *, conn: Any = None) -> int:
        p = self.positions.get(position_id)
        if p is None or p.status != "OPEN" or p.margin < amount:
            return 0
        p.margin -= amount
        p.updated_at = datetime.now()
        return 1

    async def select_margin_for_update(self, position_id: int, *, conn: Any) -> Decimal | None:
        p = self.positions.get(position_id)
        if p is None or p.status != "OPEN":
            return None
        return p.margin

    async def atomic_partial_close(
        self, position_id: int, qty: Decimal, margin_part: Decimal, *, conn: Any = None
    ) -> int:
        p = self.positions.get(position_id)
        if p is None or p.status != "OPEN" or p.quantity < qty or p.margin < margin_part:
            return 0
        p.quantity -= qty
        p.margin -= margin_part
        p.updated_at = datetime.now()
        return 1

    async def cas_close_position(
        self, position_id: int, new_status: str, closed_price: Decimal, closed_pnl: Decimal, *, conn: Any = None
    ) -> int:
        p = self.positions.get(position_id)
        if p is None or p.status != "OPEN":
            return 0
        p.status = new_status
        p.closed_price = closed_price
        p.closed_pnl = closed_pnl
        p.updated_at = datetime.now()
        return 1

    async def atomic_add_funding_fee_total(self, position_id: int, fee: Decimal, *, conn: Any = None) -> int:
        p = self.positions.get(position_id)
        if p is None or p.status != "OPEN":
            return 0
        p.funding_fee_total += fee
        p.updated_at = datetime.now()
        return 1

    async def atomic_increase_position(
        self, position_id: int, new_entry_price: Decimal, add_qty: Decimal, add_margin: Decimal, *, conn: Any = None
    ) -> int:
        p = self.positions.get(position_id)
        if p is None or p.status != "OPEN":
            return 0
        p.entry_price = new_entry_price
        p.quantity += add_qty
        p.margin += add_margin
        p.updated_at = datetime.now()
        return 1

    async def update_stop_losses(self, position_id: int, stop_losses: list[SlTpItem] | None, *, conn: Any = None) -> int:
        p = self.positions.get(position_id)
        if p is None or p.status != "OPEN":
            return 0
        p.stop_losses = copy.deepcopy(stop_losses)
        p.updated_at = datetime.now()
        return 1

    async def update_take_profits(self, position_id: int, take_profits: list[SlTpItem] | None, *, conn: Any = None) -> int:
        p = self.positions.get(position_id)
        if p is None or p.status != "OPEN":
            return 0
        p.take_profits = copy.deepcopy(take_profits)
        p.updated_at = datetime.now()
        return 1

    # ---- Orders ----

    async def insert_order(self, order: FuturesOrderRow, *, conn: Any = None) -> FuturesOrderRow:
        order.id = self._next_order_id
        self._next_order_id += 1
        now = self._now_dt()
        if order.created_at is None:
            order.created_at = now
        order.updated_at = now
        self.orders[order.id] = copy.deepcopy(order)
        return copy.deepcopy(order)

    async def select_order_by_id(self, order_id: int, *, conn: Any = None) -> FuturesOrderRow | None:
        o = self.orders.get(order_id)
        return copy.deepcopy(o) if o is not None else None

    async def select_pending_orders(
        self, user_id: int, symbol: str | None = None, *, conn: Any = None
    ) -> list[FuturesOrderRow]:
        return [
            copy.deepcopy(o)
            for o in self.orders.values()
            if o.user_id == user_id and o.status == "PENDING" and (not symbol or o.symbol == symbol)
        ]

    async def select_pending_close_orders(
        self, user_id: int, position_id: int, *, conn: Any = None
    ) -> list[FuturesOrderRow]:
        return [
            copy.deepcopy(o)
            for o in self.orders.values()
            if o.user_id == user_id
            and o.position_id == position_id
            and o.status == "PENDING"
            and o.order_side in ("CLOSE_LONG", "CLOSE_SHORT")
        ]

    async def select_pending_or_triggered_cross_open_orders(
        self, user_id: int, *, conn: Any = None
    ) -> list[FuturesOrderRow]:
        return [
            copy.deepcopy(o)
            for o in self.orders.values()
            if o.user_id == user_id
            and o.margin_mode == "CROSS"
            and o.status in ("PENDING", "TRIGGERED")
            and not o.order_side.startswith("CLOSE")
        ]

    async def select_pending_limit_orders(self, *, conn: Any = None) -> list[FuturesOrderRow]:
        return [
            copy.deepcopy(o)
            for o in self.orders.values()
            if o.status == "PENDING" and o.order_type == "LIMIT"
        ]

    async def select_triggered_limit_orders(self, *, conn: Any = None) -> list[FuturesOrderRow]:
        return [
            copy.deepcopy(o)
            for o in self.orders.values()
            if o.status == "TRIGGERED" and o.order_type == "LIMIT"
        ]

    async def select_group_orders(self, user_id: int, group_id: str, *, conn: Any = None) -> list[FuturesOrderRow]:
        out = [
            copy.deepcopy(o)
            for o in self.orders.values()
            if o.user_id == user_id and o.group_id == group_id
        ]
        out.sort(key=lambda o: o.id)
        return out

    async def select_user_orders_page(
        self, user_id: int, status: str | None, symbol: str | None, page_num: int, page_size: int, *, conn: Any = None
    ) -> tuple[list[FuturesOrderRow], int]:
        rows = [
            copy.deepcopy(o)
            for o in self.orders.values()
            if o.user_id == user_id
            and (not status or o.status == status)
            and (not symbol or o.symbol == symbol)
        ]
        rows.sort(key=lambda o: (o.created_at or datetime.min, o.id), reverse=True)
        total = len(rows)
        offset = (max(1, page_num) - 1) * page_size
        return rows[offset : offset + page_size], total

    async def select_latest_filled_orders(self, limit: int = 20, *, conn: Any = None) -> list[FuturesOrderRow]:
        rows = [copy.deepcopy(o) for o in self.orders.values() if o.status == "FILLED"]
        rows.sort(key=lambda o: (o.created_at or datetime.min, o.id), reverse=True)
        return rows[:limit]

    async def cas_update_order_status(self, order_id: int, old_status: str, new_status: str, *, conn: Any = None) -> int:
        o = self.orders.get(order_id)
        if o is None or o.status != old_status:
            return 0
        o.status = new_status
        o.updated_at = datetime.now()
        return 1

    async def cas_cancel_order(self, order_id: int, old_status: str, reason: str, *, conn: Any = None) -> int:
        o = self.orders.get(order_id)
        if o is None or o.status != old_status:
            return 0
        o.status = "CANCELLED"
        o.cancel_reason = reason
        o.updated_at = datetime.now()
        return 1

    async def cas_update_to_triggered(self, order_id: int, trigger_price: Decimal, *, conn: Any = None) -> int:
        o = self.orders.get(order_id)
        if o is None or o.status != "PENDING":
            return 0
        o.status = "TRIGGERED"
        o.filled_price = trigger_price
        o.updated_at = datetime.now()
        return 1

    async def cas_mark_processing(self, order_id: int, *, conn: Any = None) -> int:
        o = self.orders.get(order_id)
        if o is None or o.status != "TRIGGERED":
            return 0
        o.status = "PROCESSING"
        o.updated_at = datetime.now()
        return 1

    async def cas_update_to_filled(
        self,
        order_id: int,
        position_id: int | None,
        quantity: Decimal,
        filled_price: Decimal,
        filled_amount: Decimal,
        commission: Decimal,
        margin_amount: Decimal | None,
        realized_pnl: Decimal | None,
        *,
        conn: Any = None,
    ) -> int:
        o = self.orders.get(order_id)
        if o is None or o.status != "PROCESSING":
            return 0
        o.status = "FILLED"
        if position_id is not None:
            o.position_id = position_id
        o.quantity = quantity
        o.filled_price = filled_price
        o.filled_amount = filled_amount
        o.commission = commission
        o.margin_amount = margin_amount
        o.realized_pnl = realized_pnl
        o.updated_at = datetime.now()
        return 1

    async def cancel_pending_close_orders(self, position_id: int, *, conn: Any = None) -> list[FuturesOrderRow]:
        out: list[FuturesOrderRow] = []
        for o in self.orders.values():
            if o.position_id == position_id and o.status == "PENDING" and o.order_side.startswith("CLOSE"):
                o.status = "CANCELLED"
                o.updated_at = datetime.now()
                out.append(copy.deepcopy(o))
        return out

    async def cancel_grouped_open_orders(
        self, user_id: int, symbol: str, order_side: str, *, conn: Any = None
    ) -> list[FuturesOrderRow]:
        out: list[FuturesOrderRow] = []
        for o in self.orders.values():
            if (
                o.user_id == user_id
                and o.symbol == symbol
                and o.order_side == order_side
                and o.group_id is not None
                and o.status in ("PENDING", "TRIGGERED")
            ):
                o.status = "CANCELLED"
                o.cancel_reason = "GROUP_CLOSED"
                o.updated_at = datetime.now()
                out.append(copy.deepcopy(o))
        return out

    async def update_pending_protection(
        self,
        user_id: int,
        order_id: int,
        stop_losses: list[SlTpItem] | None,
        take_profits: list[SlTpItem] | None,
        *,
        conn: Any = None,
    ) -> int:
        o = self.orders.get(order_id)
        if (
            o is None
            or o.user_id != user_id
            or o.status != "PENDING"
            or o.order_type != "LIMIT"
            or o.order_side not in ("OPEN_LONG", "OPEN_SHORT")
        ):
            return 0
        if stop_losses is not None:
            o.stop_losses = copy.deepcopy(stop_losses)
        if take_profits is not None:
            o.take_profits = copy.deepcopy(take_profits)
        o.updated_at = datetime.now()
        return 1

    async def sum_realized_pnl_by_position_ids(self, position_ids: Sequence[int], *, conn: Any = None) -> dict[int, Decimal]:
        id_set = set(position_ids)
        totals: dict[int, Decimal] = {}
        for o in self.orders.values():
            if o.position_id in id_set and o.status in ("FILLED", "STOP_LOSS", "TAKE_PROFIT", "LIQUIDATED"):
                net = (o.realized_pnl or _ZERO) - (o.commission or _ZERO) - (o.liquidation_fee or _ZERO)
                totals[o.position_id] = totals.get(o.position_id, _ZERO) + net
        return totals

    async def sum_opened_quantity_by_position_ids(self, position_ids: Sequence[int], *, conn: Any = None) -> dict[int, Decimal]:
        id_set = set(position_ids)
        totals: dict[int, Decimal] = {}
        for o in self.orders.values():
            if o.position_id in id_set and not o.order_side.startswith("CLOSE") and o.status == "FILLED":
                totals[o.position_id] = totals.get(o.position_id, _ZERO) + o.quantity
        return totals

    async def last_close_status_by_position_ids(self, position_ids: Sequence[int], *, conn: Any = None) -> dict[int, str]:
        id_set = set(position_ids)
        best: dict[int, tuple[datetime, int, str]] = {}
        for o in self.orders.values():
            if (
                o.position_id in id_set
                and o.order_side.startswith("CLOSE")
                and o.status in ("FILLED", "STOP_LOSS", "TAKE_PROFIT", "LIQUIDATED")
            ):
                key = (o.updated_at or datetime.min, o.id)
                cur = best.get(o.position_id)
                if cur is None or key > (cur[0], cur[1]):
                    best[o.position_id] = (key[0], key[1], o.status)
        return {pid: v[2] for pid, v in best.items()}

    async def select_position_history_page(
        self, user_id: int, symbol: str | None, page_num: int, page_size: int, *, conn: Any = None
    ) -> PageResult[PositionHistoryDTO]:
        closed = await self.select_closed_positions(user_id, symbol, 500)
        items: list[PositionHistoryDTO] = []
        for p in closed:
            pos_orders = [
                o for o in self.orders.values()
                if o.position_id == p.id and o.status in ("FILLED", "STOP_LOSS", "TAKE_PROFIT", "LIQUIDATED")
            ]
            closed_qty = sum((o.quantity for o in pos_orders if o.order_side.startswith("CLOSE")), _ZERO)
            close_amount = sum((o.filled_amount or _ZERO for o in pos_orders if o.order_side.startswith("CLOSE")), _ZERO)
            invested = sum((o.margin_amount or _ZERO for o in pos_orders if not o.order_side.startswith("CLOSE")), _ZERO)
            comm = sum((o.commission or _ZERO for o in pos_orders), _ZERO)
            liq_fee = sum((o.liquidation_fee or _ZERO for o in pos_orders), _ZERO)
            net_pnl = sum(
                ((o.realized_pnl or _ZERO) - (o.commission or _ZERO) - (o.liquidation_fee or _ZERO) for o in pos_orders),
                _ZERO,
            )
            realized = net_pnl - p.funding_fee_total
            close_avg = (close_amount / closed_qty).quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP) if closed_qty > 0 else None
            roi = (realized / invested * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if invested > 0 else None
            items.append(
                PositionHistoryDTO(
                    id=p.id,
                    symbol=p.symbol,
                    side=p.side,
                    margin_mode=p.margin_mode or "ISOLATED",
                    leverage=p.leverage,
                    status=p.status,
                    memo=p.memo,
                    entry_price=p.entry_price,
                    closed_qty=closed_qty,
                    close_amount=close_amount,
                    close_avg_price=close_avg,
                    invested_margin=invested,
                    commission=comm,
                    liquidation_fee=liq_fee,
                    funding_fee_total=p.funding_fee_total,
                    realized_pnl=realized,
                    roi_pct=roi,
                    opened_at=p.created_at,
                    closed_at=p.updated_at,
                    fills=[],
                )
            )
        offset = (max(1, page_num) - 1) * page_size
        return PageResult.of(items[offset : offset + page_size], total=len(items), current=page_num, size=page_size)

    async def select_force_orders_page(
        self, symbol: str | None, page_num: int, page_size: int, *, conn: Any = None
    ) -> PageResult[ForceOrderDTO]:
        rows = [f for f in self.force_orders if not symbol or f.symbol == symbol]
        offset = (max(1, page_num) - 1) * page_size
        return PageResult.of(rows[offset : offset + page_size], total=len(rows), current=page_num, size=page_size)

    async def select_latest_force_order(self, *, conn: Any = None) -> ForceOrderDTO | None:
        return self.force_orders[0] if self.force_orders else None

    async def select_ledger_cursor(
        self, user_id: int, before_id: int | None, limit: int, *, conn: Any = None
    ) -> list[UserLedgerDTO]:
        rows = [
            r for r in self.ledger
            if r.user_id == user_id and (before_id is None or r.id < before_id)
        ]
        rows.sort(key=lambda r: r.id, reverse=True)
        return rows[: max(1, min(100, limit))]

    def append_ledger(
        self,
        user_id: int,
        wallet: LedgerWallet,
        delta: Decimal,
        balance_after: Decimal,
        meta: LedgerMeta,
    ) -> None:
        lid = self._next_ledger_id
        self._next_ledger_id += 1
        self.ledger.append(
            UserLedgerDTO(
                id=lid,
                user_id=user_id,
                wallet=wallet,
                biz_type=meta.biz_type,
                delta=delta,
                balance_after=balance_after,
                fee=meta.fee,
                ref_type=meta.ref_type,
                ref_id=meta.ref_id,
                symbol=meta.symbol,
                remark=meta.remark,
                created_at=datetime.now(),
            )
        )


class FakeAtomicLedgerRepo:
    """In-memory implementation of `AtomicLedgerRepoProtocol` backed by `InMemoryFuturesRepo`."""

    def __init__(self, repo: InMemoryFuturesRepo) -> None:
        self.repo = repo

    async def atomic_deduct_balance(
        self, conn: Any, user_id: int, amount: Decimal, meta: LedgerMeta
    ) -> Decimal | None:
        u = self.repo.users.get(user_id)
        if u is None or u.balance < amount:
            return None
        u.balance -= amount
        self.repo.append_ledger(user_id, LedgerWallet.BALANCE, -amount, u.balance, meta)
        return u.balance

    async def atomic_add_balance(
        self, conn: Any, user_id: int, amount: Decimal, meta: LedgerMeta
    ) -> Decimal | None:
        u = self.repo.users.get(user_id)
        if u is None:
            return None
        u.balance += amount
        self.repo.append_ledger(user_id, LedgerWallet.BALANCE, amount, u.balance, meta)
        return u.balance

    async def atomic_settle_balance(
        self, conn: Any, user_id: int, delta: Decimal, meta: LedgerMeta
    ) -> Decimal | None:
        u = self.repo.users.get(user_id)
        if u is None:
            return None
        u.balance += delta
        self.repo.append_ledger(user_id, LedgerWallet.BALANCE, delta, u.balance, meta)
        return u.balance

    async def atomic_freeze_balance(
        self, conn: Any, user_id: int, amount: Decimal, meta: LedgerMeta
    ) -> BalanceFrozenResult | None:
        u = self.repo.users.get(user_id)
        if u is None or u.balance < amount:
            return None
        u.balance -= amount
        u.frozen_balance += amount
        self.repo.append_ledger(user_id, LedgerWallet.BALANCE, -amount, u.balance, meta)
        self.repo.append_ledger(user_id, LedgerWallet.FROZEN, amount, u.frozen_balance, meta)
        return BalanceFrozenResult(balance=u.balance, frozen_balance=u.frozen_balance)

    async def atomic_unfreeze_balance(
        self, conn: Any, user_id: int, amount: Decimal, meta: LedgerMeta
    ) -> BalanceFrozenResult | None:
        u = self.repo.users.get(user_id)
        if u is None or u.frozen_balance < amount:
            return None
        u.frozen_balance -= amount
        u.balance += amount
        self.repo.append_ledger(user_id, LedgerWallet.FROZEN, -amount, u.frozen_balance, meta)
        self.repo.append_ledger(user_id, LedgerWallet.BALANCE, amount, u.balance, meta)
        return BalanceFrozenResult(balance=u.balance, frozen_balance=u.frozen_balance)

    async def atomic_consume_frozen(
        self, conn: Any, user_id: int, amount: Decimal, meta: LedgerMeta
    ) -> Decimal | None:
        u = self.repo.users.get(user_id)
        if u is None or u.frozen_balance < amount:
            return None
        u.frozen_balance -= amount
        self.repo.append_ledger(user_id, LedgerWallet.FROZEN, -amount, u.frozen_balance, meta)
        return u.frozen_balance

    async def atomic_deduct_funding_fee_from_margin(
        self, conn: Any, user_id: int, position_id: int, fee: Decimal, meta: LedgerMeta
    ) -> Decimal | None:
        p = self.repo.positions.get(position_id)
        if p is None or p.status != "OPEN" or p.margin < fee:
            return None
        p.margin -= fee
        p.funding_fee_total += fee
        self.repo.append_ledger(user_id, LedgerWallet.POSITION_MARGIN, -fee, p.margin, meta)
        return p.margin

    async def atomic_zero_margin_for_funding(
        self, conn: Any, user_id: int, position_id: int, deducted: Decimal, meta: LedgerMeta
    ) -> Decimal | None:
        p = self.repo.positions.get(position_id)
        if p is None or p.status != "OPEN" or p.margin <= _ZERO:
            return None
        p.funding_fee_total += p.margin
        p.margin = _ZERO
        self.repo.append_ledger(user_id, LedgerWallet.POSITION_MARGIN, -deducted, _ZERO, meta)
        return _ZERO


class FakeBookFillPricer:
    """Deterministic `BookFillPricerProtocol` using fallback or overridden prices."""

    def __init__(self, override_prices: dict[str, Decimal] | None = None) -> None:
        self.override_prices = override_prices or {}

    async def futures(
        self, symbol: str, buy: bool, qty: Decimal, fallback: Decimal, price_at: int | None = None
    ) -> Decimal:
        return self.override_prices.get(symbol, fallback)

    async def futures_within_limit(
        self, symbol: str, buy: bool, qty: Decimal, limit: Decimal, fallback: Decimal
    ) -> Decimal | None:
        p = self.override_prices.get(symbol, fallback)
        if buy and p <= limit:
            return p
        if not buy and p >= limit:
            return p
        return None


class FakeTradeFilterRegistry:
    """Exact replica of `TradeFilterRegistry` using `TradeFilterDefaults`."""

    def validate_futures_order(self, symbol: str, qty: Decimal, price: Decimal | None) -> None:
        f = TradeFilterDefaults.futures(symbol)
        if f is None:
            return
        if qty < f.min_qty or (qty % f.step_size) != _ZERO:
            raise BizException(ErrorCode.TRADE_STEP_INVALID)
        if price is not None and (price * qty) < f.min_notional:
            raise BizException(ErrorCode.TRADE_MIN_NOTIONAL)

    def validate_futures_close(self, symbol: str, close_qty: Decimal, position_qty: Decimal) -> None:
        f = TradeFilterDefaults.futures(symbol)
        if f is None or close_qty == position_qty:
            return
        if (close_qty % f.step_size) != _ZERO:
            raise BizException(ErrorCode.TRADE_STEP_INVALID)

    def liquidation_fee(self, symbol: str, close_value: Decimal) -> Decimal:
        rate = TradeFilterDefaults.LIQUIDATION_FEE.get(symbol.upper(), TradeFilterDefaults.DEFAULT_LIQUIDATION_FEE)
        return round2(rate * close_value)

    def all_futures(self) -> dict[str, TradeFilter]:
        return dict(TradeFilterDefaults.FUTURES)

    def all_spot(self) -> dict[str, TradeFilter]:
        return dict(TradeFilterDefaults.SPOT)


class RealRedisLimitOrderIndex:
    """Real Redis ZSet `LimitOrderIndexProtocol` matching `LimitOrderIndex.java`."""

    FUTURES_OPEN_LONG = "futures:limit:open_long:"
    FUTURES_OPEN_SHORT = "futures:limit:open_short:"
    FUTURES_CLOSE_LONG = "futures:limit:close_long:"
    FUTURES_CLOSE_SHORT = "futures:limit:close_short:"

    def __init__(self, cache: CacheService) -> None:
        self.cache = cache

    @classmethod
    def _key(cls, order: FuturesOrderRow) -> str:
        side = order.order_side
        if side in ("OPEN_LONG", "INCREASE_LONG"):
            return cls.FUTURES_OPEN_LONG + order.symbol
        if side in ("OPEN_SHORT", "INCREASE_SHORT"):
            return cls.FUTURES_OPEN_SHORT + order.symbol
        if side == "CLOSE_LONG":
            return cls.FUTURES_CLOSE_LONG + order.symbol
        if side == "CLOSE_SHORT":
            return cls.FUTURES_CLOSE_SHORT + order.symbol
        raise ValueError(f"Unknown order side {side}")

    async def add_futures(self, order: FuturesOrderRow) -> None:
        assert order.limit_price is not None
        await self.cache.zadd(self._key(order), str(order.id), float(order.limit_price))

    async def remove_futures(self, order: FuturesOrderRow) -> None:
        await self.cache.zrem(self._key(order), str(order.id))

    async def crossed_futures(
        self,
        symbol: str,
        ticks: Sequence[PriceTick],
        load: Callable[[int], Awaitable[FuturesOrderRow | None]],
    ) -> list[CrossedOrder[FuturesOrderRow]]:
        out: list[CrossedOrder[FuturesOrderRow]] = []
        out.extend(await self._crossed(self.FUTURES_OPEN_LONG + symbol, ticks, True, load))
        out.extend(await self._crossed(self.FUTURES_CLOSE_SHORT + symbol, ticks, True, load))
        out.extend(await self._crossed(self.FUTURES_OPEN_SHORT + symbol, ticks, False, load))
        out.extend(await self._crossed(self.FUTURES_CLOSE_LONG + symbol, ticks, False, load))
        return out

    async def _crossed(
        self,
        key: str,
        ticks: Sequence[PriceTick],
        buy: bool,
        load: Callable[[int], Awaitable[FuturesOrderRow | None]],
    ) -> list[CrossedOrder[FuturesOrderRow]]:
        if not ticks:
            return []
        low, high = PriceTick.low_high(ticks)
        min_s: float | str = math.nextafter(float(low), math.inf) if buy else 0.0
        max_s: float | str = "+inf" if buy else math.nextafter(float(high), -math.inf)
        candidates = await self.cache.zrange_by_score_with_scores(key, min_s, max_s)
        out: list[CrossedOrder[FuturesOrderRow]] = []
        for oid_str, _ in candidates:
            order = await load(int(oid_str))
            if order is None:
                await self.cache.zrem(key, oid_str)
                continue
            assert order.limit_price is not None
            idx = PriceTick.first_touch(
                ticks,
                to_epoch_ms(order.created_at),
                order.limit_price,
                below=buy,
                strict=True,
            )
            if idx < 0:
                continue
            out.append(CrossedOrder(order=order, tick=idx, price=ticks[idx].touch_price(order.limit_price, below=buy)))
        return out


class FakeBankruptcyHook:
    def __init__(self, repo: InMemoryFuturesRepo) -> None:
        self.repo = repo
        self.bankrupt_now_calls: list[int] = []
        self.bankrupt_if_nothing_left_calls: list[int] = []

    async def bankrupt_now(self, user_id: int, conn: Any | None = None) -> None:
        self.bankrupt_now_calls.append(user_id)
        u = self.repo.users.get(user_id)
        if u is not None:
            u.is_bankrupt = True
            u.bankrupt_count += 1
            u.balance = _ZERO
            u.frozen_balance = _ZERO

    async def bankrupt_if_nothing_left(self, user_id: int) -> None:
        self.bankrupt_if_nothing_left_calls.append(user_id)


class FakeNotificationHook:
    def __init__(self) -> None:
        self.notifications: list[dict[str, Any]] = []
        self.unread_pushes: list[int] = []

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
        self.notifications.append(
            {
                "user_id": user_id,
                "type": notif_type,
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "price": price,
                "pnl": pnl,
            }
        )

    async def push_unread_after_commit(self, user_id: int) -> None:
        self.unread_pushes.append(user_id)


@pytest.mark.asyncio
async def test_harness_tx_rollback_restores_state() -> None:
    repo = InMemoryFuturesRepo()
    ledger = FakeAtomicLedgerRepo(repo)
    repo.add_user(1, Decimal("1000.00"))
    committed_flag = []

    with pytest.raises(RuntimeError, match="boom"):
        async with repo.tx() as conn:
            await ledger.atomic_deduct_balance(conn, 1, Decimal("100.00"), LedgerMeta(LedgerBizType.FUTURES_OPEN_MARGIN))
            await TxHooks.run_after_commit(lambda: committed_flag.append(True))
            raise RuntimeError("boom")

    assert repo.users[1].balance == Decimal("1000.00")
    assert repo.ledger == []
    assert committed_flag == []
