"""Async PostgreSQL repository for `futures_position`, `futures_order`, `force_order`, and history queries.

All SQL statements match upstream `FuturesPositionMapper.java` and `FuturesOrderMapper.java`.
Transaction blocks automatically bind `TxHooks` so after-commit / after-completion hooks
(Redis index updates, CrossBandRegistry second-bump, TradeEvents, bankruptcy checks) fire
strictly after DB commit/completion.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any

import asyncpg

from wiib_common.db import Database
from wiib_common.enums import LedgerBizType, LedgerWallet
from wiib_common.schemas import (
    PageResult,
    PositionFillDTO,
    PositionHistoryDTO,
    SlTpItem,
    UserLedgerDTO,
)
from wiib_sim.futures.models import (
    CrossSnapshotRow,
    ForceOrderDTO,
    FuturesOrderRow,
    FuturesPositionRow,
    TxHooks,
)
from wiib_sim.futures.protocols import SimpleUserRow


def _parse_sltp_list(raw: Any) -> list[SlTpItem] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = json.loads(raw, parse_float=Decimal)
    if not isinstance(raw, list):
        return None
    out: list[SlTpItem] = []
    for item in raw:
        if isinstance(item, SlTpItem):
            out.append(item)
        elif isinstance(item, dict):
            out.append(SlTpItem.model_validate(item))
    return out


def _serialize_sltp_list(items: Sequence[SlTpItem] | None) -> list[dict[str, Any]] | None:
    if items is None:
        return None
    return [item.model_dump(mode="json", by_alias=True) for item in items]


def _row_to_position(r: Any) -> FuturesPositionRow:
    return FuturesPositionRow(
        id=int(r["id"]),
        user_id=int(r["user_id"]),
        symbol=str(r["symbol"]),
        side=str(r["side"]),
        margin_mode=r["margin_mode"],
        leverage=int(r["leverage"]),
        quantity=Decimal(r["quantity"]),
        entry_price=Decimal(r["entry_price"]),
        margin=Decimal(r["margin"]),
        funding_fee_total=Decimal(r["funding_fee_total"]) if r["funding_fee_total"] is not None else Decimal("0"),
        stop_losses=_parse_sltp_list(r["stop_losses"]),
        take_profits=_parse_sltp_list(r["take_profits"]),
        status=str(r["status"]),
        closed_price=Decimal(r["closed_price"]) if r["closed_price"] is not None else None,
        closed_pnl=Decimal(r["closed_pnl"]) if r["closed_pnl"] is not None else None,
        memo=r["memo"],
        created_at=r["created_at"],
        updated_at=r["updated_at"],
    )


def _row_to_order(r: Any) -> FuturesOrderRow:
    return FuturesOrderRow(
        id=int(r["id"]),
        user_id=int(r["user_id"]),
        position_id=int(r["position_id"]) if r["position_id"] is not None else None,
        symbol=str(r["symbol"]),
        order_side=str(r["order_side"]),
        order_type=str(r["order_type"]),
        margin_mode=str(r["margin_mode"]) if r["margin_mode"] is not None else "ISOLATED",
        quantity=Decimal(r["quantity"]),
        leverage=int(r["leverage"]),
        limit_price=Decimal(r["limit_price"]) if r["limit_price"] is not None else None,
        frozen_amount=Decimal(r["frozen_amount"]) if r["frozen_amount"] is not None else None,
        filled_price=Decimal(r["filled_price"]) if r["filled_price"] is not None else None,
        filled_amount=Decimal(r["filled_amount"]) if r["filled_amount"] is not None else None,
        margin_amount=Decimal(r["margin_amount"]) if r["margin_amount"] is not None else None,
        commission=Decimal(r["commission"]) if r["commission"] is not None else None,
        liquidation_fee=Decimal(r["liquidation_fee"]) if r["liquidation_fee"] is not None else None,
        realized_pnl=Decimal(r["realized_pnl"]) if r["realized_pnl"] is not None else None,
        stop_losses=_parse_sltp_list(r["stop_losses"]),
        take_profits=_parse_sltp_list(r["take_profits"]),
        status=str(r["status"]),
        group_id=r["group_id"],
        cancel_reason=r["cancel_reason"],
        created_at=r["created_at"],
        updated_at=r["updated_at"],
    )


def _parse_rowcount(status: str) -> int:
    # asyncpg execute returns strings like "UPDATE 1", "INSERT 0 1"
    parts = status.rsplit(" ", 1)
    try:
        return int(parts[-1])
    except (ValueError, IndexError):
        return 0


class FuturesRepository:
    """Async PostgreSQL repository backing all perpetual futures domain operations."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @asynccontextmanager
    async def tx(self, conn: asyncpg.Connection | None = None) -> AsyncIterator[Any]:
        """Execute inside a PostgreSQL transaction and flush `TxHooks` on commit/rollback."""
        if conn is not None:
            # Nested savepoint inside an existing outer tx; outer tx owns TxHooks flush.
            async with self.db.transaction(conn=conn) as c:
                yield c
            return

        t1, t2, commits, completions = TxHooks.begin()
        committed = False
        try:
            async with self.db.transaction() as c:
                yield c
            committed = True
        finally:
            await TxHooks.finish(t1, t2, commits, completions, committed=committed)

    # ==================== User Queries ====================

    async def select_user_by_id(self, user_id: int, *, conn: Any = None) -> SimpleUserRow | None:
        row = await self.db.fetchrow(
            'SELECT id, username, balance, frozen_balance, is_bankrupt, bankrupt_count, bankrupt_at, created_at '
            'FROM "user" WHERE id = $1',
            user_id,
            conn=conn,
        )
        if row is None:
            return None
        return SimpleUserRow(
            id=int(row["id"]),
            username=str(row["username"]),
            balance=Decimal(row["balance"]),
            frozen_balance=Decimal(row["frozen_balance"]) if row["frozen_balance"] is not None else Decimal("0"),
            is_bankrupt=bool(row["is_bankrupt"]),
            bankrupt_count=int(row["bankrupt_count"] or 0),
            bankrupt_at=row["bankrupt_at"],
            created_at=row["created_at"],
        )

    async def select_user_for_update(self, user_id: int, *, conn: Any) -> SimpleUserRow | None:
        row = await self.db.fetchrow(
            'SELECT id, username, balance, frozen_balance, is_bankrupt, bankrupt_count, bankrupt_at, created_at '
            'FROM "user" WHERE id = $1 FOR UPDATE',
            user_id,
            conn=conn,
        )
        if row is None:
            return None
        return SimpleUserRow(
            id=int(row["id"]),
            username=str(row["username"]),
            balance=Decimal(row["balance"]),
            frozen_balance=Decimal(row["frozen_balance"]) if row["frozen_balance"] is not None else Decimal("0"),
            is_bankrupt=bool(row["is_bankrupt"]),
            bankrupt_count=int(row["bankrupt_count"] or 0),
            bankrupt_at=row["bankrupt_at"],
            created_at=row["created_at"],
        )

    # ==================== Cross Snapshot ====================

    async def select_cross_snapshot(self, user_id: int, *, conn: Any = None) -> list[CrossSnapshotRow]:
        rows = await self.db.fetch(
            """
            SELECT u.balance,
                   (SELECT COALESCE(SUM(o.frozen_amount), 0) FROM futures_order o
                     WHERE o.user_id = u.id AND o.status IN ('PENDING', 'TRIGGERED', 'PROCESSING')
                       AND o.margin_mode = 'CROSS'
                       AND o.order_side NOT LIKE 'CLOSE%') AS pending_reserved,
                   p.id AS position_id, p.symbol, p.side, p.leverage,
                   p.quantity, p.entry_price, p.margin, p.funding_fee_total
            FROM "user" u
            LEFT JOIN futures_position p
                   ON p.user_id = u.id AND p.status = 'OPEN' AND p.margin_mode = 'CROSS'
            WHERE u.id = $1
            """,
            user_id,
            conn=conn,
        )
        out: list[CrossSnapshotRow] = []
        for r in rows:
            out.append(
                CrossSnapshotRow(
                    balance=Decimal(r["balance"]),
                    pending_reserved=Decimal(r["pending_reserved"]),
                    position_id=int(r["position_id"]) if r["position_id"] is not None else None,
                    symbol=r["symbol"],
                    side=r["side"],
                    leverage=int(r["leverage"]) if r["leverage"] is not None else None,
                    quantity=Decimal(r["quantity"]) if r["quantity"] is not None else None,
                    entry_price=Decimal(r["entry_price"]) if r["entry_price"] is not None else None,
                    margin=Decimal(r["margin"]) if r["margin"] is not None else None,
                    funding_fee_total=(
                        Decimal(r["funding_fee_total"]) if r["funding_fee_total"] is not None else Decimal("0")
                    ),
                )
            )
        return out

    # ==================== FuturesPosition ====================

    async def insert_position(self, pos: FuturesPositionRow, *, conn: Any = None) -> FuturesPositionRow:
        row = await self.db.fetchrow(
            """
            INSERT INTO futures_position (
                user_id, symbol, side, margin_mode, leverage, quantity, entry_price, margin,
                funding_fee_total, stop_losses, take_profits, status, closed_price, closed_pnl, memo
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, $11::jsonb, $12, $13, $14, $15)
            RETURNING *
            """,
            pos.user_id,
            pos.symbol,
            pos.side,
            pos.margin_mode or "ISOLATED",
            pos.leverage,
            pos.quantity,
            pos.entry_price,
            pos.margin,
            pos.funding_fee_total,
            _serialize_sltp_list(pos.stop_losses),
            _serialize_sltp_list(pos.take_profits),
            pos.status,
            pos.closed_price,
            pos.closed_pnl,
            pos.memo,
            conn=conn,
        )
        assert row is not None
        inserted = _row_to_position(row)
        pos.id = inserted.id
        pos.created_at = inserted.created_at
        pos.updated_at = inserted.updated_at
        return inserted

    async def select_position_by_id(self, position_id: int, *, conn: Any = None) -> FuturesPositionRow | None:
        row = await self.db.fetchrow("SELECT * FROM futures_position WHERE id = $1", position_id, conn=conn)
        return _row_to_position(row) if row is not None else None

    async def select_open_positions(
        self,
        *,
        user_id: int | None = None,
        symbol: str | None = None,
        margin_mode: str | None = None,
        order_by: str = "id ASC",
        conn: Any = None,
    ) -> list[FuturesPositionRow]:
        clauses = ["status = 'OPEN'"]
        args: list[Any] = []
        if user_id is not None:
            args.append(user_id)
            clauses.append(f"user_id = ${len(args)}")
        if symbol:
            args.append(symbol)
            clauses.append(f"symbol = ${len(args)}")
        if margin_mode:
            args.append(margin_mode)
            clauses.append(f"margin_mode = ${len(args)}")
        if order_by not in ("id ASC", "created_at DESC"):
            order_by = "id ASC"
        sql = f"SELECT * FROM futures_position WHERE {' AND '.join(clauses)} ORDER BY {order_by}"
        rows = await self.db.fetch(sql, *args, conn=conn)
        return [_row_to_position(r) for r in rows]

    async def select_closed_positions(
        self,
        user_id: int,
        symbol: str | None,
        limit: int,
        *,
        conn: Any = None,
    ) -> list[FuturesPositionRow]:
        safe_limit = max(1, min(500, limit))
        if symbol:
            rows = await self.db.fetch(
                "SELECT * FROM futures_position WHERE user_id = $1 AND status IN ('CLOSED', 'LIQUIDATED') "
                "AND symbol = $2 ORDER BY updated_at DESC LIMIT $3",
                user_id,
                symbol,
                safe_limit,
                conn=conn,
            )
        else:
            rows = await self.db.fetch(
                "SELECT * FROM futures_position WHERE user_id = $1 AND status IN ('CLOSED', 'LIQUIDATED') "
                "ORDER BY updated_at DESC LIMIT $2",
                user_id,
                safe_limit,
                conn=conn,
            )
        return [_row_to_position(r) for r in rows]

    async def select_open_symbols(self, *, conn: Any = None) -> list[str]:
        rows = await self.db.fetch("SELECT DISTINCT symbol FROM futures_position WHERE status = 'OPEN'", conn=conn)
        return [str(r["symbol"]) for r in rows]

    async def select_open_cross_user_ids(self, *, conn: Any = None) -> set[int]:
        rows = await self.db.fetch(
            "SELECT DISTINCT user_id FROM futures_position WHERE status = 'OPEN' AND margin_mode = 'CROSS'",
            conn=conn,
        )
        return {int(r["user_id"]) for r in rows}

    async def select_open_cross_symbols_for_user(self, user_id: int, *, conn: Any = None) -> set[str]:
        rows = await self.db.fetch(
            "SELECT DISTINCT symbol FROM futures_position WHERE user_id = $1 AND status = 'OPEN' "
            "AND margin_mode = 'CROSS'",
            user_id,
            conn=conn,
        )
        return {str(r["symbol"]) for r in rows}

    async def has_open_cross_positions(self, user_id: int, *, conn: Any = None) -> bool:
        val = await self.db.fetchval(
            "SELECT EXISTS(SELECT 1 FROM futures_position WHERE user_id = $1 AND status = 'OPEN' "
            "AND margin_mode = 'CROSS')",
            user_id,
            conn=conn,
        )
        return bool(val)

    async def update_leverage_and_margin(
        self,
        position_id: int,
        leverage: int,
        margin: Decimal,
        *,
        conn: Any = None,
    ) -> int:
        res = await self.db.execute(
            "UPDATE futures_position SET leverage = $1, margin = $2, updated_at = NOW() "
            "WHERE id = $3 AND status = 'OPEN'",
            leverage,
            margin,
            position_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def atomic_add_margin(self, position_id: int, amount: Decimal, *, conn: Any = None) -> int:
        res = await self.db.execute(
            "UPDATE futures_position SET margin = margin + $1, updated_at = NOW() "
            "WHERE id = $2 AND status = 'OPEN'",
            amount,
            position_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def atomic_reduce_margin(self, position_id: int, amount: Decimal, *, conn: Any = None) -> int:
        res = await self.db.execute(
            "UPDATE futures_position SET margin = margin - $1, updated_at = NOW() "
            "WHERE id = $2 AND status = 'OPEN' AND margin >= $1",
            amount,
            position_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def select_margin_for_update(self, position_id: int, *, conn: Any) -> Decimal | None:
        val = await self.db.fetchval(
            "SELECT margin FROM futures_position WHERE id = $1 AND status = 'OPEN' FOR UPDATE",
            position_id,
            conn=conn,
        )
        return Decimal(val) if val is not None else None

    async def atomic_partial_close(
        self,
        position_id: int,
        qty: Decimal,
        margin_part: Decimal,
        *,
        conn: Any = None,
    ) -> int:
        res = await self.db.execute(
            "UPDATE futures_position SET quantity = quantity - $1, margin = margin - $2, updated_at = NOW() "
            "WHERE id = $3 AND status = 'OPEN' AND quantity >= $1 AND margin >= $2",
            qty,
            margin_part,
            position_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def cas_close_position(
        self,
        position_id: int,
        new_status: str,
        closed_price: Decimal,
        closed_pnl: Decimal,
        *,
        conn: Any = None,
    ) -> int:
        res = await self.db.execute(
            "UPDATE futures_position SET status = $1, closed_price = $2, closed_pnl = $3, updated_at = NOW() "
            "WHERE id = $4 AND status = 'OPEN'",
            new_status,
            closed_price,
            closed_pnl,
            position_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def atomic_add_funding_fee_total(self, position_id: int, fee: Decimal, *, conn: Any = None) -> int:
        res = await self.db.execute(
            "UPDATE futures_position SET funding_fee_total = funding_fee_total + $1, updated_at = NOW() "
            "WHERE id = $2 AND status = 'OPEN'",
            fee,
            position_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def atomic_increase_position(
        self,
        position_id: int,
        new_entry_price: Decimal,
        add_qty: Decimal,
        add_margin: Decimal,
        *,
        conn: Any = None,
    ) -> int:
        res = await self.db.execute(
            "UPDATE futures_position SET entry_price = $1, quantity = quantity + $2, "
            "margin = margin + $3, updated_at = NOW() WHERE id = $4 AND status = 'OPEN'",
            new_entry_price,
            add_qty,
            add_margin,
            position_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def update_stop_losses(
        self,
        position_id: int,
        stop_losses: list[SlTpItem] | None,
        *,
        conn: Any = None,
    ) -> int:
        res = await self.db.execute(
            "UPDATE futures_position SET stop_losses = $1::jsonb, updated_at = NOW() "
            "WHERE id = $2 AND status = 'OPEN'",
            _serialize_sltp_list(stop_losses),
            position_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def update_take_profits(
        self,
        position_id: int,
        take_profits: list[SlTpItem] | None,
        *,
        conn: Any = None,
    ) -> int:
        res = await self.db.execute(
            "UPDATE futures_position SET take_profits = $1::jsonb, updated_at = NOW() "
            "WHERE id = $2 AND status = 'OPEN'",
            _serialize_sltp_list(take_profits),
            position_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    # ==================== FuturesOrder ====================

    async def insert_order(self, order: FuturesOrderRow, *, conn: Any = None) -> FuturesOrderRow:
        row = await self.db.fetchrow(
            """
            INSERT INTO futures_order (
                user_id, position_id, symbol, order_side, order_type, margin_mode,
                quantity, leverage, limit_price, frozen_amount, filled_price, filled_amount,
                margin_amount, commission, liquidation_fee, realized_pnl,
                stop_losses, take_profits, status, group_id, cancel_reason
            )
            VALUES (
                $1, $2, $3, $4, $5, $6,
                $7, $8, $9, $10, $11, $12,
                $13, $14, $15, $16,
                $17::jsonb, $18::jsonb, $19, $20, $21
            )
            RETURNING *
            """,
            order.user_id,
            order.position_id,
            order.symbol,
            order.order_side,
            order.order_type,
            order.margin_mode,
            order.quantity,
            order.leverage,
            order.limit_price,
            order.frozen_amount,
            order.filled_price,
            order.filled_amount,
            order.margin_amount,
            order.commission,
            order.liquidation_fee,
            order.realized_pnl,
            _serialize_sltp_list(order.stop_losses),
            _serialize_sltp_list(order.take_profits),
            order.status,
            order.group_id,
            order.cancel_reason,
            conn=conn,
        )
        assert row is not None
        inserted = _row_to_order(row)
        order.id = inserted.id
        order.created_at = inserted.created_at
        order.updated_at = inserted.updated_at
        return inserted

    async def select_order_by_id(self, order_id: int, *, conn: Any = None) -> FuturesOrderRow | None:
        row = await self.db.fetchrow("SELECT * FROM futures_order WHERE id = $1", order_id, conn=conn)
        return _row_to_order(row) if row is not None else None

    async def select_pending_orders(
        self,
        user_id: int,
        symbol: str | None = None,
        *,
        conn: Any = None,
    ) -> list[FuturesOrderRow]:
        if symbol:
            rows = await self.db.fetch(
                "SELECT * FROM futures_order WHERE user_id = $1 AND status = 'PENDING' AND symbol = $2",
                user_id,
                symbol,
                conn=conn,
            )
        else:
            rows = await self.db.fetch(
                "SELECT * FROM futures_order WHERE user_id = $1 AND status = 'PENDING'",
                user_id,
                conn=conn,
            )
        return [_row_to_order(r) for r in rows]

    async def select_pending_close_orders(
        self,
        user_id: int,
        position_id: int,
        *,
        conn: Any = None,
    ) -> list[FuturesOrderRow]:
        rows = await self.db.fetch(
            "SELECT * FROM futures_order WHERE user_id = $1 AND position_id = $2 "
            "AND status = 'PENDING' AND order_side IN ('CLOSE_LONG', 'CLOSE_SHORT')",
            user_id,
            position_id,
            conn=conn,
        )
        return [_row_to_order(r) for r in rows]

    async def select_pending_or_triggered_cross_open_orders(
        self,
        user_id: int,
        *,
        conn: Any = None,
    ) -> list[FuturesOrderRow]:
        rows = await self.db.fetch(
            "SELECT * FROM futures_order WHERE user_id = $1 AND margin_mode = 'CROSS' "
            "AND status IN ('PENDING', 'TRIGGERED') AND order_side NOT LIKE 'CLOSE%'",
            user_id,
            conn=conn,
        )
        return [_row_to_order(r) for r in rows]

    async def select_pending_limit_orders(self, *, conn: Any = None) -> list[FuturesOrderRow]:
        rows = await self.db.fetch(
            "SELECT * FROM futures_order WHERE status = 'PENDING' AND order_type = 'LIMIT'",
            conn=conn,
        )
        return [_row_to_order(r) for r in rows]

    async def select_triggered_limit_orders(self, *, conn: Any = None) -> list[FuturesOrderRow]:
        rows = await self.db.fetch(
            "SELECT * FROM futures_order WHERE status = 'TRIGGERED' AND order_type = 'LIMIT'",
            conn=conn,
        )
        return [_row_to_order(r) for r in rows]

    async def select_group_orders(
        self,
        user_id: int,
        group_id: str,
        *,
        conn: Any = None,
    ) -> list[FuturesOrderRow]:
        rows = await self.db.fetch(
            "SELECT * FROM futures_order WHERE user_id = $1 AND group_id = $2 ORDER BY id ASC",
            user_id,
            group_id,
            conn=conn,
        )
        return [_row_to_order(r) for r in rows]

    async def select_user_orders_page(
        self,
        user_id: int,
        status: str | None,
        symbol: str | None,
        page_num: int,
        page_size: int,
        *,
        conn: Any = None,
    ) -> tuple[list[FuturesOrderRow], int]:
        safe_page = max(1, page_num)
        safe_size = max(1, min(200, page_size))
        clauses = ["user_id = $1"]
        args: list[Any] = [user_id]
        if status:
            args.append(status)
            clauses.append(f"status = ${len(args)}")
        if symbol:
            args.append(symbol)
            clauses.append(f"symbol = ${len(args)}")
        where = " AND ".join(clauses)
        total = int(await self.db.fetchval(f"SELECT COUNT(*) FROM futures_order WHERE {where}", *args, conn=conn) or 0)
        offset = (safe_page - 1) * safe_size
        args.extend([safe_size, offset])
        rows = await self.db.fetch(
            f"SELECT * FROM futures_order WHERE {where} ORDER BY created_at DESC LIMIT ${len(args) - 1} OFFSET ${len(args)}",
            *args,
            conn=conn,
        )
        return [_row_to_order(r) for r in rows], total

    async def select_latest_filled_orders(self, limit: int = 20, *, conn: Any = None) -> list[FuturesOrderRow]:
        rows = await self.db.fetch(
            "SELECT * FROM futures_order WHERE status = 'FILLED' ORDER BY created_at DESC LIMIT $1",
            limit,
            conn=conn,
        )
        return [_row_to_order(r) for r in rows]

    async def cas_update_order_status(
        self,
        order_id: int,
        old_status: str,
        new_status: str,
        *,
        conn: Any = None,
    ) -> int:
        res = await self.db.execute(
            "UPDATE futures_order SET status = $1, updated_at = NOW() WHERE id = $2 AND status = $3",
            new_status,
            order_id,
            old_status,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def cas_cancel_order(
        self,
        order_id: int,
        old_status: str,
        reason: str,
        *,
        conn: Any = None,
    ) -> int:
        res = await self.db.execute(
            "UPDATE futures_order SET status = 'CANCELLED', cancel_reason = $1, updated_at = NOW() "
            "WHERE id = $2 AND status = $3",
            reason,
            order_id,
            old_status,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def cas_update_to_triggered(
        self,
        order_id: int,
        trigger_price: Decimal,
        *,
        conn: Any = None,
    ) -> int:
        res = await self.db.execute(
            "UPDATE futures_order SET status = 'TRIGGERED', filled_price = $1, updated_at = NOW() "
            "WHERE id = $2 AND status = 'PENDING'",
            trigger_price,
            order_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def cas_mark_processing(self, order_id: int, *, conn: Any = None) -> int:
        res = await self.db.execute(
            "UPDATE futures_order SET status = 'PROCESSING', updated_at = NOW() "
            "WHERE id = $1 AND status = 'TRIGGERED'",
            order_id,
            conn=conn,
        )
        return _parse_rowcount(res)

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
        res = await self.db.execute(
            """
            UPDATE futures_order SET
                status = 'FILLED',
                position_id = COALESCE($1, position_id),
                quantity = $2,
                filled_price = $3,
                filled_amount = $4,
                commission = $5,
                margin_amount = $6,
                realized_pnl = $7,
                updated_at = NOW()
            WHERE id = $8 AND status = 'PROCESSING'
            """,
            position_id,
            quantity,
            filled_price,
            filled_amount,
            commission,
            margin_amount,
            realized_pnl,
            order_id,
            conn=conn,
        )
        return _parse_rowcount(res)

    async def cancel_pending_close_orders(self, position_id: int, *, conn: Any = None) -> list[FuturesOrderRow]:
        rows = await self.db.fetch(
            "UPDATE futures_order SET status = 'CANCELLED', updated_at = NOW() "
            "WHERE position_id = $1 AND status = 'PENDING' AND order_side LIKE 'CLOSE%' "
            "RETURNING *",
            position_id,
            conn=conn,
        )
        return [_row_to_order(r) for r in rows]

    async def cancel_grouped_open_orders(
        self,
        user_id: int,
        symbol: str,
        order_side: str,
        *,
        conn: Any = None,
    ) -> list[FuturesOrderRow]:
        rows = await self.db.fetch(
            "UPDATE futures_order SET status = 'CANCELLED', cancel_reason = 'GROUP_CLOSED', updated_at = NOW() "
            "WHERE user_id = $1 AND symbol = $2 AND order_side = $3 "
            "AND group_id IS NOT NULL AND status IN ('PENDING', 'TRIGGERED') "
            "RETURNING *",
            user_id,
            symbol,
            order_side,
            conn=conn,
        )
        return [_row_to_order(r) for r in rows]

    async def update_pending_protection(
        self,
        user_id: int,
        order_id: int,
        stop_losses: list[SlTpItem] | None,
        take_profits: list[SlTpItem] | None,
        *,
        conn: Any = None,
    ) -> int:
        sets = ["updated_at = NOW()"]
        args: list[Any] = []
        if stop_losses is not None:
            args.append(_serialize_sltp_list(stop_losses))
            sets.append(f"stop_losses = ${len(args)}::jsonb")
        if take_profits is not None:
            args.append(_serialize_sltp_list(take_profits))
            sets.append(f"take_profits = ${len(args)}::jsonb")
        args.extend([order_id, user_id])
        sql = (
            f"UPDATE futures_order SET {', '.join(sets)} "
            f"WHERE id = ${len(args) - 1} AND user_id = ${len(args)} AND status = 'PENDING' "
            "AND order_type = 'LIMIT' AND order_side IN ('OPEN_LONG', 'OPEN_SHORT')"
        )
        res = await self.db.execute(sql, *args, conn=conn)
        return _parse_rowcount(res)

    # ==================== Aggregations & History ====================

    async def sum_realized_pnl_by_position_ids(
        self,
        position_ids: Sequence[int],
        *,
        conn: Any = None,
    ) -> dict[int, Decimal]:
        if not position_ids:
            return {}
        rows = await self.db.fetch(
            """
            SELECT position_id,
                   COALESCE(SUM(COALESCE(realized_pnl, 0) - COALESCE(commission, 0) - COALESCE(liquidation_fee, 0)), 0) AS amount
            FROM futures_order
            WHERE status IN ('FILLED', 'STOP_LOSS', 'TAKE_PROFIT', 'LIQUIDATED')
              AND position_id = ANY($1::bigint[])
            GROUP BY position_id
            """,
            list(position_ids),
            conn=conn,
        )
        return {int(r["position_id"]): Decimal(r["amount"]) for r in rows}

    async def sum_opened_quantity_by_position_ids(
        self,
        position_ids: Sequence[int],
        *,
        conn: Any = None,
    ) -> dict[int, Decimal]:
        if not position_ids:
            return {}
        rows = await self.db.fetch(
            """
            SELECT position_id, SUM(quantity) AS amount
            FROM futures_order
            WHERE order_side NOT LIKE 'CLOSE%'
              AND status = 'FILLED'
              AND position_id = ANY($1::bigint[])
            GROUP BY position_id
            """,
            list(position_ids),
            conn=conn,
        )
        return {int(r["position_id"]): Decimal(r["amount"]) for r in rows}

    async def last_close_status_by_position_ids(
        self,
        position_ids: Sequence[int],
        *,
        conn: Any = None,
    ) -> dict[int, str]:
        if not position_ids:
            return {}
        rows = await self.db.fetch(
            """
            SELECT DISTINCT ON (position_id) position_id, status
            FROM futures_order
            WHERE order_side LIKE 'CLOSE%'
              AND status IN ('FILLED', 'STOP_LOSS', 'TAKE_PROFIT', 'LIQUIDATED')
              AND position_id = ANY($1::bigint[])
            ORDER BY position_id, updated_at DESC, id DESC
            """,
            list(position_ids),
            conn=conn,
        )
        return {int(r["position_id"]): str(r["status"]) for r in rows}

    async def select_position_history_page(
        self,
        user_id: int,
        symbol: str | None,
        page_num: int,
        page_size: int,
        *,
        conn: Any = None,
    ) -> PageResult[PositionHistoryDTO]:
        safe_page = max(1, page_num)
        safe_size = max(1, min(100, page_size))
        symbol_filter = symbol if symbol else None

        total = int(
            await self.db.fetchval(
                """
                SELECT COUNT(*) FROM futures_position p
                WHERE p.user_id = $1 AND p.status IN ('CLOSED', 'LIQUIDATED')
                  AND ($2::varchar IS NULL OR p.symbol = $2::varchar)
                """,
                user_id,
                symbol_filter,
                conn=conn,
            )
            or 0
        )
        offset = (safe_page - 1) * safe_size
        rows = await self.db.fetch(
            """
            SELECT p.id, p.symbol, p.side, p.margin_mode, p.leverage, p.status, p.memo,
                   p.entry_price, p.funding_fee_total,
                   p.created_at AS opened_at,
                   p.updated_at AS closed_at,
                   COALESCE(o.closed_qty, 0)      AS closed_qty,
                   COALESCE(o.close_amount, 0)    AS close_amount,
                   COALESCE(o.commission, 0)      AS commission,
                   COALESCE(o.liquidation_fee, 0) AS liquidation_fee,
                   COALESCE(o.invested_margin, 0) AS invested_margin,
                   CASE WHEN COALESCE(o.closed_qty, 0) > 0
                        THEN ROUND(o.close_amount / o.closed_qty, 8) END AS close_avg_price,
                   COALESCE(o.net_pnl, 0) - p.funding_fee_total AS realized_pnl,
                   CASE WHEN COALESCE(o.invested_margin, 0) > 0
                        THEN ROUND((COALESCE(o.net_pnl, 0) - p.funding_fee_total)
                                   / o.invested_margin * 100, 2) END AS roi_pct
            FROM futures_position p
            LEFT JOIN (
                SELECT position_id,
                       SUM(CASE WHEN order_side LIKE 'CLOSE%' THEN quantity ELSE 0 END)                    AS closed_qty,
                       SUM(CASE WHEN order_side LIKE 'CLOSE%' THEN COALESCE(filled_amount, 0) ELSE 0 END)  AS close_amount,
                       SUM(CASE WHEN order_side LIKE 'CLOSE%' THEN 0 ELSE COALESCE(margin_amount, 0) END)  AS invested_margin,
                       SUM(COALESCE(commission, 0))                                                        AS commission,
                       SUM(COALESCE(liquidation_fee, 0))                                                   AS liquidation_fee,
                       SUM(COALESCE(realized_pnl, 0) - COALESCE(commission, 0) - COALESCE(liquidation_fee, 0)) AS net_pnl
                FROM futures_order
                WHERE user_id = $1
                  AND status IN ('FILLED', 'STOP_LOSS', 'TAKE_PROFIT', 'LIQUIDATED')
                GROUP BY position_id
            ) o ON o.position_id = p.id
            WHERE p.user_id = $1 AND p.status IN ('CLOSED', 'LIQUIDATED')
              AND ($2::varchar IS NULL OR p.symbol = $2::varchar)
            ORDER BY p.updated_at DESC, p.id DESC
            LIMIT $3 OFFSET $4
            """,
            user_id,
            symbol_filter,
            safe_size,
            offset,
            conn=conn,
        )

        items = [
            PositionHistoryDTO(
                id=int(r["id"]),
                symbol=str(r["symbol"]),
                side=str(r["side"]),
                margin_mode=str(r["margin_mode"] or "ISOLATED"),
                leverage=int(r["leverage"]),
                status=str(r["status"]),
                memo=r["memo"],
                entry_price=Decimal(r["entry_price"]),
                closed_qty=Decimal(r["closed_qty"]),
                close_amount=Decimal(r["close_amount"]),
                close_avg_price=Decimal(r["close_avg_price"]) if r["close_avg_price"] is not None else None,
                invested_margin=Decimal(r["invested_margin"]),
                commission=Decimal(r["commission"]),
                liquidation_fee=Decimal(r["liquidation_fee"]),
                funding_fee_total=Decimal(r["funding_fee_total"]),
                realized_pnl=Decimal(r["realized_pnl"]),
                roi_pct=Decimal(r["roi_pct"]) if r["roi_pct"] is not None else None,
                opened_at=r["opened_at"],
                closed_at=r["closed_at"],
                fills=[],
            )
            for r in rows
        ]

        if items:
            ids = [it.id for it in items]
            fill_rows = await self.db.fetch(
                """
                SELECT position_id, id AS order_id, order_side, order_type, status,
                       quantity, filled_price AS price, filled_amount AS amount,
                       commission, liquidation_fee, realized_pnl, updated_at AS filled_at
                FROM futures_order
                WHERE status IN ('FILLED', 'STOP_LOSS', 'TAKE_PROFIT', 'LIQUIDATED')
                  AND position_id = ANY($1::bigint[])
                ORDER BY updated_at, id
                """,
                ids,
                conn=conn,
            )
            by_pos: dict[int, list[PositionFillDTO]] = {}
            for fr in fill_rows:
                pid = int(fr["position_id"])
                by_pos.setdefault(pid, []).append(
                    PositionFillDTO(
                        position_id=pid,
                        order_id=int(fr["order_id"]),
                        order_side=str(fr["order_side"]),
                        order_type=str(fr["order_type"]),
                        status=str(fr["status"]),
                        quantity=Decimal(fr["quantity"]),
                        price=Decimal(fr["price"]) if fr["price"] is not None else Decimal("0"),
                        amount=Decimal(fr["amount"]) if fr["amount"] is not None else Decimal("0"),
                        commission=Decimal(fr["commission"]) if fr["commission"] is not None else Decimal("0"),
                        liquidation_fee=Decimal(fr["liquidation_fee"]) if fr["liquidation_fee"] is not None else None,
                        realized_pnl=Decimal(fr["realized_pnl"]) if fr["realized_pnl"] is not None else None,
                        filled_at=fr["filled_at"],
                    )
                )
            for it in items:
                it.fills = by_pos.get(it.id, [])

        return PageResult.of(items, total=total, current=safe_page, size=safe_size)

    # ==================== Force Orders & Ledger Cursor ====================

    async def select_force_orders_page(
        self,
        symbol: str | None,
        page_num: int,
        page_size: int,
        *,
        conn: Any = None,
    ) -> PageResult[ForceOrderDTO]:
        safe_page = max(1, page_num)
        safe_size = max(1, min(100, page_size))
        offset = (safe_page - 1) * safe_size
        if symbol:
            total = int(
                await self.db.fetchval("SELECT COUNT(*) FROM force_order WHERE symbol = $1", symbol, conn=conn) or 0
            )
            rows = await self.db.fetch(
                "SELECT * FROM force_order WHERE symbol = $1 ORDER BY trade_time DESC LIMIT $2 OFFSET $3",
                symbol,
                safe_size,
                offset,
                conn=conn,
            )
        else:
            total = int(await self.db.fetchval("SELECT COUNT(*) FROM force_order", conn=conn) or 0)
            rows = await self.db.fetch(
                "SELECT * FROM force_order ORDER BY trade_time DESC LIMIT $1 OFFSET $2",
                safe_size,
                offset,
                conn=conn,
            )
        records = [
            ForceOrderDTO(
                id=int(r["id"]),
                symbol=str(r["symbol"]),
                side=str(r["side"]),
                price=Decimal(r["price"]),
                avg_price=Decimal(r["avg_price"]),
                quantity=Decimal(r["quantity"]),
                amount=Decimal(r["amount"]),
                status=str(r["status"]),
                trade_time=r["trade_time"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
        return PageResult.of(records, total=total, current=safe_page, size=safe_size)

    async def select_latest_force_order(self, *, conn: Any = None) -> ForceOrderDTO | None:
        r = await self.db.fetchrow("SELECT * FROM force_order ORDER BY trade_time DESC LIMIT 1", conn=conn)
        if r is None:
            return None
        return ForceOrderDTO(
            id=int(r["id"]),
            symbol=str(r["symbol"]),
            side=str(r["side"]),
            price=Decimal(r["price"]),
            avg_price=Decimal(r["avg_price"]),
            quantity=Decimal(r["quantity"]),
            amount=Decimal(r["amount"]),
            status=str(r["status"]),
            trade_time=r["trade_time"],
            created_at=r["created_at"],
        )

    async def select_ledger_cursor(
        self,
        user_id: int,
        before_id: int | None,
        limit: int,
        *,
        conn: Any = None,
    ) -> list[UserLedgerDTO]:
        safe_limit = max(1, min(100, limit))
        if before_id is not None:
            rows = await self.db.fetch(
                "SELECT * FROM user_ledger WHERE user_id = $1 AND id < $2 ORDER BY id DESC LIMIT $3",
                user_id,
                before_id,
                safe_limit,
                conn=conn,
            )
        else:
            rows = await self.db.fetch(
                "SELECT * FROM user_ledger WHERE user_id = $1 ORDER BY id DESC LIMIT $2",
                user_id,
                safe_limit,
                conn=conn,
            )
        return [
            UserLedgerDTO(
                id=int(r["id"]),
                user_id=int(r["user_id"]),
                wallet=LedgerWallet(str(r["wallet"])),
                biz_type=LedgerBizType(str(r["biz_type"])),
                delta=Decimal(r["delta"]),
                balance_after=Decimal(r["balance_after"]),
                fee=Decimal(r["fee"]) if r["fee"] is not None else None,
                ref_type=r["ref_type"],
                ref_id=int(r["ref_id"]) if r["ref_id"] is not None else None,
                symbol=r["symbol"],
                remark=r["remark"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
