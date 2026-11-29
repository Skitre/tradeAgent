"""Trade notifications service (isolated/cross liquidation, stop-loss, take-profit alerts)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.market.symbols import to_decimal
from wiib_common.schemas import NotificationDTO

logger = logging.getLogger(__name__)
PushUnreadCallback = Callable[[int], Awaitable[None]]


def _opt_dec(val: Any) -> Decimal | None:
    return to_decimal(val) if val is not None else None


def _row_to_dto(row: Mapping[str, Any]) -> NotificationDTO:
    return NotificationDTO(
        id=int(row["id"]),
        type=int(row["type"]),
        symbol=row.get("symbol"),
        side=row.get("side"),
        quantity=_opt_dec(row.get("quantity")),
        price=_opt_dec(row.get("price")),
        pnl=_opt_dec(row.get("pnl")),
        is_read=bool(row.get("is_read")),
        created_at=row.get("created_at"),
    )


class NotificationService:
    """Trade alert persistence and unread badge push for `/api/notifications/**` (types 3-6)."""

    TYPE_ISOLATED_LIQ = 3
    TYPE_STOP_LOSS = 4
    TYPE_TAKE_PROFIT = 5
    TYPE_CROSS_LIQ = 6

    def __init__(
        self,
        db: Database,
        *,
        push_unread: PushUnreadCallback | None = None,
    ) -> None:
        self.db = db
        self.push_unread = push_unread

    async def recent(self, user_id: int) -> list[NotificationDTO]:
        """Latest 50 trade notifications for `user_id`."""
        rows = await self.db.fetch(
            """
            SELECT id, type, symbol, side, quantity, price, pnl, is_read, created_at
            FROM notification
            WHERE user_id = $1
            ORDER BY created_at DESC
            LIMIT 50
            """,
            user_id,
        )
        return [_row_to_dto(r) for r in rows]

    async def count_unread(self, user_id: int) -> int:
        val = await self.db.fetchval(
            "SELECT COUNT(*) FROM notification WHERE user_id = $1 AND is_read = FALSE",
            user_id,
        )
        return int(val or 0)

    async def mark_all_read(self, user_id: int) -> None:
        await self.db.execute(
            "UPDATE notification SET is_read = TRUE WHERE user_id = $1 AND is_read = FALSE",
            user_id,
        )

    async def create_trade_notification(
        self,
        *,
        user_id: int,
        notif_type: int,
        symbol: str | None = None,
        side: str | None = None,
        quantity: Decimal | None = None,
        price: Decimal | None = None,
        pnl: Decimal | None = None,
        conn: Any | None = None,
    ) -> int:
        """Insert a trade alert (types 3-6). Call push_unread_now(user_id) after commit."""
        row = await self.db.fetchrow(
            """
            INSERT INTO notification (user_id, type, symbol, side, quantity, price, pnl, is_read)
            VALUES ($1, $2, $3, $4, $5, $6, $7, FALSE)
            RETURNING id
            """,
            user_id,
            notif_type,
            symbol,
            side,
            quantity,
            price,
            pnl,
            conn=conn,
        )
        assert row is not None
        return int(row["id"])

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
        """Protocol-compatible trade alert insert inside an existing DB transaction."""
        await self.create_trade_notification(
            user_id=user_id,
            notif_type=notif_type,
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            pnl=pnl,
            conn=conn,
        )

    async def push_unread_now(self, user_id: int) -> None:
        if self.push_unread is not None:
            try:
                await self.push_unread(user_id)
            except Exception as exc:
                logger.warning("Failed to push unread badge userId=%s err=%s", user_id, exc)

    push_unread_after_commit = push_unread_now
