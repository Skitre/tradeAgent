"""Unified all-account trades feed (spot+futures FILLED orders across manual user, AI Traders, and quant strategies)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.market.symbols import to_decimal
from wiib_common.schemas import CamelModel, PageResult

_UNION_ALL_SQL = """
SELECT 'SPOT' AS kind, o.id AS trade_id, o.user_id, u.username,
       t_ai.id AS trader_id, t_ai.name AS trader_name,
       o.symbol, o.order_side, o.quantity, o.filled_price, o.filled_amount, o.created_at
FROM crypto_order o
JOIN "user" u ON u.id = o.user_id
LEFT JOIN ai_trader t_ai ON t_ai.sim_user_id = u.id
WHERE o.status = 'FILLED'
UNION ALL
SELECT 'FUTURES' AS kind, o.id AS trade_id, o.user_id, u.username,
       t_ai.id AS trader_id, t_ai.name AS trader_name,
       o.symbol, o.order_side, o.quantity, o.filled_price, o.filled_amount, o.created_at
FROM futures_order o
JOIN "user" u ON u.id = o.user_id
LEFT JOIN ai_trader t_ai ON t_ai.sim_user_id = u.id
WHERE o.status = 'FILLED'
"""

_AI_TRADER_USERNAME_RE = re.compile(r"^ai_trader_t(\d+)_r(\d+)$")

ACTOR_USER = "USER"
ACTOR_AI_TRADER = "AI_TRADER"
ACTOR_STRATEGY = "STRATEGY"


def classify_actor(
    username: str | None,
    trader_id: Any = None,
    trader_name: str | None = None,
) -> tuple[str, str, int | None]:
    """Resolve an order owner into `(actor_type, actor_name, trader_id)`."""
    uname = str(username or "")
    match = _AI_TRADER_USERNAME_RE.match(uname)
    if trader_id is not None or match is not None:
        resolved_tid = int(trader_id) if trader_id is not None else int(match.group(1))  # type: ignore[union-attr]
        name = str(trader_name).strip() if trader_name and str(trader_name).strip() else f"AI #{resolved_tid}"
        return ACTOR_AI_TRADER, name, resolved_tid
    if uname.startswith("quant-"):
        strat_name = uname.removeprefix("quant-") or uname
        return ACTOR_STRATEGY, strat_name, None
    return ACTOR_USER, uname, None


class PublicTradeDTO(CamelModel):
    """Unified all-account trade row with resolved actor identity."""

    kind: str
    trade_id: int
    actor_type: str
    actor_name: str
    trader_id: int | None = None
    symbol: str
    order_side: str
    quantity: Decimal
    filled_price: Decimal | None = None
    filled_amount: Decimal | None = None
    created_at: datetime | None = None


class PublicTradeService:
    """Unified all-account trade query service across manual user, AI Traders, and quant strategies."""

    MAX_PAGE_SIZE = 100
    QUANT_USERNAME_PREFIX = "quant-"

    def __init__(self, db: Database) -> None:
        self.db = db

    @classmethod
    def normalize_kind(cls, kind: str | None) -> str | None:
        if kind is None:
            return None
        upper = kind.strip().upper()
        return upper if upper in ("SPOT", "FUTURES") else None

    @classmethod
    def normalize_actor_type(cls, actor_type: str | None) -> str | None:
        if actor_type is None:
            return None
        upper = actor_type.strip().upper()
        return upper if upper in (ACTOR_USER, ACTOR_AI_TRADER, ACTOR_STRATEGY) else None

    async def page_all(
        self,
        *,
        symbol: str | None = None,
        kind: str | None = None,
        actor_type: str | None = None,
        page_num: int = 1,
        page_size: int = 20,
    ) -> PageResult[PublicTradeDTO]:
        safe_num = max(int(page_num), 1)
        safe_size = max(1, min(int(page_size), self.MAX_PAGE_SIZE))
        offset = (safe_num - 1) * safe_size

        clean_symbol = symbol.strip().upper() if symbol and symbol.strip() else None
        clean_kind = self.normalize_kind(kind)
        clean_actor = self.normalize_actor_type(actor_type)

        clauses: list[str] = []
        params: list[Any] = []
        idx = 1
        if clean_symbol is not None:
            clauses.append(f"t.symbol = ${idx}")
            params.append(clean_symbol)
            idx += 1
        if clean_kind is not None:
            clauses.append(f"t.kind = ${idx}")
            params.append(clean_kind)
            idx += 1
        if clean_actor == ACTOR_STRATEGY:
            clauses.append("t.username LIKE 'quant-%'")
        elif clean_actor == ACTOR_AI_TRADER:
            clauses.append("(t.trader_id IS NOT NULL OR t.username LIKE 'ai_trader_t%')")
        elif clean_actor == ACTOR_USER:
            clauses.append("(t.trader_id IS NULL AND t.username NOT LIKE 'quant-%' AND t.username NOT LIKE 'ai_trader_t%')")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        total = int(
            await self.db.fetchval(f"SELECT COUNT(*) FROM ({_UNION_ALL_SQL}) t {where_sql}", *params) or 0
        )
        rows = await self.db.fetch(
            f"""
            SELECT * FROM ({_UNION_ALL_SQL}) t
            {where_sql}
            ORDER BY t.created_at DESC, t.kind ASC, t.trade_id DESC
            LIMIT ${idx} OFFSET ${idx + 1}
            """,
            *params,
            safe_size,
            offset,
        )
        return PageResult.of([self._to_dto(r) for r in rows], total, safe_num, safe_size)

    async def page_by_user(
        self,
        user_id: int,
        *,
        page_num: int = 1,
        page_size: int = 20,
    ) -> PageResult[PublicTradeDTO]:
        safe_num = max(int(page_num), 1)
        safe_size = max(1, min(int(page_size), self.MAX_PAGE_SIZE))
        offset = (safe_num - 1) * safe_size

        total = await self.count_by_user(user_id)
        rows = await self.db.fetch(
            f"""
            SELECT * FROM ({_UNION_ALL_SQL}) t
            WHERE t.user_id = $1
            ORDER BY t.created_at DESC, t.kind ASC, t.trade_id DESC
            LIMIT $2 OFFSET $3
            """,
            user_id,
            safe_size,
            offset,
        )
        return PageResult.of([self._to_dto(r) for r in rows], total, safe_num, safe_size)

    async def count_by_user(self, user_id: int) -> int:
        val = await self.db.fetchval(
            """
            SELECT (SELECT COUNT(*) FROM crypto_order WHERE user_id = $1 AND status = 'FILLED')
                 + (SELECT COUNT(*) FROM futures_order WHERE user_id = $1 AND status = 'FILLED')
            """,
            user_id,
        )
        return int(val or 0)

    async def select_traded_user_ids(self) -> set[int]:
        rows = await self.db.fetch(
            """
            SELECT user_id FROM crypto_order WHERE status = 'FILLED'
            UNION
            SELECT user_id FROM futures_order WHERE status = 'FILLED'
            """
        )
        return {int(r["user_id"]) for r in rows}

    def _to_dto(self, row: Mapping[str, Any]) -> PublicTradeDTO:
        actor_type, actor_name, trader_id = classify_actor(
            row.get("username"),
            row.get("trader_id"),
            row.get("trader_name"),
        )
        return PublicTradeDTO(
            kind=str(row["kind"]),
            trade_id=int(row["trade_id"]),
            actor_type=actor_type,
            actor_name=actor_name,
            trader_id=trader_id,
            symbol=str(row["symbol"]),
            order_side=str(row["order_side"]),
            quantity=to_decimal(row["quantity"]),
            filled_price=to_decimal(row["filled_price"]) if row.get("filled_price") is not None else None,
            filled_amount=to_decimal(row["filled_amount"]) if row.get("filled_amount") is not None else None,
            created_at=row.get("created_at"),
        )
