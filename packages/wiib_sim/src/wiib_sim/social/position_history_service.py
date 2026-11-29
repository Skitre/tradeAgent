"""Paginated closed/liquidated futures position history service."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.market.symbols import to_decimal
from wiib_common.schemas import PageResult, PositionFillDTO, PositionHistoryDTO

_ZERO = Decimal("0")


def _nz(val: Any) -> Decimal:
    return to_decimal(val) if val is not None else _ZERO


class PositionHistoryService:
    """Port of PositionHistoryService.java for `/api/futures/position-history` and `/internal/futures/{userId}/position-history`."""

    MAX_PAGE_SIZE = 100

    def __init__(self, db: Database) -> None:
        self.db = db

    async def page(
        self,
        user_id: int,
        symbol: str | None = None,
        page_num: int = 1,
        page_size: int = 20,
    ) -> PageResult[PositionHistoryDTO]:
        safe_num = max(int(page_num), 1)
        safe_size = max(1, min(int(page_size), self.MAX_PAGE_SIZE))
        offset = (safe_num - 1) * safe_size
        clean_sym = symbol.strip().upper() if symbol and symbol.strip() else None

        total = int(
            await self.db.fetchval(
                """
                SELECT COUNT(*) FROM futures_position p
                WHERE p.user_id = $1 AND p.status IN ('CLOSED', 'LIQUIDATED')
                  AND ($2::varchar IS NULL OR p.symbol = $2::varchar)
                """,
                user_id,
                clean_sym,
            )
            or 0
        )
        if total == 0:
            return PageResult.of([], 0, safe_num, safe_size)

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
                       SUM(CASE WHEN order_side LIKE 'CLOSE%' THEN quantity ELSE 0 END) AS closed_qty,
                       SUM(CASE WHEN order_side LIKE 'CLOSE%' THEN COALESCE(filled_amount, 0) ELSE 0 END) AS close_amount,
                       SUM(CASE WHEN order_side LIKE 'CLOSE%' THEN 0 ELSE COALESCE(margin_amount, 0) END) AS invested_margin,
                       SUM(COALESCE(commission, 0)) AS commission,
                       SUM(COALESCE(liquidation_fee, 0)) AS liquidation_fee,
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
            clean_sym,
            safe_size,
            offset,
        )

        pos_ids = [int(r["id"]) for r in rows]
        fills_by_pos: dict[int, list[PositionFillDTO]] = defaultdict(list)
        if pos_ids:
            fill_rows = await self.db.fetch(
                """
                SELECT position_id, id AS order_id, order_side, order_type, status,
                       quantity, filled_price AS price, filled_amount AS amount,
                       commission, liquidation_fee, realized_pnl, updated_at AS filled_at
                FROM futures_order
                WHERE status IN ('FILLED', 'STOP_LOSS', 'TAKE_PROFIT', 'LIQUIDATED')
                  AND position_id = ANY($1::bigint[])
                ORDER BY updated_at ASC, id ASC
                """,
                pos_ids,
            )
            for f in fill_rows:
                pid = int(f["position_id"])
                fills_by_pos[pid].append(
                    PositionFillDTO(
                        position_id=pid,
                        order_id=int(f["order_id"]),
                        order_side=str(f["order_side"]),
                        order_type=str(f["order_type"]),
                        status=str(f["status"]),
                        quantity=_nz(f["quantity"]),
                        price=_nz(f["price"]),
                        amount=_nz(f["amount"]),
                        commission=_nz(f["commission"]),
                        liquidation_fee=_nz(f["liquidation_fee"]) if f.get("liquidation_fee") is not None else None,
                        realized_pnl=_nz(f["realized_pnl"]) if f.get("realized_pnl") is not None else None,
                        filled_at=f.get("filled_at"),
                    )
                )

        records = [
            PositionHistoryDTO(
                id=int(r["id"]),
                symbol=str(r["symbol"]),
                side=str(r["side"]),
                margin_mode=str(r.get("margin_mode") or "ISOLATED"),
                leverage=int(r["leverage"]),
                status=str(r["status"]),
                memo=r.get("memo"),
                entry_price=_nz(r["entry_price"]),
                closed_qty=_nz(r["closed_qty"]),
                close_amount=_nz(r["close_amount"]),
                close_avg_price=_nz(r["close_avg_price"]) if r.get("close_avg_price") is not None else None,
                invested_margin=_nz(r["invested_margin"]),
                commission=_nz(r["commission"]),
                liquidation_fee=_nz(r["liquidation_fee"]),
                funding_fee_total=_nz(r["funding_fee_total"]),
                realized_pnl=_nz(r["realized_pnl"]),
                roi_pct=_nz(r["roi_pct"]) if r.get("roi_pct") is not None else None,
                opened_at=r.get("opened_at"),
                closed_at=r.get("closed_at"),
                fills=fills_by_pos.get(int(r["id"]), []),
            )
            for r in rows
        ]
        return PageResult.of(records, total, safe_num, safe_size)
