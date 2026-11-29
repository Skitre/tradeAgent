"""Unified Crypto Spot + bStock position service (crypto_position table)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import CRYPTO_SPOT_SYMBOLS, round2, to_decimal
from wiib_common.redis_client import CacheService
from wiib_common.schemas import CryptoPositionDTO

logger = logging.getLogger(__name__)
_ZERO = Decimal("0")


def _row_to_dto(row: Mapping[str, Any]) -> CryptoPositionDTO:
    return CryptoPositionDTO(
        id=int(row["id"]),
        user_id=int(row["user_id"]) if row.get("user_id") is not None else None,
        symbol=str(row["symbol"]),
        quantity=to_decimal(row["quantity"]) if row.get("quantity") is not None else _ZERO,
        frozen_quantity=to_decimal(row["frozen_quantity"]) if row.get("frozen_quantity") is not None else _ZERO,
        avg_cost=to_decimal(row["avg_cost"]) if row.get("avg_cost") is not None else _ZERO,
        created_at=row.get("created_at"),
        updated_at=row.get("updated_at"),
    )


def _affected_rows(status: str) -> int:
    try:
        return int(status.split()[-1])
    except Exception:
        return 0


class CryptoPositionService:
    """Port of CryptoPositionServiceImpl.java for unified crypto spot + bStock holdings."""

    def __init__(
        self,
        db: Database,
        cache_service: CacheService,
        *,
        configured_symbols: Sequence[str] = CRYPTO_SPOT_SYMBOLS,
    ) -> None:
        self.db = db
        self.cache = cache_service
        self.configured_symbols = tuple(configured_symbols)

    async def find_by_user_and_symbol(
        self,
        user_id: int,
        symbol: str,
        *,
        conn: Any | None = None,
    ) -> CryptoPositionDTO | None:
        row = await self.db.fetchrow(
            "SELECT * FROM crypto_position WHERE user_id = $1 AND symbol = $2",
            user_id,
            symbol.upper(),
            conn=conn,
        )
        return _row_to_dto(row) if row is not None else None

    async def get_user_positions(
        self,
        user_id: int,
        *,
        conn: Any | None = None,
    ) -> list[CryptoPositionDTO]:
        rows = await self.db.fetch(
            "SELECT * FROM crypto_position WHERE user_id = $1 AND (quantity > 0 OR frozen_quantity > 0)",
            user_id,
            conn=conn,
        )
        return [_row_to_dto(r) for r in rows]

    async def list_all_positions(self, *, conn: Any | None = None) -> list[CryptoPositionDTO]:
        rows = await self.db.fetch(
            "SELECT * FROM crypto_position WHERE quantity > 0 OR frozen_quantity > 0",
            conn=conn,
        )
        return [_row_to_dto(r) for r in rows]

    async def add_position(
        self,
        user_id: int,
        symbol: str,
        quantity: Decimal,
        price: Decimal,
        *,
        conn: Any | None = None,
    ) -> None:
        sym = symbol.upper()
        qty = to_decimal(quantity)
        px = to_decimal(price)
        await self.db.execute(
            """
            INSERT INTO crypto_position (user_id, symbol, quantity, frozen_quantity, avg_cost, created_at, updated_at)
            VALUES ($1, $2, $3, 0, $4, NOW(), NOW())
            ON CONFLICT (user_id, symbol) DO UPDATE SET
                avg_cost = (crypto_position.avg_cost * (crypto_position.quantity + crypto_position.frozen_quantity)
                            + $4 * $3)
                           / (crypto_position.quantity + crypto_position.frozen_quantity + $3),
                quantity = crypto_position.quantity + $3,
                updated_at = NOW()
            """,
            user_id,
            sym,
            qty,
            px,
            conn=conn,
        )

    async def reduce_position(
        self,
        user_id: int,
        symbol: str,
        quantity: Decimal,
        *,
        conn: Any | None = None,
    ) -> None:
        sym = symbol.upper()
        qty = to_decimal(quantity)
        status = await self.db.execute(
            """
            UPDATE crypto_position
            SET quantity = quantity - $3, updated_at = NOW()
            WHERE user_id = $1 AND symbol = $2 AND quantity >= $3
            """,
            user_id,
            sym,
            qty,
            conn=conn,
        )
        if _affected_rows(status) == 0:
            raise BizException(ErrorCode.POSITION_NOT_ENOUGH)
        await self._delete_empty(user_id, sym, conn=conn)

    async def freeze_position(
        self,
        user_id: int,
        symbol: str,
        quantity: Decimal,
        *,
        conn: Any | None = None,
    ) -> None:
        sym = symbol.upper()
        qty = to_decimal(quantity)
        status = await self.db.execute(
            """
            UPDATE crypto_position
            SET quantity = quantity - $3,
                frozen_quantity = frozen_quantity + $3,
                updated_at = NOW()
            WHERE user_id = $1 AND symbol = $2 AND quantity >= $3
            """,
            user_id,
            sym,
            qty,
            conn=conn,
        )
        if _affected_rows(status) == 0:
            raise BizException(ErrorCode.POSITION_NOT_ENOUGH)

    async def unfreeze_position(
        self,
        user_id: int,
        symbol: str,
        quantity: Decimal,
        *,
        conn: Any | None = None,
    ) -> None:
        sym = symbol.upper()
        qty = to_decimal(quantity)
        status = await self.db.execute(
            """
            UPDATE crypto_position
            SET quantity = quantity + $3,
                frozen_quantity = frozen_quantity - $3,
                updated_at = NOW()
            WHERE user_id = $1 AND symbol = $2 AND frozen_quantity >= $3
            """,
            user_id,
            sym,
            qty,
            conn=conn,
        )
        if _affected_rows(status) == 0:
            logger.warning("Failed to unfreeze crypto position userId=%s symbol=%s qty=%s", user_id, sym, qty)

    async def deduct_frozen_position(
        self,
        user_id: int,
        symbol: str,
        quantity: Decimal,
        *,
        conn: Any | None = None,
    ) -> None:
        sym = symbol.upper()
        qty = to_decimal(quantity)
        status = await self.db.execute(
            """
            UPDATE crypto_position
            SET frozen_quantity = frozen_quantity - $3, updated_at = NOW()
            WHERE user_id = $1 AND symbol = $2 AND frozen_quantity >= $3
            """,
            user_id,
            sym,
            qty,
            conn=conn,
        )
        if _affected_rows(status) == 0:
            raise BizException(ErrorCode.FROZEN_POSITION_NOT_ENOUGH)
        await self._delete_empty(user_id, sym, conn=conn)

    async def _delete_empty(self, user_id: int, symbol: str, *, conn: Any | None = None) -> None:
        await self.db.execute(
            "DELETE FROM crypto_position WHERE user_id = $1 AND symbol = $2 AND quantity = 0 AND frozen_quantity = 0",
            user_id,
            symbol,
            conn=conn,
        )

    async def calculate_crypto_market_value(
        self,
        user_id: int,
        *,
        conn: Any | None = None,
    ) -> Decimal:
        positions = await self.get_user_positions(user_id, conn=conn)
        if not positions:
            return _ZERO
        price_map = await self.fetch_crypto_price_map(conn=conn)
        total = _ZERO
        for cp in positions:
            price = price_map.get(cp.symbol)
            if price is not None:
                total += price * cp.total_quantity
        return round2(total)

    async def fetch_crypto_price_map(self, *, conn: Any | None = None) -> dict[str, Decimal]:
        """Configured spot symbols UNION distinct held symbols in crypto_position (covers bStock)."""
        symbols: list[str] = list(dict.fromkeys(self.configured_symbols))
        rows = await self.db.fetch(
            "SELECT DISTINCT symbol FROM crypto_position WHERE quantity > 0 OR frozen_quantity > 0",
            conn=conn,
        )
        seen = set(symbols)
        for r in rows:
            sym = str(r["symbol"])
            if sym not in seen:
                symbols.append(sym)
                seen.add(sym)
        if not symbols:
            return {}
        return await self.cache.get_crypto_prices(symbols)
