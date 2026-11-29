"""Behavior data aggregation service for `/internal/behavior/{userId}/*`.

Exact parity with `BehaviorDataController.java`, returning raw JSON strings
(or literal `"用户不存在"` on `/user-profile` when the user does not exist).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.market.symbols import BSTOCK_SET, COMMODITY_SET, TRADFI_SET
from wiib_sim.futures.protocols import BehaviorDepsProtocol

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_FIVE = Decimal("5")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj) if obj.is_finite() else None
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _dumps(payload: Any) -> str:
    return json.dumps(payload, default=_json_default, ensure_ascii=False, separators=(",", ":"))


def classify_leverage_usage(avg_leverage: Decimal | None) -> str:
    """Exact parity with `BehaviorDataController.classifyLeverageUsage`."""
    if avg_leverage is None or avg_leverage <= _ONE:
        return "NONE"
    if avg_leverage <= _TWO:
        return "LOW"
    if avg_leverage <= _FIVE:
        return "MEDIUM"
    return "HIGH"


def futures_category(
    symbol: str,
    *,
    commodity_symbols: frozenset[str] = COMMODITY_SET,
    tradfi_symbols: frozenset[str] = TRADFI_SET,
) -> str:
    if symbol in commodity_symbols:
        return "commodity"
    if symbol in tradfi_symbols:
        return "tradfi"
    return "crypto"


class BehaviorDataService:
    """Computes the 7 user behavior analytics datasets consumed by `wiib-agent`'s BehaviorAnalysisWorkflow."""

    def __init__(
        self,
        db: Database | None = None,
        *,
        deps: BehaviorDepsProtocol | None = None,
        commodity_symbols: frozenset[str] = COMMODITY_SET,
        tradfi_symbols: frozenset[str] = TRADFI_SET,
        today_fn: Callable[[], date] | None = None,
    ) -> None:
        self.db = db
        self.deps = deps
        self.commodity_symbols = commodity_symbols
        self.tradfi_symbols = tradfi_symbols
        self._today = today_fn or date.today

    def _require_db(self) -> Database:
        if self.db is None:
            raise RuntimeError("BehaviorDataService requires a Database instance")
        return self.db

    async def get_user_profile(self, user_id: int) -> str:
        db = self._require_db()
        row = await db.fetchrow(
            'SELECT balance, frozen_balance, bankrupt_count, is_bankrupt, bankrupt_at, created_at '
            'FROM "user" WHERE id = $1',
            user_id,
        )
        if row is None:
            return "用户不存在"
        return _dumps(
            {
                "balance": Decimal(row["balance"]),
                "frozenBalance": Decimal(row["frozen_balance"]) if row["frozen_balance"] is not None else _ZERO,
                "bankruptCount": int(row["bankrupt_count"] or 0),
                "isBankrupt": bool(row["is_bankrupt"]),
                "bankruptAt": row["bankrupt_at"],
                "createdAt": row["created_at"],
            }
        )

    async def get_portfolio_summary(self, user_id: int) -> str:
        if self.deps is not None:
            dto = await self.deps.get_user_portfolio(user_id)
            return _dumps(
                {
                    "totalAssets": dto.total_assets,
                    "balance": dto.balance,
                    "frozenBalance": dto.frozen_balance,
                    "positionMarketValue": dto.position_market_value,
                    "marginLoanPrincipal": dto.margin_loan_principal,
                    "marginInterestAccrued": dto.margin_interest_accrued,
                    "profit": dto.profit,
                    "profitPct": dto.profit_pct,
                }
            )
        db = self._require_db()
        row = await db.fetchrow(
            'SELECT balance, frozen_balance, margin_loan_principal, margin_interest_accrued '
            'FROM "user" WHERE id = $1',
            user_id,
        )
        bal = Decimal(row["balance"]) if row else _ZERO
        frozen = Decimal(row["frozen_balance"]) if row and row["frozen_balance"] is not None else _ZERO
        loan = Decimal(row["margin_loan_principal"]) if row and row["margin_loan_principal"] is not None else _ZERO
        interest = Decimal(row["margin_interest_accrued"]) if row and row["margin_interest_accrued"] is not None else _ZERO
        total = bal + frozen - loan - interest
        return _dumps(
            {
                "totalAssets": total,
                "balance": bal,
                "frozenBalance": frozen,
                "positionMarketValue": _ZERO,
                "marginLoanPrincipal": loan,
                "marginInterestAccrued": interest,
                "profit": _ZERO,
                "profitPct": _ZERO,
            }
        )

    async def get_asset_snapshots(self, user_id: int) -> str:
        db = self._require_db()
        start_date = self._today() - timedelta(days=30)
        rows = await db.fetch(
            "SELECT id, user_id, snapshot_date, total_assets, profit, profit_pct, "
            "bstock_profit, crypto_profit, commodity_profit, prediction_profit, created_at "
            "FROM user_asset_snapshot WHERE user_id = $1 AND snapshot_date >= $2 ORDER BY snapshot_date ASC",
            user_id,
            start_date,
        )
        out = [
            {
                "id": int(r["id"]),
                "userId": int(r["user_id"]),
                "snapshotDate": r["snapshot_date"],
                "totalAssets": Decimal(r["total_assets"]),
                "profit": Decimal(r["profit"]),
                "profitPct": Decimal(r["profit_pct"]),
                "bstockProfit": Decimal(r["bstock_profit"]),
                "cryptoProfit": Decimal(r["crypto_profit"]),
                "commodityProfit": Decimal(r["commodity_profit"]),
                "predictionProfit": Decimal(r["prediction_profit"]),
                "createdAt": r["created_at"],
            }
            for r in rows
        ]
        return _dumps(out)

    async def get_crypto_stats(self, user_id: int) -> str:
        db = self._require_db()
        if self.deps is not None:
            positions = await self.deps.get_crypto_positions(user_id)
            pos_count = 0
            for p in positions:
                if not await self.deps.is_bstock_symbol(p.symbol):
                    pos_count += 1
        else:
            pos_count = int(
                await db.fetchval(
                    "SELECT COUNT(*) FROM crypto_position WHERE user_id = $1 "
                    "AND (quantity > 0 OR frozen_quantity > 0) "
                    "AND symbol NOT IN (SELECT symbol FROM bstock)",
                    user_id,
                )
                or 0
            )

        total_buy = Decimal(
            await db.fetchval(
                "SELECT COALESCE(SUM(filled_amount + COALESCE(commission, 0)), 0) FROM crypto_order "
                "WHERE user_id = $1 AND order_side = 'BUY' AND status = 'FILLED' "
                "AND symbol NOT IN (SELECT symbol FROM bstock)",
                user_id,
            )
            or _ZERO
        )
        total_sell = Decimal(
            await db.fetchval(
                "SELECT COALESCE(SUM(filled_amount - COALESCE(commission, 0)), 0) FROM crypto_order "
                "WHERE user_id = $1 AND order_side = 'SELL' AND status = 'FILLED' "
                "AND symbol NOT IN (SELECT symbol FROM bstock)",
                user_id,
            )
            or _ZERO
        )
        avg_lev = Decimal(
            await db.fetchval(
                "SELECT COALESCE(AVG(leverage), 0) FROM crypto_order "
                "WHERE user_id = $1 AND status = 'FILLED' AND leverage IS NOT NULL "
                "AND symbol NOT IN (SELECT symbol FROM bstock)",
                user_id,
            )
            or _ZERO
        )
        return _dumps(
            {
                "totalBuyAmount": total_buy,
                "totalSellAmount": total_sell,
                "positionCount": pos_count,
                "avgLeverage": avg_lev,
                "leverageUsage": classify_leverage_usage(avg_lev),
            }
        )

    async def get_bstock_stats(self, user_id: int) -> str:
        db = self._require_db()
        if self.deps is not None:
            positions = await self.deps.get_crypto_positions(user_id)
            pos_count = 0
            for p in positions:
                if await self.deps.is_bstock_symbol(p.symbol):
                    pos_count += 1
        else:
            pos_count = int(
                await db.fetchval(
                    "SELECT COUNT(*) FROM crypto_position WHERE user_id = $1 "
                    "AND (quantity > 0 OR frozen_quantity > 0) "
                    "AND symbol IN (SELECT symbol FROM bstock)",
                    user_id,
                )
                or 0
            )
        total_buy = Decimal(
            await db.fetchval(
                "SELECT COALESCE(SUM(filled_amount + COALESCE(commission, 0)), 0) FROM crypto_order "
                "WHERE user_id = $1 AND order_side = 'BUY' AND status = 'FILLED' "
                "AND symbol IN (SELECT symbol FROM bstock)",
                user_id,
            )
            or _ZERO
        )
        total_sell = Decimal(
            await db.fetchval(
                "SELECT COALESCE(SUM(filled_amount - COALESCE(commission, 0)), 0) FROM crypto_order "
                "WHERE user_id = $1 AND order_side = 'SELL' AND status = 'FILLED' "
                "AND symbol IN (SELECT symbol FROM bstock)",
                user_id,
            )
            or _ZERO
        )
        return _dumps(
            {
                "positionCount": pos_count,
                "totalBuyAmount": total_buy,
                "totalSellAmount": total_sell,
            }
        )

    async def get_futures_stats(self, user_id: int) -> str:
        db = self._require_db()
        realized_pnl = Decimal(
            await db.fetchval(
                "SELECT COALESCE(SUM(COALESCE(realized_pnl, 0) - COALESCE(commission, 0) "
                "- COALESCE(liquidation_fee, 0)), 0) FROM futures_order "
                "WHERE user_id = $1 AND status IN ('FILLED', 'STOP_LOSS', 'TAKE_PROFIT', 'LIQUIDATED')",
                user_id,
            )
            or _ZERO
        )
        order_count = int(
            await db.fetchval(
                "SELECT COUNT(*) FROM futures_order WHERE user_id = $1 AND status = 'FILLED'",
                user_id,
            )
            or 0
        )
        direction = str(
            await db.fetchval(
                """
                SELECT CASE
                         WHEN long_count > short_count THEN 'LONG'
                         WHEN short_count > long_count THEN 'SHORT'
                         ELSE 'BOTH'
                       END
                FROM (
                    SELECT
                        COALESCE(SUM(CASE WHEN order_side IN ('OPEN_LONG', 'INCREASE_LONG') THEN 1 ELSE 0 END), 0) AS long_count,
                        COALESCE(SUM(CASE WHEN order_side IN ('OPEN_SHORT', 'INCREASE_SHORT') THEN 1 ELSE 0 END), 0) AS short_count
                    FROM futures_order
                    WHERE user_id = $1 AND status = 'FILLED'
                ) t
                """,
                user_id,
            )
            or "BOTH"
        )
        avg_lev = Decimal(
            await db.fetchval(
                "SELECT COALESCE(AVG(leverage), 0) FROM futures_order "
                "WHERE user_id = $1 AND status = 'FILLED' AND leverage IS NOT NULL",
                user_id,
            )
            or _ZERO
        )
        stop_loss_rate = Decimal(
            await db.fetchval(
                "SELECT COALESCE(AVG(CASE WHEN stop_losses IS NOT NULL AND stop_losses::text != '[]' "
                "THEN 1 ELSE 0 END), 0) FROM futures_position WHERE user_id = $1",
                user_id,
            )
            or _ZERO
        )
        liq_count = int(
            await db.fetchval(
                "SELECT COUNT(*) FROM futures_position WHERE user_id = $1 AND status = 'LIQUIDATED'",
                user_id,
            )
            or 0
        )

        pnl_rows = await db.fetch(
            "SELECT symbol, COALESCE(SUM(COALESCE(realized_pnl, 0) - COALESCE(commission, 0) "
            "- COALESCE(liquidation_fee, 0)), 0) AS amount FROM futures_order "
            "WHERE user_id = $1 AND status IN ('FILLED', 'STOP_LOSS', 'TAKE_PROFIT', 'LIQUIDATED') "
            "GROUP BY symbol",
            user_id,
        )
        cnt_rows = await db.fetch(
            "SELECT symbol, COUNT(*) AS cnt FROM futures_order "
            "WHERE user_id = $1 AND status = 'FILLED' GROUP BY symbol",
            user_id,
        )
        by_category = self.build_futures_by_category(
            [(str(r["symbol"]), Decimal(r["amount"])) for r in pnl_rows],
            [(str(r["symbol"]), int(r["cnt"])) for r in cnt_rows],
        )

        return _dumps(
            {
                "realizedPnl": realized_pnl,
                "orderCount": order_count,
                "direction": direction,
                "avgLeverage": avg_lev,
                "stopLossRate": stop_loss_rate,
                "liquidationCount": liq_count,
                "byCategory": by_category,
            }
        )

    def build_futures_by_category(
        self,
        pnl_by_symbol: list[tuple[str, Decimal]],
        count_by_symbol: list[tuple[str, int]],
    ) -> dict[str, dict[str, Any]]:
        pnl_by: dict[str, Decimal] = {"crypto": _ZERO, "commodity": _ZERO, "tradfi": _ZERO}
        cnt_by: dict[str, int] = {"crypto": 0, "commodity": 0, "tradfi": 0}
        for sym, amount in pnl_by_symbol:
            cat = futures_category(
                sym,
                commodity_symbols=self.commodity_symbols,
                tradfi_symbols=self.tradfi_symbols,
            )
            pnl_by[cat] += amount
        for sym, cnt in count_by_symbol:
            cat = futures_category(
                sym,
                commodity_symbols=self.commodity_symbols,
                tradfi_symbols=self.tradfi_symbols,
            )
            cnt_by[cat] += cnt
        return {
            cat: {"realizedPnl": pnl_by[cat], "orderCount": cnt_by[cat]}
            for cat in ("crypto", "commodity", "tradfi")
        }

    async def get_prediction_stats(self, user_id: int) -> str:
        db = self._require_db()
        frequency = int(
            await db.fetchval(
                "SELECT COUNT(*) FROM prediction_bet WHERE user_id = $1 "
                "AND status IN ('WON', 'LOST', 'DRAW', 'SOLD', 'CANCELLED')",
                user_id,
            )
            or 0
        )
        net_profit = Decimal(
            await db.fetchval(
                "SELECT COALESCE(SUM(COALESCE(payout, 0) - cost - buy_fee), 0) FROM prediction_bet "
                "WHERE user_id = $1 AND status IN ('WON', 'LOST', 'DRAW', 'SOLD', 'CANCELLED')",
                user_id,
            )
            or _ZERO
        )
        win_rate = Decimal(
            await db.fetchval(
                """
                SELECT COALESCE(
                    ROUND(
                        100.0 * SUM(CASE WHEN status = 'WON' THEN 1 ELSE 0 END)
                        / NULLIF(SUM(CASE WHEN status IN ('WON', 'LOST') THEN 1 ELSE 0 END), 0),
                        2
                    ),
                    0
                )
                FROM prediction_bet
                WHERE user_id = $1
                """,
                user_id,
            )
            or _ZERO
        )
        direction = str(
            await db.fetchval(
                """
                SELECT CASE
                         WHEN up_count > down_count THEN 'UP'
                         WHEN down_count > up_count THEN 'DOWN'
                         ELSE 'BOTH'
                       END
                FROM (
                    SELECT
                        COALESCE(SUM(CASE WHEN side = 'UP' THEN 1 ELSE 0 END), 0) AS up_count,
                        COALESCE(SUM(CASE WHEN side = 'DOWN' THEN 1 ELSE 0 END), 0) AS down_count
                    FROM prediction_bet
                    WHERE user_id = $1
                ) t
                """,
                user_id,
            )
            or "BOTH"
        )
        return _dumps(
            {
                "frequency": frequency,
                "netProfit": net_profit,
                "winRate": win_rate,
                "directionPreference": direction,
            }
        )


DEFAULT_BSTOCK_SET = BSTOCK_SET
