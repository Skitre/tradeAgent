"""Bankruptcy detection, liquidation cleanup, and next-day 09:00 auto-recovery."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Protocol

from wiib_common.db import Database
from wiib_common.enums import ErrorCode, LedgerBizType
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import round2, to_decimal
from wiib_sim.ledger.atomic_repo import AtomicLedgerRepo, WalletSnapshot
from wiib_sim.ledger.trading_config import TradingConfig

logger = logging.getLogger(__name__)
_ZERO = Decimal("0")
TRADER_ACCOUNT_PREFIX = "ai_trader_"


def is_trader_sub_account(user: Mapping[str, Any] | None) -> bool:
    """True iff user is an AI Trader sub-account (`ai_trader_*` with `linux_do_id LIKE 'internal:%'`)."""
    if user is None:
        return False
    username = user.get("username")
    linux_do_id = user.get("linux_do_id")
    return (
        isinstance(username, str)
        and username.startswith(TRADER_ACCOUNT_PREFIX)
        and isinstance(linux_do_id, str)
        and linux_do_id.startswith("internal:")
    )


class SpotPositionReader(Protocol):
    async def get_user_positions(self, user_id: int, *, conn: Any | None = None) -> list[Any]: ...
    async def fetch_crypto_price_map(self, *, conn: Any | None = None) -> dict[str, Decimal]: ...


class ValuationReader(Protocol):
    async def resolve_futures_price(self, symbol: str) -> Decimal | None: ...
    async def prediction_market_value(self, user_id: int, *, conn: Any | None = None) -> Decimal: ...


class LimitIndexRemover(Protocol):
    async def remove_futures(self, order: Any) -> None: ...
    async def remove_spot(self, order: Any) -> None: ...


def _nz(val: Any) -> Decimal:
    return to_decimal(val) if val is not None else _ZERO


def _futures_position_value(fp: Mapping[str, Any], mark_price: Decimal | None) -> Decimal:
    """Match AssetValuationService.futuresPositionValue."""
    margin_mode = fp.get("margin_mode") or "ISOLATED"
    is_cross = str(margin_mode).upper() == "CROSS"
    if mark_price is None:
        return _ZERO if is_cross else _nz(fp.get("margin"))
    entry = _nz(fp.get("entry_price"))
    qty = _nz(fp.get("quantity"))
    upnl = (mark_price - entry) * qty if fp.get("side") == "LONG" else (entry - mark_price) * qty
    if is_cross:
        return upnl
    return _nz(fp.get("margin")) + upnl


class BankruptcyService:
    """Port of BankruptcyServiceImpl.java.

    Exact insolvency rule:
      cash_net = balance + frozen_balance - margin_loan_principal - margin_interest_accrued
      market_value = spot_mv + futures_values + prediction_value
      bankrupt <=> cash_net + market_value <= 0
    `game_balance` is intentionally excluded from rescue yet zeroed out on bankruptcy.
    """

    def __init__(
        self,
        db: Database,
        ledger_repo: AtomicLedgerRepo,
        trading_config: TradingConfig,
        crypto_position_service: SpotPositionReader,
        asset_valuation_service: ValuationReader,
        limit_index: LimitIndexRemover,
        *,
        futures_position_unregister: Callable[[Mapping[str, Any]], Awaitable[None]] | None = None,
        cross_index_refresh: Callable[[int], Awaitable[None]] | None = None,
    ) -> None:
        self.db = db
        self.ledger_repo = ledger_repo
        self.trading_config = trading_config
        self.crypto_position_service = crypto_position_service
        self.asset_valuation_service = asset_valuation_service
        self.limit_index = limit_index
        self.futures_position_unregister = futures_position_unregister
        self.cross_index_refresh = cross_index_refresh

    @staticmethod
    def cash_net(user: Mapping[str, Any]) -> Decimal:
        return (
            _nz(user.get("balance"))
            + _nz(user.get("frozen_balance"))
            - _nz(user.get("margin_loan_principal"))
            - _nz(user.get("margin_interest_accrued"))
        )

    async def should_bankrupt(self, user: Mapping[str, Any] | None, *, conn: Any | None = None) -> bool:
        if user is None:
            raise BizException(ErrorCode.USER_NOT_FOUND)
        if user.get("is_bankrupt"):
            return False

        user_id = int(user["id"])
        spots = await self.crypto_position_service.get_user_positions(user_id, conn=conn)
        spot_prices = await self.crypto_position_service.fetch_crypto_price_map(conn=conn) if spots else {}
        market_value = _ZERO
        for cp in spots:
            sym = cp.symbol if hasattr(cp, "symbol") else cp["symbol"]
            price = spot_prices.get(sym)
            if price is None:
                logger.warning("Missing spot price; skipping bankruptcy check userId=%s symbol=%s", user_id, sym)
                return False
            total_qty = (
                cp.total_quantity
                if hasattr(cp, "total_quantity")
                else _nz(cp["quantity"]) + _nz(cp.get("frozen_quantity"))
            )
            market_value += price * total_qty
        market_value = round2(market_value)

        futures_positions = await self.db.fetch(
            "SELECT * FROM futures_position WHERE user_id = $1 AND status = 'OPEN'",
            user_id,
            conn=conn,
        )
        for fp in futures_positions:
            mark_price = await self.asset_valuation_service.resolve_futures_price(fp["symbol"])
            market_value += _futures_position_value(fp, mark_price)

        market_value += await self.asset_valuation_service.prediction_market_value(user_id, conn=conn)

        # game_balance intentionally excluded from survival formula
        return (self.cash_net(user) + market_value) <= 0

    async def check_and_liquidate_all(self, today: date | None = None) -> int:
        if not self.trading_config.margin.enabled:
            return 0
        target_date = today or date.today()
        users = await self.db.fetch(
            """
            SELECT * FROM "user"
            WHERE is_bankrupt = FALSE
              AND (margin_loan_principal > 0 OR margin_interest_accrued > 0)
            ORDER BY id
            """
        )
        liquidated = 0
        for u in users:
            uid = int(u["id"])
            try:
                latest = await self.db.fetchrow('SELECT * FROM "user" WHERE id = $1', uid)
                if latest is not None and await self.should_bankrupt(latest):
                    did_liquidate = False
                    async with self.db.transaction() as conn:
                        locked = await self.ledger_repo.select_user_for_update(conn, uid)
                        if (
                            locked is not None
                            and await self.should_bankrupt(locked, conn=conn)
                            and await self.liquidate_user(conn, locked, target_date)
                        ):
                            did_liquidate = True
                    if did_liquidate:
                        if self.cross_index_refresh is not None:
                            await self.cross_index_refresh(uid)
                        liquidated += 1
            except Exception:
                logger.exception("Bankruptcy check failed userId=%s", uid)
        return liquidated

    async def bankrupt_now(
        self,
        user_id: int,
        conn: Any | None = None,
        *,
        today: date | None = None,
    ) -> bool:
        """Immediate bankruptcy (e.g. cross-margin settlement leaves negative balance with 0 cross positions)."""
        target_date = today or date.today()

        async def _op(c: Any) -> bool:
            locked = await self.ledger_repo.select_user_for_update(c, user_id)
            if locked is None:
                return False
            return await self.liquidate_user(c, locked, target_date)

        if conn is not None:
            ok = await _op(conn)
            if ok and self.cross_index_refresh is not None:
                await self.cross_index_refresh(user_id)
            return ok
        async with self.db.transaction() as tx_conn:
            ok = await _op(tx_conn)
        if ok and self.cross_index_refresh is not None:
            await self.cross_index_refresh(user_id)
        return ok

    async def bankrupt_if_nothing_left(self, user_id: int, *, today: date | None = None) -> bool:
        """Post-liquidation check (runs in a fresh transaction; never raises to callers)."""
        try:
            has_open = await self.db.fetchval(
                "SELECT EXISTS(SELECT 1 FROM futures_position WHERE user_id = $1 AND status = 'OPEN')",
                user_id,
            )
            if has_open:
                return False
            target_date = today or date.today()
            ok = False
            async with self.db.transaction() as conn:
                locked = await self.ledger_repo.select_user_for_update(conn, user_id)
                if locked is None or self.cash_net(locked) > 0:
                    return False
                if await self.should_bankrupt(locked, conn=conn):
                    ok = await self.liquidate_user(conn, locked, target_date)
            if ok and self.cross_index_refresh is not None:
                await self.cross_index_refresh(user_id)
            return ok
        except Exception:
            logger.exception("Post-liquidation bankruptcy check failed userId=%s", user_id)
            return False

    async def liquidate_user(self, conn: Any, before: Mapping[str, Any], today: date) -> bool:
        """Mark user bankrupt, clear all 5 wallets, record BANKRUPT_CLEAR diff, and clean holdings."""
        user_id = int(before["id"])
        reset_date = today + timedelta(days=1)

        updated = await conn.fetchrow(
            """
            UPDATE "user"
            SET is_bankrupt = TRUE,
                bankrupt_count = bankrupt_count + 1,
                bankrupt_at = NOW(),
                bankrupt_reset_date = $2,
                balance = 0,
                frozen_balance = 0,
                game_balance = 0,
                margin_loan_principal = 0,
                margin_interest_accrued = 0,
                margin_interest_last_date = NULL,
                updated_at = NOW()
            WHERE id = $1 AND is_bankrupt = FALSE
            RETURNING id
            """,
            user_id,
            reset_date,
        )
        if updated is None:
            return False

        await self.ledger_repo.record_wallet_snapshot_diff(
            conn,
            user_id,
            WalletSnapshot.from_row(before),
            _ZERO,
            LedgerBizType.BANKRUPT_CLEAR,
            "爆仓清零",
        )
        await self._cleanup_user_holdings(conn, user_id, futures_close_status="LIQUIDATED")
        logger.warning("User bankrupted userId=%s resetDate=%s", user_id, reset_date)
        return True

    async def reset_bankrupt_users(self, today: date | None = None) -> int:
        """09:00 auto-recovery for eligible human bankrupt users (skips AI Trader sub-accounts)."""
        target_date = today or date.today()
        users = await self.db.fetch(
            """
            SELECT * FROM "user"
            WHERE is_bankrupt = TRUE AND bankrupt_reset_date <= $1
            ORDER BY id
            """,
            target_date,
        )
        recovered = 0
        for u in users:
            if is_trader_sub_account(u):
                continue
            uid = int(u["id"])
            try:
                if await self.reset_user(uid, target_date):
                    recovered += 1
            except Exception:
                logger.exception("Bankruptcy recovery failed userId=%s", uid)
        return recovered

    async def reset_user(self, user_id: int, today: date) -> bool:
        """Restore initial balance, write BANKRUPT_RESET diff, and clean holdings."""
        initial_balance = self.trading_config.initial_balance
        async with self.db.transaction() as conn:
            before = await self.ledger_repo.select_user_for_update(conn, user_id)
            if before is None:
                return False
            updated = await conn.fetchrow(
                """
                UPDATE "user"
                SET is_bankrupt = FALSE,
                    balance = $2,
                    frozen_balance = 0,
                    game_balance = 0,
                    margin_loan_principal = 0,
                    margin_interest_accrued = 0,
                    margin_interest_last_date = NULL,
                    bankrupt_reset_date = NULL,
                    updated_at = NOW()
                WHERE id = $1 AND is_bankrupt = TRUE AND bankrupt_reset_date <= $3
                RETURNING id
                """,
                user_id,
                initial_balance,
                today,
            )
            if updated is None:
                return False

            await self.ledger_repo.record_wallet_snapshot_diff(
                conn,
                user_id,
                WalletSnapshot.from_row(before),
                initial_balance,
                LedgerBizType.BANKRUPT_RESET,
                "破产恢复",
            )
            await self._cleanup_user_holdings(conn, user_id, futures_close_status="CLOSED")

        if self.cross_index_refresh is not None:
            await self.cross_index_refresh(user_id)

        logger.info("Bankrupt user recovered userId=%s balance=%s", user_id, initial_balance)
        return True

    async def _cleanup_user_holdings(self, conn: Any, user_id: int, *, futures_close_status: str) -> None:
        # Remove Redis indexes first (matches BankruptcyServiceImpl.cleanupUserHoldings)
        pending_crypto = await conn.fetch(
            "SELECT id, symbol, order_side FROM crypto_order WHERE user_id = $1 AND status = 'PENDING' AND order_type = 'LIMIT'",
            user_id,
        )
        for order in pending_crypto:
            await self.limit_index.remove_spot(order)

        pending_futures = await conn.fetch(
            "SELECT id, symbol, order_side FROM futures_order WHERE user_id = $1 AND status = 'PENDING' AND order_type = 'LIMIT'",
            user_id,
        )
        for order in pending_futures:
            await self.limit_index.remove_futures(order)

        if self.futures_position_unregister is not None:
            open_fps = await conn.fetch(
                "SELECT * FROM futures_position WHERE user_id = $1 AND status = 'OPEN'",
                user_id,
            )
            for pos in open_fps:
                await self.futures_position_unregister(pos)

        await conn.execute(
            "UPDATE crypto_order SET status = 'CANCELLED', updated_at = NOW() "
            "WHERE user_id = $1 AND status IN ('PENDING', 'TRIGGERED')",
            user_id,
        )
        await conn.execute("DELETE FROM crypto_position WHERE user_id = $1", user_id)
        await conn.execute(
            "UPDATE futures_order SET status = 'CANCELLED', cancel_reason = 'BANKRUPT', updated_at = NOW() "
            "WHERE user_id = $1 AND status IN ('PENDING', 'TRIGGERED', 'PROCESSING')",
            user_id,
        )
        await conn.execute(
            "UPDATE futures_position SET status = $2, updated_at = NOW() "
            "WHERE user_id = $1 AND status = 'OPEN'",
            user_id,
            futures_close_status,
        )
        await conn.execute(
            "UPDATE prediction_bet SET status = 'CANCELLED', payout = 0, updated_at = NOW() "
            "WHERE user_id = $1 AND status = 'ACTIVE'",
            user_id,
        )
