"""Spot margin account service: borrowing, daily 0.05% interest accrual, strict repayment priority."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.enums import ErrorCode, LedgerBizType
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import round2, to_decimal
from wiib_sim.ledger.atomic_repo import AtomicLedgerRepo, LedgerMeta
from wiib_sim.ledger.trading_config import TradingConfig

logger = logging.getLogger(__name__)
_ZERO = Decimal("0")


@dataclass(frozen=True, slots=True)
class MarginRepayResult:
    """Breakdown of a cash inflow applied to interest -> principal -> balance."""

    paid_interest: Decimal
    paid_principal: Decimal
    credited_to_balance: Decimal


class MarginAccountService:
    """Port of MarginAccountServiceImpl.java for spot leverage (2-50x market buy only)."""

    def __init__(
        self,
        db: Database,
        ledger_repo: AtomicLedgerRepo,
        trading_config: TradingConfig,
    ) -> None:
        self.db = db
        self.ledger_repo = ledger_repo
        self.trading_config = trading_config

    @staticmethod
    def normalize_leverage_multiple(leverage_multiple: int | None) -> int:
        if leverage_multiple is None or leverage_multiple <= 1:
            return 1
        return int(leverage_multiple)

    async def add_loan_principal(
        self,
        user_id: int,
        principal_delta: Decimal | None,
        *,
        symbol: str | None = None,
        ref_type: str | None = None,
        ref_id: int | None = None,
        today: date | None = None,
        conn: Any | None = None,
    ) -> Decimal | None:
        """Add borrowed principal and initialize margin_interest_last_date = COALESCE(last, today - 1d)."""
        if principal_delta is None or principal_delta <= 0:
            return None
        delta = to_decimal(principal_delta)
        anchor_date = (today or date.today()) - timedelta(days=1)

        async def _op(c: Any) -> Decimal:
            user = await c.fetchrow('SELECT id, is_bankrupt FROM "user" WHERE id = $1', user_id)
            if user is None:
                raise BizException(ErrorCode.USER_NOT_FOUND)
            if user["is_bankrupt"]:
                raise BizException(ErrorCode.USER_BANKRUPT)

            after = await self.ledger_repo.atomic_add_margin_loan(
                c,
                user_id,
                delta,
                LedgerMeta(
                    biz_type=LedgerBizType.MARGIN_LOAN,
                    ref_type=ref_type,
                    ref_id=ref_id,
                    symbol=symbol,
                ),
            )
            if after is None:
                raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)

            await c.execute(
                """
                UPDATE "user"
                SET margin_interest_last_date = COALESCE(margin_interest_last_date, $2),
                    updated_at = NOW()
                WHERE id = $1
                """,
                user_id,
                anchor_date,
            )
            return after

        if conn is not None:
            return await _op(conn)
        async with self.db.transaction() as tx_conn:
            return await _op(tx_conn)

    async def apply_cash_inflow(
        self,
        user_id: int,
        amount: Decimal | None,
        reason: str = "",
        *,
        biz_type: LedgerBizType = LedgerBizType.CASH_INFLOW_CREDIT,
        ref_type: str | None = None,
        ref_id: int | None = None,
        symbol: str | None = None,
        fee: Decimal | None = None,
        conn: Any | None = None,
    ) -> MarginRepayResult:
        """Apply sell proceeds / cash inflow strictly: (1) interest -> (2) principal -> (3) balance."""
        if amount is None or amount <= 0:
            return MarginRepayResult(_ZERO, _ZERO, _ZERO)
        inflow = to_decimal(amount)

        async def _op(c: Any) -> MarginRepayResult:
            user = await self.ledger_repo.select_user_for_update(c, user_id)
            if user is None:
                raise BizException(ErrorCode.USER_NOT_FOUND)

            interest = to_decimal(user["margin_interest_accrued"]) if user["margin_interest_accrued"] is not None else _ZERO
            principal = to_decimal(user["margin_loan_principal"]) if user["margin_loan_principal"] is not None else _ZERO

            remaining = inflow
            paid_interest = min(remaining, interest)
            remaining -= paid_interest

            paid_principal = min(remaining, principal)
            remaining -= paid_principal

            credited = remaining

            res = await self.ledger_repo.atomic_repay_margin(
                c,
                user_id,
                paid_interest,
                paid_principal,
                credited,
                LedgerMeta(
                    biz_type=biz_type,
                    ref_type=ref_type,
                    ref_id=ref_id,
                    symbol=symbol,
                    fee=fee,
                ),
            )
            if res is None:
                raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)

            # Clear interest anchor once principal is paid off so debt-free days never accrue later
            if (principal - paid_principal) <= 0:
                await c.execute(
                    """
                    UPDATE "user"
                    SET margin_interest_last_date = NULL, updated_at = NOW()
                    WHERE id = $1 AND margin_loan_principal = 0
                    """,
                    user_id,
                )

            logger.info(
                "Cash inflow auto-repay userId=%s amount=%s paidInt=%s paidPrin=%s credit=%s "
                "remInt=%s remPrin=%s bal=%s reason=%s",
                user_id,
                inflow,
                paid_interest,
                paid_principal,
                credited,
                res.margin_interest_accrued,
                res.margin_loan_principal,
                res.balance,
                reason,
            )
            return MarginRepayResult(
                paid_interest=paid_interest,
                paid_principal=paid_principal,
                credited_to_balance=credited,
            )

        if conn is not None:
            return await _op(conn)
        async with self.db.transaction() as tx_conn:
            return await _op(tx_conn)

    async def accrue_daily_interest(self, today: date | None = None) -> int:
        """Accrue daily margin interest for all non-bankrupt users with margin_loan_principal > 0."""
        if not self.trading_config.margin.enabled:
            return 0
        target_date = today or date.today()
        rows = await self.db.fetch(
            """
            SELECT id FROM "user"
            WHERE is_bankrupt = FALSE AND margin_loan_principal > 0
            ORDER BY id
            """
        )
        accrued_users = 0
        for row in rows:
            uid = int(row["id"])
            try:
                if await self.accrue_user_interest(uid, target_date):
                    accrued_users += 1
            except Exception:
                logger.exception("Failed to accrue margin interest for userId=%s", uid)
        return accrued_users

    async def accrue_user_interest(self, user_id: int, today: date) -> Decimal | None:
        """Per-user transactional interest accrual; returns accrued interest_delta or None if skipped."""
        async with self.db.transaction() as conn:
            user = await self.ledger_repo.select_user_for_update(conn, user_id)
            if user is None or user["is_bankrupt"]:
                return None

            principal = to_decimal(user["margin_loan_principal"]) if user["margin_loan_principal"] is not None else _ZERO
            if principal <= 0:
                await self._ensure_last_date(conn, user_id, today)
                return None

            last_date: date | None = user["margin_interest_last_date"]
            if last_date is None:
                await self._ensure_last_date(conn, user_id, today)
                return None

            days = (today - last_date).days
            if days <= 0:
                return None

            daily_rate = self.trading_config.margin.daily_interest_rate
            interest_delta = round2(principal * daily_rate * Decimal(days))
            if interest_delta <= 0:
                await self._ensure_last_date(conn, user_id, today)
                return None

            after = await self.ledger_repo.atomic_accrue_margin_interest(
                conn,
                user_id,
                interest_delta,
                today,
                LedgerMeta(biz_type=LedgerBizType.MARGIN_INTEREST_ACCRUE),
            )
            if after is None:
                raise BizException(ErrorCode.CONCURRENT_UPDATE_FAILED)

            logger.info(
                "Accrued margin interest userId=%s principal=%s days=%s rate=%s delta=%s total=%s",
                user_id,
                principal,
                days,
                daily_rate,
                interest_delta,
                after,
            )
            return interest_delta

    async def _ensure_last_date(self, conn: Any, user_id: int, target_date: date) -> None:
        await conn.execute(
            """
            UPDATE "user"
            SET margin_interest_last_date = COALESCE(margin_interest_last_date, $2),
                updated_at = NOW()
            WHERE id = $1
            """,
            user_id,
            target_date,
        )
