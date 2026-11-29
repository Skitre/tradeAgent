"""Atomic PostgreSQL wallet mutations paired with transactional user_ledger recording.

Replaces Spring AOP @Ledger + ThreadLocal with explicit atomic methods that execute
`UPDATE ... RETURNING` and insert exact `user_ledger` rows inside the same transaction.
Invariant: across BALANCE, FROZEN, GAME, LOAN_PRINCIPAL, LOAN_INTEREST,
`SUM(user_ledger.delta) == user.<col>` for every user.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, TypeVar

from wiib_common.db import Database
from wiib_common.enums import LedgerBizType, LedgerWallet
from wiib_common.market.symbols import to_decimal
from wiib_common.schemas import UserLedgerDTO

T = TypeVar("T")
_ZERO = Decimal("0")


@dataclass(frozen=True, slots=True)
class LedgerMeta:
    """Explicit ledger context attached to every atomic wallet mutation."""

    biz_type: LedgerBizType
    ref_type: str | None = None
    ref_id: int | None = None
    symbol: str | None = None
    fee: Decimal | None = None
    remark: str | None = None


@dataclass(frozen=True, slots=True)
class BalanceFrozen:
    """Post-mutation (balance, frozen_balance) snapshot from RETURNING."""

    balance: Decimal
    frozen_balance: Decimal


@dataclass(frozen=True, slots=True)
class BalanceGame:
    """Post-mutation (balance, game_balance) snapshot from RETURNING."""

    balance: Decimal
    game_balance: Decimal


@dataclass(frozen=True, slots=True)
class CashInflow:
    """Post-mutation (margin_interest_accrued, margin_loan_principal, balance) from RETURNING."""

    margin_interest_accrued: Decimal
    margin_loan_principal: Decimal
    balance: Decimal


@dataclass(frozen=True, slots=True)
class WalletSnapshot:
    """Pre-image of all 5 user wallet columns for snapshot-diff ledger recording."""

    balance: Decimal = _ZERO
    frozen_balance: Decimal = _ZERO
    game_balance: Decimal = _ZERO
    margin_loan_principal: Decimal = _ZERO
    margin_interest_accrued: Decimal = _ZERO

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> WalletSnapshot:
        return cls(
            balance=_nz(row.get("balance")),
            frozen_balance=_nz(row.get("frozen_balance")),
            game_balance=_nz(row.get("game_balance")),
            margin_loan_principal=_nz(row.get("margin_loan_principal")),
            margin_interest_accrued=_nz(row.get("margin_interest_accrued")),
        )


def _nz(val: Any) -> Decimal:
    return to_decimal(val) if val is not None else _ZERO


def _dec(val: Decimal | int | str) -> Decimal:
    return to_decimal(val)


def _require_non_negative(amount: Decimal, name: str = "amount") -> Decimal:
    d = _dec(amount)
    if d < 0:
        raise ValueError(f"{name} must be non-negative, got {d}")
    return d


class AtomicLedgerRepo:
    """Executes all 11 User + 2 FuturesPosition atomic wallet SQL mutations and writes user_ledger rows.

    Every method accepts `conn` (an active asyncpg connection inside a transaction) OR `None`
    (in which case a fresh `db.transaction()` is opened so UPDATE + INSERT remain strictly atomic).
    Returning `None` means the SQL WHERE predicate matched 0 rows and NO ledger row was inserted.
    """

    def __init__(self, db: Database) -> None:
        self.db = db

    async def _in_tx(self, conn: Any | None, fn: Callable[[Any], Awaitable[T]]) -> T:
        if conn is not None:
            return await fn(conn)
        async with self.db.transaction() as tx_conn:
            return await fn(tx_conn)

    async def _insert_ledger(
        self,
        conn: Any,
        *,
        user_id: int,
        wallet: LedgerWallet,
        delta: Decimal,
        balance_after: Decimal,
        meta: LedgerMeta,
        include_fee: bool = True,
    ) -> None:
        await conn.execute(
            """
            INSERT INTO user_ledger (
                user_id, wallet, biz_type, delta, balance_after,
                fee, ref_type, ref_id, symbol, remark
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            """,
            user_id,
            wallet.value,
            meta.biz_type.value,
            _dec(delta),
            _dec(balance_after),
            _dec(meta.fee) if (include_fee and meta.fee is not None) else None,
            meta.ref_type,
            meta.ref_id,
            meta.symbol,
            meta.remark,
        )

    # ==================== User Atomic Mutations (11 SQL Entry Points) ====================

    async def atomic_update_balance(
        self,
        conn: Any | None,
        user_id: int,
        delta: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Signed balance update: credits always succeed; debits require balance + delta >= 0."""
        amt = _dec(delta)

        async def _op(c: Any) -> Decimal | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET balance = balance + $2, updated_at = NOW()
                WHERE id = $1 AND ($2 >= 0 OR balance + $2 >= 0)
                RETURNING balance
                """,
                user_id,
                amt,
            )
            if row is None:
                return None
            after = _dec(row["balance"])
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.BALANCE,
                delta=amt,
                balance_after=after,
                meta=meta,
            )
            return after

        return await self._in_tx(conn, _op)

    async def atomic_deduct_balance(
        self,
        conn: Any | None,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Deduct positive `amount` from balance (requires balance >= amount)."""
        amt = _require_non_negative(amount)
        return await self.atomic_update_balance(conn, user_id, -amt, meta)

    async def atomic_add_balance(
        self,
        conn: Any | None,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Credit positive `amount` to balance."""
        amt = _require_non_negative(amount)
        return await self.atomic_update_balance(conn, user_id, amt, meta)

    async def atomic_settle_balance(
        self,
        conn: Any | None,
        user_id: int,
        delta: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Cross-margin balance settlement: allows balance to become negative."""
        amt = _dec(delta)

        async def _op(c: Any) -> Decimal | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET balance = balance + $2, updated_at = NOW()
                WHERE id = $1
                RETURNING balance
                """,
                user_id,
                amt,
            )
            if row is None:
                return None
            after = _dec(row["balance"])
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.BALANCE,
                delta=amt,
                balance_after=after,
                meta=meta,
            )
            return after

        return await self._in_tx(conn, _op)

    async def atomic_freeze_balance(
        self,
        conn: Any | None,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> BalanceFrozen | None:
        """Move `amount` from balance -> frozen_balance; writes BALANCE (-amount) + FROZEN (+amount)."""
        amt = _require_non_negative(amount)

        async def _op(c: Any) -> BalanceFrozen | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET balance = balance - $2,
                    frozen_balance = frozen_balance + $2,
                    updated_at = NOW()
                WHERE id = $1 AND balance >= $2
                RETURNING balance, frozen_balance
                """,
                user_id,
                amt,
            )
            if row is None:
                return None
            res = BalanceFrozen(
                balance=_dec(row["balance"]),
                frozen_balance=_dec(row["frozen_balance"]),
            )
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.BALANCE,
                delta=-amt,
                balance_after=res.balance,
                meta=meta,
                include_fee=True,
            )
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.FROZEN,
                delta=amt,
                balance_after=res.frozen_balance,
                meta=meta,
                include_fee=False,
            )
            return res

        return await self._in_tx(conn, _op)

    async def atomic_unfreeze_balance(
        self,
        conn: Any | None,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> BalanceFrozen | None:
        """Move `amount` from frozen_balance -> balance; writes FROZEN (-amount) + BALANCE (+amount)."""
        amt = _require_non_negative(amount)

        async def _op(c: Any) -> BalanceFrozen | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET balance = balance + $2,
                    frozen_balance = frozen_balance - $2,
                    updated_at = NOW()
                WHERE id = $1 AND frozen_balance >= $2
                RETURNING balance, frozen_balance
                """,
                user_id,
                amt,
            )
            if row is None:
                return None
            res = BalanceFrozen(
                balance=_dec(row["balance"]),
                frozen_balance=_dec(row["frozen_balance"]),
            )
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.FROZEN,
                delta=-amt,
                balance_after=res.frozen_balance,
                meta=meta,
                include_fee=False,
            )
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.BALANCE,
                delta=amt,
                balance_after=res.balance,
                meta=meta,
                include_fee=True,
            )
            return res

        return await self._in_tx(conn, _op)

    async def atomic_consume_frozen(
        self,
        conn: Any | None,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Deduct `amount` from frozen_balance (requires frozen_balance >= amount)."""
        amt = _require_non_negative(amount)

        async def _op(c: Any) -> Decimal | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET frozen_balance = frozen_balance - $2, updated_at = NOW()
                WHERE id = $1 AND frozen_balance >= $2
                RETURNING frozen_balance
                """,
                user_id,
                amt,
            )
            if row is None:
                return None
            after = _dec(row["frozen_balance"])
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.FROZEN,
                delta=-amt,
                balance_after=after,
                meta=meta,
            )
            return after

        return await self._in_tx(conn, _op)

    # Alias matching Java mapper naming
    atomic_deduct_frozen_balance = atomic_consume_frozen

    async def atomic_update_balance_and_frozen(
        self,
        conn: Any | None,
        user_id: int,
        balance_delta: Decimal,
        frozen_delta: Decimal,
        meta: LedgerMeta,
    ) -> BalanceFrozen | None:
        """Combined atomic mutation of balance and frozen_balance in a single UPDATE...RETURNING."""
        b_delta = _dec(balance_delta)
        f_delta = _dec(frozen_delta)

        async def _op(c: Any) -> BalanceFrozen | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET balance = balance + $2,
                    frozen_balance = frozen_balance + $3,
                    updated_at = NOW()
                WHERE id = $1
                  AND ($2 >= 0 OR balance + $2 >= 0)
                  AND ($3 >= 0 OR frozen_balance + $3 >= 0)
                RETURNING balance, frozen_balance
                """,
                user_id,
                b_delta,
                f_delta,
            )
            if row is None:
                return None
            res = BalanceFrozen(
                balance=_dec(row["balance"]),
                frozen_balance=_dec(row["frozen_balance"]),
            )
            fee_written = False
            if b_delta != 0:
                await self._insert_ledger(
                    c,
                    user_id=user_id,
                    wallet=LedgerWallet.BALANCE,
                    delta=b_delta,
                    balance_after=res.balance,
                    meta=meta,
                    include_fee=True,
                )
                fee_written = True
            if f_delta != 0:
                await self._insert_ledger(
                    c,
                    user_id=user_id,
                    wallet=LedgerWallet.FROZEN,
                    delta=f_delta,
                    balance_after=res.frozen_balance,
                    meta=meta,
                    include_fee=not fee_written,
                )
            return res

        return await self._in_tx(conn, _op)

    async def atomic_update_game_balance(
        self,
        conn: Any | None,
        user_id: int,
        delta: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Signed game_balance mutation (requires game_balance + delta >= 0)."""
        amt = _dec(delta)

        async def _op(c: Any) -> Decimal | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET game_balance = game_balance + $2, updated_at = NOW()
                WHERE id = $1 AND game_balance + $2 >= 0
                RETURNING game_balance
                """,
                user_id,
                amt,
            )
            if row is None:
                return None
            after = _dec(row["game_balance"])
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.GAME,
                delta=amt,
                balance_after=after,
                meta=meta,
            )
            return after

        return await self._in_tx(conn, _op)

    async def atomic_deduct_game_balance(
        self,
        conn: Any | None,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        amt = _require_non_negative(amount)
        return await self.atomic_update_game_balance(conn, user_id, -amt, meta)

    async def atomic_add_game_balance(
        self,
        conn: Any | None,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        amt = _require_non_negative(amount)
        return await self.atomic_update_game_balance(conn, user_id, amt, meta)

    async def atomic_transfer_to_game(
        self,
        conn: Any | None,
        user_id: int,
        amount: Decimal,
        net: Decimal,
        meta: LedgerMeta,
    ) -> BalanceGame | None:
        """Atomic balance -> game_balance transfer (fee = amount - net destroyed)."""
        amt = _require_non_negative(amount, "amount")
        net_amt = _require_non_negative(net, "net")

        async def _op(c: Any) -> BalanceGame | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET balance = balance - $2,
                    game_balance = game_balance + $3,
                    updated_at = NOW()
                WHERE id = $1 AND balance >= $2
                RETURNING balance, game_balance
                """,
                user_id,
                amt,
                net_amt,
            )
            if row is None:
                return None
            res = BalanceGame(
                balance=_dec(row["balance"]),
                game_balance=_dec(row["game_balance"]),
            )
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.BALANCE,
                delta=-amt,
                balance_after=res.balance,
                meta=meta,
                include_fee=True,
            )
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.GAME,
                delta=net_amt,
                balance_after=res.game_balance,
                meta=meta,
                include_fee=False,
            )
            return res

        return await self._in_tx(conn, _op)

    async def atomic_transfer_to_balance(
        self,
        conn: Any | None,
        user_id: int,
        amount: Decimal,
        net: Decimal,
        meta: LedgerMeta,
    ) -> BalanceGame | None:
        """Atomic game_balance -> balance transfer (fee = amount - net destroyed)."""
        amt = _require_non_negative(amount, "amount")
        net_amt = _require_non_negative(net, "net")

        async def _op(c: Any) -> BalanceGame | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET game_balance = game_balance - $2,
                    balance = balance + $3,
                    updated_at = NOW()
                WHERE id = $1 AND game_balance >= $2
                RETURNING balance, game_balance
                """,
                user_id,
                amt,
                net_amt,
            )
            if row is None:
                return None
            res = BalanceGame(
                balance=_dec(row["balance"]),
                game_balance=_dec(row["game_balance"]),
            )
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.GAME,
                delta=-amt,
                balance_after=res.game_balance,
                meta=meta,
                include_fee=True,
            )
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.BALANCE,
                delta=net_amt,
                balance_after=res.balance,
                meta=meta,
                include_fee=False,
            )
            return res

        return await self._in_tx(conn, _op)

    async def atomic_add_margin_loan(
        self,
        conn: Any | None,
        user_id: int,
        amount: Decimal,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Increase margin_loan_principal and log LOAN_PRINCIPAL."""
        amt = _require_non_negative(amount)

        async def _op(c: Any) -> Decimal | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET margin_loan_principal = margin_loan_principal + $2,
                    updated_at = NOW()
                WHERE id = $1
                RETURNING margin_loan_principal
                """,
                user_id,
                amt,
            )
            if row is None:
                return None
            after = _dec(row["margin_loan_principal"])
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.LOAN_PRINCIPAL,
                delta=amt,
                balance_after=after,
                meta=meta,
            )
            return after

        return await self._in_tx(conn, _op)

    atomic_add_margin_loan_principal = atomic_add_margin_loan

    async def atomic_accrue_margin_interest(
        self,
        conn: Any | None,
        user_id: int,
        interest_delta: Decimal,
        today: date,
        meta: LedgerMeta,
    ) -> Decimal | None:
        """Accrue spot margin interest (skips bankrupt users) and update margin_interest_last_date."""
        amt = _require_non_negative(interest_delta, "interest_delta")

        async def _op(c: Any) -> Decimal | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET margin_interest_accrued = margin_interest_accrued + $2,
                    margin_interest_last_date = $3,
                    updated_at = NOW()
                WHERE id = $1 AND is_bankrupt = FALSE
                RETURNING margin_interest_accrued
                """,
                user_id,
                amt,
                today,
            )
            if row is None:
                return None
            after = _dec(row["margin_interest_accrued"])
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.LOAN_INTEREST,
                delta=amt,
                balance_after=after,
                meta=meta,
            )
            return after

        return await self._in_tx(conn, _op)

    atomic_accrue_interest = atomic_accrue_margin_interest

    async def atomic_repay_margin(
        self,
        conn: Any | None,
        user_id: int,
        paid_interest: Decimal,
        paid_principal: Decimal,
        credited_to_balance: Decimal,
        meta: LedgerMeta,
    ) -> CashInflow | None:
        """Atomic cash inflow: repay interest -> repay principal -> credit remainder to balance.

        Emits 1-3 user_ledger rows filtering out zero-delta columns, matching LedgerRowMapping.java.
        """
        p_int = _require_non_negative(paid_interest, "paid_interest")
        p_prin = _require_non_negative(paid_principal, "paid_principal")
        cred = _require_non_negative(credited_to_balance, "credited_to_balance")

        async def _op(c: Any) -> CashInflow | None:
            row = await c.fetchrow(
                """
                UPDATE "user"
                SET margin_interest_accrued = margin_interest_accrued - $2,
                    margin_loan_principal = margin_loan_principal - $3,
                    balance = balance + $4,
                    updated_at = NOW()
                WHERE id = $1
                  AND margin_interest_accrued >= $2
                  AND margin_loan_principal >= $3
                RETURNING margin_interest_accrued, margin_loan_principal, balance
                """,
                user_id,
                p_int,
                p_prin,
                cred,
            )
            if row is None:
                return None
            res = CashInflow(
                margin_interest_accrued=_dec(row["margin_interest_accrued"]),
                margin_loan_principal=_dec(row["margin_loan_principal"]),
                balance=_dec(row["balance"]),
            )
            entries: list[tuple[LedgerWallet, Decimal, Decimal]] = [
                (LedgerWallet.LOAN_INTEREST, -p_int, res.margin_interest_accrued),
                (LedgerWallet.LOAN_PRINCIPAL, -p_prin, res.margin_loan_principal),
                (LedgerWallet.BALANCE, cred, res.balance),
            ]
            fee_written = False
            for wallet, delta, after in entries:
                if delta == 0:
                    continue
                await self._insert_ledger(
                    c,
                    user_id=user_id,
                    wallet=wallet,
                    delta=delta,
                    balance_after=after,
                    meta=meta,
                    include_fee=not fee_written,
                )
                fee_written = True
            return res

        return await self._in_tx(conn, _op)

    atomic_apply_cash_inflow = atomic_repay_margin

    # ==================== FuturesPosition Funding Mutations (2 SQL Entry Points) ====================

    async def atomic_deduct_funding_fee_from_margin(
        self,
        conn: Any | None,
        user_id: int,
        position_id: int,
        fee: Decimal,
        meta: LedgerMeta | None = None,
    ) -> Decimal | None:
        """Deduct isolated funding fee from futures_position.margin when balance is insufficient."""
        amt = _require_non_negative(fee, "fee")
        effective_meta = meta or LedgerMeta(
            biz_type=LedgerBizType.FUNDING_FEE_FROM_MARGIN,
            ref_type="POSITION",
            ref_id=position_id,
        )

        async def _op(c: Any) -> Decimal | None:
            row = await c.fetchrow(
                """
                UPDATE futures_position
                SET margin = margin - $2,
                    funding_fee_total = funding_fee_total + $2,
                    updated_at = NOW()
                WHERE id = $1 AND status = 'OPEN' AND margin >= $2
                RETURNING margin
                """,
                position_id,
                amt,
            )
            if row is None:
                return None
            after = _dec(row["margin"])
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.POSITION_MARGIN,
                delta=-amt,
                balance_after=after,
                meta=effective_meta,
            )
            return after

        return await self._in_tx(conn, _op)

    async def atomic_zero_margin_for_funding(
        self,
        conn: Any | None,
        user_id: int,
        position_id: int,
        deducted: Decimal | None = None,
        meta: LedgerMeta | None = None,
    ) -> Decimal | None:
        """Zero out isolated position margin for partial funding deduction; returns new margin (0) or None."""
        effective_meta = meta or LedgerMeta(
            biz_type=LedgerBizType.FUNDING_FEE_FROM_MARGIN,
            ref_type="POSITION",
            ref_id=position_id,
        )

        async def _op(c: Any) -> Decimal | None:
            if deducted is not None:
                old_margin = _require_non_negative(deducted, "deducted")
                if old_margin <= 0:
                    return None
            else:
                margin_row = await c.fetchrow(
                    """
                    SELECT margin
                    FROM futures_position
                    WHERE id = $1 AND status = 'OPEN'
                    FOR UPDATE
                    """,
                    position_id,
                )
                if margin_row is None:
                    return None
                old_margin = _dec(margin_row["margin"])
                if old_margin <= 0:
                    return None

            updated = await c.fetchrow(
                """
                UPDATE futures_position
                SET funding_fee_total = funding_fee_total + margin,
                    margin = 0,
                    updated_at = NOW()
                WHERE id = $1 AND status = 'OPEN' AND margin > 0
                RETURNING margin
                """,
                position_id,
            )
            if updated is None:
                return None
            after = _dec(updated["margin"])
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.POSITION_MARGIN,
                delta=-old_margin,
                balance_after=after,
                meta=effective_meta,
            )
            return after

        return await self._in_tx(conn, _op)

    # ==================== Non-Atomic Explicit Ledger Writers ====================

    async def record_initial_grant(
        self,
        conn: Any | None,
        user_id: int,
        balance: Decimal,
        *,
        remark: str = "建号赠送",
    ) -> None:
        """Record INITIAL_GRANT after INSERT/resetToInitial so SUM(delta) == user.balance holds."""
        amt = _dec(balance)
        meta = LedgerMeta(biz_type=LedgerBizType.INITIAL_GRANT, remark=remark)

        async def _op(c: Any) -> None:
            await self._insert_ledger(
                c,
                user_id=user_id,
                wallet=LedgerWallet.BALANCE,
                delta=amt,
                balance_after=amt,
                meta=meta,
                include_fee=False,
            )

        await self._in_tx(conn, _op)

    async def record_wallet_snapshot_diff(
        self,
        conn: Any | None,
        user_id: int,
        before: WalletSnapshot | Mapping[str, Any],
        balance_target: Decimal,
        biz_type: LedgerBizType,
        remark: str,
    ) -> int:
        """Write one ledger row per non-zero diff after whole-row overwrite (bankruptcy clear/reset)."""
        snap = before if isinstance(before, WalletSnapshot) else WalletSnapshot.from_row(before)
        target_bal = _dec(balance_target)
        items: list[tuple[LedgerWallet, Decimal, Decimal]] = [
            (LedgerWallet.BALANCE, snap.balance, target_bal),
            (LedgerWallet.FROZEN, snap.frozen_balance, _ZERO),
            (LedgerWallet.GAME, snap.game_balance, _ZERO),
            (LedgerWallet.LOAN_PRINCIPAL, snap.margin_loan_principal, _ZERO),
            (LedgerWallet.LOAN_INTEREST, snap.margin_interest_accrued, _ZERO),
        ]
        meta = LedgerMeta(biz_type=biz_type, remark=remark)

        async def _op(c: Any) -> int:
            written = 0
            for wallet, old_val, target_val in items:
                delta = target_val - old_val
                if delta == 0:
                    continue
                await self._insert_ledger(
                    c,
                    user_id=user_id,
                    wallet=wallet,
                    delta=delta,
                    balance_after=target_val,
                    meta=meta,
                    include_fee=False,
                )
                written += 1
            return written

        return await self._in_tx(conn, _op)

    # ==================== Ledger Queries & Helpers ====================

    async def select_user_for_update(self, conn: Any, user_id: int) -> Mapping[str, Any] | None:
        return await conn.fetchrow('SELECT * FROM "user" WHERE id = $1 FOR UPDATE', user_id)

    async def delete_by_user_id(self, conn: Any, user_id: int) -> str:
        return await conn.execute("DELETE FROM user_ledger WHERE user_id = $1", user_id)

    async def select_by_cursor(
        self,
        user_id: int,
        biz_type: LedgerBizType | str | None = None,
        before_id: int | None = None,
        limit: int = 30,
        *,
        conn: Any | None = None,
    ) -> list[UserLedgerDTO]:
        """Positional-compatible cursor query matching `LedgerQueryProtocol.select_by_cursor`."""
        return await self.list_by_cursor(
            user_id,
            biz_type=biz_type,
            before_id=before_id,
            limit=limit,
            conn=conn,
        )

    async def list_by_cursor(
        self,
        user_id: int,
        *,
        biz_type: LedgerBizType | str | None = None,
        before_id: int | None = None,
        limit: int = 30,
        conn: Any | None = None,
    ) -> list[UserLedgerDTO]:
        """Cursor pagination on idx_ledger_user_time (id DESC), dynamic WHERE clauses."""
        safe_limit = max(1, min(int(limit), 100))
        clauses = ["user_id = $1"]
        params: list[Any] = [user_id]
        idx = 2
        if biz_type is not None:
            bt_val = biz_type.value if isinstance(biz_type, LedgerBizType) else str(biz_type)
            clauses.append(f"biz_type = ${idx}")
            params.append(bt_val)
            idx += 1
        if before_id is not None:
            clauses.append(f"id < ${idx}")
            params.append(before_id)
            idx += 1
        params.append(safe_limit)
        sql = (
            "SELECT id, user_id, wallet, biz_type, delta, balance_after, fee, "
            "ref_type, ref_id, symbol, remark, created_at "
            f"FROM user_ledger WHERE {' AND '.join(clauses)} "
            f"ORDER BY id DESC LIMIT ${idx}"
        )
        rows = await self.db.fetch(sql, *params, conn=conn)
        out: list[UserLedgerDTO] = []
        for r in rows:
            try:
                bt = LedgerBizType(r["biz_type"])
            except ValueError:
                bt = LedgerBizType.UNKNOWN
            out.append(
                UserLedgerDTO(
                    id=int(r["id"]),
                    user_id=int(r["user_id"]),
                    wallet=LedgerWallet(r["wallet"]),
                    biz_type=bt,
                    delta=_dec(r["delta"]),
                    balance_after=_dec(r["balance_after"]),
                    fee=_dec(r["fee"]) if r["fee"] is not None else None,
                    ref_type=r["ref_type"],
                    ref_id=int(r["ref_id"]) if r["ref_id"] is not None else None,
                    symbol=r["symbol"],
                    remark=r["remark"],
                    created_at=r["created_at"],
                )
            )
        return out
