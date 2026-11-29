"""Dual-wallet transfer service (balance <-> game_balance, 1% destroyed fee, cross-margin guard)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.enums import ErrorCode, LedgerBizType
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import round2, to_decimal
from wiib_common.schemas import WalletTransferRequest
from wiib_sim.ledger.atomic_repo import AtomicLedgerRepo, LedgerMeta

logger = logging.getLogger(__name__)

AffordabilityChecker = Callable[[Any, int, Decimal], Awaitable[None]]
CrossPreviewProvider = Callable[[int, Decimal], Awaitable[dict[str, Any]]]


class WalletService:
    """Port of UserServiceImpl.transferToGame/transferToBalance + WalletController."""

    TRANSFER_FEE_RATE = Decimal("0.01")

    def __init__(
        self,
        db: Database,
        ledger_repo: AtomicLedgerRepo,
        *,
        assert_can_afford: AffordabilityChecker | None = None,
        cross_preview_provider: CrossPreviewProvider | None = None,
    ) -> None:
        self.db = db
        self.ledger = ledger_repo
        self.assert_can_afford = assert_can_afford
        self.cross_preview_provider = cross_preview_provider

    @classmethod
    def validate_and_calc_fee(cls, amount: Decimal | None) -> Decimal:
        """Require amount > 0 with at most 2 decimal places; fee = round2(amount * 0.01)."""
        if amount is None:
            raise BizException(ErrorCode.WALLET_TRANSFER_INVALID)
        amt = to_decimal(amount)
        if amt <= 0:
            raise BizException(ErrorCode.WALLET_TRANSFER_INVALID)
        scaled = amt * Decimal("100")
        if scaled != scaled.to_integral_value():
            raise BizException(ErrorCode.WALLET_TRANSFER_INVALID)
        return round2(amt * cls.TRANSFER_FEE_RATE)

    async def transfer(self, user_id: int, direction: str, amount: Decimal) -> dict[str, Decimal]:
        """Transfer between main trading balance and isolated prediction game_balance."""
        if direction not in (WalletTransferRequest.TO_GAME, WalletTransferRequest.TO_BALANCE):
            raise BizException(ErrorCode.PARAM_ERROR)

        amt = to_decimal(amount)
        fee = self.validate_and_calc_fee(amt)
        net = amt - fee

        async with self.db.transaction() as conn:
            user = await conn.fetchrow('SELECT id, is_bankrupt FROM "user" WHERE id = $1', user_id)
            if user is None:
                raise BizException(ErrorCode.USER_NOT_FOUND)
            if user["is_bankrupt"]:
                raise BizException(ErrorCode.USER_BANKRUPT)

            if direction == WalletTransferRequest.TO_GAME:
                if self.assert_can_afford is not None:
                    await self.assert_can_afford(conn, user_id, amt)
                res = await self.ledger.atomic_transfer_to_game(
                    conn,
                    user_id,
                    amt,
                    net,
                    LedgerMeta(biz_type=LedgerBizType.WALLET_TRANSFER_OUT, fee=fee),
                )
                if res is None:
                    raise BizException(ErrorCode.BALANCE_NOT_ENOUGH)
            else:
                res = await self.ledger.atomic_transfer_to_balance(
                    conn,
                    user_id,
                    amt,
                    net,
                    LedgerMeta(biz_type=LedgerBizType.WALLET_TRANSFER_IN, fee=fee),
                )
                if res is None:
                    raise BizException(ErrorCode.GAME_BALANCE_NOT_ENOUGH)

        logger.info(
            "Wallet transfer userId=%s dir=%s amount=%s fee=%s balance=%s gameBalance=%s",
            user_id,
            direction,
            amt,
            fee,
            res.balance,
            res.game_balance,
        )
        return {"balance": res.balance, "gameBalance": res.game_balance}

    async def preview(self, user_id: int, direction: str, amount: Decimal) -> dict[str, Any]:
        """Preview transfer impact on cross-margin equity & estimated liquidation prices."""
        if direction != WalletTransferRequest.TO_GAME or self.cross_preview_provider is None:
            return {"restricted": False, "allowed": True}
        return await self.cross_preview_provider(user_id, to_decimal(amount))
