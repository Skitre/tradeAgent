"""Transactional 7-table account reset & AI sub-account deletion (unlimited manual reset in local mode)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from wiib_common.db import Database
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_sim.ledger.atomic_repo import AtomicLedgerRepo
from wiib_sim.ledger.bankruptcy_service import is_trader_sub_account
from wiib_sim.ledger.trading_config import TradingConfig
from wiib_sim.spot.limit_index import LimitOrderIndex

logger = logging.getLogger(__name__)
PositionIndexHook = Callable[[Mapping[str, Any]], Awaitable[None]]


class AccountResetService:
    """Port of AccountResetService.java & AccountPurgeTx.java without weekly reset cooldown."""

    def __init__(
        self,
        db: Database,
        ledger_repo: AtomicLedgerRepo,
        limit_index: LimitOrderIndex,
        trading_config: TradingConfig,
        *,
        futures_index_unregister: PositionIndexHook | None = None,
        futures_index_register: PositionIndexHook | None = None,
        cross_index_refresh: Callable[[int], Awaitable[None]] | None = None,
        messages: MessageCatalog | None = None,
    ) -> None:
        self.db = db
        self.ledger = ledger_repo
        self.limit_index = limit_index
        self.config = trading_config
        self.futures_index_unregister = futures_index_unregister
        self.futures_index_register = futures_index_register
        self.cross_index_refresh = cross_index_refresh
        self.messages = messages or get_message_catalog()

    @staticmethod
    def assert_resettable(actual_username: str | None, confirm_username: str | None) -> None:
        if not actual_username or actual_username.startswith("quant-"):
            raise BizException(ErrorCode.RESET_NOT_ALLOWED)
        if actual_username != confirm_username:
            raise BizException(ErrorCode.RESET_NOT_ALLOWED)

    async def reset_with_guard(self, user_id: int, actual_username: str, confirm_username: str | None) -> None:
        self.assert_resettable(actual_username, confirm_username)
        await self.reset(user_id)

    async def reset(self, user_id: int) -> int:
        cleared = await self._wipe(user_id, self._purge_tx)
        logger.info("[AccountReset] Account reset userId=%s clearedPositions=%d", user_id, cleared)
        return cleared

    async def delete_quant_account(self, username: str) -> None:
        """Idempotently delete an AI Trader sub-account (`ai_trader_*` with `internal:` prefix)."""
        user = await self.db.fetchrow('SELECT * FROM "user" WHERE username = $1 LIMIT 1', username)
        if user is None:
            return
        if not is_trader_sub_account(user):
            raise BizException(
                ErrorCode.RESET_NOT_ALLOWED.code,
                self.messages.get("sim.reset.onlyQuantSubAccount", vars={"name": username}),
            )
        await self._wipe(int(user["id"]), self._delete_account_tx)
        logger.info("[AccountReset] Deleted quant sub-account username=%s userId=%s", username, user["id"])

    async def _wipe(self, user_id: int, purge_fn: Callable[[int], Awaitable[None]]) -> int:
        open_positions = await self.db.fetch(
            "SELECT * FROM futures_position WHERE user_id = $1 AND status = 'OPEN'",
            user_id,
        )
        await self._unregister_indexes(user_id, open_positions)
        try:
            await purge_fn(user_id)
        except Exception:
            if self.futures_index_register is not None:
                for pos in open_positions:
                    try:
                        await self.futures_index_register(pos)
                    except Exception as exc:
                        logger.error("[AccountReset] Failed re-registering positionId=%s err=%s", pos["id"], exc)
            if self.cross_index_refresh is not None:
                try:
                    await self.cross_index_refresh(user_id)
                except Exception as exc:
                    logger.error("[AccountReset] Failed refreshing cross index on rollback userId=%s err=%s", user_id, exc)
            raise
        if self.cross_index_refresh is not None:
            await self.cross_index_refresh(user_id)
        return len(open_positions)

    async def _unregister_indexes(self, user_id: int, open_positions: list[Mapping[str, Any]]) -> None:
        if self.futures_index_unregister is not None:
            for pos in open_positions:
                await self.futures_index_unregister(pos)

        pending_crypto = await self.db.fetch(
            "SELECT id, symbol, order_side FROM crypto_order WHERE user_id = $1 AND status = 'PENDING'",
            user_id,
        )
        for order in pending_crypto:
            await self.limit_index.remove_spot(order)

        pending_futures = await self.db.fetch(
            "SELECT id, symbol, order_side FROM futures_order WHERE user_id = $1 AND status = 'PENDING' AND order_type = 'LIMIT'",
            user_id,
        )
        for order in pending_futures:
            await self.limit_index.remove_futures(order)

    async def _purge_tx(self, user_id: int) -> None:
        initial = self.config.initial_balance
        async with self.db.transaction() as conn:
            await self.ledger.select_user_for_update(conn, user_id)
            await self._clear_7_tables(conn, user_id)
            # Preserves username, avatar, linux_do_id, and lang
            await conn.execute(
                """
                UPDATE "user"
                SET balance = $2,
                    frozen_balance = 0,
                    game_balance = 0,
                    margin_loan_principal = 0,
                    margin_interest_accrued = 0,
                    margin_interest_last_date = NULL,
                    is_bankrupt = FALSE,
                    bankrupt_count = 0,
                    bankrupt_at = NULL,
                    bankrupt_reset_date = NULL,
                    updated_at = NOW()
                WHERE id = $1
                """,
                user_id,
                initial,
            )
            await self.ledger.record_initial_grant(conn, user_id, initial)

    async def _delete_account_tx(self, user_id: int) -> None:
        async with self.db.transaction() as conn:
            await self.ledger.select_user_for_update(conn, user_id)
            await self._clear_7_tables(conn, user_id)
            await conn.execute('DELETE FROM "user" WHERE id = $1', user_id)

    @staticmethod
    async def _clear_7_tables(conn: Any, user_id: int) -> None:
        await conn.execute("DELETE FROM futures_position WHERE user_id = $1", user_id)
        await conn.execute("DELETE FROM futures_order WHERE user_id = $1", user_id)
        await conn.execute("DELETE FROM crypto_position WHERE user_id = $1", user_id)
        await conn.execute("DELETE FROM crypto_order WHERE user_id = $1", user_id)
        await conn.execute("DELETE FROM prediction_bet WHERE user_id = $1", user_id)
        await conn.execute("DELETE FROM user_asset_snapshot WHERE user_id = $1", user_id)
        await conn.execute("DELETE FROM user_ledger WHERE user_id = $1", user_id)
