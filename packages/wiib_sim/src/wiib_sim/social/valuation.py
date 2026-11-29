"""Unified asset valuation and core UserService (portfolio, admin/quant account bootstrap, prefs)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.enums import AgentLang, ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.market.symbols import round4, to_decimal
from wiib_common.redis_client import CacheService
from wiib_common.schemas import UserDTO
from wiib_sim.ledger.atomic_repo import AtomicLedgerRepo
from wiib_sim.ledger.trading_config import TradingConfig
from wiib_sim.spot.position_service import CryptoPositionService

logger = logging.getLogger(__name__)
_ZERO = Decimal("0")
_HUNDRED = Decimal("100")
WINDOW_SECONDS = 300


def _nz(val: Any) -> Decimal:
    return to_decimal(val) if val is not None else _ZERO


class AssetValuationService:
    """Port of AssetValuationService.java shared by portfolio, snapshots, and bankruptcy."""

    def __init__(
        self,
        db: Database,
        cache_service: CacheService,
        *,
        now_sec: Callable[[], int] | None = None,
    ) -> None:
        self.db = db
        self.cache = cache_service
        self._now_sec: Callable[[], int] = now_sec or (lambda: int(time.time()))

    def current_window_start(self) -> int:
        now = self._now_sec()
        return now - (now % WINDOW_SECONDS)

    async def futures_equity(self, user: Mapping[str, Any], *, conn: Any | None = None) -> Decimal:
        """balance + frozen_balance + sum(futures_position_value(open_positions))."""
        equity = _nz(user.get("balance")) + _nz(user.get("frozen_balance"))
        rows = await self.db.fetch(
            "SELECT * FROM futures_position WHERE user_id = $1 AND status = 'OPEN'",
            int(user["id"]),
            conn=conn,
        )
        for fp in rows:
            mark = await self.resolve_futures_price(str(fp["symbol"]))
            equity += self.futures_position_value(fp, mark)
        return equity

    async def resolve_futures_price(self, symbol: str) -> Decimal | None:
        """Mark price first, spot price fallback, else None."""
        sym = symbol.upper()
        mark = await self.cache.get_mark_price(sym)
        if mark is not None:
            return mark
        return await self.cache.get_crypto_price(sym)

    @staticmethod
    def futures_position_value(fp: Mapping[str, Any], mark_price: Decimal | None) -> Decimal:
        """CROSS = uPnl only; ISOLATED = margin + uPnl (or margin if mark_price is None)."""
        margin_mode = str(fp.get("margin_mode") or "ISOLATED").upper()
        if margin_mode == "CROSS":
            return AssetValuationService.futures_unrealized_pnl(fp, mark_price)
        margin = _nz(fp.get("margin"))
        if mark_price is None:
            return margin
        return margin + AssetValuationService.futures_unrealized_pnl(fp, mark_price)

    @staticmethod
    def futures_unrealized_pnl(fp: Mapping[str, Any], mark_price: Decimal | None) -> Decimal:
        if mark_price is None:
            return _ZERO
        entry = _nz(fp.get("entry_price"))
        qty = _nz(fp.get("quantity"))
        if str(fp.get("side")).upper() == "LONG":
            return (mark_price - entry) * qty
        return (entry - mark_price) * qty

    @staticmethod
    def prediction_bet_value(
        bet: Mapping[str, Any],
        bid: Decimal | None,
        current_window_start: int,
    ) -> Decimal:
        """Ended round awaiting settlement -> cost; current round -> contracts * bid (0 if no bid)."""
        if int(bet["window_start"]) != current_window_start:
            return _nz(bet.get("cost"))
        if bid is None:
            return _ZERO
        return _nz(bet.get("contracts")) * bid

    async def prediction_market_value(self, user_id: int, *, conn: Any | None = None) -> Decimal:
        bets = await self.db.fetch(
            "SELECT * FROM prediction_bet WHERE user_id = $1 AND status = 'ACTIVE'",
            user_id,
            conn=conn,
        )
        return await self.prediction_market_value_for_bets(bets, {})

    async def prediction_market_value_for_bets(
        self,
        bets: Sequence[Mapping[str, Any]] | None,
        bid_by_side: dict[str, Decimal | None],
    ) -> Decimal:
        if not bets:
            return _ZERO
        ws = self.current_window_start()
        total = _ZERO
        for bet in bets:
            side = str(bet["side"])
            if side not in bid_by_side:
                bid_by_side[side] = await self.cache.get_prediction_bid(ws, side)
            total += self.prediction_bet_value(bet, bid_by_side[side], ws)
        return total


class UserService:
    """Port of UserServiceImpl.java (lookup, admin/quant bootstrap, portfolio valuation, user prefs)."""

    def __init__(
        self,
        db: Database,
        ledger_repo: AtomicLedgerRepo,
        position_service: CryptoPositionService,
        valuation_service: AssetValuationService,
        trading_config: TradingConfig,
        messages: MessageCatalog | None = None,
    ) -> None:
        self.db = db
        self.ledger = ledger_repo
        self.positions = position_service
        self.valuation = valuation_service
        self.config = trading_config
        self.messages = messages or get_message_catalog()

    async def get_by_id(self, user_id: int, *, conn: Any | None = None) -> Mapping[str, Any] | None:
        return await self.db.fetchrow('SELECT * FROM "user" WHERE id = $1', user_id, conn=conn)

    async def find_by_linuxdo_id(self, linux_do_id: str, *, conn: Any | None = None) -> Mapping[str, Any] | None:
        return await self.db.fetchrow('SELECT * FROM "user" WHERE linux_do_id = $1', linux_do_id, conn=conn)

    async def find_by_username(self, username: str, *, conn: Any | None = None) -> Mapping[str, Any] | None:
        return await self.db.fetchrow('SELECT * FROM "user" WHERE username = $1', username, conn=conn)

    async def list_all_users(self, *, conn: Any | None = None) -> list[Mapping[str, Any]]:
        return await self.db.fetch('SELECT * FROM "user" ORDER BY id', conn=conn)

    async def ensure_admin_user(self) -> bool:
        """Idempotently ensure user id=1 ('admin', linux_do_id='local-admin') exists; returns True if inserted."""
        initial = self.config.initial_balance
        async with self.db.transaction() as conn:
            inserted = await conn.fetchrow(
                """
                INSERT INTO "user" (id, linux_do_id, username, balance)
                VALUES (1, 'local-admin', 'admin', $1)
                ON CONFLICT (id) DO NOTHING
                RETURNING id
                """,
                initial,
            )
            await conn.execute(
                "SELECT setval(pg_get_serial_sequence('\"user\"', 'id'), (SELECT COALESCE(MAX(id), 1) FROM \"user\"))"
            )
            if inserted is not None:
                await self.ledger.record_initial_grant(conn, 1, initial)
                return True
            return False

    async def ensure_quant_account(self, username: str, initial_balance: Decimal) -> Mapping[str, Any]:
        """Idempotently create or return an internal quant/AI trader account."""
        init_bal = to_decimal(initial_balance)
        async with self.db.transaction() as conn:
            existing = await conn.fetchrow('SELECT * FROM "user" WHERE username = $1 LIMIT 1', username)
            if existing is not None:
                linux_do_id = existing.get("linux_do_id")
                if not isinstance(linux_do_id, str) or not linux_do_id.startswith("internal:"):
                    raise BizException(
                        ErrorCode.PARAM_ERROR.code,
                        self.messages.get("sim.quantAccount.nameTaken", vars={"name": username}),
                    )
                return existing

            # Reserve id=1 exclusively for the local admin user ('local-admin')
            # so internal quant/AI sub-accounts never steal id=1 on cold start.
            max_id = await conn.fetchval('SELECT COALESCE(MAX(id), 0) FROM "user"')
            if not max_id:
                await conn.execute(
                    "SELECT setval(pg_get_serial_sequence('\"user\"', 'id'), 1, true)"
                )

            created = await conn.fetchrow(
                """
                INSERT INTO "user" (username, linux_do_id, balance, frozen_balance, is_bankrupt, bankrupt_count)
                VALUES ($1, $2, $3, 0, FALSE, 0)
                RETURNING *
                """,
                username,
                f"internal:{username}",
                init_bal,
            )
            assert created is not None
            await self.ledger.record_initial_grant(conn, int(created["id"]), init_bal)
            logger.info("Created quant account username=%s userId=%s balance=%s", username, created["id"], init_bal)
            return created

    async def delete_quant_account(self, username: str) -> None:
        """Idempotently delete an internal `ai_trader_*` / `internal:*` sub-account."""
        async with self.db.transaction() as conn:
            existing = await conn.fetchrow('SELECT * FROM "user" WHERE username = $1 LIMIT 1', username)
            if existing is None:
                return
            linux_do_id = existing.get("linux_do_id")
            if not isinstance(linux_do_id, str) or not linux_do_id.startswith("internal:"):
                raise BizException(ErrorCode.FORBIDDEN)
            uid = int(existing["id"])
            for sql in (
                "DELETE FROM futures_order WHERE user_id = $1",
                "DELETE FROM futures_position WHERE user_id = $1",
                "DELETE FROM crypto_order WHERE user_id = $1",
                "DELETE FROM crypto_position WHERE user_id = $1",
                "DELETE FROM prediction_bet WHERE user_id = $1",
                "DELETE FROM user_ledger WHERE user_id = $1",
                "DELETE FROM user_asset_snapshot WHERE user_id = $1",
                "DELETE FROM notification WHERE user_id = $1",
                'DELETE FROM "user" WHERE id = $1',
            ):
                await conn.execute(sql, uid)
            logger.info("Deleted internal quant account username=%s userId=%s", username, uid)

    async def futures_equity(self, user_id: int, balance: Decimal, frozen_balance: Decimal) -> Decimal:
        """Compute futures equity for `UserAccountHookProtocol`."""
        return await self.valuation.futures_equity(
            {"id": user_id, "balance": balance, "frozen_balance": frozen_balance}
        )

    async def get_user_portfolio(self, user_id: int) -> UserDTO:
        user = await self.get_by_id(user_id)
        if user is None:
            raise BizException(ErrorCode.USER_NOT_FOUND)

        market_value = await self.positions.calculate_crypto_market_value(user_id)
        balance = _nz(user.get("balance"))
        frozen = _nz(user.get("frozen_balance"))
        game_bal = _nz(user.get("game_balance"))
        loan_prin = _nz(user.get("margin_loan_principal"))
        loan_int = _nz(user.get("margin_interest_accrued"))

        futures_rows = await self.db.fetch(
            "SELECT * FROM futures_position WHERE user_id = $1 AND status = 'OPEN'",
            user_id,
        )
        futures_value = _ZERO
        for fp in futures_rows:
            mark = await self.valuation.resolve_futures_price(str(fp["symbol"]))
            futures_value += AssetValuationService.futures_position_value(fp, mark)

        prediction_value = await self.valuation.prediction_market_value(user_id)

        total_assets = (
            balance
            + frozen
            + game_bal
            + market_value
            + futures_value
            + prediction_value
            - loan_prin
            - loan_int
        )
        initial = self.config.initial_balance
        profit = total_assets - initial
        profit_pct = round4(profit / initial) * _HUNDRED if initial > 0 else _ZERO

        return UserDTO(
            id=int(user["id"]),
            username=str(user["username"]),
            avatar=user.get("avatar"),
            balance=balance,
            frozen_balance=frozen,
            game_balance=game_bal,
            position_market_value=market_value,
            margin_loan_principal=loan_prin,
            margin_interest_accrued=loan_int,
            bankrupt=bool(user.get("is_bankrupt")),
            bankrupt_count=int(user.get("bankrupt_count") or 0),
            bankrupt_reset_date=user.get("bankrupt_reset_date"),
            total_assets=total_assets,
            profit=profit,
            profit_pct=profit_pct,
        )

    async def get_lang(self, user_id: int) -> str:
        user = await self.get_by_id(user_id)
        if user is None:
            raise BizException(ErrorCode.USER_NOT_FOUND)
        return AgentLang.of(user.get("lang")).value

    async def set_lang(self, user_id: int, lang: str | None) -> None:
        parsed = AgentLang.find(lang)
        if parsed is None:
            raise BizException(ErrorCode.PARAM_ERROR)
        await self.db.execute(
            'UPDATE "user" SET lang = $2, updated_at = NOW() WHERE id = $1',
            user_id,
            parsed.value,
        )
