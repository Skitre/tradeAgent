"""BTC 5-minute prediction market service (game_balance isolated, dynamic taker fee, TWAP settlement)."""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable, Mapping
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.enums import ErrorCode, LedgerBizType
from wiib_common.exceptions import BizException
from wiib_common.market.polymarket import PolymarketPriceClient
from wiib_common.market.symbols import PredictionFee, round2, round4, round4_down, to_decimal
from wiib_common.redis_client import CacheService, MarketBroadcaster, RedisLockUtil
from wiib_common.schemas import (
    PageResult,
    PredictionBetLiveResponse,
    PredictionBetResponse,
    PredictionBuyRequest,
    PredictionPnlResponse,
    PredictionRoundResponse,
)
from wiib_sim.ledger.atomic_repo import AtomicLedgerRepo, LedgerMeta

logger = logging.getLogger(__name__)
_ZERO = Decimal("0")
_HUNDRED = Decimal("100")


def _affected_rows(status: str) -> int:
    try:
        return int(status.split()[-1])
    except Exception:
        return 0


class PredictionService:
    """Port of PredictionServiceImpl.java for BTC 5-minute Polymarket prediction markets."""

    MIN_AMOUNT = Decimal("1")
    MAX_AMOUNT = Decimal("10000")
    WINDOW_SECONDS = 300
    VOID_AFTER_SECONDS = 3600

    def __init__(
        self,
        db: Database,
        ledger_repo: AtomicLedgerRepo,
        cache_service: CacheService,
        redis_lock: RedisLockUtil,
        broadcaster: MarketBroadcaster,
        price_client: PolymarketPriceClient | None = None,
        *,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.db = db
        self.ledger = ledger_repo
        self.cache = cache_service
        self.redis_lock = redis_lock
        self.broadcaster = broadcaster
        self.price_client = price_client
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))

    # ==================== Window Helpers ====================

    def _now_sec(self) -> int:
        return self._now_ms() // 1000

    def current_window_start(self) -> int:
        now = self._now_sec()
        return now - (now % self.WINDOW_SECONDS)

    def previous_window_start(self) -> int:
        return self.current_window_start() - self.WINDOW_SECONDS

    def remaining_seconds(self) -> int:
        now = self._now_sec()
        return self.WINDOW_SECONDS - (now % self.WINDOW_SECONDS)

    # ==================== DTO Builders ====================

    async def _to_round_response(self, row: Mapping[str, Any] | None) -> PredictionRoundResponse:
        if row is None:
            resp = PredictionRoundResponse(
                window_start=self.current_window_start(),
                status="OPEN",
            )
        else:
            resp = PredictionRoundResponse(
                id=int(row["id"]) if row.get("id") is not None else None,
                window_start=int(row["window_start"]),
                start_price=to_decimal(row["start_price"]) if row.get("start_price") is not None else None,
                end_price=to_decimal(row["end_price"]) if row.get("end_price") is not None else None,
                outcome=row.get("outcome"),
                status=str(row["status"]),
            )
        await self._fill_official_time(resp)
        return resp

    async def _fill_official_time(self, resp: PredictionRoundResponse) -> None:
        server_now_ms = self._now_ms()
        resp.server_time_ms = server_now_ms
        official = await self.cache.get_prediction_official_window(resp.window_start)
        if official is not None:
            official_now_ms = official.reference_now_ms + max(0, server_now_ms - official.reference_local_time_ms)
            resp.official_now_time_ms = official_now_ms
            resp.official_start_time_ms = official.start_time_ms
            resp.official_end_time_ms = official.end_time_ms
            remaining_ms = max(0, official.end_time_ms - official_now_ms)
            resp.remaining_seconds = math.ceil(remaining_ms / 1000.0)
            return
        resp.remaining_seconds = self.remaining_seconds()

    async def _to_bet_response(self, row: Mapping[str, Any]) -> PredictionBetResponse:
        ws = int(row["window_start"])
        contracts = to_decimal(row["contracts"])
        current_value: Decimal | None = None
        if row["status"] == "ACTIVE" and ws == self.current_window_start():
            bid = await self.cache.get_prediction_bid(ws, str(row["side"]))
            if bid is not None:
                current_value = round4(contracts * bid)
        return PredictionBetResponse(
            id=int(row["id"]),
            round_id=int(row["round_id"]),
            window_start=ws,
            side=str(row["side"]),
            contracts=contracts,
            cost=to_decimal(row["cost"]),
            avg_price=to_decimal(row["avg_price"]),
            payout=to_decimal(row["payout"]) if row.get("payout") is not None else None,
            current_value=current_value,
            status=str(row["status"]),
            created_at=row.get("created_at"),
        )

    # ==================== Public User Operations ====================

    async def get_current_round(self) -> PredictionRoundResponse:
        ws = self.current_window_start()
        row = await self.db.fetchrow("SELECT * FROM prediction_round WHERE window_start = $1", ws)
        if row is None:
            await self.db.execute(
                """
                INSERT INTO prediction_round (window_start, start_price, status, created_at, updated_at)
                VALUES ($1, $2, 'OPEN', NOW(), NOW())
                ON CONFLICT (window_start) DO NOTHING
                """,
                ws,
                None,
            )
            row = await self.db.fetchrow("SELECT * FROM prediction_round WHERE window_start = $1", ws)
        return await self._to_round_response(row)

    async def buy(self, user_id: int, req: PredictionBuyRequest) -> PredictionBetResponse:
        side = req.side.upper() if req.side else ""
        if side not in ("UP", "DOWN"):
            raise BizException(ErrorCode.PARAM_ERROR)
        amount = to_decimal(req.amount) if req.amount is not None else None
        if amount is None or amount < self.MIN_AMOUNT or amount > self.MAX_AMOUNT:
            raise BizException(ErrorCode.PREDICTION_AMOUNT_INVALID)

        ws = self.current_window_start()
        price = await self.cache.get_prediction_ask(ws, side)
        if price is None or price <= 0:
            raise BizException(ErrorCode.PREDICTION_PRICE_UNAVAILABLE)

        lock_key = f"prediction:buy:{ws}:{user_id}"
        async with self.redis_lock.lock(lock_key, lock_timeout_sec=10, wait_timeout_ms=3000):
            async with self.db.transaction() as conn:
                round_row = await conn.fetchrow("SELECT * FROM prediction_round WHERE window_start = $1", ws)
                if round_row is None or round_row["status"] != "OPEN":
                    raise BizException(ErrorCode.PREDICTION_ROUND_LOCKED)

                contracts = round4_down(amount / price)
                cost = round4(contracts * price)
                commission = PredictionFee.commission(contracts, price)
                total_deduct = cost + commission

                bet_row = await conn.fetchrow(
                    """
                    INSERT INTO prediction_bet (
                        user_id, round_id, side, contracts, cost, buy_fee, avg_price, window_start, status
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, 'ACTIVE')
                    RETURNING *
                    """,
                    user_id,
                    int(round_row["id"]),
                    side,
                    contracts,
                    cost,
                    commission,
                    price,
                    ws,
                )
                assert bet_row is not None

                after_game = await self.ledger.atomic_deduct_game_balance(
                    conn,
                    user_id,
                    total_deduct,
                    LedgerMeta(
                        biz_type=LedgerBizType.PREDICTION_BUY,
                        ref_type="PREDICTION_BET",
                        ref_id=int(bet_row["id"]),
                        fee=commission,
                    ),
                )
                if after_game is None:
                    exists = await conn.fetchval('SELECT EXISTS(SELECT 1 FROM "user" WHERE id = $1)', user_id)
                    if not exists:
                        raise BizException(ErrorCode.USER_NOT_FOUND)
                    raise BizException(ErrorCode.GAME_BALANCE_NOT_ENOUGH)

            resp = await self._to_bet_response(bet_row)
            await self._broadcast_activity(user_id, side, resp.cost)
            return resp

    async def sell(
        self,
        user_id: int,
        bet_id: int,
        contracts: Decimal | None = None,
    ) -> PredictionBetResponse:
        lock_key = f"prediction:sell:{bet_id}"
        async with self.redis_lock.lock(lock_key, lock_timeout_sec=10, wait_timeout_ms=3000):
            async with self.db.transaction() as conn:
                bet = await conn.fetchrow("SELECT * FROM prediction_bet WHERE id = $1", bet_id)
                if bet is None or int(bet["user_id"]) != user_id or bet["status"] != "ACTIVE":
                    raise BizException(ErrorCode.PREDICTION_BET_NOT_FOUND)

                round_row = await conn.fetchrow("SELECT * FROM prediction_round WHERE id = $1", int(bet["round_id"]))
                if (
                    round_row is None
                    or round_row["status"] != "OPEN"
                    or int(round_row["window_start"]) != self.current_window_start()
                ):
                    raise BizException(ErrorCode.PREDICTION_ROUND_LOCKED)

                ws = int(round_row["window_start"])
                current_price = await self.cache.get_prediction_bid(ws, str(bet["side"]))
                if current_price is None or current_price <= 0:
                    raise BizException(ErrorCode.PREDICTION_PRICE_UNAVAILABLE)

                bet_contracts = to_decimal(bet["contracts"])
                bet_cost = to_decimal(bet["cost"])
                bet_buy_fee = to_decimal(bet["buy_fee"])

                sell_contracts = bet_contracts if contracts is None else round4(to_decimal(contracts))
                if sell_contracts <= 0 or sell_contracts > bet_contracts:
                    raise BizException(ErrorCode.PARAM_ERROR)

                revenue = round4(sell_contracts * current_price)
                commission = PredictionFee.commission(sell_contracts, current_price)
                net_revenue = revenue - commission

                full_sell = sell_contracts == bet_contracts
                if full_sell:
                    status = await conn.execute(
                        """
                        UPDATE prediction_bet
                        SET status = 'SOLD', payout = $2, updated_at = NOW()
                        WHERE id = $1 AND status = 'ACTIVE'
                        """,
                        bet_id,
                        net_revenue,
                    )
                    if _affected_rows(status) == 0:
                        raise BizException(ErrorCode.PREDICTION_BET_NOT_FOUND)
                    result_row: dict[str, Any] = dict(bet)
                    result_row["status"] = "SOLD"
                    result_row["payout"] = net_revenue
                    ref_bet_id = bet_id
                else:
                    sold_cost = round4(bet_cost * sell_contracts / bet_contracts)
                    sold_buy_fee = round4(bet_buy_fee * sell_contracts / bet_contracts)
                    status = await conn.execute(
                        """
                        UPDATE prediction_bet
                        SET contracts = contracts - $2,
                            cost = cost - $3,
                            buy_fee = buy_fee - $4,
                            updated_at = NOW()
                        WHERE id = $1 AND status = 'ACTIVE'
                          AND contracts >= $2 AND cost >= $3
                        """,
                        bet_id,
                        sell_contracts,
                        sold_cost,
                        sold_buy_fee,
                    )
                    if _affected_rows(status) == 0:
                        raise BizException(ErrorCode.PREDICTION_BET_NOT_FOUND)

                    sold_avg = round4(sold_cost / sell_contracts)
                    inserted = await conn.fetchrow(
                        """
                        INSERT INTO prediction_bet (
                            user_id, round_id, side, contracts, cost, buy_fee, avg_price, payout, window_start, status
                        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'SOLD')
                        RETURNING *
                        """,
                        user_id,
                        int(bet["round_id"]),
                        str(bet["side"]),
                        sell_contracts,
                        sold_cost,
                        sold_buy_fee,
                        sold_avg,
                        net_revenue,
                        int(bet["window_start"]),
                    )
                    assert inserted is not None
                    result_row = dict(inserted)
                    ref_bet_id = int(inserted["id"])

                after_game = await self.ledger.atomic_update_game_balance(
                    conn,
                    user_id,
                    net_revenue,
                    LedgerMeta(
                        biz_type=LedgerBizType.PREDICTION_SELL,
                        ref_type="PREDICTION_BET",
                        ref_id=ref_bet_id,
                        fee=commission,
                    ),
                )
                if after_game is None:
                    raise BizException(ErrorCode.USER_NOT_FOUND)

            return await self._to_bet_response(result_row)

    async def get_user_bets(
        self,
        user_id: int,
        page_num: int = 1,
        page_size: int = 10,
    ) -> PageResult[PredictionBetResponse]:
        safe_num = max(int(page_num), 1)
        safe_size = max(1, min(int(page_size), 100))
        offset = (safe_num - 1) * safe_size
        total = int(await self.db.fetchval("SELECT COUNT(*) FROM prediction_bet WHERE user_id = $1", user_id) or 0)
        rows = await self.db.fetch(
            "SELECT * FROM prediction_bet WHERE user_id = $1 ORDER BY created_at DESC LIMIT $2 OFFSET $3",
            user_id,
            safe_size,
            offset,
        )
        records = [await self._to_bet_response(r) for r in rows]
        return PageResult.of(records, total, safe_num, safe_size)

    async def get_settled_rounds(
        self,
        page_num: int = 1,
        page_size: int = 10,
    ) -> PageResult[PredictionRoundResponse]:
        safe_num = max(int(page_num), 1)
        safe_size = max(1, min(int(page_size), 100))
        offset = (safe_num - 1) * safe_size
        total = int(
            await self.db.fetchval("SELECT COUNT(*) FROM prediction_round WHERE status = 'SETTLED'") or 0
        )
        rows = await self.db.fetch(
            "SELECT * FROM prediction_round WHERE status = 'SETTLED' ORDER BY window_start DESC LIMIT $1 OFFSET $2",
            safe_size,
            offset,
        )
        records = [await self._to_round_response(r) for r in rows]
        return PageResult.of(records, total, safe_num, safe_size)

    async def get_live_activity(self) -> list[PredictionBetLiveResponse]:
        bets = await self.db.fetch("SELECT * FROM prediction_bet ORDER BY created_at DESC LIMIT 20")
        if not bets:
            return []
        user_ids = list({int(b["user_id"]) for b in bets})
        users = await self.db.fetch('SELECT id, username FROM "user" WHERE id = ANY($1::bigint[])', user_ids)
        user_map = {int(u["id"]): u for u in users}
        out: list[PredictionBetLiveResponse] = []
        for bet in bets:
            u = user_map.get(int(bet["user_id"]))
            if u is None:
                continue
            out.append(
                PredictionBetLiveResponse(
                    username=str(u["username"]),
                    avatar=None,
                    side=str(bet["side"]),
                    amount=to_decimal(bet["cost"]),
                    created_at=bet.get("created_at"),
                )
            )
        return out

    async def get_user_pnl(self, user_id: int) -> PredictionPnlResponse:
        bets = await self.db.fetch("SELECT * FROM prediction_bet WHERE user_id = $1", user_id)
        ws = self.current_window_start()
        total = won = lost = active = settled = 0
        total_cost = realized_pnl = active_cost = active_buy_fee = active_value = _ZERO

        for bet in bets:
            total += 1
            cost = to_decimal(bet["cost"])
            buy_fee = to_decimal(bet["buy_fee"])
            total_cost += cost
            status = str(bet["status"])
            if status == "ACTIVE":
                active += 1
                active_cost += cost
                active_buy_fee += buy_fee
                if int(bet["window_start"]) != ws:
                    val = cost
                else:
                    bid = await self.cache.get_prediction_bid(ws, str(bet["side"]))
                    val = _ZERO if bid is None else to_decimal(bet["contracts"]) * bid
                active_value += round4(val)
                continue

            payout = to_decimal(bet["payout"]) if bet.get("payout") is not None else _ZERO
            realized_pnl += payout - cost - buy_fee
            if status == "WON":
                won += 1
                settled += 1
            elif status == "LOST":
                lost += 1
                settled += 1
            elif status in ("DRAW", "SOLD"):
                settled += 1

        unrealized_pnl = active_value - active_cost - active_buy_fee
        total_pnl = realized_pnl + unrealized_pnl
        win_rate = (
            round2(round4(Decimal(won) / Decimal(settled)) * _HUNDRED)
            if settled > 0
            else _ZERO
        )
        return PredictionPnlResponse(
            total_bets=total,
            active_bets=active,
            won_bets=won,
            lost_bets=lost,
            total_cost=round2(total_cost),
            realized_pnl=round2(realized_pnl),
            active_cost=round2(active_cost),
            active_value=round2(active_value),
            total_pnl=round2(total_pnl),
            win_rate=win_rate,
        )

    async def get_price_history(self) -> list[dict[str, Any]]:
        from_ms = self._now_ms() - self.WINDOW_SECONDS * 1000
        return await self.cache.get_btc_twap_history(from_ms)

    # ==================== Lifecycle / Stream / Sweeper ====================

    async def create_new_round(self, window_start: int | None = None) -> PredictionRoundResponse | None:
        ws = window_start if window_start is not None else self.current_window_start()
        start_price = await self.cache.get_polymarket_open_price(ws)
        await self.db.execute(
            """
            INSERT INTO prediction_round (window_start, start_price, status, created_at, updated_at)
            VALUES ($1, $2, 'OPEN', NOW(), NOW())
            ON CONFLICT (window_start) DO NOTHING
            """,
            ws,
            start_price,
        )
        row = await self.db.fetchrow("SELECT * FROM prediction_round WHERE window_start = $1", ws)
        if row is not None:
            resp = await self._to_round_response(row)
            await self._broadcast_round(resp)
            return resp
        return None

    async def lock_round(self, window_start: int) -> PredictionRoundResponse | None:
        status = await self.db.execute(
            "UPDATE prediction_round SET status = 'LOCKED', updated_at = NOW() "
            "WHERE window_start = $1 AND status = 'OPEN'",
            window_start,
        )
        if _affected_rows(status) > 0:
            row = await self.db.fetchrow("SELECT * FROM prediction_round WHERE window_start = $1", window_start)
            if row is not None:
                resp = await self._to_round_response(row)
                await self._broadcast_round(resp)
                return resp
        return None

    async def sync_open_price(self, window_start: int | None = None) -> PredictionRoundResponse | None:
        ws = window_start if window_start is not None else self.current_window_start()
        open_price = await self.cache.get_polymarket_open_price(ws)
        if open_price is None:
            return None
        row = await self.db.fetchrow("SELECT * FROM prediction_round WHERE window_start = $1", ws)
        if row is None or row["status"] != "OPEN":
            return None
        if row.get("start_price") is not None and to_decimal(row["start_price"]) == open_price:
            return None

        status = await self.db.execute(
            "UPDATE prediction_round SET start_price = $2, updated_at = NOW() "
            "WHERE window_start = $1 AND status = 'OPEN'",
            ws,
            open_price,
        )
        if _affected_rows(status) > 0:
            updated = dict(row)
            updated["start_price"] = open_price
            resp = await self._to_round_response(updated)
            await self._broadcast_round(resp)
            return resp
        return None

    async def settle_round(self, window_start: int) -> PredictionRoundResponse | None:
        lock_key = f"prediction:settle:{window_start}"
        lock_token = await self.redis_lock.try_lock(lock_key, timeout_sec=60)
        if lock_token is None:
            return None
        try:
            settled_row = await self._do_settle(window_start)
        finally:
            await self.redis_lock.unlock(lock_key, lock_token)

        if settled_row is not None:
            resp = await self._to_round_response(settled_row)
            await self._broadcast_round(resp)
            return resp
        return None

    async def _do_settle(self, window_start: int) -> dict[str, Any] | None:
        round_row = await self.db.fetchrow("SELECT * FROM prediction_round WHERE window_start = $1", window_start)
        if round_row is None or round_row["status"] != "LOCKED":
            return None

        end_price = await self.cache.get_polymarket_close_price(window_start)
        start_price = (
            to_decimal(round_row["start_price"])
            if round_row.get("start_price") is not None
            else await self.cache.get_polymarket_open_price(window_start)
        )

        # Fetch missing prices from Polymarket REST OUTSIDE DB transaction
        if (start_price is None or end_price is None) and self.price_client is not None:
            fetched = await self.price_client.fetch_crypto_price(window_start)
            if fetched is not None:
                if start_price is None and fetched.open_price is not None:
                    start_price = fetched.open_price
                    await self.cache.put_polymarket_open_price(window_start, start_price)
                if end_price is None and fetched.completed and fetched.close_price is not None:
                    end_price = fetched.close_price
                    await self.cache.put_polymarket_close_price(window_start, end_price)

        if start_price is None or end_price is None:
            return await self._void_round(round_row, window_start)
        return await self._settle_with_price(round_row, window_start, start_price, end_price)

    async def _settle_with_price(
        self,
        round_row: Mapping[str, Any],
        window_start: int,
        start_price: Decimal,
        end_price: Decimal,
    ) -> dict[str, Any] | None:
        round_id = int(round_row["id"])
        # Exact tie resolves UP (Polymarket 60s Chainlink TWAP rule)
        outcome = "UP" if end_price >= start_price else "DOWN"
        losing_side = "DOWN" if outcome == "UP" else "UP"

        async with self.db.transaction() as conn:
            if round_row.get("start_price") is None:
                await conn.execute(
                    "UPDATE prediction_round SET start_price = $2, updated_at = NOW() "
                    "WHERE id = $1 AND start_price IS NULL",
                    round_id,
                    start_price,
                )

            status = await conn.execute(
                """
                UPDATE prediction_round
                SET status = 'SETTLED', end_price = $2, outcome = $3, updated_at = NOW()
                WHERE id = $1 AND status = 'LOCKED'
                """,
                round_id,
                end_price,
                outcome,
            )
            if _affected_rows(status) == 0:
                return None

            await conn.execute(
                """
                UPDATE prediction_bet
                SET status = 'WON', payout = contracts, updated_at = NOW()
                WHERE round_id = $1 AND side = $2 AND status = 'ACTIVE'
                """,
                round_id,
                outcome,
            )
            await conn.execute(
                """
                UPDATE prediction_bet
                SET status = 'LOST', payout = 0, updated_at = NOW()
                WHERE round_id = $1 AND side = $2 AND status = 'ACTIVE'
                """,
                round_id,
                losing_side,
            )

            won_bets = await conn.fetch(
                "SELECT * FROM prediction_bet WHERE round_id = $1 AND status = 'WON' ORDER BY id",
                round_id,
            )
            for bet in won_bets:
                credited = await self.ledger.atomic_add_game_balance(
                    conn,
                    int(bet["user_id"]),
                    to_decimal(bet["contracts"]),
                    LedgerMeta(
                        biz_type=LedgerBizType.PREDICTION_SETTLE,
                        ref_type="PREDICTION_BET",
                        ref_id=int(bet["id"]),
                    ),
                )
                if credited is None:
                    raise BizException(ErrorCode.USER_NOT_FOUND)

        updated = dict(round_row)
        updated["start_price"] = start_price
        updated["end_price"] = end_price
        updated["outcome"] = outcome
        updated["status"] = "SETTLED"
        logger.info("Prediction round settled windowStart=%s start=%s end=%s outcome=%s", window_start, start_price, end_price, outcome)
        return updated

    async def _void_round(self, round_row: Mapping[str, Any], window_start: int) -> dict[str, Any] | None:
        round_id = int(round_row["id"])
        active_count = int(
            await self.db.fetchval(
                "SELECT COUNT(*) FROM prediction_bet WHERE round_id = $1 AND status = 'ACTIVE'",
                round_id,
            )
            or 0
        )
        age_sec = self._now_sec() - window_start
        wait_sec = self.VOID_AFTER_SECONDS if active_count > 0 else 2 * self.WINDOW_SECONDS
        if age_sec < wait_sec:
            logger.warning("[Prediction] Missing price, deferring void windowStart=%s activeBets=%d", window_start, active_count)
            return None

        async with self.db.transaction() as conn:
            status = await conn.execute(
                """
                UPDATE prediction_round
                SET status = 'SETTLED', outcome = 'VOID', updated_at = NOW()
                WHERE id = $1 AND status = 'LOCKED'
                """,
                round_id,
            )
            if _affected_rows(status) == 0:
                return None

            await conn.execute(
                """
                UPDATE prediction_bet
                SET status = 'DRAW', payout = cost, updated_at = NOW()
                WHERE round_id = $1 AND status = 'ACTIVE'
                """,
                round_id,
            )
            refund_bets = await conn.fetch(
                "SELECT * FROM prediction_bet WHERE round_id = $1 AND status = 'DRAW' ORDER BY id",
                round_id,
            )
            # Refund cost ONLY (excludes buy_fee)
            for bet in refund_bets:
                credited = await self.ledger.atomic_add_game_balance(
                    conn,
                    int(bet["user_id"]),
                    to_decimal(bet["cost"]),
                    LedgerMeta(
                        biz_type=LedgerBizType.PREDICTION_REFUND,
                        ref_type="PREDICTION_BET",
                        ref_id=int(bet["id"]),
                    ),
                )
                if credited is None:
                    raise BizException(ErrorCode.USER_NOT_FOUND)

        updated = dict(round_row)
        updated["outcome"] = "VOID"
        updated["status"] = "SETTLED"
        logger.warning("[Prediction] Voided round windowStart=%s activeBets=%d", window_start, active_count)
        return updated

    async def sweep_stuck_rounds(self) -> int:
        stale_before = self.previous_window_start()
        rounds = await self.db.fetch(
            "SELECT * FROM prediction_round WHERE status IN ('OPEN', 'LOCKED') AND window_start < $1 ORDER BY window_start",
            stale_before,
        )
        handled = 0
        for r in rounds:
            ws = int(r["window_start"])
            if r["status"] == "OPEN":
                await self.lock_round(ws)
            if await self.settle_round(ws) is not None:
                handled += 1
        return handled

    # ==================== Broadcasts ====================

    async def _broadcast_round(self, resp: PredictionRoundResponse) -> None:
        try:
            payload: dict[str, Any] = {"windowStart": resp.window_start, "status": resp.status, "remainingSeconds": resp.remaining_seconds}
            if resp.id is not None:
                payload["id"] = resp.id
            if resp.start_price is not None:
                payload["startPrice"] = format(resp.start_price, "f")
            if resp.end_price is not None:
                payload["endPrice"] = format(resp.end_price, "f")
            if resp.outcome is not None:
                payload["outcome"] = resp.outcome
            if resp.server_time_ms is not None:
                payload["serverTimeMs"] = resp.server_time_ms
            if resp.official_now_time_ms is not None:
                payload["officialNowTimeMs"] = resp.official_now_time_ms
            if resp.official_start_time_ms is not None:
                payload["officialStartTimeMs"] = resp.official_start_time_ms
            if resp.official_end_time_ms is not None:
                payload["officialEndTimeMs"] = resp.official_end_time_ms
            await self.broadcaster.broadcast_prediction("round", json.dumps(payload, separators=(",", ":")))
        except Exception as exc:
            logger.warning("Failed to broadcast prediction round update: %s", exc)

    async def _broadcast_activity(self, user_id: int, side: str, cost: Decimal) -> None:
        try:
            user = await self.db.fetchrow('SELECT username FROM "user" WHERE id = $1', user_id)
            if user is None:
                return
            payload = {
                "username": str(user["username"]),
                "side": side,
                "amount": float(round2(cost)),
                "source": "local",
                "ts": self._now_ms(),
            }
            await self.broadcaster.broadcast_prediction("activity", json.dumps(payload, separators=(",", ":")))
        except Exception as exc:
            logger.warning("Failed to broadcast prediction activity: %s", exc)
