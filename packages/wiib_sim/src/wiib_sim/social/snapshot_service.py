"""4-category daily asset snapshots, strict consecutive-day monthly grid, and personal category PnL."""

from __future__ import annotations

import asyncio
import calendar
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import COMMODITY_SYMBOLS, TRADFI_SYMBOLS, round2, round4, to_decimal
from wiib_common.schemas import AssetSnapshotDTO, CategoryAveragesDTO
from wiib_sim.ledger.trading_config import TradingConfig
from wiib_sim.social.valuation import AssetValuationService
from wiib_sim.spot.position_service import CryptoPositionService

logger = logging.getLogger(__name__)
_ZERO = Decimal("0")
_HUNDRED = Decimal("100")


def _nz(val: Any) -> Decimal:
    return to_decimal(val) if val is not None else _ZERO


@dataclass(frozen=True, slots=True)
class CategorySets:
    """Symbol -> 4-category PnL bucket classifier (bstock / commodity / crypto)."""

    bstock: frozenset[str]
    commodity: frozenset[str]
    tradfi: frozenset[str]

    def classify(self, symbol: str) -> str:
        sym = symbol.upper()
        if sym in self.bstock or sym in self.tradfi:
            return "bstock"
        if sym in self.commodity:
            return "commodity"
        return "crypto"


class _BoundedTTLCache[K, V]:
    def __init__(self, *, max_size: int, ttl_sec: float) -> None:
        self._max_size = max_size
        self._ttl_sec = ttl_sec
        self._store: OrderedDict[K, tuple[float, V]] = OrderedDict()

    def get(self, key: K) -> V | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, val = entry
        if time.monotonic() >= expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return val

    def put(self, key: K, val: V) -> None:
        self._store[key] = (time.monotonic() + self._ttl_sec, val)
        self._store.move_to_end(key)
        while len(self._store) > self._max_size:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


class AssetSnapshotService:
    """Port of AssetSnapshotServiceImpl.java."""

    CACHE_TTL_SEC = 300.0
    REALTIME_CACHE_MAX = 2000
    CONCURRENCY = 5

    def __init__(
        self,
        db: Database,
        position_service: CryptoPositionService,
        valuation_service: AssetValuationService,
        trading_config: TradingConfig,
        *,
        commodity_symbols: Sequence[str] = COMMODITY_SYMBOLS,
        tradfi_symbols: Sequence[str] = TRADFI_SYMBOLS,
        today_fn: Callable[[], date] | None = None,
    ) -> None:
        self.db = db
        self.positions = position_service
        self.valuation = valuation_service
        self.config = trading_config
        self.commodity_symbols = frozenset(s.upper() for s in commodity_symbols)
        self.tradfi_symbols = frozenset(s.upper() for s in tradfi_symbols)
        self._today_fn: Callable[[], date] = today_fn or date.today
        self._realtime_cache: _BoundedTTLCache[int, AssetSnapshotDTO] = _BoundedTTLCache(
            max_size=self.REALTIME_CACHE_MAX,
            ttl_sec=self.CACHE_TTL_SEC,
        )

    async def _load_category_sets(self) -> CategorySets:
        rows = await self.db.fetch("SELECT symbol FROM bstock")
        bstock = frozenset(str(r["symbol"]).upper() for r in rows)
        return CategorySets(bstock=bstock, commodity=self.commodity_symbols, tradfi=self.tradfi_symbols)

    async def snapshot_all(self, target_date: date | None = None) -> int:
        """Daily cron (00:00 local): snapshot all users for `yesterday` with Semaphore(5)."""
        snap_date = target_date or (self._today_fn() - timedelta(days=1))
        users = await self.db.fetch('SELECT * FROM "user" ORDER BY id')
        if not users:
            return 0
        price_map = await self.positions.fetch_crypto_price_map()
        sets = await self._load_category_sets()
        sem = asyncio.Semaphore(self.CONCURRENCY)
        saved = 0

        async def _worker(user: Mapping[str, Any]) -> None:
            nonlocal saved
            async with sem:
                try:
                    snap = await self._compute_snapshot(user, snap_date, price_map, sets)
                    await self._upsert_snapshot(snap)
                    saved += 1
                except Exception as exc:
                    logger.warning("Snapshot failed for userId=%s: %s", user["id"], exc)

        await asyncio.gather(*(_worker(u) for u in users))
        logger.info("Daily asset snapshot finished date=%s total=%d saved=%d", snap_date, len(users), saved)
        return saved

    async def get_realtime_snapshot(self, user_id: int) -> AssetSnapshotDTO | None:
        cached = self._realtime_cache.get(user_id)
        if cached is not None:
            return cached

        user = await self.db.fetchrow('SELECT * FROM "user" WHERE id = $1', user_id)
        if user is None:
            return None

        today = self._today_fn()
        price_map = await self.positions.fetch_crypto_price_map()
        sets = await self._load_category_sets()
        cur = await self._compute_snapshot(user, today, price_map, sets)
        prev = await self.db.fetchrow(
            "SELECT * FROM user_asset_snapshot WHERE user_id = $1 AND snapshot_date = $2",
            user_id,
            today - timedelta(days=1),
        )
        dto = self._to_dto(cur, prev)
        self._realtime_cache.put(user_id, dto)
        return dto

    async def get_history(self, user_id: int, days: int = 30) -> list[AssetSnapshotDTO]:
        start_date = self._today_fn() - timedelta(days=days)
        query_start = start_date - timedelta(days=1)
        rows = await self.db.fetch(
            "SELECT * FROM user_asset_snapshot WHERE user_id = $1 AND snapshot_date >= $2 ORDER BY snapshot_date ASC",
            user_id,
            query_start,
        )
        result: list[AssetSnapshotDTO] = []
        for i, cur in enumerate(rows):
            if cur["snapshot_date"] < start_date:
                continue
            prev = rows[i - 1] if i > 0 else None
            result.append(self._to_dto(cur, prev))
        return result

    async def get_monthly(self, user_id: int, month_str: str) -> list[AssetSnapshotDTO]:
        """Strict consecutive-day monthly grid: drops gap days where `date - 1d` is absent."""
        try:
            parts = month_str.strip().split("-")
            if len(parts) != 2:
                raise ValueError("invalid month")
            year, month = int(parts[0]), int(parts[1])
            first = date(year, month, 1)
            last_day = calendar.monthrange(year, month)[1]
            end = date(year, month, last_day)
        except Exception as exc:
            raise BizException(ErrorCode.PARAM_ERROR, f"Invalid month format: {month_str}") from exc

        rows = await self.db.fetch(
            """
            SELECT * FROM user_asset_snapshot
            WHERE user_id = $1 AND snapshot_date BETWEEN $2 AND $3
            ORDER BY snapshot_date ASC
            """,
            user_id,
            first - timedelta(days=1),
            end,
        )
        by_date = {r["snapshot_date"]: r for r in rows}
        result: list[AssetSnapshotDTO] = []
        for cur in rows:
            d: date = cur["snapshot_date"]
            if d < first:
                continue
            prev = by_date.get(d - timedelta(days=1))
            if prev is None:
                continue
            result.append(self._to_dto(cur, prev))
        return result

    async def get_category_averages(self, user_id: int) -> CategoryAveragesDTO:
        snap = await self.get_realtime_snapshot(user_id)
        if snap is None:
            return CategoryAveragesDTO()
        return CategoryAveragesDTO(
            bstock_profit=snap.bstock_profit,
            crypto_profit=snap.crypto_profit,
            commodity_profit=snap.commodity_profit,
            prediction_profit=snap.prediction_profit,
        )

    def clear_caches(self) -> None:
        self._realtime_cache.clear()

    async def _compute_snapshot(
        self,
        user: Mapping[str, Any],
        snap_date: date,
        crypto_price_map: Mapping[str, Decimal],
        sets: CategorySets,
    ) -> dict[str, Any]:
        user_id = int(user["id"])

        # Spot + bStock holdings
        crypto_mv = _ZERO
        held_mv: dict[str, Decimal] = {}
        spot_positions = await self.positions.get_user_positions(user_id)
        for cp in spot_positions:
            price = crypto_price_map.get(cp.symbol)
            if price is not None:
                mv = price * cp.total_quantity
                crypto_mv += mv
                cat = sets.classify(cp.symbol)
                held_mv[cat] = held_mv.get(cat, _ZERO) + mv

        net_cash_rows = await self.db.fetch(
            """
            SELECT symbol,
                   COALESCE(SUM(CASE WHEN order_side = 'SELL' THEN filled_amount - COALESCE(commission, 0)
                                     ELSE -(filled_amount + COALESCE(commission, 0)) END), 0) AS amount
            FROM crypto_order
            WHERE user_id = $1 AND status = 'FILLED'
            GROUP BY symbol
            """,
            user_id,
        )
        net_cash: dict[str, Decimal] = {}
        for row in net_cash_rows:
            cat = sets.classify(str(row["symbol"]))
            net_cash[cat] = net_cash.get(cat, _ZERO) + _nz(row["amount"])

        bstock_spot = held_mv.get("bstock", _ZERO) + net_cash.get("bstock", _ZERO)
        crypto_spot = held_mv.get("crypto", _ZERO) + net_cash.get("crypto", _ZERO)
        commodity_spot = held_mv.get("commodity", _ZERO) + net_cash.get("commodity", _ZERO)

        # Futures floating + realized per category
        futures_value = _ZERO
        fut_floating: dict[str, Decimal] = {}
        open_fps = await self.db.fetch(
            "SELECT * FROM futures_position WHERE user_id = $1 AND status = 'OPEN'",
            user_id,
        )
        for fp in open_fps:
            mark = await self.valuation.resolve_futures_price(str(fp["symbol"]))
            cat = sets.classify(str(fp["symbol"]))
            fut_floating[cat] = fut_floating.get(cat, _ZERO) + AssetValuationService.futures_unrealized_pnl(fp, mark)
            futures_value += AssetValuationService.futures_position_value(fp, mark)

        fut_realized_rows = await self.db.fetch(
            """
            SELECT symbol,
                   COALESCE(SUM(COALESCE(realized_pnl, 0) - COALESCE(commission, 0) - COALESCE(liquidation_fee, 0)), 0) AS amount
            FROM futures_order
            WHERE user_id = $1 AND status IN ('FILLED', 'STOP_LOSS', 'TAKE_PROFIT', 'LIQUIDATED')
            GROUP BY symbol
            """,
            user_id,
        )
        fut_realized: dict[str, Decimal] = {}
        for row in fut_realized_rows:
            cat = sets.classify(str(row["symbol"]))
            fut_realized[cat] = fut_realized.get(cat, _ZERO) + _nz(row["amount"])

        bstock_profit = round2(bstock_spot + fut_floating.get("bstock", _ZERO) + fut_realized.get("bstock", _ZERO))
        crypto_profit = round2(crypto_spot + fut_floating.get("crypto", _ZERO) + fut_realized.get("crypto", _ZERO))
        commodity_profit = round2(
            commodity_spot + fut_floating.get("commodity", _ZERO) + fut_realized.get("commodity", _ZERO)
        )

        prediction_profit_raw = await self.db.fetchval(
            """
            SELECT COALESCE(SUM(COALESCE(payout, 0) - cost - buy_fee), 0)
            FROM prediction_bet
            WHERE user_id = $1 AND status IN ('WON', 'LOST', 'DRAW', 'SOLD', 'CANCELLED')
            """,
            user_id,
        )
        prediction_profit = round2(_nz(prediction_profit_raw))
        prediction_value = await self.valuation.prediction_market_value(user_id)

        balance = _nz(user.get("balance"))
        frozen = _nz(user.get("frozen_balance"))
        game_bal = _nz(user.get("game_balance"))
        loan_prin = _nz(user.get("margin_loan_principal"))
        loan_int = _nz(user.get("margin_interest_accrued"))

        total_assets = (
            balance
            + frozen
            + game_bal
            + crypto_mv
            + futures_value
            + prediction_value
            - loan_prin
            - loan_int
        )
        initial = self.config.initial_balance
        profit = total_assets - initial
        profit_pct = round4(profit / initial) * _HUNDRED if initial > 0 else _ZERO

        return {
            "user_id": user_id,
            "snapshot_date": snap_date,
            "total_assets": total_assets,
            "profit": profit,
            "profit_pct": profit_pct,
            "bstock_profit": bstock_profit,
            "crypto_profit": crypto_profit,
            "commodity_profit": commodity_profit,
            "prediction_profit": prediction_profit,
            "created_at": datetime.now(),
        }

    async def _upsert_snapshot(self, snap: Mapping[str, Any]) -> None:
        await self.db.execute(
            """
            INSERT INTO user_asset_snapshot (
                user_id, snapshot_date, total_assets, profit, profit_pct,
                bstock_profit, crypto_profit, commodity_profit, prediction_profit, created_at
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            ON CONFLICT (user_id, snapshot_date) DO UPDATE SET
                total_assets = EXCLUDED.total_assets,
                profit = EXCLUDED.profit,
                profit_pct = EXCLUDED.profit_pct,
                bstock_profit = EXCLUDED.bstock_profit,
                crypto_profit = EXCLUDED.crypto_profit,
                commodity_profit = EXCLUDED.commodity_profit,
                prediction_profit = EXCLUDED.prediction_profit
            """,
            snap["user_id"],
            snap["snapshot_date"],
            snap["total_assets"],
            snap["profit"],
            snap["profit_pct"],
            snap["bstock_profit"],
            snap["crypto_profit"],
            snap["commodity_profit"],
            snap["prediction_profit"],
            snap["created_at"],
        )

    @staticmethod
    def _to_dto(cur: Mapping[str, Any], prev: Mapping[str, Any] | None) -> AssetSnapshotDTO:
        total_assets = _nz(cur["total_assets"])
        profit = _nz(cur["profit"])
        profit_pct = _nz(cur["profit_pct"])
        bstock = _nz(cur["bstock_profit"])
        crypto = _nz(cur["crypto_profit"])
        commodity = _nz(cur["commodity_profit"])
        pred = _nz(cur["prediction_profit"])

        if prev is not None:
            prev_total = _nz(prev["total_assets"])
            daily_profit = total_assets - prev_total
            daily_profit_pct = _ZERO if prev_total == 0 else round4(daily_profit / prev_total) * _HUNDRED
            daily_bstock = bstock - _nz(prev["bstock_profit"])
            daily_crypto = crypto - _nz(prev["crypto_profit"])
            daily_commodity = commodity - _nz(prev["commodity_profit"])
            daily_pred = pred - _nz(prev["prediction_profit"])
        else:
            daily_profit = profit
            daily_profit_pct = profit_pct
            daily_bstock = bstock
            daily_crypto = crypto
            daily_commodity = commodity
            daily_pred = pred

        return AssetSnapshotDTO(
            date=cur["snapshot_date"],
            total_assets=total_assets,
            profit=profit,
            profit_pct=profit_pct,
            bstock_profit=bstock,
            crypto_profit=crypto,
            commodity_profit=commodity,
            prediction_profit=pred,
            daily_profit=daily_profit,
            daily_profit_pct=daily_profit_pct,
            daily_bstock_profit=daily_bstock,
            daily_crypto_profit=daily_crypto,
            daily_commodity_profit=daily_commodity,
            daily_prediction_profit=daily_pred,
        )
