"""bStock tokenized US equities service (static fundamentals + 15s cached 24h Binance ticker)."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from wiib_common.db import Database
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.market.binance_rest import BinanceRestClient
from wiib_common.market.symbols import to_decimal
from wiib_common.redis_client import CacheService
from wiib_common.schemas import BStockDTO

logger = logging.getLogger(__name__)


def _opt_dec(val: Any) -> Decimal | None:
    if val is None or val == "":
        return None
    try:
        return to_decimal(val)
    except Exception:
        return None


class BStockService:
    """Port of BStockServiceImpl.java."""

    TICKER_CACHE_KEY = "bstock:ticker24h"
    TICKER_TTL_SEC = 15
    SYMBOL_CACHE_TTL_MS = 5 * 60 * 1000

    def __init__(
        self,
        db: Database,
        cache_service: CacheService,
        binance_rest: BinanceRestClient | None = None,
    ) -> None:
        self.db = db
        self.cache = cache_service
        self.binance_rest = binance_rest
        self._symbol_cache: set[str] | None = None
        self._symbol_cache_at: float = 0.0

    async def list_all(self) -> list[BStockDTO]:
        rows = await self.db.fetch("SELECT * FROM bstock WHERE enabled = TRUE ORDER BY sort ASC")
        if not rows:
            return []
        symbols = [str(r["symbol"]) for r in rows]
        tickers = await self._load_ticker_24h(symbols)
        return [await self._to_dto(r, tickers.get(str(r["symbol"]))) for r in rows]

    async def detail(self, symbol: str) -> BStockDTO:
        sym = symbol.upper()
        row = await self.db.fetchrow("SELECT * FROM bstock WHERE symbol = $1", sym)
        if row is None:
            raise BizException(ErrorCode.STOCK_NOT_FOUND)
        enabled_rows = await self.db.fetch("SELECT symbol FROM bstock WHERE enabled = TRUE")
        symbols = [str(r["symbol"]) for r in enabled_rows]
        tickers = await self._load_ticker_24h(symbols)
        return await self._to_dto(row, tickers.get(str(row["symbol"])))

    async def price(self, symbol: str) -> Decimal | None:
        sym = symbol.upper()
        if not await self.is_bstock_symbol(sym):
            raise BizException(ErrorCode.STOCK_NOT_FOUND)
        cached = await self.cache.get_crypto_price(sym)
        if cached is not None:
            return cached
        if self.binance_rest is not None:
            try:
                raw = await self.binance_rest.get_ticker_price(sym)
                if raw:
                    data = json.loads(raw)
                    return _opt_dec(data.get("price"))
            except Exception as exc:
                logger.warning("Failed to fetch bStock REST price symbol=%s err=%s", sym, exc)
        return None

    async def is_bstock_symbol(self, symbol: str | None) -> bool:
        if not symbol or not symbol.strip():
            return False
        sym = symbol.strip().upper()
        now_ms = time.monotonic() * 1000.0
        if self._symbol_cache is None or (now_ms - self._symbol_cache_at) > self.SYMBOL_CACHE_TTL_MS:
            rows = await self.db.fetch("SELECT symbol FROM bstock")
            self._symbol_cache = {str(r["symbol"]).upper() for r in rows}
            self._symbol_cache_at = now_ms
        return sym in self._symbol_cache

    def invalidate_symbol_cache(self) -> None:
        self._symbol_cache = None
        self._symbol_cache_at = 0.0

    async def _load_ticker_24h(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        raw = await self.cache.get(self.TICKER_CACHE_KEY)
        if raw is None and self.binance_rest is not None and symbols:
            raw = await self.binance_rest.get_24h_tickers(symbols)
            if raw is not None:
                await self.cache.set(self.TICKER_CACHE_KEY, raw, ttl_sec=self.TICKER_TTL_SEC)
        result: dict[str, dict[str, Any]] = {}
        if raw:
            try:
                arr = json.loads(raw)
                if isinstance(arr, list):
                    for item in arr:
                        if isinstance(item, dict) and item.get("symbol"):
                            result[str(item["symbol"]).upper()] = item
            except Exception as exc:
                logger.warning("Failed to parse cached bstock 24h ticker: %s", exc)
        return result

    async def _to_dto(self, row: Mapping[str, Any], ticker: dict[str, Any] | None) -> BStockDTO:
        sym = str(row["symbol"])
        if ticker is not None:
            price = _opt_dec(ticker.get("lastPrice"))
            change_pct = _opt_dec(ticker.get("priceChangePercent"))
            high = _opt_dec(ticker.get("highPrice"))
            low = _opt_dec(ticker.get("lowPrice"))
            volume = _opt_dec(ticker.get("quoteVolume"))
        else:
            price = await self.cache.get_crypto_price(sym)
            change_pct = high = low = volume = None

        return BStockDTO(
            id=int(row["id"]) if row.get("id") is not None else None,
            symbol=sym,
            ticker=str(row["ticker"]),
            name=str(row["name"]),
            name_en=row.get("name_en"),
            industry=row.get("industry"),
            description=row.get("description"),
            ceo=row.get("ceo"),
            homepage=row.get("homepage"),
            market_cap=_opt_dec(row.get("market_cap")),
            pe_ratio=_opt_dec(row.get("pe_ratio")),
            dividend_yield=_opt_dec(row.get("dividend_yield")),
            multiplier=_opt_dec(row.get("multiplier")),
            week52_high=_opt_dec(row.get("week52_high")),
            week52_low=_opt_dec(row.get("week52_low")),
            price=price,
            change_pct=change_pct,
            high=high,
            low=low,
            volume=volume,
        )
