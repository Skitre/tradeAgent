"""Market data collection, feature assembly, single-flight LRU caches, Redis kline stream consumer, and 90d warmup."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any
from zoneinfo import ZoneInfo

from wiib_common.db import Database
from wiib_common.enums import KlineInterval
from wiib_common.market.binance_rest import BinanceRestClient, KlineBar, parse_raw_klines
from wiib_common.market.depth_cache import DepthStreamCache, OrderFlowAggregator
from wiib_common.market.kline_store import KlineHistoryStore
from wiib_common.market.symbols import (
    ALL_CRYPTO_SYMBOLS,
    ALL_FUTURES_SET,
    FUTURES_ONLY_SYMBOLS,
    MarketStreamChannels,
    normalize_symbol_lenient,
)
from wiib_common.redis_client import RedisClient
from wiib_quant.clients.feeds import DeribitClient, compute_deribit_iv_metrics
from wiib_quant.indicators.calculator import CryptoIndicatorCalculator

logger = logging.getLogger(__name__)

_SGT = ZoneInfo("Asia/Singapore")
_Q0 = Decimal("1")
_Q2 = Decimal("0.01")
_TEN_THOUSAND = Decimal("10000")


# ==================== Cache Expiry ====================


class CacheExpiry:
    """Bar-aligned cache expiry with 2s boundary edge guard (matches CacheExpiry.java)."""

    EDGE_MS = 2_000

    @classmethod
    def at(cls, fetched_at: int, ttl_ms: int, interval_ms: int) -> int:
        if interval_ms <= 0:
            return fetched_at + ttl_ms
        e = cls.edge(fetched_at, interval_ms)
        if fetched_at - e < cls.EDGE_MS:
            return fetched_at + cls.EDGE_MS
        return min(fetched_at + ttl_ms, e + interval_ms)

    @staticmethod
    def edge(at_ms: int, interval_ms: int) -> int:
        return at_ms - (at_ms % interval_ms)


# ==================== Domain Models ====================


@dataclass(frozen=True, slots=True)
class FeatureSnapshot:
    symbol: str
    snapshot_time: datetime
    last_price: Decimal | None
    indicators_by_timeframe: dict[str, dict[str, Any]] = field(default_factory=dict)
    price_changes: dict[str, Decimal] = field(default_factory=dict)
    spot_perp_basis_bps: float = 0.0
    fear_greed_index: int = -1
    fear_greed_label: str = "UNKNOWN"
    atr: Decimal | None = None
    dvol_index: float = 0.0
    atm_iv: float = 0.0
    iv_skew_25d: float = 0.0
    iv_term_slope: float = 0.0
    quality_flags: list[str] = field(default_factory=list)

    def to_iv_summary(self, no_data: str = "N/A") -> str:
        dvol = f"DVOL={self.dvol_index:.1f}" if self.dvol_index > 0 else ""
        atm = (
            f"ATM_IV={self.atm_iv:.1f} 25d_skew={self.iv_skew_25d:.2f} term_slope={self.iv_term_slope:.2f}"
            if self.atm_iv > 0
            else ""
        )
        summary = f"{dvol} {atm}".strip()
        return summary if summary else no_data


@dataclass(frozen=True, slots=True)
class MarketAssembly:
    symbol: str
    available: bool
    raw_data: dict[str, Any]
    feature_output: dict[str, Any]
    snapshot: FeatureSnapshot | None
    assembled_at: datetime

    @classmethod
    def unavailable(cls, symbol: str, raw_data: dict[str, Any] | None = None) -> MarketAssembly:
        return cls(
            symbol=symbol,
            available=False,
            raw_data=dict(raw_data) if raw_data else {},
            feature_output={},
            snapshot=None,
            assembled_at=datetime.now(tz=UTC),
        )


@dataclass(frozen=True, slots=True)
class KlineClosedEvent:
    symbol: str
    interval: str
    close_time: int
    bar: KlineBar | None = None


@dataclass(frozen=True, slots=True)
class ForceOrderRecord:
    symbol: str
    side: str
    avg_price: Decimal
    quantity: Decimal
    trade_time_ms: int
    amount: Decimal | None = None

    def __post_init__(self) -> None:
        if self.amount is None:
            object.__setattr__(self, "amount", self.avg_price * self.quantity)


class ForceOrderStore:
    """Reads recent liquidation rows from PostgreSQL `force_order` table."""

    def __init__(self, db: Database, *, now_fn: Callable[[], datetime] | None = None) -> None:
        self.db = db
        self._now_fn: Callable[[], datetime] = now_fn or (lambda: datetime.now(tz=_SGT))

    async def get_recent(self, symbol: str, minutes: int = 30) -> list[ForceOrderRecord]:
        now_sgt = self._now_fn()
        if now_sgt.tzinfo is not None:
            now_sgt = now_sgt.astimezone(_SGT)
        cutoff = (now_sgt - timedelta(minutes=minutes)).replace(tzinfo=None)
        rows = await self.db.fetch(
            """
            SELECT symbol, side, avg_price, quantity, amount, trade_time
            FROM force_order
            WHERE symbol = $1
              AND trade_time > $2
            ORDER BY trade_time DESC
            """,
            symbol,
            cutoff,
        )
        out: list[ForceOrderRecord] = []
        for r in rows:
            dt = r["trade_time"]
            if isinstance(dt, datetime):
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=_SGT)
                ts_ms = int(dt.timestamp() * 1000)
            else:
                ts_ms = int(dt)
            avg_price = Decimal(str(r["avg_price"]))
            quantity = Decimal(str(r["quantity"]))
            raw_amount = r.get("amount")
            amount = Decimal(str(raw_amount)) if raw_amount is not None else avg_price * quantity
            out.append(
                ForceOrderRecord(
                    symbol=str(r["symbol"]),
                    side=str(r["side"]),
                    avg_price=avg_price,
                    quantity=quantity,
                    trade_time_ms=ts_ms,
                    amount=amount,
                )
            )
        return out


# ==================== MarketReadings (9 Formatted Sections) ====================


class MarketReadings:
    """Raw derivative & microstructure readings across 9 isolated sections (SGT timestamps)."""

    POINTS_PER_HOUR = 12
    BOOK_LEVELS = 5
    TRADES_WINDOW_SECONDS = 180
    MIN_TRADES = 10

    @classmethod
    async def build(
        cls,
        symbol: str,
        raw_data: Mapping[str, Any],
        order_flow: OrderFlowAggregator | None,
        now_ms: int,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        cls._run_section(
            out, "accountLongShort", symbol,
            lambda: cls._account_long_short(out, cls._raw(raw_data, "long_short_ratio_map", symbol)),
        )
        cls._run_section(
            out, "openInterest", symbol,
            lambda: cls._open_interest(out, cls._raw(raw_data, "oi_hist_map", symbol)),
        )
        cls._run_section(
            out, "topTraderPositionLongShort", symbol,
            lambda: cls._top_trader(out, cls._raw(raw_data, "top_trader_position_map", symbol)),
        )
        cls._run_section(
            out, "takerVolume5m", symbol,
            lambda: cls._taker_volume(out, cls._raw(raw_data, "taker_long_short_map", symbol)),
        )
        cls._run_section(
            out, "funding", symbol,
            lambda: cls._funding(out, cls._raw(raw_data, "funding_rate_map", symbol)),
        )
        cls._run_section(
            out, "liquidations", symbol,
            lambda: cls._liquidations(out, cls._raw(raw_data, "force_orders_map", symbol), now_ms),
        )
        cls._run_section(
            out, "futuresBookTop5", symbol,
            lambda: cls._book(out, "futuresBookTop5", cls._raw(raw_data, "orderbook_map", symbol)),
        )
        cls._run_section(
            out, "spotBookTop5", symbol,
            lambda: cls._book(out, "spotBookTop5", cls._raw(raw_data, "spot_orderbook_map", symbol)),
        )
        try:
            await cls._trades(out, symbol, order_flow, now_ms)
        except Exception as exc:
            out.pop("trades3m", None)
            logger.warning("[MarketReadings] %s trades3m failed: %s", symbol, exc)
        return out

    @staticmethod
    def _run_section(out: dict[str, Any], field_name: str, symbol: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:
            out.pop(field_name, None)
            logger.warning("[MarketReadings] %s %s failed: %s", symbol, field_name, exc)

    @staticmethod
    def _raw(raw_data: Mapping[str, Any], key: str, symbol: str) -> list[Any] | None:
        mapping = raw_data.get(key)
        if not isinstance(mapping, Mapping):
            return None
        raw_str = mapping.get(symbol)
        if raw_str is None:
            return None
        parsed = json.loads(raw_str, parse_float=Decimal)
        return parsed if isinstance(parsed, list) else [parsed]

    @staticmethod
    def _fmt_time(ts_ms: int) -> str:
        return datetime.fromtimestamp(ts_ms / 1000.0, tz=_SGT).strftime("%m-%d %H:%M")

    @staticmethod
    def _dec(val: Any) -> Decimal | None:
        return None if val is None else Decimal(str(val))

    @classmethod
    def _account_long_short(cls, out: dict[str, Any], points: list[Any] | None) -> None:
        if not points:
            return
        last = points[-1]
        ratios = [Decimal(str(p["longShortRatio"])) for p in points]
        out["accountLongShort"] = {
            "ratio": cls._dec(last.get("longShortRatio")),
            "longAccount": cls._dec(last.get("longAccount")),
            "shortAccount": cls._dec(last.get("shortAccount")),
            "low24h": min(ratios),
            "high24h": max(ratios),
            "time": cls._fmt_time(int(last["timestamp"])),
        }

    @classmethod
    def _open_interest(cls, out: dict[str, Any], points: list[Any] | None) -> None:
        if not points:
            return
        last = points[-1]
        first = points[0]
        oi: dict[str, Any] = {
            "coins": cls._dec(last.get("sumOpenInterest")),
            "usd": cls._dec(last.get("sumOpenInterestValue")),
            "time": cls._fmt_time(int(last["timestamp"])),
        }
        if len(points) > cls.POINTS_PER_HOUR:
            hour_ago = points[len(points) - 1 - cls.POINTS_PER_HOUR]
            oi["coins1hAgo"] = cls._dec(hour_ago.get("sumOpenInterest"))
            oi["usd1hAgo"] = cls._dec(hour_ago.get("sumOpenInterestValue"))
        oi["coinsEarliest"] = cls._dec(first.get("sumOpenInterest"))
        oi["usdEarliest"] = cls._dec(first.get("sumOpenInterestValue"))
        oi["earliestTime"] = cls._fmt_time(int(first["timestamp"]))
        out["openInterest"] = oi

    @classmethod
    def _top_trader(cls, out: dict[str, Any], points: list[Any] | None) -> None:
        if not points:
            return
        last = points[-1]
        first = points[0]
        out["topTraderPositionLongShort"] = {
            "ratio": cls._dec(last.get("longShortRatio")),
            "time": cls._fmt_time(int(last["timestamp"])),
            "ratioEarliest": cls._dec(first.get("longShortRatio")),
            "earliestTime": cls._fmt_time(int(first["timestamp"])),
        }

    @classmethod
    def _taker_volume(cls, out: dict[str, Any], points: list[Any] | None) -> None:
        if not points:
            return
        last = points[-1]
        out["takerVolume5m"] = {
            "buy": cls._dec(last.get("buyVol")),
            "sell": cls._dec(last.get("sellVol")),
            "buySellRatio": cls._dec(last.get("buySellRatio")),
            "time": cls._fmt_time(int(last["timestamp"])),
        }

    @classmethod
    def _funding(cls, out: dict[str, Any], premium: list[Any] | None) -> None:
        if not premium:
            return
        p = premium[0]
        out["funding"] = {
            "rate": cls._dec(p.get("lastFundingRate")),
            "nextFundingTime": cls._fmt_time(int(p["nextFundingTime"])),
            "markPrice": cls._dec(p.get("markPrice")),
            "indexPrice": cls._dec(p.get("indexPrice")),
        }

    @classmethod
    def _liquidations(cls, out: dict[str, Any], orders: list[Any] | None, now_ms: int) -> None:
        if orders is None:
            return
        out["liquidations"] = {
            "last5m": cls._liquidation_window(orders, now_ms - 5 * 60_000),
            "last30m": cls._liquidation_window(orders, now_ms - 30 * 60_000),
        }

    @staticmethod
    def _liquidation_window(orders: list[Any], since_ms: int) -> dict[str, Any]:
        long_usd = Decimal("0")
        short_usd = Decimal("0")
        count = 0
        for o in orders:
            if int(o["time"]) < since_ms:
                continue
            usd = Decimal(str(o["price"])) * Decimal(str(o["origQty"]))
            if o.get("side") == "SELL":
                long_usd += usd
            else:
                short_usd += usd
            count += 1
        return {
            "longUsd": long_usd.quantize(_Q0, rounding=ROUND_HALF_UP),
            "shortUsd": short_usd.quantize(_Q0, rounding=ROUND_HALF_UP),
            "count": count,
        }

    @classmethod
    def _book(cls, out: dict[str, Any], field_name: str, depth: list[Any] | None) -> None:
        if not depth:
            return
        top = depth[0]
        out[field_name] = {
            "bidQty": cls._sum_levels(top.get("bids") or []),
            "askQty": cls._sum_levels(top.get("asks") or []),
        }

    @classmethod
    def _sum_levels(cls, levels: Sequence[Any]) -> Decimal:
        total = Decimal("0")
        for lvl in levels[: cls.BOOK_LEVELS]:
            total += Decimal(str(lvl[1]))
        return total

    @classmethod
    async def _trades(
        cls,
        out: dict[str, Any],
        symbol: str,
        order_flow: OrderFlowAggregator | None,
        now_ms: int,
    ) -> None:
        if order_flow is None or not await order_flow.has_data(symbol):
            return
        m = await order_flow.get_metrics(symbol, cls.TRADES_WINDOW_SECONDS, now_ms=now_ms)
        if m is None or m.trade_count < cls.MIN_TRADES:
            return
        out["trades3m"] = {
            "takerBuyUsd": round(m.buy_usdt),
            "takerSellUsd": round(m.sell_usdt),
            "largeBuyUsd": round(m.large_buy_usdt),
            "largeSellUsd": round(m.large_sell_usdt),
            "largeThresholdUsd": int(OrderFlowAggregator.LARGE_TRADE_USDT),
            "count": m.trade_count,
        }


# ==================== CollectDataNode (10s Parallel Deadline) ====================


class CollectDataNode:
    """Collects 6 TFs, tickers, funding, WS/REST depth, OI/LSR/top/taker, 30m liqs, FGI, and Deribit IV within a 10s deadline."""

    COLLECT_TIMEOUT_SECONDS = 10.0
    INTERVALS: tuple[tuple[str, int], ...] = (
        ("1m", 120),
        ("5m", 120),
        ("15m", 120),
        ("1h", 48),
        ("4h", 40),
        ("1d", 40),
    )

    def __init__(
        self,
        binance_rest: BinanceRestClient,
        *,
        force_order_store: ForceOrderStore | None = None,
        depth_cache: DepthStreamCache | None = None,
        deribit_client: DeribitClient | None = None,
        futures_only_symbols: Sequence[str] | frozenset[str] = FUTURES_ONLY_SYMBOLS,
        liquidation_symbols: Sequence[str] | frozenset[str] = ALL_FUTURES_SET,
        timeout_seconds: float = COLLECT_TIMEOUT_SECONDS,
    ) -> None:
        self.binance_rest = binance_rest
        self.force_order_store = force_order_store
        self.depth_cache = depth_cache
        self.deribit_client = deribit_client
        self.futures_only_symbols = frozenset(futures_only_symbols)
        self.liquidation_symbols = frozenset(liquidation_symbols)
        self.timeout_seconds = timeout_seconds

    async def collect(
        self,
        symbol: str,
        pre_fetched_fear_greed: str | None = None,
    ) -> dict[str, Any]:
        skip_fgi = bool(
            pre_fetched_fear_greed and pre_fetched_fear_greed.strip() and pre_fetched_fear_greed.strip() != "{}"
        )
        fear_greed_data = pre_fetched_fear_greed if skip_fgi else "{}"
        has_spot = symbol not in self.futures_only_symbols
        coin = symbol.replace("USDT", "").replace("USDC", "")
        deribit_ok = self.deribit_client is not None and DeribitClient.supports(coin)

        async def _get_futures_depth() -> str | None:
            if self.depth_cache is not None:
                ws = await self.depth_cache.get_fresh_depth(symbol, 2000)
                if ws is not None:
                    return ws
            return await self.binance_rest.get_futures_orderbook(symbol, 20)

        async def _get_force_orders() -> str | None:
            if self.force_order_store is None:
                return None
            orders = await self.force_order_store.get_recent(symbol, 30)
            payload = [
                {
                    "side": o.side,
                    "price": format(o.avg_price, "f"),
                    "origQty": format(o.quantity, "f"),
                    "time": o.trade_time_ms,
                }
                for o in orders
            ]
            return json.dumps(payload, separators=(",", ":"))

        tasks: dict[str, asyncio.Task[str | None]] = {}
        for iv, lim in self.INTERVALS:
            tasks[f"kline:{iv}"] = asyncio.create_task(
                self.binance_rest.get_futures_klines(symbol, iv, lim, None)
            )
        tasks["ticker"] = asyncio.create_task(self.binance_rest.get_futures_24h_ticker(symbol))
        if has_spot:
            tasks["spot_ticker"] = asyncio.create_task(self.binance_rest.get_24h_ticker(symbol))
            tasks["spot_ob"] = asyncio.create_task(self.binance_rest.get_orderbook(symbol, 20))
        tasks["funding"] = asyncio.create_task(self.binance_rest.get_premium_index(symbol))
        tasks["ob"] = asyncio.create_task(_get_futures_depth())
        tasks["oi_hist"] = asyncio.create_task(self.binance_rest.get_open_interest_hist(symbol, "5m", 48))
        tasks["lsr"] = asyncio.create_task(self.binance_rest.get_long_short_ratio(symbol))
        if symbol in self.liquidation_symbols and self.force_order_store is not None:
            tasks["force_orders"] = asyncio.create_task(_get_force_orders())
        tasks["top_trader"] = asyncio.create_task(
            self.binance_rest.get_top_trader_position_ratio(symbol, "5m", 24)
        )
        tasks["taker_lsr"] = asyncio.create_task(
            self.binance_rest.get_taker_long_short_ratio(symbol, "5m", 24)
        )
        if not skip_fgi:
            tasks["fear_greed"] = asyncio.create_task(self.binance_rest.get_fear_greed_index(2))
        if deribit_ok and self.deribit_client is not None:
            if DeribitClient.has_dvol(coin):
                tasks["dvol"] = asyncio.create_task(self.deribit_client.get_dvol_index(coin, 3600))
            tasks["book_summary"] = asyncio.create_task(
                self.deribit_client.get_book_summary_by_currency(coin)
            )

        results: dict[str, str | None] = {}
        try:
            done, pending = await asyncio.wait(tasks.values(), timeout=self.timeout_seconds)
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for label, task in tasks.items():
                if task in done and not task.cancelled():
                    try:
                        results[label] = task.result()
                    except Exception as exc:
                        logger.warning("[CollectDataNode] %s failed: %s", label, exc)
                        results[label] = None
                else:
                    logger.warning("[CollectDataNode] %s timed out", label)
                    results[label] = None
        finally:
            for task in tasks.values():
                if not task.done():
                    task.cancel()

        klines: dict[str, str] = {}
        for iv, _ in self.INTERVALS:
            v = results.get(f"kline:{iv}")
            if v is not None:
                klines[iv] = v

        kline_map = {symbol: klines}
        ticker = results.get("ticker")
        ticker_map: dict[str, str | None] = {symbol: ticker}
        spot_ticker_map = {symbol: results["spot_ticker"]} if results.get("spot_ticker") is not None else {}
        funding_rate_map = {symbol: results["funding"]} if results.get("funding") is not None else {}
        orderbook_map = {symbol: results["ob"]} if results.get("ob") is not None else {}
        spot_orderbook_map = {symbol: results["spot_ob"]} if results.get("spot_ob") is not None else {}
        oi_hist_map = {symbol: results["oi_hist"]} if results.get("oi_hist") is not None else {}
        long_short_ratio_map = {symbol: results["lsr"]} if results.get("lsr") is not None else {}
        force_orders_map = {symbol: results["force_orders"]} if results.get("force_orders") is not None else {}
        top_trader_map = {symbol: results["top_trader"]} if results.get("top_trader") is not None else {}
        taker_lsr_map = {symbol: results["taker_lsr"]} if results.get("taker_lsr") is not None else {}

        if not skip_fgi:
            raw_fg = results.get("fear_greed")
            if raw_fg and raw_fg.strip():
                fear_greed_data = raw_fg

        kline_ok = any(bool(v and v.strip()) for v in klines.values())
        data_available = bool(kline_ok and ticker and ticker.strip())

        out: dict[str, Any] = {
            "kline_map": kline_map,
            "ticker_map": ticker_map,
            "spot_ticker_map": spot_ticker_map,
            "funding_rate_map": funding_rate_map,
            "orderbook_map": orderbook_map,
            "spot_orderbook_map": spot_orderbook_map,
            "oi_hist_map": oi_hist_map,
            "long_short_ratio_map": long_short_ratio_map,
            "force_orders_map": force_orders_map,
            "top_trader_position_map": top_trader_map,
            "taker_long_short_map": taker_lsr_map,
            "fear_greed_data": fear_greed_data,
            "data_available": data_available,
        }
        if results.get("dvol") is not None:
            out["dvol_data"] = results["dvol"]
        if results.get("book_summary") is not None:
            out["option_book_summary"] = results["book_summary"]
        return out


# ==================== BuildFeaturesBuilder (17+ Quality Flags) ====================


class BuildFeaturesBuilder:
    """Assembles FeatureSnapshot, price_change_map, readings, and 17+ data quality flags."""

    PRICE_CHANGE_SOURCES: tuple[tuple[str, str, int], ...] = (
        ("5m", "1m", 5),
        ("15m", "5m", 3),
        ("30m", "5m", 6),
        ("1h", "15m", 4),
        ("4h", "1h", 4),
        ("24h", "1h", 24),
    )
    TIMEFRAMES: tuple[str, ...] = ("1m", "5m", "15m", "1h", "4h", "1d")

    def __init__(
        self,
        order_flow: OrderFlowAggregator | None = None,
        decision_interval: KlineInterval | Callable[[], KlineInterval] = KlineInterval.M5,
        *,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.order_flow = order_flow
        self._decision_interval_fn: Callable[[], KlineInterval] = (
            decision_interval if callable(decision_interval) else (lambda: decision_interval)
        )
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))

    async def build_features(
        self,
        symbol: str,
        raw_data: Mapping[str, Any],
    ) -> dict[str, Any]:
        kline_map = raw_data.get("kline_map") or {}
        ticker_map = raw_data.get("ticker_map") or {}
        spot_ticker_map = raw_data.get("spot_ticker_map") or {}
        funding_rate_map = raw_data.get("funding_rate_map") or {}
        orderbook_map = raw_data.get("orderbook_map") or {}
        spot_orderbook_map = raw_data.get("spot_orderbook_map") or {}
        oi_hist_map = raw_data.get("oi_hist_map") or {}
        long_short_ratio_map = raw_data.get("long_short_ratio_map") or {}
        top_trader_map = raw_data.get("top_trader_position_map") or {}
        taker_lsr_map = raw_data.get("taker_long_short_map") or {}
        fear_greed_data = raw_data.get("fear_greed_data") or "{}"
        dvol_data = raw_data.get("dvol_data")
        book_summary_data = raw_data.get("option_book_summary")

        raw_klines: Mapping[str, str] = kline_map.get(symbol) or {}
        now = self._now_ms()

        indicators_by_tf: dict[str, dict[str, Any]] = {}
        closes_by_interval: dict[str, list[Decimal]] = {}
        for iv, raw_json in raw_klines.items():
            klines = CryptoIndicatorCalculator.parse_klines(raw_json)
            if len(klines) < 30:
                continue
            closed = self._closed_rows(klines, now)
            indicators_by_tf[iv] = CryptoIndicatorCalculator.calc_all(closed)
            closes_by_interval[iv] = [k[2] for k in klines]

        price_changes: dict[str, Decimal] = {}
        for label, iv, bars in self.PRICE_CHANGE_SOURCES:
            closes = closes_by_interval.get(iv)
            if closes is None or len(closes) <= bars:
                continue
            chg = CryptoIndicatorCalculator.pct_change(closes[len(closes) - 1 - bars], closes[-1])
            if chg is not None:
                price_changes[label] = chg

        last_price = self._extract_last_price(ticker_map.get(symbol), closes_by_interval)
        spot_last_price = self._extract_last_price(spot_ticker_map.get(symbol), {})
        spot_perp_basis_bps = self.calc_basis_bps(last_price, spot_last_price)

        readings = await MarketReadings.build(symbol, raw_data, self.order_flow, now)

        fgi = self.calc_fear_greed(fear_greed_data)
        fgi_label = self.map_fear_greed_label(fgi)

        decision_tf = self._decision_interval_fn().value
        atr = self._extract_atr(indicators_by_tf, decision_tf)

        dvol_index = self.parse_dvol(dvol_data)
        ref_now = datetime.fromtimestamp(now / 1000.0, tz=UTC)
        atm_iv, iv_skew_25d, iv_term_slope = compute_deribit_iv_metrics(
            book_summary_data, last_price, ref_now
        )

        quality_flags: list[str] = []
        if not indicators_by_tf:
            quality_flags.append("NO_INDICATORS")
        if last_price is None:
            quality_flags.append("NO_PRICE")
        self._add_missing_tf_flags(quality_flags, raw_klines, indicators_by_tf)
        if symbol not in orderbook_map:
            quality_flags.append("NO_ORDERBOOK")
        if symbol not in spot_ticker_map:
            quality_flags.append("NO_SPOT_TICKER")
        if symbol not in spot_orderbook_map:
            quality_flags.append("NO_SPOT_ORDERBOOK")
        if symbol not in funding_rate_map:
            quality_flags.append("NO_FUNDING")
        if symbol not in long_short_ratio_map:
            quality_flags.append("NO_LONG_SHORT_RATIO")
        if symbol not in top_trader_map:
            quality_flags.append("NO_TOP_TRADER")
        if symbol not in taker_lsr_map:
            quality_flags.append("NO_TAKER_LSR")
        if fgi < 0:
            quality_flags.append("NO_FEAR_GREED")
        if symbol not in oi_hist_map:
            quality_flags.append("NO_OI_HISTORY")
        if "trades3m" not in readings:
            quality_flags.append("NO_AGG_TRADE")
        elif self.order_flow is not None:
            last_trade = await self.order_flow.get_last_update_ms(symbol)
            if last_trade > 0 and now - last_trade > 30_000:
                quality_flags.append("STALE_AGG_TRADE")
        if dvol_index <= 0.0 and atm_iv <= 0.0:
            quality_flags.append("NO_OPTION_IV")
        if atr is None:
            quality_flags.append("NO_ATR")
        if any(flag.startswith("MISSING_TF_") for flag in quality_flags):
            quality_flags.append("PARTIAL_KLINE_DATA")

        snapshot = FeatureSnapshot(
            symbol=symbol,
            snapshot_time=datetime.now(tz=_SGT).replace(tzinfo=None),
            last_price=last_price,
            indicators_by_timeframe=indicators_by_tf,
            price_changes=price_changes,
            spot_perp_basis_bps=spot_perp_basis_bps,
            fear_greed_index=fgi,
            fear_greed_label=fgi_label,
            atr=atr,
            dvol_index=dvol_index,
            atm_iv=atm_iv,
            iv_skew_25d=iv_skew_25d,
            iv_term_slope=iv_term_slope,
            quality_flags=quality_flags,
        )
        return {
            "feature_snapshot": snapshot,
            "price_change_map": price_changes,
            "readings": readings,
        }

    @staticmethod
    def _closed_rows(klines: list[list[Decimal]], now_ms: int) -> list[list[Decimal]]:
        if klines and int(klines[-1][6]) >= now_ms:
            return klines[:-1]
        return klines

    @staticmethod
    def _extract_last_price(
        ticker_json: str | None,
        closes_by_interval: Mapping[str, list[Decimal]],
    ) -> Decimal | None:
        if ticker_json:
            try:
                t = json.loads(ticker_json)
                p = t.get("lastPrice") or t.get("price")
                if p is not None and str(p).strip():
                    return Decimal(str(p))
            except Exception:
                pass
        c1m = closes_by_interval.get("1m")
        return c1m[-1] if c1m else None

    @staticmethod
    def calc_basis_bps(futures_price: Decimal | None, spot_price: Decimal | None) -> float:
        if futures_price is None or spot_price is None or spot_price <= Decimal("0"):
            return 0.0
        val = ((futures_price - spot_price) * _TEN_THOUSAND / spot_price).quantize(
            _Q2, rounding=ROUND_HALF_UP
        )
        return float(val)

    @staticmethod
    def _extract_atr(indicators: Mapping[str, Mapping[str, Any]], tf: str) -> Decimal | None:
        ind = indicators.get(tf)
        if not ind:
            return None
        v = ind.get("atr14")
        if isinstance(v, Decimal):
            return v
        if isinstance(v, (int, float)):
            return Decimal(str(v))
        return None

    @classmethod
    def _add_missing_tf_flags(
        cls,
        flags: list[str],
        raw_klines: Mapping[str, str],
        indicators_by_tf: Mapping[str, Any],
    ) -> None:
        for tf in cls.TIMEFRAMES:
            if tf not in raw_klines:
                flags.append(f"MISSING_TF_{tf.upper()}")
            elif tf not in indicators_by_tf:
                flags.append(f"INSUFFICIENT_BARS_{tf.upper()}")

    @staticmethod
    def calc_fear_greed(fear_greed_json: str | None) -> int:
        if not fear_greed_json or not fear_greed_json.strip() or fear_greed_json.strip() == "{}":
            return -1
        try:
            parsed = json.loads(fear_greed_json)
            data = parsed.get("data")
            if not data:
                return -1
            return int(data[0].get("value", 0))
        except Exception as exc:
            logger.warning("[BuildFeatures] fear & greed parse failed: %s", exc)
            return -1

    @staticmethod
    def map_fear_greed_label(index: int) -> str:
        if index < 0:
            return "UNKNOWN"
        if index <= 24:
            return "EXTREME_FEAR"
        if index <= 44:
            return "FEAR"
        if index <= 55:
            return "NEUTRAL"
        if index <= 74:
            return "GREED"
        return "EXTREME_GREED"

    @staticmethod
    def parse_dvol(dvol_json: str | None) -> float:
        if not dvol_json or not dvol_json.strip():
            return 0.0
        try:
            parsed = json.loads(dvol_json)
            data = (parsed.get("result") or {}).get("data")
            if not data:
                return 0.0
            return float(data[-1][4])
        except Exception as exc:
            logger.warning("[BuildFeatures] DVOL parse failed: %s", exc)
            return 0.0

    @staticmethod
    def parse_option_iv(
        book_summary_json: str | None,
        last_price: Decimal | None,
        now: datetime | None = None,
    ) -> tuple[float, float, float]:
        return compute_deribit_iv_metrics(book_summary_json, last_price, now)


# ==================== Single-Flight LRU KlineFetcher (128) ====================


class KlineFetcher:
    """Single-flight bar-aligned LRU kline fetcher (max 128 entries, 24h TTL for closed historical windows)."""

    MAX_ENTRIES = 128
    CLOSED_WINDOW_TTL_MS = 86_400_000
    INTERVAL_MS: dict[str, int] = {
        "1m": 60_000,
        "5m": 300_000,
        "15m": 900_000,
        "1h": 3_600_000,
        "4h": 14_400_000,
        "1d": 86_400_000,
    }

    def __init__(
        self,
        binance_rest: BinanceRestClient,
        *,
        ttl_ms: int = 60_000,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.binance_rest = binance_rest
        self.ttl_ms = ttl_ms
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._cache: OrderedDict[str, tuple[list[KlineBar], int]] = OrderedDict()
        self._in_flight: dict[str, asyncio.Future[list[KlineBar]]] = {}

    async def fetch(
        self,
        symbol: str,
        interval: str,
        limit: int,
        end_time_ms: int | None = None,
    ) -> list[KlineBar]:
        key = f"{symbol}:{interval}" if end_time_ms is None else f"{symbol}:{interval}:{end_time_ms}"
        hit = self._from_cache(key, limit)
        if hit is not None:
            return hit

        interval_ms = self.INTERVAL_MS[interval]
        now = self._now_ms()
        flight_key = f"{key}:{limit}:{CacheExpiry.edge(now, interval_ms)}"
        running = self._in_flight.get(flight_key)
        if running is not None:
            return await self._join(running, flight_key, limit)

        loop = asyncio.get_running_loop()
        mine: asyncio.Future[list[KlineBar]] = loop.create_future()
        self._in_flight[flight_key] = mine
        try:
            again = self._from_cache(key, limit)
            if again is not None:
                if not mine.done():
                    mine.set_result(again)
                return again
            raw = await self.binance_rest.get_futures_klines(symbol, interval, limit, end_time_ms)
            bars = parse_raw_klines(raw)
            if bars:
                self._put(key, bars, self._expire_at(now, interval_ms, end_time_ms))
            if not mine.done():
                mine.set_result(bars)
            return bars
        except BaseException as exc:
            if not mine.done():
                mine.set_exception(exc)
            raise
        finally:
            if self._in_flight.get(flight_key) is mine:
                self._in_flight.pop(flight_key, None)

    def _expire_at(self, now: int, interval_ms: int, end_time_ms: int | None) -> int:
        closed = end_time_ms is not None and CacheExpiry.edge(end_time_ms, interval_ms) + interval_ms <= now
        return now + self.CLOSED_WINDOW_TTL_MS if closed else CacheExpiry.at(now, self.ttl_ms, interval_ms)

    def _from_cache(self, key: str, limit: int) -> list[KlineBar] | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        bars, expire_at = entry
        if self._now_ms() >= expire_at or len(bars) < limit:
            return None
        self._cache.move_to_end(key)
        return bars[len(bars) - limit :]

    def _put(self, key: str, bars: list[KlineBar], expire_at: int) -> None:
        prev = self._cache.get(key)
        now = self._now_ms()
        if (
            prev is None
            or now >= prev[1]
            or (len(bars) >= len(prev[0]) and expire_at >= prev[1])
        ):
            self._cache[key] = (list(bars), expire_at)
            self._cache.move_to_end(key)
            while len(self._cache) > self.MAX_ENTRIES:
                self._cache.popitem(last=False)

    @staticmethod
    async def _join(
        running: asyncio.Future[list[KlineBar]],
        flight_key: str,
        limit: int,
    ) -> list[KlineBar]:
        try:
            bars = await asyncio.shield(running)
            return bars[len(bars) - limit :] if len(bars) > limit else list(bars)
        except Exception as exc:
            logger.warning("[KlineFetcher] in-flight wait failed key=%s err=%s", flight_key, exc)
            return []


# ==================== Single-Flight LRU MarketDataService (32 / 256) ====================


class DerivSeries(StrEnum):
    OPEN_INTEREST = "OPEN_INTEREST"
    ACCOUNT_LSR = "ACCOUNT_LSR"
    TOP_TRADER_POSITION_LSR = "TOP_TRADER_POSITION_LSR"
    TAKER_LSR = "TAKER_LSR"


class MarketDataService:
    """Single-flight LRU market assembly (32) + raw derivative/funding/depth cache (256)."""

    BAR_MS = 5 * 60_000
    FUNDING_MS = 8 * 3_600_000
    DEPTH_FRESH_MS = 2_000
    FUNDING_MAX_STALE_MS = 8 * 3_600_000
    PREMIUM_MAX_STALE_MS = 15 * 60_000
    DERIV_MAX_STALE_MS = 3_600_000
    MAX_ASSEMBLY_ENTRIES = 32
    MAX_RAW_ENTRIES = 256

    def __init__(
        self,
        binance_rest: BinanceRestClient,
        *,
        force_order_store: ForceOrderStore | None = None,
        depth_cache: DepthStreamCache | None = None,
        deribit_client: DeribitClient | None = None,
        order_flow: OrderFlowAggregator | None = None,
        decision_interval: KlineInterval = KlineInterval.M5,
        ttl_ms: int = 60_000,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.binance_rest = binance_rest
        self.depth_cache = depth_cache
        self.ttl_ms = ttl_ms
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self.collect_node = CollectDataNode(
            binance_rest,
            force_order_store=force_order_store,
            depth_cache=depth_cache,
            deribit_client=deribit_client,
        )
        self.features_builder = BuildFeaturesBuilder(
            order_flow=order_flow,
            decision_interval=decision_interval,
            now_ms=self._now_ms,
        )
        self._cache: OrderedDict[str, tuple[MarketAssembly, int]] = OrderedDict()
        self._in_flight: dict[str, asyncio.Future[MarketAssembly]] = {}
        self._raw_cache: OrderedDict[str, tuple[str, int, int]] = OrderedDict()

    async def assemble(self, symbol: str) -> MarketAssembly:
        normalized = normalize_symbol_lenient(symbol)
        cached = self._cache.get(normalized)
        if cached is not None and self._now_ms() < cached[1]:
            self._cache.move_to_end(normalized)
            return cached[0]

        now = self._now_ms()
        flight_key = f"{normalized}:{CacheExpiry.edge(now, self.BAR_MS)}"
        running = self._in_flight.get(flight_key)
        if running is not None:
            try:
                return await asyncio.shield(running)
            except Exception as exc:
                logger.warning("[MarketDataService] waiting on in-flight failed symbol=%s err=%s", normalized, exc)
                return MarketAssembly.unavailable(normalized)

        loop = asyncio.get_running_loop()
        mine: asyncio.Future[MarketAssembly] = loop.create_future()
        self._in_flight[flight_key] = mine
        try:
            again = self._cache.get(normalized)
            if again is not None and self._now_ms() < again[1]:
                self._cache.move_to_end(normalized)
                if not mine.done():
                    mine.set_result(again[0])
                return again[0]

            assembled = await self._assemble_fresh(normalized)
            if assembled.available:
                self._cache[normalized] = (assembled, CacheExpiry.at(now, self.ttl_ms, self.BAR_MS))
                self._cache.move_to_end(normalized)
                while len(self._cache) > self.MAX_ASSEMBLY_ENTRIES:
                    self._cache.popitem(last=False)
            if not mine.done():
                mine.set_result(assembled)
            return assembled
        except BaseException as exc:
            if not mine.done():
                mine.set_exception(exc)
            raise
        finally:
            if self._in_flight.get(flight_key) is mine:
                self._in_flight.pop(flight_key, None)

    async def _assemble_fresh(self, symbol: str) -> MarketAssembly:
        raw = await self.collect_node.collect(symbol, None)
        if not raw.get("data_available"):
            return MarketAssembly.unavailable(symbol, raw)
        feature_out = await self.features_builder.build_features(symbol, raw)
        snapshot = feature_out.get("feature_snapshot")
        if snapshot is None:
            return MarketAssembly.unavailable(symbol, raw)
        return MarketAssembly(
            symbol=symbol,
            available=True,
            raw_data=raw,
            feature_output=feature_out,
            snapshot=snapshot,
            assembled_at=datetime.now(tz=UTC),
        )

    async def funding_history(self, symbol: str) -> str | None:
        normalized = normalize_symbol_lenient(symbol)
        return await self._raw_cached(
            f"funding:{normalized}",
            self.ttl_ms,
            self.FUNDING_MS,
            self.FUNDING_MAX_STALE_MS,
            lambda: self.binance_rest.get_funding_rate_history(normalized, 30),
        )

    async def premium_index(self, symbol: str) -> str | None:
        normalized = normalize_symbol_lenient(symbol)
        return await self._raw_cached(
            f"premium:{normalized}",
            self.ttl_ms,
            self.FUNDING_MS,
            self.PREMIUM_MAX_STALE_MS,
            lambda: self.binance_rest.get_premium_index(normalized),
        )

    async def derivatives_series(
        self,
        kind: DerivSeries,
        symbol: str,
        period: str,
        limit: int,
    ) -> str | None:
        normalized = normalize_symbol_lenient(symbol)

        async def _load() -> str | None:
            if kind == DerivSeries.OPEN_INTEREST:
                return await self.binance_rest.get_open_interest_hist(normalized, period, limit)
            if kind == DerivSeries.ACCOUNT_LSR:
                return await self.binance_rest.get_long_short_ratio(normalized, period, limit)
            if kind == DerivSeries.TOP_TRADER_POSITION_LSR:
                return await self.binance_rest.get_top_trader_position_ratio(normalized, period, limit)
            return await self.binance_rest.get_taker_long_short_ratio(normalized, period, limit)

        return await self._raw_cached(
            f"deriv:{kind.value}:{normalized}:{period}",
            self.ttl_ms,
            0,
            self.DERIV_MAX_STALE_MS,
            _load,
        )

    async def orderbook(self, symbol: str) -> str | None:
        normalized = normalize_symbol_lenient(symbol)
        if self.depth_cache is not None:
            ws = await self.depth_cache.get_fresh_depth(normalized, self.DEPTH_FRESH_MS, now_ms=self._now_ms())
            if ws is not None:
                return ws
        return await self._raw_cached(
            f"depth:{normalized}",
            self.DEPTH_FRESH_MS,
            0,
            0,
            lambda: self.binance_rest.get_futures_orderbook(normalized, 10),
        )

    async def _raw_cached(
        self,
        key: str,
        ttl_ms: int,
        interval_ms: int,
        max_stale_ms: int,
        loader: Callable[[], Awaitable[str | None]],
    ) -> str | None:
        hit = self._raw_cache.get(key)
        now = self._now_ms()
        if hit is not None and now < hit[2]:
            self._raw_cache.move_to_end(key)
            return hit[0]
        try:
            value = await loader()
            if value is not None:
                self._raw_cache[key] = (value, now, CacheExpiry.at(now, ttl_ms, interval_ms))
                self._raw_cache.move_to_end(key)
                while len(self._raw_cache) > self.MAX_RAW_ENTRIES:
                    self._raw_cache.popitem(last=False)
                return value
        except Exception as exc:
            logger.warning("[MarketDataService] raw fetch failed key=%s err=%s", key, exc)
        if hit is not None and self._now_ms() - hit[1] < max_stale_ms:
            return hit[0]
        return None


# ==================== KlineStreamConsumer & KlineHistoryWarmup ====================


class KlineStreamConsumer:
    """Consumes Redis Stream `stream:kline:closed` (group='quant', 2s poll, auto-ACK) and emits KlineClosedEvent."""

    STREAM = MarketStreamChannels.KLINE_CLOSED_STREAM
    GROUP = "quant"
    POLL_MS = 2_000

    def __init__(
        self,
        redis: RedisClient,
        *,
        consumer_name: str | None = None,
        listeners: Sequence[Callable[[KlineClosedEvent], Awaitable[None] | None]] = (),
        poll_ms: int = POLL_MS,
    ) -> None:
        self.redis = redis
        self.consumer_name = consumer_name or f"quant-{time.monotonic_ns():x}"
        self.poll_ms = poll_ms
        self._listeners: list[Callable[[KlineClosedEvent], Awaitable[None] | None]] = list(listeners)
        self._task: asyncio.Task[None] | None = None
        self._running = False

    def add_listener(self, listener: Callable[[KlineClosedEvent], Awaitable[None] | None]) -> None:
        self._listeners.append(listener)

    async def start(self) -> None:
        if self._running:
            return
        await self.redis.xgroup_create(self.STREAM, self.GROUP, id="$", mkstream=True)
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="kline-stream-consumer")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        while self._running:
            try:
                entries = await self.redis.xreadgroup(
                    self.GROUP,
                    self.consumer_name,
                    {self.STREAM: ">"},
                    count=100,
                    block=self.poll_ms,
                )
                for stream_name, records in entries:
                    for rec_id, fields in records:
                        await self.process_record(rec_id, fields, stream_name=stream_name)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[KlineStream] poll error: %s", exc)
                await asyncio.sleep(1.0)

    async def process_record(
        self,
        record_id: str,
        fields: Mapping[str, str],
        *,
        stream_name: str | None = None,
    ) -> KlineClosedEvent | None:
        """Parse record into KlineClosedEvent, dispatch listeners, and always auto-ACK."""
        event: KlineClosedEvent | None = None
        try:
            bar = KlineBar(
                open_time=int(fields["openTime"]),
                close_time=int(fields["closeTime"]),
                open=Decimal(fields["open"]),
                high=Decimal(fields["high"]),
                low=Decimal(fields["low"]),
                close=Decimal(fields["close"]),
                volume=Decimal(fields["volume"]),
            )
            event = KlineClosedEvent(
                symbol=fields["symbol"],
                interval=fields["interval"],
                close_time=bar.close_time,
                bar=bar,
            )
            for listener in self._listeners:
                try:
                    res = listener(event)
                    if isinstance(res, Awaitable):
                        await res
                except Exception as exc:
                    logger.error("[KlineStream] listener error id=%s err=%s", record_id, exc)
        except Exception as exc:
            logger.error("[KlineStream] parse error id=%s fields=%s err=%s", record_id, fields, exc)
        finally:
            try:
                await self.redis.xack(stream_name or self.STREAM, self.GROUP, record_id)
            except Exception as exc:
                logger.warning("[KlineStream] xack failed id=%s err=%s", record_id, exc)
        return event


class KlineHistoryWarmup:
    """Startup 90-day 5m gap backfill for all crypto symbols (matches KlineHistoryWarmup.java)."""

    HISTORY_MS = 90 * 86_400_000

    def __init__(
        self,
        history_store: KlineHistoryStore,
        *,
        symbols: Sequence[str] = ALL_CRYPTO_SYMBOLS,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.history_store = history_store
        self.symbols = tuple(symbols)
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._task: asyncio.Task[dict[str, int]] | None = None

    def start(self) -> asyncio.Task[dict[str, int]]:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self.run(), name="kline-history-warmup")
        return self._task

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def run(self) -> dict[str, int]:
        now = self._now_ms()
        from_ms = now - self.HISTORY_MS
        inserted_by_symbol: dict[str, int] = {}
        for symbol in self.symbols:
            try:
                inserted = await self.history_store.backfill_missing(symbol, from_ms, now)
                inserted_by_symbol[symbol] = inserted
                logger.info("[KlineWarmup] backfill complete symbol=%s inserted=%d", symbol, inserted)
            except Exception as exc:
                logger.warning("[KlineWarmup] backfill failed symbol=%s err=%s", symbol, exc)
        return inserted_by_symbol
