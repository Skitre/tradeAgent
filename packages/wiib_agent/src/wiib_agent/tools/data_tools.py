"""All 15 market, indicator, derivatives, news, macro, whale, fund-flow, cross-asset, and web_search tools."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from wiib_agent.llm.client import WebSearchExecutor
from wiib_agent.llm.types import ToolDef
from wiib_agent.news.news_service import EconCalendarRepository
from wiib_common.enums import AgentLang
from wiib_common.market.binance_rest import KlineBar
from wiib_common.market.symbols import normalize_symbol_lenient

logger = logging.getLogger(__name__)

SGT_ZONE = ZoneInfo("Asia/Singapore")
SGT_FMT = "%Y-%m-%d %H:%M"

KLINE_INTERVALS = frozenset({"5m", "15m", "1h", "4h", "1d"})
KLINE_BARS = 192
MAX_SWING_WINDOW = 50
DEPTH_LEVELS = 10
DERIV_POINTS = 30
NEWS_DEFAULT_HOURS = 24
NEWS_MAX_HOURS = 168
NEWS_ARCHIVE_LIMIT = 30
ECON_COUNTRY = "US"
ECON_PAST_MS = 3 * 86_400_000
ECON_AHEAD_MS = 7 * 86_400_000
ECON_SERIES_LIMIT = 12
WHALE_TOP_BUCKETS = 5

END_TIME_DESC = (
    'Optional window end, "yyyy-MM-dd HH:mm" in UTC+8 (Singapore time): the 192 bars then end at the '
    "bar containing that moment instead of now. Omit for the latest bars ending now."
)


def format_sgt(epoch_ms: int) -> str:
    return datetime.fromtimestamp(epoch_ms / 1000.0, tz=SGT_ZONE).strftime(SGT_FMT)


def parse_sgt(text: str) -> int:
    dt = datetime.strptime(text.strip(), SGT_FMT).replace(tzinfo=SGT_ZONE)
    return int(dt.timestamp() * 1000)


def _unavailable(reason: str) -> str:
    return json.dumps({"available": False, "reason": reason}, ensure_ascii=False, separators=(",", ":"))


# ==================== Injectable Service Protocols ====================


class MarketDataServiceProtocol(Protocol):
    async def market_snapshot(self, symbol: str) -> dict[str, Any] | None: ...
    async def option_iv(self, symbol: str) -> dict[str, Any] | None: ...
    async def funding_history(self, symbol: str) -> list[dict[str, Any]] | None: ...
    async def premium_index(self, symbol: str) -> dict[str, Any] | None: ...
    async def orderbook(self, symbol: str) -> dict[str, Any] | None: ...
    async def derivatives_series(
        self, kind: str, symbol: str, period: str, limit: int
    ) -> list[dict[str, Any]] | None: ...


class KlineServiceProtocol(Protocol):
    async def fetch_klines(
        self, symbol: str, interval: str, limit: int, end_time_ms: int | None = None
    ) -> list[KlineBar]: ...
    def calc_indicators(self, bars: Sequence[KlineBar]) -> dict[str, Any]: ...
    def calc_structure(
        self,
        bars: Sequence[KlineBar],
        *,
        swing_window: int = 6,
        last_n: int = 20,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class LocalizedNewsFlash:
    title: str
    content: str
    url: str | None
    time_str: str


class NewsDataServiceProtocol(Protocol):
    async def latest_localized(self, lang: AgentLang) -> list[LocalizedNewsFlash]: ...
    async def search_localized(
        self,
        *,
        keyword: str | None,
        from_ms: int,
        to_ms: int,
        limit: int,
        lang: AgentLang,
    ) -> list[LocalizedNewsFlash]: ...


class WhaleDataServiceProtocol(Protocol):
    async def coin_detail(self, coin: str) -> dict[str, Any] | None: ...


class FundFlowDataServiceProtocol(Protocol):
    async def etf_flows(self) -> dict[str, Any] | None: ...
    async def stablecoins(self) -> dict[str, Any] | None: ...


class CrossAssetDataServiceProtocol(Protocol):
    async def snapshot(self) -> list[dict[str, Any]]: ...


# ==================== DataTools (15 Tools) ====================


class DataTools:
    """Factory & handlers for all 15 data/news/macro/whale/search LLM tools."""

    def __init__(
        self,
        *,
        market: MarketDataServiceProtocol | None = None,
        klines: KlineServiceProtocol | None = None,
        news: NewsDataServiceProtocol | None = None,
        econ_repo: EconCalendarRepository | None = None,
        whales: WhaleDataServiceProtocol | None = None,
        fund_flows: FundFlowDataServiceProtocol | None = None,
        cross_assets: CrossAssetDataServiceProtocol | None = None,
        web_search: WebSearchExecutor | None = None,
        lang: AgentLang = AgentLang.EN,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.market = market
        self.klines_svc = klines
        self.news_svc = news
        self.econ_repo = econ_repo
        self.whales = whales
        self.fund_flows_svc = fund_flows
        self.cross_assets = cross_assets
        self.web_search_exec = web_search
        self.lang = lang
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))

    # ---- Market (4) ----

    async def market_snapshot(self, args: dict[str, Any]) -> str:
        symbol = normalize_symbol_lenient(args.get("symbol"))
        if self.market is None:
            return _unavailable(f"market data unavailable for {symbol}")
        snap = await self.market.market_snapshot(symbol)
        if not snap:
            return _unavailable(f"market data unavailable for {symbol}")
        out = {"available": True, "symbol": symbol, **snap}
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    async def option_iv(self, args: dict[str, Any]) -> str:
        symbol = normalize_symbol_lenient(args.get("symbol"))
        if self.market is None:
            return _unavailable(f"market data unavailable for {symbol}")
        iv = await self.market.option_iv(symbol)
        if not iv:
            return _unavailable(f"market data unavailable for {symbol}")
        out = {"available": True, "symbol": symbol, **iv}
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    async def funding_history(self, args: dict[str, Any]) -> str:
        symbol = normalize_symbol_lenient(args.get("symbol"))
        if self.market is None:
            return _unavailable("funding data unavailable")
        hist = await self.market.funding_history(symbol)
        premium = await self.market.premium_index(symbol)
        if hist is None or premium is None:
            return _unavailable("funding data unavailable")
        compact = [
            {"time": item.get("fundingTime") or item.get("time"), "rate": item.get("fundingRate") or item.get("rate")}
            for item in hist
        ]
        out = {
            "available": True,
            "history": compact,
            "nextFundingTime": premium.get("nextFundingTime"),
            "lastFundingRate": premium.get("lastFundingRate"),
            "markPrice": premium.get("markPrice"),
        }
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    async def orderbook_depth(self, args: dict[str, Any]) -> str:
        symbol = normalize_symbol_lenient(args.get("symbol"))
        if self.market is None:
            return _unavailable("orderbook unavailable")
        book = await self.market.orderbook(symbol)
        if not book:
            return _unavailable("orderbook unavailable")
        bids = (book.get("bids") or [])[:DEPTH_LEVELS]
        asks = (book.get("asks") or [])[:DEPTH_LEVELS]
        return json.dumps({"available": True, "bids": bids, "asks": asks}, ensure_ascii=False, separators=(",", ":"))

    # ---- Indicators / Klines (3) ----

    @staticmethod
    def _validate_interval(interval: str | None) -> str | None:
        if interval not in KLINE_INTERVALS:
            return "invalid interval, allowed: 5m/15m/1h/4h/1d"
        return None

    async def klines(self, args: dict[str, Any]) -> str:
        interval = args.get("interval")
        err = self._validate_interval(interval)
        if err:
            return _unavailable(err)
        if self.klines_svc is None:
            return _unavailable("kline data unavailable")
        symbol = normalize_symbol_lenient(args.get("symbol"))
        end_time_str = args.get("endTime")
        end_ms = parse_sgt(end_time_str) if end_time_str and str(end_time_str).strip() else None
        bars = await self.klines_svc.fetch_klines(symbol, str(interval), KLINE_BARS, end_ms)
        if not bars:
            return _unavailable("kline data unavailable")
        compact = [
            [b.open_time, float(b.open), float(b.high), float(b.low), float(b.close), float(b.volume)] for b in bars
        ]
        return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))

    async def indicators(self, args: dict[str, Any]) -> str:
        interval = args.get("interval")
        err = self._validate_interval(interval)
        if err:
            return _unavailable(err)
        if self.klines_svc is None:
            return _unavailable("kline data unavailable")
        symbol = normalize_symbol_lenient(args.get("symbol"))
        end_time_str = args.get("endTime")
        end_ms = parse_sgt(end_time_str) if end_time_str and str(end_time_str).strip() else None
        bars = KlineBar.closed(
            await self.klines_svc.fetch_klines(symbol, str(interval), KLINE_BARS, end_ms),
            self._now_ms(),
        )
        if not bars:
            return _unavailable("kline data unavailable")
        return json.dumps(self.klines_svc.calc_indicators(bars), ensure_ascii=False, separators=(",", ":"))

    async def kline_structure(self, args: dict[str, Any]) -> str:
        interval = args.get("interval")
        err = self._validate_interval(interval)
        if err:
            return _unavailable(err)
        if self.klines_svc is None:
            return _unavailable("kline data unavailable")
        symbol = normalize_symbol_lenient(args.get("symbol"))
        swing_window = max(1, min(MAX_SWING_WINDOW, int(args["swingWindow"]))) if args.get("swingWindow") is not None else 6
        last_n = max(1, min(KLINE_BARS, int(args["lastN"]))) if args.get("lastN") is not None else 20
        include_bars = True if args.get("includeBars") is None else bool(args["includeBars"])
        include_swing_segments = bool(args.get("includeSwingSegments", False))
        end_time_str = args.get("endTime")
        end_ms = parse_sgt(end_time_str) if end_time_str and str(end_time_str).strip() else None

        bars = KlineBar.closed(
            await self.klines_svc.fetch_klines(symbol, str(interval), KLINE_BARS, end_ms),
            self._now_ms(),
        )
        if not bars:
            return _unavailable("kline data unavailable")
        out = dict(self.klines_svc.calc_structure(bars, swing_window=swing_window, last_n=last_n))
        if not include_bars:
            out.pop("focus_bars", None)
        if not include_swing_segments:
            out.pop("segments_swing", None)
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    # ---- Derivatives (1) ----

    async def derivatives_history(self, args: dict[str, Any]) -> str:
        symbol = normalize_symbol_lenient(args.get("symbol"))
        period = str(args.get("period") or "1h").strip().lower()
        if self.market is None:
            return _unavailable(f"derivatives history unavailable for {symbol} {period}")

        series_specs = (
            ("OPEN_INTEREST", "oi"),
            ("ACCOUNT_LSR", "accountLsr"),
            ("TOP_TRADER_POSITION_LSR", "topTraderPositionLsr"),
            ("TAKER_LSR", "takerBuySellRatio"),
        )
        rows: dict[int, dict[str, Any]] = {}
        unavailable: list[str] = []

        for kind, field_name in series_specs:
            pts = await self.market.derivatives_series(kind, symbol, period, DERIV_POINTS)
            if not pts:
                unavailable.append(field_name)
                continue
            for pt in pts:
                ts = int(pt["timestamp"])
                row = rows.setdefault(ts, {"time": format_sgt(ts)})
                if kind == "OPEN_INTEREST":
                    if pt.get("sumOpenInterest") is not None:
                        row["oi"] = float(pt["sumOpenInterest"])
                    if pt.get("sumOpenInterestValue") is not None:
                        row["oiUsd"] = float(pt["sumOpenInterestValue"])
                elif kind == "ACCOUNT_LSR":
                    if pt.get("longShortRatio") is not None:
                        row["accountLsr"] = float(pt["longShortRatio"])
                elif kind == "TOP_TRADER_POSITION_LSR":
                    if pt.get("longShortRatio") is not None:
                        row["topTraderPositionLsr"] = float(pt["longShortRatio"])
                elif kind == "TAKER_LSR":
                    if pt.get("buySellRatio") is not None:
                        row["takerBuySellRatio"] = float(pt["buySellRatio"])
                    if pt.get("buyVol") is not None:
                        row["takerBuyVol"] = float(pt["buyVol"])
                    if pt.get("sellVol") is not None:
                        row["takerSellVol"] = float(pt["sellVol"])

        if not rows:
            return _unavailable(f"derivatives history unavailable for {symbol} {period}")
        out: dict[str, Any] = {
            "available": True,
            "symbol": symbol,
            "period": period,
            "timezone": "UTC+8",
            "series": [rows[k] for k in sorted(rows)],
        }
        if unavailable:
            out["unavailable"] = unavailable
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    # ---- News (2: news_search + news_archive) ----

    @staticmethod
    def _news_rows(flashes: Sequence[LocalizedNewsFlash]) -> str:
        return json.dumps(
            [{"title": f.title, "content": f.content, "source": f.url, "time": f.time_str} for f in flashes],
            ensure_ascii=False,
            separators=(",", ":"),
        )

    async def news_search(self, args: dict[str, Any]) -> str:
        if self.news_svc is None:
            return _unavailable("news feed unavailable")
        keyword_raw = args.get("keyword")
        keyword = str(keyword_raw).strip() if keyword_raw and str(keyword_raw).strip() else None
        hours_raw = args.get("hours")
        archive = keyword is not None or hours_raw is not None
        if archive:
            hours = max(1, min(NEWS_MAX_HOURS, int(hours_raw) if hours_raw is not None else NEWS_DEFAULT_HOURS))
            now = self._now_ms()
            flashes = await self.news_svc.search_localized(
                keyword=keyword,
                from_ms=now - hours * 3_600_000,
                to_ms=now + 1,
                limit=NEWS_ARCHIVE_LIMIT,
                lang=self.lang,
            )
            return self._news_rows(flashes)
        flashes = await self.news_svc.latest_localized(self.lang)
        if not flashes:
            return _unavailable("news feed unavailable")
        return self._news_rows(flashes)

    async def news_archive(self, args: dict[str, Any]) -> str:
        if self.news_svc is None:
            return _unavailable("news archive unavailable")
        from_ms = parse_sgt(str(args["from"]))
        to_ms = parse_sgt(str(args["to"]))
        keyword_raw = args.get("keyword")
        keyword = str(keyword_raw).strip() if keyword_raw and str(keyword_raw).strip() else None
        flashes = await self.news_svc.search_localized(
            keyword=keyword,
            from_ms=from_ms,
            to_ms=to_ms,
            limit=NEWS_ARCHIVE_LIMIT,
            lang=self.lang,
        )
        return self._news_rows(flashes)

    # ---- Economic Calendar (1) ----

    async def econ_calendar(self, args: dict[str, Any]) -> str:
        if self.econ_repo is None:
            return _unavailable("economic calendar unavailable")
        now = self._now_ms()
        indicator_raw = args.get("indicator")
        keyword = str(indicator_raw).strip() if indicator_raw and str(indicator_raw).strip() else None

        def _fmt_rows(items: Sequence[Any]) -> list[dict[str, Any]]:
            out_rows: list[dict[str, Any]] = []
            for r in items:
                o: dict[str, Any] = {"time": format_sgt(r.event_time), "title": r.title}
                if r.actual is not None:
                    o["actual"] = r.actual
                if r.forecast is not None:
                    o["forecast"] = r.forecast
                if r.previous is not None:
                    o["previous"] = r.previous
                out_rows.append(o)
            return out_rows

        out: dict[str, Any] = {
            "available": True,
            "country": ECON_COUNTRY,
            "timezone": "UTC+8",
            "now": format_sgt(now),
        }
        if keyword is None:
            rows = [
                r
                for r in await self.econ_repo.select_window(now - ECON_PAST_MS, now + ECON_AHEAD_MS)
                if r.country == ECON_COUNTRY
            ]
            out["published"] = _fmt_rows([r for r in rows if r.event_time <= now])
            out["upcoming"] = _fmt_rows([r for r in rows if r.event_time > now])
        else:
            rows = await self.econ_repo.select_recent_by_title(ECON_COUNTRY, keyword, ECON_SERIES_LIMIT)
            out["indicator"] = keyword
            out["releases"] = _fmt_rows(rows)
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    # ---- Whales, Fund Flows, Cross Asset (3) ----

    async def whale_positions(self, args: dict[str, Any]) -> str:
        raw_sym = str(args.get("symbol") or "BTCUSDT").strip().upper()
        coin = raw_sym[:-4] if raw_sym.endswith("USDT") else raw_sym
        if self.whales is None:
            return _unavailable(f"no whale snapshot for {coin} (tracked: BTC / ETH / SOL / XRP / DOGE)")
        detail = await self.whales.coin_detail(coin)
        if not detail:
            return _unavailable(f"no whale snapshot for {coin} (tracked: BTC / ETH / SOL / XRP / DOGE)")
        out = {"available": True, **detail}
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    async def fund_flows(self, _args: dict[str, Any]) -> str:
        if self.fund_flows_svc is None:
            return _unavailable("fund flow data unavailable")
        etf = await self.fund_flows_svc.etf_flows()
        stables = await self.fund_flows_svc.stablecoins()
        if etf is None and stables is None:
            return _unavailable("fund flow data unavailable")
        out: dict[str, Any] = {"available": True, "timezone": "UTC+8", "now": format_sgt(self._now_ms())}
        unavailable: list[str] = []
        if etf is None:
            unavailable.append("btcSpotEtf")
        else:
            out["btcSpotEtf"] = etf
        if stables is None:
            unavailable.append("stablecoins")
        else:
            out["stablecoins"] = stables
        if unavailable:
            out["unavailable"] = unavailable
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    async def cross_asset_snapshot(self, _args: dict[str, Any]) -> str:
        if self.cross_assets is None:
            return _unavailable("cross-asset quotes unavailable")
        quotes = await self.cross_assets.snapshot()
        if not quotes:
            return _unavailable("cross-asset quotes unavailable")
        out = {
            "available": True,
            "timezone": "UTC+8",
            "now": format_sgt(self._now_ms()),
            "quotes": quotes,
        }
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    # ---- Web Search (1) ----

    async def web_search(self, args: dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        if not query or self.web_search_exec is None:
            return _unavailable("no web results")
        res = await self.web_search_exec.search(query)
        if res.searched:
            return json.dumps(
                {"answer": res.answer, "sources": [s.to_dict() for s in res.sources]},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        return _unavailable("no web results")

    # ==================== ToolDef Builders ====================

    def market_tool_defs(self) -> list[ToolDef]:
        sym_schema = {
            "type": "object",
            "properties": {"symbol": {"type": "string", "description": "Symbol, e.g. BTCUSDT"}},
            "required": ["symbol"],
        }
        return [
            ToolDef("market_snapshot", "Live market snapshot for a symbol.", sym_schema, self.market_snapshot),
            ToolDef("option_iv", "Deribit ATM IV, skew, and term structure.", sym_schema, self.option_iv),
            ToolDef("funding_history", "Historical perpetual funding rates and mark price.", sym_schema, self.funding_history),
            ToolDef("orderbook_depth", "Top-10 bid/ask orderbook liquidity levels.", sym_schema, self.orderbook_depth),
        ]

    def indicator_tool_defs(self) -> list[ToolDef]:
        base_kline = {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Symbol, e.g. BTCUSDT"},
                "interval": {"type": "string", "enum": ["5m", "15m", "1h", "4h", "1d"], "description": "Interval: 5m/15m/1h/4h/1d"},
                "endTime": {"type": "string", "description": END_TIME_DESC},
            },
            "required": ["symbol", "interval"],
        }
        structure_schema = {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Symbol, e.g. BTCUSDT"},
                "interval": {"type": "string", "enum": ["5m", "15m", "1h", "4h", "1d"], "description": "Interval: 5m/15m/1h/4h/1d"},
                "swingWindow": {"type": "integer", "description": "Swing half-window in bars (default 6)."},
                "lastN": {"type": "integer", "description": "Recent-window size (default 20)."},
                "includeBars": {"type": "boolean", "description": "Include focus_bars (default true)."},
                "includeSwingSegments": {"type": "boolean", "description": "Include segments_swing (default false)."},
                "endTime": {"type": "string", "description": END_TIME_DESC},
            },
            "required": ["symbol", "interval"],
        }
        return [
            ToolDef("klines", "Compact OHLCV bars (192 bars).", base_kline, self.klines),
            ToolDef("indicators", "Full technical indicator readings on closed bars.", base_kline, self.indicators),
            ToolDef("kline_structure", "Swing points, trend/range structure, and volume clusters.", structure_schema, self.kline_structure),
        ]

    def derivatives_tool_def(self) -> ToolDef:
        return ToolDef(
            name="derivatives_history",
            description="Historical OI, long/short ratios, and taker buy/sell ratios.",
            input_schema={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Symbol, e.g. BTCUSDT"},
                    "period": {"type": "string", "enum": ["1h", "4h", "1d"], "description": "Period per point: 1h / 4h / 1d"},
                },
                "required": ["symbol", "period"],
            },
            handler=self.derivatives_history,
        )

    def news_search_tool_def(self) -> ToolDef:
        return ToolDef(
            name="news_search",
            description="Search recent crypto/macro news flashes.",
            input_schema={
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "Keyword to match in title or body"},
                    "hours": {"type": "integer", "description": "Look back hours in archive (1-168; default 24 with keyword)"},
                },
                "required": [],
            },
            handler=self.news_search,
        )

    def news_archive_tool_def(self) -> ToolDef:
        return ToolDef(
            name="news_archive",
            description="Query historical news flashes inside [from, to) UTC+8.",
            input_schema={
                "type": "object",
                "properties": {
                    "from": {"type": "string", "description": 'Range start, "yyyy-MM-dd HH:mm" in UTC+8, inclusive'},
                    "to": {"type": "string", "description": 'Range end, "yyyy-MM-dd HH:mm" in UTC+8, exclusive'},
                    "keyword": {"type": "string", "description": "Optional keyword filter"},
                },
                "required": ["from", "to"],
            },
            handler=self.news_archive,
        )

    def econ_calendar_tool_def(self) -> ToolDef:
        return ToolDef(
            name="econ_calendar",
            description="High-impact US macro calendar events or release series.",
            input_schema={
                "type": "object",
                "properties": {
                    "indicator": {"type": "string", "description": 'Optional keyword matched against event titles, e.g. "Non Farm Payrolls"'},
                },
                "required": [],
            },
            handler=self.econ_calendar,
        )

    def whale_tool_def(self) -> ToolDef:
        return ToolDef(
            name="whale_positions",
            description="Hyperliquid whale long/short notional, avg entry, and liquidation clusters.",
            input_schema={
                "type": "object",
                "properties": {"symbol": {"type": "string", "description": "Symbol, e.g. BTCUSDT"}},
                "required": ["symbol"],
            },
            handler=self.whale_positions,
        )

    def fund_flows_tool_def(self) -> ToolDef:
        return ToolDef(
            name="fund_flows",
            description="Spot BTC/ETH ETF flows and stablecoin supply changes.",
            input_schema={"type": "object", "properties": {}, "required": []},
            handler=self.fund_flows,
        )

    def cross_asset_tool_def(self) -> ToolDef:
        return ToolDef(
            name="cross_asset_snapshot",
            description="Cross-asset macro quotes (DXY, SPX, NDX, Gold, US10Y, Oil, VIX).",
            input_schema={"type": "object", "properties": {}, "required": []},
            handler=self.cross_asset_snapshot,
        )

    def web_search_tool_def(self) -> ToolDef:
        return ToolDef(
            name="web_search",
            description="Search the live web using a dedicated search-only LLM call.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for: a search query or a question"},
                },
                "required": ["query"],
            },
            handler=self.web_search,
        )

    def all_tool_defs(self, *, include_archive: bool = True, include_web_search: bool = True) -> list[ToolDef]:
        defs: list[ToolDef] = [
            *self.market_tool_defs(),
            *self.indicator_tool_defs(),
            self.derivatives_tool_def(),
            self.news_search_tool_def(),
            self.econ_calendar_tool_def(),
            self.whale_tool_def(),
            self.fund_flows_tool_def(),
            self.cross_asset_tool_def(),
        ]
        if include_archive:
            defs.append(self.news_archive_tool_def())
        if include_web_search:
            defs.append(self.web_search_tool_def())
        return defs
