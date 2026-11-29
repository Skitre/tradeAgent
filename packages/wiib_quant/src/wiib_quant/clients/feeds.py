"""External market feeds: BlockBeats news, DefiLlama/TFTC fund flows, Yahoo Finance cross-asset, Deribit IV, and Hyperliquid."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as dt_time
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any
from urllib.parse import quote, urlencode
from zoneinfo import ZoneInfo

import httpx

from wiib_common.config import Settings
from wiib_common.db import Database
from wiib_common.enums import AgentLang
from wiib_common.schemas import NewsEventItem

logger = logging.getLogger(__name__)

_SGT = ZoneInfo("Asia/Singapore")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_USER_AGENT = "wiib/1.0"
_HUNDRED = Decimal("100")
_Q1 = Decimal("0.1")
_Q2 = Decimal("0.01")


def _musd(usd: float) -> Decimal:
    return Decimal(str(usd / 1_000_000.0)).quantize(_Q1, rounding=ROUND_HALF_UP)


# ==================== 1. BlockBeats News, NewsCache & NewsFlashLocalizer ====================


@dataclass(frozen=True, slots=True)
class BlockBeatsConfig:
    api_key: str = ""
    base_url: str = "https://api-pro.theblockbeats.info"
    lang: str = "cn"
    size: int = 20
    expiry_ms: int = 10 * 60 * 1000

    @classmethod
    def from_settings(cls, settings: Settings) -> BlockBeatsConfig:
        return cls(
            api_key=settings.blockbeats_api_key or "",
            base_url=settings.blockbeats_base_url or "https://api-pro.theblockbeats.info",
        )


@dataclass(frozen=True, slots=True)
class NewsFlash:
    id: int
    title: str | None
    content: str | None
    url: str | None
    create_time: str | None

    def plain_content(self) -> str:
        if self.content is None:
            return ""
        return _WHITESPACE_RE.sub(" ", _HTML_TAG_RE.sub(" ", self.content)).strip()


class BlockBeatsClient:
    """Async BlockBeats Pro newsflash client (GET /v1/newsflash/important)."""

    def __init__(
        self,
        config: BlockBeatsConfig | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config or BlockBeatsConfig()
        self._base_url = self.config.base_url.rstrip("/")
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0))

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> BlockBeatsClient:
        return cls(BlockBeatsConfig.from_settings(settings), http_client=http_client)

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def fetch_important(self, page: int = 1, size: int | None = None) -> list[NewsFlash] | None:
        """Fetch important newsflashes; returns None on error or status != 0."""
        qs = urlencode({"page": page, "size": size or self.config.size, "lang": self.config.lang})
        url = f"{self._base_url}/v1/newsflash/important?{qs}"
        try:
            resp = await self._client.get(url, headers={"api-key": self.config.api_key})
            resp.raise_for_status()
            return self.parse(resp.text)
        except Exception as exc:
            logger.warning("[BlockBeats] failed to fetch important flashes: %s", exc)
            return None

    @staticmethod
    def parse(body: str | None) -> list[NewsFlash] | None:
        if not body or not body.strip():
            return None
        try:
            root = json.loads(body)
        except Exception:
            return None
        if not isinstance(root, dict) or root.get("status", -1) != 0:
            logger.warning("[BlockBeats] unexpected status: %s", body[:200])
            return None
        data = root.get("data")
        arr = data.get("data") if isinstance(data, dict) else None
        if not isinstance(arr, list):
            return None
        out: list[NewsFlash] = []
        for item in arr:
            if not isinstance(item, dict):
                continue
            out.append(
                NewsFlash(
                    id=int(item.get("id", 0) or 0),
                    title=item.get("title"),
                    content=item.get("content"),
                    url=item.get("url"),
                    create_time=item.get("create_time"),
                )
            )
        return out


BlockBeatsNewsClient = BlockBeatsClient


class NewsCache:
    """Lazy 10-minute in-memory newsflash cache with stale fallback on upstream error."""

    def __init__(
        self,
        client: BlockBeatsClient,
        config: BlockBeatsConfig | None = None,
        *,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.client = client
        self.config = config or client.config
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._lock = asyncio.Lock()
        self._flashes: list[NewsFlash] = []
        self._last_success_at: int = 0

    async def get_flashes(self) -> list[NewsFlash]:
        async with self._lock:
            now = self._now_ms()
            if self._last_success_at != 0 and now - self._last_success_at <= self.config.expiry_ms:
                return list(self._flashes)
            fetched = await self.client.fetch_important()
            if fetched is not None:
                self._flashes = list(fetched)
                self._last_success_at = now
                logger.info("[NewsCache] refreshed %d flashes", len(fetched))
            else:
                logger.warning("[NewsCache] fetch failed, keeping stale cache (%d flashes)", len(self._flashes))
            return list(self._flashes)


@dataclass(frozen=True, slots=True)
class NewsTranslation:
    source_id: int
    title_en: str | None
    content_en: str | None


@dataclass(frozen=True, slots=True)
class UntranslatedNews:
    source_id: int
    title: str
    content: str | None


@dataclass(frozen=True, slots=True)
class LocalizedFlash:
    id: int
    title: str | None
    plain: str | None
    url: str | None
    create_time: str | None
    translated: bool


class NewsEventRepository:
    """PostgreSQL news_event archive and translation reader/writer."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def insert_ignore(
        self,
        source_id: int,
        title: str,
        content: str | None,
        url: str | None,
        published_at: int,
    ) -> int:
        res = await self.db.execute(
            """
            INSERT INTO news_event (source_id, title, content, url, published_at)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (source_id) DO NOTHING
            """,
            source_id,
            title,
            content,
            url,
            published_at,
        )
        return int(res.split()[-1]) if res and res.split()[-1].isdigit() else 0

    async def select_untranslated(self, limit: int) -> list[UntranslatedNews]:
        rows = await self.db.fetch(
            """
            SELECT source_id, title, content
            FROM news_event
            WHERE translated_model IS NULL
            ORDER BY published_at DESC
            LIMIT $1
            """,
            limit,
        )
        return [
            UntranslatedNews(source_id=int(r["source_id"]), title=r["title"], content=r["content"])
            for r in rows
        ]

    async def update_translation(
        self,
        source_id: int,
        title_en: str | None,
        content_en: str | None,
        translated_model: str,
    ) -> int:
        res = await self.db.execute(
            """
            UPDATE news_event
            SET title_en = $2, content_en = $3, translated_model = $4
            WHERE source_id = $1 AND translated_model IS NULL
            """,
            source_id,
            title_en,
            content_en,
            translated_model,
        )
        return int(res.split()[-1]) if res and res.split()[-1].isdigit() else 0

    async def select_existing_source_ids(self, source_ids: Sequence[int]) -> list[int]:
        if not source_ids:
            return []
        rows = await self.db.fetch(
            "SELECT source_id FROM news_event WHERE source_id = ANY($1::bigint[])",
            list(source_ids),
        )
        return [int(r["source_id"]) for r in rows]

    async def select_translations(self, source_ids: Sequence[int]) -> list[NewsTranslation]:
        if not source_ids:
            return []
        rows = await self.db.fetch(
            """
            SELECT source_id, title_en, content_en
            FROM news_event
            WHERE source_id = ANY($1::bigint[])
            """,
            list(source_ids),
        )
        return [
            NewsTranslation(
                source_id=int(r["source_id"]),
                title_en=r["title_en"],
                content_en=r["content_en"],
            )
            for r in rows
        ]

    async def select_latest(self, limit: int) -> list[NewsEventItem]:
        rows = await self.db.fetch(
            """
            SELECT id, title, content, title_en, content_en, url, published_at
            FROM news_event
            ORDER BY published_at DESC
            LIMIT $1
            """,
            limit,
        )
        return [self._to_item(r) for r in rows]

    async def select_in_range(self, from_ms: int, to_ms: int, limit: int) -> list[NewsEventItem]:
        rows = await self.db.fetch(
            """
            SELECT id, title, content, title_en, content_en, url, published_at
            FROM news_event
            WHERE published_at >= $1 AND published_at < $2
            ORDER BY published_at DESC
            LIMIT $3
            """,
            from_ms,
            to_ms,
            limit,
        )
        return [self._to_item(r) for r in rows]

    async def search(
        self,
        keyword: str | None,
        from_ms: int,
        to_ms: int,
        limit: int,
    ) -> list[NewsEventItem]:
        if keyword is None:
            return await self.select_in_range(from_ms, to_ms, limit)
        pattern = f"%{keyword}%"
        rows = await self.db.fetch(
            """
            SELECT id, title, content, title_en, content_en, url, published_at
            FROM news_event
            WHERE published_at >= $1 AND published_at < $2
              AND (title ILIKE $3 OR content ILIKE $3 OR title_en ILIKE $3 OR content_en ILIKE $3)
            ORDER BY published_at DESC
            LIMIT $4
            """,
            from_ms,
            to_ms,
            pattern,
            limit,
        )
        return [self._to_item(r) for r in rows]

    @staticmethod
    def _to_item(row: Any) -> NewsEventItem:
        return NewsEventItem(
            id=int(row["id"]),
            title=row["title"],
            content=row["content"],
            title_en=row["title_en"],
            content_en=row["content_en"],
            url=row["url"],
            published_at=int(row["published_at"]),
        )


class NewsFlashLocalizer:
    """Applies EN translations from news_event table, falling back to ZH originals when missing."""

    def __init__(self, repo: NewsEventRepository) -> None:
        self.repo = repo

    @staticmethod
    def _has(text: str | None) -> bool:
        return text is not None and bool(text.strip())

    @classmethod
    def _pick(cls, translation: str | None, origin: str | None) -> str | None:
        return translation if cls._has(translation) else origin

    @staticmethod
    def _original(flash: NewsFlash) -> LocalizedFlash:
        return LocalizedFlash(
            id=flash.id,
            title=flash.title,
            plain=flash.plain_content(),
            url=flash.url,
            create_time=flash.create_time,
            translated=False,
        )

    async def localize(self, flashes: Sequence[NewsFlash], lang: AgentLang) -> list[LocalizedFlash]:
        if lang != AgentLang.EN or not flashes:
            return [self._original(f) for f in flashes]
        by_id: dict[int, NewsTranslation] = {}
        try:
            translations = await self.repo.select_translations([f.id for f in flashes])
            for t in translations:
                by_id[t.source_id] = t
        except Exception as exc:
            logger.warning("[NewsI18n] translation query failed, falling back to originals: %s", exc)
            return [self._original(f) for f in flashes]

        out: list[LocalizedFlash] = []
        for f in flashes:
            t = by_id.get(f.id)
            title_en = t.title_en if t is not None else None
            content_en = t.content_en if t is not None else None
            out.append(
                LocalizedFlash(
                    id=f.id,
                    title=self._pick(title_en, f.title),
                    plain=self._pick(content_en, f.plain_content()),
                    url=f.url,
                    create_time=f.create_time,
                    translated=self._has(title_en) or self._has(content_en),
                )
            )
        return out

    async def search(
        self,
        keyword: str | None,
        from_ms: int,
        to_ms: int,
        limit: int,
        lang: AgentLang,
    ) -> list[LocalizedFlash]:
        items = await self.repo.search(keyword, from_ms, to_ms, limit)
        en = lang == AgentLang.EN
        out: list[LocalizedFlash] = []
        for item in items:
            ts = datetime.fromtimestamp(item.published_at / 1000.0, tz=_SGT).strftime("%Y-%m-%d %H:%M:%S")
            out.append(
                LocalizedFlash(
                    id=item.id,
                    title=self._pick(item.title_en, item.title) if en else item.title,
                    plain=self._pick(item.content_en, item.content) if en else item.content,
                    url=item.url,
                    create_time=ts,
                    translated=en and (self._has(item.title_en) or self._has(item.content_en)),
                )
            )
        return out


# ==================== 2. DefiLlama, TFTC & FundFlowService ====================


class _JsonGetClient:
    """Shared async GET helper matching upstream JsonGetClient (User-Agent: wiib/1.0, returns None on error)."""

    def __init__(
        self,
        name: str,
        read_timeout: float,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._name = name
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            headers={"User-Agent": _USER_AGENT},
            timeout=httpx.Timeout(read_timeout, connect=5.0),
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def get_body(self, url: str) -> str | None:
        try:
            resp = await self._client.get(url, headers={"User-Agent": _USER_AGENT})
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            logger.warning("[%s] GET failed url=%s err=%s", self._name, url, exc)
            return None


class DefiLlamaClient(_JsonGetClient):
    STABLECOINS_URL = "https://stablecoins.llama.fi/stablecoins"

    def __init__(self, *, http_client: httpx.AsyncClient | None = None) -> None:
        super().__init__("DefiLlama", 15.0, http_client=http_client)

    async def stablecoins(self) -> str | None:
        return await self.get_body(self.STABLECOINS_URL)


class TftcClient(_JsonGetClient):
    DATA_URL = "https://www.tftc.io/bitcoin-etf-flows/data.json"

    def __init__(self, *, http_client: httpx.AsyncClient | None = None) -> None:
        super().__init__("TFTC", 15.0, http_client=http_client)

    async def etf_flows(self) -> str | None:
        return await self.get_body(self.DATA_URL)


@dataclass(frozen=True, slots=True)
class EtfDay:
    date: str
    net_flow_musd: Decimal


@dataclass(frozen=True, slots=True)
class EtfFlows:
    updated_through: str | None
    total_net_assets_musd: Decimal | None
    cumulative_net_flow_musd: Decimal
    daily: list[EtfDay]
    latest_per_etf_musd: dict[str, Decimal]
    attribution: str | None


@dataclass(frozen=True, slots=True)
class StablecoinMetric:
    mcap_musd: Decimal
    change_7d_musd: Decimal
    change_30d_musd: Decimal


Coin = StablecoinMetric


@dataclass(frozen=True, slots=True)
class Stablecoins:
    total: StablecoinMetric | None
    usdt: StablecoinMetric | None
    usdc: StablecoinMetric | None


class FundFlowService:
    """BTC spot ETF flows (TFTC) + USD stablecoins (DefiLlama) with 1h TTL and 24h stale fallback."""

    TTL_MS = 3_600_000
    MAX_STALE_MS = 86_400_000
    ETF_DAYS = 10

    def __init__(
        self,
        tftc: TftcClient,
        defi_llama: DefiLlamaClient,
        *,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.tftc = tftc
        self.defi_llama = defi_llama
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._etf_slot: tuple[EtfFlows, int] | None = None
        self._stable_slot: tuple[Stablecoins, int] | None = None

    async def etf_flows(self) -> EtfFlows | None:
        async def _load() -> EtfFlows | None:
            raw = await self.tftc.etf_flows()
            return None if raw is None else self.parse_etf(json.loads(raw))

        val, self._etf_slot = await self._cached(self._etf_slot, _load)
        return val

    async def stablecoins(self) -> Stablecoins | None:
        async def _load() -> Stablecoins | None:
            raw = await self.defi_llama.stablecoins()
            return None if raw is None else self.parse_stablecoins(json.loads(raw))

        val, self._stable_slot = await self._cached(self._stable_slot, _load)
        return val

    async def _cached(
        self,
        slot: tuple[Any, int] | None,
        loader: Callable[[], Awaitable[Any]],
    ) -> tuple[Any, tuple[Any, int] | None]:
        now = self._now_ms()
        if slot is not None and now - slot[1] < self.TTL_MS:
            return slot[0], slot
        fresh = None
        try:
            fresh = await loader()
        except Exception as exc:
            logger.warning("[FundFlow] failed to parse response: %s", exc)
        if fresh is not None:
            new_slot = (fresh, now)
            return fresh, new_slot
        if slot is not None and now - slot[1] < self.MAX_STALE_MS:
            return slot[0], slot
        return None, slot

    @classmethod
    def parse_etf(cls, root: dict[str, Any]) -> EtfFlows:
        days: list[dict[str, Any]] = []
        for d in root["days"]:
            net_flow = d.get("netFlowUsd")
            if isinstance(net_flow, (int, float)) and not isinstance(net_flow, bool):
                days.append(d)
        if not days:
            raise ValueError("TFTC response contains no valid days")
        cumulative = sum(float(d["netFlowUsd"]) for d in days)
        daily = [
            EtfDay(date=str(d["date"]), net_flow_musd=_musd(float(d["netFlowUsd"])))
            for d in days[-cls.ETF_DAYS :]
        ]
        latest = days[-1]
        per_etf: dict[str, Decimal] = {}
        raw_per_etf = latest.get("perEtfUsd") or {}
        for k, v in raw_per_etf.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != 0.0:
                per_etf[str(k)] = _musd(float(v))
        raw_assets = latest.get("totalNetAssetsUsd")
        total_assets = (
            _musd(float(raw_assets))
            if isinstance(raw_assets, (int, float)) and not isinstance(raw_assets, bool)
            else None
        )
        return EtfFlows(
            updated_through=root.get("updatedThrough"),
            total_net_assets_musd=total_assets,
            cumulative_net_flow_musd=_musd(cumulative),
            daily=daily,
            latest_per_etf_musd=per_etf,
            attribution=root.get("attribution"),
        )

    @classmethod
    def parse_stablecoins(cls, root: dict[str, Any]) -> Stablecoins:
        total = [0.0, 0.0, 0.0]
        usdt: list[float] | None = None
        usdc: list[float] | None = None
        for asset in root["peggedAssets"]:
            if asset.get("pegType") != "peggedUSD":
                continue
            vals = [
                float(((asset.get("circulating") or {}).get("peggedUSD")) or 0.0),
                float(((asset.get("circulatingPrevWeek") or {}).get("peggedUSD")) or 0.0),
                float(((asset.get("circulatingPrevMonth") or {}).get("peggedUSD")) or 0.0),
            ]
            for i in range(3):
                total[i] += vals[i]
            gecko_id = asset.get("gecko_id")
            if gecko_id == "tether":
                usdt = vals
            elif gecko_id == "usd-coin":
                usdc = vals
        return Stablecoins(
            total=cls._coin(total),
            usdt=cls._coin(usdt),
            usdc=cls._coin(usdc),
        )

    @staticmethod
    def _coin(vals: list[float] | None) -> StablecoinMetric | None:
        if vals is None:
            return None
        return StablecoinMetric(
            mcap_musd=_musd(vals[0]),
            change_7d_musd=_musd(vals[0] - vals[1]),
            change_30d_musd=_musd(vals[0] - vals[2]),
        )


# ==================== 3. Yahoo Finance & CrossAssetService ====================


class YahooFinanceClient(_JsonGetClient):
    BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"

    def __init__(self, *, http_client: httpx.AsyncClient | None = None) -> None:
        super().__init__("Yahoo", 10.0, http_client=http_client)

    async def chart_5d(self, symbol: str) -> str | None:
        encoded = quote(symbol, safe="")
        url = f"{self.BASE_URL}{encoded}?range=5d&interval=1d"
        return await self.get_body(url)


@dataclass(frozen=True, slots=True)
class CrossAssetInstrument:
    symbol: str
    name: str


@dataclass(frozen=True, slots=True)
class CrossAssetQuote:
    symbol: str
    name: str
    price: Decimal
    change_pct_1d: Decimal
    change_pct_5d: Decimal
    time_ms: int


class CrossAssetService:
    """Parallel Yahoo Finance cross-asset snapshot (9 instruments, 1m TTL, 15m stale fallback)."""

    INSTRUMENTS: tuple[CrossAssetInstrument, ...] = (
        CrossAssetInstrument("^GSPC", "S&P 500"),
        CrossAssetInstrument("^IXIC", "Nasdaq Composite"),
        CrossAssetInstrument("ES=F", "S&P 500 futures"),
        CrossAssetInstrument("NQ=F", "Nasdaq 100 futures"),
        CrossAssetInstrument("DX-Y.NYB", "US Dollar Index"),
        CrossAssetInstrument("^TNX", "US 10Y Treasury yield (%)"),
        CrossAssetInstrument("^VIX", "VIX"),
        CrossAssetInstrument("GC=F", "Gold futures (USD/oz)"),
        CrossAssetInstrument("CL=F", "WTI crude futures (USD/bbl)"),
    )
    TTL_MS = 60_000
    MAX_STALE_MS = 15 * 60_000

    def __init__(
        self,
        yahoo: YahooFinanceClient,
        *,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.yahoo = yahoo
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._cached: tuple[list[CrossAssetQuote], int] | None = None

    async def snapshot(self) -> list[CrossAssetQuote]:
        hit = self._cached
        now = self._now_ms()
        if hit is not None and now - hit[1] < self.TTL_MS:
            return list(hit[0])
        fresh = await self._fetch()
        if fresh:
            self._cached = (fresh, now)
            return list(fresh)
        if hit is not None and now - hit[1] < self.MAX_STALE_MS:
            return list(hit[0])
        return []

    async def _fetch(self) -> list[CrossAssetQuote]:
        raws = await asyncio.gather(*(self.yahoo.chart_5d(inst.symbol) for inst in self.INSTRUMENTS))
        out: list[CrossAssetQuote] = []
        for inst, raw in zip(self.INSTRUMENTS, raws, strict=True):
            if raw is None:
                continue
            try:
                parsed = json.loads(raw, parse_float=Decimal)
                meta = parsed["chart"]["result"][0]["meta"]
                out.append(self.parse(inst, meta))
            except Exception as exc:
                logger.warning("[CrossAsset] failed to parse %s: %s", inst.symbol, exc)
        return out

    @staticmethod
    def parse(inst: CrossAssetInstrument, meta: dict[str, Any]) -> CrossAssetQuote:
        price = Decimal(str(meta["regularMarketPrice"]))
        prev_5d = Decimal(str(meta["chartPreviousClose"]))
        pct_5d = ((price - prev_5d) * _HUNDRED / prev_5d).quantize(_Q2, rounding=ROUND_HALF_UP)
        pct_1d = Decimal(str(meta["regularMarketChangePercent"])).quantize(_Q2, rounding=ROUND_HALF_UP)
        return CrossAssetQuote(
            symbol=inst.symbol,
            name=inst.name,
            price=price.quantize(_Q2, rounding=ROUND_HALF_UP),
            change_pct_1d=pct_1d,
            change_pct_5d=pct_5d,
            time_ms=int(meta["regularMarketTime"]) * 1000,
        )


# ==================== 4. DeribitClient & DeribitOptionBook ====================


@dataclass(frozen=True, slots=True)
class OptionQuote:
    strike: float
    call: bool
    mark_iv: float


class DeribitOptionBook:
    """Parser for Deribit get_book_summary_by_currency sorted ascending by expiry date."""

    EXPIRY_TIME_UTC = dt_time(8, 0, tzinfo=UTC)
    _EXPIRY_RE = re.compile(r"^(\d{1,2})([A-Z]{3})(\d{2})$")
    _ENGLISH_MONTHS: dict[str, int] = {
        "JAN": 1,
        "FEB": 2,
        "MAR": 3,
        "APR": 4,
        "MAY": 5,
        "JUN": 6,
        "JUL": 7,
        "AUG": 8,
        "SEP": 9,
        "OCT": 10,
        "NOV": 11,
        "DEC": 12,
    }

    def __init__(self, underlying_price: float, by_expiry: dict[date, list[OptionQuote]]) -> None:
        self._underlying_price = underlying_price
        # Always maintain ascending date order
        self._by_expiry = dict(sorted(by_expiry.items(), key=lambda kv: kv[0]))

    @classmethod
    def _parse_expiry(cls, token: str) -> date:
        m = cls._EXPIRY_RE.match(token.upper())
        if m is None:
            raise ValueError(f"invalid Deribit expiry token: {token!r}")
        month = cls._ENGLISH_MONTHS.get(m.group(2))
        if month is None:
            raise ValueError(f"unknown Deribit month: {m.group(2)!r}")
        return date(2000 + int(m.group(3)), month, int(m.group(1)))

    @classmethod
    def parse(cls, book_summary_json: str | None) -> DeribitOptionBook:
        by_expiry: dict[date, list[OptionQuote]] = {}
        underlying = 0.0
        if not book_summary_json or not book_summary_json.strip():
            return cls(underlying, by_expiry)
        root = json.loads(book_summary_json)
        results = root.get("result") if isinstance(root, dict) else None
        if not isinstance(results, list):
            return cls(underlying, by_expiry)
        for item in results:
            if not isinstance(item, dict):
                continue
            mark_iv = float(item.get("mark_iv") or 0.0)
            if mark_iv <= 0.0:
                continue
            if underlying <= 0.0:
                underlying = float(item.get("underlying_price") or 0.0)
            name = item.get("instrument_name")
            if not isinstance(name, str):
                continue
            parts = name.split("-")
            if len(parts) < 4:
                continue
            if parts[3] == "C":
                is_call = True
            elif parts[3] == "P":
                is_call = False
            else:
                continue
            try:
                strike = float(parts[2].replace("d", "."))
                expiry = cls._parse_expiry(parts[1])
            except ValueError:
                continue
            by_expiry.setdefault(expiry, []).append(OptionQuote(strike=strike, call=is_call, mark_iv=mark_iv))
        return cls(underlying, by_expiry)

    @property
    def is_empty(self) -> bool:
        return not self._by_expiry

    @property
    def underlying_price(self) -> float:
        return self._underlying_price

    @property
    def by_expiry(self) -> dict[date, list[OptionQuote]]:
        return self._by_expiry

    def expiring_after(self, cutoff: datetime) -> dict[date, list[OptionQuote]]:
        cutoff_utc = cutoff.astimezone(UTC) if cutoff.tzinfo is not None else cutoff.replace(tzinfo=UTC)
        out: dict[date, list[OptionQuote]] = {}
        for exp_date, quotes in self._by_expiry.items():
            settle = datetime.combine(exp_date, self.EXPIRY_TIME_UTC)
            if settle > cutoff_utc:
                out[exp_date] = quotes
        return out

    @staticmethod
    def atm_call_iv(quotes: Iterable[OptionQuote], spot: float) -> float:
        best = 0.0
        best_dist = float("inf")
        for q in quotes:
            if not q.call:
                continue
            dist = abs(q.strike - spot)
            if dist < best_dist:
                best_dist = dist
                best = q.mark_iv
        return best


def compute_deribit_iv_metrics(
    book_summary_json: str | None,
    spot: Decimal | float | None,
    now: datetime | None = None,
) -> tuple[float, float, float]:
    """Compute (atm_iv, iv_skew_25d, iv_term_slope) from Deribit option book summary.

    - Keeps expiries settling strictly after `now + 1 day` with >= 4 quotes.
    - ATM IV: call quote closest to `spot` on nearest valid expiry.
    - 25d skew: mean(OTM call IV in [1.05*S, 1.08*S]) - mean(OTM put IV in [0.92*S, 0.95*S]).
    - Term slope: next-expiry ATM call IV - nearest-expiry ATM call IV (0 if < 2 expiries).
    """
    if not book_summary_json or not book_summary_json.strip() or spot is None:
        return (0.0, 0.0, 0.0)
    try:
        spot_f = float(spot)
        if spot_f <= 0.0:
            return (0.0, 0.0, 0.0)
        ref_now = now or datetime.now(tz=UTC)
        groups = [
            quotes
            for quotes in DeribitOptionBook.parse(book_summary_json)
            .expiring_after(ref_now + timedelta(days=1))
            .values()
            if len(quotes) >= 4
        ]
        if not groups:
            return (0.0, 0.0, 0.0)
        near = groups[0]
        atm_iv = DeribitOptionBook.atm_call_iv(near, spot_f)

        otm_call_lo, otm_call_hi = spot_f * 1.05, spot_f * 1.08
        otm_put_lo, otm_put_hi = spot_f * 0.92, spot_f * 0.95
        call_ivs = [q.mark_iv for q in near if q.call and otm_call_lo <= q.strike <= otm_call_hi]
        put_ivs = [q.mark_iv for q in near if not q.call and otm_put_lo <= q.strike <= otm_put_hi]
        call_avg = sum(call_ivs) / len(call_ivs) if call_ivs else 0.0
        put_avg = sum(put_ivs) / len(put_ivs) if put_ivs else 0.0
        skew_25d = (call_avg - put_avg) if (call_avg > 0.0 and put_avg > 0.0) else 0.0

        term_slope = 0.0
        if len(groups) >= 2:
            far_atm_iv = DeribitOptionBook.atm_call_iv(groups[1], spot_f)
            if atm_iv > 0.0 and far_atm_iv > 0.0:
                term_slope = far_atm_iv - atm_iv
        return (atm_iv, skew_25d, term_slope)
    except Exception as exc:
        logger.warning("[Deribit] failed to compute IV metrics: %s", exc)
        return (0.0, 0.0, 0.0)


class DeribitClient:
    """Public unauthenticated Deribit REST client for DVOL (BTC/ETH) and option book summary (BTC/ETH/SOL/XRP)."""

    BASE_URL = "https://www.deribit.com/api/v2/public"
    INVERSE: frozenset[str] = frozenset(("BTC", "ETH"))
    LINEAR: frozenset[str] = frozenset(("SOL", "XRP"))

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0))
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @classmethod
    def supports(cls, currency: str | None) -> bool:
        return cls.book_currency(currency) is not None

    @classmethod
    def has_dvol(cls, currency: str | None) -> bool:
        return currency is not None and currency.upper() in cls.INVERSE

    @classmethod
    def book_currency(cls, currency: str | None) -> str | None:
        if currency is None:
            return None
        coin = currency.upper()
        if coin in cls.INVERSE:
            return coin
        if coin in cls.LINEAR:
            return "USDC"
        return None

    async def get_dvol_index(self, currency: str, resolution: int = 3600) -> str | None:
        if not self.has_dvol(currency):
            return None
        end_ms = self._now_ms()
        start_ms = end_ms - 3_600_000 * 6
        qs = urlencode(
            {
                "currency": currency.upper(),
                "resolution": resolution,
                "start_timestamp": start_ms,
                "end_timestamp": end_ms,
            }
        )
        url = f"{self.BASE_URL}/get_volatility_index_data?{qs}"
        try:
            resp = await self._client.get(url)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            logger.warning("[Deribit] DVOL fetch failed: %s", exc)
            return None

    async def get_book_summary_by_currency(self, currency: str) -> str | None:
        book_ccy = self.book_currency(currency)
        if book_ccy is None:
            return None
        qs = urlencode({"currency": book_ccy, "kind": "option"})
        url = f"{self.BASE_URL}/get_book_summary_by_currency?{qs}"
        try:
            resp = await self._client.get(url)
            resp.raise_for_status()
            raw = resp.text
            if book_ccy == "USDC":
                return self.filter_book(raw, f"{currency.upper()}_USDC-")
            return raw
        except Exception as exc:
            logger.warning("[Deribit] bookSummary fetch failed: %s", exc)
            return None

    @staticmethod
    def filter_book(raw: str | None, prefix: str) -> str | None:
        if raw is None:
            return None
        parsed = json.loads(raw)
        items = parsed.get("result") if isinstance(parsed, dict) else []
        kept = [
            item
            for item in (items or [])
            if isinstance(item, dict) and str(item.get("instrument_name", "")).startswith(prefix)
        ]
        return json.dumps({"result": kept}, separators=(",", ":"))


# ==================== 5. HyperliquidClient ====================


class HyperliquidBucket(StrEnum):
    POOL = "POOL"
    POLL = "POLL"


@dataclass(frozen=True, slots=True)
class HyperliquidPosition:
    coin: str
    szi: Decimal
    entry_px: Decimal
    position_value: Decimal
    leverage: int
    liquidation_px: Decimal | None
    unrealized_pnl: Decimal


@dataclass(frozen=True, slots=True)
class HyperliquidAccountState:
    account_value: Decimal
    positions: list[HyperliquidPosition]


@dataclass(frozen=True, slots=True)
class HyperliquidSubAccount:
    address: str
    state: HyperliquidAccountState


@dataclass(frozen=True, slots=True)
class HyperliquidAssetCtx:
    coin: str
    mark_px: Decimal
    open_interest: Decimal


class RateLimitedException(RuntimeError):
    """Raised on Hyperliquid HTTP 429; freezes both weight buckets for 60 seconds."""

    def __init__(self) -> None:
        super().__init__("Hyperliquid 429")


class _WeightBucket:
    """Linear-refill token bucket sized to per-minute weight budget."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.tokens: float = float(per_minute)
        self.last_refill: int | None = None
        self.lock = asyncio.Lock()

    def refill(self, now: int) -> None:
        if self.last_refill is None:
            self.last_refill = now
            return
        if now > self.last_refill:
            self.tokens = min(
                float(self.per_minute),
                self.tokens + (now - self.last_refill) * self.per_minute / 60_000.0,
            )
            self.last_refill = now

    def ms_until(self, weight: int) -> int:
        return max(1, math.ceil((weight - self.tokens) * 60_000.0 / self.per_minute))


def _dec_or_none(val: Any) -> Decimal | None:
    if val is None:
        return None
    return Decimal(str(val))


def _parse_leaderboard_rows_from_chunks(
    chunks: Iterable[str],
    min_account_value: Decimal,
) -> list[str]:
    """Incremental streaming parser for {"leaderboardRows": [{...}, ...]} without loading full JSON tree."""
    decoder = json.JSONDecoder()
    buf = ""
    found_key = False
    in_array = False
    done = False
    out: list[str] = []

    for chunk in chunks:
        if done:
            break
        buf += chunk
        while True:
            if not found_key:
                idx = buf.find('"leaderboardRows"')
                if idx < 0:
                    # Keep tail in case key straddles chunk boundary
                    buf = buf[-32:]
                    break
                buf = buf[idx + len('"leaderboardRows"') :]
                found_key = True

            if not in_array:
                arr_idx = buf.find("[")
                if arr_idx < 0:
                    break
                buf = buf[arr_idx + 1 :]
                in_array = True

            # Parse objects inside leaderboardRows array
            pos = 0
            n = len(buf)
            while pos < n and buf[pos] in " \t\r\n,":
                pos += 1
            if pos >= n:
                buf = ""
                break
            if buf[pos] == "]":
                done = True
                break
            if buf[pos] != "{":
                raise ValueError(f"Expected object in leaderboardRows at char {buf[pos]!r}")
            try:
                obj, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                # Incomplete object; preserve from pos and wait for next chunk
                buf = buf[pos:]
                break
            buf = buf[end:]
            if isinstance(obj, dict):
                addr = obj.get("ethAddress")
                raw_val = obj.get("accountValue")
                try:
                    if addr is not None and raw_val is not None:
                        val = Decimal(str(raw_val))
                        if val >= min_account_value:
                            out.append(str(addr))
                except Exception:
                    logger.warning(
                        "[Hyperliquid] bad leaderboard row address=%s accountValue=%s",
                        addr,
                        raw_val,
                    )

    if not found_key or not in_array:
        raise ValueError("leaderboard response missing leaderboardRows array")
    return out


class HyperliquidClient:
    """Async Hyperliquid read client: 4 /info endpoints + streaming S3 leaderboard, dual token buckets, Semaphore(8), shared 60s 429 freeze."""

    INFO_URL = "https://api.hyperliquid.xyz/info"
    DEFAULT_LEADERBOARD_URL = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"

    W_CLEARINGHOUSE_STATE = 2
    W_META_AND_ASSET_CTXS = 20
    W_SUB_ACCOUNTS = 20
    W_USER_ROLE = 60
    FREEZE_MS = 60_000

    def __init__(
        self,
        *,
        pool_weight_per_minute: int = 800,
        poll_weight_per_minute: int = 300,
        max_in_flight: int = 8,
        leaderboard_url: str = DEFAULT_LEADERBOARD_URL,
        http_client: httpx.AsyncClient | None = None,
        now_ms: Callable[[], int] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
        post_fn: Callable[[str], Awaitable[str]] | None = None,
        leaderboard_stream_fn: Callable[[str], AsyncIterator[str]] | None = None,
    ) -> None:
        if pool_weight_per_minute < self.W_USER_ROLE or poll_weight_per_minute < self.W_META_AND_ASSET_CTXS:
            raise ValueError(
                "weight_per_minute must be >= single request weight (pool >= 60, poll >= 20)"
            )
        self.leaderboard_url = leaderboard_url
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=10.0))
        self._pool = _WeightBucket(pool_weight_per_minute)
        self._poll = _WeightBucket(poll_weight_per_minute)
        self._in_flight = asyncio.Semaphore(max_in_flight)
        self._frozen_until: int = 0

        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._sleeper: Callable[[float], Awaitable[None]] = sleeper or asyncio.sleep
        self._post_fn: Callable[[str], Awaitable[str]] = post_fn or self._http_post
        self._leaderboard_stream_fn = leaderboard_stream_fn

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # ==================== 4 /info Endpoints ====================

    async def clearinghouse_state(
        self,
        user: str,
        bucket: HyperliquidBucket = HyperliquidBucket.POLL,
    ) -> HyperliquidAccountState:
        """Weight 2."""
        payload = json.dumps({"type": "clearinghouseState", "user": user}, separators=(",", ":"))
        raw = await self._call(bucket, self.W_CLEARINGHOUSE_STATE, payload)
        return self.parse_state(json.loads(raw))

    async def meta_and_asset_ctxs(
        self,
        bucket: HyperliquidBucket = HyperliquidBucket.POLL,
    ) -> list[HyperliquidAssetCtx]:
        """Weight 20."""
        raw = await self._call(bucket, self.W_META_AND_ASSET_CTXS, '{"type":"metaAndAssetCtxs"}')
        root = json.loads(raw)
        universe = root[0]["universe"]
        ctxs = root[1]
        out: list[HyperliquidAssetCtx] = []
        for meta, ctx in zip(universe, ctxs, strict=False):
            out.append(
                HyperliquidAssetCtx(
                    coin=str(meta["name"]),
                    mark_px=Decimal(str(ctx["markPx"])),
                    open_interest=Decimal(str(ctx["openInterest"])),
                )
            )
        return out

    async def sub_accounts(
        self,
        user: str,
        bucket: HyperliquidBucket = HyperliquidBucket.POOL,
    ) -> list[HyperliquidSubAccount]:
        """Weight 20; literal 'null' body maps to empty list."""
        payload = json.dumps({"type": "subAccounts", "user": user}, separators=(",", ":"))
        raw = await self._call(bucket, self.W_SUB_ACCOUNTS, payload)
        if raw.strip() == "null":
            return []
        arr = json.loads(raw)
        return [
            HyperliquidSubAccount(
                address=str(item["subAccountUser"]),
                state=self.parse_state(item["clearinghouseState"]),
            )
            for item in arr
        ]

    async def user_role(
        self,
        user: str,
        bucket: HyperliquidBucket = HyperliquidBucket.POOL,
    ) -> str | None:
        """Weight 60."""
        payload = json.dumps({"type": "userRole", "user": user}, separators=(",", ":"))
        raw = await self._call(bucket, self.W_USER_ROLE, payload)
        parsed = json.loads(raw)
        role = parsed.get("role")
        return str(role) if role is not None else None

    @staticmethod
    def parse_state(state: dict[str, Any]) -> HyperliquidAccountState:
        account_value = Decimal(str(state["marginSummary"]["accountValue"]))
        positions: list[HyperliquidPosition] = []
        for item in state.get("assetPositions") or []:
            p = item["position"]
            lev = p.get("leverage") or {}
            positions.append(
                HyperliquidPosition(
                    coin=str(p["coin"]),
                    szi=Decimal(str(p["szi"])),
                    entry_px=Decimal(str(p["entryPx"])),
                    position_value=Decimal(str(p["positionValue"])),
                    leverage=int(lev.get("value", 0)),
                    liquidation_px=_dec_or_none(p.get("liquidationPx")),
                    unrealized_pnl=Decimal(str(p["unrealizedPnl"])),
                )
            )
        return HyperliquidAccountState(account_value=account_value, positions=positions)

    # ==================== Streaming S3 Leaderboard (No Weight Bucket) ====================

    async def leaderboard(self, min_account_value: Decimal) -> list[str]:
        """Stream-parse leaderboardRows and return ethAddresses with accountValue >= min_account_value."""
        try:
            chunks: list[str] = []
            if self._leaderboard_stream_fn is not None:
                async for piece in self._leaderboard_stream_fn(self.leaderboard_url):
                    chunks.append(piece)
                return _parse_leaderboard_rows_from_chunks(chunks, min_account_value)

            async with self._client.stream("GET", self.leaderboard_url) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"leaderboard HTTP {resp.status_code}")
                decoder = json.JSONDecoder()
                buf = ""
                found_key = False
                in_array = False
                done = False
                out: list[str] = []
                async for piece in resp.aiter_text():
                    if done:
                        break
                    buf += piece
                    while True:
                        if not found_key:
                            idx = buf.find('"leaderboardRows"')
                            if idx < 0:
                                buf = buf[-32:]
                                break
                            buf = buf[idx + len('"leaderboardRows"') :]
                            found_key = True
                        if not in_array:
                            arr_idx = buf.find("[")
                            if arr_idx < 0:
                                break
                            buf = buf[arr_idx + 1 :]
                            in_array = True
                        pos = 0
                        n = len(buf)
                        while pos < n and buf[pos] in " \t\r\n,":
                            pos += 1
                        if pos >= n:
                            buf = ""
                            break
                        if buf[pos] == "]":
                            done = True
                            break
                        if buf[pos] != "{":
                            raise ValueError(f"Expected object in leaderboardRows at char {buf[pos]!r}")
                        try:
                            obj, end = decoder.raw_decode(buf, pos)
                        except json.JSONDecodeError:
                            buf = buf[pos:]
                            break
                        buf = buf[end:]
                        if isinstance(obj, dict):
                            addr = obj.get("ethAddress")
                            raw_val = obj.get("accountValue")
                            try:
                                if (
                                    addr is not None
                                    and raw_val is not None
                                    and Decimal(str(raw_val)) >= min_account_value
                                ):
                                    out.append(str(addr))
                            except Exception:
                                logger.warning(
                                    "[Hyperliquid] bad leaderboard row address=%s accountValue=%s",
                                    addr,
                                    raw_val,
                                )
                if not found_key or not in_array:
                    raise ValueError("leaderboard response missing leaderboardRows array")
                return out
        except Exception as exc:
            raise RuntimeError(f"leaderboard download/parse failed: {exc}") from exc

    # ==================== Rate Limiting & 429 Freeze ====================

    def _bucket(self, bucket: HyperliquidBucket) -> _WeightBucket:
        return self._pool if bucket == HyperliquidBucket.POOL else self._poll

    @property
    def frozen_until(self) -> int:
        return self._frozen_until

    async def available_weight(self, bucket: HyperliquidBucket) -> float:
        b = self._bucket(bucket)
        async with b.lock:
            b.refill(self._now_ms())
            return b.tokens

    async def _acquire(self, bucket: _WeightBucket, weight: int) -> None:
        while True:
            async with bucket.lock:
                now = self._now_ms()
                bucket.refill(now)
                frozen = self._frozen_until - now
                if frozen <= 0 and bucket.tokens >= weight:
                    bucket.tokens -= weight
                    return
                wait_ms = frozen if frozen > 0 else bucket.ms_until(weight)
            await self._sleeper(wait_ms / 1000.0)

    async def _call(self, bucket: HyperliquidBucket, weight: int, body: str) -> str:
        await self._acquire(self._bucket(bucket), weight)
        async with self._in_flight:
            frozen = self._frozen_until - self._now_ms()
            if frozen > 0:
                await self._sleeper(frozen / 1000.0)
            try:
                return await self._post_fn(body)
            except RateLimitedException:
                self._frozen_until = self._now_ms() + self.FREEZE_MS
                logger.warning("[Hyperliquid] 429 received; freezing both buckets for %ds", self.FREEZE_MS // 1000)
                raise

    async def _http_post(self, body: str) -> str:
        try:
            resp = await self._client.post(
                self.INFO_URL,
                content=body.encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
        except Exception as exc:
            raise RuntimeError(f"Hyperliquid request failed: {exc}") from exc
        if resp.status_code == 429:
            raise RateLimitedException()
        if resp.status_code != 200:
            raise RuntimeError(f"Hyperliquid HTTP {resp.status_code}: {resp.text[:200]}")
        return resp.text
