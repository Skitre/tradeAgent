"""Device 5: Behavior Analysis Workflow & Service.

Fetches 7 internal behavior endpoints concurrently from `sim`, runs a single tool-less
CHAT_MAIN LLM call with the JSON schema of `BehaviorAnalysisReport`, validates via
`BehaviorAnalysisReport.is_valid()`, caches 30m positive / 2m negative per `(user_id, lang)`,
emits the full report (with 30d `overview.trend`) via `behavior_report` SSE, and returns
a trimmed JSON (without `trend`) to the chat LLM.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import httpx

from wiib_agent.devices.protocols import (
    EndpointConfig,
    LlmClientFactory,
    LlmClientProtocol,
    LlmMessage,
    PromptCatalogProtocol,
    SimTradeClientProtocol,
    dumps_json,
    extract_json,
    get_default_prompt_catalog,
)
from wiib_common.enums import AgentLang
from wiib_common.schemas import CamelModel, Result

logger = logging.getLogger(__name__)

BEHAVIOR_ENDPOINTS: tuple[str, ...] = (
    "user-profile",
    "portfolio-summary",
    "asset-snapshots",
    "crypto-stats",
    "bstock-stats",
    "futures-stats",
    "prediction-stats",
)


class AssetDistribution(CamelModel):
    category: str
    value: Decimal


class AssetTrend(CamelModel):
    date: str
    total_assets: Decimal


class BehaviorOverview(CamelModel):
    total_assets: Decimal | None = None
    total_profit_pct: Decimal | None = None
    distribution: list[AssetDistribution] | None = None
    trend: list[AssetTrend] | None = None


class CryptoBehavior(CamelModel):
    position_count: int = 0
    total_buy_amount: Decimal | None = None
    total_sell_amount: Decimal | None = None
    leverage_usage: str | None = None


class BStockBehavior(CamelModel):
    position_count: int = 0
    total_buy_amount: Decimal | None = None
    total_sell_amount: Decimal | None = None


class FuturesCategoryStats(CamelModel):
    realized_pnl: Decimal | None = None
    order_count: int = 0


class FuturesCategoryBreakdown(CamelModel):
    crypto: FuturesCategoryStats | None = None
    commodity: FuturesCategoryStats | None = None
    tradfi: FuturesCategoryStats | None = None


class FuturesBehavior(CamelModel):
    realized_pnl: Decimal | None = None
    order_count: int = 0
    direction: str | None = None
    avg_leverage: Decimal | None = None
    stop_loss_rate: Decimal | None = None
    liquidation_count: int = 0
    by_category: FuturesCategoryBreakdown | None = None


class PredictionBehavior(CamelModel):
    frequency: int = 0
    net_profit: Decimal | None = None
    win_rate: Decimal | None = None
    direction_preference: str | None = None


class TradeBehavior(CamelModel):
    crypto: CryptoBehavior | None = None
    bstock: BStockBehavior | None = None
    futures: FuturesBehavior | None = None
    prediction: PredictionBehavior | None = None


class RiskProfile(CamelModel):
    risk_level: str | None = None
    bankrupt_count: int = 0
    max_drawdown: str | None = None
    bankrupt_at: str | None = None


class BehaviorAnalysisReport(CamelModel):
    overview: BehaviorOverview | None = None
    trade_behavior: TradeBehavior | None = None
    risk_profile: RiskProfile | None = None
    suggestions: list[str] | None = None

    def is_valid(self) -> bool:
        """Validate active dimensions matching upstream BehaviorAnalysisReport.isValid()."""
        if (
            self.overview is None
            or self.overview.distribution is None
            or self.overview.total_assets is None
            or self.overview.total_profit_pct is None
        ):
            return False
        if self.trade_behavior is None:
            return False
        crypto = self.trade_behavior.crypto
        if crypto is None or crypto.total_buy_amount is None or crypto.total_sell_amount is None:
            return False
        bstock = self.trade_behavior.bstock
        if bstock is None or bstock.total_buy_amount is None:
            return False
        futures = self.trade_behavior.futures
        if futures is None or futures.realized_pnl is None or futures.avg_leverage is None:
            return False
        pred = self.trade_behavior.prediction
        if pred is None or pred.net_profit is None or pred.win_rate is None:
            return False
        return self.risk_profile is not None and self.suggestions is not None

    def trimmed_for_llm(self) -> dict[str, Any]:
        """Strip 30-day `overview.trend` noise before handing report to the chat LLM."""
        data = self.to_camel_dict()
        overview = data.get("overview")
        if isinstance(overview, dict):
            overview.pop("trend", None)
        return data


class BehaviorDataCollector:
    """Concurrently collects all 7 `/internal/behavior/{userId}/*` sections from `sim`."""

    def __init__(
        self,
        *,
        sim_client: SimTradeClientProtocol | None = None,
        sim_base_url: str = "http://127.0.0.1:8080",
        internal_token: str = "",
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._sim_client = sim_client
        self._sim_base_url = sim_base_url.rstrip("/")
        self._internal_token = internal_token
        self._http_client = http_client
        self._timeout_seconds = timeout_seconds

    async def collect(
        self,
        user_id: int,
        on_section_done: Callable[[int, int], Any] | None = None,
    ) -> list[tuple[str, str]]:
        total = len(BEHAVIOR_ENDPOINTS)
        completed = 0
        lock = asyncio.Lock()

        async def fetch_one(endpoint: str) -> tuple[str, str]:
            nonlocal completed
            payload = await self._fetch_endpoint(user_id, endpoint)
            async with lock:
                completed += 1
                done_count = completed
            if on_section_done is not None:
                res = on_section_done(done_count, total)
                if asyncio.iscoroutine(res):
                    await res
            return endpoint, payload

        results = await asyncio.gather(*(fetch_one(ep) for ep in BEHAVIOR_ENDPOINTS))
        return list(results)

    async def _fetch_endpoint(self, user_id: int, endpoint: str) -> str:
        if self._sim_client is not None:
            return await self._sim_client.fetch_behavior_section(user_id, endpoint)

        url = f"{self._sim_base_url}/internal/behavior/{user_id}/{endpoint}"
        headers = {"X-Internal-Token": self._internal_token} if self._internal_token else {}
        if self._http_client is not None:
            resp = await self._http_client.get(url, headers=headers, timeout=self._timeout_seconds)
            resp.raise_for_status()
            return resp.text
        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.text


class BehaviorAnalysisWorkflow:
    """Single blocking tool-less LLM call over the 7 collected behavior data sections."""

    OUTPUT_SCHEMA: str = json.dumps(
        BehaviorAnalysisReport.model_json_schema(by_alias=True),
        ensure_ascii=False,
    )

    def __init__(
        self,
        collector: BehaviorDataCollector,
        prompts: PromptCatalogProtocol | None = None,
        llm_factory: LlmClientFactory | None = None,
    ) -> None:
        self._collector = collector
        self._prompts = prompts or get_default_prompt_catalog()
        self._llm_factory = llm_factory

    async def run(
        self,
        client: LlmClientProtocol,
        user_id: int,
        lang: AgentLang,
        on_progress: Callable[[str], Any] | None = None,
        *,
        endpoint: EndpointConfig | None = None,
    ) -> str:
        async def emit_progress(text: str) -> None:
            if on_progress is not None:
                res = on_progress(text)
                if asyncio.iscoroutine(res):
                    await res

        async def on_section(done: int, total: int) -> None:
            await emit_progress(
                self._prompts.get(lang, "behavior.progress.collecting", {"done": done, "total": total})
            )

        sections = await self._collector.collect(user_id, on_section)
        await emit_progress(self._prompts.get(lang, "behavior.progress.analyzing"))

        system_prompt = self._prompts.get(lang, "behavior.system", {"schema": self.OUTPUT_SCHEMA})
        user_prompt = self._build_prompt(lang, user_id, sections)

        active_client = client
        if self._llm_factory is not None and endpoint is not None:
            active_client = await self._llm_factory.build_client(
                user_id,
                endpoint=endpoint,
                system_prompt=system_prompt,
                tools=(),
                web_search=False,
            )

        response = await active_client.call([LlmMessage.user(user_prompt)])
        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("Behavior analysis returned empty response")
        return text

    def _build_prompt(self, lang: AgentLang, user_id: int, sections: list[tuple[str, str]]) -> str:
        parts = [self._prompts.get(lang, "behavior.intro", {"userId": user_id})]
        for endpoint, raw_json in sections:
            heading = self._prompts.get(lang, f"behavior.section.{endpoint}")
            parts.append(f"\n## {heading}\n{raw_json}\n")
        return "".join(parts)


class _TtlCache[K, V]:
    """Bounded in-memory TTL cache."""

    def __init__(self, ttl_seconds: float, max_size: int = 10_000, clock: Callable[[], float] | None = None) -> None:
        self._ttl = ttl_seconds
        self._max_size = max_size
        self._clock = clock or time.monotonic
        self._store: dict[K, tuple[float, V]] = {}

    def get(self, key: K) -> V | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self._clock() >= expires_at:
            self._store.pop(key, None)
            return None
        return value

    def put(self, key: K, value: V) -> None:
        if len(self._store) >= self._max_size:
            now = self._clock()
            expired = [k for k, (exp, _) in self._store.items() if now >= exp]
            for k in expired:
                self._store.pop(k, None)
            if len(self._store) >= self._max_size:
                oldest_key = next(iter(self._store))
                self._store.pop(oldest_key, None)
        self._store[key] = (self._clock() + self._ttl, value)

    def clear(self) -> None:
        self._store.clear()


class BehaviorAnalysisService:
    """Admission layer: 30m positive cache, 2m negative cache, global semaphore(10), per-user gate."""

    REPORT_CACHE_TTL_SECONDS = 30 * 60.0
    FAIL_CACHE_TTL_SECONDS = 2 * 60.0
    MAX_CONCURRENT = 10

    def __init__(
        self,
        workflow: BehaviorAnalysisWorkflow,
        prompts: PromptCatalogProtocol | None = None,
        *,
        clock: Callable[[], float] | None = None,
        max_concurrent: int = MAX_CONCURRENT,
    ) -> None:
        self._workflow = workflow
        self._prompts = prompts or get_default_prompt_catalog()
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._in_flight_users: set[tuple[int, AgentLang]] = set()
        self._report_cache: _TtlCache[tuple[int, AgentLang], BehaviorAnalysisReport] = _TtlCache(
            self.REPORT_CACHE_TTL_SECONDS, clock=clock
        )
        self._fail_cache: _TtlCache[tuple[int, AgentLang], str] = _TtlCache(
            self.FAIL_CACHE_TTL_SECONDS, clock=clock
        )

    async def analyze(
        self,
        user_id: int,
        lang: AgentLang,
        client: LlmClientProtocol,
        on_progress: Callable[[str], Any] | None = None,
        *,
        endpoint: EndpointConfig | None = None,
    ) -> Result[BehaviorAnalysisReport]:
        key = (user_id, lang)
        cached = self._report_cache.get(key)
        if cached is not None:
            return Result.ok(cached)

        recent_fail = self._fail_cache.get(key)
        if recent_fail is not None:
            return Result.fail(500, recent_fail)

        if key in self._in_flight_users or self._semaphore.locked():
            return Result.fail(500, self._prompts.get(lang, "behavior.error.busy"))

        self._in_flight_users.add(key)
        await self._semaphore.acquire()
        try:
            result = await self._do_analyze(user_id, lang, client, on_progress, endpoint=endpoint)
            if result.code == 0 and result.data is not None:
                self._report_cache.put(key, result.data)
            else:
                self._fail_cache.put(key, result.msg or "error")
            return result
        finally:
            self._semaphore.release()
            self._in_flight_users.discard(key)

    async def _do_analyze(
        self,
        user_id: int,
        lang: AgentLang,
        client: LlmClientProtocol,
        on_progress: Callable[[str], Any] | None,
        *,
        endpoint: EndpointConfig | None = None,
    ) -> Result[BehaviorAnalysisReport]:
        try:
            raw_text = await self._workflow.run(client, user_id, lang, on_progress, endpoint=endpoint)
        except Exception as exc:
            logger.error("Behavior analysis failed userId=%s: %s", user_id, exc)
            msg = self._prompts.get(lang, "behavior.error.runFailed", {"msg": str(exc)})
            return Result.fail(500, msg)

        try:
            parsed_json = json.loads(extract_json(raw_text))
            report = BehaviorAnalysisReport.model_validate(parsed_json)
        except Exception as exc:
            logger.error("Behavior analysis parse failed userId=%s: %s", user_id, exc)
            return Result.fail(500, self._prompts.get(lang, "behavior.error.parseFailed"))

        if not report.is_valid():
            logger.error("Behavior analysis incomplete fields userId=%s", user_id)
            return Result.fail(500, self._prompts.get(lang, "behavior.error.incomplete"))

        return Result.ok(report)

    async def execute_for_chat(
        self,
        user_id: int,
        lang: AgentLang,
        client: LlmClientProtocol,
        *,
        on_progress: Callable[[str], Any] | None = None,
        on_report: Callable[[BehaviorAnalysisReport], Any] | None = None,
        endpoint: EndpointConfig | None = None,
    ) -> str:
        """Chat tool entrypoint: emits full report SSE and returns trimmed JSON string to LLM."""
        result = await self.analyze(user_id, lang, client, on_progress, endpoint=endpoint)
        if result.code != 0 or result.data is None:
            return dumps_json({"error": result.msg or "Behavior analysis failed"})
        if on_report is not None:
            res = on_report(result.data)
            if asyncio.iscoroutine(res):
                await res
        return dumps_json(result.data.trimmed_for_llm())
