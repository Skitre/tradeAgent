"""FastAPI application (`:8082`), concrete Core<->Devices bridges, and runtime wiring for `wiib_agent`.

Mounts:
- Health: `GET /health`.
- `wiib_agent` core routes: `/api/ai/llm-endpoints/**`, `/api/admin/ai-agent/**`, `/api/ai/quant/{news,econ-calendar/**}`.
- `wiib_agent` 7 LLM Devices: `/api/ai/trader/**`, `/api/ai/workbench/**`, `/api/ai/prompt-gen/**`, `/api/ai/backtest/replay/coach`.
- `wiib_quant` embedded module: all 23 quant endpoints (`backtest`, `strategies`, `testnet`, `research`, `whale`).

Exported ASGI target for `docker-compose.yml` & `start-local.sh`: `wiib_agent.app:app`.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from fastapi import FastAPI

from wiib_agent.byok import (
    CHAT_LIGHT,
    CHAT_MAIN,
    AdminAgentDeps,
    AiAgentRuntimeManager,
    ApiKeyCrypto,
    BaseUrlGuard,
    InMemoryAdminRuntimeRepository,
    InMemoryLlmEndpointRepository,
    LlmEndpointService,
    PgAdminRuntimeRepository,
    PgLlmEndpointRepository,
    UserLlmEndpointRow,
    create_admin_ai_agent_router,
    create_llm_endpoints_router,
)
from wiib_agent.chat import (
    ApprovalRegistry,
    ChatConcurrencyGate,
    ChildRunRegistry,
    DeepAnalysisService,
    DelegateRunner,
    InMemoryChatContextStore,
    InMemoryChatHistoryService,
    InMemoryDeepAnalysisRepository,
    NarrativeVerificationService,
    PgChatContextStore,
    PgChatHistoryService,
    PgDeepAnalysisRepository,
    TraderPickerGate,
    WorkbenchPrefService,
    WorkbenchRunRegistry,
    WorkbenchService,
    create_workbench_router,
)
from wiib_agent.devices import (
    BehaviorAnalysisService,
    BehaviorAnalysisWorkflow,
    BehaviorDataCollector,
    InMemoryPromptGenStore,
    PgPromptGenStore,
    PromptGenFacts,
    PromptGenService,
    ReplayCoachService,
    create_prompt_gen_router,
    create_replay_coach_router,
)
from wiib_agent.devices.protocols import (
    SGT,
    EndpointConfig,
    KlineBarData,
    KlineClosedEventData,
    LlmClientFactory,
    LlmClientProtocol,
    LlmMessage,
    LlmResponse,
    LlmStreamChunk,
    PromptCatalogProtocol,
    ReactLoopOptions,
    ReactLoopResult,
    ReactLoopRunner,
    SearchEventData,
    SearchSource,
    SimpleReactLoopRunner,
    ToolCallItem,
    ToolDef,
    ToolResultItem,
    UsageSnapshot,
    UserLangResolverProtocol,
    dumps_json,
    now_ms,
)
from wiib_agent.learning import (
    DebriefRunner,
    ExperienceLedger,
    InMemoryExperienceRepository,
    PgExperienceRepository,
    ReviewMaterialAssembler,
    ReviewRunner,
    ReviewScheduler,
)
from wiib_agent.learning.case_files import CaseFileBuilder
from wiib_agent.llm import (
    ByokModelBuilder,
    LlmClient,
    Message,
    ModelCallLimiter,
    PromptCatalog,
    ReactLoop,
    ReactOptions,
    Role,
    ToolCall,
    ToolContext,
    ToolResult,
    WebSearchExecutor,
    get_prompt_catalog,
)
from wiib_agent.llm.types import ToolDef as CoreToolDef
from wiib_agent.news import (
    InMemoryEconCalendarRepository,
    InMemoryNewsEventRepository,
    NewsEventCollector,
    NewsTranslator,
    PgEconCalendarRepository,
    PgNewsEventRepository,
    PublicQuantDeps,
    create_public_quant_router,
)
from wiib_agent.tools import (
    AccountGate,
    ArmedWatchRecord,
    ChildRunSpawnResult,
    DataTools,
    DeviceTools,
    LocalizedNewsFlash,
    LocatedTrader,
    ToolRegistry,
    TradeTools,
    WakeCtx,
    WorkbenchTools,
)
from wiib_agent.tools.trade_tools import AccountGates, TradeGuard
from wiib_agent.tools.trade_tools import TraderSpec as CoreTraderSpec
from wiib_agent.trader import (
    AiTraderPlanRecord,
    AiTraderRecord,
    AiTraderWatchRecord,
    EquityDropSentinel,
    InMemoryTraderRepository,
    PgTraderRepository,
    PresetExecutor,
    TradeEventListener,
    TraderActionService,
    TradeRecordService,
    TraderLiveHub,
    TraderPromptAssembler,
    TraderRepository,
    TraderScheduler,
    TraderService,
    TraderWakeupRunner,
    UnreportedEventsStore,
    VolatilitySentinel,
    WatchSentinel,
    create_trader_router,
)
from wiib_agent.trader.runner import MAX_MODEL_CALLS
from wiib_agent.trader.wake_context import (
    EconCalendarGate,
    EntryContextCapturer,
    PlayStatsAssembler,
    pair_closed_positions,
)
from wiib_common.auth import InternalApiMiddleware
from wiib_common.config import Settings, get_settings
from wiib_common.db import Database
from wiib_common.enums import AgentLang, ApiProtocol
from wiib_common.exceptions import register_exception_handlers
from wiib_common.i18n import MessageCatalog, RequestLangMiddleware, get_message_catalog
from wiib_common.market.symbols import MarketStreamChannels
from wiib_common.redis_client import MarketBroadcaster, RedisClient
from wiib_common.runtime import collect_process_metrics
from wiib_common.schemas import (
    FuturesCloseRequest,
    FuturesOrderResponse,
    FuturesStopLossRequest,
    SlTpItem,
    TradeEvent,
)
from wiib_quant.clients.sim_client import SimTradeClient
from wiib_quant.indicators.market_data import DerivSeries, KlineClosedEvent
from wiib_quant.indicators.structure import KlineStructureCalculator
from wiib_quant.module import QuantModule, QuantModuleConfig, get_all_quant_routers

logger = logging.getLogger(__name__)

_VAR_DOUBLE = re.compile(r"\{\{(\w+)\}\}")


# ==================== Core <-> Devices DTO Conversions ====================


def _to_core_message(msg: LlmMessage) -> Message:
    role = Role(msg.role)
    tool_calls = [ToolCall(id=tc.id, name=tc.name, arguments=tc.arguments) for tc in msg.tool_calls]
    tool_results = [ToolResult(tool_call_id=tr.id, name=tr.name, content=tr.content) for tr in msg.tool_results]
    return Message(
        role=role,
        content=msg.content,
        tool_calls=tool_calls,
        tool_results=tool_results,
        metadata=dict(msg.metadata),
    )


def _from_core_message(msg: Message) -> LlmMessage:
    tool_calls = [ToolCallItem(id=tc.id, name=tc.name, arguments=tc.arguments) for tc in msg.tool_calls]
    tool_results = [ToolResultItem(id=tr.tool_call_id, name=tr.name, content=tr.content) for tr in msg.iter_tool_results()]
    return LlmMessage(
        role=msg.role.value,
        content=msg.content,
        tool_calls=tool_calls,
        tool_results=tool_results,
        metadata=dict(msg.metadata),
    )


def _from_core_usage(u: Any) -> UsageSnapshot:
    if u is None:
        return UsageSnapshot()
    return UsageSnapshot(
        model_calls=int(getattr(u, "model_calls", 1) or 0),
        prompt_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(u, "completion_tokens", 0) or 0),
        total_tokens=int(getattr(u, "total_tokens", 0) or 0),
        cached_tokens=int(getattr(u, "cached_tokens", 0) or 0),
        last_prompt_tokens=getattr(u, "last_prompt_tokens", None),
    )


def _from_core_search(ev: Any) -> SearchEventData:
    sources = [SearchSource(url=s.url, title=s.title) for s in getattr(ev, "sources", ())]
    return SearchEventData(phase=str(ev.phase), query=getattr(ev, "query", None), sources=sources)


def _to_core_tool_def(tool: ToolDef) -> CoreToolDef:
    """Convert a device `ToolDef` (kwargs handler) into a core `CoreToolDef` (args-dict handler)."""
    inner = tool.handler

    async def _core_handler(args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        del ctx
        res = inner(**args) if isinstance(args, dict) else inner()
        if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
            res = await res
        return res if isinstance(res, str) else dumps_json(res)

    return CoreToolDef(
        name=tool.name,
        description=tool.description,
        input_schema=dict(tool.parameters),
        handler=_core_handler,
        serial=tool.serial,
        needs_context=True,
    )


def _from_core_tool_def(tool: CoreToolDef, *, session_id: str | None = None) -> ToolDef:
    """Convert a core `CoreToolDef` (args-dict handler) into a device `ToolDef` (kwargs handler)."""
    inner = tool.handler
    needs_ctx = tool.needs_context

    async def _device_handler(**kwargs: Any) -> str:
        if needs_ctx:
            res = inner(kwargs, ToolContext(session_id=session_id))
        else:
            res = inner(kwargs)
        if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
            res = await res
        return res if isinstance(res, str) else dumps_json(res)

    return ToolDef(
        name=tool.name,
        description=tool.description,
        parameters=dict(tool.input_schema),
        handler=_device_handler,
        serial=tool.serial,
    )


# ==================== 1. Prompt, LLM Client & ReactLoop Bridges ====================


class CorePromptCatalogAdapter:
    """Adapts `wiib_agent.llm.PromptCatalog` -> `PromptCatalogProtocol`."""

    def __init__(self, catalog: PromptCatalog | None = None) -> None:
        self._catalog = catalog or get_prompt_catalog()

    def get(self, lang: AgentLang | str, key: str, vars: Mapping[str, Any] | None = None) -> str:
        return self._catalog.get(lang, key, vars=vars)

    def find(self, lang: AgentLang | str, key: str, vars: Mapping[str, Any] | None = None) -> str | None:
        raw = self._catalog.find(lang, key)
        if raw is None or not vars:
            return raw
        return _VAR_DOUBLE.sub(lambda m: str(vars[m.group(1)]) if m.group(1) in vars else m.group(0), raw)


class CoreLlmClientBridge:
    """Wraps `wiib_agent.llm.LlmClient` to satisfy `LlmClientProtocol`."""

    def __init__(
        self,
        core_client: LlmClient,
        *,
        context_window: int,
        model_label: str,
        device_tools: Sequence[ToolDef] = (),
    ) -> None:
        self.core_client = core_client
        self._context_window = context_window
        self._model_label = model_label
        self._device_tools = tuple(device_tools)

    @property
    def fingerprint(self) -> str:
        return self.core_client.fingerprint

    @property
    def context_window(self) -> int:
        return self._context_window

    @property
    def model_label(self) -> str:
        return self._model_label

    @property
    def tools(self) -> Sequence[ToolDef]:
        return self._device_tools

    async def call(
        self,
        messages: Sequence[LlmMessage],
        *,
        no_cache: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> LlmResponse:
        del no_cache
        cancelled = (lambda: cancel_event.is_set()) if cancel_event is not None else None
        resp = await self.core_client.call([_to_core_message(m) for m in messages], cancelled=cancelled)
        msg = _from_core_message(resp.message)
        return LlmResponse(
            text=msg.content,
            tool_calls=msg.tool_calls,
            usage=_from_core_usage(resp.usage),
            metadata=msg.metadata,
            search_events=[_from_core_search(ev) for ev in resp.search_events],
        )

    async def stream(
        self,
        messages: Sequence[LlmMessage],
        *,
        no_cache: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LlmStreamChunk]:
        del no_cache
        cancelled = (lambda: cancel_event.is_set()) if cancel_event is not None else None
        async for chunk in self.core_client.stream([_to_core_message(m) for m in messages], cancelled=cancelled):
            tcs = [ToolCallItem(id=tc.id, name=tc.name, arguments=tc.arguments) for tc in chunk.tool_calls]
            yield LlmStreamChunk(
                text=chunk.text_delta,
                tool_calls=tcs,
                usage=_from_core_usage(chunk.usage) if chunk.usage is not None else None,
                metadata=dict(chunk.metadata),
                search_event=_from_core_search(chunk.search_event) if chunk.search_event is not None else None,
                done=chunk.finish_reason is not None,
            )


class CoreLlmClientFactory:
    """Concrete `LlmClientFactory` backed by `LlmEndpointService` + `ByokModelBuilder`."""

    def __init__(self, endpoint_service: LlmEndpointService) -> None:
        self._endpoints = endpoint_service

    @staticmethod
    def _to_config(row: UserLlmEndpointRow) -> EndpointConfig:
        return EndpointConfig(
            id=row.id,
            user_id=row.user_id,
            name=row.name,
            api_protocol=row.api_protocol,
            base_url=row.base_url,
            model=row.model,
            reasoning_effort=row.reasoning_effort,
            web_search=row.web_search,
            antigravity=row.antigravity,
            context_window=row.context_window,
            is_default=row.is_default,
        )

    async def resolve_endpoint(
        self,
        user_id: int,
        *,
        endpoint_id: int | None = None,
        purpose: str | None = None,
    ) -> EndpointConfig | None:
        row: UserLlmEndpointRow | None = None
        if endpoint_id is not None:
            row = await self._endpoints.get(user_id, endpoint_id)
        elif purpose in (CHAT_MAIN, CHAT_LIGHT):
            chat_eps = await self._endpoints.chat_endpoints(user_id)
            if chat_eps is not None:
                row = chat_eps.light if (purpose == CHAT_LIGHT and chat_eps.light is not None) else chat_eps.deep
        else:
            row = await self._endpoints.default_of(user_id)
        return self._to_config(row) if row is not None else None

    async def build_client(
        self,
        user_id: int,
        *,
        endpoint: EndpointConfig,
        system_prompt: str,
        tools: Sequence[ToolDef] = (),
        web_search: bool = False,
    ) -> CoreLlmClientBridge:
        row = await self._endpoints.get(user_id, endpoint.id)
        if row is None:
            row = await self._endpoints.default_of(user_id)
        if row is None:
            raise RuntimeError(f"BYOK LLM endpoint id={endpoint.id} not found for userId={user_id}")
        adapter = self._endpoints.build_adapter(row)
        core_tools = [_to_core_tool_def(t) for t in tools]
        use_search = bool(web_search and ApiProtocol.supports_server_search(row.api_protocol) and row.web_search)
        core_client = LlmClient(
            adapter,
            system_prompt=system_prompt or "You are a helpful assistant.",
            tools=core_tools,
            web_search=use_search,
            origin=row.base_url,
        )
        return CoreLlmClientBridge(
            core_client,
            context_window=row.context_window,
            model_label=endpoint.model_label,
            device_tools=tools,
        )

    async def test_connection(self, endpoint: EndpointConfig) -> str | None:
        row = await self._endpoints.get(endpoint.user_id, endpoint.id)
        if row is None:
            return "Endpoint not found"
        return await self._endpoints._probe(row, "agent.endpoint.connectFailed")  # noqa: SLF001


class CoreReactLoopBridge:
    """Concrete `ReactLoopRunner` delegating `CoreLlmClientBridge` calls to `wiib_agent.llm.ReactLoop`."""

    def __init__(self) -> None:
        self._fallback = SimpleReactLoopRunner()

    async def run(
        self,
        client: LlmClientProtocol,
        messages: Sequence[LlmMessage],
        options: ReactLoopOptions,
    ) -> ReactLoopResult:
        if not isinstance(client, CoreLlmClientBridge):
            return await self._fallback.run(client, messages, options)

        limiter = ModelCallLimiter(
            run_limit=options.max_calls,
            not_executed=options.not_executed_text,
            last_call=options.last_call_notice,
        )

        def _gate(session_id: str | None, reply: Message) -> Message | None:
            del session_id
            if options.tool_gate is None:
                return None
            gated = options.tool_gate(_from_core_message(reply))
            return None if gated is None else _to_core_message(gated)

        async def _on_token(text: str, _call_no: int) -> None:
            if options.on_token is not None:
                res = options.on_token(text)
                if asyncio.iscoroutine(res):
                    await res

        async def _on_model_end(call_no: int, msg: Message) -> None:
            if options.on_model_end is not None:
                res = options.on_model_end(call_no, _from_core_message(msg))
                if asyncio.iscoroutine(res):
                    await res

        async def _on_tool_calls(_call_no: int, calls: list[ToolCall]) -> None:
            if options.on_tool_calls is not None:
                converted = [ToolCallItem(id=tc.id, name=tc.name, arguments=tc.arguments) for tc in calls]
                res = options.on_tool_calls(converted)
                if asyncio.iscoroutine(res):
                    await res

        async def _on_tool_result(call_no: int, tr: ToolResult) -> None:
            if options.on_tool_result is not None:
                skipped = call_no >= limiter.run_limit and tr.content == limiter.not_executed
                item = ToolResultItem(id=tr.tool_call_id, name=tr.name, content=tr.content)
                res = options.on_tool_result(item, skipped)
                if asyncio.iscoroutine(res):
                    await res

        async def _on_search(ev: Any) -> None:
            if options.on_search is not None:
                res = options.on_search(_from_core_search(ev))
                if asyncio.iscoroutine(res):
                    await res

        async def _on_message(msg: Message) -> None:
            if options.on_message is not None:
                res = options.on_message(_from_core_message(msg))
                if asyncio.iscoroutine(res):
                    await res

        core_opts = ReactOptions(
            max_calls=options.max_calls,
            streaming=options.streaming,
            deadline=(options.deadline_ms / 1000.0) if options.deadline_ms is not None else None,
            cancelled=options.cancel_event,
            serial_tools=options.serial_tools,
            stop_when=options.stop_when,
            tool_gate=_gate if options.tool_gate is not None else None,
            inbox=(lambda: [_to_core_message(m) for m in options.inbox()]) if options.inbox is not None else None,
            limiter=limiter,
            on_model_start=options.on_model_start,
            on_token=_on_token if options.on_token is not None else None,
            on_model_end=_on_model_end if options.on_model_end is not None else None,
            on_tool_calls=_on_tool_calls if options.on_tool_calls is not None else None,
            on_tool_result=_on_tool_result if options.on_tool_result is not None else None,
            on_search=_on_search if options.on_search is not None else None,
            on_message=_on_message if options.on_message is not None else None,
        )

        res = await ReactLoop.run(client.core_client, [_to_core_message(m) for m in messages], core_opts)
        if options.deadline_ms is not None and time.time() * 1000.0 >= options.deadline_ms and res.stopped_reason == "cancelled":
            raise TimeoutError("ReAct loop deadline exceeded")

        return ReactLoopResult(
            messages=[_from_core_message(m) for m in res.messages],
            final_text=res.final_message.content,
            usage=_from_core_usage(res.usage),
            cancelled=res.stopped_reason == "cancelled",
            hit_call_limit=res.stopped_reason == "max_calls",
        )


# ==================== 2. SimTradeClient & Lang Resolver Bridges ====================


class SimTradeClientBridge:
    """Bridges `wiib_quant.clients.sim_client.SimTradeClient` -> `SimTradeClientProtocol`."""

    def __init__(self, sim: SimTradeClient) -> None:
        self.sim = sim

    async def ensure_account(self, username: str, initial_balance: Decimal) -> int:
        return await self.sim.ensure_account(username, initial_balance)

    async def delete_account(self, username: str) -> None:
        await self.sim.delete_account(username)

    async def get_balance_detail(self, sim_user_id: int) -> dict[str, Any]:
        return await self.sim.get_balance_detail(sim_user_id)

    async def get_equity(self, sim_user_id: int) -> Decimal:
        return await self.sim.get_equity(sim_user_id)

    async def get_all_positions(self, sim_user_id: int) -> list[dict[str, Any]]:
        rows = await self.sim.get_all_positions(sim_user_id)
        return [r.to_camel_dict() for r in rows]

    async def get_closed_positions(self, sim_user_id: int, limit: int = 200) -> list[dict[str, Any]]:
        rows = await self.sim.get_closed_positions(sim_user_id, limit=limit)
        return [r.to_camel_dict() for r in rows]

    async def get_pending_orders(self, sim_user_id: int, symbol: str | None = None) -> list[dict[str, Any]]:
        rows = await self.sim.get_pending_orders(sim_user_id, symbol)
        return [r.to_camel_dict() for r in rows]

    async def get_group_orders(self, sim_user_id: int, order_group: str) -> list[dict[str, Any]]:
        rows = await self.sim.get_group_orders(sim_user_id, order_group)
        return [r.to_camel_dict() for r in rows]

    async def close_position(self, sim_user_id: int, request: dict[str, Any]) -> dict[str, Any]:
        req = FuturesCloseRequest.model_validate(request)
        resp = await self.sim.close_position(sim_user_id, req)
        return resp.to_camel_dict()

    async def cancel_order(self, sim_user_id: int, order_id: int) -> dict[str, Any]:
        resp = await self.sim.cancel_order(sim_user_id, order_id)
        return resp.to_camel_dict()

    async def set_stop_loss(self, sim_user_id: int, position_id: int, stop_losses: list[dict[str, Any]]) -> None:
        items = [SlTpItem.model_validate(item) for item in stop_losses]
        req = FuturesStopLossRequest(position_id=position_id, stop_losses=items)
        await self.sim.set_stop_loss(sim_user_id, req)

    async def get_ledger(
        self, sim_user_id: int, before_id: int | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        rows = await self.sim.get_ledger(sim_user_id, before_id=before_id, limit=limit)
        return [r.to_camel_dict() for r in rows]

    async def get_position_history(
        self, sim_user_id: int, page_num: int = 1, page_size: int = 20
    ) -> dict[str, Any]:
        page = await self.sim.get_position_history(sim_user_id, page_num=page_num, page_size=page_size)
        return page.to_camel_dict()

    async def fetch_behavior_section(self, user_id: int, endpoint: str) -> str:
        return await self.sim.get_json(f"/internal/behavior/{user_id}/{endpoint}")


class SimUserLangResolver:
    """Resolves user language via `sim /internal/user/{userId}/lang` with 60s TTL cache."""

    TTL_SEC = 60.0

    def __init__(self, sim: SimTradeClient, *, default: AgentLang = AgentLang.ZH) -> None:
        self._sim = sim
        self._default = default
        self._cache: dict[int, tuple[AgentLang, float]] = {}

    async def of(self, user_id: int) -> AgentLang:
        now = time.monotonic()
        hit = self._cache.get(user_id)
        if hit is not None and now < hit[1]:
            return hit[0]
        raw = await self._sim.get_user_lang(user_id)
        lang = AgentLang.find(raw) or self._default
        self._cache[user_id] = (lang, now + self.TTL_SEC)
        return lang


def _snake_to_camel(key: str) -> str:
    parts = key.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def _obj_to_camel(obj: Any) -> Any:
    if hasattr(obj, "to_camel_dict"):
        return obj.to_camel_dict()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _obj_to_camel(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {_snake_to_camel(str(k)): _obj_to_camel(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_obj_to_camel(v) for v in obj]
    return obj


# ==================== 3. QuantModule -> MarketData & DataTools Bridges ====================


class QuantMarketDataBridge:
    """Bridges `QuantModule` -> `MarketDataProviderProtocol` AND all `DataTools` service protocols."""

    _DERIV_MAP: dict[str, DerivSeries] = {
        "OPEN_INTEREST": DerivSeries.OPEN_INTEREST,
        "ACCOUNT_LSR": DerivSeries.ACCOUNT_LSR,
        "TOP_TRADER_POSITION_LSR": DerivSeries.TOP_TRADER_POSITION_LSR,
        "TAKER_LSR": DerivSeries.TAKER_LSR,
    }

    def __init__(self, quant: QuantModule) -> None:
        self._quant = quant

    # ---- MarketDataProviderProtocol ----

    async def get_mark_price(self, symbol: str) -> Decimal | None:
        raw = await self._quant.redis.get(f"market:markprice:{symbol}")
        if raw:
            try:
                return Decimal(raw)
            except Exception:
                pass
        asm = await self._quant.market_data_service.assemble(symbol)
        if asm.available and asm.snapshot is not None and asm.snapshot.last_price is not None:
            return asm.snapshot.last_price
        return None

    async def get_quotes(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for sym in symbols:
            px = await self.get_mark_price(sym)
            if px is not None:
                out[sym] = {"price": float(px)}
        return out

    async def load_klines(
        self, symbol: str, interval: str, start_ms: int, end_ms: int
    ) -> list[KlineBarData]:
        bars = await self._quant.kline_history_store.load(symbol, interval, start_ms, end_ms)
        return [
            KlineBarData(
                symbol=symbol,
                interval=interval,
                open_time=b.open_time,
                close_time=b.close_time,
                open=b.open,
                high=b.high,
                low=b.low,
                close=b.close,
                volume=b.volume,
            )
            for b in bars
        ]

    async def get_market_assembly(self, symbol: str) -> dict[str, Any]:
        asm = await self._quant.market_data_service.assemble(symbol)
        if not asm.available or asm.snapshot is None:
            return {"available": False}
        return {
            "available": True,
            "price": str(asm.snapshot.last_price) if asm.snapshot.last_price is not None else "-",
            "readings": asm.feature_output.get("readings") or asm.feature_output,
            "iv": asm.snapshot.to_iv_summary(no_data=""),
        }

    async def get_news_flashes(self, lang: AgentLang) -> list[dict[str, Any]]:
        flashes = await self._quant.news_cache.get_flashes()
        if not flashes:
            return []
        localized = await self._quant.news_localizer.localize(flashes, lang)
        return [
            {
                "title": f.title,
                "plain": f.plain,
                "content": f.plain,
                "url": f.url,
                "time": f.create_time,
            }
            for f in localized
        ]

    # ---- DataTools MarketDataServiceProtocol ----

    async def market_snapshot(self, symbol: str) -> dict[str, Any] | None:
        asm = await self._quant.market_data_service.assemble(symbol)
        if not asm.available or asm.snapshot is None:
            return None
        snap = asm.snapshot
        return {
            "symbol": snap.symbol,
            "price": float(snap.last_price) if snap.last_price is not None else None,
            "basisBps": snap.spot_perp_basis_bps,
            "fearGreed": snap.fear_greed_index,
            "fearGreedLabel": snap.fear_greed_label,
            "readings": asm.feature_output.get("readings") or {},
        }

    async def option_iv(self, symbol: str) -> dict[str, Any] | None:
        asm = await self._quant.market_data_service.assemble(symbol)
        if not asm.available or asm.snapshot is None:
            return None
        s = asm.snapshot
        if s.dvol_index <= 0 and s.atm_iv <= 0:
            return None
        return {
            "symbol": s.symbol,
            "dvol": s.dvol_index,
            "atmIv": s.atm_iv,
            "skew25d": s.iv_skew_25d,
            "termSlope": s.iv_term_slope,
        }

    async def funding_history(self, symbol: str) -> list[dict[str, Any]] | None:
        raw = await self._quant.market_data_service.funding_history(symbol)
        return json.loads(raw) if raw else None

    async def premium_index(self, symbol: str) -> dict[str, Any] | None:
        raw = await self._quant.market_data_service.premium_index(symbol)
        if not raw:
            return None
        parsed = json.loads(raw)
        return parsed[0] if isinstance(parsed, list) and parsed else (parsed if isinstance(parsed, dict) else None)

    async def orderbook(self, symbol: str) -> dict[str, Any] | None:
        raw = await self._quant.market_data_service.orderbook(symbol)
        return json.loads(raw) if raw else None

    async def derivatives_series(
        self, kind: str, symbol: str, period: str, limit: int
    ) -> list[dict[str, Any]] | None:
        series = self._DERIV_MAP.get(kind.upper(), DerivSeries.OPEN_INTEREST)
        raw = await self._quant.market_data_service.derivatives_series(series, symbol, period, limit)
        return json.loads(raw) if raw else None

    # ---- DataTools KlineServiceProtocol ----

    async def fetch_klines(
        self, symbol: str, interval: str, limit: int, end_time_ms: int | None = None
    ) -> list[Any]:
        return await self._quant.kline_fetcher.fetch(symbol, interval, limit, end_time_ms)

    def calc_indicators(self, bars: Sequence[Any]) -> dict[str, Any]:
        return self._quant.indicator_calculator.calc_all(bars)

    def calc_structure(
        self, bars: Sequence[Any], *, swing_window: int = 6, last_n: int = 20
    ) -> dict[str, Any]:
        params = KlineStructureCalculator.Params(swing_window=swing_window, last_n=last_n)
        return self._quant.structure_calculator.compute(bars, params)

    # ---- DataTools NewsDataServiceProtocol ----

    async def latest_localized(self, lang: AgentLang) -> list[LocalizedNewsFlash]:
        flashes = await self.get_news_flashes(lang)
        return [
            LocalizedNewsFlash(
                title=str(f.get("title", "")),
                content=str(f.get("plain", "")),
                url=f.get("url"),
                time_str=str(f.get("time", "")),
            )
            for f in flashes
        ]

    async def search_localized(
        self,
        *,
        keyword: str | None,
        from_ms: int,
        to_ms: int,
        limit: int,
        lang: AgentLang,
    ) -> list[LocalizedNewsFlash]:
        localized = await self._quant.news_localizer.search(keyword, from_ms, to_ms, limit, lang)
        return [
            LocalizedNewsFlash(
                title=f.title,
                content=f.plain,
                url=f.url,
                time_str=f.create_time,
            )
            for f in localized
        ]

    # ---- DataTools Whale / FundFlow / CrossAsset Protocols ----

    async def coin_detail(self, coin: str) -> dict[str, Any] | None:
        detail = await self._quant.whale_query_service.coin(coin)
        return detail.to_camel_dict() if detail is not None else None

    async def etf_flows(self) -> dict[str, Any] | None:
        res = await self._quant.fund_flow_service.etf_flows()
        return _obj_to_camel(res) if res is not None else None

    async def stablecoins(self) -> dict[str, Any] | None:
        res = await self._quant.fund_flow_service.stablecoins()
        return _obj_to_camel(res) if res is not None else None

    async def snapshot(self) -> list[dict[str, Any]]:
        rows = await self._quant.cross_asset_service.snapshot()
        return [_obj_to_camel(r) for r in rows]


# ==================== 4. ToolRegistry -> ToolBuilderProtocol Bridge (All 41 Tools) ====================


class _TraderPlanStoreAdapter:
    """Adapts `TraderRepository` -> `TradeTools.TraderPlanStoreProtocol`."""

    def __init__(self, repo: TraderRepository) -> None:
        self._repo = repo

    async def get_live_order_group(self, trader_id: int, round_no: int, symbol: str, side: str) -> str | None:
        plan = await self._repo.get_live_plan(trader_id, round_no, symbol, side)
        return plan.order_group if plan is not None else None

    async def has_live_plan(self, trader_id: int, round_no: int, symbol: str, side: str) -> bool:
        return (await self._repo.get_live_plan(trader_id, round_no, symbol, side)) is not None

    async def save_plan(
        self,
        *,
        trader_id: int,
        round_no: int,
        symbol: str,
        side: str,
        play_type: str,
        signals_used: str,
        invalidation_condition: str,
        entry_price: Decimal,
        stop_loss_price: Decimal | None,
        take_profits: Sequence[Any],
        opened_wake_time: int,
        position_id: int | None,
        order_group: str | None,
        covers_plan: bool,
        lang: AgentLang,
        entry_ctx_json: str | None = None,
        entries_json: str | None = None,
    ) -> None:
        del lang
        existing = await self._repo.get_live_plan(trader_id, round_no, symbol, side)
        if covers_plan and existing is not None:
            if existing.position_id is None and position_id is not None:
                await self._repo.link_plan_position(existing.id, position_id)
            change_parts = [f"@{entry_price.normalize()}"]
            if stop_loss_price is not None:
                change_parts.append(f"SL={stop_loss_price.normalize()}")
            await self._repo.append_plan_revision(
                existing.id,
                now_ms(),
                "ADD",
                " ".join(change_parts),
                signals_used or play_type,
            )
            return
        if existing is not None:
            await self._repo.close_plan(existing.id, opened_wake_time)
        plan = AiTraderPlanRecord(
            trader_id=trader_id,
            round_no=round_no,
            symbol=symbol,
            side=side,
            play_type=play_type,
            signals_used=signals_used,
            invalidation_condition=invalidation_condition,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            take_profits_json=dumps_json([tp.to_dict() for tp in take_profits]) if take_profits else None,
            opened_wake_time=opened_wake_time,
            position_id=position_id,
            order_group=order_group,
            entry_ctx_json=entry_ctx_json,
            entries_json=entries_json,
        )
        await self._repo.insert_plan(plan)

    async def close_plan(
        self,
        *,
        trader_id: int,
        round_no: int,
        symbol: str,
        side: str,
        position_id: int | None,
        closed_wake_time: int,
    ) -> None:
        plan = (
            await self._repo.get_plan_by_position(trader_id, round_no, position_id)
            if position_id is not None
            else None
        )
        if plan is None:
            plan = await self._repo.get_live_plan(trader_id, round_no, symbol, side)
        if plan is not None:
            await self._repo.close_plan(plan.id, closed_wake_time, position_id=position_id)

    async def revise_plan(
        self,
        *,
        trader_id: int,
        round_no: int,
        symbol: str,
        side: str,
        revision_type: str,
        change: str,
        reason: str,
    ) -> None:
        plan = await self._repo.get_live_plan(trader_id, round_no, symbol, side)
        if plan is not None:
            await self._repo.append_plan_revision(plan.id, now_ms(), revision_type, change, reason)

    async def cancel_entries(
        self,
        *,
        trader_id: int,
        round_no: int,
        cancelled_orders: Sequence[FuturesOrderResponse],
        reason: str,
        at_ms: int,
        lang: AgentLang,
    ) -> None:
        del lang
        for o in cancelled_orders:
            side = o.order_side.removeprefix("OPEN_") if o.order_side else ""
            await self.revise_plan(
                trader_id=trader_id,
                round_no=round_no,
                symbol=o.symbol,
                side=side,
                revision_type="CANCEL_ORDER",
                change=f"orderId={o.order_id} at={at_ms}",
                reason=reason,
            )


class _TraderWatchStoreAdapter:
    """Adapts `TraderRepository` -> `TradeTools.TraderWatchStoreProtocol`."""

    def __init__(self, repo: TraderRepository) -> None:
        self._repo = repo

    async def armed(self, trader_id: int, round_no: int) -> list[ArmedWatchRecord]:
        rows = await self._repo.list_armed_watches(trader_id, round_no)
        return [
            ArmedWatchRecord(
                symbol=w.symbol,
                for_symbol=w.for_symbol,
                kind=w.kind,
                level=w.level,
                period=w.period,
                at_time=w.at_time,
                note=w.note,
                action_json=w.action_json,
            )
            for w in rows
        ]

    async def replace(
        self,
        *,
        trader_id: int,
        round_no: int,
        for_symbol: str,
        symbol: str,
        specs: Sequence[Any],
        action_jsons: Sequence[str | None],
        wake_time: int,
    ) -> None:
        new_rows = [
            AiTraderWatchRecord(
                trader_id=trader_id,
                round_no=round_no,
                symbol=symbol,
                for_symbol=for_symbol,
                kind=sp.kind,
                level=sp.level,
                period=sp.period,
                at_time=(
                    TradeGuard.parse_watch_time(sp.at)
                    if getattr(sp, "at", None)
                    else getattr(sp, "at_time", None)
                ),
                note=sp.note,
                action_json=action_jsons[i] if i < len(action_jsons) else None,
                created_wake_time=wake_time,
            )
            for i, sp in enumerate(specs)
        ]
        await self._repo.replace_watches(trader_id, round_no, symbol, for_symbol, new_rows)


class _DebriefDataAdapter:
    """Adapts `TraderRepository` + `SimTradeClientBridge` -> `DeviceTools.DebriefDataServiceProtocol`."""

    def __init__(self, repo: TraderRepository, sim: SimTradeClientBridge, trader: AiTraderRecord) -> None:
        self._repo = repo
        self._sim = sim
        self._trader = trader

    async def round_detail(
        self, *, decision_id: int, call: int | None = None, opening: bool | None = None
    ) -> str:
        del call, opening
        rec = await self._repo.get_decision_trace(decision_id)
        if rec is None or rec.trader_id != self._trader.id:
            return dumps_json({"available": False, "reason": "decision not found"})
        return dumps_json(
            {
                "id": rec.id,
                "kind": rec.kind,
                "wakeTime": rec.wake_time,
                "reasoning": rec.reasoning,
                "actions": rec.actions_json,
                "trace": json.loads(rec.trace_json) if rec.trace_json else None,
            }
        )

    async def trade_history(self, *, position_id: int | None = None) -> str:
        if self._trader.sim_user_id is None:
            return dumps_json([])
        closed = await self._sim.get_closed_positions(self._trader.sim_user_id, limit=50)
        if position_id is not None:
            closed = [c for c in closed if c.get("id") == position_id]
        return dumps_json(closed)


class _WorkbenchBridgeAdapter:
    """Wires `WorkbenchTools` protocols to real `TraderService`, `DeepAnalysisService`, `BehaviorAnalysisWorkflow`, `DelegateRunner`."""

    def __init__(
        self,
        *,
        user_id: int,
        lang: AgentLang,
        trader_service: TraderService,
        trader_repo: TraderRepository,
        sim_bridge: SimTradeClientBridge,
        deep_analysis: DeepAnalysisService,
        behavior_service: BehaviorAnalysisService,
        delegate_runner: DelegateRunner,
        child_runs: ChildRunRegistry,
        run_registry: WorkbenchRunRegistry,
        trader_picker: TraderPickerGate,
        llm_factory: LlmClientFactory,
        prompts: PromptCatalogProtocol,
    ) -> None:
        self._user_id = user_id
        self._lang = lang
        self._trader_service = trader_service
        self._trader_repo = trader_repo
        self._sim = sim_bridge
        self._deep_analysis = deep_analysis
        self._behavior_service = behavior_service
        self._delegate = delegate_runner
        self._child_runs = child_runs
        self._run_registry = run_registry
        self._picker = trader_picker
        self._llm_factory = llm_factory
        self._prompts = prompts

    # ---- DeepAnalysisSpawnerProtocol ----

    async def spawn_deep_analysis(
        self, *, session_id: str | None, user_id: int, symbol: str, lang: AgentLang
    ) -> ChildRunSpawnResult:
        if not session_id:
            return ChildRunSpawnResult(started=False, refusal="No active session")
        endpoint = await self._llm_factory.resolve_endpoint(user_id, purpose=CHAT_MAIN)
        if endpoint is None:
            return ChildRunSpawnResult(started=False, refusal="No LLM endpoint configured")
        client = await self._llm_factory.build_client(
            user_id,
            endpoint=endpoint,
            system_prompt="You are a crypto deep-analysis specialist.",
            tools=(),
            web_search=False,
        )
        label = self._prompts.get(lang, "chat.deepAnalysis.label", {"symbol": symbol})

        async def _work(on_progress: Callable[[str], None], cancel_ev: asyncio.Event) -> str:
            rec = await self._deep_analysis.run(
                client,
                symbol,
                lang,
                on_phase=on_progress,
                cancel_event=cancel_ev,
            )
            return dumps_json(
                {
                    "symbol": rec.symbol,
                    "narrative": rec.narrative,
                    "scenarios": json.loads(rec.scenarios_json),
                    "noDirection": rec.no_direction,
                    "invalidation": rec.invalidation,
                    "judgeReasoning": rec.judge_reasoning,
                }
            )

        res = await self._child_runs.spawn(
            session_id=session_id,
            user_id=user_id,
            kind="DEEP_ANALYSIS",
            label=label,
            brief=symbol,
            lang=lang,
            work=_work,
        )
        return ChildRunSpawnResult(started=res.started, run_id=res.run_id, refusal=res.refusal_reason)

    # ---- BehaviorAnalysisRunnerProtocol ----

    async def run_behavior_analysis(
        self, *, session_id: str | None, user_id: int, lang: AgentLang
    ) -> tuple[bool, dict[str, Any] | None, str | None]:
        endpoint = await self._llm_factory.resolve_endpoint(user_id, purpose=CHAT_MAIN)
        if endpoint is None:
            return False, None, "No LLM endpoint configured"
        client = await self._llm_factory.build_client(
            user_id,
            endpoint=endpoint,
            system_prompt="You are a trading behavior analyst.",
            tools=(),
            web_search=False,
        )
        on_prog = (
            (lambda text: self._run_registry.publish_progress(session_id, text))
            if session_id
            else None
        )
        res = await self._behavior_service.analyze(user_id, lang, client, on_prog, endpoint=endpoint)
        if res.code != 0 or res.data is None:
            return False, None, res.msg
        return True, res.data.to_camel_dict(), None

    # ---- DelegateSpawnerProtocol ----

    async def spawn_delegate(
        self, *, session_id: str | None, user_id: int, worker: str, brief: str, label: str, lang: AgentLang
    ) -> ChildRunSpawnResult:
        if not session_id:
            return ChildRunSpawnResult(started=False, refusal="No active session")
        res = await self._delegate.dispatch(
            session_id=session_id,
            user_id=user_id,
            worker=worker,
            brief=brief,
            label=label,
            lang=lang,
        )
        return ChildRunSpawnResult(started=res.started, run_id=res.run_id, refusal=res.refusal_reason)

    # ---- WorkbenchSsePublisherProtocol ----

    async def publish_behavior_report(self, session_id: str | None, report: dict[str, Any]) -> bool:
        if not session_id:
            return False
        return self._run_registry.publish_behavior_report(session_id, report)

    async def publish_form(self, session_id: str | None, form_type: str, prefill: dict[str, Any]) -> bool:
        if not session_id:
            return False
        return self._run_registry.publish_form_request(session_id, form_type, prefill)

    # ---- TraderLocatorProtocol ----

    async def locate(self, trader_name: str | None, session_id: str | None) -> LocatedTrader:
        traders = await self._trader_repo.list_by_user(self._user_id)
        if not traders:
            return LocatedTrader(trader=None, reply=dumps_json({"hasTrader": False}))
        if trader_name:
            needle = trader_name.strip().lower()
            for t in traders:
                if t.name.strip().lower() == needle:
                    return LocatedTrader(trader=t)
            return LocatedTrader(
                trader=None,
                reply=dumps_json({"traders": [t.name for t in traders], "error": f"Unknown trader '{trader_name}'"}),
            )
        if len(traders) == 1:
            return LocatedTrader(trader=traders[0])
        if session_id:
            picked = await self._picker.pick(session_id, traders)
            if picked is not None:
                return LocatedTrader(trader=picked)
        return LocatedTrader(trader=None, reply=dumps_json({"picked": False}))

    # ---- TraderQueryServiceProtocol ----

    async def list_traders(self, user_id: int, lang: AgentLang) -> str:
        del lang
        traders = await self._trader_repo.list_by_user(user_id)
        return dumps_json([{"id": t.id, "name": t.name, "status": t.status, "symbols": t.symbols} for t in traders])

    async def overview(self, trader: AiTraderRecord, lang: AgentLang) -> str:
        del lang
        eq = await self._trader_service.latest_equity(trader)
        return dumps_json(
            {
                "id": trader.id,
                "name": trader.name,
                "status": trader.status,
                "symbols": trader.symbols,
                "intervalCode": trader.interval_code,
                "roundNo": trader.round_no,
                "equity": float(eq),
                "memory": trader.memory,
            }
        )

    async def positions(self, trader: AiTraderRecord, lang: AgentLang) -> str:
        del lang
        if trader.sim_user_id is None:
            return dumps_json([])
        return dumps_json(await self._sim.get_all_positions(trader.sim_user_id))

    async def decisions(
        self, trader: AiTraderRecord, limit: int | None, kind: str | None, lang: AgentLang
    ) -> str:
        del lang
        kinds = [kind.upper()] if kind else None
        rows = await self._trader_repo.list_decisions(trader.id, trader.round_no, limit=limit or 10, kinds=kinds)
        return dumps_json(
            [{"id": r.id, "kind": r.kind, "status": r.status, "wakeTime": r.wake_time, "reasoning": r.reasoning} for r in rows]
        )

    async def plans(self, trader: AiTraderRecord, lang: AgentLang) -> str:
        del lang
        rows = await self._trader_repo.list_live_plans(trader.id, trader.round_no)
        return dumps_json(
            [
                {
                    "id": p.id,
                    "symbol": p.symbol,
                    "side": p.side,
                    "playType": p.play_type,
                    "invalidationCondition": p.invalidation_condition,
                }
                for p in rows
            ]
        )

    async def trades(self, trader: AiTraderRecord, limit: int | None, lang: AgentLang) -> str:
        del lang
        if trader.sim_user_id is None:
            return dumps_json([])
        return dumps_json(await self._sim.get_closed_positions(trader.sim_user_id, limit=limit or 20))


class CoreToolBuilderBridge:
    """Concrete `ToolBuilderProtocol` assembling all 41 localized tools via `ToolRegistry`."""

    def __init__(
        self,
        *,
        tool_registry: ToolRegistry,
        market_bridge: QuantMarketDataBridge,
        sim_client: SimTradeClient,
        sim_bridge: SimTradeClientBridge,
        trader_repo: TraderRepository,
        econ_repo: Any,
        llm_factory: CoreLlmClientFactory,
        prompts: PromptCatalogProtocol,
        account_gates: AccountGates | None = None,
        entry_context: EntryContextCapturer | None = None,
    ) -> None:
        self.tool_registry = tool_registry
        self._market = market_bridge
        self._sim_client = sim_client
        self._sim_bridge = sim_bridge
        self._trader_repo = trader_repo
        self._econ_repo = econ_repo
        self._llm_factory = llm_factory
        self._prompts = prompts
        self._account_gates = account_gates or AccountGates()
        self._entry_context = entry_context
        # Late-bound references set by AgentRuntime once services are constructed
        self.trader_service: TraderService | None = None
        self.deep_analysis: DeepAnalysisService | None = None
        self.behavior_service: BehaviorAnalysisService | None = None
        self.delegate_runner: DelegateRunner | None = None
        self.child_runs: ChildRunRegistry | None = None
        self.run_registry: WorkbenchRunRegistry | None = None
        self.trader_picker: TraderPickerGate | None = None

    def _data_tools(self, lang: AgentLang, *, web_search: WebSearchExecutor | None = None) -> DataTools:
        return DataTools(
            market=self._market,
            klines=self._market,
            news=self._market,
            econ_repo=self._econ_repo,
            whales=self._market,
            fund_flows=self._market,
            cross_assets=self._market,
            web_search=web_search,
            lang=lang,
        )

    def build_trader_tools(self, context: Mapping[str, Any]) -> list[ToolDef]:
        trader: AiTraderRecord = context["trader"]
        lang: AgentLang = context.get("lang", AgentLang.ZH)
        wake_time = int(context.get("wake_time", now_ms()))
        deadline_ms = int(context.get("deadline_ms", wake_time + 900_000))
        opening_allowed = context.get("opening_allowed")
        only_symbol = context.get("only_symbol")
        include_web_search = bool(context.get("include_web_search", False))

        async def _mark_price(sym: str) -> Decimal:
            px = await self._market.get_mark_price(sym)
            if px is None or px <= 0:
                raise RuntimeError(f"Mark price unavailable for {sym}")
            return px

        risk = CoreTraderSpec(
            leverage_min=trader.leverage_min,
            leverage_max=trader.leverage_max,
            margin_pct_max=trader.margin_pct_max,
            allow_multi_position=trader.allow_multi_position,
            allow_hedge=trader.allow_hedge,
        )
        ctx = WakeCtx(
            trader_id=trader.id,
            round_no=trader.round_no,
            interval=trader.interval_code,
            wake_time=wake_time,
            deadline_ms=deadline_ms,
            risk=risk,
            lang=lang,
            only_symbol=only_symbol,
        )
        trade_tools = TradeTools(
            sim=self._sim_client,
            sim_user_id=int(trader.sim_user_id or 0),
            symbol_whitelist=set(trader.symbol_list),
            mark_price=_mark_price,
            plan_store=_TraderPlanStoreAdapter(self._trader_repo),
            watch_store=_TraderWatchStoreAdapter(self._trader_repo),
            ctx=ctx,
            gate=self._account_gates.of(trader.id),
            opening_allowed=opening_allowed,
            prompts=self.tool_registry.catalog,
            entry_context_fn=self._entry_context.capture if self._entry_context is not None else None,
        )
        opening_positions = context.get("opening_positions")
        opening_orders = context.get("opening_orders")
        opening_armed = context.get("opening_armed")
        if opening_positions is not None or opening_orders is not None or opening_armed is not None:
            try:
                from wiib_common.schemas import FuturesOrderResponse, FuturesPositionDTO

                pos_dtos = [
                    p if isinstance(p, FuturesPositionDTO) else FuturesPositionDTO.model_validate(p)
                    for p in (opening_positions or ())
                ]
                ord_dtos = [
                    o if isinstance(o, FuturesOrderResponse) else FuturesOrderResponse.model_validate(o)
                    for o in (opening_orders or ())
                ]
                watch_dtos = [
                    ArmedWatchRecord(
                        symbol=w.symbol,
                        for_symbol=w.for_symbol,
                        kind=w.kind,
                        level=w.level,
                        period=w.period,
                        at_time=w.at_time,
                        note=w.note,
                        action_json=w.action_json,
                    )
                    for w in (opening_armed or ())
                ]
                trade_tools.see_opening(
                    pos_dtos,
                    ord_dtos,
                    watch_dtos,
                    int(context.get("opening_action_no") or 0),
                )
            except Exception as exc:
                logger.warning("[CoreToolBuilderBridge] see_opening hydrate failed: %s", exc)
        data_tools = self._data_tools(lang)
        core_defs = self.tool_registry.for_trader(
            lang,
            trade_tools=trade_tools,
            data_tools=data_tools,
            include_web_search=include_web_search,
        )
        return [_from_core_tool_def(t) for t in core_defs]

    def build_debrief_tools(self, context: Mapping[str, Any]) -> list[ToolDef]:
        trader: AiTraderRecord = context["trader"]
        lang: AgentLang = context.get("lang", AgentLang.ZH)
        device_tools = DeviceTools(
            debrief=_DebriefDataAdapter(self._trader_repo, self._sim_bridge, trader),
            prompts=self.tool_registry.catalog,
        )
        data_tools = self._data_tools(lang)
        core_defs = self.tool_registry.for_debrief(lang, device_tools=device_tools, data_tools=data_tools)
        return [_from_core_tool_def(t) for t in core_defs]

    def build_workbench_tools(self, context: Mapping[str, Any]) -> list[ToolDef]:
        user_id = int(context["user_id"])
        session_id: str | None = context.get("session_id")
        lang: AgentLang = context.get("lang", AgentLang.ZH)
        include_web_search = bool(context.get("include_web_search", False))
        data_tools = self._data_tools(lang)

        adapter: _WorkbenchBridgeAdapter | None = None
        if (
            self.trader_service is not None
            and self.deep_analysis is not None
            and self.behavior_service is not None
            and self.delegate_runner is not None
            and self.child_runs is not None
            and self.run_registry is not None
            and self.trader_picker is not None
        ):
            adapter = _WorkbenchBridgeAdapter(
                user_id=user_id,
                lang=lang,
                trader_service=self.trader_service,
                trader_repo=self._trader_repo,
                sim_bridge=self._sim_bridge,
                deep_analysis=self.deep_analysis,
                behavior_service=self.behavior_service,
                delegate_runner=self.delegate_runner,
                child_runs=self.child_runs,
                run_registry=self.run_registry,
                trader_picker=self.trader_picker,
                llm_factory=self._llm_factory,
                prompts=self._prompts,
            )

        wb_tools = WorkbenchTools(
            user_id=user_id,
            lang=lang,
            deep_analysis=adapter,
            behavior=adapter,
            delegate_spawner=adapter,
            sse_publisher=adapter,
            trader_query=adapter,
            trader_locator=adapter,
            prompts=self.tool_registry.catalog,
        )
        core_defs = self.tool_registry.for_workbench(
            lang,
            data_tools=data_tools,
            workbench_tools=wb_tools,
            include_web_search=include_web_search,
        )
        return [_from_core_tool_def(t, session_id=session_id) for t in core_defs]

    def build_delegate_tools(self, worker: str, context: Mapping[str, Any]) -> list[ToolDef]:
        lang: AgentLang = context.get("lang", AgentLang.ZH)
        include_web_search = bool(context.get("include_web_search", False))
        data_tools = self._data_tools(lang)
        if worker == "researcher":
            core_defs = self.tool_registry.for_researcher(
                lang, data_tools=data_tools, include_web_search=include_web_search
            )
        else:
            core_defs = self.tool_registry.for_analyst(lang, data_tools=data_tools)
        return [_from_core_tool_def(t) for t in core_defs]

    def build_prompt_gen_tools(self, context: Mapping[str, Any]) -> list[ToolDef]:
        user_id = int(context.get("user_id", 0))
        lang: AgentLang = context.get("lang", AgentLang.ZH)
        wb_tools = WorkbenchTools(user_id=user_id, lang=lang, prompts=self.tool_registry.catalog)
        device_tools = DeviceTools(prompts=self.tool_registry.catalog)
        core_defs = self.tool_registry.for_prompt_gen(lang, workbench_tools=wb_tools, device_tools=device_tools)
        return [_from_core_tool_def(t) for t in core_defs]

    def build_prompt_gen_trader_query_tools(
        self, user_id: int, trader: AiTraderRecord | None, lang: AgentLang
    ) -> list[ToolDef]:
        """Build the 5 localized TraderQueryToolkit read tools for PromptGenService (excluding trader_list)."""
        if trader is None or self.trader_service is None:
            return []

        class _PinnedTraderLocator:
            async def locate(self, _name: str | None, _sid: str | None) -> LocatedTrader:
                return LocatedTrader(trader=trader)

        adapter: _WorkbenchBridgeAdapter | None = None
        if (
            self.deep_analysis is not None
            and self.behavior_service is not None
            and self.delegate_runner is not None
            and self.child_runs is not None
            and self.run_registry is not None
            and self.trader_picker is not None
        ):
            adapter = _WorkbenchBridgeAdapter(
                user_id=user_id,
                lang=lang,
                trader_service=self.trader_service,
                trader_repo=self._trader_repo,
                sim_bridge=self._sim_bridge,
                deep_analysis=self.deep_analysis,
                behavior_service=self.behavior_service,
                delegate_runner=self.delegate_runner,
                child_runs=self.child_runs,
                run_registry=self.run_registry,
                trader_picker=self.trader_picker,
                llm_factory=self._llm_factory,
                prompts=self._prompts,
            )

        wb_tools = WorkbenchTools(
            user_id=user_id,
            lang=lang,
            trader_query=adapter,
            trader_locator=_PinnedTraderLocator(),
            prompts=self.tool_registry.catalog,
        )
        core_defs = self.tool_registry.localize(lang, wb_tools.trader_query_tool_defs(include_list=False))
        return [_from_core_tool_def(t) for t in core_defs]

    def all_41_localized_tools(self, lang: AgentLang = AgentLang.EN) -> list[ToolDef]:
        """Return all 41 tools registered in `ToolRegistry` (useful for verification & diagnostics)."""
        async def _dummy_mark(_sym: str) -> Decimal:
            return Decimal("1")

        trade_tools = TradeTools(
            sim=self._sim_client,
            sim_user_id=0,
            symbol_whitelist={"BTCUSDT"},
            mark_price=_dummy_mark,
            plan_store=_TraderPlanStoreAdapter(self._trader_repo),
            watch_store=_TraderWatchStoreAdapter(self._trader_repo),
            ctx=WakeCtx(trader_id=0, round_no=1, interval="1h", wake_time=0, deadline_ms=0, risk=CoreTraderSpec(), lang=lang),
            gate=AccountGate(),
            prompts=self.tool_registry.catalog,
        )
        data_tools = self._data_tools(lang)
        wb_tools = WorkbenchTools(user_id=0, lang=lang, prompts=self.tool_registry.catalog)
        device_tools = DeviceTools(prompts=self.tool_registry.catalog)
        core_defs = self.tool_registry.all_localized(
            lang,
            trade_tools=trade_tools,
            data_tools=data_tools,
            workbench_tools=wb_tools,
            device_tools=device_tools,
        )
        return [_from_core_tool_def(t) for t in core_defs]


# ==================== 5. AgentRuntime (Complete Service Graph & Background Consumers) ====================


class AgentRuntime:
    """Complete `wiib_agent` (:8082) runtime graph bridging Core, Quant, and all 7 LLM Devices."""

    MONITOR_INTERVAL_SEC = 5.0
    WATCH_TIME_TICK_SEC = 5.0
    NEWS_POLL_SEC = 60.0
    ECON_POLL_SEC = 3600.0
    WHALE_POLL_SEC = 600.0
    TRADE_EVENT_POLL_MS = 2000

    def __init__(
        self,
        settings: Settings,
        *,
        db: Database | None = None,
        redis: RedisClient | None = None,
        connect_db: bool = True,
        start_background_tasks: bool = True,
        quant_config: QuantModuleConfig | None = None,
    ) -> None:
        self.settings = settings
        self.messages: MessageCatalog = get_message_catalog()
        self.core_prompts: PromptCatalog = get_prompt_catalog()
        self.prompts: PromptCatalogProtocol = CorePromptCatalogAdapter(self.core_prompts)
        self.tool_registry = ToolRegistry(self.core_prompts)

        self._owns_redis = redis is None
        self.redis = redis or RedisClient.from_settings(settings)

        self._connect_db = connect_db
        self._owns_db = db is None and connect_db
        self.db: Database = db if db is not None else Database.from_settings(settings)
        self._use_pg_repos = connect_db or db is not None
        self.start_background_tasks = start_background_tasks

        self.broadcaster = MarketBroadcaster(self.redis)

        # ---- Quant Module (#42) ----
        self.quant_module = QuantModule.create(
            settings,
            self.db,
            self.redis,
            config=quant_config,
            messages=self.messages,
        )
        self.sim_bridge = SimTradeClientBridge(self.quant_module.sim_client)
        self.lang_resolver: UserLangResolverProtocol = SimUserLangResolver(self.quant_module.sim_client)
        self.market_bridge = QuantMarketDataBridge(self.quant_module)

        # ---- BYOK Core (#30) ----
        self.crypto = ApiKeyCrypto.from_settings(settings)
        self.base_url_guard = BaseUrlGuard.from_settings(settings, messages=self.messages)
        self.model_builder = ByokModelBuilder()

        endpoint_repo = PgLlmEndpointRepository(self.db) if self._use_pg_repos else InMemoryLlmEndpointRepository()
        self.llm_endpoint_service = LlmEndpointService(
            endpoint_repo,
            self.crypto,
            self.base_url_guard,
            model_builder=self.model_builder,
            messages=self.messages,
        )
        self.llm_factory = CoreLlmClientFactory(self.llm_endpoint_service)
        self.react_loop: ReactLoopRunner = CoreReactLoopBridge()

        admin_repo = PgAdminRuntimeRepository(self.db) if self._use_pg_repos else InMemoryAdminRuntimeRepository()
        self.admin_runtime_manager = AiAgentRuntimeManager(
            admin_repo,
            model_builder=self.model_builder,
            crypto=self.crypto,
        )

        # ---- News & Calendar (#30) ----
        self.news_repo = PgNewsEventRepository(self.db) if self._use_pg_repos else InMemoryNewsEventRepository()
        self.econ_repo = PgEconCalendarRepository(self.db) if self._use_pg_repos else InMemoryEconCalendarRepository()
        self.news_translator = NewsTranslator(prompts=self.core_prompts)
        self.news_collector = NewsEventCollector(
            news_cache=self.quant_module.news_cache,
            client=self.quant_module.blockbeats_client,
            translator=self.news_translator,
            repo=self.news_repo,
            runtime_manager=self.admin_runtime_manager,
            paced_guard=self.quant_module.paced_guard,
        )
        self.public_quant_deps = PublicQuantDeps(news_repo=self.news_repo, econ_repo=self.econ_repo)
        self.admin_agent_deps = AdminAgentDeps(
            runtime_manager=self.admin_runtime_manager,
            binance_rest=self.quant_module.binance_rest,
            backfill_news=self.news_collector.backfill,
            messages=self.messages,
        )

        # ---- ToolBuilder (all 41 tools) ----
        self.trader_repo: TraderRepository = (
            PgTraderRepository(self.db) if self._use_pg_repos else InMemoryTraderRepository()
        )
        self.account_gates = AccountGates()
        self.entry_context = EntryContextCapturer(market_data=self.market_bridge, econ_repo=self.econ_repo)
        self.econ_gate = EconCalendarGate(econ_repo=self.econ_repo)
        self.tool_builder = CoreToolBuilderBridge(
            tool_registry=self.tool_registry,
            market_bridge=self.market_bridge,
            sim_client=self.quant_module.sim_client,
            sim_bridge=self.sim_bridge,
            trader_repo=self.trader_repo,
            econ_repo=self.econ_repo,
            llm_factory=self.llm_factory,
            prompts=self.prompts,
            account_gates=self.account_gates,
            entry_context=self.entry_context,
        )

        # ---- Devices 1, 2, 3: Autonomous Trader, Debrief, Review & ExperienceLedger ----
        self.exp_repo = PgExperienceRepository(self.db) if self._use_pg_repos else InMemoryExperienceRepository()
        self.experience_ledger = ExperienceLedger(self.exp_repo, self.trader_repo, prompts=self.prompts)
        self.trader_live_hub = TraderLiveHub()
        self.unreported_store = UnreportedEventsStore(self.trader_repo)
        self.preset_executor = PresetExecutor(
            self.trader_repo,
            self.sim_bridge,
            prompts=self.prompts,
            lang_resolver=self.lang_resolver,
        )
        self.trader_prompt_assembler = TraderPromptAssembler(prompts=self.prompts)

        self.trader_wakeup_runner = TraderWakeupRunner(
            self.trader_repo,
            self.sim_bridge,
            self.llm_factory,
            self.trader_live_hub,
            react_loop=self.react_loop,
            tool_builder=self.tool_builder,
            prompts=self.prompts,
            lang_resolver=self.lang_resolver,
            presets=self.preset_executor,
            unreported=self.unreported_store,
            system_prompt_fn=self._build_trader_system_prompt,
            on_citations=self.experience_ledger.record_citations,
            market_data=self.market_bridge,
            econ_repo=self.econ_repo,
            prompt_assembler=self.trader_prompt_assembler,
            account_gates=self.account_gates,
        )
        self.watch_sentinel = WatchSentinel(
            self.trader_repo,
            preset_executor=self.preset_executor,
            on_trigger=self._dispatch_trader_trigger,
        )
        self.trader_scheduler = TraderScheduler(
            self.trader_repo,
            self.trader_wakeup_runner,
            watch_sentinel=self.watch_sentinel,
            messages=self.messages,
            econ_gate=self.econ_gate,
        )
        self.volatility_sentinel = VolatilitySentinel(
            self.trader_repo,
            self.sim_bridge,
            on_trigger=self._dispatch_trader_trigger,
        )
        self.trade_event_listener = TradeEventListener(
            self.trader_repo,
            self.sim_bridge,
            self.unreported_store,
            on_trigger=self._dispatch_trader_trigger,
            prompts=self.prompts,
            lang_resolver=self.lang_resolver,
        )
        self.equity_drop_sentinel = EquityDropSentinel(
            self.trader_repo,
            self.sim_bridge,
            on_trigger=self._dispatch_trader_trigger,
        )

        self.debrief_runner = DebriefRunner(
            self.trader_repo,
            self.sim_bridge,
            self.llm_factory,
            self.experience_ledger,
            react_loop=self.react_loop,
            tool_builder=self.tool_builder,
            prompts=self.prompts,
            lang_resolver=self.lang_resolver,
            market_data=self.market_bridge,
        )
        self.review_assembler = ReviewMaterialAssembler(
            self.trader_repo,
            self.sim_bridge,
            self.experience_ledger,
            market_data=self.market_bridge,
            prompts=self.prompts,
        )
        self.review_runner = ReviewRunner(
            self.trader_repo,
            self.llm_factory,
            self.experience_ledger,
            self.review_assembler,
            prompts=self.prompts,
            lang_resolver=self.lang_resolver,
        )
        self.review_scheduler = ReviewScheduler(
            self.trader_repo,
            self.debrief_runner,
            self.review_runner,
        )

        self.trader_service = TraderService(
            self.trader_repo,
            self.sim_bridge,
            self.llm_factory,
            scheduler=self.trader_scheduler,
            review_scheduler=self.review_scheduler,
            live_hub=self.trader_live_hub,
            ledger=self.experience_ledger,
            lang_resolver=self.lang_resolver,
            messages=self.messages,
        )
        self.trader_action_service = TraderActionService(
            self.trader_service,
            self.trader_repo,
            scheduler=self.trader_scheduler,
            review_scheduler=self.review_scheduler,
            review_runner=self.review_runner,
            debrief_runner=self.debrief_runner,
            messages=self.messages,
        )
        self.trade_record_service = TradeRecordService(
            self.trader_repo,
            self.sim_bridge,
            debrief_runner=self.debrief_runner,
        )

        # ---- Devices 4, 5, 6, 7: Chat Workbench, Behavior, Replay Coach, PromptGen ----
        self.concurrency_gate = ChatConcurrencyGate(self.redis)
        self.context_store = (
            PgChatContextStore(self.db) if self._use_pg_repos else InMemoryChatContextStore()
        )
        self.history_service = (
            PgChatHistoryService(self.db, self.prompts)
            if self._use_pg_repos
            else InMemoryChatHistoryService(self.prompts)
        )
        self.pref_service = WorkbenchPrefService(self.db if self._use_pg_repos else None)
        self.workbench_run_registry = WorkbenchRunRegistry()
        self.child_runs = ChildRunRegistry(
            self.context_store,
            self.workbench_run_registry,
            self.pref_service,
            self.prompts,
        )
        self.approval_registry = ApprovalRegistry()
        self.trader_picker = TraderPickerGate(self.workbench_run_registry)

        self.deep_analysis_repo = (
            PgDeepAnalysisRepository(self.db) if self._use_pg_repos else InMemoryDeepAnalysisRepository()
        )
        self.deep_analysis_service = DeepAnalysisService(
            self.deep_analysis_repo,
            market_data=self.market_bridge,
            prompts=self.prompts,
        )
        self.narrative_verification_service = NarrativeVerificationService(
            self.deep_analysis_repo,
            self.market_bridge,
        )
        self.delegate_runner = DelegateRunner(
            self.llm_factory,
            self.child_runs,
            react_loop=self.react_loop,
            tool_builder=self.tool_builder,
            prompts=self.prompts,
        )

        self.behavior_collector = BehaviorDataCollector(sim_client=self.sim_bridge)
        self.behavior_workflow = BehaviorAnalysisWorkflow(
            self.behavior_collector,
            prompts=self.prompts,
            llm_factory=self.llm_factory,
        )
        self.behavior_service = BehaviorAnalysisService(self.behavior_workflow, prompts=self.prompts)

        # Complete late-bound tool_builder wiring for WorkbenchTools
        self.tool_builder.trader_service = self.trader_service
        self.tool_builder.deep_analysis = self.deep_analysis_service
        self.tool_builder.behavior_service = self.behavior_service
        self.tool_builder.delegate_runner = self.delegate_runner
        self.tool_builder.child_runs = self.child_runs
        self.tool_builder.run_registry = self.workbench_run_registry
        self.tool_builder.trader_picker = self.trader_picker

        self.workbench_service = WorkbenchService(
            self.llm_factory,
            concurrency_gate=self.concurrency_gate,
            context_store=self.context_store,
            history_service=self.history_service,
            pref_service=self.pref_service,
            run_registry=self.workbench_run_registry,
            child_runs=self.child_runs,
            approval_registry=self.approval_registry,
            trader_picker=self.trader_picker,
            react_loop=self.react_loop,
            tool_builder=self.tool_builder,
            prompts=self.prompts,
            lang_resolver=self.lang_resolver,
        )

        prompt_gen_store = PgPromptGenStore(self.db) if self._use_pg_repos else InMemoryPromptGenStore()
        prompt_gen_facts = PromptGenFacts(
            prompts=self.prompts,
            template_preview_fn=self.trader_prompt_assembler.template_preview,
            default_instructions_fn=self.trader_prompt_assembler.default_instructions,
            trader_max_model_calls=MAX_MODEL_CALLS,
        )
        self.prompt_gen_service = PromptGenService(
            self.llm_factory,
            store=prompt_gen_store,
            facts=prompt_gen_facts,
            react_loop=self.react_loop,
            concurrency_gate=self.concurrency_gate,
            prompts=self.prompts,
            lang_resolver=self.lang_resolver,
            trader_lookup=self.trader_service,
            extra_tools_fn=self.tool_builder.build_prompt_gen_trader_query_tools,
            play_stats_fn=self._build_promptgen_play_stats,
        )
        self.replay_coach_service = ReplayCoachService(
            self.llm_factory,
            prompts=self.prompts,
            lang_resolver=self.lang_resolver,
        )

        # ---- KlineStreamConsumer fanout (Quant + Trader + EquityDrop + Review + NarrativeVerification) ----
        self.quant_module.kline_stream_consumer.add_listener(self._on_kline_closed)

        self._bg_tasks: list[asyncio.Task[None]] = []
        self._active = False
        self._started = False

    def _build_trader_system_prompt(self, trader: AiTraderRecord, lang: AgentLang) -> str:
        return self.trader_prompt_assembler.assemble(trader, lang)

    async def _build_promptgen_play_stats(self, trader: AiTraderRecord, lang: AgentLang) -> str | None:
        if trader.sim_user_id is None:
            return None
        try:
            closed = await self.sim_bridge.get_closed_positions(trader.sim_user_id, limit=PlayStatsAssembler.FETCH_LIMIT)
            if not closed:
                return None
            plans = await self.trader_repo.list_plans(trader.id, trader.round_no)
            if not pair_closed_positions(closed, plans):
                return None
            return await PlayStatsAssembler(self.prompts).assemble_with_replay(
                closed,
                plans,
                CaseFileBuilder(self.market_bridge),
                lang,
            )
        except Exception:
            return None

    async def _dispatch_trader_trigger(self, trader_id: int, trigger: Any) -> None:
        await self.trader_scheduler.dispatch(trader_id, trigger)

    async def _on_kline_closed(self, event: KlineClosedEvent) -> None:
        bar_data = (
            KlineBarData(
                symbol=event.symbol,
                interval=event.interval,
                open_time=event.bar.open_time,
                close_time=event.bar.close_time,
                open=event.bar.open,
                high=event.bar.high,
                low=event.bar.low,
                close=event.bar.close,
                volume=event.bar.volume,
            )
            if event.bar is not None
            else None
        )
        if bar_data is None:
            return
        ev = KlineClosedEventData(
            symbol=event.symbol,
            interval=event.interval,
            close_time=event.close_time,
            bar=bar_data,
        )
        await asyncio.gather(
            self._safe("trader_scheduler", self.trader_scheduler.on_kline_closed(ev)),
            self._safe("equity_drop", self.equity_drop_sentinel.on_kline_closed(ev)),
            self._safe("review_scheduler", self.review_scheduler.on_kline_closed(ev)),
            self._safe("narrative_verify", self.narrative_verification_service.verify_due()),
        )

    @staticmethod
    async def _safe(label: str, coro: Awaitable[Any]) -> None:
        try:
            await coro
        except Exception as exc:
            logger.warning("[AgentRuntime] %s handler error: %s", label, exc)

    # ---- Lifecycle ----

    async def startup(self) -> None:
        if self._owns_db:
            await self.db.connect()
        await self._on_open()
        self._started = True

    async def shutdown(self) -> None:
        await self._on_close()
        if self._owns_db:
            await self.db.close()
        if self._owns_redis:
            await self.redis.close()
        self._started = False

    async def _on_open(self) -> None:
        if self._active:
            return
        self._active = True
        self.trader_live_hub.open()
        self.trader_scheduler.open()
        self.review_scheduler.open()
        with contextlib.suppress(Exception):
            await self.concurrency_gate.clear_leftovers()

        if not self.start_background_tasks:
            return

        await self._safe("watch_reload", self.watch_sentinel.reload())
        await self.quant_module.start(start_streams=True, start_warmup=False, ensure_accounts=self._connect_db)
        self._bg_tasks = [
            asyncio.create_task(self._price_pubsub_loop(), name="agent-feed-price"),
            asyncio.create_task(self._trade_event_stream_loop(), name="agent-trade-events"),
            asyncio.create_task(self._watch_at_time_loop(), name="agent-watch-at-time"),
            asyncio.create_task(self._news_poll_loop(), name="agent-news-collector"),
            asyncio.create_task(self._econ_poll_loop(), name="agent-econ-calendar"),
            asyncio.create_task(self._whale_pool_loop(), name="agent-whale-pool"),
            asyncio.create_task(self._whale_poll_loop(), name="agent-whale-poll"),
            asyncio.create_task(self._monitor_loop(), name="agent-process-monitor"),
        ]

    async def _on_close(self) -> None:
        if not self._active and not self._bg_tasks:
            return
        self._active = False
        self.trader_scheduler.close()
        self.review_scheduler.close()
        self.trader_live_hub.close()
        self.quant_module.whale_pool_task.close()
        self.quant_module.whale_position_task.close()
        for task in self._bg_tasks:
            task.cancel()
        for task in self._bg_tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._bg_tasks.clear()
        with contextlib.suppress(Exception):
            await self.quant_module.stop()

    # ---- Background Loops ----

    async def _price_pubsub_loop(self) -> None:
        pubsub = self.redis.pubsub()
        await pubsub.subscribe(MarketStreamChannels.PRICE)
        try:
            async for message in pubsub.listen():
                if not self._active:
                    break
                if message.get("type") != "message":
                    continue
                data = message.get("data")
                if data is None:
                    continue
                await self.handle_feed_price_message(data)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("[AgentRuntime] feed:price loop error: %s", exc)
        finally:
            with contextlib.suppress(Exception):
                await pubsub.unsubscribe(MarketStreamChannels.PRICE)
                await pubsub.close()

    async def handle_feed_price_message(self, payload: str | bytes) -> None:
        """Process one `feed:price` JSON tick into VolatilitySentinel + WatchSentinel."""
        try:
            text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
            obj = json.loads(text)
            if not isinstance(obj, dict) or obj.get("type") not in ("markprice", "mark_price", "futures", "mark"):
                return
            symbol = str(obj.get("symbol", "")).strip().upper()
            raw_price = obj.get("price")
            if not symbol or raw_price is None:
                return
            price = Decimal(str(raw_price))
            ts = int(obj.get("ts") or now_ms())
        except Exception:
            return
        await self._safe("volatility_sentinel", self.volatility_sentinel.on_price_tick(symbol, price, ts))
        await self._safe("watch_sentinel", self.watch_sentinel.on_price_tick(symbol, price, ts))

    async def _trade_event_stream_loop(self) -> None:
        stream_key = TradeEventListener.STREAM
        group = TradeEventListener.GROUP
        consumer = f"agent-local-{time.monotonic_ns():x}"
        try:
            await self.redis.xgroup_create(stream_key, group, id="0", mkstream=True)
            while self._active:
                entries = await self.redis.xreadgroup(
                    group,
                    consumer,
                    {stream_key: ">"},
                    count=20,
                    block=self.TRADE_EVENT_POLL_MS,
                )
                for _stream, records in entries:
                    for msg_id, fields in records:
                        raw_json = fields.get("json")
                        if raw_json:
                            try:
                                event = TradeEvent.model_validate_json(raw_json)
                                await self.trade_event_listener.on_event(event)
                            except Exception as exc:
                                logger.warning("[AgentRuntime] trade-event failed id=%s: %s", msg_id, exc)
                        await self.redis.xack(stream_key, group, msg_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("[AgentRuntime] stream:trade-event loop error: %s", exc)

    async def _watch_at_time_loop(self) -> None:
        while self._active:
            await asyncio.sleep(self.WATCH_TIME_TICK_SEC)
            await self._safe("watch_reload", self.watch_sentinel.reload())

    async def _news_poll_loop(self) -> None:
        while self._active:
            await self._safe("news_collector", self.news_collector.collect())
            await asyncio.sleep(self.NEWS_POLL_SEC)

    async def _econ_poll_loop(self) -> None:
        while self._active:
            await self._safe("econ_calendar", self.quant_module.econ_calendar_collector.collect())
            await asyncio.sleep(self.ECON_POLL_SEC)

    @staticmethod
    def _seconds_until_sgt(hour: int, minute: int) -> float:
        now_sgt = datetime.now(SGT)
        target = now_sgt.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= now_sgt:
            target += timedelta(days=1)
        return max(1.0, (target - now_sgt).total_seconds())

    async def _whale_pool_loop(self) -> None:
        pool_task = self.quant_module.whale_pool_task
        if not pool_task.config.enabled:
            return
        logger.info("[WhalePool] starting cold-boot pool check")
        await self._safe("whale_pool_bootstrap", pool_task.bootstrap(cold_start=True))
        if self._active:
            logger.info("[WhalePool] cold-boot check finished; triggering initial position poll")
            await self._safe("whale_position_poll", self.quant_module.whale_position_task.poll())
        while self._active:
            wait_sec = self._seconds_until_sgt(pool_task.CRON_HOUR_SGT, pool_task.CRON_MINUTE_SGT)
            await asyncio.sleep(wait_sec)
            if not self._active:
                break
            logger.info("[WhalePool] starting daily pool refresh")
            await self._safe("whale_pool_daily", pool_task.daily())

    async def _whale_poll_loop(self) -> None:
        pos_task = self.quant_module.whale_position_task
        if not pos_task.config.enabled:
            return
        while self._active:
            await self._safe("whale_position_poll", pos_task.poll())
            await asyncio.sleep(self.WHALE_POLL_SEC)

    async def _monitor_loop(self) -> None:
        while self._active:
            await self._safe(
                "process_monitor",
                self.broadcaster.broadcast_monitor("agent", collect_process_metrics()),
            )
            await asyncio.sleep(self.MONITOR_INTERVAL_SEC)


# ==================== 6. FastAPI App Factory (`create_app` & `app`) ====================


def create_app(
    settings: Settings | None = None,
    *,
    db: Database | None = None,
    redis: RedisClient | None = None,
    connect_db: bool = True,
    start_background_tasks: bool = True,
    quant_config: QuantModuleConfig | None = None,
) -> FastAPI:
    """Construct and wire the complete `wiib_agent` (:8082) FastAPI application."""
    cfg = settings or get_settings()
    runtime = AgentRuntime(
        cfg,
        db=db,
        redis=redis,
        connect_db=connect_db,
        start_background_tasks=start_background_tasks,
        quant_config=quant_config,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        fastapi_app.state.runtime = runtime
        await runtime.startup()
        try:
            yield
        finally:
            await runtime.shutdown()

    fastapi_app = FastAPI(title="wiib-agent", version="0.1.0", lifespan=lifespan)

    # Populate app.state for dependency resolvers
    fastapi_app.state.runtime = runtime
    fastapi_app.state.quant_module = runtime.quant_module
    fastapi_app.state.llm_endpoint_service = runtime.llm_endpoint_service
    fastapi_app.state.admin_agent_deps = runtime.admin_agent_deps
    fastapi_app.state.public_quant_deps = runtime.public_quant_deps
    fastapi_app.state.trader_service = runtime.trader_service
    fastapi_app.state.trader_action_service = runtime.trader_action_service
    fastapi_app.state.trade_record_service = runtime.trade_record_service
    fastapi_app.state.trader_live_hub = runtime.trader_live_hub
    fastapi_app.state.trader_scheduler = runtime.trader_scheduler
    fastapi_app.state.experience_ledger = runtime.experience_ledger
    fastapi_app.state.sim_trade_client = runtime.sim_bridge
    fastapi_app.state.user_lang_resolver = runtime.lang_resolver
    fastapi_app.state.workbench_service = runtime.workbench_service
    fastapi_app.state.prompt_gen_service = runtime.prompt_gen_service
    fastapi_app.state.replay_coach_service = runtime.replay_coach_service
    fastapi_app.state.behavior_service = runtime.behavior_service

    # Exception handlers (HTTP 200 Result<T> envelope + X-Lang localization)
    register_exception_handlers(fastapi_app)

    # Health check
    @fastapi_app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "agent",
            "ready": True,
        }

    # 1. wiib_agent core routers (#30)
    fastapi_app.include_router(create_llm_endpoints_router())
    fastapi_app.include_router(create_admin_ai_agent_router())
    fastapi_app.include_router(create_public_quant_router())

    # 2. wiib_agent 7 LLM Device routers (#39)
    fastapi_app.include_router(
        create_trader_router(
            trader_service=runtime.trader_service,
            action_service=runtime.trader_action_service,
            trade_record_service=runtime.trade_record_service,
            prompt_assembler=runtime.trader_prompt_assembler,
            live_hub=runtime.trader_live_hub,
            scheduler=runtime.trader_scheduler,
            ledger=runtime.experience_ledger,
            sim_client=runtime.sim_bridge,
            lang_resolver=runtime.lang_resolver,
            messages=runtime.messages,
        )
    )
    fastapi_app.include_router(
        create_workbench_router(
            runtime.workbench_service,
            trader_service=runtime.trader_service,
            messages=runtime.messages,
        )
    )
    fastapi_app.include_router(create_prompt_gen_router(runtime.prompt_gen_service))
    fastapi_app.include_router(create_replay_coach_router(runtime.replay_coach_service))

    # 3. Embedded wiib_quant routers (#42 — all 23 endpoints)
    for quant_router in get_all_quant_routers(runtime.quant_module):
        fastapi_app.include_router(quant_router)

    # Middleware stack (added innermost -> outermost so RequestLangMiddleware runs FIRST)
    fastapi_app.add_middleware(InternalApiMiddleware, internal_api_token=cfg.internal_api_token)
    fastapi_app.add_middleware(RequestLangMiddleware)

    return fastapi_app


# Default ASGI entrypoint (`uvicorn wiib_agent.app:app`)
app = create_app()
