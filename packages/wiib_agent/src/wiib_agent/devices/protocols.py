"""Thin typing Protocols, shared DTOs, SSE framing, and default YAML PromptCatalog / ReactLoop.

All 7 LLM devices depend ONLY on these protocols (plus wiib_common) so they run and test
independently in parallel with `agent-core-author` and snap directly into `llm/`, `byok/`,
`tools/`, and `app.py` during Wave 3 wiring.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import yaml
from fastapi.responses import StreamingResponse

from wiib_common.enums import AgentLang

SGT = timezone(timedelta(hours=8))

WATCH_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ZECUSDT",
    "HYPEUSDT",
)

PLAY_TYPES: frozenset[str] = frozenset(
    {
        "BREAKOUT",
        "PULLBACK",
        "REVERSAL",
        "TREND_FOLLOW",
        "RANGE",
        "NEWS",
        "FUNDING",
        "OTHER",
    }
)

SERIAL_TOOLS: frozenset[str] = frozenset(
    {
        "get_account",
        "open_position",
        "close_position",
        "reverse_position",
        "set_stop_loss",
        "set_take_profit",
        "write_plan",
        "cancel_order",
        "set_watch",
    }
)

OPAQUE_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "wiib_responses_items",
        "wiib_anthropic_blocks",
        "wiib_gemini_parts",
    }
)


def now_ms() -> int:
    return int(time.time() * 1000)


def utc_now() -> datetime:
    """Return naive local-timezone wall clock matching Postgres CURRENT_TIMESTAMP and wiib-sim."""
    return datetime.now()


def format_sgt(epoch_ms: int) -> str:
    """Format epoch milliseconds in Asia/Singapore as yyyy-MM-dd HH:mm."""
    return datetime.fromtimestamp(epoch_ms / 1000, tz=SGT).strftime("%Y-%m-%d %H:%M")


def format_sgt_short(epoch_ms: int) -> str:
    """Format epoch milliseconds in Asia/Singapore as MM-dd HH:mm."""
    return datetime.fromtimestamp(epoch_ms / 1000, tz=SGT).strftime("%m-%d %H:%M")


def sgt_day(epoch_ms: int) -> date:
    """Calendar date in Asia/Singapore for an epoch millisecond timestamp."""
    return datetime.fromtimestamp(epoch_ms / 1000, tz=SGT).date()


def sgt_day_start_ms(epoch_ms: int) -> int:
    """Midnight (00:00 SGT) epoch ms for the SGT date containing epoch_ms."""
    dt = datetime.fromtimestamp(epoch_ms / 1000, tz=SGT)
    midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(midnight.timestamp() * 1000)


def dt_to_ms(value: datetime | str | int | float | None) -> int:
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return 0
        try:
            return int(float(text))
        except ValueError:
            pass
        iso = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
        try:
            value = datetime.fromisoformat(iso)
        except ValueError:
            return 0
    return int(value.timestamp() * 1000)


def extract_json(raw: str) -> str:
    """Extract JSON object/array from raw LLM output (stripping markdown fences/prose)."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        return text
    start_obj = text.find("{")
    end_obj = text.rfind("}")
    if start_obj >= 0 and end_obj > start_obj:
        return text[start_obj : end_obj + 1]
    start_arr = text.find("[")
    end_arr = text.rfind("]")
    if start_arr >= 0 and end_arr > start_arr:
        return text[start_arr : end_arr + 1]
    return text


def decimal_str(value: Decimal | float | int | None) -> str:
    if value is None:
        return "-"
    d = value if isinstance(value, Decimal) else Decimal(str(value))
    if not d.is_finite():
        return "-"
    normalized = d.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj) if obj.is_finite() else None
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if hasattr(obj, "to_camel_dict"):
        return obj.to_camel_dict()
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", by_alias=True)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=json_default)


# ==================== LLM / Tool / Streaming Data Models ====================


@dataclass
class ToolCallItem:
    id: str
    name: str
    arguments: str = "{}"

    def parsed_args(self) -> dict[str, Any] | str:
        try:
            loaded = json.loads(self.arguments) if self.arguments else {}
            return loaded if isinstance(loaded, dict) else self.arguments
        except Exception:
            return self.arguments

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCallItem:
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            arguments=str(data.get("arguments", "{}")),
        )


@dataclass
class ToolResultItem:
    id: str
    name: str
    content: str

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "content": self.content}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolResultItem:
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            content=str(data.get("content", "")),
        )


@dataclass
class LlmMessage:
    """Protocol-agnostic chat message (user / assistant / tool / system)."""

    role: str
    content: str = ""
    tool_calls: list[ToolCallItem] = field(default_factory=list)
    tool_results: list[ToolResultItem] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def without_opaque(self) -> LlmMessage:
        cleaned = {k: v for k, v in self.metadata.items() if k not in OPAQUE_METADATA_KEYS}
        return LlmMessage(
            role=self.role,
            content=self.content,
            tool_calls=list(self.tool_calls),
            tool_results=list(self.tool_results),
            metadata=cleaned,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["toolCalls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_results:
            out["toolResults"] = [tr.to_dict() for tr in self.tool_results]
        if self.metadata:
            out["metadata"] = self.metadata
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LlmMessage:
        return cls(
            role=str(data.get("role", "user")),
            content=str(data.get("content") or ""),
            tool_calls=[ToolCallItem.from_dict(tc) for tc in data.get("toolCalls", data.get("tool_calls", []))],
            tool_results=[
                ToolResultItem.from_dict(tr) for tr in data.get("toolResults", data.get("tool_results", []))
            ],
            metadata=dict(data.get("metadata") or {}),
        )

    @classmethod
    def user(cls, text: str) -> LlmMessage:
        return cls(role="user", content=text)

    @classmethod
    def assistant(
        cls,
        text: str = "",
        tool_calls: list[ToolCallItem] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LlmMessage:
        return cls(role="assistant", content=text, tool_calls=list(tool_calls or []), metadata=dict(metadata or {}))

    @classmethod
    def tool(cls, results: list[ToolResultItem]) -> LlmMessage:
        return cls(role="tool", tool_results=list(results))

    @classmethod
    def system(cls, text: str) -> LlmMessage:
        return cls(role="system", content=text)


@dataclass
class UsageSnapshot:
    model_calls: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    last_prompt_tokens: int | None = None

    def add(self, other: UsageSnapshot | None) -> None:
        if other is None:
            return
        self.model_calls += other.model_calls
        if other.prompt_tokens is not None:
            self.prompt_tokens = (self.prompt_tokens or 0) + other.prompt_tokens
            self.last_prompt_tokens = other.last_prompt_tokens or other.prompt_tokens
        if other.completion_tokens is not None:
            self.completion_tokens = (self.completion_tokens or 0) + other.completion_tokens
        if other.total_tokens is not None:
            self.total_tokens = (self.total_tokens or 0) + other.total_tokens
        if other.cached_tokens is not None:
            self.cached_tokens = (self.cached_tokens or 0) + other.cached_tokens


@dataclass
class SearchSource:
    url: str
    title: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"url": self.url}
        if self.title is not None:
            out["title"] = self.title
        return out


@dataclass
class SearchEventData:
    phase: str  # searching | searched | cited | failed
    query: str | None = None
    sources: list[SearchSource] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "phase": self.phase,
            "sources": [s.to_dict() for s in self.sources],
        }
        if self.query is not None:
            out["query"] = self.query
        return out


@dataclass
class LlmResponse:
    text: str = ""
    tool_calls: list[ToolCallItem] = field(default_factory=list)
    usage: UsageSnapshot | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    search_events: list[SearchEventData] = field(default_factory=list)


@dataclass
class LlmStreamChunk:
    text: str = ""
    tool_calls: list[ToolCallItem] = field(default_factory=list)
    usage: UsageSnapshot | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    search_event: SearchEventData | None = None
    done: bool = False


@dataclass
class ToolDef:
    """Callable tool definition accepted by the ReAct loop."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    serial: bool = False


@dataclass
class EndpointConfig:
    """Resolved BYOK endpoint metadata (no plaintext secret exposed in views)."""

    id: int
    user_id: int
    name: str
    api_protocol: str = "openai"
    base_url: str = ""
    model: str = ""
    reasoning_effort: str | None = None
    web_search: bool = False
    antigravity: bool = False
    context_window: int = 256_000
    is_default: bool = False

    @property
    def model_label(self) -> str:
        return f"{self.name} · {self.model}" if self.name else self.model

    @property
    def supports_search(self) -> bool:
        return self.web_search and self.api_protocol in {"responses", "anthropic", "gemini"}


@dataclass
class KlineBarData:
    symbol: str
    interval: str
    open_time: int
    close_time: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal = Decimal("0")


@dataclass
class KlineClosedEventData:
    symbol: str
    interval: str
    close_time: int
    bar: KlineBarData


@dataclass
class ReactLoopOptions:
    max_calls: int = 8
    streaming: bool = False
    deadline_ms: int | None = None
    cancel_event: asyncio.Event | None = None
    serial_tools: frozenset[str] = frozenset()
    stop_when: Callable[[], bool] | None = None
    inbox: Callable[[], list[LlmMessage]] | None = None
    tool_gate: Callable[[LlmMessage], LlmMessage | None] | None = None
    on_model_start: Callable[[int], Any] | None = None
    on_token: Callable[[str], Any] | None = None
    on_model_end: Callable[[int, LlmMessage], Any] | None = None
    on_tool_calls: Callable[[list[ToolCallItem]], Any] | None = None
    on_tool_result: Callable[[ToolResultItem, bool], Any] | None = None
    on_message: Callable[[LlmMessage], Any] | None = None
    on_search: Callable[[SearchEventData], Any] | None = None
    not_executed_text: str = "Tool call not executed because model call budget was exhausted."
    last_call_notice: str = "Final model call budget reached; do not call tools, summarize now."


@dataclass
class ReactLoopResult:
    messages: list[LlmMessage]
    final_text: str
    usage: UsageSnapshot
    cancelled: bool = False
    hit_call_limit: bool = False


# ==================== Thin Typing Protocols ====================


@runtime_checkable
class LlmClientProtocol(Protocol):
    @property
    def fingerprint(self) -> str: ...

    @property
    def context_window(self) -> int: ...

    @property
    def model_label(self) -> str: ...

    @property
    def tools(self) -> Sequence[ToolDef]: ...

    async def call(
        self,
        messages: Sequence[LlmMessage],
        *,
        no_cache: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> LlmResponse: ...

    def stream(
        self,
        messages: Sequence[LlmMessage],
        *,
        no_cache: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LlmStreamChunk]: ...


@runtime_checkable
class LlmClientFactory(Protocol):
    async def resolve_endpoint(
        self,
        user_id: int,
        *,
        endpoint_id: int | None = None,
        purpose: str | None = None,
    ) -> EndpointConfig | None: ...

    async def build_client(
        self,
        user_id: int,
        *,
        endpoint: EndpointConfig,
        system_prompt: str,
        tools: Sequence[ToolDef] = (),
        web_search: bool = False,
    ) -> LlmClientProtocol: ...

    async def test_connection(self, endpoint: EndpointConfig) -> str | None: ...


@runtime_checkable
class ReactLoopRunner(Protocol):
    async def run(
        self,
        client: LlmClientProtocol,
        messages: Sequence[LlmMessage],
        options: ReactLoopOptions,
    ) -> ReactLoopResult: ...


@runtime_checkable
class PromptCatalogProtocol(Protocol):
    def get(self, lang: AgentLang | str, key: str, vars: Mapping[str, Any] | None = None) -> str: ...

    def find(self, lang: AgentLang | str, key: str, vars: Mapping[str, Any] | None = None) -> str | None: ...


@runtime_checkable
class UserLangResolverProtocol(Protocol):
    async def of(self, user_id: int) -> AgentLang: ...


@runtime_checkable
class SimTradeClientProtocol(Protocol):
    async def ensure_account(self, username: str, initial_balance: Decimal) -> int: ...

    async def delete_account(self, username: str) -> None: ...

    async def get_equity(self, sim_user_id: int) -> Decimal: ...

    async def get_all_positions(self, sim_user_id: int) -> list[dict[str, Any]]: ...

    async def get_closed_positions(self, sim_user_id: int, limit: int = 200) -> list[dict[str, Any]]: ...

    async def get_pending_orders(self, sim_user_id: int, symbol: str | None = None) -> list[dict[str, Any]]: ...

    async def get_group_orders(self, sim_user_id: int, order_group: str) -> list[dict[str, Any]]: ...

    async def close_position(self, sim_user_id: int, request: dict[str, Any]) -> dict[str, Any]: ...

    async def cancel_order(self, sim_user_id: int, order_id: int) -> dict[str, Any]: ...

    async def set_stop_loss(self, sim_user_id: int, position_id: int, stop_losses: list[dict[str, Any]]) -> None: ...

    async def get_ledger(
        self, sim_user_id: int, before_id: int | None = None, limit: int = 50
    ) -> list[dict[str, Any]]: ...

    async def get_position_history(
        self, sim_user_id: int, page_num: int = 1, page_size: int = 20
    ) -> dict[str, Any]: ...

    async def fetch_behavior_section(self, user_id: int, endpoint: str) -> str: ...


@runtime_checkable
class ToolBuilderProtocol(Protocol):
    def build_trader_tools(self, context: Mapping[str, Any]) -> list[ToolDef]: ...

    def build_debrief_tools(self, context: Mapping[str, Any]) -> list[ToolDef]: ...

    def build_workbench_tools(self, context: Mapping[str, Any]) -> list[ToolDef]: ...

    def build_delegate_tools(self, worker: str, context: Mapping[str, Any]) -> list[ToolDef]: ...

    def build_prompt_gen_tools(self, context: Mapping[str, Any]) -> list[ToolDef]: ...


@runtime_checkable
class MarketDataProviderProtocol(Protocol):
    async def get_mark_price(self, symbol: str) -> Decimal | None: ...

    async def get_quotes(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]: ...

    async def load_klines(
        self, symbol: str, interval: str, start_ms: int, end_ms: int
    ) -> list[KlineBarData]: ...

    async def get_market_assembly(self, symbol: str) -> dict[str, Any]: ...

    async def get_news_flashes(self, lang: AgentLang) -> list[dict[str, Any]]: ...


# ==================== Default Implementations (Standalone + Wave 3 Compatible) ====================


class DefaultUserLangResolver:
    """Fallback lang resolver returning ZH unless configured per user."""

    def __init__(self, overrides: dict[int, AgentLang] | None = None, default: AgentLang = AgentLang.ZH) -> None:
        self._overrides = dict(overrides or {})
        self._default = default

    async def of(self, user_id: int) -> AgentLang:
        return self._overrides.get(user_id, self._default)


class YamlPromptCatalog:
    """Loads bilingual prompt YAMLs from `wiib_agent/resources/prompts/{zh,en}/*.yml`."""

    _VAR_DOUBLE = re.compile(r"\{\{(\w+)\}\}")
    _VAR_SINGLE = re.compile(r"\{(\w+)\}")

    def __init__(self, base_dir: Path | None = None) -> None:
        self._base_dir = base_dir or (Path(__file__).resolve().parent.parent / "resources" / "prompts")
        self._bundles: dict[AgentLang, dict[str, str]] = {AgentLang.ZH: {}, AgentLang.EN: {}}
        self._load()

    def _load(self) -> None:
        for lang in (AgentLang.ZH, AgentLang.EN):
            lang_dir = self._base_dir / lang.value
            if not lang_dir.is_dir():
                continue
            flat: dict[str, str] = {}
            for yml_file in sorted(lang_dir.glob("*.yml")):
                data = yaml.safe_load(yml_file.read_text(encoding="utf-8")) or {}
                self._flatten(data, "", flat)
            self._bundles[lang] = flat

    @classmethod
    def _flatten(cls, node: Any, prefix: str, out: dict[str, str]) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                cls._flatten(v, key, out)
        elif node is not None:
            out[prefix] = str(node)

    def find(self, lang: AgentLang | str, key: str, vars: Mapping[str, Any] | None = None) -> str | None:
        resolved = lang if isinstance(lang, AgentLang) else AgentLang.of(lang)
        template = self._bundles.get(resolved, {}).get(key)
        if template is None and resolved != AgentLang.ZH:
            template = self._bundles.get(AgentLang.ZH, {}).get(key)
        if template is None:
            return None
        return self._render(template, vars)

    def get(self, lang: AgentLang | str, key: str, vars: Mapping[str, Any] | None = None) -> str:
        found = self.find(lang, key, vars)
        return found if found is not None else key

    @classmethod
    def _render(cls, template: str, vars: Mapping[str, Any] | None) -> str:
        if not vars:
            return template

        def repl(match: re.Match[str]) -> str:
            name = match.group(1)
            return str(vars[name]) if name in vars else match.group(0)

        out = cls._VAR_DOUBLE.sub(repl, template)
        return cls._VAR_SINGLE.sub(repl, out)


_DEFAULT_PROMPT_CATALOG: YamlPromptCatalog | None = None


def get_default_prompt_catalog() -> YamlPromptCatalog:
    global _DEFAULT_PROMPT_CATALOG
    if _DEFAULT_PROMPT_CATALOG is None:
        _DEFAULT_PROMPT_CATALOG = YamlPromptCatalog()
    return _DEFAULT_PROMPT_CATALOG


def compute_client_fingerprint(
    system_prompt: str,
    tools: Sequence[ToolDef],
    origin: str = "",
) -> str:
    h = hashlib.sha256()
    h.update(origin.encode("utf-8"))
    h.update(b"\x00")
    h.update(system_prompt.encode("utf-8"))
    for tool in sorted(tools, key=lambda t: t.name):
        h.update(b"\x00")
        h.update(tool.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(json.dumps(tool.parameters, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def estimate_messages_tokens(messages: Sequence[LlmMessage]) -> int:
    """Rough char-based token estimate matching upstream fallback (~3 chars/token)."""
    total_chars = 0
    for m in messages:
        total_chars += len(m.content)
        for tc in m.tool_calls:
            total_chars += len(tc.name) + len(tc.arguments)
        for tr in m.tool_results:
            total_chars += len(tr.name) + len(tr.content)
    return max(1, total_chars // 3) if total_chars > 0 else 0


async def _maybe_await(val: Any) -> Any:
    if inspect.isawaitable(val):
        return await val
    return val


def is_unauthorized_error(exc: BaseException) -> bool:
    """Detect HTTP 401/403 authentication errors from upstream LLM gateways."""
    for attr in ("status", "status_code"):
        code = getattr(exc, attr, None)
        if code in (401, 403):
            return True
    response = getattr(exc, "response", None)
    if response is not None and (
        getattr(response, "status_code", None) in (401, 403)
        or getattr(response, "status", None) in (401, 403)
    ):
        return True
    msg = str(exc).lower()
    # A multi-channel relay reporting an internal upstream channel auth failure over HTTP 200 SSE
    # does not mean the user's own BYOK API key is invalid.
    if "upstream authentication failed" in msg or "upstream auth" in msg:
        return False
    return any(
        needle in msg
        for needle in (
            "401",
            "403",
            "unauthorized",
            "invalid api key",
            "invalid_api_key",
            "incorrect api key",
            "authentication failed",
            "authentication_error",
            "permission_error",
            "forbidden",
        )
    )


class SimpleReactLoopRunner:
    """Async ReAct loop compatible with `ReactLoopRunner` protocol.

    Handles streaming/blocking execution, call budget, deadline, cancellation, serial vs
    parallel tool batches, `tool_gate`, `stop_when`, and mid-turn `inbox` draining.
    """

    async def run(
        self,
        client: LlmClientProtocol,
        messages: Sequence[LlmMessage],
        options: ReactLoopOptions,
    ) -> ReactLoopResult:
        history: list[LlmMessage] = list(messages)
        usage = UsageSnapshot()
        tool_map: dict[str, ToolDef] = {t.name: t for t in client.tools}
        final_text = ""
        cancelled = False
        hit_call_limit = False

        for call_no in range(1, options.max_calls + 1):
            if options.cancel_event is not None and options.cancel_event.is_set():
                cancelled = True
                break
            if options.deadline_ms is not None and now_ms() >= options.deadline_ms:
                raise TimeoutError("ReAct loop deadline exceeded")

            if options.on_model_start is not None:
                await _maybe_await(options.on_model_start(call_no))

            assistant_msg, call_usage = await self._invoke_model(client, history, options)
            if call_usage is not None:
                usage.add(call_usage)
            else:
                usage.model_calls += 1

            history.append(assistant_msg)
            if assistant_msg.content:
                final_text = assistant_msg.content

            if options.on_model_end is not None:
                await _maybe_await(options.on_model_end(call_no, assistant_msg))
            if options.on_message is not None:
                await _maybe_await(options.on_message(assistant_msg))

            if options.cancel_event is not None and options.cancel_event.is_set():
                cancelled = True
                break

            if not assistant_msg.has_tool_calls():
                if options.inbox is not None:
                    arrived = options.inbox()
                    if arrived:
                        history.extend(arrived)
                        for m in arrived:
                            if options.on_message is not None:
                                await _maybe_await(options.on_message(m))
                        continue
                break

            if options.on_tool_calls is not None:
                await _maybe_await(options.on_tool_calls(assistant_msg.tool_calls))

            # Invariant 2: Call limit fuse BEFORE tool_gate (never open HITL with 0 calls left)
            if call_no >= options.max_calls:
                hit_call_limit = True
                skipped = [
                    ToolResultItem(id=tc.id, name=tc.name, content=options.not_executed_text)
                    for tc in assistant_msg.tool_calls
                ]
                tool_msg = LlmMessage.tool(skipped)
                history.append(tool_msg)
                if options.on_tool_result is not None:
                    for tr in skipped:
                        await _maybe_await(options.on_tool_result(tr, True))
                if options.on_message is not None:
                    await _maybe_await(options.on_message(tool_msg))
                break

            # Optional tool gate (e.g. HITL ApprovalGate)
            if options.tool_gate is not None:
                gated_response = await _maybe_await(options.tool_gate(assistant_msg))
                if gated_response is not None:
                    # Invariant 3: attach last-call notice on penultimate call for gated responses too
                    if call_no == options.max_calls - 1 and gated_response.tool_results:
                        gated_results = list(gated_response.tool_results)
                        tail = gated_results[-1]
                        gated_results[-1] = ToolResultItem(
                            id=tail.id,
                            name=tail.name,
                            content=f"{tail.content}\n{options.last_call_notice}",
                        )
                        gated_response = LlmMessage.tool(gated_results)
                    history.append(gated_response)
                    if options.on_tool_result is not None:
                        for tr in gated_response.tool_results:
                            await _maybe_await(options.on_tool_result(tr, False))
                    if options.on_message is not None:
                        await _maybe_await(options.on_message(gated_response))
                    continue

            is_serial = any(
                tc.name in options.serial_tools or (tc.name in tool_map and tool_map[tc.name].serial)
                for tc in assistant_msg.tool_calls
            )
            results = await self._execute_tools(assistant_msg.tool_calls, tool_map, is_serial)
            if call_no == options.max_calls - 1 and results:
                results[-1] = ToolResultItem(
                    id=results[-1].id,
                    name=results[-1].name,
                    content=f"{results[-1].content}\n{options.last_call_notice}",
                )

            tool_msg = LlmMessage.tool(results)
            history.append(tool_msg)
            if options.on_tool_result is not None:
                for tr in results:
                    await _maybe_await(options.on_tool_result(tr, False))
            if options.on_message is not None:
                await _maybe_await(options.on_message(tool_msg))

            if options.stop_when is not None and options.stop_when():
                break

            if options.inbox is not None:
                arrived = options.inbox()
                if arrived:
                    history.extend(arrived)
                    for m in arrived:
                        if options.on_message is not None:
                            await _maybe_await(options.on_message(m))

        return ReactLoopResult(
            messages=history,
            final_text=final_text,
            usage=usage,
            cancelled=cancelled,
            hit_call_limit=hit_call_limit,
        )

    async def _invoke_model(
        self,
        client: LlmClientProtocol,
        history: Sequence[LlmMessage],
        options: ReactLoopOptions,
    ) -> tuple[LlmMessage, UsageSnapshot | None]:
        if not options.streaming:
            resp = await client.call(history, cancel_event=options.cancel_event)
            for ev in resp.search_events:
                if options.on_search is not None:
                    await _maybe_await(options.on_search(ev))
            return LlmMessage.assistant(resp.text, resp.tool_calls, resp.metadata), resp.usage

        text_parts: list[str] = []
        tool_calls: list[ToolCallItem] = []
        metadata: dict[str, Any] = {}
        usage: UsageSnapshot | None = None
        async for chunk in client.stream(history, cancel_event=options.cancel_event):
            if options.cancel_event is not None and options.cancel_event.is_set():
                break
            if chunk.search_event is not None and options.on_search is not None:
                await _maybe_await(options.on_search(chunk.search_event))
            if chunk.text:
                text_parts.append(chunk.text)
                if options.on_token is not None:
                    await _maybe_await(options.on_token(chunk.text))
            if chunk.tool_calls:
                tool_calls.extend(chunk.tool_calls)
            if chunk.metadata:
                metadata.update(chunk.metadata)
            if chunk.usage is not None:
                usage = chunk.usage
        return LlmMessage.assistant("".join(text_parts), tool_calls, metadata), usage

    async def _execute_tools(
        self,
        calls: Sequence[ToolCallItem],
        tool_map: Mapping[str, ToolDef],
        serial: bool,
    ) -> list[ToolResultItem]:
        async def run_one(tc: ToolCallItem) -> ToolResultItem:
            tool_def = tool_map.get(tc.name)
            if tool_def is None:
                return ToolResultItem(
                    id=tc.id,
                    name=tc.name,
                    content=dumps_json({"error": f"Unknown tool: {tc.name}"}),
                )
            try:
                raw_args = json.loads(tc.arguments) if tc.arguments else {}
                kwargs = raw_args if isinstance(raw_args, dict) else {}
                result = tool_def.handler(**kwargs)
                result = await _maybe_await(result)
                text = result if isinstance(result, str) else dumps_json(result)
                return ToolResultItem(id=tc.id, name=tc.name, content=text)
            except Exception as exc:
                return ToolResultItem(
                    id=tc.id,
                    name=tc.name,
                    content=dumps_json({"available": False, "error": str(exc)}),
                )

        if serial:
            return [await run_one(tc) for tc in calls]
        return list(await asyncio.gather(*(run_one(tc) for tc in calls)))


# ==================== SSE Channel & Streaming Helpers ====================


def format_sse_frame(event: str, data: Mapping[str, Any]) -> str:
    return f"event: {event}\ndata: {dumps_json(data)}\n\n"


class SseChannel:
    """Async queue-backed SSE channel with heartbeat support and clean disconnect semantics."""

    def __init__(self, *, heartbeat_seconds: float = 20.0, timeout_seconds: float = 600.0) -> None:
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._closed = False
        self._completed = False
        self._heartbeat_seconds = heartbeat_seconds
        self._timeout_seconds = timeout_seconds
        self._on_close_callbacks: list[Callable[[], Any]] = []

    @property
    def is_closed(self) -> bool:
        return self._closed

    def on_close(self, cb: Callable[[], Any]) -> None:
        self._on_close_callbacks.append(cb)

    def mark_closed(self) -> None:
        if self._closed:
            return
        self._closed = True
        for cb in list(self._on_close_callbacks):
            try:
                cb()
            except Exception:
                pass

    def send(self, event: str, data: Mapping[str, Any]) -> bool:
        if self._closed or self._completed:
            return False
        self._queue.put_nowait(format_sse_frame(event, data))
        return True

    def heartbeat(self) -> bool:
        if self._closed or self._completed:
            return False
        self._queue.put_nowait(": heartbeat\n\n")
        return True

    def complete(self) -> None:
        if self._completed:
            return
        self._completed = True
        self._queue.put_nowait(None)

    async def iter_frames(self) -> AsyncIterator[str]:
        deadline = time.monotonic() + self._timeout_seconds
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                wait = min(self._heartbeat_seconds, remaining)
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=wait)
                except TimeoutError:
                    yield ": heartbeat\n\n"
                    continue
                if item is None:
                    break
                yield item
        finally:
            self.mark_closed()

    def to_streaming_response(self) -> StreamingResponse:
        return StreamingResponse(
            self.iter_frames(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
