"""Core LLM message, tool, streaming, usage, error, and opaque-block types."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from wiib_common.enums import AgentLang

if TYPE_CHECKING:
    from wiib_agent.llm.prompts import PromptCatalog

logger = logging.getLogger(__name__)

# Metadata keys holding raw vendor blocks for multi-turn thinking/caching continuity.
RESPONSES_ITEMS_KEY = "wiib_responses_items"
ANTHROPIC_BLOCKS_KEY = "wiib_anthropic_blocks"
GEMINI_PARTS_KEY = "wiib_gemini_parts"
OPAQUE_METADATA_KEYS: tuple[str, ...] = (
    ANTHROPIC_BLOCKS_KEY,
    RESPONSES_ITEMS_KEY,
    GEMINI_PARTS_KEY,
)

# ContextVar holding the active tool_call id during ReactLoop tool execution.
CURRENT_TOOL_CALL_ID: ContextVar[str | None] = ContextVar("wiib_tool_call_id", default=None)


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str = "{}"
    type: str = "function"

    def parsed_arguments(self) -> dict[str, Any]:
        if not self.arguments or not self.arguments.strip():
            return {}
        data = json.loads(self.arguments)
        return data if isinstance(data, dict) else {"value": data}

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "type": self.type, "name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        args = data.get("arguments", "{}")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        return cls(
            id=str(data.get("id") or ""),
            name=str(data.get("name") or ""),
            arguments=args,
            type=str(data.get("type") or "function"),
        )


@dataclass(frozen=True, slots=True)
class ToolResult:
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "content": self.content,
            "is_error": self.is_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolResult:
        return cls(
            tool_call_id=str(data.get("tool_call_id") or data.get("id") or ""),
            name=str(data.get("name") or ""),
            content=str(data.get("content") or data.get("responseData") or ""),
            is_error=bool(data.get("is_error", False)),
        )


@dataclass(frozen=True, slots=True)
class SearchSource:
    url: str | None
    title: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"url": self.url, "title": self.title}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchSource:
        return cls(url=data.get("url"), title=data.get("title"))


@dataclass(frozen=True, slots=True)
class SearchEvent:
    """Server-side or local web search progress event shared by all protocols."""

    KEY = "wiib_search"
    SEARCHING = "searching"
    SEARCHED = "searched"
    CITED = "cited"
    FAILED = "failed"

    phase: str
    query: str | None = None
    sources: tuple[SearchSource, ...] = ()

    @classmethod
    def searching(cls, query: str | None) -> SearchEvent:
        return cls(phase=cls.SEARCHING, query=query, sources=())

    @classmethod
    def searched(cls, query: str | None, sources: Sequence[SearchSource]) -> SearchEvent:
        return cls(phase=cls.SEARCHED, query=query, sources=tuple(sources))

    @classmethod
    def cited(cls, sources: Sequence[SearchSource]) -> SearchEvent:
        return cls(phase=cls.CITED, query=None, sources=tuple(sources))

    @classmethod
    def failed(cls, query: str | None) -> SearchEvent:
        return cls(phase=cls.FAILED, query=query, sources=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "query": self.query,
            "sources": [s.to_dict() for s in self.sources],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> SearchEvent:
        data = json.loads(raw)
        sources = [SearchSource.from_dict(s) for s in data.get("sources") or []]
        return cls(phase=data.get("phase", cls.SEARCHED), query=data.get("query"), sources=tuple(sources))


@dataclass(slots=True)
class UsageSnapshot:
    """Token usage summary across one or multiple LLM calls.

    None means upstream did not report positive usage (distinct from 0).
    """

    model_calls: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    last_prompt_tokens: int | None = None
    cache_write_tokens: int | None = None

    @staticmethod
    def _plus(acc: int | None, add: int | None) -> int | None:
        if add is None or add <= 0:
            return acc
        return add if acc is None else acc + add

    def add(self, other: UsageSnapshot | None) -> UsageSnapshot:
        if other is None:
            return UsageSnapshot(
                model_calls=self.model_calls + 1,
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                total_tokens=self.total_tokens,
                cached_tokens=self.cached_tokens,
                last_prompt_tokens=self.last_prompt_tokens,
                cache_write_tokens=self.cache_write_tokens,
            )
        last_pt = other.last_prompt_tokens
        if last_pt is None and other.prompt_tokens is not None and other.prompt_tokens > 0:
            last_pt = other.prompt_tokens
        return UsageSnapshot(
            model_calls=self.model_calls + max(other.model_calls, 1),
            prompt_tokens=self._plus(self.prompt_tokens, other.prompt_tokens),
            completion_tokens=self._plus(self.completion_tokens, other.completion_tokens),
            total_tokens=self._plus(self.total_tokens, other.total_tokens),
            cached_tokens=self._plus(self.cached_tokens, other.cached_tokens),
            last_prompt_tokens=last_pt if last_pt is not None else self.last_prompt_tokens,
            cache_write_tokens=self._plus(self.cache_write_tokens, other.cache_write_tokens),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "modelCalls": self.model_calls,
            "promptTokens": self.prompt_tokens,
            "completionTokens": self.completion_tokens,
            "totalTokens": self.total_tokens,
            "cachedTokens": self.cached_tokens,
            "lastPromptTokens": self.last_prompt_tokens,
        }


class UsageTracker:
    """Mutable per-turn token ledger mirroring UsageTrackingChatModel."""

    def __init__(self) -> None:
        self._snapshot = UsageSnapshot()
        self._abandoned = False

    def record(self, usage: UsageSnapshot | None) -> None:
        self._snapshot = self._snapshot.add(usage)

    def snapshot(self) -> UsageSnapshot:
        return UsageSnapshot(
            model_calls=self._snapshot.model_calls,
            prompt_tokens=self._snapshot.prompt_tokens,
            completion_tokens=self._snapshot.completion_tokens,
            total_tokens=self._snapshot.total_tokens,
            cached_tokens=self._snapshot.cached_tokens,
            last_prompt_tokens=self._snapshot.last_prompt_tokens,
            cache_write_tokens=self._snapshot.cache_write_tokens,
        )

    def reset(self) -> None:
        self._snapshot = UsageSnapshot()
        self._abandoned = False

    def mark_abandoned(self) -> None:
        self._abandoned = True

    @property
    def untrusted(self) -> bool:
        return self._abandoned


@dataclass(slots=True)
class Message:
    """Conversation message supporting system/user/assistant/tool roles and opaque vendor blocks."""

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_results: list[ToolResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def system(cls, content: str, metadata: dict[str, Any] | None = None) -> Message:
        return cls(role=Role.SYSTEM, content=content, metadata=dict(metadata or {}))

    @classmethod
    def user(cls, content: str, metadata: dict[str, Any] | None = None) -> Message:
        return cls(role=Role.USER, content=content, metadata=dict(metadata or {}))

    @classmethod
    def assistant(
        cls,
        content: str = "",
        tool_calls: Sequence[ToolCall] = (),
        metadata: dict[str, Any] | None = None,
    ) -> Message:
        return cls(
            role=Role.ASSISTANT,
            content=content,
            tool_calls=list(tool_calls),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def tool(
        cls,
        results: Sequence[ToolResult] | None = None,
        *,
        tool_call_id: str | None = None,
        name: str | None = None,
        content: str = "",
    ) -> Message:
        if results is not None:
            res_list = list(results)
            first = res_list[0] if res_list else None
            return cls(
                role=Role.TOOL,
                content=first.content if first and len(res_list) == 1 else "",
                tool_call_id=first.tool_call_id if first and len(res_list) == 1 else None,
                tool_name=first.name if first and len(res_list) == 1 else None,
                tool_results=res_list,
            )
        tr = ToolResult(tool_call_id=tool_call_id or "", name=name or "", content=content)
        return cls(
            role=Role.TOOL,
            content=content,
            tool_call_id=tool_call_id,
            tool_name=name,
            tool_results=[tr],
        )

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def iter_tool_results(self) -> list[ToolResult]:
        if self.tool_results:
            return list(self.tool_results)
        if self.role == Role.TOOL and self.tool_call_id is not None:
            return [ToolResult(tool_call_id=self.tool_call_id, name=self.tool_name or "", content=self.content)]
        return []

    def without_opaque(self) -> Message:
        """Return a copy with vendor-specific opaque metadata stripped."""
        if not any(k in self.metadata for k in OPAQUE_METADATA_KEYS):
            return self
        cleaned = {k: v for k, v in self.metadata.items() if k not in OPAQUE_METADATA_KEYS}
        return Message(
            role=self.role,
            content=self.content,
            tool_calls=list(self.tool_calls),
            tool_call_id=self.tool_call_id,
            tool_name=self.tool_name,
            tool_results=list(self.tool_results),
            metadata=cleaned,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            out["tool_call_id"] = self.tool_call_id
        if self.tool_name is not None:
            out["tool_name"] = self.tool_name
        if self.tool_results:
            out["tool_results"] = [tr.to_dict() for tr in self.tool_results]
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        role = Role(str(data["role"]).lower())
        return cls(
            role=role,
            content=str(data.get("content") or ""),
            tool_calls=[ToolCall.from_dict(tc) for tc in data.get("tool_calls") or []],
            tool_call_id=data.get("tool_call_id"),
            tool_name=data.get("tool_name"),
            tool_results=[ToolResult.from_dict(tr) for tr in data.get("tool_results") or []],
            metadata=dict(data.get("metadata") or {}),
        )


def strip_opaque_blocks(messages: Sequence[Message]) -> list[Message]:
    """Strip vendor-specific opaque blocks (thinking signatures, encrypted reasoning, raw parts)."""
    return [m.without_opaque() for m in messages]


@dataclass(slots=True)
class ToolContext:
    """Execution context passed to tools that opt into session/call metadata."""

    session_id: str | None = None
    tool_call_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


ToolHandler = Callable[..., Awaitable[str]]


@dataclass(frozen=True, slots=True)
class ToolDef:
    """Definition of an LLM-callable tool with JSON schema and async handler."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler
    serial: bool = False
    needs_context: bool = False

    def with_description(self, description: str) -> ToolDef:
        return ToolDef(
            name=self.name,
            description=description,
            input_schema=self.input_schema,
            handler=self.handler,
            serial=self.serial,
            needs_context=self.needs_context,
        )

    def with_handler(self, handler: ToolHandler) -> ToolDef:
        return ToolDef(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
            handler=handler,
            serial=self.serial,
            needs_context=self.needs_context,
        )


@dataclass(slots=True)
class StreamChunk:
    """Single streaming frame yielded by a protocol adapter."""

    text_delta: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    search_event: SearchEvent | None = None
    usage: UsageSnapshot | None = None
    finish_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    response_id: str | None = None


@dataclass(slots=True)
class ChatResponse:
    """Aggregated response from a single model call."""

    message: Message
    usage: UsageSnapshot | None = None
    finish_reason: str | None = None
    search_events: list[SearchEvent] = field(default_factory=list)
    response_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ContextUsage:
    """Context window occupancy estimate/measurement for workbench compaction."""

    tokens: int
    window: int
    estimated: bool

    def to_dict(self) -> dict[str, Any]:
        return {"tokens": self.tokens, "window": self.window, "estimated": self.estimated}

    @staticmethod
    def measured(usage: UsageSnapshot | None) -> int | None:
        if usage is None:
            return None
        pt = usage.last_prompt_tokens if usage.last_prompt_tokens is not None else usage.prompt_tokens
        if pt is None or pt <= 0:
            return None
        ct = usage.completion_tokens or 0
        return pt + max(ct, 0)

    @staticmethod
    def estimate_text(text: str | None) -> int:
        if not text:
            return 0
        cjk = sum(1 for ch in text if ord(ch) >= 0x2E80)
        return cjk + (len(text) - cjk) // 4

    @classmethod
    def estimate_messages(cls, messages: Iterable[Message]) -> int:
        total = 0
        for msg in messages:
            if msg.role == Role.ASSISTANT:
                raw = next((msg.metadata[k] for k in OPAQUE_METADATA_KEYS if isinstance(msg.metadata.get(k), str)), None)
                if raw is not None:
                    total += cls.estimate_text(raw)
                    continue
                total += cls.estimate_text(msg.content)
                for tc in msg.tool_calls:
                    total += cls.estimate_text(tc.arguments)
            elif msg.role == Role.TOOL:
                for tr in msg.iter_tool_results():
                    total += cls.estimate_text(tr.content)
            else:
                total += cls.estimate_text(msg.content)
        return total


# ==================== LLM Exception Hierarchy ====================


class LlmError(RuntimeError):
    """Base exception for LLM wire/protocol failures."""


class TransientLlmError(LlmError):
    """Retryable transient failure (HTTP 429/5xx, timeout, stream cutoff, overload)."""


class NonTransientLlmError(LlmError):
    """Non-retryable failure (4xx configuration/auth error, abnormal stop, malformed stream)."""


class UpstreamRejectedError(NonTransientLlmError):
    """HTTP 3xx/4xx (except 429) rejection carrying exact upstream HTTP status code."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class CrossHostRedirectError(NonTransientLlmError):
    """Upstream attempted to redirect to a different host."""

    def __init__(self, landed_host: str) -> None:
        super().__init__(f"Upstream redirected to different host: {landed_host}")
        self.landed_host = landed_host


class LlmErrorMessages:
    """Classifies upstream exceptions into safe, localized user-facing messages (never leaking keys)."""

    MAX_CAUSE_DEPTH = 5
    SEARCH_TERMS = ("web_search", "web search", "google_search", "grounding", "search tool")
    SEARCH_REJECTIONS = (
        "not supported",
        "unsupported",
        "not enabled",
        "not allowed",
        "not available",
        "does not support",
        "unknown tool",
        "invalid tool",
        "supported only when",
    )

    @classmethod
    def _iter_chain(cls, exc: BaseException | None) -> list[BaseException]:
        chain: list[BaseException] = []
        cur = exc
        seen: set[int] = set()
        while cur is not None and len(chain) < cls.MAX_CAUSE_DEPTH and id(cur) not in seen:
            seen.add(id(cur))
            chain.append(cur)
            cur = cur.__cause__ or cur.__context__
        return chain

    @classmethod
    def unauthorized(cls, exc: BaseException | None) -> bool:
        for item in cls._iter_chain(exc):
            if isinstance(item, UpstreamRejectedError) and item.status in (401, 403):
                return True
        return False

    @classmethod
    def redirected(cls, exc: BaseException | None) -> bool:
        for item in cls._iter_chain(exc):
            if isinstance(item, CrossHostRedirectError):
                return True
            if isinstance(item, UpstreamRejectedError) and 300 <= item.status < 400:
                return True
        return False

    @classmethod
    def transient_failure(cls, exc: BaseException | None) -> bool:
        return any(isinstance(item, TransientLlmError) for item in cls._iter_chain(exc))

    @classmethod
    def classify(cls, exc: BaseException | None, prompts: PromptCatalog, lang: AgentLang) -> str:
        if exc is None:
            return prompts.get(lang, "llm.error.fallback")
        chain = cls._iter_chain(exc)
        lower = " ".join(str(item) or type(item).__name__ for item in chain).lower()
        if cls.unauthorized(exc):
            return prompts.get(lang, "llm.error.unauthorized")
        if cls.redirected(exc):
            return prompts.get(lang, "llm.error.redirected")
        if "429" in lower or "quota" in lower or "rate limit" in lower:
            return prompts.get(lang, "llm.error.quota")
        if any(t in lower for t in cls.SEARCH_TERMS) and any(r in lower for r in cls.SEARCH_REJECTIONS):
            return prompts.get(lang, "llm.error.searchUnsupported")
        if "404" in lower and "model" in lower:
            return prompts.get(lang, "llm.error.modelNotFound")
        if any(
            k in lower
            for k in (
                "timeout",
                "timed out",
                "connection refused",
                "connecterror",
                "nodename nor servname",
                "name or service not known",
                "unknownhost",
            )
        ):
            return prompts.get(lang, "llm.error.unreachable")
        if cls.transient_failure(exc):
            return prompts.get(lang, "llm.error.transient")
        root = chain[-1]
        logger.warning("[ErrorClassify] Unclassified error type: %s", type(root).__name__)
        return prompts.get(lang, "llm.error.unknown", {"type": type(root).__name__})
