"""LlmClient, fingerprint/opaque-block stripping, ByokModelBuilder, and WebSearchExecutor."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass

import httpx

from wiib_agent.llm.protocols import (
    AnthropicProtocol,
    CallOptions,
    GeminiProtocol,
    OpenAiProtocol,
    ProtocolAdapter,
    ResponsesProtocol,
)
from wiib_agent.llm.types import (
    ChatResponse,
    ContextUsage,
    Message,
    SearchEvent,
    SearchSource,
    StreamChunk,
    ToolDef,
    TransientLlmError,
    UsageSnapshot,
    UsageTracker,
    strip_opaque_blocks,
)
from wiib_common.enums import ApiProtocol

logger = logging.getLogger(__name__)


class LlmClient:
    """Single-call LLM facade wrapping a ProtocolAdapter, system prompt, tools, fingerprint, and usage ledger."""

    def __init__(
        self,
        adapter: ProtocolAdapter,
        *,
        system_prompt: str,
        tools: Sequence[ToolDef] = (),
        web_search: bool = False,
        no_cache: bool = False,
        origin: str = "",
        max_attempts: int = 3,
        initial_delay_ms: int = 500,
        max_delay_ms: int = 4000,
        usage_tracker: UsageTracker | None = None,
    ) -> None:
        if not system_prompt or not system_prompt.strip():
            raise ValueError("system_prompt must not be blank")
        self.adapter = adapter
        self.system_prompt = system_prompt
        self.tools: tuple[ToolDef, ...] = tuple(sorted(tools, key=lambda t: t.name))
        self.web_search = web_search
        self.no_cache = no_cache
        self.origin = origin
        self.max_attempts = max(1, max_attempts)
        self.initial_delay_ms = initial_delay_ms
        self.max_delay_ms = max_delay_ms
        self.usage = usage_tracker or UsageTracker()
        self._fingerprint = self._compute_fingerprint()

    @property
    def fingerprint(self) -> str:
        """SHA-256 fingerprint of system prompt + sorted tool schemas + provider/search options + origin."""
        return self._fingerprint

    def _prefix_text(self) -> str:
        parts = [self.system_prompt]
        for tool in self.tools:
            schema_json = json.dumps(tool.input_schema, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            parts.append(tool.name)
            parts.append(tool.description)
            parts.append(schema_json)
        return "\0".join(parts)

    def _compute_fingerprint(self) -> str:
        provider_sig = "|".join(
            [
                self.adapter.protocol_name,
                self.adapter.model,
                str(self.adapter.reasoning_effort or ""),
                str(self.adapter.temperature if self.adapter.temperature is not None else ""),
                str(self.adapter.web_search),
                str(self.adapter.antigravity),
                str(self.web_search),
                str(self.no_cache),
                self.origin,
            ]
        )
        raw = f"{self._prefix_text()}\0{provider_sig}".encode()
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def strip_opaque_blocks(messages: Sequence[Message]) -> list[Message]:
        """Strip vendor-specific opaque metadata blocks when switching model/prompt/tools."""
        return strip_opaque_blocks(messages)

    def prepare_messages(
        self,
        messages: Sequence[Message],
        *,
        previous_fingerprint: str | None = None,
    ) -> list[Message]:
        """Strip opaque vendor blocks if previous_fingerprint differs from this client's fingerprint."""
        if previous_fingerprint is not None and previous_fingerprint != self._fingerprint:
            return strip_opaque_blocks(messages)
        return list(messages)

    def estimate_tokens(self, messages: Sequence[Message]) -> int:
        return ContextUsage.estimate_text(self._prefix_text()) + ContextUsage.estimate_messages(messages)

    def _call_options(self) -> CallOptions:
        return CallOptions(
            model=self.adapter.model,
            temperature=self.adapter.temperature,
            tools=self.tools,
            web_search=self.web_search,
            no_cache=self.no_cache,
        )

    def _with_system(self, messages: Sequence[Message]) -> list[Message]:
        return [Message.system(self.system_prompt), *messages]

    async def call(
        self,
        messages: Sequence[Message],
        *,
        cancelled: Callable[[], bool] | None = None,
        previous_fingerprint: str | None = None,
    ) -> ChatResponse:
        """Execute a single blocking model call and record token usage."""
        prepared = self.prepare_messages(messages, previous_fingerprint=previous_fingerprint)
        resp = await self.adapter.call(self._with_system(prepared), self._call_options(), cancelled=cancelled)
        self.usage.record(resp.usage)
        return resp

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        cancelled: Callable[[], bool] | None = None,
        previous_fingerprint: str | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Execute a single streaming call with pre-first-chunk retry on TransientLlmError."""
        prepared = self.prepare_messages(messages, previous_fingerprint=previous_fingerprint)
        full_messages = self._with_system(prepared)
        options = self._call_options()

        attempt = 0
        while True:
            attempt += 1
            emitted = False
            last_usage: UsageSnapshot | None = None
            recorded = False
            try:
                async for chunk in self.adapter.stream(full_messages, options, cancelled=cancelled):
                    emitted = True
                    if chunk.usage is not None:
                        last_usage = chunk.usage
                    yield chunk
                if not recorded:
                    recorded = True
                    self.usage.record(last_usage)
                return
            except TransientLlmError as exc:
                if not emitted and attempt < self.max_attempts and not (cancelled is not None and cancelled()):
                    delay = min(self.initial_delay_ms * (2 ** (attempt - 1)), self.max_delay_ms) / 1000.0
                    logger.warning(
                        "Streaming LLM call failed before first frame, retry %d/%d in %.2fs: %s",
                        attempt + 1,
                        self.max_attempts,
                        delay,
                        exc,
                    )
                    await asyncio.sleep(delay)
                    continue
                if emitted and not recorded:
                    recorded = True
                    self.usage.record(last_usage)
                raise
            except BaseException:
                if emitted and not recorded:
                    recorded = True
                    self.usage.record(last_usage)
                raise


class ByokModelBuilder:
    """Factory building protocol-specific adapters and listing models for BYOK & platform runtimes."""

    CALL_TIMEOUT_SEC = 600.0

    def __init__(self, *, http_client: httpx.AsyncClient | None = None, call_timeout: float = CALL_TIMEOUT_SEC) -> None:
        self._http_client = http_client
        self._call_timeout = call_timeout

    def build(
        self,
        *,
        protocol: str | None,
        base_url: str,
        api_key: str,
        model: str,
        reasoning_effort: str | None = None,
        web_search: bool = False,
        antigravity: bool = False,
        temperature: float | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> ProtocolAdapter:
        norm = ApiProtocol.normalize(protocol)
        effort = reasoning_effort.strip().lower() if reasoning_effort and reasoning_effort.strip() else None
        client = http_client or self._http_client
        if norm == ApiProtocol.RESPONSES.value:
            return ResponsesProtocol(
                api_key=api_key,
                base_url=base_url,
                model=model,
                temperature=temperature,
                reasoning_effort=effort,
                web_search=web_search,
                call_timeout=self._call_timeout,
                http_client=client,
            )
        if norm == ApiProtocol.ANTHROPIC.value:
            return AnthropicProtocol(
                api_key=api_key,
                base_url=base_url,
                model=model,
                temperature=temperature,
                reasoning_effort=effort,
                web_search=web_search,
                call_timeout=self._call_timeout,
                http_client=client,
            )
        if norm == ApiProtocol.GEMINI.value:
            return GeminiProtocol(
                api_key=api_key,
                base_url=base_url,
                model=model,
                temperature=temperature,
                reasoning_effort=effort,
                web_search=web_search,
                antigravity=bool(antigravity and web_search),
                call_timeout=self._call_timeout,
                http_client=client,
            )
        return OpenAiProtocol(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            reasoning_effort=effort,
            call_timeout=self._call_timeout,
            http_client=client,
        )

    async def list_models(
        self,
        *,
        protocol: str | None,
        base_url: str,
        api_key: str,
        http_client: httpx.AsyncClient | None = None,
    ) -> list[str]:
        adapter = self.build(
            protocol=protocol,
            base_url=base_url,
            api_key=api_key,
            model="list-models",
            http_client=http_client,
        )
        return await adapter.list_models()


@dataclass(frozen=True, slots=True)
class WebSearchResult:
    """Result of a dedicated search-only LLM call (used by WebSearchTool and endpoint search probes)."""

    searched: bool
    answer: str
    sources: list[SearchSource]


class WebSearchExecutor:
    """Executes a standalone search-only request using the same ProtocolAdapter (Antigravity Gemini / Trader)."""

    DEFAULT_INSTRUCTION = (
        "Search the web for the request below and report what the search results say: "
        "the relevant facts with their dates, figures and who reported them. "
        "Report only what the results contain; do not add analysis, opinions or advice of your own."
    )

    def __init__(self, adapter: ProtocolAdapter, instruction: str | None = None) -> None:
        self._client = LlmClient(
            adapter,
            system_prompt=instruction or self.DEFAULT_INSTRUCTION,
            tools=(),
            web_search=True,
        )

    async def search(self, query: str) -> WebSearchResult:
        resp = await self._client.call([Message.user(query)])
        events: list[SearchEvent] = list(resp.search_events)
        deduped: dict[str, SearchSource] = {}
        for ev in events:
            for src in ev.sources:
                key = src.url or f"__untitled_{len(deduped)}"
                if key not in deduped:
                    deduped[key] = src
        return WebSearchResult(
            searched=bool(events),
            answer=resp.message.content,
            sources=list(deduped.values()),
        )

    @staticmethod
    def sources_of(response_data: str) -> list[SearchSource] | None:
        """Extract sources from a `web_search` tool JSON payload (reading only first line before limiter notice)."""
        first_line = response_data.split("\n", 1)[0]
        try:
            obj = json.loads(first_line)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict) or not isinstance(obj.get("sources"), list):
            return None
        return [SearchSource.from_dict(s) for s in obj["sources"] if isinstance(s, dict)]
