"""Shared async httpx SSE skeleton and helpers for all 4 native LLM protocols."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

from wiib_agent.llm.types import (
    ChatResponse,
    CrossHostRedirectError,
    Message,
    NonTransientLlmError,
    Role,
    SearchEvent,
    StreamChunk,
    ToolCall,
    ToolDef,
    TransientLlmError,
    UpstreamRejectedError,
    UsageSnapshot,
)

logger = logging.getLogger(__name__)

FIRST_EVENT_TIMEOUT_SEC = 60.0
STREAM_IDLE_TIMEOUT_SEC = 300.0
DEFAULT_CALL_TIMEOUT_SEC = 600.0
LIST_MODELS_TIMEOUT_SEC = 30.0

MAX_ATTEMPTS = 3
INITIAL_BACKOFF_SEC = 0.5
MAX_BACKOFF_SEC = 4.0


def strip_base_url(base_url: str, suffix: str) -> str:
    """Strip trailing slashes and optional version suffix (e.g. '/v1', '/v1beta')."""
    if not base_url or not base_url.strip():
        return base_url
    url = base_url.strip().rstrip("/")
    if suffix and url.endswith(suffix):
        url = url[: -len(suffix)].rstrip("/")
    return url


def for_openai_sdk(base_url: str) -> str:
    """Ensure baseUrl ends with '/v1' without doubling '/v1/v1'."""
    if not base_url or not base_url.strip():
        return base_url
    url = base_url.strip().rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


@dataclass(slots=True)
class CallOptions:
    """Per-call protocol options passed from LlmClient into a ProtocolAdapter."""

    model: str | None = None
    temperature: float | None = None
    tools: Sequence[ToolDef] = ()
    web_search: bool = False
    no_cache: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StreamState:
    """Mutable per-subscription state for SSE frame parsing."""

    saw_text: bool = False
    saw_tool_call: bool = False
    saw_malformed: bool = False
    saw_finish: bool = False
    unknown_types: set[str] = field(default_factory=set)

    def first_unknown(self, event_type: str) -> bool:
        if event_type in self.unknown_types:
            return False
        self.unknown_types.add(event_type)
        return True


def merge_stream_chunks(chunks: Sequence[StreamChunk]) -> ChatResponse:
    """Merge streaming frames into a single ChatResponse (preserving final opaque metadata)."""
    if not chunks:
        raise TransientLlmError("Stream yielded no frames")

    text_parts: list[str] = []
    tool_calls_by_id: dict[str, ToolCall] = {}
    search_events: list[SearchEvent] = []
    final_usage: UsageSnapshot | None = None
    final_finish: str | None = None
    final_response_id: str | None = None
    final_metadata: dict[str, Any] = {}

    for chunk in chunks:
        if chunk.text_delta:
            text_parts.append(chunk.text_delta)
        for tc in chunk.tool_calls:
            if tc.id not in tool_calls_by_id:
                tool_calls_by_id[tc.id] = tc
        if chunk.search_event is not None:
            search_events.append(chunk.search_event)
        if chunk.usage is not None:
            final_usage = chunk.usage
        if chunk.finish_reason is not None:
            final_finish = chunk.finish_reason
        if chunk.response_id is not None:
            final_response_id = chunk.response_id
        if chunk.metadata:
            final_metadata = dict(chunk.metadata)

    message = Message(
        role=Role.ASSISTANT,
        content="".join(text_parts),
        tool_calls=list(tool_calls_by_id.values()),
        metadata=final_metadata,
    )
    return ChatResponse(
        message=message,
        usage=final_usage,
        finish_reason=final_finish,
        search_events=search_events,
        response_id=final_response_id,
        metadata={SearchEvent.KEY: search_events} if search_events else {},
    )


async def iter_sse_data(response: httpx.Response, *, cancelled: Callable[[], bool] | None = None) -> AsyncIterator[str]:
    """Parse SSE lines from an httpx streaming response, yielding each event's joined data payload."""
    data_lines: list[str] = []
    async for raw_line in response.aiter_lines():
        if cancelled is not None and cancelled():
            break
        line = raw_line.rstrip("\r")
        if line == "":
            if data_lines:
                yield "\n".join(data_lines)
                data_lines.clear()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            payload = line[5:]
            if payload.startswith(" "):
                payload = payload[1:]
            data_lines.append(payload)
        # Other SSE fields (event:, id:, retry:) are safely ignored; JSON payload carries event type.
    if data_lines and not (cancelled is not None and cancelled()):
        yield "\n".join(data_lines)


def check_redirect_response(tag: str, response: httpx.Response, expected_host: str | None) -> None:
    """Reject 3xx responses instead of following redirects across untrusted hosts."""
    if 300 <= response.status_code < 400:
        location = response.headers.get("location", "")
        if location and expected_host:
            target_host = urlparse(location).hostname
            if target_host and target_host.lower() != expected_host.lower():
                raise CrossHostRedirectError(target_host)
        raise UpstreamRejectedError(
            response.status_code,
            f"{tag} API HTTP {response.status_code}: upstream redirected to {location} (not followed)",
        )


def raise_for_api_error(tag: str, status: int, body: str) -> None:
    """Classify HTTP 429/5xx as TransientLlmError, other 4xx as UpstreamRejectedError."""
    snippet = body[:500] if len(body) > 500 else body
    msg = f"{tag} API HTTP {status}: {snippet}"
    if status == 429 or status >= 500:
        raise TransientLlmError(msg)
    raise UpstreamRejectedError(status, msg)


class ProtocolAdapter(ABC):
    """Abstract native async httpx LLM wire protocol adapter."""

    protocol_name: str
    tag: str

    def __init__(
        self,
        *,
        tag: str,
        base_url: str,
        headers: dict[str, str],
        model: str,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        web_search: bool = False,
        antigravity: bool = False,
        call_timeout: float = DEFAULT_CALL_TIMEOUT_SEC,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.tag = tag
        self.base_url = base_url.rstrip("/")
        self.headers = dict(headers)
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort.strip().lower() if reasoning_effort and reasoning_effort.strip() else None
        self.web_search = web_search
        self.antigravity = antigravity
        self.call_timeout = call_timeout
        self._http_client = http_client
        self._expected_host = urlparse(self.base_url).hostname
        if self._expected_host and (
            self._expected_host.lower() == "opencode.ai" or self._expected_host.lower().endswith(".opencode.ai")
        ):
            self.headers.setdefault("User-Agent", "wiib-agent/0.1")
            self.headers.setdefault("x-opencode-session", f"wiib-{uuid.uuid4()}")

    def _make_client(self, timeout: float | None = None) -> tuple[httpx.AsyncClient, bool]:
        if self._http_client is not None:
            return self._http_client, False
        t = timeout if timeout is not None else self.call_timeout
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(t, connect=30.0),
            follow_redirects=False,
        )
        return client, True

    def effective_model(self, options: CallOptions) -> str:
        return options.model or self.model

    def effective_temperature(self, options: CallOptions) -> float | None:
        return options.temperature if options.temperature is not None else self.temperature

    def search_allowed(self, options: CallOptions) -> bool:
        """Double-gate: endpoint declares web_search AND caller explicitly authorizes it."""
        return bool(self.web_search and options.web_search)

    @abstractmethod
    def request_url(self, options: CallOptions, *, stream: bool) -> str:
        """Build full request URL for this protocol."""

    @abstractmethod
    def build_request_body(
        self,
        messages: Sequence[Message],
        options: CallOptions,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """Build JSON request payload for this protocol."""

    @abstractmethod
    def new_state(self) -> StreamState:
        """Create fresh per-subscription SSE parser state."""

    @abstractmethod
    def parse_sse_event(self, event: dict[str, Any], state: StreamState) -> list[StreamChunk]:
        """Translate a parsed JSON SSE event into zero or more StreamChunks."""

    async def stream(
        self,
        messages: Sequence[Message],
        options: CallOptions | None = None,
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Execute a single streaming SSE request; does NOT retry (LlmClient retries pre-first-chunk)."""
        opts = options or CallOptions()
        url = self.request_url(opts, stream=True)
        body = self.build_request_body(messages, opts, stream=True)
        state = self.new_state()
        req_headers = {
            **self.headers,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        client, owns_client = self._make_client()
        try:
            try:
                async with client.stream("POST", url, headers=req_headers, json=body) as resp:
                    check_redirect_response(self.tag, resp, self._expected_host)
                    if resp.status_code >= 400:
                        err_body = (await resp.aread()).decode("utf-8", errors="replace")
                        raise_for_api_error(self.tag, resp.status_code, err_body)

                    async for raw_data in iter_sse_data(resp, cancelled=cancelled):
                        if cancelled is not None and cancelled():
                            return
                        trimmed = raw_data.strip()
                        if not trimmed or trimmed == "[DONE]":
                            continue
                        try:
                            event = json.loads(trimmed)
                        except json.JSONDecodeError:
                            if not state.saw_malformed:
                                state.saw_malformed = True
                                logger.warning("[%s] Skipping non-JSON SSE data: %s", self.tag, trimmed[:200])
                            continue
                        if not isinstance(event, dict):
                            continue
                        chunks = self.parse_sse_event(event, state)
                        for chunk in chunks:
                            if chunk.finish_reason is not None:
                                state.saw_finish = True
                            yield chunk
            except httpx.TimeoutException as exc:
                raise TransientLlmError(f"{self.tag} request timed out: {exc}") from exc
            except httpx.TransportError as exc:
                raise TransientLlmError(f"{self.tag} transport error: {exc}") from exc

            if cancelled is not None and cancelled():
                return
            if not state.saw_finish:
                if state.saw_malformed and not state.saw_text and not state.saw_tool_call:
                    raise NonTransientLlmError(f"{self.tag} SSE had no parseable events (incompatible format)")
                raise TransientLlmError(f"{self.tag} SSE stream ended without finish event")
        finally:
            if owns_client:
                await client.aclose()

    async def call(
        self,
        messages: Sequence[Message],
        options: CallOptions | None = None,
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> ChatResponse:
        """Blocking call implemented over SSE stream with exponential backoff on TransientLlmError."""
        opts = options or CallOptions()
        last_exc: TransientLlmError | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                return await asyncio.wait_for(
                    self._call_once(messages, opts, cancelled=cancelled),
                    timeout=self.call_timeout,
                )
            except TimeoutError as exc:
                last_exc = TransientLlmError(f"{self.tag} call exceeded {self.call_timeout}s timeout")
                last_exc.__cause__ = exc
            except TransientLlmError as exc:
                last_exc = exc
            logger.warning(
                "[%s] %s transient failure attempt %d/%d: %s",
                self.tag,
                self.effective_model(opts),
                attempt,
                MAX_ATTEMPTS,
                last_exc,
            )
            if attempt < MAX_ATTEMPTS:
                delay = min(INITIAL_BACKOFF_SEC * (2 ** (attempt - 1)), MAX_BACKOFF_SEC)
                await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc

    async def _call_once(
        self,
        messages: Sequence[Message],
        options: CallOptions,
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> ChatResponse:
        chunks: list[StreamChunk] = []
        async for chunk in self.stream(messages, options, cancelled=cancelled):
            chunks.append(chunk)
        return merge_stream_chunks(chunks)

    @abstractmethod
    async def list_models(self) -> list[str]:
        """Fetch sorted list of available model IDs from upstream."""
