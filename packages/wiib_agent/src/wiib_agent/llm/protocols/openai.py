"""OpenAI Chat Completions (/v1/chat/completions) native async httpx wire adapter."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from wiib_agent.llm.protocols.base import (
    DEFAULT_CALL_TIMEOUT_SEC,
    INITIAL_BACKOFF_SEC,
    LIST_MODELS_TIMEOUT_SEC,
    MAX_ATTEMPTS,
    MAX_BACKOFF_SEC,
    CallOptions,
    ProtocolAdapter,
    StreamState,
    check_redirect_response,
    iter_sse_data,
    raise_for_api_error,
    strip_base_url,
)
from wiib_agent.llm.types import (
    ChatResponse,
    Message,
    NonTransientLlmError,
    Role,
    StreamChunk,
    ToolCall,
    TransientLlmError,
    UsageSnapshot,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _ToolCallAccumulator:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)


@dataclass(slots=True)
class OpenAiStreamState(StreamState):
    response_id: str | None = None
    finish_reason: str | None = None
    usage: UsageSnapshot | None = None
    pending_tool_calls: dict[int, _ToolCallAccumulator] = field(default_factory=dict)
    emitted_tool_calls: bool = False


class OpenAiProtocol(ProtocolAdapter):
    """OpenAI Chat Completions protocol ({baseUrl}/v1/chat/completions)."""

    protocol_name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        call_timeout: float = DEFAULT_CALL_TIMEOUT_SEC,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            tag="OpenAI",
            base_url=strip_base_url(base_url, "/v1"),
            headers={"Authorization": f"Bearer {api_key}"},
            model=model,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            web_search=False,
            antigravity=False,
            call_timeout=call_timeout,
            http_client=http_client,
        )

    def request_url(self, options: CallOptions, *, stream: bool) -> str:
        return f"{self.base_url}/v1/chat/completions"

    def build_request_body(
        self,
        messages: Sequence[Message],
        options: CallOptions,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.effective_model(options),
            "messages": self._encode_messages(messages),
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        temp = self.effective_temperature(options)
        if temp is not None:
            body["temperature"] = temp
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if options.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in options.tools
            ]
        return body

    @staticmethod
    def _encode_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
        encoded: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == Role.SYSTEM:
                encoded.append({"role": "system", "content": msg.content})
            elif msg.role == Role.USER:
                encoded.append({"role": "user", "content": msg.content})
            elif msg.role == Role.ASSISTANT:
                item: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
                if msg.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in msg.tool_calls
                    ]
                elif item["content"] is None:
                    item["content"] = ""
                encoded.append(item)
            elif msg.role == Role.TOOL:
                for tr in msg.iter_tool_results():
                    encoded.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr.tool_call_id,
                            "content": tr.content,
                        }
                    )
        return encoded

    def new_state(self) -> OpenAiStreamState:
        return OpenAiStreamState()

    @staticmethod
    def _parse_usage(usage_obj: dict[str, Any] | None) -> UsageSnapshot | None:
        if not isinstance(usage_obj, dict):
            return None
        prompt = usage_obj.get("prompt_tokens")
        completion = usage_obj.get("completion_tokens")
        total = usage_obj.get("total_tokens")
        details = usage_obj.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        p_int = int(prompt) if isinstance(prompt, (int, float)) and int(prompt) > 0 else None
        c_int = int(completion) if isinstance(completion, (int, float)) and int(completion) > 0 else None
        t_int = int(total) if isinstance(total, (int, float)) and int(total) > 0 else None
        cached_int = int(cached) if isinstance(cached, (int, float)) and int(cached) > 0 else None
        if p_int is None and c_int is None and t_int is None and cached_int is None:
            return None
        return UsageSnapshot(
            model_calls=1,
            prompt_tokens=p_int,
            completion_tokens=c_int,
            total_tokens=t_int,
            cached_tokens=cached_int,
            last_prompt_tokens=p_int,
        )

    def parse_sse_event(self, event: dict[str, Any], state: StreamState) -> list[StreamChunk]:
        assert isinstance(state, OpenAiStreamState)
        if "error" in event and event["error"] is not None:
            err = event["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise NonTransientLlmError(f"OpenAI stream error: {msg}")

        if isinstance(event.get("id"), str):
            state.response_id = event["id"]

        usage = self._parse_usage(event.get("usage"))
        if usage is not None:
            state.usage = usage

        frames: list[StreamChunk] = []
        choices = event.get("choices") or []
        if choices:
            choice = choices[0]
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if isinstance(text, str) and text:
                state.saw_text = True
                frames.append(StreamChunk(text_delta=text, response_id=state.response_id))

            for tc_delta in delta.get("tool_calls") or []:
                idx = int(tc_delta.get("index", 0))
                acc = state.pending_tool_calls.setdefault(idx, _ToolCallAccumulator())
                if tc_delta.get("id"):
                    acc.id = str(tc_delta["id"])
                fn = tc_delta.get("function") or {}
                if fn.get("name"):
                    acc.name = str(fn["name"])
                if fn.get("arguments"):
                    acc.arguments.append(str(fn["arguments"]))

            finish = choice.get("finish_reason")
            if finish:
                state.finish_reason = str(finish)
                if state.pending_tool_calls and not state.emitted_tool_calls:
                    state.emitted_tool_calls = True
                    state.saw_tool_call = True
                    built = [
                        ToolCall(
                            id=acc.id or f"call_{idx}",
                            name=acc.name,
                            arguments="".join(acc.arguments) or "{}",
                        )
                        for idx, acc in sorted(state.pending_tool_calls.items())
                    ]
                    frames.append(StreamChunk(tool_calls=built, response_id=state.response_id))
                if usage is not None:
                    normalized_finish = "TOOL_CALLS" if state.saw_tool_call else "STOP"
                    frames.append(
                        StreamChunk(
                            finish_reason=normalized_finish,
                            usage=state.usage,
                            response_id=state.response_id,
                        )
                    )
        elif usage is not None and state.finish_reason is not None:
            # Trailing usage-only chunk sent right before [DONE] when include_usage=true.
            normalized_finish = "TOOL_CALLS" if state.saw_tool_call else "STOP"
            frames.append(
                StreamChunk(
                    finish_reason=normalized_finish,
                    usage=state.usage,
                    response_id=state.response_id,
                )
            )
        return frames

    async def stream(
        self,
        messages: Sequence[Message],
        options: CallOptions | None = None,
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Override stream so a finish_reason without trailing usage chunk still yields a final frame."""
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
                        if not trimmed:
                            continue
                        if trimmed == "[DONE]":
                            break
                        try:
                            event = json.loads(trimmed)
                        except json.JSONDecodeError:
                            if not state.saw_malformed:
                                state.saw_malformed = True
                            continue
                        if not isinstance(event, dict):
                            continue
                        for chunk in self.parse_sse_event(event, state):
                            if chunk.finish_reason is not None:
                                state.saw_finish = True
                            yield chunk
            except httpx.TimeoutException as exc:
                raise TransientLlmError(f"{self.tag} request timed out: {exc}") from exc
            except httpx.TransportError as exc:
                raise TransientLlmError(f"{self.tag} transport error: {exc}") from exc

            if cancelled is not None and cancelled():
                return
            if not state.saw_finish and state.finish_reason is not None:
                if state.pending_tool_calls and not state.emitted_tool_calls:
                    state.saw_tool_call = True
                    built = [
                        ToolCall(
                            id=acc.id or f"call_{idx}",
                            name=acc.name,
                            arguments="".join(acc.arguments) or "{}",
                        )
                        for idx, acc in sorted(state.pending_tool_calls.items())
                    ]
                    yield StreamChunk(tool_calls=built, response_id=state.response_id)
                state.saw_finish = True
                yield StreamChunk(
                    finish_reason="TOOL_CALLS" if state.saw_tool_call else "STOP",
                    usage=state.usage,
                    response_id=state.response_id,
                )
            if not state.saw_finish:
                if state.saw_malformed and not state.saw_text and not state.saw_tool_call:
                    raise NonTransientLlmError(f"{self.tag} SSE had no parseable events")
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
        """Blocking non-streaming POST /v1/chat/completions with exponential backoff retry."""
        opts = options or CallOptions()
        url = self.request_url(opts, stream=False)
        body = self.build_request_body(messages, opts, stream=False)
        req_headers = {**self.headers, "Content-Type": "application/json", "Accept": "application/json"}

        last_exc: TransientLlmError | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            client, owns_client = self._make_client()
            try:
                resp = await asyncio.wait_for(
                    client.post(url, headers=req_headers, json=body),
                    timeout=self.call_timeout,
                )
                check_redirect_response(self.tag, resp, self._expected_host)
                if resp.status_code >= 400:
                    raise_for_api_error(self.tag, resp.status_code, resp.text)
                payload = resp.json()
                return self._parse_blocking_response(payload)
            except TimeoutError as exc:
                last_exc = TransientLlmError(f"{self.tag} call exceeded {self.call_timeout}s timeout")
                last_exc.__cause__ = exc
            except httpx.TimeoutException as exc:
                last_exc = TransientLlmError(f"{self.tag} timeout: {exc}")
                last_exc.__cause__ = exc
            except httpx.TransportError as exc:
                last_exc = TransientLlmError(f"{self.tag} transport error: {exc}")
                last_exc.__cause__ = exc
            except TransientLlmError as exc:
                last_exc = exc
            finally:
                if owns_client:
                    await client.aclose()
            if attempt < MAX_ATTEMPTS:
                await asyncio.sleep(min(INITIAL_BACKOFF_SEC * (2 ** (attempt - 1)), MAX_BACKOFF_SEC))
        assert last_exc is not None
        raise last_exc

    def _parse_blocking_response(self, payload: dict[str, Any]) -> ChatResponse:
        choices = payload.get("choices") or []
        if not choices:
            raise NonTransientLlmError("OpenAI response contained no choices")
        choice = choices[0]
        msg_obj = choice.get("message") or {}
        content = msg_obj.get("content") or ""
        tool_calls: list[ToolCall] = []
        for tc in msg_obj.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
            tool_calls.append(
                ToolCall(
                    id=str(tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments=args,
                    type=str(tc.get("type") or "function"),
                )
            )
        usage = self._parse_usage(payload.get("usage"))
        finish = "TOOL_CALLS" if tool_calls else ("STOP" if choice.get("finish_reason") else None)
        return ChatResponse(
            message=Message.assistant(content=content, tool_calls=tool_calls),
            usage=usage,
            finish_reason=finish,
            response_id=payload.get("id"),
        )

    async def list_models(self) -> list[str]:
        url = f"{self.base_url}/v1/models"
        client, owns_client = self._make_client(timeout=LIST_MODELS_TIMEOUT_SEC)
        try:
            resp = await client.get(url, headers=self.headers)
            check_redirect_response(self.tag, resp, self._expected_host)
            if resp.status_code >= 400:
                raise_for_api_error(self.tag, resp.status_code, resp.text)
            data = resp.json().get("data") or []
            return sorted(str(item["id"]) for item in data if isinstance(item, dict) and item.get("id"))
        finally:
            if owns_client:
                await client.aclose()
