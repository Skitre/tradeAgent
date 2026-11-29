"""Anthropic Messages API (/v1/messages) native async httpx wire adapter."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from wiib_agent.llm.protocols.base import (
    DEFAULT_CALL_TIMEOUT_SEC,
    LIST_MODELS_TIMEOUT_SEC,
    CallOptions,
    ProtocolAdapter,
    StreamState,
    check_redirect_response,
    raise_for_api_error,
    strip_base_url,
)
from wiib_agent.llm.types import (
    ANTHROPIC_BLOCKS_KEY,
    Message,
    NonTransientLlmError,
    Role,
    SearchEvent,
    SearchSource,
    StreamChunk,
    ToolCall,
    TransientLlmError,
    UpstreamRejectedError,
    UsageSnapshot,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AnthropicStreamState(StreamState):
    blocks: dict[int, dict[str, Any]] = field(default_factory=dict)
    partial_json: dict[int, list[str]] = field(default_factory=dict)
    queries: dict[str, str | None] = field(default_factory=dict)
    message_id: str | None = None
    start_usage: dict[str, Any] | None = None


class AnthropicProtocol(ProtocolAdapter):
    """Anthropic Messages API protocol ({baseUrl}/v1/messages)."""

    protocol_name = "anthropic"
    BLOCKS_KEY = ANTHROPIC_BLOCKS_KEY
    ANTHROPIC_VERSION = "2023-06-01"
    MAX_TOKENS = 64_000
    SEARCH_TOOL_TYPE = "web_search_20250305"
    SEARCH_TOOL_NAME = "web_search"
    SEARCH_MAX_USES = 5

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        web_search: bool = False,
        call_timeout: float = DEFAULT_CALL_TIMEOUT_SEC,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            tag="Anthropic",
            base_url=strip_base_url(base_url, "/v1"),
            headers={"x-api-key": api_key, "anthropic-version": self.ANTHROPIC_VERSION},
            model=model,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            web_search=web_search,
            antigravity=False,
            call_timeout=call_timeout,
            http_client=http_client,
        )

    def request_url(self, options: CallOptions, *, stream: bool) -> str:
        return f"{self.base_url}/v1/messages"

    def new_state(self) -> AnthropicStreamState:
        return AnthropicStreamState()

    def build_request_body(
        self,
        messages: Sequence[Message],
        options: CallOptions,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.effective_model(options),
            "max_tokens": self.MAX_TOKENS,
            "stream": True,
        }
        temp = self.effective_temperature(options)
        if temp is not None:
            body["temperature"] = temp
        if self.reasoning_effort is not None:
            body["thinking"] = {"type": "adaptive"}
            body["output_config"] = {
                "effort": "medium" if self.reasoning_effort == "none" else self.reasoning_effort
            }

        tools_arr: list[dict[str, Any]] = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in options.tools
        ]
        if self.search_allowed(options):
            tools_arr.append(
                {
                    "type": self.SEARCH_TOOL_TYPE,
                    "name": self.SEARCH_TOOL_NAME,
                    "max_uses": self.SEARCH_MAX_USES,
                }
            )
        if tools_arr:
            body["tools"] = tools_arr

        system_blocks: list[dict[str, Any]] = []
        encoded_messages: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == Role.SYSTEM:
                system_blocks.append(self._text_block(msg.content))
            elif msg.role == Role.USER:
                self._append_message(encoded_messages, "user", [self._text_block(msg.content)])
            elif msg.role == Role.ASSISTANT:
                self._append_message(encoded_messages, "assistant", self._assistant_blocks(msg))
            elif msg.role == Role.TOOL:
                blocks = [
                    {
                        "type": "tool_result",
                        "tool_use_id": tr.tool_call_id,
                        "content": tr.content,
                    }
                    for tr in msg.iter_tool_results()
                ]
                self._append_message(encoded_messages, "user", blocks)

        use_cache = not options.no_cache
        if system_blocks:
            if use_cache:
                system_blocks[0]["cache_control"] = self._cache_control("1h")
            body["system"] = system_blocks

        if use_cache and encoded_messages:
            tail_content = encoded_messages[-1]["content"]
            if tail_content:
                tail_content[-1]["cache_control"] = self._cache_control(None)

        body["messages"] = encoded_messages
        return body

    @staticmethod
    def _cache_control(ttl: str | None) -> dict[str, Any]:
        ctrl: dict[str, Any] = {"type": "ephemeral"}
        if ttl is not None:
            ctrl["ttl"] = ttl
        return ctrl

    @staticmethod
    def _text_block(text: str) -> dict[str, Any]:
        return {"type": "text", "text": text or ""}

    @staticmethod
    def _append_message(messages: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
            return
        messages.append({"role": role, "content": list(blocks)})

    @classmethod
    def _assistant_blocks(cls, assistant: Message) -> list[dict[str, Any]]:
        raw = assistant.metadata.get(ANTHROPIC_BLOCKS_KEY)
        if isinstance(raw, str):
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [b for b in parsed if isinstance(b, dict)]
        elif isinstance(raw, list):
            return [b for b in raw if isinstance(b, dict)]

        blocks: list[dict[str, Any]] = []
        if assistant.content and assistant.content.strip():
            blocks.append(cls._text_block(assistant.content))
        for tc in assistant.tool_calls:
            try:
                inp = json.loads(tc.arguments) if tc.arguments and tc.arguments.strip() else {}
            except json.JSONDecodeError:
                inp = {}
            blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": inp})
        return blocks

    @staticmethod
    def _abnormal_stop(stop_reason: str | None, delta: dict[str, Any]) -> str | None:
        if stop_reason == "refusal":
            details = delta.get("stop_details")
            suffix = f": {json.dumps(details, ensure_ascii=False)}" if details is not None else ""
            return f"refused generation{suffix}"
        if stop_reason == "max_tokens":
            return "output truncated at max_tokens limit"
        if stop_reason == "model_context_window_exceeded":
            return "context window exceeded"
        if stop_reason == "pause_turn":
            return "server search turn paused without full answer"
        return None

    @staticmethod
    def _finish_input(block: dict[str, Any], parts: list[str] | None) -> Any:
        if parts:
            joined = "".join(parts)
            if joined:
                block["input"] = json.loads(joined)
        if block.get("input") is None:
            block["input"] = {}
        return block["input"]

    @staticmethod
    def _search_results(block: dict[str, Any]) -> list[SearchSource]:
        content = block.get("content")
        if not isinstance(content, list):
            return []
        return [
            SearchSource(url=item.get("url"), title=item.get("title"))
            for item in content
            if isinstance(item, dict)
        ]

    @staticmethod
    def _parse_usage(delta_usage: dict[str, Any] | None, start_usage: dict[str, Any] | None) -> UsageSnapshot | None:
        def pick(field_name: str) -> int | None:
            if isinstance(delta_usage, dict) and delta_usage.get(field_name) is not None:
                return int(delta_usage[field_name])
            if isinstance(start_usage, dict) and start_usage.get(field_name) is not None:
                return int(start_usage[field_name])
            return None

        inp_raw = pick("input_tokens")
        out_raw = int(delta_usage["output_tokens"]) if isinstance(delta_usage, dict) and delta_usage.get("output_tokens") is not None else None
        if inp_raw is None and out_raw is None:
            return None
        cache_read = pick("cache_read_input_tokens") or 0
        cache_write = pick("cache_creation_input_tokens") or 0
        total_in = (inp_raw or 0) + cache_read + cache_write
        total_out = out_raw or 0
        return UsageSnapshot(
            model_calls=1,
            prompt_tokens=total_in if total_in > 0 else None,
            completion_tokens=total_out if total_out > 0 else None,
            total_tokens=(total_in + total_out) if (total_in + total_out) > 0 else None,
            cached_tokens=cache_read if cache_read > 0 else None,
            last_prompt_tokens=total_in if total_in > 0 else None,
            cache_write_tokens=cache_write if cache_write > 0 else None,
        )

    def parse_sse_event(self, event: dict[str, Any], state: StreamState) -> list[StreamChunk]:
        assert isinstance(state, AnthropicStreamState)
        event_type = event.get("type")
        if not isinstance(event_type, str):
            return []

        if event_type == "message_start":
            msg = event.get("message") or {}
            state.message_id = msg.get("id")
            if isinstance(msg.get("usage"), dict):
                state.start_usage = msg["usage"]
            return []

        if event_type == "content_block_start":
            idx = int(event.get("index", 0))
            block = dict(event.get("content_block") or {})
            state.blocks[idx] = block
            btype = block.get("type")
            if btype == "text":
                text = block.get("text")
                if isinstance(text, str) and text:
                    state.saw_text = True
                    return [StreamChunk(text_delta=text, response_id=state.message_id)]
            elif btype in ("tool_use", "server_tool_use"):
                state.partial_json[idx] = []
            elif btype == "web_search_tool_result":
                query = state.queries.get(str(block.get("tool_use_id") or ""))
                return [
                    StreamChunk(
                        search_event=SearchEvent.searched(query, self._search_results(block)),
                        response_id=state.message_id,
                    )
                ]
            return []

        if event_type == "content_block_delta":
            idx = int(event.get("index", 0))
            block = state.blocks.setdefault(idx, {})
            delta = event.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                text = delta.get("text")
                if isinstance(text, str) and text:
                    block["text"] = str(block.get("text") or "") + text
                    state.saw_text = True
                    return [StreamChunk(text_delta=text, response_id=state.message_id)]
            elif dtype == "input_json_delta":
                part = delta.get("partial_json")
                if isinstance(part, str):
                    state.partial_json.setdefault(idx, []).append(part)
            elif dtype == "thinking_delta":
                part = delta.get("thinking")
                if isinstance(part, str):
                    block["thinking"] = str(block.get("thinking") or "") + part
            elif dtype == "signature_delta":
                if isinstance(delta.get("signature"), str):
                    block["signature"] = delta["signature"]
            elif dtype == "citations_delta":
                citation = delta.get("citation")
                if isinstance(citation, dict):
                    block.setdefault("citations", []).append(citation)
                    if citation.get("type") == "web_search_result_location":
                        return [
                            StreamChunk(
                                search_event=SearchEvent.cited(
                                    [SearchSource(url=citation.get("url"), title=citation.get("title"))]
                                ),
                                response_id=state.message_id,
                            )
                        ]
            elif isinstance(dtype, str) and state.first_unknown(f"delta:{dtype}"):
                logger.info("[Anthropic] Skipping unknown delta type: %s", dtype)
            return []

        if event_type == "content_block_stop":
            idx = int(event.get("index", 0))
            block = state.blocks.get(idx)
            if not isinstance(block, dict):
                return []
            btype = block.get("type")
            if btype == "tool_use":
                inp = self._finish_input(block, state.partial_json.pop(idx, None))
                state.saw_tool_call = True
                return [
                    StreamChunk(
                        tool_calls=[
                            ToolCall(
                                id=str(block.get("id") or ""),
                                name=str(block.get("name") or ""),
                                arguments=json.dumps(inp, ensure_ascii=False, separators=(",", ":")),
                            )
                        ],
                        response_id=state.message_id,
                    )
                ]
            if btype == "server_tool_use":
                inp = self._finish_input(block, state.partial_json.pop(idx, None))
                query = inp.get("query") if isinstance(inp, dict) else None
                state.queries[str(block.get("id") or "")] = query
                return [StreamChunk(search_event=SearchEvent.searching(query), response_id=state.message_id)]
            if btype == "text" and not block.get("text"):
                state.blocks.pop(idx, None)
            return []

        if event_type == "message_delta":
            delta = event.get("delta") or {}
            stop_reason = delta.get("stop_reason")
            abnormal = self._abnormal_stop(stop_reason, delta)
            if abnormal is not None:
                raise NonTransientLlmError(f"Anthropic {abnormal}")
            is_tool = state.saw_tool_call or stop_reason == "tool_use"
            usage = self._parse_usage(event.get("usage"), state.start_usage)
            ordered_blocks = [state.blocks[k] for k in sorted(state.blocks)]
            return [
                StreamChunk(
                    finish_reason="TOOL_CALLS" if is_tool else "STOP",
                    usage=usage,
                    response_id=state.message_id,
                    metadata={
                        ANTHROPIC_BLOCKS_KEY: json.dumps(ordered_blocks, ensure_ascii=False, separators=(",", ":"))
                    },
                )
            ]

        if event_type == "error":
            err = event.get("error") or {}
            err_type = err.get("type")
            msg = f"Anthropic stream error: {err_type} {err.get('message')}"
            if err_type == "overloaded_error":
                raise TransientLlmError(msg)
            if err_type == "authentication_error":
                raise UpstreamRejectedError(401, msg)
            if err_type == "permission_error":
                raise UpstreamRejectedError(403, msg)
            raise NonTransientLlmError(msg)

        if event_type in ("message_stop", "ping"):
            return []

        if state.first_unknown(event_type):
            logger.info("[Anthropic] Skipping unknown event type: %s", event_type)
        return []

    async def list_models(self) -> list[str]:
        url = f"{self.base_url}/v1/models?limit=1000"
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
