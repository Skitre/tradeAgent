"""OpenAI Responses API (/v1/responses) native async httpx wire adapter."""

from __future__ import annotations

import hashlib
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
    RESPONSES_ITEMS_KEY,
    LlmError,
    Message,
    NonTransientLlmError,
    Role,
    SearchEvent,
    SearchSource,
    StreamChunk,
    ToolCall,
    TransientLlmError,
    UsageSnapshot,
)

logger = logging.getLogger(__name__)

_IGNORED_EVENTS = frozenset(
    {
        "response.created",
        "response.in_progress",
        "response.content_part.added",
        "response.content_part.done",
        "response.output_text.done",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_part.done",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
    }
)


@dataclass(slots=True)
class ResponsesStreamState(StreamState):
    items: list[dict[str, Any]] = field(default_factory=list)


class ResponsesProtocol(ProtocolAdapter):
    """OpenAI Responses API protocol ({baseUrl}/v1/responses)."""

    protocol_name = "responses"
    ITEMS_KEY = RESPONSES_ITEMS_KEY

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
            tag="Responses",
            base_url=strip_base_url(base_url, "/v1"),
            headers={"Authorization": f"Bearer {api_key}"},
            model=model,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            web_search=web_search,
            antigravity=False,
            call_timeout=call_timeout,
            http_client=http_client,
        )

    def request_url(self, options: CallOptions, *, stream: bool) -> str:
        return f"{self.base_url}/v1/responses"

    def new_state(self) -> ResponsesStreamState:
        return ResponsesStreamState()

    def build_request_body(
        self,
        messages: Sequence[Message],
        options: CallOptions,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.effective_model(options),
            "store": False,
            "stream": True,
        }
        temp = self.effective_temperature(options)
        if temp is not None:
            body["temperature"] = temp
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
            if self.reasoning_effort != "none":
                body["include"] = ["reasoning.encrypted_content"]

        instructions_parts: list[str] = []
        first_user: str | None = None
        input_items: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == Role.SYSTEM:
                instructions_parts.append(msg.content)
            elif msg.role == Role.USER:
                if first_user is None:
                    first_user = msg.content
                input_items.append(self._message_item("user", "input_text", msg.content))
            elif msg.role == Role.ASSISTANT:
                input_items.extend(self._assistant_items(msg))
            elif msg.role == Role.TOOL:
                for tr in msg.iter_tool_results():
                    input_items.append(
                        {
                            "type": "function_call_output",
                            "call_id": tr.tool_call_id,
                            "output": tr.content,
                        }
                    )

        instructions = "\n\n".join(instructions_parts)
        if instructions:
            body["instructions"] = instructions
        body["input"] = input_items

        tool_names: list[str] = []
        tools_arr: list[dict[str, Any]] = []
        for tool in options.tools:
            tools_arr.append(
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "strict": False,
                    "parameters": tool.input_schema,
                }
            )
            tool_names.append(tool.name)

        if self.search_allowed(options):
            tools_arr.append({"type": "web_search"})
            tool_names.append("web_search")

        if tools_arr:
            body["tools"] = tools_arr

        body["prompt_cache_key"] = self._cache_key(instructions, tool_names, first_user)
        return body

    @staticmethod
    def _cache_key(instructions: str, tool_names: Sequence[str], first_user: str | None) -> str:
        sha = hashlib.sha256()
        sha.update(instructions.encode("utf-8"))
        for name in tool_names:
            sha.update(name.encode("utf-8"))
        if first_user is not None:
            sha.update(first_user.encode("utf-8"))
        return sha.digest()[:12].hex()

    @staticmethod
    def _message_item(role: str, content_type: str, text: str) -> dict[str, Any]:
        return {
            "type": "message",
            "role": role,
            "content": [{"type": content_type, "text": text or ""}],
        }

    @classmethod
    def _assistant_items(cls, assistant: Message) -> list[dict[str, Any]]:
        raw = assistant.metadata.get(RESPONSES_ITEMS_KEY)
        if isinstance(raw, str):
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        elif isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]

        items: list[dict[str, Any]] = []
        if assistant.content and assistant.content.strip():
            items.append(cls._message_item("assistant", "output_text", assistant.content))
        for tc in assistant.tool_calls:
            items.append(
                {
                    "type": "function_call",
                    "call_id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                }
            )
        return items

    @staticmethod
    def _is_search_call(item: dict[str, Any]) -> bool:
        t = item.get("type")
        return isinstance(t, str) and t.endswith("_search_call")

    @staticmethod
    def _parse_tool_call(item: dict[str, Any]) -> ToolCall:
        call_id = item.get("call_id") or item.get("id") or ""
        raw_args = item.get("arguments")
        if raw_args is None:
            args_str = "{}"
        elif isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = json.dumps(raw_args, ensure_ascii=False, separators=(",", ":"))
        return ToolCall(id=str(call_id), name=str(item.get("name") or ""), arguments=args_str)

    @staticmethod
    def _searched_event(action: dict[str, Any] | None) -> SearchEvent:
        act = action if isinstance(action, dict) else {}
        sources = [
            SearchSource(url=s.get("url"), title=s.get("title"))
            for s in act.get("sources") or []
            if isinstance(s, dict)
        ]
        return SearchEvent.searched(act.get("query"), sources)

    @staticmethod
    def _extract_output_text(output: list[Any]) -> str:
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    parts.append(part["text"])
        return "".join(parts)

    @staticmethod
    def _parse_usage(usage_obj: dict[str, Any] | None) -> UsageSnapshot | None:
        if not isinstance(usage_obj, dict):
            return None
        inp = usage_obj.get("input_tokens")
        out = usage_obj.get("output_tokens")
        tot = usage_obj.get("total_tokens")
        details = usage_obj.get("input_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        p_int = int(inp) if isinstance(inp, (int, float)) and int(inp) > 0 else None
        c_int = int(out) if isinstance(out, (int, float)) and int(out) > 0 else None
        t_int = int(tot) if isinstance(tot, (int, float)) and int(tot) > 0 else None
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

    _TRANSIENT_FAILURE_NEEDLES = (
        "upstream",
        "server_error",
        "overloaded",
        "rate_limit",
        "temporarily",
        "timeout",
        "502",
        "503",
        "504",
    )

    @classmethod
    def _stream_failure_error(cls, detail: str) -> LlmError:
        msg = f"Responses stream failed: {detail}"
        lower = detail.lower()
        if any(needle in lower for needle in cls._TRANSIENT_FAILURE_NEEDLES):
            return TransientLlmError(msg)
        return NonTransientLlmError(msg)

    @staticmethod
    def _extract_error(response: dict[str, Any] | None) -> str:
        if not isinstance(response, dict):
            return "unknown error"
        err = response.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        inc = response.get("incomplete_details")
        if isinstance(inc, dict) and inc.get("reason"):
            return f"incomplete: {inc['reason']}"
        return "unknown error"

    def parse_sse_event(self, event: dict[str, Any], state: StreamState) -> list[StreamChunk]:
        assert isinstance(state, ResponsesStreamState)
        event_type = event.get("type")
        if not isinstance(event_type, str):
            return []

        if event_type == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                state.saw_text = True
                return [StreamChunk(text_delta=delta)]
            return []

        if event_type == "response.output_item.added":
            item = event.get("item")
            if isinstance(item, dict) and self._is_search_call(item):
                action = item.get("action") if isinstance(item.get("action"), dict) else {}
                return [StreamChunk(search_event=SearchEvent.searching(action.get("query")))]
            return []

        if event_type == "response.output_item.done":
            item = event.get("item")
            if not isinstance(item, dict):
                return []
            state.items.append(item)
            if self._is_search_call(item):
                return [StreamChunk(search_event=self._searched_event(item.get("action")))]
            if item.get("type") == "function_call":
                state.saw_tool_call = True
                return [StreamChunk(tool_calls=[self._parse_tool_call(item)])]
            return []

        if event_type == "response.output_text.annotation.added":
            ann = event.get("annotation")
            if isinstance(ann, dict) and ann.get("type") == "url_citation":
                return [
                    StreamChunk(
                        search_event=SearchEvent.cited([SearchSource(url=ann.get("url"), title=ann.get("title"))])
                    )
                ]
            return []

        if event_type == "response.completed":
            resp = event.get("response") if isinstance(event.get("response"), dict) else None
            status = resp.get("status") if resp else None
            if status in ("failed", "incomplete"):
                raise self._stream_failure_error(self._extract_error(resp))

            frames: list[StreamChunk] = []
            output = resp.get("output") if resp and isinstance(resp.get("output"), list) else None
            if not state.saw_text and not state.saw_tool_call and output:
                full_text = self._extract_output_text(output)
                if full_text:
                    state.saw_text = True
                    frames.append(StreamChunk(text_delta=full_text))
                for item in output:
                    if isinstance(item, dict) and item.get("type") == "function_call":
                        state.saw_tool_call = True
                        frames.append(StreamChunk(tool_calls=[self._parse_tool_call(item)]))
            if not state.items and output:
                state.items.extend(item for item in output if isinstance(item, dict))

            usage = self._parse_usage(resp.get("usage") if resp else None)
            resp_id = resp.get("id") if resp else None
            frames.append(
                StreamChunk(
                    finish_reason="TOOL_CALLS" if state.saw_tool_call else "STOP",
                    usage=usage,
                    response_id=resp_id,
                    metadata={RESPONSES_ITEMS_KEY: json.dumps(state.items, ensure_ascii=False, separators=(",", ":"))},
                )
            )
            return frames

        if event_type in ("response.failed", "response.incomplete"):
            resp = event.get("response") if isinstance(event.get("response"), dict) else None
            detail = self._extract_error(resp) if resp else event_type
            raise self._stream_failure_error(detail)

        if event_type == "error":
            raise NonTransientLlmError(f"Responses stream error: {event.get('message')}")

        if event_type in _IGNORED_EVENTS:
            return []

        if state.first_unknown(event_type):
            logger.info("[Responses] Skipping unknown event type: %s", event_type)
        return []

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
