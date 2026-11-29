"""Gemini generateContent (/v1beta/models/{model}:streamGenerateContent?alt=sse) wire adapter."""

from __future__ import annotations

import json
import logging
import secrets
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
    merge_stream_chunks,
    raise_for_api_error,
    strip_base_url,
)
from wiib_agent.llm.types import (
    GEMINI_PARTS_KEY,
    ChatResponse,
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
class GeminiStreamState(StreamState):
    parts: list[dict[str, Any]] = field(default_factory=list)
    id_nonce: str = field(default_factory=lambda: secrets.token_hex(6))
    call_seq: int = 0
    usage: dict[str, Any] | None = None


class GeminiProtocol(ProtocolAdapter):
    """Gemini generateContent protocol with standard + Antigravity search modes."""

    protocol_name = "gemini"
    PARTS_KEY = GEMINI_PARTS_KEY
    SYNTHETIC_ID_PREFIX = "wiib_fc_"
    TURN_FILLER = "OK."

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        web_search: bool = False,
        antigravity: bool = False,
        call_timeout: float = DEFAULT_CALL_TIMEOUT_SEC,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            tag="Gemini",
            base_url=strip_base_url(base_url, "/v1beta"),
            headers={"x-goog-api-key": api_key},
            model=model,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            web_search=web_search,
            antigravity=bool(antigravity and web_search),
            call_timeout=call_timeout,
            http_client=http_client,
        )

    def request_url(self, options: CallOptions, *, stream: bool) -> str:
        model = self.effective_model(options)
        if stream:
            return f"{self.base_url}/v1beta/models/{model}:streamGenerateContent?alt=sse"
        return f"{self.base_url}/v1beta/models/{model}:generateContent"

    def new_state(self) -> GeminiStreamState:
        return GeminiStreamState()

    def build_request_body(
        self,
        messages: Sequence[Message],
        options: CallOptions,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        generation: dict[str, Any] = {}
        temp = self.effective_temperature(options)
        if temp is not None:
            generation["temperature"] = temp

        thinking: dict[str, Any] = {}
        if self.reasoning_effort == "none":
            thinking["thinkingBudget"] = 0
        else:
            if self.reasoning_effort is not None:
                thinking["thinkingLevel"] = self.reasoning_effort.upper()
            thinking["includeThoughts"] = True
        generation["thinkingConfig"] = thinking
        body["generationConfig"] = generation

        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == Role.SYSTEM:
                system_parts.append(msg.content)
            elif msg.role == Role.USER:
                if self._ends_with_function_response(contents):
                    self._append_content(contents, "model", [self._text_part(self.TURN_FILLER)])
                self._append_content(contents, "user", [self._text_part(msg.content)])
            elif msg.role == Role.ASSISTANT:
                self._append_content(contents, "model", self._assistant_parts(msg))
            elif msg.role == Role.TOOL:
                parts: list[dict[str, Any]] = []
                for tr in msg.iter_tool_results():
                    fn_resp: dict[str, Any] = {
                        "name": tr.name,
                        "response": self._response_object(tr.content),
                    }
                    if tr.tool_call_id and not tr.tool_call_id.startswith(self.SYNTHETIC_ID_PREFIX):
                        fn_resp["id"] = tr.tool_call_id
                    parts.append({"functionResponse": fn_resp})
                self._append_content(contents, "user", parts)

        if system_parts:
            body["systemInstruction"] = {"parts": [self._text_part("\n\n".join(system_parts))]}
        body["contents"] = contents

        tools_arr: list[dict[str, Any]] = []
        declarations = [
            {
                "name": tool.name,
                "description": tool.description,
                "parametersJsonSchema": tool.input_schema,
            }
            for tool in options.tools
        ]
        if declarations:
            tools_arr.append({"functionDeclarations": declarations})

        # Antigravity mode forbids mixing inline google_search with functionDeclarations;
        # search runs via separate web_search local tool firing a search-only Gemini call (no declarations).
        allow_inline_search = self.search_allowed(options) and (not self.antigravity or not declarations)
        if allow_inline_search:
            tools_arr.append({"google_search": {}})

        if tools_arr:
            body["tools"] = tools_arr

        if allow_inline_search and declarations:
            body["toolConfig"] = {"includeServerSideToolInvocations": True}

        return body

    @staticmethod
    def _text_part(text: str) -> dict[str, Any]:
        return {"text": text or ""}

    @staticmethod
    def _append_content(contents: list[dict[str, Any]], role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
            return
        contents.append({"role": role, "parts": list(parts)})

    @staticmethod
    def _ends_with_function_response(contents: list[dict[str, Any]]) -> bool:
        if not contents:
            return False
        last = contents[-1]
        return last.get("role") == "user" and any("functionResponse" in p for p in last.get("parts") or [])

    @classmethod
    def _assistant_parts(cls, assistant: Message) -> list[dict[str, Any]]:
        raw = assistant.metadata.get(GEMINI_PARTS_KEY)
        if isinstance(raw, str):
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [p for p in parsed if isinstance(p, dict)]
        elif isinstance(raw, list):
            return [p for p in raw if isinstance(p, dict)]

        parts: list[dict[str, Any]] = []
        if assistant.content and assistant.content.strip():
            parts.append(cls._text_part(assistant.content))
        for tc in assistant.tool_calls:
            try:
                args_obj = json.loads(tc.arguments) if tc.arguments and tc.arguments.strip() else {}
            except json.JSONDecodeError:
                args_obj = {}
            call_obj: dict[str, Any] = {"name": tc.name, "args": args_obj}
            if tc.id and not tc.id.startswith(cls.SYNTHETIC_ID_PREFIX):
                call_obj["id"] = tc.id
            parts.append({"functionCall": call_obj})
        return parts

    @staticmethod
    def _response_object(raw: str | None) -> dict[str, Any]:
        text = (raw or "").strip()
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {"output": text}

    @staticmethod
    def _store_part(state: GeminiStreamState, part: dict[str, Any]) -> None:
        is_plain = len(part) == 1 and isinstance(part.get("text"), str)
        if is_plain and state.parts and len(state.parts[-1]) == 1 and isinstance(state.parts[-1].get("text"), str):
            state.parts[-1]["text"] += part["text"]
            return
        state.parts.append(dict(part))

    @staticmethod
    def _grounding_event(grounding: dict[str, Any]) -> SearchEvent | None:
        queries = [str(q) for q in grounding.get("webSearchQueries") or [] if q is not None]
        chunks = grounding.get("groundingChunks") or []
        if not queries and not chunks:
            return None
        sources: list[SearchSource] = []
        for ch in chunks:
            if isinstance(ch, dict) and isinstance(ch.get("web"), dict):
                web = ch["web"]
                sources.append(SearchSource(url=web.get("uri"), title=web.get("title")))
        query = " · ".join(queries) if queries else None
        return SearchEvent.searched(query, sources)

    @staticmethod
    def _parse_usage(usage_obj: dict[str, Any] | None) -> UsageSnapshot | None:
        if not isinstance(usage_obj, dict):
            return None
        prompt = usage_obj.get("promptTokenCount")
        completion = usage_obj.get("candidatesTokenCount")
        total = usage_obj.get("totalTokenCount")
        cached = usage_obj.get("cachedContentTokenCount")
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
        assert isinstance(state, GeminiStreamState)
        if isinstance(event.get("error"), dict):
            err = event["error"]
            code = err.get("code")
            msg = f"Gemini stream error: {code} {err.get('message')}"
            if isinstance(code, int):
                if code == 429 or code >= 500:
                    raise TransientLlmError(msg)
                raise UpstreamRejectedError(code, msg)
            raise NonTransientLlmError(msg)

        if isinstance(event.get("usageMetadata"), dict):
            state.usage = event["usageMetadata"]

        candidates = event.get("candidates") or []
        if not candidates:
            feedback = event.get("promptFeedback") or {}
            block_reason = feedback.get("blockReason")
            if block_reason:
                raise NonTransientLlmError(f"Gemini blocked generation: {block_reason}")
            return []

        candidate = candidates[0]
        frames: list[StreamChunk] = []
        content = candidate.get("content") or {}
        for part in content.get("parts") or []:
            if not isinstance(part, dict):
                continue
            if part.get("thought") is True:
                continue
            if isinstance(part.get("functionCall"), dict):
                call = part["functionCall"]
                name = str(call.get("name") or "")
                call_id = call.get("id")
                if not call_id:
                    state.call_seq += 1
                    call_id = f"{self.SYNTHETIC_ID_PREFIX}{state.id_nonce}_{state.call_seq}_{name}"
                args = call.get("args") if isinstance(call.get("args"), dict) else {}
                state.saw_tool_call = True
                frames.append(
                    StreamChunk(
                        tool_calls=[
                            ToolCall(
                                id=str(call_id),
                                name=name,
                                arguments=json.dumps(args, ensure_ascii=False, separators=(",", ":")),
                            )
                        ]
                    )
                )
            else:
                text = part.get("text")
                if isinstance(text, str) and text:
                    state.saw_text = True
                    frames.append(StreamChunk(text_delta=text))
            self._store_part(state, part)

        if isinstance(candidate.get("groundingMetadata"), dict):
            se = self._grounding_event(candidate["groundingMetadata"])
            if se is not None:
                frames.append(StreamChunk(search_event=se))

        finish_reason = candidate.get("finishReason")
        if finish_reason is not None:
            if finish_reason != "STOP":
                raise NonTransientLlmError(f"Gemini generation terminated: {finish_reason}")
            frames.append(
                StreamChunk(
                    finish_reason="TOOL_CALLS" if state.saw_tool_call else "STOP",
                    usage=self._parse_usage(state.usage),
                    response_id=event.get("responseId"),
                    metadata={GEMINI_PARTS_KEY: json.dumps(state.parts, ensure_ascii=False, separators=(",", ":"))},
                )
            )
        return frames

    async def generate_content(
        self,
        messages: Sequence[Message],
        options: CallOptions | None = None,
    ) -> ChatResponse:
        """Direct non-streaming :generateContent call (useful for single-shot search probes)."""
        opts = options or CallOptions()
        url = self.request_url(opts, stream=False)
        body = self.build_request_body(messages, opts, stream=False)
        req_headers = {**self.headers, "Content-Type": "application/json", "Accept": "application/json"}
        client, owns_client = self._make_client()
        try:
            resp = await client.post(url, headers=req_headers, json=body)
            check_redirect_response(self.tag, resp, self._expected_host)
            if resp.status_code >= 400:
                raise_for_api_error(self.tag, resp.status_code, resp.text)
            state = self.new_state()
            frames = self.parse_sse_event(resp.json(), state)
            return merge_stream_chunks(frames)
        finally:
            if owns_client:
                await client.aclose()

    async def list_models(self) -> list[str]:
        url = f"{self.base_url}/v1beta/models?pageSize=1000"
        client, owns_client = self._make_client(timeout=LIST_MODELS_TIMEOUT_SEC)
        try:
            resp = await client.get(url, headers=self.headers)
            check_redirect_response(self.tag, resp, self._expected_host)
            if resp.status_code >= 400:
                raise_for_api_error(self.tag, resp.status_code, resp.text)
            models = resp.json().get("models") or []
            names: list[str] = []
            for item in models:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                name = str(item["name"])
                names.append(name[len("models/") :] if name.startswith("models/") else name)
            return sorted(names)
        finally:
            if owns_client:
                await client.aclose()
