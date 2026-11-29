"""Tests for all 4 native LLM protocols, LlmClient fingerprint/stripping, and ReactLoop execution."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest

from wiib_agent.llm.client import LlmClient, WebSearchExecutor
from wiib_agent.llm.protocols import (
    AnthropicProtocol,
    CallOptions,
    GeminiProtocol,
    OpenAiProtocol,
    ResponsesProtocol,
)
from wiib_agent.llm.react_loop import ModelCallLimiter, ReactLoop, ReactOptions
from wiib_agent.llm.types import (
    ANTHROPIC_BLOCKS_KEY,
    GEMINI_PARTS_KEY,
    RESPONSES_ITEMS_KEY,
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
    strip_opaque_blocks,
)


def _sse_body(*events: dict[str, Any] | str) -> bytes:
    lines: list[str] = []
    for ev in events:
        payload = ev if isinstance(ev, str) else json.dumps(ev, ensure_ascii=False)
        lines.append(f"data: {payload}\n\n")
    return "".join(lines).encode("utf-8")


async def _dummy_tool(args: dict[str, Any]) -> str:
    return json.dumps({"echo": args})


_SAMPLE_TOOL = ToolDef(
    name="market_snapshot",
    description="Get snapshot",
    input_schema={"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]},
    handler=_dummy_tool,
)


# ==================== 1. OpenAI Protocol ====================


class TestOpenAiProtocol:
    async def test_streaming_sse_tool_calls_and_cached_tokens(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            sse = _sse_body(
                {"id": "chatcmpl-1", "choices": [{"delta": {"content": "Hello "}, "finish_reason": None}]},
                {"id": "chatcmpl-1", "choices": [{"delta": {"content": "world"}, "finish_reason": None}]},
                {
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "call_1", "function": {"name": "market_snapshot", "arguments": '{"sym'}}
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'bol":"BTCUSDT"}'}}]},
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
                {
                    "id": "chatcmpl-1",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 30,
                        "total_tokens": 150,
                        "prompt_tokens_details": {"cached_tokens": 80},
                    },
                },
                "[DONE]",
            )
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            proto = OpenAiProtocol(
                api_key="sk-test",
                base_url="https://api.openai.com/v1/",
                model="gpt-5",
                reasoning_effort="high",
                http_client=http,
            )
            chunks: list[StreamChunk] = []
            async for ch in proto.stream([Message.user("hi")], CallOptions(tools=[_SAMPLE_TOOL])):
                chunks.append(ch)

        assert captured["url"] == "https://api.openai.com/v1/chat/completions"
        assert captured["auth"] == "Bearer sk-test"
        assert captured["body"]["reasoning_effort"] == "high"
        assert captured["body"]["stream_options"] == {"include_usage": True}
        assert "".join(c.text_delta for c in chunks) == "Hello world"
        tcs = [tc for c in chunks for tc in c.tool_calls]
        assert len(tcs) == 1
        assert tcs[0].id == "call_1"
        assert tcs[0].name == "market_snapshot"
        assert json.loads(tcs[0].arguments) == {"symbol": "BTCUSDT"}
        usage = [c.usage for c in chunks if c.usage is not None][-1]
        assert usage.prompt_tokens == 120
        assert usage.cached_tokens == 80

    async def test_blocking_and_redirect_rejection(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "gpt-5"}, {"id": "gpt-4o"}]})
            if "redirect" in str(request.url):
                return httpx.Response(302, headers={"location": "https://evil.example/v1/chat/completions"})
            return httpx.Response(
                200,
                json={
                    "id": "c-2",
                    "choices": [{"message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            proto = OpenAiProtocol(api_key="sk-1", base_url="https://api.openai.com", model="gpt-5", http_client=http)
            resp = await proto.call([Message.user("ping")])
            assert resp.message.content == "pong"
            assert resp.usage is not None and resp.usage.total_tokens == 15
            assert await proto.list_models() == ["gpt-4o", "gpt-5"]

            redir_proto = OpenAiProtocol(
                api_key="sk-1", base_url="https://redirect.example", model="gpt-5", http_client=http
            )
            with pytest.raises(CrossHostRedirectError):
                await redir_proto.call([Message.user("ping")])


# ==================== 2. Responses Protocol ====================


class TestResponsesProtocol:
    async def test_request_search_events_and_opaque_items_replay(self) -> None:
        requests_seen: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests_seen.append(json.loads(request.content.decode("utf-8")))
            sse = _sse_body(
                {
                    "type": "response.output_item.added",
                    "item": {"type": "web_search_call", "action": {"query": "BTC ETF flow"}},
                },
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "web_search_call",
                        "id": "ws_1",
                        "action": {
                            "query": "BTC ETF flow",
                            "sources": [{"url": "https://example.com/etf", "title": "ETF Report"}],
                        },
                    },
                },
                {
                    "type": "response.output_item.done",
                    "item": {"type": "reasoning", "id": "rs_1", "encrypted_content": "ENC_BLOB_123"},
                },
                {"type": "response.output_text.delta", "delta": "BTC inflow +$200M."},
                {
                    "type": "response.output_text.annotation.added",
                    "annotation": {"type": "url_citation", "url": "https://example.com/etf", "title": "ETF Report"},
                },
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "BTC inflow +$200M."}],
                    },
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "status": "completed",
                        "usage": {
                            "input_tokens": 200,
                            "output_tokens": 40,
                            "total_tokens": 240,
                            "input_tokens_details": {"cached_tokens": 150},
                        },
                    },
                },
            )
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            proto = ResponsesProtocol(
                api_key="sk-r",
                base_url="https://api.openai.com",
                model="o4-mini",
                reasoning_effort="medium",
                web_search=True,
                http_client=http,
            )
            resp = await proto.call(
                [Message.system("Be concise."), Message.user("Check ETF")],
                CallOptions(tools=[_SAMPLE_TOOL], web_search=True),
            )
            # Second turn replays opaque wiib_responses_items verbatim
            await proto.call(
                [Message.system("Be concise."), Message.user("Check ETF"), resp.message, Message.user("Follow up")],
                CallOptions(tools=[_SAMPLE_TOOL], web_search=True),
            )

        req1 = requests_seen[0]
        assert req1["store"] is False
        assert req1["reasoning"] == {"effort": "medium"}
        assert req1["include"] == ["reasoning.encrypted_content"]
        assert len(req1["prompt_cache_key"]) == 24
        assert any(t.get("type") == "web_search" for t in req1["tools"])

        assert [e.phase for e in resp.search_events] == [SearchEvent.SEARCHING, SearchEvent.SEARCHED, SearchEvent.CITED]
        assert RESPONSES_ITEMS_KEY in resp.message.metadata
        assert resp.usage is not None and resp.usage.cached_tokens == 150

        # Verify encrypted reasoning item was replayed verbatim in turn 2
        req2 = requests_seen[1]
        assert any(
            item.get("type") == "reasoning" and item.get("encrypted_content") == "ENC_BLOB_123"
            for item in req2["input"]
        )


# ==================== 3. Anthropic Protocol ====================


class TestAnthropicProtocol:
    async def test_headers_cache_breakpoints_thinking_search_and_blocks_replay(self) -> None:
        captured: list[dict[str, Any]] = []
        headers_seen: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            headers_seen["x-api-key"] = request.headers.get("x-api-key", "")
            headers_seen["anthropic-version"] = request.headers.get("anthropic-version", "")
            captured.append(json.loads(request.content.decode("utf-8")))
            sse = _sse_body(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "usage": {
                            "input_tokens": 50,
                            "cache_read_input_tokens": 100,
                            "cache_creation_input_tokens": 25,
                        },
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Let me check."}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG_XYZ"}},
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}},
                },
                {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"query":"BTC"}'}},
                {"type": "content_block_stop", "index": 1},
                {
                    "type": "content_block_start",
                    "index": 2,
                    "content_block": {
                        "type": "web_search_tool_result",
                        "tool_use_id": "srv_1",
                        "content": [{"url": "https://news.example/btc", "title": "BTC News"}],
                    },
                },
                {"type": "content_block_stop", "index": 2},
                {"type": "content_block_start", "index": 3, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": "Done."}},
                {"type": "content_block_stop", "index": 3},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 20},
                },
                {"type": "message_stop"},
            )
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            proto = AnthropicProtocol(
                api_key="sk-ant",
                base_url="https://api.anthropic.com",
                model="claude-sonnet-4-6",
                reasoning_effort="high",
                web_search=True,
                http_client=http,
            )
            resp = await proto.call(
                [Message.system("Sys prompt"), Message.user("Hi")],
                CallOptions(tools=[_SAMPLE_TOOL], web_search=True),
            )
            await proto.call(
                [Message.system("Sys prompt"), Message.user("Hi"), resp.message, Message.user("More")],
                CallOptions(tools=[_SAMPLE_TOOL], web_search=True),
            )

        assert headers_seen["x-api-key"] == "sk-ant"
        assert headers_seen["anthropic-version"] == "2023-06-01"
        req1 = captured[0]
        assert req1["max_tokens"] == 64_000
        assert req1["thinking"] == {"type": "adaptive"}
        assert req1["output_config"] == {"effort": "high"}
        assert req1["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert req1["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert {"type": "web_search_20250305", "name": "web_search", "max_uses": 5} in req1["tools"]

        assert resp.message.content == "Done."
        assert ANTHROPIC_BLOCKS_KEY in resp.message.metadata
        assert resp.usage is not None
        assert resp.usage.prompt_tokens == 175  # 50 + 100 + 25
        assert resp.usage.cached_tokens == 100
        assert resp.usage.completion_tokens == 20
        assert [e.phase for e in resp.search_events] == [SearchEvent.SEARCHING, SearchEvent.SEARCHED]

        # Turn 2 replays thinking block with signature verbatim
        req2 = captured[1]
        assistant_msg = next(m for m in req2["messages"] if m["role"] == "assistant")
        assert assistant_msg["content"][0]["signature"] == "SIG_XYZ"

    async def test_abnormal_stop_and_stream_errors(self) -> None:
        def make_proto(sse: bytes) -> tuple[AnthropicProtocol, httpx.AsyncClient]:
            client = httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=sse))
            )
            return (
                AnthropicProtocol(
                    api_key="sk-ant", base_url="https://api.anthropic.com", model="claude", http_client=client
                ),
                client,
            )

        proto, client = make_proto(_sse_body({"type": "message_delta", "delta": {"stop_reason": "refusal"}}))
        async with client:
            with pytest.raises(NonTransientLlmError, match="refused"):
                async for _ in proto.stream([Message.user("x")]):
                    pass

        proto2, client2 = make_proto(
            _sse_body({"type": "error", "error": {"type": "authentication_error", "message": "bad key"}})
        )
        async with client2:
            with pytest.raises(UpstreamRejectedError) as exc_info:
                async for _ in proto2.stream([Message.user("x")]):
                    pass
            assert exc_info.value.status == 401

        proto3, client3 = make_proto(
            _sse_body({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
        )
        async with client3:
            with pytest.raises(TransientLlmError):
                async for _ in proto3.stream([Message.user("x")]):
                    pass


# ==================== 4. Gemini Protocol (Standard & Antigravity) ====================


class TestGeminiProtocol:
    async def test_standard_vs_antigravity_mode_and_parts_replay(self) -> None:
        captured: list[dict[str, Any]] = []
        urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            urls.append(str(request.url))
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={"models": [{"name": "models/gemini-2.5-pro"}, {"name": "models/gemini-2.5-flash"}]},
                )
            captured.append(json.loads(request.content.decode("utf-8")))
            sse = _sse_body(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "internal thought skipped"},
                                    {"text": "BTC is $100k.", "thoughtSignature": "GEM_SIG"},
                                ]
                            },
                            "groundingMetadata": {
                                "webSearchQueries": ["BTC price today"],
                                "groundingChunks": [{"web": {"uri": "https://coindesk.example", "title": "CoinDesk"}}],
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 90,
                        "candidatesTokenCount": 15,
                        "totalTokenCount": 105,
                        "cachedContentTokenCount": 40,
                    },
                    "responseId": "gem_1",
                }
            )
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            std = GeminiProtocol(
                api_key="g-key",
                base_url="https://generativelanguage.googleapis.com/v1beta",
                model="gemini-2.5-pro",
                reasoning_effort="high",
                web_search=True,
                antigravity=False,
                http_client=http,
            )
            resp = await std.call(
                [Message.system("Sys"), Message.user("Price?")],
                CallOptions(tools=[_SAMPLE_TOOL], web_search=True),
            )
            assert urls[-1].endswith("/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse")
            req_std = captured[-1]
            assert req_std["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "HIGH", "includeThoughts": True}
            assert any("google_search" in t for t in req_std["tools"])
            assert req_std["toolConfig"] == {"includeServerSideToolInvocations": True}
            assert resp.message.content == "BTC is $100k."  # thought part skipped
            assert GEMINI_PARTS_KEY in resp.message.metadata
            assert resp.usage is not None and resp.usage.cached_tokens == 40
            assert len(resp.search_events) == 1 and resp.search_events[0].phase == SearchEvent.SEARCHED

            # Replay parts verbatim on turn 2
            await std.call([Message.user("Price?"), resp.message, Message.user("Next")])
            req_replay = captured[-1]
            model_turn = next(c for c in req_replay["contents"] if c["role"] == "model")
            assert model_turn["parts"][0]["thoughtSignature"] == "GEM_SIG"

            # Antigravity mode: disables inline search mixing when functionDeclarations present
            anti = GeminiProtocol(
                api_key="g-key",
                base_url="https://proxy.example",
                model="gemini-2.5-pro",
                reasoning_effort="none",
                web_search=True,
                antigravity=True,
                http_client=http,
            )
            await anti.call([Message.user("Check")], CallOptions(tools=[_SAMPLE_TOOL], web_search=True))
            req_anti_mixed = captured[-1]
            assert req_anti_mixed["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
            assert not any("google_search" in t for t in req_anti_mixed["tools"])
            assert "toolConfig" not in req_anti_mixed

            # Antigravity search-only call via WebSearchExecutor DOES enable google_search
            search_res = await WebSearchExecutor(anti).search("latest BTC news")
            req_anti_search = captured[-1]
            assert req_anti_search["tools"] == [{"google_search": {}}]
            assert search_res.searched is True
            assert search_res.sources[0].url == "https://coindesk.example"

            assert await std.list_models() == ["gemini-2.5-flash", "gemini-2.5-pro"]


# ==================== 5. Fingerprint & Opaque Block Stripping ====================


class TestFingerprintAndOpaqueStripping:
    def test_fingerprint_changes_strip_opaque_blocks(self) -> None:
        proto_a = OpenAiProtocol(api_key="k", base_url="https://api.openai.com", model="gpt-5")
        proto_b = OpenAiProtocol(api_key="k", base_url="https://api.openai.com", model="gpt-5-mini")
        client_a = LlmClient(proto_a, system_prompt="Prompt A", tools=[_SAMPLE_TOOL])
        client_a_same = LlmClient(proto_a, system_prompt="Prompt A", tools=[_SAMPLE_TOOL])
        client_b = LlmClient(proto_b, system_prompt="Prompt A", tools=[_SAMPLE_TOOL])

        assert client_a.fingerprint == client_a_same.fingerprint
        assert client_a.fingerprint != client_b.fingerprint

        history = [
            Message.user("hi"),
            Message.assistant(
                "answer",
                metadata={
                    RESPONSES_ITEMS_KEY: "[]",
                    ANTHROPIC_BLOCKS_KEY: "[]",
                    GEMINI_PARTS_KEY: "[]",
                    "custom_keep": "yes",
                },
            ),
        ]
        # Same fingerprint preserves opaque blocks
        kept = client_a.prepare_messages(history, previous_fingerprint=client_a.fingerprint)
        assert RESPONSES_ITEMS_KEY in kept[1].metadata

        # Different fingerprint strips all 3 opaque vendor keys while preserving non-opaque metadata
        stripped = client_b.prepare_messages(history, previous_fingerprint=client_a.fingerprint)
        assert RESPONSES_ITEMS_KEY not in stripped[1].metadata
        assert ANTHROPIC_BLOCKS_KEY not in stripped[1].metadata
        assert GEMINI_PARTS_KEY not in stripped[1].metadata
        assert stripped[1].metadata["custom_keep"] == "yes"
        assert strip_opaque_blocks(history)[1].metadata == {"custom_keep": "yes"}


# ==================== 6. ReactLoop (Parallel vs Serial, stop_when, inbox, limiter) ====================


class _ScriptedAdapter(OpenAiProtocol):
    """Deterministic fake ProtocolAdapter replaying pre-scripted assistant messages."""

    def __init__(self, replies: list[Message]) -> None:
        super().__init__(api_key="fake", base_url="https://api.openai.com", model="fake-model")
        self._replies = list(replies)
        self.seen_inputs: list[list[Message]] = []

    async def call(self, messages, options=None, *, cancelled=None):
        self.seen_inputs.append(list(messages))
        msg = self._replies.pop(0)
        from wiib_agent.llm.types import ChatResponse

        return ChatResponse(
            message=msg,
            usage=UsageSnapshot(model_calls=1, prompt_tokens=10, completion_tokens=5, total_tokens=15),
            finish_reason="TOOL_CALLS" if msg.tool_calls else "STOP",
        )

    async def stream(self, messages, options=None, *, cancelled=None):
        self.seen_inputs.append(list(messages))
        msg = self._replies.pop(0)
        if msg.content:
            for ch in msg.content:
                yield StreamChunk(text_delta=ch)
        if msg.tool_calls:
            yield StreamChunk(tool_calls=list(msg.tool_calls))
        yield StreamChunk(
            finish_reason="TOOL_CALLS" if msg.tool_calls else "STOP",
            usage=UsageSnapshot(model_calls=1, prompt_tokens=10, completion_tokens=5, total_tokens=15),
            metadata=dict(msg.metadata),
        )


class TestReactLoop:
    async def test_parallel_batch_runs_concurrently_preserving_order(self) -> None:
        both_started = asyncio.Event()
        started_count = 0

        async def fast_data(args: dict[str, Any]) -> str:
            nonlocal started_count
            started_count += 1
            if started_count == 2:
                both_started.set()
            # If executed serially, waiting here would time out!
            await asyncio.wait_for(both_started.wait(), timeout=1.0)
            return f"ok:{args['n']}"

        tool_a = ToolDef("data_a", "a", {"type": "object", "properties": {}}, fast_data, serial=False)
        tool_b = ToolDef("data_b", "b", {"type": "object", "properties": {}}, fast_data, serial=False)

        adapter = _ScriptedAdapter(
            [
                Message.assistant(
                    "",
                    tool_calls=[
                        ToolCall("tc1", "data_a", '{"n":1}'),
                        ToolCall("tc2", "data_b", '{"n":2}'),
                    ],
                ),
                Message.assistant("all done"),
            ]
        )
        client = LlmClient(adapter, system_prompt="sys", tools=[tool_a, tool_b])
        res = await ReactLoop.run(client, [Message.user("go")], ReactOptions(max_calls=5))
        assert res.final_message.content == "all done"
        assert res.model_calls == 2
        tool_msg = next(m for m in res.messages if m.role == Role.TOOL)
        assert [r.content for r in tool_msg.iter_tool_results()] == ["ok:1", "ok:2"]

    async def test_serial_tool_forces_entire_batch_sequential(self) -> None:
        trace: list[str] = []

        async def make_handler(label: str):
            async def _h(_args: dict[str, Any]) -> str:
                trace.append(f"start:{label}")
                await asyncio.sleep(0.02)
                trace.append(f"end:{label}")
                return label

            return _h

        tool_data = ToolDef("market_snapshot", "data", {"type": "object", "properties": {}}, await make_handler("data"))
        tool_trade = ToolDef(
            "open_position", "trade", {"type": "object", "properties": {}}, await make_handler("trade"), serial=True
        )
        adapter = _ScriptedAdapter(
            [
                Message.assistant(
                    "",
                    tool_calls=[
                        ToolCall("tc1", "market_snapshot", "{}"),
                        ToolCall("tc2", "open_position", "{}"),
                    ],
                ),
                Message.assistant("finished"),
            ]
        )
        client = LlmClient(adapter, system_prompt="sys", tools=[tool_data, tool_trade])
        res = await ReactLoop.run(client, [Message.user("trade")], ReactOptions(max_calls=5))
        assert res.final_message.content == "finished"
        # Strict non-overlapping sequential order for the ENTIRE batch
        assert trace == ["start:data", "end:data", "start:trade", "end:trade"]

    async def test_stop_when_inbox_drain_streaming_and_limiter(self) -> None:
        asked = False

        async def ask_handler(_args: dict[str, Any]) -> str:
            nonlocal asked
            asked = True
            return '{"shown":true}'

        ask_tool = ToolDef("ask_user", "ask", {"type": "object", "properties": {}}, ask_handler)
        adapter = _ScriptedAdapter(
            [
                Message.assistant("Asking...", tool_calls=[ToolCall("tc1", "ask_user", "{}")]),
                Message.assistant("SHOULD NOT BE CALLED"),
            ]
        )
        inbox_items = [Message.user("[Child report] BTC bullish")]
        tokens: list[str] = []
        client = LlmClient(adapter, system_prompt="sys", tools=[ask_tool])
        res = await ReactLoop.run(
            client,
            [Message.user("start")],
            ReactOptions(
                streaming=True,
                max_calls=5,
                stop_when=lambda: asked,
                inbox=lambda: [inbox_items.pop(0)] if inbox_items else [],
                on_token=lambda text, _call: tokens.append(text),
            ),
        )
        assert res.stopped_reason == "stop_when"
        assert res.model_calls == 1
        assert "".join(tokens) == "Asking..."
        # Inbox message was injected right before model call
        assert any("[Child report]" in m.content for m in adapter.seen_inputs[0])

        # Test ModelCallLimiter max_calls=2: call 1 gets last-call notice, call 2 skips tools with placeholder
        executed: list[str] = []

        async def rec_tool(args: dict[str, Any]) -> str:
            executed.append(str(args))
            return "ok"

        t = ToolDef("ping", "ping", {"type": "object", "properties": {}}, rec_tool)
        lim_adapter = _ScriptedAdapter(
            [
                Message.assistant("", tool_calls=[ToolCall("1", "ping", "{}")]),
                Message.assistant("", tool_calls=[ToolCall("2", "ping", "{}")]),
            ]
        )
        lim_client = LlmClient(lim_adapter, system_prompt="sys", tools=[t])
        lim_res = await ReactLoop.run(
            lim_client,
            [Message.user("loop")],
            ReactOptions(max_calls=2, limiter=ModelCallLimiter(2, "NOT_EXEC", "LAST_CALL_NOTICE")),
        )
        assert lim_res.stopped_reason == "max_calls"
        assert lim_res.model_calls == 2
        assert len(executed) == 1  # call 2 was skipped by limiter
        tool_msgs = [m for m in lim_res.messages if m.role == Role.TOOL]
        assert "LAST_CALL_NOTICE" in tool_msgs[0].iter_tool_results()[0].content
        assert tool_msgs[1].iter_tool_results()[0].content == "NOT_EXEC"

    async def test_deadline_and_cancelled_halt(self) -> None:
        adapter = _ScriptedAdapter([Message.assistant("never")])
        client = LlmClient(adapter, system_prompt="sys")
        res = await ReactLoop.run(client, [Message.user("hi")], ReactOptions(deadline=time.time() - 1.0))
        assert res.stopped_reason == "cancelled"
        assert res.model_calls == 0

    async def test_mid_call_cancellation_ordering_and_pre_first_frame_skip(self) -> None:
        # Case A: Pre-first-frame cancellation during streaming returns cancelled and skips empty history append.
        cancel_pre = asyncio.Event()

        class _PreCancelStreamAdapter(_ScriptedAdapter):
            async def stream(self, messages, options=None, *, cancelled=None):
                self.seen_inputs.append(list(messages))
                cancel_pre.set()
                yield StreamChunk(text_delta="should not be seen")

        seen_msgs: list[Message] = []
        client_pre = LlmClient(_PreCancelStreamAdapter([]), system_prompt="sys")
        res_pre = await ReactLoop.run(
            client_pre,
            [Message.user("hi")],
            ReactOptions(streaming=True, cancelled=cancel_pre, on_message=seen_msgs.append),
        )
        assert res_pre.stopped_reason == "cancelled"
        assert res_pre.model_calls == 1
        assert all(m.role != Role.ASSISTANT for m in res_pre.messages)
        assert seen_msgs == []

        # Case B: Cancellation flipping during model reply (no tool calls) exits "cancelled", not "completed".
        cancel_mid = asyncio.Event()
        stage_called = False

        class _MidCancelBlockingAdapter(_ScriptedAdapter):
            async def call(self, messages, options=None, *, cancelled=None):
                cancel_mid.set()
                return await super().call(messages, options, cancelled=cancelled)

        def _next_stage(_exhausted: bool) -> Message | None:
            nonlocal stage_called
            stage_called = True
            return Message.user("stage 2")

        client_mid = LlmClient(_MidCancelBlockingAdapter([Message.assistant("partial answer")]), system_prompt="sys")
        res_mid = await ReactLoop.run(
            client_mid,
            [Message.user("hi")],
            ReactOptions(streaming=False, cancelled=cancel_mid, stages=_next_stage),
        )
        assert res_mid.stopped_reason == "cancelled"
        assert res_mid.final_message.content == "partial answer"
        assert not stage_called
