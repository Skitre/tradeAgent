"""Tests for /api/ai/llm-endpoints/**, /api/admin/ai-agent/**, NewsEventCollector/NewsTranslator, and /api/ai/quant/**."""

from __future__ import annotations

import base64
import json
import os
from typing import Any

import httpx
import pytest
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
    create_admin_ai_agent_router,
    create_llm_endpoints_router,
)
from wiib_agent.llm.client import ByokModelBuilder
from wiib_agent.news import (
    EconCalendarEventView,
    InMemoryEconCalendarRepository,
    InMemoryNewsEventRepository,
    NewsEventCollector,
    NewsFlashInput,
    NewsTranslator,
    PublicQuantDeps,
    create_public_quant_router,
)
from wiib_common.enums import AiFunctions
from wiib_common.exceptions import register_exception_handlers
from wiib_common.i18n import RequestLangMiddleware
from wiib_common.market.binance_rest import BinanceRestClient


def _mock_llm_transport(seen_requests: list[dict[str, Any]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-5"}, {"id": "gpt-4o"}]})
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append({"url": str(request.url), "body": body})
        # Responses / Gemini SSE for web search probe
        if request.url.path.endswith("/v1/responses"):
            sse = (
                b'data: {"type":"response.output_text.delta","delta":"pong"}\n\n'
                b'data: {"type":"response.completed","response":{"id":"r1","status":"completed"}}\n\n'
            )
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        if ":streamGenerateContent" in str(request.url):
            has_google_search = any("google_search" in t for t in body.get("tools") or [])
            cand: dict[str, Any] = {
                "content": {"parts": [{"text": "BTC news today"}]},
                "finishReason": "STOP",
            }
            if has_google_search:
                cand["groundingMetadata"] = {
                    "webSearchQueries": ["BTC news"],
                    "groundingChunks": [{"web": {"uri": "https://example.com", "title": "Ex"}}],
                }
            sse = f'data: {json.dumps({"candidates": [cand]})}\n\n'.encode()
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        # OpenAI Chat Completions
        content = "pong"
        # Detect news translation request
        msgs = body.get("messages") or []
        if msgs and "Flashes:" in str(msgs[-1].get("content", "")):
            content = json.dumps(
                [
                    {"id": 1001, "title_en": "BTC breaks 100k", "content_en": "Bitcoin rallied past 100k."},
                    {"id": 1002, "title_en": "Long article title", "content_en": "Partial clipped body"},
                ]
            )
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    return httpx.MockTransport(handler)


@pytest.fixture
def test_app():
    seen_llm: list[dict[str, Any]] = []
    http_client = httpx.AsyncClient(transport=_mock_llm_transport(seen_llm))
    secret = base64.b64encode(os.urandom(32)).decode("ascii")
    crypto = ApiKeyCrypto(secret)
    guard = BaseUrlGuard()
    builder = ByokModelBuilder(http_client=http_client)

    ep_repo = InMemoryLlmEndpointRepository()
    ep_service = LlmEndpointService(ep_repo, crypto, guard, model_builder=builder)

    admin_repo = InMemoryAdminRuntimeRepository()
    runtime_mgr = AiAgentRuntimeManager(admin_repo, model_builder=builder, crypto=crypto)

    news_repo = InMemoryNewsEventRepository()
    econ_repo = InMemoryEconCalendarRepository(
        [
            EconCalendarEventView(
                id=1, source_id="tv1", event_time=1_700_000_000_000, country="US", currency="USD", title="US CPI YoY", actual="3.1%", forecast="3.0%", previous="3.2%"
            ),
            EconCalendarEventView(
                id=2, source_id="tv2", event_time=1_700_200_000_000, country="US", currency="USD", title="FOMC Rate Decision", forecast="5.25%", previous="5.25%"
            ),
        ]
    )

    class _FakeNewsCache:
        async def get_flashes(self):
            return [
                NewsFlashInput(1001, "比特币突破10万", "比特币今日突破10万美元。", "https://bb.example/1", "2026-11-27 12:00:00"),
                NewsFlashInput(1002, "超长快讯标题", "长正文" * 400, "https://bb.example/2", "2026-11-27 12:05:00"),
            ]

    class _FakeBlockBeats:
        async def fetch_important(self, page: int, size: int):
            if page == 1:
                return [
                    NewsFlashInput(2001, "补拉快讯1", "内容1", "https://bb.example/2001", "2026-11-27 10:00:00"),
                    NewsFlashInput(2002, "补拉快讯2", "内容2", "https://bb.example/2002", "2026-11-27 10:05:00"),
                ]
            return []

    collector = NewsEventCollector(
        news_cache=_FakeNewsCache(),
        client=_FakeBlockBeats(),
        translator=NewsTranslator(),
        repo=news_repo,
        runtime_manager=runtime_mgr,
    )

    binance_rest = BinanceRestClient()
    binance_rest.weight.record("420")

    app = FastAPI()
    app.add_middleware(RequestLangMiddleware)
    register_exception_handlers(app)
    app.state.llm_endpoint_service = ep_service
    app.state.admin_agent_deps = AdminAgentDeps(
        runtime_manager=runtime_mgr,
        binance_rest=binance_rest,
        backfill_news=collector.backfill,
    )
    app.state.public_quant_deps = PublicQuantDeps(
        news_repo=news_repo,
        econ_repo=econ_repo,
        now_ms=lambda: 1_700_100_000_000,
    )
    app.include_router(create_llm_endpoints_router())
    app.include_router(create_admin_ai_agent_router())
    app.include_router(create_public_quant_router())
    return app, seen_llm, ep_repo, collector, http_client


# ==================== 1. /api/ai/llm-endpoints/** ====================


class TestLlmEndpointsRoutes:
    async def test_crud_default_promotion_bindings_reuse_key_and_probes(self, test_app) -> None:
        app, seen_llm, ep_repo, _collector, http_client = test_app
        headers = {"X-Lang": "en"}

        async with (
            http_client,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
        ):
            # Single-user mode: works directly without satoken
            r_init = await client.get("/api/ai/llm-endpoints")
            assert r_init.status_code == 200
            assert r_init.json()["code"] == 0
            assert r_init.json()["data"] == []

            # Bad scheme still blocked on create
            r_bad_scheme = await client.post(
                "/api/ai/llm-endpoints",
                headers=headers,
                json={
                    "name": "BadScheme",
                    "apiProtocol": "openai",
                    "baseUrl": "file:///etc/passwd",
                    "model": "gpt-5",
                    "apiKey": "sk-bad-1234",
                },
            )
            assert r_bad_scheme.json()["code"] != 0

            # Local Ollama endpoint allowed out-of-the-box under default block_private=False
            r_local = await client.post(
                "/api/ai/llm-endpoints",
                headers=headers,
                json={
                    "name": "Local Ollama",
                    "apiProtocol": "openai",
                    "baseUrl": "http://127.0.0.1:11434/v1",
                    "model": "qwen2.5:14b",
                    "apiKey": "ollama-local-key",
                },
            )
            assert r_local.json()["code"] == 0
            local_id = (await client.get("/api/ai/llm-endpoints", headers=headers)).json()["data"][0]["id"]
            assert (await client.delete(f"/api/ai/llm-endpoints/{local_id}", headers=headers)).json()["code"] == 0

            # Create 1st endpoint -> auto default
            r1 = await client.post(
                "/api/ai/llm-endpoints",
                headers=headers,
                json={
                    "name": "OpenAI Main",
                    "apiProtocol": "openai",
                    "baseUrl": "https://api.openai.com",
                    "model": "gpt-5",
                    "apiKey": "sk-secret-abcd",
                    "webSearch": True,  # normalized to False for openai
                },
            )
            assert r1.json()["code"] == 0

            # Create 2nd endpoint (Gemini Antigravity with webSearch probe!)
            r2 = await client.post(
                "/api/ai/llm-endpoints",
                headers=headers,
                json={
                    "name": "Gemini Anti",
                    "apiProtocol": "gemini",
                    "baseUrl": "https://generativelanguage.googleapis.com",
                    "model": "gemini-2.5-pro",
                    "apiKey": "gem-secret-9999",
                    "webSearch": True,
                    "antigravity": True,
                },
            )
            assert r2.json()["code"] == 0

            listed = (await client.get("/api/ai/llm-endpoints", headers=headers)).json()["data"]
            assert len(listed) == 2
            assert listed[0]["isDefault"] is True
            assert listed[0]["apiKeyTail"] == "abcd"
            assert listed[0]["webSearch"] is False  # normalized
            assert "sk-secret" not in json.dumps(listed)
            assert listed[1]["isDefault"] is False
            assert listed[1]["antigravity"] is True

            ep1_id, ep2_id = listed[0]["id"], listed[1]["id"]

            # Update with blank key on SAME origin succeeds
            r_upd_ok = await client.put(
                f"/api/ai/llm-endpoints/{ep1_id}",
                headers=headers,
                json={
                    "name": "OpenAI Renamed",
                    "apiProtocol": "openai",
                    "baseUrl": "https://api.openai.com:443",
                    "model": "gpt-5",
                    "apiKey": "",
                },
            )
            assert r_upd_ok.json()["code"] == 0

            # Update with blank key on DIFFERENT host rejected!
            r_upd_bad = await client.put(
                f"/api/ai/llm-endpoints/{ep1_id}",
                headers=headers,
                json={
                    "name": "OpenAI Steal",
                    "apiProtocol": "openai",
                    "baseUrl": "https://attacker.example",
                    "model": "gpt-5",
                    "apiKey": "",
                },
            )
            assert r_upd_bad.json()["code"] != 0

            # Bindings CHAT_MAIN and CHAT_LIGHT
            assert (await client.post("/api/ai/llm-endpoints/bindings", headers=headers, json={"purpose": CHAT_MAIN, "endpointId": ep2_id})).json()["code"] == 0
            assert (await client.post("/api/ai/llm-endpoints/bindings", headers=headers, json={"purpose": CHAT_LIGHT, "endpointId": ep1_id})).json()["code"] == 0
            assert (await client.get("/api/ai/llm-endpoints/bindings", headers=headers)).json()["data"] == {
                CHAT_LIGHT: ep1_id,
                CHAT_MAIN: ep2_id,
            }

            # Model discovery & connectivity test with synthetic noop tool
            r_models = await client.post(
                f"/api/ai/llm-endpoints/models?id={ep1_id}",
                headers=headers,
                json={"apiProtocol": "openai", "baseUrl": "https://api.openai.com", "apiKey": ""},
            )
            assert r_models.json()["data"] == ["gpt-4o", "gpt-5"]

            seen_llm.clear()
            r_test = await client.post(
                f"/api/ai/llm-endpoints/test?id={ep1_id}",
                headers=headers,
                json={
                    "name": "OpenAI Renamed",
                    "apiProtocol": "openai",
                    "baseUrl": "https://api.openai.com",
                    "model": "gpt-5",
                    "apiKey": "",
                },
            )
            assert r_test.json()["code"] == 0
            assert any(
                t["function"]["name"] == "noop"
                for req in seen_llm
                for t in req["body"].get("tools", [])
            )

            # Delete default endpoint -> promotes ep2 to default & removes ep1's binding
            assert (await client.delete(f"/api/ai/llm-endpoints/{ep1_id}", headers=headers)).json()["code"] == 0
            after_del = (await client.get("/api/ai/llm-endpoints", headers=headers)).json()["data"]
            assert len(after_del) == 1
            assert after_del[0]["id"] == ep2_id
            assert after_del[0]["isDefault"] is True
            assert (1, ep1_id) in ep_repo.cleared_trader_endpoints
            assert CHAT_LIGHT not in (await client.get("/api/ai/llm-endpoints/bindings", headers=headers)).json()["data"]


# ==================== 2. /api/admin/ai-agent/** & News/Calendar ====================


class TestAdminAndNewsRoutes:
    async def test_admin_runtime_assignment_translation_and_public_routes(self, test_app) -> None:
        app, _seen_llm, _ep_repo, collector, http_client = test_app
        admin_h = {"X-Lang": "en"}

        async with (
            http_client,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
        ):
            # Admin checks Binance weight (single-user mode: require_admin resolves to user_id=1)
            r_w = await client.get("/api/admin/ai-agent/binance-weight", headers=admin_h)
            assert r_w.json()["code"] == 0
            assert r_w.json()["data"]["used"] == 420

            # Admin creates key config
            r_key = await client.post(
                "/api/admin/ai-agent/keys",
                headers=admin_h,
                json={
                    "configName": "Platform OpenAI",
                    "apiKey": "sk-platform-7788",
                    "baseUrl": "https://api.openai.com",
                    "model": "gpt-4o-mini",
                    "apiProtocol": "openai",
                },
            )
            assert r_key.json()["code"] == 0
            cfg_id = r_key.json()["data"]["id"]
            assert r_key.json()["data"]["apiKeyTail"] == "7788"

            # Admin lists models & tests key
            assert (
                await client.post(
                    "/api/admin/ai-agent/keys/models",
                    headers=admin_h,
                    json={"id": cfg_id, "baseUrl": "https://api.openai.com", "apiProtocol": "openai"},
                )
            ).json()["data"] == ["gpt-4o", "gpt-5"]
            assert (
                await client.post(
                    "/api/admin/ai-agent/keys/test",
                    headers=admin_h,
                    json={"id": cfg_id, "baseUrl": "https://api.openai.com", "model": "gpt-4o-mini", "apiProtocol": "openai"},
                )
            ).json()["code"] == 0

            # Assign news-translation -> blocks deleting referenced config
            r_asg = await client.post(
                "/api/admin/ai-agent/assignments",
                headers=admin_h,
                json=[{"functionName": AiFunctions.NEWS_TRANSLATION, "configId": cfg_id}],
            )
            assert r_asg.json()["code"] == 0
            r_del_busy = await client.delete(f"/api/admin/ai-agent/keys/{cfg_id}", headers=admin_h)
            assert r_del_busy.json()["code"] != 0

            # Run NewsEventCollector.collect() -> ingests 2 flashes & translates via assigned platform runtime
            inserted = await collector.collect()
            assert inserted == 2

            # Verify public /api/ai/quant/news returns translated items (and clipped >800 char row has contentEn=None!)
            r_news = await client.get("/api/ai/quant/news")
            items = r_news.json()["data"]
            assert len(items) == 2
            by_title = {item["title"]: item for item in items}
            assert by_title["比特币突破10万"]["titleEn"] == "BTC breaks 100k"
            assert by_title["比特币突破10万"]["contentEn"] == "Bitcoin rallied past 100k."
            assert by_title["超长快讯标题"]["titleEn"] == "Long article title"
            assert by_title["超长快讯标题"]["contentEn"] is None  # CONTENT_CLIP=800 drops partial body translation

            # Admin news backfill
            r_bf = await client.post("/api/admin/ai-agent/news/backfill", headers=admin_h, json={"count": 2})
            assert r_bf.json()["code"] == 0
            assert r_bf.json()["data"] == {"fetched": 2, "inserted": 2, "failed": False}

            # Public econ-calendar routes
            r_cal = await client.get("/api/ai/quant/econ-calendar")
            cal_data = r_cal.json()["data"]
            assert len(cal_data["past"]) == 1
            assert len(cal_data["upcoming"]) == 1

            r_ev = await client.get("/api/ai/quant/econ-calendar/events?from=1699900000000&to=1700300000000")
            assert len(r_ev.json()["data"]) == 2

            r_ser = await client.get("/api/ai/quant/econ-calendar/series?country=US&titles=US%20CPI%20YoY")
            assert len(r_ser.json()["data"]) == 1
            assert r_ser.json()["data"][0]["actual"] == "3.1%"

    async def test_news_collector_handles_concrete_quant_newsflash_callable_plain_content(self) -> None:
        from wiib_quant.clients.feeds import NewsFlash

        repo = InMemoryNewsEventRepository()
        secret = base64.b64encode(os.urandom(32)).decode("ascii")
        runtime_mgr = AiAgentRuntimeManager(InMemoryAdminRuntimeRepository(), crypto=ApiKeyCrypto(secret))

        class _NoopCache:
            async def get_flashes(self):
                return []

        class _NoopClient:
            async def fetch_important(self, page: int, size: int):
                return []

        collector = NewsEventCollector(
            news_cache=_NoopCache(),
            client=_NoopClient(),
            translator=NewsTranslator(),
            repo=repo,
            runtime_manager=runtime_mgr,
        )
        flash = NewsFlash(
            id=9001,
            title="HTML Flash",
            content="<p>BTC &amp; <b>ETH</b> rally</p>",
            url="https://bb.example/9001",
            create_time="2026-11-27 12:30:00",
        )
        inserted = await collector._store([flash])  # type: ignore[list-item]
        assert inserted == 1
        stored = await repo.select_latest(10)
        assert len(stored) == 1
        assert isinstance(stored[0].content, str)
        assert stored[0].content == "BTC &amp; ETH rally"
