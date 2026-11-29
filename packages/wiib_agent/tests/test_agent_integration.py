"""End-to-end integration tests for wired `wiib_agent` (:8082) FastAPI app, bridges, and runtime."""

from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import subprocess
import time
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import httpx
import pytest
import pytest_asyncio

from wiib_agent.app import (
    AgentRuntime,
    CoreLlmClientBridge,
    CoreLlmClientFactory,
    CoreReactLoopBridge,
    CoreToolBuilderBridge,
    QuantMarketDataBridge,
    SimTradeClientBridge,
    create_app,
)
from wiib_agent.app import (
    app as default_app,
)
from wiib_agent.byok import LlmEndpointSaveRequest
from wiib_agent.devices.protocols import (
    LlmMessage,
    MarketDataProviderProtocol,
    ReactLoopOptions,
    SimTradeClientProtocol,
    ToolDef,
)
from wiib_agent.llm import ByokModelBuilder
from wiib_agent.tools import ALL_TOOL_NAMES
from wiib_common.auth import INTERNAL_TOKEN_HEADER
from wiib_common.config import Settings
from wiib_common.enums import AgentLang, ErrorCode
from wiib_common.market.binance_rest import KlineBar
from wiib_common.redis_client import RedisClient
from wiib_quant.indicators.market_data import KlineClosedEvent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest_asyncio.fixture
async def ephemeral_redis() -> AsyncIterator[RedisClient]:
    redis_bin = shutil.which("redis-server")
    if not redis_bin:
        pytest.skip("redis-server binary not installed")
    port = _free_port()
    proc = subprocess.Popen(
        [redis_bin, "--port", str(port), "--save", "", "--appendonly", "no", "--loglevel", "warning"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = RedisClient.from_settings(Settings(REDIS_HOST="127.0.0.1", REDIS_PORT=port))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            if await client.ping():
                break
        except Exception:
            time.sleep(0.05)
    try:
        yield client
    finally:
        await client.close()
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def _test_settings(redis_port: int = 6379, *, block_private: bool = False) -> Settings:
    key_b64 = base64.b64encode(os.urandom(32)).decode("ascii")
    return Settings(
        REDIS_HOST="127.0.0.1",
        REDIS_PORT=redis_port,
        INTERNAL_API_TOKEN="test-internal-secret",
        WIIB_TRADER_KEY_SECRET=key_b64,
        WIIB_TRADER_BASEURL_ALLOWLIST="mock.llm.local",
        WIIB_TRADER_SSRF_BLOCK_PRIVATE=block_private,
    )


def _flatten_routes(router_or_app: Any, prefix: str = "") -> list[tuple[set[str], str]]:
    out: list[tuple[set[str], str]] = []
    for route in getattr(router_or_app, "routes", ()):
        orig = getattr(route, "original_router", None)
        if orig is not None:
            ctx = getattr(route, "include_context", None)
            sub_prefix = prefix + (getattr(ctx, "prefix", "") or "")
            out.extend(_flatten_routes(orig, sub_prefix))
            continue
        methods = getattr(route, "methods", None)
        path = getattr(route, "path", None)
        if not methods or not path:
            continue
        full_path = f"{prefix}{path}" if prefix and not path.startswith(prefix) else path
        out.append(({m for m in methods if m not in ("HEAD", "OPTIONS")}, full_path))
    return out


def _route_set(fastapi_app: Any) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for methods, path in _flatten_routes(fastapi_app):
        for m in methods:
            out.add((m, path))
    return out


def _route_index(fastapi_app: Any, method: str, path: str) -> int:
    for idx, (methods, p) in enumerate(_flatten_routes(fastapi_app)):
        if method in methods and p == path:
            return idx
    raise AssertionError(f"Route not found: {method} {path}")


# ==================== 1. Complete Route Matrix & Collision Guard ====================


def test_complete_agent_and_quant_route_inventory_and_ordering() -> None:
    """Assert EVERY expected agent + quant route is mounted with zero path collisions and no handover routes."""
    assert default_app is not None
    routes = _route_set(default_app)

    # Blue-green handover routes must be completely removed
    handoff_routes = [p for _m, p in routes if p.startswith("/internal/handoff")]
    assert handoff_routes == [], f"Unexpected handover routes still mounted: {handoff_routes}"

    expected: set[tuple[str, str]] = {
        # Health (1)
        ("GET", "/health"),
        # Admin AI Agent (9)
        ("GET", "/api/admin/ai-agent/binance-weight"),
        ("GET", "/api/admin/ai-agent/keys"),
        ("POST", "/api/admin/ai-agent/keys"),
        ("POST", "/api/admin/ai-agent/keys/models"),
        ("POST", "/api/admin/ai-agent/keys/test"),
        ("DELETE", "/api/admin/ai-agent/keys/{config_id}"),
        ("GET", "/api/admin/ai-agent/assignments"),
        ("POST", "/api/admin/ai-agent/assignments"),
        ("POST", "/api/admin/ai-agent/news/backfill"),
        # BYOK LLM Endpoints (9)
        ("GET", "/api/ai/llm-endpoints"),
        ("POST", "/api/ai/llm-endpoints"),
        ("PUT", "/api/ai/llm-endpoints/{endpoint_id}"),
        ("DELETE", "/api/ai/llm-endpoints/{endpoint_id}"),
        ("POST", "/api/ai/llm-endpoints/{endpoint_id}/default"),
        ("GET", "/api/ai/llm-endpoints/bindings"),
        ("POST", "/api/ai/llm-endpoints/bindings"),
        ("POST", "/api/ai/llm-endpoints/models"),
        ("POST", "/api/ai/llm-endpoints/test"),
        # Public Quant News & Calendar (4)
        ("GET", "/api/ai/quant/news"),
        ("GET", "/api/ai/quant/econ-calendar"),
        ("GET", "/api/ai/quant/econ-calendar/events"),
        ("GET", "/api/ai/quant/econ-calendar/series"),
        # Chat Workbench (14)
        ("POST", "/api/ai/workbench/chat"),
        ("POST", "/api/ai/workbench/regenerate"),
        ("POST", "/api/ai/workbench/wake"),
        ("POST", "/api/ai/workbench/cancel"),
        ("POST", "/api/ai/workbench/approve"),
        ("POST", "/api/ai/workbench/pick-trader"),
        ("GET", "/api/ai/workbench/sessions"),
        ("GET", "/api/ai/workbench/busy"),
        ("GET", "/api/ai/workbench/sessions/{session_id}/status"),
        ("GET", "/api/ai/workbench/sessions/{session_id}/messages"),
        ("DELETE", "/api/ai/workbench/sessions/{session_id}"),
        ("DELETE", "/api/ai/workbench/sessions"),
        ("GET", "/api/ai/workbench/prefs"),
        ("PUT", "/api/ai/workbench/prefs"),
        # Prompt Generator (5)
        ("GET", "/api/ai/prompt-gen/session"),
        ("POST", "/api/ai/prompt-gen/start"),
        ("POST", "/api/ai/prompt-gen/reply"),
        ("POST", "/api/ai/prompt-gen/rollback"),
        ("POST", "/api/ai/prompt-gen/cancel"),
        # Replay Coach (1)
        ("POST", "/api/ai/backtest/replay/coach"),
        # Autonomous AI Trader (31)
        ("GET", "/api/ai/trader/mine"),
        ("POST", "/api/ai/trader/prompt-template"),
        ("GET", "/api/ai/trader/default-instructions"),
        ("POST", "/api/ai/trader"),
        ("GET", "/api/ai/trader/arena"),
        ("PUT", "/api/ai/trader/{trader_id}/config"),
        ("POST", "/api/ai/trader/{trader_id}/start"),
        ("POST", "/api/ai/trader/{trader_id}/pause"),
        ("POST", "/api/ai/trader/{trader_id}/reset"),
        ("DELETE", "/api/ai/trader/{trader_id}"),
        ("GET", "/api/ai/trader/{trader_id}"),
        ("GET", "/api/ai/trader/{trader_id}/decisions"),
        ("GET", "/api/ai/trader/{trader_id}/token-usage"),
        ("GET", "/api/ai/trader/{trader_id}/equity-curve"),
        ("GET", "/api/ai/trader/{trader_id}/trades"),
        ("GET", "/api/ai/trader/{trader_id}/ledger"),
        ("GET", "/api/ai/trader/{trader_id}/position-history"),
        ("POST", "/api/ai/trader/{trader_id}/plan/{plan_id}/stale"),
        ("GET", "/api/ai/trader/{trader_id}/experiences"),
        ("POST", "/api/ai/trader/{trader_id}/experience/{eid}/pin"),
        ("POST", "/api/ai/trader/{trader_id}/experience/{eid}/retire"),
        ("POST", "/api/ai/trader/{trader_id}/experience/{eid}/revive"),
        ("DELETE", "/api/ai/trader/{trader_id}/experience/{eid}"),
        ("GET", "/api/ai/trader/{trader_id}/live"),
        ("GET", "/api/ai/trader/{trader_id}/decisions/{decision_id}/trace"),
        ("GET", "/api/ai/trader/{trader_id}/action-panel"),
        ("POST", "/api/ai/trader/{trader_id}/note"),
        ("DELETE", "/api/ai/trader/{trader_id}/note"),
        ("POST", "/api/ai/trader/{trader_id}/wake"),
        ("POST", "/api/ai/trader/{trader_id}/review"),
        ("POST", "/api/ai/trader/{trader_id}/debrief/{position_id}"),
        # Embedded wiib_quant (23: whale 2 + strategies 4 + testnet 8 + backtest 7 + research 2)
        ("GET", "/api/ai/quant/whale/summary"),
        ("GET", "/api/ai/quant/whale/{coin}"),
        ("GET", "/api/ai/strategies/overview"),
        ("GET", "/api/ai/strategies/signals"),
        ("POST", "/api/ai/strategies/{strategy_id}/close"),
        ("POST", "/api/strategy-backtest/fibo"),
        ("GET", "/api/testnet/overview"),
        ("GET", "/api/testnet/trades"),
        ("GET", "/api/testnet/daily-grid"),
        ("GET", "/api/testnet/equity"),
        ("GET", "/api/testnet/fill-stats"),
        ("POST", "/api/testnet/manual/order"),
        ("POST", "/api/testnet/manual/close"),
        ("POST", "/api/testnet/manual/cancel-all"),
        ("POST", "/api/ai/backtest/run"),
        ("GET", "/api/ai/backtest/tasks/{task_id}/status"),
        ("GET", "/api/ai/backtest/tasks/{task_id}/events"),
        ("GET", "/api/ai/backtest/tasks/{task_id}/klines"),
        ("GET", "/api/ai/backtest/tasks/{task_id}/result"),
        ("GET", "/api/ai/backtest/history/coverage"),
        ("GET", "/api/ai/backtest/history/klines"),
        ("POST", "/api/research/eval/run"),
        ("POST", "/api/research/eval/backfill"),
    }

    missing = expected - routes
    assert not missing, f"Missing expected routes: {sorted(missing)}"

    # Verify static paths are mounted BEFORE parameterized catch-all paths (zero collisions!)
    assert _route_index(default_app, "GET", "/api/ai/trader/arena") < _route_index(
        default_app, "GET", "/api/ai/trader/{trader_id}"
    )
    assert _route_index(default_app, "GET", "/api/ai/trader/mine") < _route_index(
        default_app, "GET", "/api/ai/trader/{trader_id}"
    )
    assert _route_index(default_app, "GET", "/api/ai/trader/default-instructions") < _route_index(
        default_app, "GET", "/api/ai/trader/{trader_id}"
    )
    assert _route_index(default_app, "GET", "/api/ai/quant/whale/summary") < _route_index(
        default_app, "GET", "/api/ai/quant/whale/{coin}"
    )
    assert _route_index(default_app, "POST", "/api/ai/llm-endpoints/models") < _route_index(
        default_app, "POST", "/api/ai/llm-endpoints/{endpoint_id}/default"
    )


# ==================== 2. Concrete Core <-> Devices <-> Quant Bridge Wiring ====================


@pytest.mark.asyncio
async def test_concrete_bridges_41_tools_and_real_react_loop(ephemeral_redis: RedisClient) -> None:
    """Verify ToolRegistry 41 tools, protocol satisfaction, and real ByokModelBuilder + ReactLoop tool turn."""
    settings = _test_settings()
    fastapi_app = create_app(
        settings,
        redis=ephemeral_redis,
        connect_db=False,
        start_background_tasks=False,
    )
    rt: AgentRuntime = fastapi_app.state.runtime

    # Protocol compliance checks
    assert isinstance(rt.sim_bridge, SimTradeClientProtocol)
    assert isinstance(rt.market_bridge, MarketDataProviderProtocol)
    assert isinstance(rt.sim_bridge, SimTradeClientBridge)
    assert isinstance(rt.market_bridge, QuantMarketDataBridge)
    assert isinstance(rt.llm_factory, CoreLlmClientFactory)
    assert isinstance(rt.react_loop, CoreReactLoopBridge)
    assert isinstance(rt.tool_builder, CoreToolBuilderBridge)

    # All 41 localized tools present via CoreToolBuilderBridge -> ToolRegistry
    all_tools = rt.tool_builder.all_41_localized_tools(AgentLang.EN)
    assert len(all_tools) == 41
    assert {t.name for t in all_tools} == ALL_TOOL_NAMES

    # Per-device tool counts match upstream architecture
    wb_tools = rt.tool_builder.build_workbench_tools({"user_id": 1, "session_id": "wb-1-x", "lang": AgentLang.EN})
    assert len(wb_tools) == 25  # 13 data + 12 workbench
    assert len(rt.tool_builder.build_delegate_tools("researcher", {"lang": AgentLang.EN})) == 1
    assert len(rt.tool_builder.build_delegate_tools("analyst", {"lang": AgentLang.EN})) == 7
    assert len(rt.tool_builder.build_prompt_gen_tools({"user_id": 1, "lang": AgentLang.EN})) == 8

    # Wire mock HTTP transport into ByokModelBuilder so LlmEndpointService + ReactLoop run end-to-end!
    call_count = 0

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.headers["authorization"] == "Bearer sk-real-byok-key-9999"
        if call_count == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "ping_tool", "arguments": '{"symbol":"BTCUSDT"}'},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "BTC price verified via real ReactLoop."},
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55},
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_openai_handler))
    rt.llm_endpoint_service.model_builder = ByokModelBuilder(http_client=mock_http)
    rt.llm_endpoint_service.guard._resolver = lambda host: ["1.2.3.4"]  # noqa: SLF001

    try:
        err = await rt.llm_endpoint_service.create(
            7,
            LlmEndpointSaveRequest(
                name="Primary",
                api_protocol="openai",
                base_url="https://mock.llm.local/v1",
                api_key="sk-real-byok-key-9999",
                model="gpt-5-mini",
                web_search=False,
            ),
        )
        assert err is None

        ep = await rt.llm_factory.resolve_endpoint(7, purpose="CHAT_MAIN")
        assert ep is not None and ep.model == "gpt-5-mini"

        tool_invoked: list[str] = []

        async def _ping_tool(symbol: str = "") -> str:
            tool_invoked.append(symbol)
            return json.dumps({"symbol": symbol, "price": 65000})

        client = await rt.llm_factory.build_client(
            7,
            endpoint=ep,
            system_prompt="You are a concise analyst.",
            tools=[
                ToolDef(
                    name="ping_tool",
                    description="Returns symbol price",
                    parameters={"type": "object", "properties": {"symbol": {"type": "string"}}},
                    handler=_ping_tool,
                )
            ],
        )
        assert isinstance(client, CoreLlmClientBridge)

        result = await rt.react_loop.run(
            client,
            [LlmMessage.user("Check BTCUSDT")],
            ReactLoopOptions(max_calls=4, streaming=False),
        )
        assert tool_invoked == ["BTCUSDT"]
        assert result.final_text == "BTC price verified via real ReactLoop."
        assert result.usage.model_calls == 2
        assert result.usage.total_tokens == 85
        assert result.cancelled is False
    finally:
        await mock_http.aclose()


# ==================== 3. Lifespan, Single-User Auth, Local BYOK, X-Lang Envelope & Event Fanout ====================


@pytest.mark.asyncio
async def test_app_lifespan_single_user_xlag_and_event_fanout(ephemeral_redis: RedisClient) -> None:
    """Verify lifespan, InternalApiMiddleware, single-user local routes, X-Lang HTTP 200 envelope, and Redis fanout."""
    settings = _test_settings()
    fastapi_app = create_app(
        settings,
        redis=ephemeral_redis,
        connect_db=False,
        start_background_tasks=False,
    )
    rt: AgentRuntime = fastapi_app.state.runtime
    assert rt.base_url_guard.block_private is False
    assert rt.crypto.configured is True
    assert not hasattr(fastapi_app.state, "session_store")

    await rt.startup()
    try:
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health check (directly active, no handover slot/role fields)
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            h = r_health.json()
            assert h == {"status": "ok", "service": "agent", "ready": True}

            # 2. InternalApiMiddleware still guards /internal/** with X-Internal-Token
            r_int_unauth = await client.get("/internal/probe")
            assert r_int_unauth.status_code == 401
            int_headers = {INTERNAL_TOKEN_HEADER: "test-internal-secret"}
            r_int_auth = await client.get("/internal/probe", headers=int_headers)
            # Passes InternalApiMiddleware -> global exception handler returns HTTP 200 Result(code=404)
            assert r_int_auth.status_code == 200 and r_int_auth.json()["code"] == 404

            # 3. X-Lang HTTP 200 Result<T> error localization (en vs zh) on missing BYOK endpoint (2201)
            r_en = await client.post(
                "/api/ai/workbench/chat",
                headers={"X-Lang": "en"},
                json={"message": "Hello BTC"},
            )
            assert r_en.status_code == 200
            body_en = r_en.json()
            assert body_en["code"] == ErrorCode.LLM_CONFIG_MISSING.code

            r_zh = await client.post(
                "/api/ai/workbench/chat",
                headers={"X-Lang": "zh"},
                json={"message": "你好 BTC"},
            )
            assert r_zh.status_code == 200
            body_zh = r_zh.json()
            assert body_zh["code"] == ErrorCode.LLM_CONFIG_MISSING.code
            assert body_en["msg"] != body_zh["msg"]

            # 4. Single-user BYOK routes work directly without satoken & accept local Ollama baseUrl
            r_eps = await client.get("/api/ai/llm-endpoints", headers={"X-Lang": "en"})
            assert r_eps.status_code == 200 and r_eps.json()["code"] == 0
            r_ollama = await client.post(
                "/api/ai/llm-endpoints",
                headers={"X-Lang": "en"},
                json={
                    "name": "Local Ollama",
                    "apiProtocol": "openai",
                    "baseUrl": "http://127.0.0.1:11434/v1",
                    "model": "qwen2.5:14b",
                    "apiKey": "ollama-local-1234",
                },
            )
            assert r_ollama.status_code == 200 and r_ollama.json()["code"] == 0

            # 5. Public & admin endpoints succeed directly in single-user mode
            assert (await client.get("/api/ai/quant/news")).json()["code"] == 0
            assert (await client.get("/api/ai/quant/econ-calendar")).json()["code"] == 0
            assert (await client.get("/api/ai/trader/arena")).json()["code"] == 0
            r_adm_ok = await client.get("/api/admin/ai-agent/binance-weight")
            assert r_adm_ok.json()["code"] == 0 and r_adm_ok.json()["data"]["limit"] == 2400

        # 6. Smoke-test feed:price & KlineClosedEvent fanout handlers directly
        await rt.handle_feed_price_message(
            json.dumps({"type": "futures", "symbol": "BTCUSDT", "price": "65123.5", "ts": int(time.time() * 1000)})
        )
        now_t = int(time.time() * 1000)
        bar = KlineBar(
            open_time=now_t - 300_000,
            open=Decimal("65000"),
            high=Decimal("65200"),
            low=Decimal("64900"),
            close=Decimal("65100"),
            volume=Decimal("100"),
            close_time=now_t - 1,
        )
        await rt._on_kline_closed(KlineClosedEvent(symbol="BTCUSDT", interval="5m", close_time=bar.close_time, bar=bar))  # noqa: SLF001
    finally:
        await rt.shutdown()


# ==================== 4. Concrete Quant/Feed Bridge Parity Regressions (#65) ====================


@pytest.mark.asyncio
async def test_app_concrete_quant_and_feed_bridge_regressions(ephemeral_redis: RedisClient) -> None:
    """Exercise every concrete `app.py` bridge method against real `wiib_quant` & `wiib_feed` contracts."""
    from wiib_agent.trader.models import STATUS_RUNNING, AiTraderRecord
    from wiib_quant.clients.feeds import CrossAssetQuote, EtfFlows, LocalizedFlash, NewsFlash, Stablecoins

    settings = _test_settings()
    fastapi_app = create_app(
        settings,
        redis=ephemeral_redis,
        connect_db=False,
        start_background_tasks=False,
    )
    rt: AgentRuntime = fastapi_app.state.runtime
    assert fastapi_app.state.user_lang_resolver is rt.lang_resolver

    # 1. _build_trader_system_prompt uses @property trader.spec (no TypeError)
    trader = AiTraderRecord(
        id=1,
        user_id=7,
        name="AlphaBot",
        status=STATUS_RUNNING,
        symbols="BTCUSDT",
        interval_code="1h",
        sim_user_id=777,
        alert_enabled=True,
        wake_window=None,
        memory="Rule #1: respect stops",
        custom_prompt="Trade trend pullbacks",
    )
    sys_prompt = rt._build_trader_system_prompt(trader, AgentLang.EN)  # noqa: SLF001
    assert "Rule #1: respect stops" in sys_prompt and "Trade trend pullbacks" in sys_prompt

    # 2. handle_feed_price_message accepts real wiib_feed type="markprice" and drives VolatilitySentinel
    await rt.trader_repo.insert_trader(trader)

    async def _fake_positions(sim_uid: int) -> list[dict[str, Any]]:
        return [{"id": 1, "symbol": "BTCUSDT", "side": "LONG"}] if sim_uid == 777 else []

    rt.sim_bridge.get_all_positions = _fake_positions  # type: ignore[method-assign]
    triggered: list[tuple[int, Any]] = []
    rt.volatility_sentinel._on_trigger = lambda tid, tr: triggered.append((tid, tr))  # noqa: SLF001
    base_ts = int(time.time() * 1000)
    await rt.handle_feed_price_message(
        json.dumps({"type": "markprice", "symbol": "BTCUSDT", "price": "60000", "ts": base_ts})
    )
    await rt.handle_feed_price_message(
        json.dumps({"type": "markprice", "symbol": "BTCUSDT", "price": "60500", "ts": base_ts + 5000})
    )
    assert len(triggered) == 1 and triggered[0][0] == trader.id

    # 3. QuantMarketDataBridge.get_mark_price reads `market:markprice:{symbol}` from Redis
    await ephemeral_redis.set("market:markprice:BTCUSDT", "64321.50")
    assert await rt.market_bridge.get_mark_price("BTCUSDT") == Decimal("64321.50")

    # 4 & 5. calc_indicators -> calc_all(bars) & calc_structure -> compute(bars, Params(...))
    bars = [
        KlineBar(
            open_time=1_700_000_000_000 + i * 3_600_000,
            open=Decimal("60000") + i * 15,
            high=Decimal("60120") + i * 15,
            low=Decimal("59900") + i * 15,
            close=Decimal("60060") + i * 15,
            volume=Decimal("120"),
            close_time=1_700_000_000_000 + (i + 1) * 3_600_000 - 1,
        )
        for i in range(60)
    ]
    ind = rt.market_bridge.calc_indicators(bars)
    assert "ma7" in ind and "rsi14" in ind
    struct = rt.market_bridge.calc_structure(bars, swing_window=6, last_n=20)
    assert "swings" in struct and "range" in struct

    # 6 & 7. get_news_flashes (LocalizedFlash.plain) & search_localized (news_localizer.search)
    flash = NewsFlash(id=10, title="标题", content="<p>正文</p>", url="https://ex.com/10", create_time="2026-01-01 00:00:00")
    loc = LocalizedFlash(id=10, title="Title EN", plain="Body EN", url="https://ex.com/10", create_time="2026-01-01 00:00:00", translated=True)

    async def _fake_flashes() -> list[NewsFlash]:
        return [flash]

    async def _fake_localize(fls: Any, lang: AgentLang) -> list[LocalizedFlash]:
        del fls, lang
        return [loc]

    async def _fake_search(kw: str | None, f_ms: int, t_ms: int, lim: int, lang: AgentLang) -> list[LocalizedFlash]:
        del kw, f_ms, t_ms, lim, lang
        return [loc]

    rt.quant_module.news_cache.get_flashes = _fake_flashes  # type: ignore[method-assign]
    rt.quant_module.news_localizer.localize = _fake_localize  # type: ignore[method-assign]
    rt.quant_module.news_localizer.search = _fake_search  # type: ignore[method-assign]

    news_list = await rt.market_bridge.get_news_flashes(AgentLang.EN)
    assert news_list == [{"title": "Title EN", "plain": "Body EN", "content": "Body EN", "url": "https://ex.com/10", "time": "2026-01-01 00:00:00"}]
    searched = await rt.market_bridge.search_localized(keyword="BTC", from_ms=0, to_ms=10, limit=5, lang=AgentLang.EN)
    assert len(searched) == 1 and searched[0].content == "Body EN"

    # 8. coin_detail -> whale_query_service.coin(coin), plus EtfFlows/Stablecoins/CrossAssetQuote dataclasses
    async def _fake_coin(c: str) -> None:
        assert c == "BTC"
        return None

    async def _fake_etf() -> EtfFlows:
        return EtfFlows("2026-01-01", Decimal("100000"), Decimal("500"), [], {"IBIT": Decimal("200")}, "Farside")

    async def _fake_stable() -> Stablecoins:
        return Stablecoins(total=None, usdt=None, usdc=None)

    async def _fake_cross() -> list[CrossAssetQuote]:
        return [CrossAssetQuote("^GSPC", "S&P 500", Decimal("5800"), Decimal("0.5"), Decimal("1.2"), 1_700_000_000_000)]

    rt.quant_module.whale_query_service.coin = _fake_coin  # type: ignore[method-assign]
    rt.quant_module.fund_flow_service.etf_flows = _fake_etf  # type: ignore[method-assign]
    rt.quant_module.fund_flow_service.stablecoins = _fake_stable  # type: ignore[method-assign]
    rt.quant_module.cross_asset_service.snapshot = _fake_cross  # type: ignore[method-assign]

    assert await rt.market_bridge.coin_detail("BTC") is None
    etf_dict = await rt.market_bridge.etf_flows()
    assert etf_dict is not None and etf_dict["updatedThrough"] == "2026-01-01"
    assert await rt.market_bridge.stablecoins() == {"total": None, "usdt": None, "usdc": None}
    cross_list = await rt.market_bridge.snapshot()
    assert len(cross_list) == 1 and cross_list[0]["symbol"] == "^GSPC"

    # 9. PromptGenService extra_tools_fn provides the 5 TraderQueryToolkit tools when trader is selected
    assert rt.prompt_gen_service._extra_tools_fn is not None  # noqa: SLF001
    pg_extra = rt.prompt_gen_service._extra_tools_fn(7, trader, AgentLang.EN)  # noqa: SLF001
    assert {t.name for t in pg_extra} == {
        "trader_overview",
        "trader_positions",
        "trader_decisions",
        "trader_plans",
        "trader_trades",
    }
