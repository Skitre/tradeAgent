"""FastAPI ASGI REST & SSE route tests for Workbench, Trader, PromptGen, and Replay Coach."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from wiib_agent.chat.routes import create_workbench_router
from wiib_agent.chat.workbench import WorkbenchService
from wiib_agent.devices.prompt_gen import InMemoryPromptGenStore, PromptGenService, create_prompt_gen_router
from wiib_agent.devices.protocols import (
    EndpointConfig,
    LlmMessage,
    LlmResponse,
    LlmStreamChunk,
    SearchEventData,
    SearchSource,
    ToolDef,
    UsageSnapshot,
)
from wiib_agent.devices.replay_coach import ReplayCoachService, create_replay_coach_router
from wiib_agent.learning.experience_ledger import ExperienceLedger, InMemoryExperienceRepository
from wiib_agent.trader.live_hub import TraderLiveHub
from wiib_agent.trader.models import (
    DECISION_STATUS_OK,
    KIND_TRADE,
    AiTraderDecisionRecord,
)
from wiib_agent.trader.routes import create_trader_router
from wiib_agent.trader.service import TraderActionService, TraderService
from wiib_agent.trader.store import InMemoryTraderRepository
from wiib_common.auth import get_current_user_id
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import register_exception_handlers


class _RouteLlmClient:
    def __init__(self, mode: str = "simple") -> None:
        self._mode = mode

    @property
    def fingerprint(self) -> str:
        return "fp-route"

    @property
    def context_window(self) -> int:
        return 256_000

    @property
    def model_label(self) -> str:
        return "Route · gpt"

    @property
    def tools(self) -> Sequence[ToolDef]:
        return ()

    async def call(self, messages: Sequence[LlmMessage], **kwargs: Any) -> LlmResponse:
        return LlmResponse(text="Hello from route")

    async def stream(self, messages: Sequence[LlmMessage], **kwargs: Any) -> AsyncIterator[LlmStreamChunk]:
        if self._mode == "search":
            yield LlmStreamChunk(
                search_event=SearchEventData(
                    phase="searched", query="BTC", sources=[SearchSource(url="https://example.com", title="Ex")]
                )
            )
        yield LlmStreamChunk(text="Streamed ")
        yield LlmStreamChunk(
            text="answer",
            usage=UsageSnapshot(model_calls=1, prompt_tokens=20, completion_tokens=10, total_tokens=30, last_prompt_tokens=20),
            done=True,
        )


class _RouteLlmFactory:
    def __init__(self, *, has_endpoint: bool = True, mode: str = "search") -> None:
        self.has_endpoint = has_endpoint
        self.mode = mode

    async def resolve_endpoint(self, user_id: int, **kwargs: Any) -> EndpointConfig | None:
        if not self.has_endpoint:
            return None
        return EndpointConfig(id=1, user_id=user_id, name="Primary", api_protocol="responses", model="gpt-5", web_search=True, is_default=True)

    async def build_client(self, user_id: int, **kwargs: Any) -> _RouteLlmClient:
        return _RouteLlmClient(self.mode)

    async def test_connection(self, endpoint: EndpointConfig) -> str | None:
        return None


class _RouteSimClient:
    def __init__(self) -> None:
        self._seq = 500

    async def ensure_account(self, username: str, initial_balance: Decimal) -> int:
        self._seq += 1
        return self._seq

    async def delete_account(self, username: str) -> None:
        return None

    async def get_equity(self, sim_user_id: int) -> Decimal:
        return Decimal("10500")

    async def get_all_positions(self, sim_user_id: int) -> list[dict[str, Any]]:
        return []

    async def get_closed_positions(self, sim_user_id: int, limit: int = 200) -> list[dict[str, Any]]:
        return []

    async def get_pending_orders(self, sim_user_id: int, symbol: str | None = None) -> list[dict[str, Any]]:
        return []

    async def get_group_orders(self, sim_user_id: int, order_group: str) -> list[dict[str, Any]]:
        return []

    async def close_position(self, sim_user_id: int, request: dict[str, Any]) -> dict[str, Any]:
        return {}

    async def cancel_order(self, sim_user_id: int, order_id: int) -> dict[str, Any]:
        return {}

    async def set_stop_loss(self, sim_user_id: int, position_id: int, stop_losses: list[dict[str, Any]]) -> None:
        return None

    async def get_ledger(self, sim_user_id: int, before_id: int | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return []

    async def get_position_history(self, sim_user_id: int, page_num: int = 1, page_size: int = 20) -> dict[str, Any]:
        return {"records": [], "total": 0, "size": page_size, "current": page_num, "pages": 0}

    async def fetch_behavior_section(self, user_id: int, endpoint: str) -> str:
        return "{}"


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    ev_name = ""
    for line in body.splitlines():
        if line.startswith("event: "):
            ev_name = line[len("event: ") :].strip()
        elif line.startswith("data: "):
            events.append((ev_name, json.loads(line[len("data: ") :])))
    return events


@pytest.mark.asyncio
async def test_workbench_trader_promptgen_and_replay_routes() -> None:
    app = FastAPI()
    register_exception_handlers(app)

    llm_factory = _RouteLlmFactory()
    sim = _RouteSimClient()
    trader_repo = InMemoryTraderRepository()
    exp_repo = InMemoryExperienceRepository()
    live_hub = TraderLiveHub()
    ledger = ExperienceLedger(exp_repo, trader_repo)
    trader_svc = TraderService(trader_repo, sim, llm_factory, live_hub=live_hub, ledger=ledger)
    action_svc = TraderActionService(trader_svc, trader_repo)
    wb_svc = WorkbenchService(llm_factory)
    pg_svc = PromptGenService(
        llm_factory,
        store=InMemoryPromptGenStore(),
        trader_lookup=trader_svc,
        concurrency_gate=wb_svc.concurrency_gate,
    )
    replay_svc = ReplayCoachService(llm_factory)

    app.include_router(create_workbench_router(wb_svc, trader_service=trader_svc))
    app.include_router(
        create_trader_router(
            trader_service=trader_svc,
            action_service=action_svc,
            live_hub=live_hub,
            ledger=ledger,
            sim_client=sim,
        )
    )
    app.include_router(create_prompt_gen_router(pg_svc))
    app.include_router(create_replay_coach_router(replay_svc))

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # ---- 1. Workbench routes (single-user default user_id=1, no satoken needed) ----
        r_prefs = await client.get("/api/ai/workbench/prefs")
        assert r_prefs.json()["code"] == 0 and r_prefs.json()["data"]["subAgentLimit"] == 3

        r_save = await client.put(
            "/api/ai/workbench/prefs", json={"subAgentsEnabled": True, "subAgentLimit": 99}
        )
        assert r_save.json()["data"]["subAgentLimit"] == 5  # clamped to hard max 5

        # Pre-SSE error 2207 (blank message) returns JSON Result
        r_blank = await client.post("/api/ai/workbench/chat", json={"message": "   "})
        assert r_blank.headers["content-type"].startswith("application/json")
        assert r_blank.json()["code"] == ErrorCode.CHAT_MESSAGE_TOO_LONG.code

        # Pre-SSE error 2208 (/wake with no pending)
        r_wake = await client.post("/api/ai/workbench/wake", json={"sessionId": "wb-1-none"})
        assert r_wake.json()["code"] == ErrorCode.CHAT_NOTHING_PENDING.code

        # Pre-SSE error 2206 (/regenerate on nonexistent session)
        r_regen = await client.post("/api/ai/workbench/regenerate", json={"sessionId": "wb-1-none"})
        assert r_regen.json()["code"] == ErrorCode.CHAT_REGENERATE_UNAVAILABLE.code

        # Pre-SSE error 2201 when user has no BYOK endpoint
        llm_factory.has_endpoint = False
        r_noep = await client.post("/api/ai/workbench/chat", json={"message": "hi"})
        assert r_noep.json()["code"] == ErrorCode.LLM_CONFIG_MISSING.code
        llm_factory.has_endpoint = True

        # Streaming /chat SSE
        r_chat = await client.post("/api/ai/workbench/chat", json={"message": "Analyze BTC"})
        assert r_chat.headers["content-type"].startswith("text/event-stream")
        sse = _parse_sse(r_chat.text)
        ev_names = [e for e, _ in sse]
        assert "session" in ev_names and "token" in ev_names and "search" in ev_names and "context" in ev_names and "done" in ev_names
        sid = next(d["sessionId"] for e, d in sse if e == "session")
        assert sid.startswith("wb-1-")

        # Foreign user isolation guard still enforces ownership
        app.dependency_overrides[get_current_user_id] = lambda: 2
        try:
            r_foreign = await client.get(f"/api/ai/workbench/sessions/{sid}/messages")
            assert r_foreign.json()["code"] != 0
        finally:
            app.dependency_overrides.clear()

        # Owner reads sessions, status, messages, then deletes
        r_sess = await client.get("/api/ai/workbench/sessions")
        assert len(r_sess.json()["data"]) == 1
        r_msgs = await client.get(f"/api/ai/workbench/sessions/{sid}/messages")
        assert len(r_msgs.json()["data"]) == 2
        r_del = await client.delete(f"/api/ai/workbench/sessions/{sid}")
        assert r_del.json()["code"] == 0

        # ---- 2. Trader routes (owner + public arena + trace privacy) ----
        r_create = await client.post(
            "/api/ai/trader",
            json={"name": "Apex", "symbols": "BTCUSDT", "intervalCode": "1h", "wakeWindow": "08:00-22:00"},
        )
        assert r_create.json()["code"] == 0
        tid = r_create.json()["data"]

        # Arena resolves single local user (user_id=1 -> mine=True)
        r_arena = await client.get("/api/ai/trader/arena")
        assert r_arena.json()["code"] == 0 and len(r_arena.json()["data"]) == 1
        assert r_arena.json()["data"][0]["mine"] is True

        # Decision with trace_json -> owner sees trace, non-owner gets null (privacy preserved)
        dec_id = await trader_repo.insert_decision(
            AiTraderDecisionRecord(
                trader_id=tid, round_no=1, wake_time=1_700_000_000_000, kind=KIND_TRADE,
                status=DECISION_STATUS_OK, equity=Decimal("10100"), trace_json='{"v":1,"calls":[]}',
            )
        )
        r_trace_owner = await client.get(f"/api/ai/trader/{tid}/decisions/{dec_id}/trace")
        assert r_trace_owner.json()["data"] == {"v": 1, "calls": []}

        app.dependency_overrides[get_current_user_id] = lambda: 2
        try:
            r_trace_other = await client.get(f"/api/ai/trader/{tid}/decisions/{dec_id}/trace")
            assert r_trace_other.json()["code"] == 0 and r_trace_other.json()["data"] is None

            # Live SSE rejected for non-owner
            r_live_other = await client.get(f"/api/ai/trader/{tid}/live")
            assert r_live_other.json()["code"] == ErrorCode.FORBIDDEN.code
        finally:
            app.dependency_overrides.clear()

        # Action panel + note
        r_note = await client.post(f"/api/ai/trader/{tid}/note", json={"note": "Tight stops", "rounds": 3})
        assert r_note.json()["data"]["ok"] is True
        r_panel = await client.get(f"/api/ai/trader/{tid}/action-panel")
        assert r_panel.json()["data"]["note"] == "Tight stops" and r_panel.json()["data"]["noteRounds"] == 3

        # ---- 3. PromptGen routes (2209 / SSE start / cancel) ----
        r_pg_reply_nosess = await client.post("/api/ai/prompt-gen/reply", json={"text": "hi"})
        assert r_pg_reply_nosess.json()["code"] == ErrorCode.PROMPT_GEN_NO_SESSION.code

        r_pg_start = await client.post(
            "/api/ai/prompt-gen/start", json={"endpointId": 1, "traderId": tid, "outputLang": "en"}
        )
        assert r_pg_start.headers["content-type"].startswith("text/event-stream")
        pg_events = _parse_sse(r_pg_start.text)
        assert any(e == "status" for e, _ in pg_events) and any(e == "done" for e, _ in pg_events)

        r_pg_sess = await client.get("/api/ai/prompt-gen/session")
        assert r_pg_sess.json()["data"]["active"] is True and r_pg_sess.json()["data"]["traderId"] == tid

        # ---- 4. Replay Coach SSE route ----
        r_coach = await client.post(
            "/api/ai/backtest/replay/coach",
            json={
                "mode": "HINT",
                "symbol": "BTCUSDT",
                "intervalMin": 15,
                "blind": True,
                "bars": [{"t": "D1 10:00", "o": 60000, "h": 60100, "l": 59900, "c": 60050, "v": 10}],
            },
        )
        assert r_coach.headers["content-type"].startswith("text/event-stream")
        coach_events = _parse_sse(r_coach.text)
        assert any(e == "token" for e, _ in coach_events) and any(e == "done" for e, _ in coach_events)
