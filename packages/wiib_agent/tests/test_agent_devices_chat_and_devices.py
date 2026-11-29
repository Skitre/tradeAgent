"""Tests for Chat Concurrency (real Redis), HITL ApprovalGate, DeepAnalysis + H+12h Brier, Behavior, ReplayCoach & PromptGen."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
from collections.abc import AsyncIterator, Sequence
from decimal import Decimal
from typing import Any

import pytest

from wiib_agent.chat.child_runs import (
    ApprovalGate,
    ApprovalRegistry,
    ChildRunKind,
    ChildRunRegistry,
    ChildRunStatus,
    DeepAnalysisService,
    InMemoryDeepAnalysisRepository,
    NarrativeVerificationService,
    TraderPickCandidate,
    TraderPickerGate,
    WorkbenchPrefService,
    WorkbenchRunRegistry,
    approval_symbol,
)
from wiib_agent.chat.concurrency import (
    ChatConcurrencyGate,
    ChatContextState,
    ChatOwner,
    ChatTurnRewinder,
    ContextCompactor,
    InMemoryChatContextStore,
    InMemoryChatHistoryService,
)
from wiib_agent.devices.behavior import (
    BehaviorAnalysisReport,
    BehaviorAnalysisService,
    BehaviorAnalysisWorkflow,
    BehaviorDataCollector,
)
from wiib_agent.devices.prompt_gen import (
    KEEP_VERSIONS,
    NOTES_MARK,
    InMemoryPromptGenStore,
    PromptGenFacts,
    PromptGenService,
    split_draft,
)
from wiib_agent.devices.protocols import (
    EndpointConfig,
    KlineBarData,
    LlmMessage,
    LlmResponse,
    LlmStreamChunk,
    ToolCallItem,
    ToolDef,
    ToolResultItem,
    dumps_json,
)
from wiib_agent.devices.replay_coach import (
    MODE_HINT,
    ReplayBar,
    ReplayCoachPrompts,
    ReplayCoachRequest,
    ReplayCoachService,
)
from wiib_agent.trader.models import AiTraderRecord, TraderSpec
from wiib_common.enums import AgentLang, ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.redis_client import RedisClient


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
async def ephemeral_redis() -> AsyncIterator[RedisClient]:
    """Starts a real ephemeral redis-server subprocess on a random localhost port."""
    if shutil.which("redis-server") is None:
        pytest.skip("redis-server not installed")
    port = _free_port()
    proc = subprocess.Popen(
        ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no", "--loglevel", "warning"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = RedisClient.from_url(f"redis://127.0.0.1:{port}/0")
    try:
        for _ in range(50):
            try:
                if await client.ping():
                    break
            except Exception:
                await asyncio.sleep(0.05)
        yield client
    finally:
        await client.close()
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


# ==================== 1. ChatConcurrencyGate against Real Ephemeral Redis ====================


@pytest.mark.asyncio
async def test_chat_concurrency_gate_real_redis_2203_2204_2211(ephemeral_redis: RedisClient) -> None:
    gate = ChatConcurrencyGate(ephemeral_redis, slot="slot-a", global_limit=2)

    # User 1 acquires workbench slot -> Redis key exists
    await gate.acquire_or_throw(1, ChatOwner.WORKBENCH)
    assert await gate.is_busy(1) is True
    assert await ephemeral_redis.get("agent:chat:busy:1") == "WORKBENCH:slot-a"

    # Second concurrent request for user 1 -> 2203 CHAT_ALREADY_RUNNING
    with pytest.raises(BizException) as exc_2203:
        await gate.acquire_or_throw(1, ChatOwner.WORKBENCH)
    assert exc_2203.value.code == ErrorCode.CHAT_ALREADY_RUNNING.code

    # User 2 acquires prompt-gen slot; colliding workbench request gets 2211 PROMPT_GEN_RUNNING
    await gate.acquire_or_throw(2, ChatOwner.PROMPT_GEN)
    with pytest.raises(BizException) as exc_2211:
        await gate.acquire_or_throw(2, ChatOwner.WORKBENCH)
    assert exc_2211.value.code == ErrorCode.PROMPT_GEN_RUNNING.code

    # User 3 hits global_limit=2 -> 2204 CHAT_CAPACITY_FULL (and leaves no leaked Redis key!)
    with pytest.raises(BizException) as exc_2204:
        await gate.acquire_or_throw(3, ChatOwner.WORKBENCH)
    assert exc_2204.value.code == ErrorCode.CHAT_CAPACITY_FULL.code
    assert await ephemeral_redis.get("agent:chat:busy:3") is None

    # Release user 1 & 2 frees Redis keys
    await gate.release(1)
    await gate.release(2)
    assert await gate.is_busy(1) is False
    assert await ephemeral_redis.get("agent:chat:busy:1") is None

    # Stale leftover cleanup for same slot only
    await ephemeral_redis.set("agent:chat:busy:99", "WORKBENCH:slot-a", ex=60)
    await ephemeral_redis.set("agent:chat:busy:100", "WORKBENCH:slot-b", ex=60)
    cleared = await gate.clear_leftovers()
    assert cleared == 1
    assert await ephemeral_redis.get("agent:chat:busy:99") is None
    assert await ephemeral_redis.get("agent:chat:busy:100") is not None


# ==================== 2. ContextCompactor & ChatTurnRewinder ====================


@pytest.mark.asyncio
async def test_compactor_and_rewinder() -> None:
    compactor = ContextCompactor()
    assert compactor.should_compact(100_000, 89_999, []) is False
    assert compactor.should_compact(100_000, 90_000, []) is True

    history_svc = InMemoryChatHistoryService()
    ctx_store = InMemoryChatContextStore()
    rewinder = ChatTurnRewinder(history_svc, ctx_store)

    sid = "wb-1-abc"
    await history_svc.append(sid, 1, "user", "What is BTC trend?")
    ans_id = await history_svc.append(sid, 1, "assistant", "BTC looks strong.")
    assert ans_id is not None

    from wiib_agent.devices.protocols import get_default_prompt_catalog

    prompts = get_default_prompt_catalog()
    enriched = prompts.get(AgentLang.EN, "chat.turn.timeMark", {"time": "2026-11-27 12:00"}) + "\n" + prompts.get(AgentLang.EN, "chat.turn.questionPrefix") + "What is BTC trend?"
    await ctx_store.save(
        sid,
        1,
        ChatContextState(messages=[LlmMessage.user(enriched), LlmMessage.assistant("BTC looks strong.")]),
    )
    rb = await rewinder.rewind(sid, 1)
    assert rb is not None and rb.question == "What is BTC trend?" and rb.answer_id == ans_id
    assert (await ctx_store.load(sid)).messages == []

    # Deferred wake message cannot be rewound
    wake_header = prompts.get(AgentLang.EN, "chat.wake.header")
    await history_svc.append(sid, 1, "assistant", f"{wake_header}\n\nChild finished.")
    assert await rewinder.rewind(sid, 1) is None


# ==================== 3. HITL ApprovalGate + DeepAnalysisService + H+12h Brier Verification ====================


class _ScriptedClient:
    def __init__(self, replies: list[str], *, delay: float = 0.0) -> None:
        self._replies = list(replies)
        self._delay = delay
        self.prompts_seen: list[str] = []

    @property
    def fingerprint(self) -> str:
        return "fp-script"

    @property
    def context_window(self) -> int:
        return 256_000

    @property
    def model_label(self) -> str:
        return "Script · test"

    @property
    def tools(self) -> Sequence[ToolDef]:
        return ()

    async def call(
        self,
        messages: Sequence[LlmMessage],
        *,
        no_cache: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> LlmResponse:
        if self._delay:
            await asyncio.sleep(self._delay)
        self.prompts_seen.append(messages[-1].content)
        return LlmResponse(text=self._replies.pop(0) if self._replies else "")

    async def stream(
        self,
        messages: Sequence[LlmMessage],
        *,
        no_cache: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LlmStreamChunk]:
        if self._delay:
            for _ in range(10):
                if cancel_event is not None and cancel_event.is_set():
                    return
                await asyncio.sleep(self._delay / 10)
        text = self._replies.pop(0) if self._replies else ""
        for ch in [text[: len(text) // 2], text[len(text) // 2 :]]:
            if cancel_event is not None and cancel_event.is_set():
                return
            if ch:
                yield LlmStreamChunk(text=ch)
        yield LlmStreamChunk(done=True)


class _MockMarketData:
    def __init__(self, bars: list[KlineBarData]) -> None:
        self._bars = bars

    async def get_mark_price(self, symbol: str) -> Decimal | None:
        return self._bars[-1].close if self._bars else None

    async def get_quotes(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
        return {}

    async def load_klines(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> list[KlineBarData]:
        return [b for b in self._bars if start_ms <= b.close_time <= end_ms]

    async def get_market_assembly(self, symbol: str) -> dict[str, Any]:
        return {"available": True, "price": "60000", "readings": {"funding": 0.0001}, "iv": "55%"}

    async def get_news_flashes(self, lang: AgentLang) -> list[dict[str, Any]]:
        return [{"title": "ETF inflow", "plain": "+300M"}]


@pytest.mark.asyncio
async def test_hitl_approval_gate_deep_analysis_and_h12_brier_verification() -> None:
    # Symbol normalization
    assert approval_symbol("btc") == "BTCUSDT"
    assert approval_symbol("BTCUSDT") == "BTCUSDT"
    assert approval_symbol("ethusdc") == "ETHUSDT"
    assert approval_symbol("") == "BTCUSDT"

    # ApprovalGate HITL flow
    reg = ApprovalRegistry()
    gate = ApprovalGate(reg, lang=AgentLang.EN)
    sid = "wb-1-hitl"
    reply = LlmMessage.assistant(
        "",
        tool_calls=[
            ToolCallItem("t1", "run_deep_analysis", '{"symbol": "btc"}'),
            ToolCallItem("t2", "market_snapshot", '{"symbol": "BTCUSDT"}'),
        ],
    )
    # 1st attempt intercepted -> paired responses for ALL calls in batch + pending card created
    blocked = gate.intercept(sid, reply)
    assert blocked is not None and len(blocked.tool_results) == 2
    assert "PENDING_APPROVAL" in blocked.tool_results[0].content
    pending = reg.peek_pending(sid)
    assert pending is not None and pending.symbol == "BTCUSDT"

    # Wrong requestId rejected; right requestId approves -> next intercept returns None (allowed!)
    assert reg.approve(sid, "wrong-id") is False
    assert reg.approve(sid, pending.request_id) is True
    assert gate.intercept(sid, reply) is None
    # One-shot consumption: calling again requires fresh approval
    assert gate.intercept(sid, reply) is not None

    # DeepAnalysisService (Bull || Bear -> Judge 3 calls)
    da_repo = InMemoryDeepAnalysisRepository()
    base_t = 1_700_000_000_000
    bar_ms = 300_000
    # Build 250 historical 5m bars with alternating gentle moves, plus H+12h (+144 bars) big +5% bull move
    bars: list[KlineBarData] = []
    px = Decimal("60000")
    for i in range(-300, 150):
        close_t = base_t + i * bar_ms
        if i <= 0:
            # 0.1% oscillation so lower-tercile H12 |log ret| is well below +5%
            delta = Decimal("1.0005") if (i % 6 < 3) else Decimal("0.9995")
            px = (px * delta).quantize(Decimal("0.01"))
            if i == 0:
                px = Decimal("60000")
        elif i == 144:
            px = Decimal("63000")  # +4.88% log return -> BULL!
        bars.append(KlineBarData("BTCUSDT", "5m", close_t - bar_ms + 1, close_t, px, px, px, px))

    market = _MockMarketData(bars)
    da_svc = DeepAnalysisService(da_repo, market_data=market)
    judge_json = json.dumps(
        {
            "narrative": "Bullish momentum supported by ETF inflows",
            "bullPct": 70,
            "rangePct": 20,
            "bearPct": 10,
            "noDirection": False,
            "invalidation": "Close below 58000",
            "judgeReasoning": "Bulls dominate",
        }
    )
    da_client = _ScriptedClient(["Bull case strong", "Bear case weak", judge_json])
    record = await da_svc.run(da_client, "btc", AgentLang.EN, close_time=base_t)
    assert record.id == 1 and record.symbol == "BTCUSDT"
    assert json.loads(record.scenarios_json) == {"bullPct": 70, "rangePct": 20, "bearPct": 10}
    assert len(da_client.prompts_seen) == 3

    # NarrativeVerificationService H+12h verification & Brier score
    verify_svc = NarrativeVerificationService(
        da_repo,
        market,
        range_cut_min_bars=200,
        clock_ms=lambda: base_t + NarrativeVerificationService.HORIZON_MS + 60_000,
    )
    written = await verify_svc.verify_due()
    assert written == 1
    v = da_repo.verifications[record.id]
    assert v.status == "VERIFIED"
    assert v.actual_scenario == "BULL"
    assert v.predicted_scenario == "BULL"
    assert v.scenario_hit is True
    # Brier = (0.7-1)^2 + (0.2-0)^2 + (0.1-0)^2 = 0.09 + 0.04 + 0.01 = 0.14
    assert v.brier is not None and abs(v.brier - 0.14) < 1e-9
    # Idempotent: second run writes 0
    assert await verify_svc.verify_due() == 0


# ==================== 4. ChildRunRegistry, TraderPickerGate & BehaviorAnalysisService ====================


@pytest.mark.asyncio
async def test_child_run_registry_and_trader_picker() -> None:
    ctx = InMemoryChatContextStore()
    run_reg = WorkbenchRunRegistry()
    prefs = WorkbenchPrefService()
    child_reg = ChildRunRegistry(ctx, run_reg, prefs, report_max_chars=20)

    emitted: list[tuple[str, dict[str, Any]]] = []
    run_reg.start("wb-1-s1", lambda ev, data: (emitted.append((ev, data)), True)[1], asyncio.Event())

    # Spawn a child run whose output exceeds 20 chars -> clipped & sets pending=True when no turn inbox attached
    res = await child_reg.spawn(
        session_id="wb-1-s1",
        user_id=1,
        kind=ChildRunKind.DELEGATE,
        label="analyst",
        brief="Check BTC",
        lang=AgentLang.EN,
        body=lambda _r: asyncio.sleep(0.01, result="A" * 50),
    )
    assert res.started and res.run is not None
    await asyncio.sleep(0.05)
    st = child_reg.state("wb-1-s1")
    assert st.pending is True
    assert st.runs[0].status == ChildRunStatus.DONE.value
    saved_ctx = await ctx.load("wb-1-s1")
    assert len(saved_ctx.messages) == 1 and "A" * 20 + "…" in saved_ctx.messages[0].content

    # TraderPickerGate emits trader_pick and resolves when user calls complete()
    picker = TraderPickerGate(run_reg, wait_seconds=2.0)
    t_chosen = AiTraderRecord(id=42, user_id=1, name="Alpha")

    async def _pick() -> AiTraderRecord | None:
        return await picker.pick("wb-1-s1", [TraderPickCandidate(42, "Alpha", "RUNNING", Decimal("5.5"))])

    task = asyncio.create_task(_pick())
    await asyncio.sleep(0.02)
    pick_ev = next(d for ev, d in emitted if ev == "trader_pick")
    assert picker.complete("wb-1-s1", pick_ev["requestId"], t_chosen) is True
    got = await task
    assert got is not None and got.id == 42 and picker.current("wb-1-s1") == 42


@pytest.mark.asyncio
async def test_behavior_analysis_7_calls_cache_and_trend_trim() -> None:
    fetched: list[str] = []

    class _SimBehavior:
        async def fetch_behavior_section(self, user_id: int, endpoint: str) -> str:
            fetched.append(endpoint)
            return dumps_json({"endpoint": endpoint, "uid": user_id})

    valid_report = {
        "overview": {
            "totalAssets": 12000,
            "totalProfitPct": 20.0,
            "distribution": [{"category": "crypto", "value": 12000}],
            "trend": [{"date": "2026-11-26", "totalAssets": 11500}, {"date": "2026-11-27", "totalAssets": 12000}],
        },
        "tradeBehavior": {
            "crypto": {"positionCount": 2, "totalBuyAmount": 5000, "totalSellAmount": 4000, "leverageUsage": "low"},
            "bstock": {"positionCount": 0, "totalBuyAmount": 0, "totalSellAmount": 0},
            "futures": {"realizedPnl": 1500, "orderCount": 10, "direction": "LONG", "avgLeverage": 5, "stopLossRate": 80, "liquidationCount": 0},
            "prediction": {"frequency": 3, "netProfit": 50, "winRate": 66.7, "directionPreference": "UP"},
        },
        "riskProfile": {"riskLevel": "MEDIUM", "bankruptCount": 0, "maxDrawdown": "4%", "bankruptAt": ""},
        "suggestions": ["Keep honoring stops"],
    }

    collector = BehaviorDataCollector(sim_client=_SimBehavior())  # type: ignore[arg-type]
    workflow = BehaviorAnalysisWorkflow(collector)
    svc = BehaviorAnalysisService(workflow)
    client = _ScriptedClient([f"```json\n{json.dumps(valid_report)}\n```"])

    emitted_reports: list[BehaviorAnalysisReport] = []
    trimmed_json = await svc.execute_for_chat(
        10, AgentLang.EN, client, on_report=lambda r: emitted_reports.append(r)
    )
    assert len(fetched) == 7
    assert len(emitted_reports) == 1
    assert emitted_reports[0].overview is not None and len(emitted_reports[0].overview.trend or []) == 2
    # Trimmed LLM JSON omits `overview.trend`
    trimmed = json.loads(trimmed_json)
    assert "trend" not in trimmed["overview"]

    # Second call hits 30m cache -> zero extra collector/LLM calls
    await svc.execute_for_chat(10, AgentLang.EN, client)
    assert len(fetched) == 7


# ==================== 5. ReplayCoach Busy Guard (2205) & Blind Mode ====================


@pytest.mark.asyncio
async def test_replay_coach_blind_prompt_and_2205_busy_guard() -> None:
    prompts = ReplayCoachPrompts()
    req = ReplayCoachRequest(
        mode=MODE_HINT,
        symbol="BTCUSDT",
        interval_min=15,
        blind=True,
        start_at="D1 00:00",
        bars=[ReplayBar(t="D2 14:30", o=60000, h=60200, l=59900, c=60150, v=120)],
        equity=10000.0,
    )
    assert prompts.validate(req, AgentLang.EN) is None
    user_msg = prompts.user(req, AgentLang.EN)
    assert "D2 14:30" in user_msg and "D1 00:00" in user_msg

    class _SlowFactory:
        async def resolve_endpoint(self, user_id: int, *, endpoint_id: int | None = None, purpose: str | None = None) -> EndpointConfig:
            return EndpointConfig(id=1, user_id=user_id, name="Ep", model="m1", is_default=True)

        async def build_client(self, user_id: int, **kwargs: Any) -> _ScriptedClient:
            return _ScriptedClient(["Watch 60200 resistance."], delay=0.15)

        async def test_connection(self, endpoint: EndpointConfig) -> str | None:
            return None

    svc = ReplayCoachService(_SlowFactory())  # type: ignore[arg-type]
    ch1 = await svc.start(7, req)
    # Concurrent second request by same user -> 2205 REPLAY_AI_BUSY
    with pytest.raises(BizException) as exc_busy:
        await svc.start(7, req)
    assert exc_busy.value.code == ErrorCode.REPLAY_AI_BUSY.code

    frames = [f async for f in ch1.iter_frames()]
    assert any("event: token" in f for f in frames)
    assert any("event: done" in f for f in frames)
    assert svc.is_busy(7) is False


# ==================== 6. PromptGenFacts Risk Math, =====NOTES=====, Auto-Shrink & 3-Version Rollback ====================


@pytest.mark.asyncio
async def test_prompt_gen_facts_math_auto_shrink_and_rolling_3_versions() -> None:
    # Exact noise floor: 0.3% * sqrt(intervalMinutes / 15)
    assert PromptGenFacts.noise_stop_pct("15m") == Decimal("0.30")
    assert PromptGenFacts.noise_stop_pct("1h") == Decimal("0.60")
    assert PromptGenFacts.noise_stop_pct("4h") == Decimal("1.20")

    spec = TraderSpec(leverage_min=3, leverage_max=20, margin_pct_max=Decimal("20"))
    rows = PromptGenFacts.risk_table(spec, PromptGenFacts.noise_stop_pct("1h"))
    assert len(rows) == 3
    # conservative 0.5%: stop_at_full = 0.5*100/(20*20) = 0.13%, share_at_noise = 0.5*100/(20*0.60) = 4.17%
    assert rows[0].style == "conservative" and rows[0].stop_at_full == Decimal("0.13") and rows[0].share_at_noise == Decimal("4.17")
    # balanced 1%: stop_at_full = 0.25%, share_at_noise = 8.33%
    assert rows[1].style == "balanced" and rows[1].stop_at_full == Decimal("0.25") and rows[1].share_at_noise == Decimal("8.33")
    # aggressive 2%: stop_at_full = 0.50%, share_at_noise = 16.67%
    assert rows[2].style == "aggressive" and rows[2].stop_at_full == Decimal("0.50") and rows[2].share_at_noise == Decimal("16.67")

    # Required keys: adds "mode" only when trader has existing custom_prompt and not yet drafted
    t_with_prompt = AiTraderRecord(id=1, user_id=5, custom_prompt="Existing rules")
    assert PromptGenFacts.required_keys(t_with_prompt, drafted=False) == [
        "mode", "goal", "style", "holding", "direction", "limits"
    ]
    assert PromptGenFacts.required_keys(t_with_prompt, drafted=True) == [
        "goal", "style", "holding", "direction", "limits"
    ]

    # =====NOTES===== split
    split = split_draft(f"Rule body line 1\n{NOTES_MARK}\nChanged stop loss")
    assert split.body == "Rule body line 1" and split.notes == "Changed stop loss"

    # End-to-end auto-shrink (>4000 chars) + rolling 3-version retention & rollback
    store = InMemoryPromptGenStore()
    writer_outputs = [
        "B" * 4500 + f"\n{NOTES_MARK}\nToo long first pass",
        f"Concise v1 rules\n{NOTES_MARK}\nShrunk to fit",
    ]
    call_idx = 0

    class _PgAgentClient:
        def __init__(self, tools: Sequence[ToolDef], is_writer: bool) -> None:
            self._tools = list(tools)
            self._is_writer = is_writer

        @property
        def fingerprint(self) -> str:
            return "fp-pg"

        @property
        def context_window(self) -> int:
            return 256_000

        @property
        def model_label(self) -> str:
            return "PG · test"

        @property
        def tools(self) -> Sequence[ToolDef]:
            return self._tools

        async def call(self, messages: Sequence[LlmMessage], **kwargs: Any) -> LlmResponse:
            return LlmResponse(text="done")

        async def stream(self, messages: Sequence[LlmMessage], **kwargs: Any) -> AsyncIterator[LlmStreamChunk]:
            nonlocal call_idx
            if self._is_writer:
                txt = writer_outputs.pop(0)
                yield LlmStreamChunk(text=txt, done=True)
                return
            call_idx += 1
            if call_idx == 1:
                yield LlmStreamChunk(
                    tool_calls=[ToolCallItem("w1", "write_draft", '{"brief":"write it","finalVersion":true}')],
                    done=True,
                )
            else:
                yield LlmStreamChunk(text="Draft ready!", done=True)

    class _PgFactory:
        async def resolve_endpoint(self, user_id: int, **kwargs: Any) -> EndpointConfig:
            return EndpointConfig(id=1, user_id=user_id, name="Ep", model="m1", is_default=True)

        async def build_client(self, user_id: int, *, tools: Sequence[ToolDef] = (), **kwargs: Any) -> _PgAgentClient:
            return _PgAgentClient(tools, is_writer=(len(tools) == 0))

        async def test_connection(self, endpoint: EndpointConfig) -> str | None:
            return None

    # Pre-populate session with all 5 required questions answered so write_draft proceeds immediately
    pre_msgs: list[LlmMessage] = [LlmMessage.user("kickoff")]
    for idx, k in enumerate(("goal", "style", "holding", "direction", "limits"), start=1):
        pre_msgs.append(
            LlmMessage.assistant(
                "",
                [ToolCallItem(f"q{idx}", "ask_user", dumps_json({"key": k, "question": k, "recommended": "r", "reason": "r", "options": ["a", "b"]}))],
            )
        )
        pre_msgs.append(LlmMessage.tool([ToolResultItem(f"q{idx}", "ask_user", '{"shown":true}')]))
        pre_msgs.append(LlmMessage.user(f"ans-{k}"))
    await store.open_session(5, 1, None, AgentLang.EN, pre_msgs)

    pg_svc = PromptGenService(_PgFactory(), store=store)  # type: ignore[arg-type]
    ch = await pg_svc.reply(5, "Generate draft now", skip=False)
    frames = [f async for f in ch.iter_frames()]
    assert any("event: draft" in f for f in frames)
    assert any("event: version" in f for f in frames)
    assert any("event: done" in f for f in frames)
    assert len(writer_outputs) == 0  # Auto-shrink pass ran!
    view = await pg_svc.view(5)
    assert len(view.versions) == 1 and view.versions[0].body == "Concise v1 rules" and view.done is True

    # Test rolling KEEP_VERSIONS=3 retention and rollback
    from wiib_agent.devices.prompt_gen import DraftedStep

    for vno in (2, 3, 4):
        await store.save_version(5, DraftedStep(vno, f"Body v{vno}", f"Notes v{vno}", False), AgentLang.EN, pre_msgs)
    versions = await store.list_versions(5)
    assert [v.version_no for v in versions] == [4, 3, 2]
    assert len(versions) == KEEP_VERSIONS

    # Rolling back to evicted v1 -> 2210 PROMPT_GEN_VERSION_NOT_FOUND; v2 succeeds
    with pytest.raises(BizException) as exc_2210:
        await pg_svc.rollback(5, 1)
    assert exc_2210.value.code == ErrorCode.PROMPT_GEN_VERSION_NOT_FOUND.code
    rb_view = await pg_svc.rollback(5, 2)
    assert rb_view.active is True


@pytest.mark.asyncio
async def test_verifier_regressions_call_limit_before_gate_pre_sse_2202_and_live_context() -> None:
    """Regression coverage for verifier audit defects #2, #6, #7."""
    from wiib_agent.chat.concurrency import ContextCompactor, InMemoryChatContextStore
    from wiib_agent.chat.workbench import ChatTurnRunner
    from wiib_agent.devices.protocols import ReactLoopOptions, SimpleReactLoopRunner

    # Defect #2: Call limit fuse MUST run BEFORE tool_gate (Invariant 2), and penultimate gated call gets last_call_notice (Invariant 3)
    gate_invoked = 0

    def _gate(reply: LlmMessage) -> LlmMessage:
        nonlocal gate_invoked
        gate_invoked += 1
        return LlmMessage.tool([ToolResultItem(reply.tool_calls[0].id, reply.tool_calls[0].name, "GATED")])

    class _GateClient:
        fingerprint = "fp-g"
        context_window = 128_000
        model_label = "m"
        tools: Sequence[ToolDef] = ()

        async def call(self, messages: Sequence[LlmMessage], **kwargs: Any) -> LlmResponse:
            return LlmResponse(text="", tool_calls=[ToolCallItem("t1", "run_deep_analysis", '{"symbol":"BTC"}')])

        async def stream(self, messages: Sequence[LlmMessage], **kwargs: Any) -> AsyncIterator[LlmStreamChunk]:
            yield LlmStreamChunk(done=True)

    loop = SimpleReactLoopRunner()
    # max_calls=1 -> on call 1, fuse trips BEFORE gate so gate is NOT called!
    res1 = await loop.run(_GateClient(), [LlmMessage.user("hi")], ReactLoopOptions(max_calls=1, tool_gate=_gate))
    assert res1.hit_call_limit is True and gate_invoked == 0

    # max_calls=2 -> call 1 is penultimate (call_no == max_calls - 1): gated response gets last_call_notice!
    res2 = await loop.run(
        _GateClient(),
        [LlmMessage.user("hi")],
        ReactLoopOptions(max_calls=2, tool_gate=_gate, last_call_notice="LAST_NOTICE"),
    )
    assert gate_invoked == 1
    assert any(m.role == "tool" and "LAST_NOTICE" in m.tool_results[0].content for m in res2.messages)

    # Defect #6: PromptGenService.start() raises pre-SSE BizException(2202) when build_client fails
    class _BrokenFactory:
        async def resolve_endpoint(self, user_id: int, **kwargs: Any) -> EndpointConfig:
            return EndpointConfig(id=1, user_id=user_id, name="Broken", model="m", is_default=True)

        async def build_client(self, user_id: int, **kwargs: Any) -> Any:
            raise RuntimeError("bad decryption key")

        async def test_connection(self, endpoint: EndpointConfig) -> str | None:
            return "bad"

    pg_broken = PromptGenService(_BrokenFactory(), store=InMemoryPromptGenStore())  # type: ignore[arg-type]
    with pytest.raises(BizException) as exc_2202:
        await pg_broken.start(9, 1, None, "en")
    assert exc_2202.value.code == ErrorCode.LLM_CONFIG_INVALID.code

    # Defect #7: ChatTurnRunner intermediate `context` SSE token estimate grows across multi-tool turns
    ctx_store = InMemoryChatContextStore()
    run_reg = WorkbenchRunRegistry()
    prefs = WorkbenchPrefService()
    children = ChildRunRegistry(ctx_store, run_reg, prefs)
    approvals = ApprovalRegistry()
    runner = ChatTurnRunner(ctx_store, children, run_reg, approvals, ContextCompactor())

    call_n = 0

    class _MultiStepClient:
        fingerprint = "fp-ctx"
        context_window = 128_000
        model_label = "m"
        tools = [ToolDef("big_tool", "big", {}, lambda: "Z" * 800)]

        async def call(self, messages: Sequence[LlmMessage], **kwargs: Any) -> LlmResponse:
            return LlmResponse(text="ok")

        async def stream(self, messages: Sequence[LlmMessage], **kwargs: Any) -> AsyncIterator[LlmStreamChunk]:
            nonlocal call_n
            call_n += 1
            if call_n == 1:
                yield LlmStreamChunk(tool_calls=[ToolCallItem("c1", "big_tool", "{}")], done=True)
            else:
                yield LlmStreamChunk(text="Final answer", done=True)

    ctx_events: list[int] = []
    await runner.run(
        client=_MultiStepClient(),
        lang=AgentLang.EN,
        user_id=1,
        session_id="wb-1-ctx",
        enriched_message="Short question",
        intent=None,
        on_token=lambda _t: None,
        on_search=lambda _s: None,
        on_context=lambda c: ctx_events.append(c.tokens),
        cancel_event=asyncio.Event(),
    )
    assert len(ctx_events) >= 2 and ctx_events[1] > ctx_events[0]
