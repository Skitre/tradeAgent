"""Tests for Autonomous AI Trader: TraderSpec, WakeWindow, TraderService, Sentinels, WakeFlows, Runner, LiveHub."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from wiib_agent.devices.protocols import (
    SGT,
    EndpointConfig,
    KlineBarData,
    LlmMessage,
    LlmResponse,
    LlmStreamChunk,
    ToolCallItem,
    ToolDef,
    UsageSnapshot,
)
from wiib_agent.trader.live_hub import TraderLiveHub, WakeTrace
from wiib_agent.trader.models import (
    ACTION_CANCEL_ORDER,
    ACTION_CLOSE,
    ACTION_MOVE_STOP,
    DECISION_STATUS_ERROR,
    DECISION_STATUS_OK,
    DECISION_STATUS_SKIPPED,
    KIND_ALERT,
    KIND_DRAWDOWN,
    KIND_EVENT,
    KIND_PRESET,
    KIND_TRADE,
    KIND_WATCH,
    MAX_NOTE_CHARS,
    MAX_NOTE_ROUNDS,
    MAX_ROUNDS_KEPT,
    STATUS_LIQUIDATED,
    STATUS_PAUSED,
    STATUS_RUNNING,
    WATCH_AT_TIME,
    WATCH_CLOSE_ABOVE,
    WATCH_STATUS_FIRED,
    WATCH_TOUCH_ABOVE,
    WATCH_TOUCH_BELOW,
    AiTraderDecisionRecord,
    AiTraderPlanRecord,
    AiTraderRecord,
    AiTraderWatchRecord,
    TraderSpec,
    TraderUpsertRequest,
    WakeIntervals,
    WakeWindow,
)
from wiib_agent.trader.routes import create_trader_router
from wiib_agent.trader.runner import (
    SingleStageFlow,
    SingleSymbolFlow,
    ThreeStageSearchFlow,
    TraderWakeupRunner,
    TwoStageFlow,
    WakeBrief,
    WakeFlows,
    WakeRound,
    WakeScope,
)
from wiib_agent.trader.sentinels import (
    EquityDropSentinel,
    PresetExecutor,
    TradeEventListener,
    UnreportedEventsStore,
    VolatilitySentinel,
    WatchSentinel,
)
from wiib_agent.trader.service import TraderActionService, TraderPromptAssembler, TraderService
from wiib_agent.trader.store import InMemoryTraderRepository
from wiib_common.enums import AgentLang
from wiib_common.schemas import TradeEvent


class FakeSimClient:
    def __init__(self) -> None:
        self.accounts: dict[str, int] = {}
        self.deleted_accounts: list[str] = []
        self.equities: dict[int, Decimal] = {}
        self.positions: dict[int, list[dict[str, Any]]] = {}
        self.closed_positions: dict[int, list[dict[str, Any]]] = {}
        self.pending_orders: dict[int, list[dict[str, Any]]] = {}
        self.stop_losses_set: list[tuple[int, int, list[dict[str, Any]]]] = []
        self.closed_requests: list[tuple[int, dict[str, Any]]] = []
        self.cancelled_orders: list[tuple[int, int]] = []
        self._seq = 100

    async def ensure_account(self, username: str, initial_balance: Decimal) -> int:
        if username not in self.accounts:
            self._seq += 1
            self.accounts[username] = self._seq
            self.equities[self._seq] = initial_balance
        return self.accounts[username]

    async def delete_account(self, username: str) -> None:
        self.deleted_accounts.append(username)
        self.accounts.pop(username, None)

    async def get_equity(self, sim_user_id: int) -> Decimal:
        return self.equities.get(sim_user_id, Decimal("10000"))

    async def get_all_positions(self, sim_user_id: int) -> list[dict[str, Any]]:
        return list(self.positions.get(sim_user_id, []))

    async def get_closed_positions(self, sim_user_id: int, limit: int = 200) -> list[dict[str, Any]]:
        return list(self.closed_positions.get(sim_user_id, []))[:limit]

    async def get_pending_orders(self, sim_user_id: int, symbol: str | None = None) -> list[dict[str, Any]]:
        orders = list(self.pending_orders.get(sim_user_id, []))
        if symbol is not None:
            orders = [o for o in orders if str(o.get("symbol", "")).upper() == symbol.upper()]
        return orders

    async def get_group_orders(self, sim_user_id: int, order_group: str) -> list[dict[str, Any]]:
        return []

    async def close_position(self, sim_user_id: int, request: dict[str, Any]) -> dict[str, Any]:
        self.closed_requests.append((sim_user_id, request))
        return {"filledPrice": 60500.0, "status": "FILLED"}

    async def cancel_order(self, sim_user_id: int, order_id: int) -> dict[str, Any]:
        self.cancelled_orders.append((sim_user_id, order_id))
        self.pending_orders[sim_user_id] = [
            o for o in self.pending_orders.get(sim_user_id, []) if int(o.get("orderId", -1)) != order_id
        ]
        return {"orderId": order_id, "status": "CANCELLED"}

    async def set_stop_loss(self, sim_user_id: int, position_id: int, stop_losses: list[dict[str, Any]]) -> None:
        self.stop_losses_set.append((sim_user_id, position_id, stop_losses))

    async def get_ledger(self, sim_user_id: int, before_id: int | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return []

    async def get_position_history(self, sim_user_id: int, page_num: int = 1, page_size: int = 20) -> dict[str, Any]:
        return {"records": [], "total": 0, "size": page_size, "current": page_num, "pages": 0}

    async def fetch_behavior_section(self, user_id: int, endpoint: str) -> str:
        return "{}"


class FakeLlmClient:
    def __init__(
        self,
        responses: list[LlmResponse | Exception],
        tools: Sequence[ToolDef] = (),
        *,
        fingerprint: str = "fp-1",
    ) -> None:
        self._responses = list(responses)
        self._tools = list(tools)
        self._fp = fingerprint
        self.calls_made = 0
        self.seen_messages: list[list[LlmMessage]] = []

    @property
    def fingerprint(self) -> str:
        return self._fp

    @property
    def context_window(self) -> int:
        return 256_000

    @property
    def model_label(self) -> str:
        return "Fake · gpt-test"

    @property
    def tools(self) -> Sequence[ToolDef]:
        return self._tools

    async def call(
        self,
        messages: Sequence[LlmMessage],
        *,
        no_cache: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> LlmResponse:
        self.calls_made += 1
        self.seen_messages.append(list(messages))
        item = self._responses.pop(0) if self._responses else LlmResponse(text="OK [BTCUSDT] Hold")
        if isinstance(item, Exception):
            raise item
        return item

    async def stream(
        self,
        messages: Sequence[LlmMessage],
        *,
        no_cache: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LlmStreamChunk]:
        resp = await self.call(messages, no_cache=no_cache, cancel_event=cancel_event)
        if resp.text:
            yield LlmStreamChunk(text=resp.text)
        yield LlmStreamChunk(
            tool_calls=resp.tool_calls,
            usage=resp.usage or UsageSnapshot(model_calls=1, prompt_tokens=10, completion_tokens=5, total_tokens=15),
            done=True,
        )


class FakeLlmFactory:
    def __init__(self, endpoint: EndpointConfig | None = None, client_responses: list[LlmResponse | Exception] | None = None) -> None:
        self.endpoint = endpoint or EndpointConfig(
            id=1, user_id=10, name="Primary", api_protocol="responses", model="gpt-5", web_search=True, is_default=True
        )
        self.client_responses = client_responses if client_responses is not None else [LlmResponse(text="[BTCUSDT] HOLD")]
        self.conn_error: str | None = None

    async def resolve_endpoint(
        self, user_id: int, *, endpoint_id: int | None = None, purpose: str | None = None
    ) -> EndpointConfig | None:
        return self.endpoint

    async def build_client(
        self,
        user_id: int,
        *,
        endpoint: EndpointConfig,
        system_prompt: str,
        tools: Sequence[ToolDef] = (),
        web_search: bool = False,
    ) -> FakeLlmClient:
        return FakeLlmClient(list(self.client_responses), tools=tools)

    async def test_connection(self, endpoint: EndpointConfig) -> str | None:
        return self.conn_error


# ==================== 1. WakeWindow & TraderSpec & TraderService Tests ====================


def test_wake_window_parsing_and_midnight_crossing() -> None:
    w = WakeWindow.parse("21:00-08:30")
    assert w is not None
    assert w.text() == "21:00-08:30"

    def sgt_ms(h: int, m: int) -> int:
        return int(datetime(2026, 11, 27, h, m, tzinfo=SGT).timestamp() * 1000)

    assert w.contains(sgt_ms(21, 0)) is True
    assert w.contains(sgt_ms(23, 55)) is True
    assert w.contains(sgt_ms(0, 0)) is True
    assert w.contains(sgt_ms(8, 30)) is True
    assert w.contains(sgt_ms(8, 35)) is False
    assert w.contains(sgt_ms(14, 0)) is False
    assert w.contains(sgt_ms(20, 55)) is False

    # 1h last boundary inside 21:00-08:30 is 08:00 (09:00 is outside)
    assert w.is_last_boundary(sgt_ms(8, 0), WakeIntervals.MS["1h"]) is True
    assert w.is_last_boundary(sgt_ms(7, 0), WakeIntervals.MS["1h"]) is False

    # Same-day window
    day_w = WakeWindow.parse("09:00-17:00")
    assert day_w is not None
    assert day_w.contains(sgt_ms(9, 0)) is True
    assert day_w.contains(sgt_ms(17, 0)) is True
    assert day_w.contains(sgt_ms(17, 5)) is False

    # Validation errors
    with pytest.raises(ValueError, match="minuteStep"):
        WakeWindow.parse("09:03-17:00")
    with pytest.raises(ValueError, match="sameEnds"):
        WakeWindow.parse("09:00-09:00")
    with pytest.raises(ValueError, match="badTime"):
        WakeWindow.parse("24:00-08:00")
    with pytest.raises(ValueError, match="format"):
        WakeWindow.parse("invalid")


@pytest.mark.asyncio
async def test_trader_service_crud_guardrails_rounds_and_owner_note() -> None:
    repo = InMemoryTraderRepository()
    sim = FakeSimClient()
    llm_factory = FakeLlmFactory()
    svc = TraderService(repo, sim, llm_factory)
    actions = TraderActionService(svc, repo)

    # Guardrail rejections
    bad_lev = TraderUpsertRequest(
        name="T1", symbols="BTCUSDT", interval_code="1h",
        spec=TraderSpec(leverage_min=20, leverage_max=10),
    )
    assert svc.validate_upsert(bad_lev) is not None

    bad_hedge = TraderUpsertRequest(
        name="T1", symbols="BTCUSDT", interval_code="1h",
        spec=TraderSpec(allow_multi_position=False, allow_hedge=True),
    )
    assert svc.validate_upsert(bad_hedge) is not None

    bad_syms = TraderUpsertRequest(name="T1", symbols="BTCUSDT,ETHUSDT,SOLUSDT,XRPUSDT", interval_code="1h")
    assert svc.validate_upsert(bad_syms) is not None

    bad_interval = TraderUpsertRequest(name="T1", symbols="BTCUSDT", interval_code="15m")
    assert svc.validate_upsert(bad_interval) is not None

    bad_prompt = TraderUpsertRequest(name="T1", symbols="BTCUSDT", interval_code="1h", custom_prompt="x" * 4001)
    assert svc.validate_upsert(bad_prompt) is not None

    # Window that never hits a 4h boundary (UTC 4h boundaries in SGT are 00, 04, 08, 12, 16, 20)
    bad_win = TraderUpsertRequest(name="T1", symbols="BTCUSDT", interval_code="4h", wake_window="21:00-23:00")
    assert svc.validate_upsert(bad_win) is not None

    # Create up to 3 traders/user
    ids: list[int] = []
    for i in range(1, 4):
        tid, err = await svc.create(
            10,
            TraderUpsertRequest(
                name=f"Alpha-{i}",
                symbols="BTCUSDT,ETHUSDT",
                interval_code="1h",
                wake_window="21:00-08:30",
                web_search_enabled=True,
            ),
        )
        assert err is None and tid is not None
        ids.append(tid)
        assert f"ai_trader_t{tid}_r1" in sim.accounts

    # 4th trader rejected (max 3/user)
    tid4, err4 = await svc.create(10, TraderUpsertRequest(name="Alpha-4", symbols="BTCUSDT", interval_code="1h"))
    assert tid4 is None and err4 is not None

    # Owner note clamping (500 chars, 24 rounds) + decrement
    res = await actions.save_note(10, ids[0], "A" * 600, 99)
    assert res.ok is True
    t = await repo.get_trader(ids[0])
    assert t is not None and t.owner_note is not None
    assert len(t.owner_note) == MAX_NOTE_CHARS
    assert t.owner_note_rounds == MAX_NOTE_ROUNDS

    # Decrement note down to 0 clears both note and rounds
    await actions.save_note(10, ids[0], "Stay cautious", 2)
    assert await repo.decrement_owner_note(ids[0], "Stay cautious") is True
    t = await repo.get_trader(ids[0])
    assert t is not None and t.owner_note == "Stay cautious" and t.owner_note_rounds == 1
    assert await repo.decrement_owner_note(ids[0], "Stay cautious") is True
    t = await repo.get_trader(ids[0])
    assert t is not None and t.owner_note is None and t.owner_note_rounds == 0

    # Round reset up to MAX_ROUNDS_KEPT + 1 prunes round 1 sim account
    for _ in range(MAX_ROUNDS_KEPT):
        err = await svc.reset(10, ids[0], carry_notes=True)
        assert err is None
    assert f"ai_trader_t{ids[0]}_r1" in sim.deleted_accounts
    assert f"ai_trader_t{ids[0]}_r{MAX_ROUNDS_KEPT + 1}" in sim.accounts


# ==================== 2. VolatilitySentinel (all 8 base thresholds + 0.8x rearm) ====================


@pytest.mark.asyncio
async def test_volatility_sentinel_all_8_thresholds_and_rearm() -> None:
    expected = {
        "BTCUSDT": Decimal("0.6"),
        "BNBUSDT": Decimal("0.6"),
        "ETHUSDT": Decimal("0.7"),
        "SOLUSDT": Decimal("0.9"),
        "DOGEUSDT": Decimal("0.9"),
        "XRPUSDT": Decimal("0.9"),
        "HYPEUSDT": Decimal("1.2"),
        "ZECUSDT": Decimal("1.6"),
    }
    assert VolatilitySentinel.BASE_THRESHOLD_PCT == expected

    repo = InMemoryTraderRepository()
    sim = FakeSimClient()
    events: list[tuple[int, Any]] = []
    sentinel = VolatilitySentinel(repo, sim, on_trigger=lambda tid, trig: events.append((tid, trig)))

    # Verify each of the 8 symbols triggers at exact base threshold * alertThresholdMult
    for idx, (sym, base) in enumerate(expected.items(), start=1):
        sim_uid = 500 + idx
        trader = AiTraderRecord(
            user_id=1,
            name=f"Vol-{sym}",
            status=STATUS_RUNNING,
            symbols=sym,
            sim_user_id=sim_uid,
            alert_enabled=True,
            alert_threshold_mult=Decimal("1.5"),
        )
        await repo.insert_trader(trader)
        sim.positions[sim_uid] = [{"id": idx, "symbol": sym, "side": "LONG"}]

        t0 = 1_700_000_000_000
        await sentinel.on_price_tick(sym, Decimal("100"), at_ms=t0)
        # Just below effective threshold (base * 1.5) -> no trigger
        below_px = Decimal("100") * (Decimal("1") + (base * Decimal("1.4")) / Decimal("100"))
        assert await sentinel.on_price_tick(sym, below_px, at_ms=t0 + 2_000) == []
        # At effective threshold -> fires once
        hit_px = Decimal("100") * (Decimal("1") + (base * Decimal("1.5")) / Decimal("100"))
        fired = await sentinel.on_price_tick(sym, hit_px, at_ms=t0 + 4_000)
        assert len(fired) == 1 and fired[0].kind == KIND_ALERT and fired[0].symbol == sym
        # Still above threshold in same incident -> does NOT refire
        assert await sentinel.on_price_tick(sym, hit_px + Decimal("0.5"), at_ms=t0 + 6_000) == []

    # Verify 0.8x rearm on BTCUSDT after 5m window rolls over
    btc_t0 = 1_700_000_400_000  # > 5m after earlier ticks
    await sentinel.on_price_tick("BTCUSDT", Decimal("100"), at_ms=btc_t0)
    # Move only 0.4% (< 0.8 * 0.6% = 0.48%) -> incident rearmed
    await sentinel.on_price_tick("BTCUSDT", Decimal("100.4"), at_ms=btc_t0 + 2_000)
    # Now jump +1.0% (>= 0.6% * 1.5 = 0.9%) -> fires again!
    refired = await sentinel.on_price_tick("BTCUSDT", Decimal("101.0"), at_ms=btc_t0 + 4_000)
    assert len(refired) == 1


# ==================== 3. WatchSentinel + PresetExecutor + TradeEventListener + EquityDropSentinel ====================


@pytest.mark.asyncio
async def test_watch_sentinel_and_preset_executor() -> None:
    repo = InMemoryTraderRepository()
    sim = FakeSimClient()
    woken: list[tuple[int, Any]] = []

    trader = AiTraderRecord(user_id=1, name="WatchBot", status=STATUS_RUNNING, symbols="BTCUSDT", sim_user_id=201)
    tid = await repo.insert_trader(trader)
    sim.positions[201] = [{"id": 77, "symbol": "BTCUSDT", "side": "LONG", "quantity": 1.0, "markPrice": 62000.0, "stopLossPrice": 59000.0}]
    await repo.insert_plan(
        AiTraderPlanRecord(trader_id=tid, round_no=1, symbol="BTCUSDT", side="LONG", invalidation_condition="break 59k", position_id=77)
    )

    preset = PresetExecutor(repo, sim)
    sentinel = WatchSentinel(repo, preset, on_trigger=lambda t_id, tr: woken.append((t_id, tr)))

    # 1. TOUCH_ABOVE with MOVE_STOP preset -> executes without LLM, records PRESET decision, does NOT wake
    w1 = AiTraderWatchRecord(
        trader_id=tid, round_no=1, symbol="BTCUSDT", for_symbol="BTCUSDT",
        kind=WATCH_TOUCH_ABOVE, level=Decimal("62000"), note="Move SL to breakeven",
        action_json=json.dumps({"type": ACTION_MOVE_STOP, "positionId": 77, "stopLossPrice": 60500}),
    )
    await repo.insert_watch(w1)

    # 2. TOUCH_BELOW plain watch -> fires and wakes LLM
    w2 = AiTraderWatchRecord(
        trader_id=tid, round_no=1, symbol="BTCUSDT", for_symbol="BTCUSDT",
        kind=WATCH_TOUCH_BELOW, level=Decimal("59500"), note="Check breakdown",
    )
    await repo.insert_watch(w2)

    # 3. AT_TIME with CLOSE preset -> executes close, writes PRESET decision, AND wakes LLM
    w3 = AiTraderWatchRecord(
        trader_id=tid, round_no=1, symbol="BTCUSDT", for_symbol="BTCUSDT",
        kind=WATCH_AT_TIME, at_time=2_000_000_000_000, note="Timed exit",
        action_json=json.dumps({"type": ACTION_CLOSE, "positionId": 77, "closePercent": 50}),
    )
    await repo.insert_watch(w3)

    # 4. CLOSE_ABOVE with CANCEL_ORDER preset
    sim.pending_orders[201] = [{"orderId": 888, "symbol": "BTCUSDT", "side": "OPEN_LONG"}]
    w4 = AiTraderWatchRecord(
        trader_id=tid, round_no=1, symbol="BTCUSDT", for_symbol="BTCUSDT",
        kind=WATCH_CLOSE_ABOVE, level=Decimal("63000"), period="1h", note="Cancel chasing limit",
        action_json=json.dumps({"type": ACTION_CANCEL_ORDER, "orderId": 888, "symbol": "BTCUSDT", "side": "LONG"}),
    )
    await repo.insert_watch(w4)
    await sentinel.reload()

    # Hit w1 (MOVE_STOP)
    await sentinel.on_price_tick("BTCUSDT", Decimal("62100"), at_ms=1_900_000_000_000)
    assert len(sim.stop_losses_set) == 1
    assert len(woken) == 0  # successful MOVE_STOP does NOT wake LLM
    w1_db = await repo.get_watch(w1.id)
    assert w1_db is not None and w1_db.status == WATCH_STATUS_FIRED and w1_db.action_ok is True

    # Hit w2 (plain TOUCH_BELOW) -> wakes LLM
    await sentinel.on_price_tick("BTCUSDT", Decimal("59400"), at_ms=1_900_000_005_000)
    assert len(woken) == 1 and woken[0][1].kind == KIND_WATCH

    # Hit w3 (AT_TIME CLOSE) -> closes 50% and wakes LLM
    await sentinel.on_price_tick("BTCUSDT", Decimal("60000"), at_ms=2_000_000_001_000)
    assert len(sim.closed_requests) == 1
    assert len(woken) == 2

    # Hit w4 (CLOSE_ABOVE 1h boundary) -> cancels order without waking
    boundary = 3_600_000 * 500_000
    bar = KlineBarData("BTCUSDT", "5m", boundary - 300_000, boundary - 1, Decimal("62500"), Decimal("63500"), Decimal("62400"), Decimal("63100"))
    close_hits = await sentinel.close_hits("BTCUSDT", boundary - 1, bar)
    assert close_hits == []
    assert sim.cancelled_orders == [(201, 888)]

    # Verify PRESET decision rows written
    preset_rows = [d for d in repo.decisions.values() if d.kind == KIND_PRESET]
    assert len(preset_rows) == 3


@pytest.mark.asyncio
async def test_trade_event_listener_and_equity_drop_sentinel() -> None:
    repo = InMemoryTraderRepository()
    sim = FakeSimClient()
    unreported = UnreportedEventsStore(repo)
    woken: list[tuple[int, Any]] = []

    trader = AiTraderRecord(
        user_id=1, name="EventBot", status=STATUS_RUNNING, symbols="BTCUSDT",
        sim_user_id=301, equity_drop_pct=Decimal("5.0"), equity_peak=Decimal("10000"),
    )
    tid = await repo.insert_trader(trader)
    sim.positions[301] = [{"id": 55, "symbol": "BTCUSDT", "side": "LONG"}]
    now = 1_700_000_600_000

    listener = TradeEventListener(
        repo, sim, unreported, on_trigger=lambda t_id, tr: woken.append((t_id, tr)), clock_ms=lambda: now
    )

    # TAKE_PROFIT never wakes, appends partial TP to unreported_events
    tp_ev = TradeEvent(
        type=TradeEvent.TAKE_PROFIT, user_id=301, position_id=55, symbol="BTCUSDT",
        side="LONG", quantity=Decimal("0.2"), price=Decimal("65000"), at=now - 10_000,
    )
    assert await listener.on_event(tp_ev) == []
    assert len(await unreported.read(tid)) == 1

    # Stale STOP_LOSS (>5m old) ignored
    stale_sl = TradeEvent(
        type=TradeEvent.STOP_LOSS, user_id=301, position_id=55, symbol="BTCUSDT",
        side="LONG", quantity=Decimal("0.8"), price=Decimal("58000"), at=now - 400_000,
    )
    assert await listener.on_event(stale_sl) == []

    # Fresh STOP_LOSS wakes
    fresh_sl = TradeEvent(
        type=TradeEvent.STOP_LOSS, user_id=301, position_id=55, symbol="BTCUSDT",
        side="LONG", quantity=Decimal("0.8"), price=Decimal("58000"), at=now - 5_000,
    )
    fired = await listener.on_event(fresh_sl)
    assert len(fired) == 1 and fired[0].kind == KIND_EVENT

    # EquityDropSentinel: 6% drop triggers DRAWDOWN and resets peak to new equity
    sim.equities[301] = Decimal("9400")
    eq_sentinel = EquityDropSentinel(repo, sim, on_trigger=lambda t_id, tr: woken.append((t_id, tr)), clock_ms=lambda: now)
    dd_hits = await eq_sentinel.check_all(now)
    assert len(dd_hits) == 1 and dd_hits[0].kind == KIND_DRAWDOWN and dd_hits[0].drop_pct == Decimal("6.00")
    t_after = await repo.get_trader(tid)
    assert t_after is not None and t_after.equity_peak == Decimal("9400")


# ==================== 4. WakeFlows, TraderWakeupRunner & TraderLiveHub Tests ====================


@pytest.mark.asyncio
async def test_wake_flows_runner_bustout_auth_pause_and_live_hub_demux() -> None:
    repo = InMemoryTraderRepository()
    sim = FakeSimClient()
    hub = TraderLiveHub()

    # WakeFlows selection & opening_allowed guard
    flows = WakeFlows()
    t_sample = AiTraderRecord(id=1, user_id=10, name="Bot", symbols="BTCUSDT,ETHUSDT", interval_code="1h")
    f1 = flows.choose(WakeBrief(t_sample, WakeScope.book(t_sample), AgentLang.EN, 1_700_000_000_000), web_search=False)
    assert isinstance(f1, SingleStageFlow)
    f2 = flows.choose(
        WakeBrief(t_sample, WakeScope.book(t_sample), AgentLang.EN, 1_700_000_000_000, has_commitments=True),
        web_search=False,
    )
    assert isinstance(f2, TwoStageFlow)
    # Upstream Java TwoStage allows acting on commitments in Stage 1 (no opening lock)
    assert f2.opening_allowed("BTCUSDT") is True
    assert f2.next_stage(budget_exhausted=False, account_snapshot=lambda: "") is not None
    assert f2.opening_allowed("BTCUSDT") is True

    f3 = flows.choose(WakeBrief(t_sample, WakeScope.book(t_sample), AgentLang.EN, 1_700_000_000_000), web_search=True)
    assert isinstance(f3, ThreeStageSearchFlow)
    assert f3.opening_allowed("BTCUSDT") is False
    assert f3.next_stage(budget_exhausted=False, account_snapshot=lambda: "") is not None  # SEARCH
    assert f3.opening_allowed("BTCUSDT") is False
    assert f3.next_stage(budget_exhausted=False, account_snapshot=lambda: "eq=10000") is not None  # DECISION
    assert f3.opening_allowed("BTCUSDT") is True

    fs = flows.choose(
        WakeBrief(t_sample, WakeScope.of(t_sample, "BTCUSDT"), AgentLang.EN, 1_700_000_000_000),
        web_search=False,
    )
    assert isinstance(fs, SingleSymbolFlow)

    # TraderLiveHub multi-run demux + mid-run replay + WakeTrace 2000-char clip (full web_search)
    run_book = hub.begin(1, KIND_TRADE, None, 1000, 900, Decimal("10000"), 0, 0, run_id="run-book")
    run_btc = hub.begin(1, KIND_ALERT, "BTCUSDT", 1005, 900, Decimal("10000"), 1, 0, run_id="run-btc")
    run_book.prompt("sys-book", "inst-book")
    run_book.call_start()
    run_book.token("hello ")
    run_book.call_end("hello world", [ToolCallItem("c1", "klines", "{}"), ToolCallItem("c2", "web_search", "{}")])
    run_book.tool_result("c1", "klines", "X" * 3000)
    run_book.tool_result("c2", "web_search", "W" * 3000)

    captured: list[tuple[str, dict[str, Any]]] = []
    hub.subscribe_sink(1, lambda ev, data: (captured.append((ev, data)), True)[1])
    # Replay includes both active runs tagged with their respective run IDs
    book_events = [(ev, d) for ev, d in captured if d["run"] == "run-book"]
    btc_events = [(ev, d) for ev, d in captured if d["run"] == "run-btc"]
    assert book_events[0][0] == "run_start"
    assert btc_events[0][0] == "run_start"
    tool_res = [d for ev, d in book_events if ev == "tool_result"]
    assert len(tool_res[0]["preview"]) == WakeTrace.PREVIEW_CHARS
    assert len(tool_res[1]["preview"]) == 3000  # web_search is NOT truncated!

    run_book.finish(DECISION_STATUS_OK, None, Decimal("10050"), 120, 1, 50)
    run_book.end(99)
    run_btc.finish(DECISION_STATUS_OK, None, Decimal("10050"), 80, 1, 30)
    run_btc.end(100)

    # Runner tests: <30s SKIPPED, bust-out < 100 USDT -> LIQUIDATED, 401 -> immediate PAUSED
    t = AiTraderRecord(user_id=10, name="RunnerBot", status=STATUS_RUNNING, symbols="BTCUSDT", interval_code="1h", sim_user_id=401)
    tid = await repo.insert_trader(t)
    sim.equities[401] = Decimal("10000")

    boundary = 3_600_000 * 500_000
    # 1. Budget < 30s -> SKIPPED
    late_runner = TraderWakeupRunner(
        repo, sim, FakeLlmFactory(), hub, clock_ms=lambda: boundary + 3_600_000 - 20_000
    )
    skipped = await late_runner.wake(t, boundary, WakeRound(WakeScope.book(t), boundary))
    assert skipped.status == DECISION_STATUS_SKIPPED

    # 2. Immediate pause on HTTP 401
    class AuthError(RuntimeError):
        status_code = 401

    auth_runner = TraderWakeupRunner(
        repo, sim, FakeLlmFactory(client_responses=[AuthError("401 Unauthorized")]), hub, clock_ms=lambda: boundary + 1_000
    )
    err_dec = await auth_runner.wake(t, boundary, WakeRound(WakeScope.book(t), boundary))
    assert err_dec.status == DECISION_STATUS_ERROR
    fresh = await repo.get_trader(tid)
    assert fresh is not None and fresh.status == STATUS_PAUSED

    # 3. Bust-out < 100 USDT -> LIQUIDATED
    await repo.update_trader_fields(tid, {"status": STATUS_RUNNING})
    sim.equities[401] = Decimal("99.50")
    bust_runner = TraderWakeupRunner(repo, sim, FakeLlmFactory(), hub, clock_ms=lambda: boundary + 2_000)
    await bust_runner.wake(t, boundary, WakeRound(WakeScope.book(t), boundary))
    fresh2 = await repo.get_trader(tid)
    assert fresh2 is not None and fresh2.status == STATUS_LIQUIDATED


@pytest.mark.asyncio
async def test_verifier_regressions_unauthorized_unreported_rejected_open_and_preset_stops_step() -> None:
    """Regression coverage for verifier audit defects #1, #3, #4, #5."""
    from wiib_agent.devices.protocols import is_unauthorized_error
    from wiib_agent.llm.types import UpstreamRejectedError

    # Defect #1: Core UpstreamRejectedError(401/403, ...) stores HTTP status on `.status`
    assert (
        is_unauthorized_error(
            UpstreamRejectedError(401, "Anthropic stream error: authentication_error invalid x-api-key")
        )
        is True
    )
    assert is_unauthorized_error(UpstreamRejectedError(403, "permission_error")) is True
    assert is_unauthorized_error(UpstreamRejectedError(500, "internal_server_error")) is False

    # Defect #3 & #4: Whole-book renders symbol events; single-symbol only clears its own symbol's events;
    # rejected open_position logs status='rejected' (does NOT inflate cited_open)
    repo = InMemoryTraderRepository()
    sim = FakeSimClient()
    hub = TraderLiveHub()
    unreported = UnreportedEventsStore(repo)
    trader = AiTraderRecord(
        user_id=2, name="RegBot", status=STATUS_RUNNING, symbols="BTCUSDT,ETHUSDT", sim_user_id=501
    )
    tid = await repo.insert_trader(trader)
    sim.equities[501] = Decimal("10000")
    await unreported.add(
        tid,
        [
            {"symbol": "BTCUSDT", "text": "BTC partial TP\n"},
            {"symbol": "ETHUSDT", "text": "ETH partial TP\n"},
        ],
    )

    citations_seen: list[tuple[set[int], bool]] = []

    class _RegFactory:
        async def resolve_endpoint(self, user_id: int, **kwargs: Any) -> EndpointConfig:
            return EndpointConfig(id=1, user_id=user_id, name="Ep", model="m1", is_default=True)

        async def build_client(self, user_id: int, *, tools: Sequence[ToolDef] = (), **kwargs: Any) -> FakeLlmClient:
            return FakeLlmClient(
                [
                    LlmResponse(
                        text="",
                        tool_calls=[ToolCallItem("tc1", "open_position", '{"symbol":"BTCUSDT"}')],
                    ),
                    LlmResponse(text="[BTCUSDT]\nSkipped opening per #7."),
                ],
                tools=tools,
            )

        async def test_connection(self, endpoint: EndpointConfig) -> str | None:
            return None

    class _RegToolBuilder:
        def build_trader_tools(self, context: Any) -> list[ToolDef]:
            return [
                ToolDef(
                    name="open_position",
                    description="open",
                    parameters={},
                    handler=lambda **kw: "REJECTED: insufficient margin",
                )
            ]

    runner = TraderWakeupRunner(
        repo,
        sim,
        _RegFactory(),  # type: ignore[arg-type]
        hub,
        tool_builder=_RegToolBuilder(),  # type: ignore[arg-type]
        unreported=unreported,
        on_citations=lambda _tid, _rnd, ids, opened: citations_seen.append((set(ids), opened)),
    )

    # Single-symbol round for BTCUSDT must clear ONLY BTCUSDT event, preserving ETHUSDT event!
    btc_rnd = WakeRound(WakeScope.of(trader, "BTCUSDT"), 1_700_000_000_000)
    dec_btc = await runner.wake_triggered(trader, [], btc_rnd)
    actions = json.loads(dec_btc.actions_json or "[]")
    assert actions[0]["status"] == "rejected"
    assert citations_seen == [({7}, False)]  # rejected open_position MUST NOT set opened=True!
    remaining = await unreported.read(tid)
    assert len(remaining) == 1 and remaining[0]["symbol"] == "ETHUSDT"

    # Whole-book round renders & clears remaining symbol-specific ETHUSDT event
    book_rnd = WakeRound(WakeScope.book(trader), 1_700_000_001_000)
    dec_book = await runner.wake_triggered(trader, [], book_rnd)
    assert "ETH partial TP" in (json.loads(dec_book.trace_json or "{}").get("prompt", {}).get("instruction", ""))
    assert await unreported.read(tid) == []

    # Defect #5: PresetExecutor._move_stop checks tightest stop across ALL stopLosses, and _close aligns to stepSize
    sim.positions[501] = [
        {
            "id": 91,
            "symbol": "DOGEUSDT",
            "side": "LONG",
            "quantity": 105,
            "markPrice": 0.25,
            "stopLosses": [{"price": 0.20, "quantity": 50}, {"price": 0.23, "quantity": 55}],
        }
    ]
    preset = PresetExecutor(repo, sim)
    # 0.22 is looser than tightest LONG stop 0.23 -> MUST BE REJECTED!
    w_loose = AiTraderWatchRecord(
        trader_id=tid,
        round_no=1,
        symbol="DOGEUSDT",
        for_symbol="DOGEUSDT",
        kind=WATCH_TOUCH_ABOVE,
        level=Decimal("0.25"),
        note="loose stop",
        action_json=json.dumps({"type": ACTION_MOVE_STOP, "positionId": 91, "stopLossPrice": 0.22}),
    )
    await repo.insert_watch(w_loose)
    wake_on_fail = await preset.execute(w_loose, Decimal("0.25"), 1_700_000_002_000)
    assert wake_on_fail is True and w_loose.action_ok is False

    # Partial close 50% of 105 DOGEUSDT (stepSize=1) -> FLOOR to 52 (not 52.5!)
    w_close = AiTraderWatchRecord(
        trader_id=tid,
        round_no=1,
        symbol="DOGEUSDT",
        for_symbol="DOGEUSDT",
        kind=WATCH_TOUCH_ABOVE,
        level=Decimal("0.25"),
        note="half close",
        action_json=json.dumps({"type": ACTION_CLOSE, "positionId": 91, "closePercent": 50}),
    )
    await repo.insert_watch(w_close)
    await preset.execute(w_close, Decimal("0.25"), 1_700_000_003_000)
    assert sim.closed_requests[-1][1]["quantity"] == 52.0


@pytest.mark.asyncio
async def test_dt_to_ms_iso_plan_reconciliation_trades_and_plan_store_adapter() -> None:
    from datetime import UTC

    from wiib_agent.app import _TraderPlanStoreAdapter
    from wiib_agent.devices.protocols import dt_to_ms, now_ms
    from wiib_agent.trader.models import (
        PLAN_STATUS_CLOSED,
        PLAN_STATUS_LIVE,
        AiTraderDecisionRecord,
        AiTraderPlanRecord,
    )
    from wiib_agent.trader.service import TradeRecordService

    # 1. dt_to_ms handles ISO strings (naive local + Z/offset aware), numeric strings, and datetime
    utc_dt = datetime(2026, 12, 6, 14, 34, 21, tzinfo=UTC)
    assert dt_to_ms("2026-12-06T14:34:21Z") == int(utc_dt.timestamp() * 1000)
    assert dt_to_ms("2026-12-06T22:34:21+08:00") == int(utc_dt.timestamp() * 1000)
    local_dt = datetime(2026, 12, 6, 22, 34, 21)
    assert dt_to_ms("2026-12-06T22:34:21") == int(local_dt.timestamp() * 1000)
    assert dt_to_ms(local_dt) == int(local_dt.timestamp() * 1000)
    assert dt_to_ms("1796568389253") == 1796568389253
    assert dt_to_ms("") == 0
    assert dt_to_ms(None) == 0

    # 2. Plan reconciliation links limit-filled open plans, closes closed plans, and enables /trades debriefable
    repo = InMemoryTraderRepository()
    sim = FakeSimClient()
    trader = AiTraderRecord(user_id=1, name="PlanBot", status=STATUS_RUNNING, symbols="BTCUSDT,ETHUSDT", sim_user_id=601)
    tid = await repo.insert_trader(trader)

    now = now_ms()
    opened_dt = datetime.fromtimestamp((now - 3_600_000) / 1000)
    closed_dt = datetime.fromtimestamp((now - 1_200_000) / 1000)
    open_wake = int(opened_dt.timestamp() * 1000)

    await repo.insert_decision(
        AiTraderDecisionRecord(
            trader_id=tid,
            round_no=1,
            wake_time=open_wake,
            kind=KIND_TRADE,
            status=DECISION_STATUS_OK,
        )
    )
    p_closed = await repo.insert_plan(
        AiTraderPlanRecord(
            trader_id=tid,
            round_no=1,
            symbol="BTCUSDT",
            side="LONG",
            play_type="BREAKOUT",
            invalidation_condition="close < 45500",
            opened_wake_time=open_wake,
            position_id=10,
            status=PLAN_STATUS_LIVE,
        )
    )
    p_limit_open = await repo.insert_plan(
        AiTraderPlanRecord(
            trader_id=tid,
            round_no=1,
            symbol="ETHUSDT",
            side="LONG",
            play_type="PULLBACK",
            invalidation_condition="close < 1400",
            opened_wake_time=open_wake,
            position_id=None,
            status=PLAN_STATUS_LIVE,
        )
    )
    p_cancelled = await repo.insert_plan(
        AiTraderPlanRecord(
            trader_id=tid,
            round_no=1,
            symbol="SOLUSDT",
            side="SHORT",
            play_type="RANGE",
            invalidation_condition="close > 90",
            opened_wake_time=open_wake,
            position_id=None,
            status=PLAN_STATUS_LIVE,
        )
    )

    sim.positions[601] = [{"id": 11, "symbol": "ETHUSDT", "side": "LONG"}]
    sim.closed_positions[601] = [
        {
            "id": 10,
            "symbol": "BTCUSDT",
            "side": "LONG",
            "leverage": 5,
            "entryPrice": 46000,
            "closedPrice": 45500,
            "closedPnl": -50,
            "status": "CLOSED",
            "closedBy": "STOP_LOSS",
            "createdAt": opened_dt.isoformat(),
            "updatedAt": closed_dt.isoformat(),
        }
    ]

    trs = TradeRecordService(repo, sim)
    trades = await trs.closed_trades(trader)
    assert len(trades) == 1
    assert trades[0].position_id == 10
    assert trades[0].close_manner_key == "stopLoss"
    assert trades[0].plan is not None and trades[0].plan.id == p_closed
    assert trades[0].open_decision is not None and trades[0].open_decision.wake_time == open_wake
    assert trades[0].debriefable is True

    # Verify DB plan states after reconciliation
    closed_plan = await repo.get_plan(p_closed)
    assert closed_plan is not None and closed_plan.status == PLAN_STATUS_CLOSED and closed_plan.closed_wake_time is not None
    open_plan = await repo.get_plan(p_limit_open)
    assert open_plan is not None and open_plan.status == PLAN_STATUS_LIVE and open_plan.position_id == 11
    cancelled_plan = await repo.get_plan(p_cancelled)
    assert cancelled_plan is not None and cancelled_plan.status == PLAN_STATUS_CLOSED and cancelled_plan.position_id is None

    # 3. _TraderPlanStoreAdapter.save_plan handles covers_plan=True (revise) and covers_plan=False (close stale LIVE)
    adapter = _TraderPlanStoreAdapter(repo)
    await adapter.save_plan(
        trader_id=tid,
        round_no=1,
        symbol="ETHUSDT",
        side="LONG",
        play_type="PULLBACK",
        signals_used="add on dip",
        invalidation_condition="close < 1400",
        entry_price=Decimal("1418"),
        stop_loss_price=Decimal("1400"),
        take_profits=[],
        opened_wake_time=now,
        position_id=11,
        order_group="grp-eth",
        covers_plan=True,
        lang=AgentLang.ZH,
    )
    live_eth_plans = [p for p in await repo.list_plans(tid, 1, status=PLAN_STATUS_LIVE) if p.symbol == "ETHUSDT"]
    assert len(live_eth_plans) == 1
    assert live_eth_plans[0].revisions_json is not None and "ADD" in live_eth_plans[0].revisions_json

    # New fresh trade (covers_plan=False) closes stale live plan instead of duplicating
    await adapter.save_plan(
        trader_id=tid,
        round_no=1,
        symbol="ETHUSDT",
        side="LONG",
        play_type="BREAKOUT",
        signals_used="new breakout",
        invalidation_condition="close < 1450",
        entry_price=Decimal("1460"),
        stop_loss_price=Decimal("1450"),
        take_profits=[],
        opened_wake_time=now + 1000,
        position_id=12,
        order_group="grp-eth-2",
        covers_plan=False,
        lang=AgentLang.ZH,
    )
    live_eth_plans2 = [p for p in await repo.list_plans(tid, 1, status=PLAN_STATUS_LIVE) if p.symbol == "ETHUSDT"]
    assert len(live_eth_plans2) == 1 and live_eth_plans2[0].position_id == 12
    old_eth = await repo.get_plan(p_limit_open)
    assert old_eth is not None and old_eth.status == PLAN_STATUS_CLOSED

    # 4. TradeEventListener syncs LIMIT_FILLED & STOP_LOSS plans
    sim.positions[601] = []
    listener = TradeEventListener(repo, sim, UnreportedEventsStore(repo), clock_ms=lambda: now + 2000)
    await listener.on_event(
        TradeEvent(
            type=TradeEvent.STOP_LOSS,
            user_id=601,
            position_id=12,
            symbol="ETHUSDT",
            side="LONG",
            quantity=Decimal("1"),
            price=Decimal("1449"),
            at=now + 2000,
        )
    )
    eth12 = await repo.get_plan_by_position(tid, 1, 12)
    assert eth12 is not None and eth12.status == PLAN_STATUS_CLOSED


def _assert_no_unresolved_vars(text: str) -> None:
    assert not re.search(r"\{\{\w+\}\}", text), f"Unresolved template variable in: {text[:200]}"


def test_trader_prompt_assembler_template_preview_and_defaults() -> None:
    assembler = TraderPromptAssembler()

    zh_default = assembler.default_instructions(AgentLang.ZH)
    en_default = assembler.default_instructions(AgentLang.EN)
    assert "【目标】" in zh_default and "【偏好】" in zh_default
    assert "[Goal]" in en_default and "[Preferences]" in en_default

    spec_single = TraderSpec(
        leverage_min=5,
        leverage_max=20,
        margin_pct_max=Decimal("25.00"),
        allow_multi_position=False,
        allow_hedge=False,
    )
    spec_multi = TraderSpec(
        leverage_min=10,
        leverage_max=50,
        margin_pct_max=Decimal("10.50"),
        allow_multi_position=True,
        allow_hedge=True,
    )

    for lang in (AgentLang.ZH, AgentLang.EN):
        preview_all_day = assembler.template_preview(lang, "1h", "BTCUSDT,ETHUSDT", spec_single, None)
        _assert_no_unresolved_vars(preview_all_day)
        assert "Interval=" not in preview_all_day
        assert "5" in preview_all_day and "20" in preview_all_day
        assert "25%" in preview_all_day and "25.00%" not in preview_all_day
        assert "[BTCUSDT]" in preview_all_day and "[ETHUSDT]" in preview_all_day
        if lang == AgentLang.ZH:
            assert "1h K线收盘" in preview_all_day
            assert "全账户同时只能有一个仓位" in preview_all_day
            assert "同一个币不能同时做多做空" in preview_all_day
            assert "[BTCUSDT]\n判断：" in preview_all_day
            assert "等待：" in preview_all_day
            assert "[ETHUSDT]\n判断：…（同上格式）" in preview_all_day
        else:
            assert "close of every 1h candle, your regular check-in" in preview_all_day
            assert "hold only one position at a time" in preview_all_day
            assert "cannot be long and short the same symbol" in preview_all_day
            assert "[BTCUSDT]\nJudgement:" in preview_all_day
            assert "Waiting:" in preview_all_day
            assert "[ETHUSDT]\nJudgement: ... (same format as above)" in preview_all_day

        preview_win = assembler.template_preview(lang, "4h", "BTCUSDT,ETHUSDT", spec_multi, "09:00-23:00")
        _assert_no_unresolved_vars(preview_win)
        assert "09:00-23:00" in preview_win
        assert "10.5%" in preview_win and "10.50%" not in preview_win
        if lang == AgentLang.ZH:
            assert "可同时持有多个仓位" in preview_win
            assert "允许同一个币多空双开" in preview_win
        else:
            assert "hold several positions at once" in preview_win
            assert "Long and short on the same symbol at the same time is allowed" in preview_win


def test_trader_prompt_assembler_five_layer_assemble() -> None:
    assembler = TraderPromptAssembler()
    trader = AiTraderRecord(
        id=1,
        user_id=1,
        name="Alpha",
        llm_endpoint_id=1,
        symbols="BTCUSDT,ETHUSDT",
        interval_code="1h",
        leverage_min=5,
        leverage_max=15,
        margin_pct_max=Decimal("20.00"),
        allow_multi_position=True,
        allow_hedge=False,
        wake_window="09:00-23:00",
        custom_prompt="Follow trend cleanly.",
        memory="[EXPERIENCE LEDGER]\n#1 rule | trend filter | followed in 3 trades",
        learned_restriction_hold=True,
    )

    en_prompt = assembler.assemble(trader, AgentLang.EN)
    _assert_no_unresolved_vars(en_prompt)
    layers = [
        "Tradable symbols: BTCUSDT,ETHUSDT.",
        "————— Experience ledger",
        "allows you to use that kind as your reason to stay flat",
        "[EXPERIENCE LEDGER]",
        "————— Your owner's trading instructions",
        "(The section below was written by your owner",
        "Follow trend cleanly.",
        "————— Fixed closing format",
        "[BTCUSDT]\nJudgement:",
        "[ETHUSDT]\nJudgement: ... (same format as above)",
        "Output language: English.",
    ]
    positions = [en_prompt.index(marker) for marker in layers]
    assert positions == sorted(positions)
    assert en_prompt.endswith("Output language: English.")

    # When learned_restriction_hold=False -> ledgerHoldDenied
    trader.learned_restriction_hold = False
    zh_prompt_denied = assembler.assemble(trader, AgentLang.ZH)
    _assert_no_unresolved_vars(zh_prompt_denied)
    assert "这一类不能单独当作不开仓的理由" in zh_prompt_denied
    assert "输出语言：中文。" in zh_prompt_denied

    # Empty custom prompt -> customPrompt header + customPromptEmpty (no ownerWritten), plain memory skips hold guidance
    trader.custom_prompt = "   "
    trader.memory = "Plain summary note without ledger header."
    en_plain = assembler.assemble(trader, AgentLang.EN)
    _assert_no_unresolved_vars(en_plain)
    assert "————— Your owner's trading instructions" in en_plain
    assert "(Your owner wrote no instructions:" in en_plain
    assert "(The section below was written by your owner" not in en_plain
    assert "allows you to use that kind as your reason to stay flat" not in en_plain
    assert "cannot by itself be your reason to stay flat" not in en_plain


@pytest.mark.asyncio
async def test_trader_prompt_routes_return_full_template_and_default_instructions() -> None:
    assembler = TraderPromptAssembler()
    app = FastAPI()
    app.include_router(create_trader_router(prompt_assembler=assembler))

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_tpl = await client.post(
            "/api/ai/trader/prompt-template",
            json={
                "symbols": "BTCUSDT,ETHUSDT",
                "intervalCode": "1h",
                "wakeWindow": "09:00-23:00",
                "spec": {
                    "leverageMin": 5,
                    "leverageMax": 20,
                    "marginPctMax": 25.00,
                    "allowMultiPosition": False,
                    "allowHedge": False,
                },
            },
        )
        assert r_tpl.status_code == 200
        body_tpl = r_tpl.json()
        assert body_tpl["code"] == 0
        expected_tpl = assembler.template_preview(
            AgentLang.ZH,
            "1h",
            "BTCUSDT,ETHUSDT",
            TraderSpec(
                leverage_min=5,
                leverage_max=20,
                margin_pct_max=Decimal("25.00"),
                allow_multi_position=False,
                allow_hedge=False,
            ),
            "09:00-23:00",
        )
        assert body_tpl["data"] == expected_tpl
        assert "Interval=" not in body_tpl["data"]

        r_def = await client.get("/api/ai/trader/default-instructions")
        assert r_def.status_code == 200
        body_def = r_def.json()
        assert body_def["code"] == 0
        assert body_def["data"] == assembler.default_instructions(AgentLang.ZH)


def test_wake_account_state_and_decision_text() -> None:
    from wiib_agent.devices.protocols import get_default_prompt_catalog
    from wiib_agent.trader.wake_context import DecisionText, MarketWindow, WakeAccountState

    prompts = get_default_prompt_catalog()
    wake_time = 1_700_003_600_000
    opened_ms = wake_time - 3_600_000 * 5  # 5 hours ago

    plan_btc = AiTraderPlanRecord(
        id=1,
        trader_id=1,
        round_no=1,
        symbol="BTCUSDT",
        side="LONG",
        play_type="BREAKOUT",
        signals_used="1h range break",
        invalidation_condition="close < 58000",
        entry_price=Decimal("60000"),
        stop_loss_price=Decimal("58000"),
        take_profits_json=json.dumps([{"price": 64000, "closePercent": 50}]),
        revisions_json=json.dumps([{"time": opened_ms + 3_600_000, "type": "MOVE_STOP", "reason": "lock"}]),
        entries_json=json.dumps([{"limitPrice": 60000, "quantity": 0.5, "status": "FILLED", "add": False}]),
        opened_wake_time=opened_ms,
        position_id=11,
    )
    plan_eth = AiTraderPlanRecord(
        id=2,
        trader_id=1,
        round_no=1,
        symbol="ETHUSDT",
        side="SHORT",
        play_type="PULLBACK",
        invalidation_condition="close > 3200",
        entries_json=json.dumps([{"limitPrice": 3100, "quantity": 2.0, "status": "PENDING", "add": False}]),
        opened_wake_time=opened_ms,
        stale=False,
    )

    positions = [
        {
            "id": 11,
            "symbol": "BTCUSDT",
            "side": "LONG",
            "quantity": 0.5,
            "leverage": 10,
            "entryPrice": 60000,
            "markPrice": 62000,
            "liquidationPrice": 54500,
            "unrealizedPnl": 1000,
            "stopLosses": [{"price": 59000, "quantity": 0.5}],
            "takeProfits": [{"price": 64000, "quantity": 0.25}],
            "createdAt": opened_ms,
        }
    ]
    pending = [
        {
            "orderId": 201,
            "symbol": "ETHUSDT",
            "orderSide": "OPEN_SHORT",
            "quantity": 2.0,
            "limitPrice": 3100,
            "leverage": 5,
            "stopLosses": [{"price": 3200, "quantity": 2.0}],
            "takeProfits": [],
            "createdAt": opened_ms,
        }
    ]
    paths = {
        11: MarketWindow(
            from_ms=wake_time - 300_000 * 6,
            to_ms=wake_time,
            open=Decimal("60500"),
            high=Decimal("62300"),
            high_at=wake_time - 600_000,
            low=Decimal("60100"),
            low_at=wake_time - 1_500_000,
            close=Decimal("62000"),
            change_pct=Decimal("2.48"),
        )
    }
    raw_json = WakeAccountState.account_state_json(
        prompts,
        AgentLang.EN,
        lambda _s: True,
        Decimal("10000"),
        positions,
        pending,
        [plan_btc, plan_eth],
        wake_time,
        paths,
    )
    state = json.loads(raw_json)
    assert state["equity"] == 10000.0
    assert re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", state["nowSingapore"])
    assert state["lossAtAllStopsPctOfEquity"] == 5.0
    assert state["lossIfPendingFillPctOfEquity"] == 2.0
    pos_out = state["positions"][0]
    assert pos_out["unrealizedR"] == 1.0
    assert pos_out["stopDistancePct"] == 4.84
    assert pos_out["lossAtStopPctOfEquity"] == 5.0
    assert pos_out["sinceLastWake"]["changePct"] == 2.48
    assert pos_out["plan"]["heldFor"] == "5 hours"
    assert pos_out["plan"]["targets"] == [{"price": 64000, "closePercent": 50}]
    assert re.match(r"\d{2}-\d{2} \d{2}:\d{2}", pos_out["plan"]["revisions"][0]["time"])
    ord_out = state["pendingOrders"][0]
    assert ord_out["lossAtStopPctOfEquity"] == 2.0
    assert ord_out["plan"]["pendingFor"] == "5 hours"

    # DecisionText bilingual & stale segment filtering
    dt = DecisionText(prompts)
    en_reasoning = (
        "Analysis text\n"
        "[ROUND CONCLUSION]\n"
        "Overall: cautious #12\n"
        "[BTCUSDT]\n"
        "Judgement: ok\n"
        "Action: HOLD\n"
        "Waiting: none\n"
        "[ETHUSDT]\n"
        "Judgement: short #15\n"
        "Action: HOLD\n"
        "Waiting: 3100\n"
    )
    c = dt.locate_conclusion(en_reasoning, AgentLang.ZH)
    assert c is not None and c.lang == AgentLang.EN
    segs = DecisionText.split_segments(c.body(en_reasoning))
    assert [s.symbol for s in segs] == ["BTCUSDT", "ETHUSDT"]
    assert DecisionText.intro(c.body(en_reasoning)) == "Overall: cautious #12"
    assert DecisionText.ledger_refs(dt.conclusion_block(en_reasoning) or "") == {12, 15}

    stale_plan = AiTraderPlanRecord(
        id=9,
        trader_id=1,
        round_no=1,
        symbol="ETHUSDT",
        side="SHORT",
        opened_wake_time=wake_time,
        closed_wake_time=wake_time + 60_000,
        stale=True,
        position_id=77,
    )
    dec = AiTraderDecisionRecord(
        wake_time=wake_time,
        reasoning=en_reasoning,
        actions_json=json.dumps(
            [
                {"tool": "klines", "args": {"symbol": "ETHUSDT"}},
                {"tool": "open_position", "args": {"symbol": "ETHUSDT", "side": "SHORT"}},
                {"tool": "close_position", "args": {"positionId": 77}},
            ]
        ),
    )
    scrubbed = dt.stale_filtered(dec, [stale_plan])
    assert scrubbed is not None
    assert "[BTCUSDT]" in scrubbed and "[ETHUSDT]" not in scrubbed
    assert DecisionText.stale_filtered_tool_names(dec, [stale_plan]) == ["klines"]


def test_trigger_text_watch_text_and_wake_flows() -> None:
    from wiib_agent.devices.protocols import get_default_prompt_catalog
    from wiib_agent.trader.sentinels import AlertTrigger, EquityDropTrigger, EventTrigger, WatchTrigger
    from wiib_agent.trader.wake_context import TriggerText

    prompts = get_default_prompt_catalog()
    tt = TriggerText(prompts)
    trader = AiTraderRecord(
        id=1, user_id=1, name="Bot", symbols="BTCUSDT,ETHUSDT", interval_code="1h", wake_window="09:00-23:00"
    )
    t_now = 1_700_000_900_000
    w = AiTraderWatchRecord(
        id=5,
        trader_id=1,
        round_no=1,
        symbol="BTCUSDT",
        for_symbol="ETHUSDT",
        kind=WATCH_TOUCH_ABOVE,
        level=Decimal("65000.00"),
        note="Breakout",
        action_ok=True,
        action_result="moved stop",
    )
    triggers = [
        AlertTrigger(symbol="ETHUSDT", amplitude_pct=Decimal("1.50"), price=Decimal("3100.00"), direction="UP", fired_at=t_now),
        WatchTrigger(watch=w, price=Decimal("65100.00"), fired_at=t_now),
        EventTrigger(
            event=TradeEvent(
                type=TradeEvent.LIMIT_FILLED,
                user_id=1,
                position_id=88,
                symbol="ETHUSDT",
                side="LONG",
                quantity=Decimal("2.0"),
                price=Decimal("3050.00"),
                at=t_now,
            )
        ),
        EquityDropTrigger(
            peak=Decimal("12000"),
            peak_at=t_now - 3_600_000,
            equity=Decimal("10800"),
            drop_pct=Decimal("10.00"),
            threshold_pct=Decimal("10.00"),
            fired_at=t_now,
        ),
    ]
    head_en = tt.head(trader, triggers, t_now, t_now - 1_800_000, "ETHUSDT", AgentLang.EN)
    _assert_no_unresolved_vars(head_en)
    assert "4 things happened in a row" in head_en
    assert "(set for ETHUSDT)" in head_en
    assert "standing order carried out by the platform: moved stop" in head_en
    assert tt.questions(triggers, AgentLang.EN).count("?") >= 3
    interject_en = tt.interjection(triggers[1], '{"equity":10800}', unlocked=True, lang=AgentLang.EN)
    _assert_no_unresolved_vars(interject_en)
    assert "ETHUSDT now" in interject_en
    assert "without waiting for the trading part" in interject_en
    assert "new 1h candle closed" in tt.routine_due(trader, t_now, AgentLang.EN)
    assert "equity drawdown alert fired" in tt.missed_equity_drop(triggers[3], AgentLang.EN)  # type: ignore[arg-type]

    # Sleep notice on 23:00 SGT boundary (last bar in 09:00-23:00)
    last_bar_2300 = int(datetime(2026, 6, 1, 23, 0, tzinfo=SGT).timestamp() * 1000)
    brief = WakeBrief(
        trader=trader,
        scope=WakeScope.book(trader),
        lang=AgentLang.EN,
        wake_time=last_bar_2300,
        snapshot_text="- BTCUSDT mark price 62000\n",
        busy_note="Right now another round is handling ETHUSDT only.\n",
    )
    flows = WakeFlows(prompts, clock_ms=lambda: last_bar_2300 + 5_000)
    single_open = flows.choose(brief, web_search=False).opening()
    _assert_no_unresolved_vars(single_open)
    assert "end with the 06-01 23:00 candle" in single_open
    assert "06-02 09:00" in single_open
    assert "another round is handling ETHUSDT" in single_open


@pytest.mark.asyncio
async def test_play_stats_econ_calendar_and_runner_full_openings() -> None:
    from dataclasses import dataclass

    from wiib_agent.devices.protocols import get_default_prompt_catalog
    from wiib_agent.trader.sentinels import AlertTrigger
    from wiib_agent.trader.wake_context import EconCalendarAssembler, PlayStatsAssembler

    prompts = get_default_prompt_catalog()
    future_dt = (datetime.now(SGT) + timedelta(days=2)).replace(hour=23, minute=0, second=0, microsecond=0)
    now_t = int(future_dt.timestamp() * 1000)
    last_bar_label = future_dt.strftime("%m-%d %H:%M")

    # 1. PlayStatsAssembler (>=5 sample threshold & stale filtering after pairing)
    plans = [
        AiTraderPlanRecord(
            id=i,
            trader_id=1,
            round_no=1,
            symbol="BTCUSDT",
            side="LONG",
            play_type="BREAKOUT",
            entries_json=json.dumps([{"limitPrice": None, "quantity": 1, "add": False}]),
            position_id=i,
            stale=(i == 6),
        )
        for i in range(1, 7)
    ]
    closed = [
        {
            "id": i,
            "symbol": "BTCUSDT",
            "side": "LONG",
            "closedPnl": -1000 if i == 6 else 100,
            "updatedAt": now_t - i * 60_000,
        }
        for i in range(1, 7)
    ]
    stats = PlayStatsAssembler(prompts).assemble(closed, plans, AgentLang.EN)
    assert stats is not None
    _assert_no_unresolved_vars(stats)
    assert "5 trades, 5W 0L, total PnL +500.00 USDT" in stats  # stale i=6 excluded

    # 2. EconCalendarAssembler (justPublished actualPending, published, upcoming, US filter)
    @dataclass
    class _CalRow:
        event_time: int
        country: str
        title: str
        actual: str | None
        forecast: str | None
        previous: str | None

    class _FakeEconRepo:
        async def select_window(self, _f: int, _t: int) -> list[_CalRow]:
            return [
                _CalRow(now_t - 600_000, "US", "ISM PMI", None, "50.5", "50.1"),
                _CalRow(now_t - 7_200_000, "US", "Initial Claims", "210K", "215K", "212K"),
                _CalRow(now_t + 1_800_000, "US", "FOMC Minutes", None, None, None),
                _CalRow(now_t - 300_000, "EU", "ECB Rate", "3.0%", "3.0%", "3.25%"),
            ]

    cal_text = await EconCalendarAssembler(_FakeEconRepo(), prompts).assemble(now_t, now_t - 3_600_000, AgentLang.EN)
    assert cal_text is not None
    assert "ISM PMI actual:pending" in cal_text
    assert "Initial Claims actual:210K" in cal_text
    assert "FOMC Minutes" in cal_text
    assert "ECB Rate" not in cal_text

    # 3. End-to-end TraderWakeupRunner full whole-book & single-symbol openings
    class _FullSim(FakeSimClient):
        async def get_balance_detail(self, sim_user_id: int) -> dict[str, Any]:
            return {"equity": 10000.0, "available": 8200.0}

    class _FullMarket:
        async def load_klines(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> list[KlineBarData]:
            return [
                KlineBarData(
                    symbol=symbol,
                    interval=interval,
                    open_time=start_ms,
                    close_time=start_ms + 300_000,
                    open=Decimal("60000"),
                    high=Decimal("61500"),
                    low=Decimal("59800"),
                    close=Decimal("61000"),
                    volume=Decimal("10"),
                )
            ]

        async def premium_index(self, symbol: str) -> dict[str, Any]:
            return {"symbol": symbol, "markPrice": "61000" if symbol == "BTCUSDT" else "3100", "lastFundingRate": "0.0001"}

        async def snapshot(self) -> list[dict[str, Any]]:
            return [{"symbol": "NQ=F", "price": 20500, "changePct1d": 0.45, "timeMs": now_t}]

    repo = InMemoryTraderRepository()
    sim = _FullSim()
    hub = TraderLiveHub()
    llm_factory = FakeLlmClient([], fingerprint="fp-open")
    captured_clients: list[FakeLlmClient] = []

    class _CapFactory:
        async def resolve_endpoint(self, user_id: int, **kwargs: Any) -> EndpointConfig:
            return EndpointConfig(id=1, user_id=user_id, name="Ep", model="m1", is_default=True)

        async def build_client(self, user_id: int, **kwargs: Any) -> FakeLlmClient:
            c = FakeLlmClient(
                [
                    LlmResponse(text="Part 1 done."),
                    LlmResponse(text="[ROUND CONCLUSION]\n[BTCUSDT]\nJudgement: up\nAction: HOLD\nWaiting: none"),
                ]
            )
            captured_clients.append(c)
            return c

        async def test_connection(self, endpoint: EndpointConfig) -> str | None:
            return None

    _ = llm_factory  # silence unused local
    trader = AiTraderRecord(
        user_id=1,
        name="FullBot",
        status=STATUS_RUNNING,
        symbols="BTCUSDT,ETHUSDT",
        interval_code="1h",
        wake_window="09:00-23:00",
        sim_user_id=701,
        owner_note="Check BTC breakout",
        owner_note_rounds=1,
    )
    tid = await repo.insert_trader(trader)
    sim.equities[701] = Decimal("10000")
    sim.positions[701] = [
        {
            "id": 31,
            "symbol": "ETHUSDT",
            "side": "LONG",
            "quantity": 1,
            "leverage": 5,
            "entryPrice": 3000,
            "markPrice": 3100,
            "liquidationPrice": 2400,
            "unrealizedPnl": 100,
            "stopLosses": [{"price": 2900, "quantity": 1}],
            "createdAt": now_t - 7_200_000,
        }
    ]
    await repo.insert_plan(
        AiTraderPlanRecord(
            trader_id=tid,
            round_no=1,
            symbol="ETHUSDT",
            side="LONG",
            play_type="TREND",
            invalidation_condition="close < 2900",
            entry_price=Decimal("3000"),
            stop_loss_price=Decimal("2900"),
            opened_wake_time=now_t - 7_200_000,
            position_id=31,
        )
    )
    # Previous conclusion & fired quiet watch
    await repo.insert_decision(
        AiTraderDecisionRecord(
            trader_id=tid,
            round_no=1,
            wake_time=now_t - 3_600_000,
            kind="TRADE",
            status=DECISION_STATUS_OK,
            equity=Decimal("9900"),
            reasoning="[ROUND CONCLUSION]\n[BTCUSDT]\nJudgement: flat\nAction: HOLD\nWaiting: 62000",
        )
    )
    quiet_w = AiTraderWatchRecord(
        trader_id=tid,
        round_no=1,
        symbol="BTCUSDT",
        for_symbol="BTCUSDT",
        kind=WATCH_TOUCH_ABOVE,
        level=Decimal("60500"),
        note="60500 hit quietly",
        status="FIRED",
        fired_at=now_t - 1_200_000,
        fired_price=Decimal("60550"),
    )
    quiet_id = await repo.insert_watch(quiet_w)

    # Set English lang resolver for deterministic assertions
    class _EnLang:
        async def of(self, _uid: int) -> AgentLang:
            return AgentLang.EN

    runner = TraderWakeupRunner(
        repo,
        sim,
        _CapFactory(),  # type: ignore[arg-type]
        hub,
        lang_resolver=_EnLang(),
        market_data=_FullMarket(),
        econ_repo=_FakeEconRepo(),
        prompt_assembler=TraderPromptAssembler(prompts),
        clock_ms=lambda: now_t + 5_000,
    )
    dec = await runner.wake(trader, now_t, WakeRound(WakeScope.book(trader), now_t))
    assert dec.status == DECISION_STATUS_OK, dec.error
    opening_msg = captured_clients[0].seen_messages[0][0].content
    stage2_msg = captured_clients[0].seen_messages[1][-1].content
    _assert_no_unresolved_vars(opening_msg)
    _assert_no_unresolved_vars(stage2_msg)
    assert "[Since your last wake-up]" in opening_msg
    assert "Watch condition hit at" in opening_msg and "60500 hit quietly" in opening_msg
    assert "[Account]" in opening_msg and '"nowSingapore":' in opening_msg
    assert "[Last round's conclusion]" in opening_msg
    assert "[Your commitments]" in opening_msg
    assert "Check BTC breakout" in opening_msg
    assert "A message from your owner" in opening_msg
    assert "[Per symbol since your last wake-up]" in stage2_msg
    assert "[Recent wake-ups]" in stage2_msg
    assert "Nasdaq 100 futures" in stage2_msg
    assert "[Economic calendar]" in stage2_msg
    assert f"end with the {last_bar_label} candle" in stage2_msg
    # Quiet watch marked woken and single-round owner note consumed
    assert quiet_id in await repo.woken_watch_ids([quiet_id])
    fresh_t = await repo.get_trader(tid)
    assert fresh_t is not None and fresh_t.owner_note is None

    # Single-symbol watch trigger wake
    w_trig = AiTraderWatchRecord(
        trader_id=tid,
        round_no=1,
        symbol="BTCUSDT",
        for_symbol="BTCUSDT",
        kind=WATCH_TOUCH_ABOVE,
        level=Decimal("62000"),
        note="Break 62k",
        status="FIRED",
        fired_at=now_t + 10_000,
        fired_price=Decimal("62050"),
    )
    wt_id = await repo.insert_watch(w_trig)
    w_trig.id = wt_id
    await runner.wake_triggered(
        fresh_t,
        [AlertTrigger(symbol="BTCUSDT", amplitude_pct=Decimal("0.9"), price=Decimal("62050"), direction="UP", fired_at=now_t + 10_000)],
        WakeRound(WakeScope.of(fresh_t, "BTCUSDT"), now_t + 10_000),
    )
    single_opening = captured_clients[1].seen_messages[0][0].content
    _assert_no_unresolved_vars(single_opening)
    assert "Volatility alert" in single_opening
    assert "This round handles BTCUSDT only" in single_opening
    assert "[Account overview]" in single_opening
    assert "ETHUSDT LONG position" in single_opening
    assert "BTCUSDT mark price 61000" in single_opening
    assert "volatility alert on this symbol" in single_opening


@pytest.mark.asyncio
async def test_account_gates_see_opening_entry_context_and_econ_gate() -> None:
    from wiib_agent.devices.protocols import get_default_prompt_catalog
    from wiib_agent.tools.trade_tools import (
        AccountGates,
        ArmedWatchRecord,
        FuturesOrderResponse,
        FuturesPositionDTO,
        SlTpItem,
        TradeTools,
        WakeCtx,
    )
    from wiib_agent.trader.wake_context import EconCalendarGate, EntryContextCapturer

    gates = AccountGates()
    g1 = gates.of(10)
    g2 = gates.of(10)
    g3 = gates.of(20)
    assert g1 is g2 and g1 is not g3
    gates.forget(10)
    assert gates.of(10) is not g1

    class _SimDTO:
        def __init__(self) -> None:
            self.positions: list[FuturesPositionDTO] = []
            self.orders: list[FuturesOrderResponse] = []
            self.opened: list[dict[str, Any]] = []

        async def get_equity(self, user_id: int) -> Decimal:
            return Decimal("10000")

        async def get_balance_detail(self, user_id: int) -> dict[str, Any]:
            return {"equity": Decimal("10000"), "available": Decimal("9000"), "balance": Decimal("10000")}

        async def get_all_positions(self, user_id: int) -> list[FuturesPositionDTO]:
            return list(self.positions)

        async def get_pending_orders(self, user_id: int, symbol: str | None = None) -> list[FuturesOrderResponse]:
            return list(self.orders)

        async def get_brackets(self, symbols: Sequence[str]) -> dict[str, list[Any]]:
            return {}

        async def open_position(self, user_id: int, req: Any) -> FuturesOrderResponse:
            self.opened.append({"symbol": req.symbol, "side": req.side, "type": req.order_type})
            return FuturesOrderResponse(
                order_id=888,
                user_id=user_id,
                position_id=777,
                symbol=req.symbol,
                order_side=req.side,
                order_type=req.order_type,
                quantity=req.quantity,
                leverage=req.leverage,
                status="FILLED",
                filled_price=Decimal("61000"),
                commission=Decimal("1.5"),
            )

        async def set_stop_loss(self, *args: Any, **kwargs: Any) -> Any:
            return None

        async def set_take_profit(self, *args: Any, **kwargs: Any) -> Any:
            return None

        async def set_order_protection(self, *args: Any, **kwargs: Any) -> Any:
            return None

        async def close_position(self, *args: Any, **kwargs: Any) -> Any:
            return None

        async def cancel_order(self, *args: Any, **kwargs: Any) -> Any:
            return None

    class _PlanStore:
        def __init__(self) -> None:
            self.saved: list[dict[str, Any]] = []

        async def save_plan(self, **kwargs: Any) -> int:
            self.saved.append(kwargs)
            return 1

        async def has_live_plan(self, trader_id: int, symbol: str) -> bool:
            return False

        async def revise_plan(self, **kwargs: Any) -> None:
            return None

        async def cancel_entries(self, **kwargs: Any) -> None:
            return None

        async def get_live_order_group(self, trader_id: int, symbol: str) -> str | None:
            return None

    armed_watch = ArmedWatchRecord(symbol="BTCUSDT", for_symbol="BTCUSDT", kind=WATCH_TOUCH_ABOVE, level=Decimal("62000"), note="watch 62k")

    class _WatchStore:
        async def armed(self, trader_id: int, round_no: int) -> list[ArmedWatchRecord]:
            return [armed_watch]

        async def replace(self, *args: Any, **kwargs: Any) -> list[int]:
            return []

    class _FakeEcon:
        def __init__(self) -> None:
            self.calls = 0

        async def list_events(self, from_ms: int, to_ms: int, *, min_importance: int = 2) -> list[dict[str, Any]]:
            self.calls += 1
            return [{"title": "US CPI YoY", "country": "US", "importance": 3, "timeMs": to_ms - 60_000, "actual": None if self.calls == 1 else "3.1%"}]

    class _CapMarket:
        async def load_klines(self, symbol: str, interval: str, from_ms: int, to_ms: int) -> list[KlineBarData]:
            return [
                KlineBarData(
                    symbol=symbol,
                    interval=interval,
                    open_time=from_ms + i * 300_000,
                    open=Decimal("60000") + Decimal(i * 10),
                    high=Decimal("60500") + Decimal(i * 10),
                    low=Decimal("59800") + Decimal(i * 10),
                    close=Decimal("60200") + Decimal(i * 10),
                    volume=Decimal("100"),
                    close_time=from_ms + (i + 1) * 300_000 - 1,
                )
                for i in range(40)
            ]

    capturer = EntryContextCapturer(market_data=_CapMarket(), econ_repo=_FakeEcon())
    now_t = int(datetime.now(tz=SGT).timestamp() * 1000)
    ctx_json = await capturer.capture("BTCUSDT", "MARKET", Decimal("61000"), Decimal("59500"), 5, now_t)
    ctx_obj = json.loads(ctx_json)
    assert ctx_obj["orderType"] == "MARKET"
    assert ctx_obj["leverage"] == 5

    sim_dto = _SimDTO()
    plan_store = _PlanStore()
    tools = TradeTools(
        sim=sim_dto,  # type: ignore[arg-type]
        sim_user_id=101,
        symbol_whitelist={"BTCUSDT"},
        mark_price=lambda _s: asyncio.sleep(0, result=Decimal("61000")),
        plan_store=plan_store,  # type: ignore[arg-type]
        watch_store=_WatchStore(),  # type: ignore[arg-type]
        ctx=WakeCtx(
            trader_id=10,
            round_no=1,
            interval="1h",
            wake_time=now_t,
            deadline_ms=now_t + 300_000,
            risk=TraderSpec(name="Test", symbols=["BTCUSDT"], interval="1h", instructions="Test"),
            lang=AgentLang.EN,
        ),
        gate=gates.of(10),
        prompts=get_default_prompt_catalog(),
        entry_context_fn=capturer.capture,
    )
    opening_pos = FuturesPositionDTO(
        id=31,
        user_id=101,
        symbol="BTCUSDT",
        side="LONG",
        leverage=5,
        quantity=Decimal("0.05"),
        entry_price=Decimal("60000"),
        margin=Decimal("600"),
        stop_losses=[SlTpItem(price=Decimal("59000"), quantity=Decimal("0.05"))],
        status="OPEN",
    )
    tools.see_opening([], [], [armed_watch], last_action_no=3)
    raw_open = await tools.open_position(
        {
            "symbol": "BTCUSDT",
            "side": "LONG",
            "entries": [{"quantity": 0.05}],
            "leverage": 5,
            "stopLossPrice": 59500,
            "takeProfits": [{"price": 63000, "percent": 100}],
            "playType": "BREAKOUT",
            "signalsUsed": "momentum",
            "invalidationCondition": "close < 59500",
            "confidence": 75,
        }
    )
    assert raw_open.startswith("{"), raw_open
    res = json.loads(raw_open)
    assert res["status"] == "ok" and plan_store.saved[0]["position_id"] == 777
    assert len(plan_store.saved) == 1
    saved_ctx = json.loads(plan_store.saved[0]["entry_ctx_json"])
    assert saved_ctx["orderType"] == "MARKET" and saved_ctx["leverage"] == 5 and saved_ctx["stopPct"] == ctx_obj["stopPct"]
    assert plan_store.saved[0]["entries_json"] is not None

    # Opening state with an existing BTCUSDT position blocks a new BTCUSDT open directly via TradeGuard
    tools_with_pos = TradeTools(
        sim=sim_dto,  # type: ignore[arg-type]
        sim_user_id=101,
        symbol_whitelist={"BTCUSDT"},
        mark_price=lambda _s: asyncio.sleep(0, result=Decimal("61000")),
        plan_store=plan_store,  # type: ignore[arg-type]
        watch_store=_WatchStore(),  # type: ignore[arg-type]
        ctx=WakeCtx(
            trader_id=11,
            round_no=1,
            interval="1h",
            wake_time=now_t,
            deadline_ms=now_t + 300_000,
            risk=TraderSpec(name="Test", symbols=["BTCUSDT"], interval="1h", instructions="Test"),
            lang=AgentLang.EN,
        ),
        gate=gates.of(11),
        prompts=get_default_prompt_catalog(),
    )
    tools_with_pos.see_opening([opening_pos], [], [], last_action_no=4)
    blocked = await tools_with_pos.open_position(
        {
            "symbol": "BTCUSDT",
            "side": "LONG",
            "entries": [{"quantity": 0.05}],
            "leverage": 5,
            "stopLossPrice": 59500,
            "takeProfits": [{"price": 63000, "percent": 100}],
            "playType": "BREAKOUT",
            "signalsUsed": "momentum",
            "invalidationCondition": "close < 59500",
            "confidence": 75,
        }
    )
    assert blocked.startswith("REJECTED:")

    # EconCalendarGate: immediate return when no pending event, poll until filled, timeout fallback, single-flight
    from types import SimpleNamespace

    class _EmptyEcon:
        async def select_window(self, from_ms: int, to_ms: int) -> list[Any]:
            return []

    gate_empty = EconCalendarGate(_EmptyEcon())
    await gate_empty.wait_released(now_t)

    syncs: list[int] = []
    sleeps: list[float] = []
    fake_clock = [now_t]

    class _PollingEcon:
        def __init__(self, fill_on: int) -> None:
            self.fill_on = fill_on
            self.calls = 0

        async def select_window(self, from_ms: int, to_ms: int) -> list[Any]:
            self.calls += 1
            return [
                SimpleNamespace(
                    title="FOMC",
                    country="US",
                    event_time=now_t - 30_000,
                    forecast="5.25%",
                    previous="5.00%",
                    actual="5.25%" if self.calls >= self.fill_on else None,
                )
            ]

    async def _sync(f: int, t: int) -> None:
        syncs.append(f)

    async def _sleep(sec: float) -> None:
        sleeps.append(sec)
        fake_clock[0] += int(sec * 1000)

    poll_econ = _PollingEcon(fill_on=2)
    gate_poll = EconCalendarGate(poll_econ, _sync, poll_ms=5_000, max_wait_ms=30_000, clock_ms=lambda: fake_clock[0], sleep_fn=_sleep)
    await asyncio.gather(gate_poll.wait_released(now_t), gate_poll.wait_released(now_t))
    assert len(syncs) >= 1 and poll_econ.calls >= 2

    # Timeout fallback does not raise when actual never fills
    timeout_clock = [now_t]

    async def _sleep_to(sec: float) -> None:
        timeout_clock[0] += int(sec * 1000)

    gate_timeout = EconCalendarGate(_PollingEcon(fill_on=999), _sync, poll_ms=10_000, max_wait_ms=20_000, clock_ms=lambda: timeout_clock[0], sleep_fn=_sleep_to)
    await gate_timeout.wait_released(now_t)


@pytest.mark.asyncio
async def test_runner_no_reasoning_fallback_and_prompt_gen_facts_wiring() -> None:
    from wiib_agent.devices.prompt_gen import PromptGenFacts
    from wiib_agent.devices.protocols import get_default_prompt_catalog
    from wiib_agent.trader.runner import TraderWakeupRunner, WakeRound
    from wiib_agent.trader.service import TraderPromptAssembler
    from wiib_agent.trader.wake_context import WakeScope

    prompts = get_default_prompt_catalog()
    facts = PromptGenFacts()
    assert facts._trader_max_model_calls == 12
    assembler = TraderPromptAssembler(prompts)
    wired = PromptGenFacts(
        template_preview_fn=assembler.template_preview,
        default_instructions_fn=assembler.default_instructions,
        trader_max_model_calls=12,
    )
    sys_p, usr_p = wired.build_prompts(None, False, AgentLang.EN, AgentLang.EN)
    assert "12" in sys_p and "BTCUSDT" in usr_p and "[Goal]" in usr_p

    class _DummyToolBuilder:
        def build_chat_tools(self, context: Any) -> list[ToolDef]:
            return []

        def build_trader_tools(self, context: Any) -> list[ToolDef]:
            async def _noop() -> str:
                return "ok"

            return [ToolDef(name="account", description="Inspect account", parameters={"type": "object", "properties": {}}, handler=_noop)]

        def build_debrief_tools(self, context: Any) -> list[ToolDef]:
            return []

    class _ToolThenEmptyLlm(FakeLlmClient):
        def __init__(self) -> None:
            super().__init__(
                [
                    LlmResponse(text="", tool_calls=[ToolCallItem(id="tc1", name="account", arguments={})]),
                    LlmResponse(text=""),
                ]
            )

    class _EmptyFactory:
        async def resolve_endpoint(self, user_id: int, **kwargs: Any) -> EndpointConfig:
            return EndpointConfig(id=1, user_id=user_id, name="Ep", model="m1", is_default=True)

        async def build_client(self, user_id: int, **kwargs: Any) -> FakeLlmClient:
            return _ToolThenEmptyLlm()

        async def test_connection(self, endpoint: EndpointConfig) -> str | None:
            return None

    class _EnLang:
        async def of(self, _uid: int) -> AgentLang:
            return AgentLang.EN

    class _MinSim:
        def __init__(self) -> None:
            self.equities: dict[int, Decimal] = {}

        async def get_equity(self, user_id: int) -> Decimal:
            return self.equities.get(user_id, Decimal("10000"))

        async def get_balance_detail(self, user_id: int) -> dict[str, Any]:
            eq = await self.get_equity(user_id)
            return {"equity": eq, "available": eq, "balance": eq}

        async def get_all_positions(self, user_id: int) -> list[Any]:
            return []

        async def get_pending_orders(self, user_id: int, symbol: str | None = None) -> list[Any]:
            return []

        async def get_closed_positions(self, user_id: int, limit: int = 50) -> list[Any]:
            return []

    repo = InMemoryTraderRepository()
    sim = _MinSim()
    sim.equities[702] = Decimal("10000")
    trader = AiTraderRecord(user_id=1, name="QuietBot", status=STATUS_RUNNING, symbols="BTCUSDT", interval_code="1h", wake_window="00:00-24:00", sim_user_id=702)
    await repo.insert_trader(trader)
    now_t = int(datetime.now(tz=SGT).timestamp() * 1000)
    runner = TraderWakeupRunner(
        repo,
        sim,
        _EmptyFactory(),  # type: ignore[arg-type]
        TraderLiveHub(),
        tool_builder=_DummyToolBuilder(),
        lang_resolver=_EnLang(),
        prompts=prompts,
        clock_ms=lambda: now_t + 1000,
    )
    dec = await runner.wake(trader, now_t, WakeRound(WakeScope.book(trader), now_t))
    assert dec.status == DECISION_STATUS_OK, dec.error
    assert dec.reasoning == prompts.get(AgentLang.EN, "trader.wake.noReasoning")
