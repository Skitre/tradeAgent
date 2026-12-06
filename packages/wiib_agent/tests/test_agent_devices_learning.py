"""Tests for Learning devices: ExperienceLedger, ExperienceOpParser, DebriefRunner, ReviewRunner, ReviewScheduler."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pytest

from wiib_agent.devices.protocols import (
    EndpointConfig,
    KlineBarData,
    LlmMessage,
    LlmResponse,
    LlmStreamChunk,
    ToolDef,
    UsageSnapshot,
    dt_to_ms,
)
from wiib_agent.learning.case_files import (
    CancelledEnd,
    CaseFileBuilder,
    CaseFileRenderer,
    LadderReplay,
    Outcome,
)
from wiib_agent.learning.debrief_runner import BAR_MS, MAX_AGE_MS, RETRY_DELAYS_MS, WAIT_MS, DebriefRunner
from wiib_agent.learning.experience_ledger import (
    DIR_EXECUTION,
    DIR_OPPORTUNITY,
    DIR_RESTRICTION,
    EXP_STATUS_ACTIVE,
    EXP_STATUS_RETIRED,
    KIND_FINDING,
    KIND_GAP,
    KIND_HYPOTHESIS,
    KIND_RULE,
    MARK_BROKEN,
    MARK_UNDER,
    SLOT_ENTRY,
    SLOT_EXEC,
    SLOT_RISK,
    AddOp,
    ChangeKind,
    ClassifyOp,
    DeleteOp,
    ExperienceLedger,
    ExperienceOpParser,
    ExperienceRecord,
    ExperienceTradeRecord,
    FindingOp,
    InMemoryExperienceRepository,
    PeriodTrade,
    TradeMark,
)
from wiib_agent.learning.review_runner import ReviewMaterialAssembler, ReviewRunner, ReviewScheduler
from wiib_agent.trader.models import (
    DECISION_STATUS_ERROR,
    DECISION_STATUS_OK,
    KIND_DEBRIEF,
    KIND_REVIEW,
    PLAN_STATUS_CLOSED,
    STATUS_RUNNING,
    AiTraderDecisionRecord,
    AiTraderPlanRecord,
    AiTraderRecord,
)
from wiib_agent.trader.store import InMemoryTraderRepository
from wiib_common.enums import AgentLang


class _StaticLlmClient:
    def __init__(self, text: str, tools: Sequence[ToolDef] = ()) -> None:
        self._text = text
        self._tools = list(tools)
        self.called = 0

    @property
    def fingerprint(self) -> str:
        return "fp-learning"

    @property
    def context_window(self) -> int:
        return 256_000

    @property
    def model_label(self) -> str:
        return "Test · model"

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
        self.called += 1
        return LlmResponse(
            text=self._text,
            usage=UsageSnapshot(model_calls=1, prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    async def stream(
        self,
        messages: Sequence[LlmMessage],
        *,
        no_cache: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LlmStreamChunk]:
        resp = await self.call(messages)
        yield LlmStreamChunk(text=resp.text, usage=resp.usage, done=True)


class _LearningLlmFactory:
    def __init__(self, text: str) -> None:
        self.text = text
        self.built_clients: list[_StaticLlmClient] = []
        self.ep = EndpointConfig(id=1, user_id=10, name="Ep", model="m1", is_default=True)

    async def resolve_endpoint(
        self, user_id: int, *, endpoint_id: int | None = None, purpose: str | None = None
    ) -> EndpointConfig | None:
        return self.ep

    async def build_client(
        self,
        user_id: int,
        *,
        endpoint: EndpointConfig,
        system_prompt: str,
        tools: Sequence[ToolDef] = (),
        web_search: bool = False,
    ) -> _StaticLlmClient:
        c = _StaticLlmClient(self.text, tools=tools)
        self.built_clients.append(c)
        return c

    async def test_connection(self, endpoint: EndpointConfig) -> str | None:
        return None


class _LearningSimClient:
    def __init__(self, closed: list[dict[str, Any]] | None = None) -> None:
        self.closed = list(closed or [])

    async def get_closed_positions(self, sim_user_id: int, limit: int = 200) -> list[dict[str, Any]]:
        return list(self.closed[:limit])

    async def get_all_positions(self, sim_user_id: int) -> list[dict[str, Any]]:
        return []

    async def get_pending_orders(self, sim_user_id: int, symbol: str | None = None) -> list[dict[str, Any]]:
        return []

    async def get_equity(self, sim_user_id: int) -> Decimal:
        return Decimal("10200")


# ==================== 1. ExperienceOpParser Tests ====================


def test_experience_op_parser_en_and_zh() -> None:
    parser = ExperienceOpParser()

    en_output = """
[REVIEW]
Scorecard: ok

[LEDGER UPDATES]
NEW BREAKOUT ENTRY OPPORTUNITY | Break above 4h range high -> go long | 3 winners +450 | UNDER 101, 102
FINDING | Max leverage 20x caps payoff | 4 trades clipped
DELETE #5 | No longer relevant
#3 UNDER 103 | matched setup
"""
    parsed_en = parser.parse(en_output, AgentLang.EN)
    assert parsed_en.no_updates is False
    assert len(parsed_en.ops) == 4
    assert isinstance(parsed_en.ops[0], AddOp)
    assert parsed_en.ops[0].play_type == "BREAKOUT"
    assert parsed_en.ops[0].slot == SLOT_ENTRY
    assert parsed_en.ops[0].direction == DIR_OPPORTUNITY
    assert [m.position_id for m in parsed_en.ops[0].marks] == [101, 102]
    assert isinstance(parsed_en.ops[1], FindingOp)
    assert isinstance(parsed_en.ops[2], DeleteOp) and parsed_en.ops[2].id == 5
    assert isinstance(parsed_en.ops[3], ClassifyOp) and parsed_en.ops[3].id == 3

    debrief_text = "[DEBRIEF]\nPath: clean breakout\n\n[SORTING]\n#1 UNDER 201 | clean\n#2 BROKEN 201 | chased\n#3 NONE"
    assert parser.debrief_body(debrief_text) == "Path: clean breakout"
    cls_rows = parser.debrief_classifies(debrief_text)
    assert cls_rows is not None and len(cls_rows) == 3
    assert cls_rows[0].marks == (TradeMark(MARK_UNDER, 201),)
    assert cls_rows[1].marks == (TradeMark(MARK_BROKEN, 201),)
    assert cls_rows[2].marks == ()


# ==================== 2. ExperienceLedger Exact Rules Tests ====================


@pytest.mark.asyncio
async def test_experience_ledger_promotion_demotion_pin_retirement_caps_and_memory() -> None:
    exp_repo = InMemoryExperienceRepository()
    trader_repo = InMemoryTraderRepository()
    trader = AiTraderRecord(user_id=10, name="LedgerBot", status=STATUS_RUNNING, symbols="BTCUSDT", round_no=1)
    tid = await trader_repo.insert_trader(trader)
    ledger = ExperienceLedger(exp_repo, trader_repo)

    # 1. Create HYPOTHESIS in review #1 with 2 trades -> must NOT promote in creation review even if >=5 trades!
    trades_r1 = {
        1: PeriodTrade(Decimal("50"), date(2026, 11, 1)),
        2: PeriodTrade(Decimal("60"), date(2026, 11, 2)),
        3: PeriodTrade(Decimal("70"), date(2026, 11, 3)),
        4: PeriodTrade(Decimal("80"), date(2026, 11, 4)),
        5: PeriodTrade(Decimal("90"), date(2026, 11, 5)),
    }
    res1 = await ledger.apply(
        tid,
        1,
        review_id=1,
        ops=[
            AddOp(
                play_type="BREAKOUT",
                slot=SLOT_ENTRY,
                direction=DIR_OPPORTUNITY,
                text="4h close above range -> long",
                evidence="5 winners",
                marks=tuple(TradeMark(MARK_UNDER, pid) for pid in range(1, 6)),
            )
        ],
        lang=AgentLang.EN,
        trades=trades_r1,
    )
    assert res1.applied == 1 and res1.dropped == 0
    # Settling on review #1 (creation review) does NOT promote
    changes_r1 = await ledger.settle(tid, 1, review_id=1, has_closed=True, lang=AgentLang.EN)
    assert changes_r1 == []
    entry1 = (await ledger.active(tid, 1))[0]
    assert entry1.kind == KIND_HYPOTHESIS and entry1.segment_no == 0
    # Hypothesis is NOT rendered in memory
    assert await ledger.render(tid, 1, AgentLang.EN) is None

    # 2. Next review #2 adds 1 new trade -> promotes HYPOTHESIS -> RULE & increments segment_no to 1
    trades_r2 = {6: PeriodTrade(Decimal("40"), date(2026, 11, 6))}
    await ledger.apply(
        tid, 1, review_id=2, ops=[ClassifyOp(entry1.id, (TradeMark(MARK_UNDER, 6),))], lang=AgentLang.EN, trades=trades_r2
    )
    changes_r2 = await ledger.settle(tid, 1, review_id=2, has_closed=True, lang=AgentLang.EN)
    assert len(changes_r2) == 1 and changes_r2[0].kind == ChangeKind.PROMOTED
    e1 = await exp_repo.get_experience(entry1.id)
    assert e1 is not None and e1.kind == KIND_RULE and e1.segment_no == 1
    # RULE IS rendered in memory
    mem = await ledger.write_memory(trader, AgentLang.EN)
    assert mem is not None and "4h close above range -> long" in mem

    # 3. Pin prevents demotion even after 5 losing trades in segment 1; unpin allows demotion -> HYPOTHESIS (segment 2)
    await ledger.pin(tid, entry1.id, True)
    losing_trades = {
        11: PeriodTrade(Decimal("-30"), date(2026, 11, 7)),
        12: PeriodTrade(Decimal("-25"), date(2026, 11, 8)),
        13: PeriodTrade(Decimal("-20"), date(2026, 11, 9)),
        14: PeriodTrade(Decimal("-15"), date(2026, 11, 10)),
        15: PeriodTrade(Decimal("-10"), date(2026, 11, 11)),
    }
    await ledger.apply(
        tid,
        1,
        review_id=3,
        ops=[ClassifyOp(entry1.id, tuple(TradeMark(MARK_UNDER, pid) for pid in losing_trades))],
        lang=AgentLang.EN,
        trades=losing_trades,
    )
    assert await ledger.settle(tid, 1, review_id=3, has_closed=True, lang=AgentLang.EN) == []
    assert (await exp_repo.get_experience(entry1.id)).kind == KIND_RULE  # type: ignore[union-attr]

    # Unpin + 1 more trade in review #4 -> demotes RULE -> HYPOTHESIS (segment_no=2)
    await ledger.pin(tid, entry1.id, False)
    await ledger.apply(
        tid,
        1,
        review_id=4,
        ops=[ClassifyOp(entry1.id, (TradeMark(MARK_UNDER, 16),))],
        lang=AgentLang.EN,
        trades={16: PeriodTrade(Decimal("-5"), date(2026, 11, 12))},
    )
    changes_r4 = await ledger.settle(tid, 1, review_id=4, has_closed=True, lang=AgentLang.EN)
    assert any(c.kind == ChangeKind.DEMOTED for c in changes_r4)
    e1 = await exp_repo.get_experience(entry1.id)
    assert e1 is not None and e1.kind == KIND_HYPOTHESIS and e1.segment_no == 2

    # 4. Auto-retirement after 10 idle reviews (unless pinned or promoted RESTRICTION)
    # Create a RESTRICTION rule (promoted) — immune to idle retirement
    rest_entry = ExperienceRecord(
        trader_id=tid,
        round_no=1,
        play_type="PULLBACK",
        kind=KIND_RULE,
        slot=SLOT_RISK,
        direction=DIR_RESTRICTION,
        text="Do not chase 5m spikes",
        evidence="5 losers",
        status=EXP_STATUS_ACTIVE,
        segment_no=1,
    )
    rest_id = await exp_repo.insert_experience(rest_entry)

    # Settle with has_closed=False must NOT increment idle_reviews
    await ledger.settle(tid, 1, review_id=5, has_closed=False, lang=AgentLang.EN)
    assert (await exp_repo.get_experience(entry1.id)).idle_reviews == 0  # type: ignore[union-attr]

    for rev in range(6, 16):  # 10 consecutive reviews with has_closed=True and no new trades
        changes = await ledger.settle(tid, 1, review_id=rev, has_closed=True, lang=AgentLang.EN)
        if rev == 15:
            assert any(c.kind == ChangeKind.RETIRED and c.entry.id == entry1.id for c in changes)

    assert (await exp_repo.get_experience(entry1.id)).status == EXP_STATUS_RETIRED  # type: ignore[union-attr]
    assert (await exp_repo.get_experience(rest_id)).status == EXP_STATUS_ACTIVE  # type: ignore[union-attr]

    # 5. GAP memory visibility: requires broken >= 2 distinct opening rounds (overlapping rounds count as 1!)
    gap = ExperienceRecord(
        trader_id=tid, round_no=1, play_type=None, kind=KIND_GAP, slot=SLOT_EXEC,
        direction=DIR_EXECUTION, text="Always wait for candle close", evidence="broke plan", status=EXP_STATUS_ACTIVE,
    )
    gap_id = await exp_repo.insert_experience(gap)
    # Two trades in overlapping opening rounds -> broken == 1 -> NOT shown
    await exp_repo.insert_trade_ignore(
        ExperienceTradeRecord(experience_id=gap_id, position_id=501, review_id=20, mark=MARK_BROKEN, net=Decimal("-10"), closed_day=date(2026, 11, 13), open_round_from=1000, open_round_to=2000, segment_no=0)
    )
    await exp_repo.insert_trade_ignore(
        ExperienceTradeRecord(experience_id=gap_id, position_id=502, review_id=20, mark=MARK_BROKEN, net=Decimal("-15"), closed_day=date(2026, 11, 13), open_round_from=1500, open_round_to=2500, segment_no=0)
    )
    t_gap = (await ledger.tallies([gap]))[gap_id]
    assert t_gap.broken == 1 and ExperienceLedger.shown(gap, t_gap) is False

    # Third trade in distinct non-overlapping round -> broken == 2 -> SHOWN in memory!
    await exp_repo.insert_trade_ignore(
        ExperienceTradeRecord(experience_id=gap_id, position_id=503, review_id=21, mark=MARK_BROKEN, net=Decimal("-12"), closed_day=date(2026, 11, 14), open_round_from=5000, open_round_to=6000, segment_no=0)
    )
    t_gap2 = (await ledger.tallies([gap]))[gap_id]
    assert t_gap2.broken == 2 and ExperienceLedger.shown(gap, t_gap2) is True
    rendered = await ledger.render(tid, 1, AgentLang.EN)
    assert rendered is not None and "Always wait for candle close" in rendered


@pytest.mark.asyncio
async def test_experience_ledger_capacity_caps() -> None:
    exp_repo = InMemoryExperienceRepository()
    trader_repo = InMemoryTraderRepository()
    tid = await trader_repo.insert_trader(AiTraderRecord(user_id=10, name="CapsBot", round_no=1))
    ledger = ExperienceLedger(exp_repo, trader_repo)

    # Cap 1: max 2 RESTRICTION
    r_ops = [
        AddOp("BREAKOUT", SLOT_RISK, DIR_RESTRICTION, f"Rest-{i}", f"ev-{i}")
        for i in range(3)
    ]
    res_r = await ledger.apply(tid, 1, review_id=1, ops=r_ops, lang=AgentLang.EN, trades={})
    assert res_r.applied == 2 and res_r.dropped == 1

    # Cap 2: max 3 per playType (BREAKOUT already has 2, so only 1 more BREAKOUT fits)
    pt_ops = [
        AddOp("BREAKOUT", SLOT_ENTRY, DIR_OPPORTUNITY, f"BO-{i}", f"ev-{i}")
        for i in range(2)
    ]
    res_pt = await ledger.apply(tid, 1, review_id=2, ops=pt_ops, lang=AgentLang.EN, trades={})
    assert res_pt.applied == 1 and res_pt.dropped == 1

    # Cap 3: max 10 active total across playTypes (already 3 active -> 7 more allowed, 8th dropped)
    more_ops = [
        AddOp(play, SLOT_ENTRY, DIR_OPPORTUNITY, f"Rule-{play}-{i}", "ev")
        for play in ("PULLBACK", "REVERSAL", "TREND_FOLLOW")
        for i in range(3)
    ]
    res_more = await ledger.apply(tid, 1, review_id=3, ops=more_ops, lang=AgentLang.EN, trades={})
    assert res_more.applied == 7 and res_more.dropped == 2
    actives = [e for e in await ledger.active(tid, 1) if e.kind != KIND_FINDING]
    assert len(actives) == ExperienceLedger.MAX_ACTIVE


# ==================== 3. DebriefRunner & ReviewRunner & ReviewScheduler Tests ====================


@pytest.mark.asyncio
async def test_debrief_runner_windows_retries_and_no_ledger_mutation() -> None:
    exp_repo = InMemoryExperienceRepository()
    trader_repo = InMemoryTraderRepository()
    trader = AiTraderRecord(user_id=10, name="DebriefBot", status=STATUS_RUNNING, sim_user_id=701, round_no=1)
    tid = await trader_repo.insert_trader(trader)

    close_ms = 1_700_000_100_000  # falls inside a 5m bar
    due_ms = DebriefRunner.due_at(close_ms)
    assert DebriefRunner.ready(close_ms, due_ms - 1) is False
    assert DebriefRunner.ready(close_ms, due_ms) is True

    # Retry timing: 1h then 24h, max 3 attempts
    f1 = AiTraderDecisionRecord(wake_time=due_ms + 1000, status=DECISION_STATUS_ERROR)
    assert DebriefRunner.attemptable([f1], due_ms, due_ms + 1000 + RETRY_DELAYS_MS[0] - 1) is False
    assert DebriefRunner.attemptable([f1], due_ms, due_ms + 1000 + RETRY_DELAYS_MS[0]) is True
    f2 = AiTraderDecisionRecord(wake_time=due_ms + RETRY_DELAYS_MS[0] + 1000, status=DECISION_STATUS_ERROR)
    assert DebriefRunner.attemptable([f1, f2], due_ms, f2.wake_time + RETRY_DELAYS_MS[1] - 1) is False
    assert DebriefRunner.attemptable([f1, f2], due_ms, f2.wake_time + RETRY_DELAYS_MS[1]) is True
    f3 = AiTraderDecisionRecord(wake_time=f2.wake_time + RETRY_DELAYS_MS[1] + 1000, status=DECISION_STATUS_ERROR)
    assert DebriefRunner.attemptable([f1, f2, f3], due_ms, f3.wake_time + 10_000_000) is False

    # Bound closed plan + closed sim position
    await trader_repo.insert_plan(
        AiTraderPlanRecord(
            trader_id=tid, round_no=1, symbol="BTCUSDT", side="LONG", play_type="BREAKOUT",
            invalidation_condition="close < 59k", status=PLAN_STATUS_CLOSED,
            closed_wake_time=close_ms, position_id=901,
        )
    )
    sim = _LearningSimClient(
        closed=[
            {
                "id": 901, "symbol": "BTCUSDT", "side": "LONG", "entryPrice": 60000, "closedPrice": 61200,
                "closedPnl": 120, "createdAt": close_ms - 3_600_000, "updatedAt": close_ms,
            }
        ]
    )
    ledger = ExperienceLedger(exp_repo, trader_repo)
    e_id = await exp_repo.insert_experience(
        ExperienceRecord(trader_id=tid, round_no=1, play_type="BREAKOUT", kind=KIND_HYPOTHESIS, slot=SLOT_ENTRY, direction=DIR_OPPORTUNITY, text="Breakout setup")
    )
    llm_factory = _LearningLlmFactory(f"[DEBRIEF]\nGood trade.\n\n[SORTING]\n#{e_id} UNDER 901 | clean")
    runner = DebriefRunner(trader_repo, sim, llm_factory, ledger, clock_ms=lambda: due_ms + 5000)

    # Not due before 24h+1bar; due right at due_ms; expired after 7d
    assert await runner.next_due(trader, close_ms + WAIT_MS - 1) is None
    due = await runner.next_due(trader, due_ms)
    assert due is not None and due.position["id"] == 901
    assert await runner.next_due(trader, close_ms + MAX_AGE_MS + BAR_MS) is None

    # Debrief writes DEBRIEF decision row with 6 read-only tools and does NOT mutate experience trades
    dec = await runner.debrief(trader, due)
    assert dec.kind == KIND_DEBRIEF and dec.status == DECISION_STATUS_OK and dec.position_id == 901
    assert dec.trace_json is not None
    assert len(llm_factory.built_clients[0].tools) == 6
    assert len(exp_repo.trades) == 0  # Debrief MUST NOT mutate ai_trader_experience_trade!


@pytest.mark.asyncio
async def test_review_runner_zero_token_skip_and_full_settlement() -> None:
    exp_repo = InMemoryExperienceRepository()
    trader_repo = InMemoryTraderRepository()
    trader = AiTraderRecord(user_id=10, name="ReviewBot", status=STATUS_RUNNING, symbols="BTCUSDT", sim_user_id=801, round_no=1)
    tid = await trader_repo.insert_trader(trader)
    ledger = ExperienceLedger(exp_repo, trader_repo)
    sim = _LearningSimClient()
    llm_factory = _LearningLlmFactory("[REVIEW]\nDone\n\n[LEDGER UPDATES]\nNO_UPDATES")
    assembler = ReviewMaterialAssembler(trader_repo, sim, ledger)
    review_runner = ReviewRunner(trader_repo, llm_factory, ledger, assembler)

    # Zero-token skip when no material exists
    boundary = 86_400_000 * 20_000  # 00:00 UTC == 08:00 SGT
    assert await review_runner.has_material(trader, boundary) is False
    skipped = await review_runner.review(trader, boundary)
    assert skipped is None
    assert len(llm_factory.built_clients) == 0  # ZERO LLM calls!

    # Now add a closed, debriefed trade inside the 24h-lagged window + existing hypothesis with 4 trades -> review promotes to RULE!
    close_ms = boundary - WAIT_MS - 3_600_000
    await trader_repo.insert_plan(
        AiTraderPlanRecord(
            trader_id=tid, round_no=1, symbol="BTCUSDT", side="LONG", play_type="BREAKOUT",
            invalidation_condition="close < 60k", status=PLAN_STATUS_CLOSED,
            closed_wake_time=close_ms, position_id=955,
        )
    )
    sim.closed.append(
        {"id": 955, "symbol": "BTCUSDT", "side": "LONG", "entryPrice": 60000, "closedPrice": 62000, "closedPnl": 200, "createdAt": close_ms - 3_600_000, "updatedAt": close_ms}
    )
    exp_id = await exp_repo.insert_experience(
        ExperienceRecord(trader_id=tid, round_no=1, play_type="BREAKOUT", kind=KIND_HYPOTHESIS, slot=SLOT_ENTRY, direction=DIR_OPPORTUNITY, text="Trend breakout", created_review_id=1)
    )
    for idx in range(1, 5):
        await exp_repo.insert_trade_ignore(
            ExperienceTradeRecord(experience_id=exp_id, position_id=900 + idx, review_id=1, mark=MARK_UNDER, net=Decimal("50"), closed_day=date(2026, 11, idx), segment_no=0)
        )
    await trader_repo.insert_decision(
        AiTraderDecisionRecord(
            trader_id=tid, round_no=1, wake_time=boundary - 3_600_000, kind=KIND_DEBRIEF,
            status=DECISION_STATUS_OK, position_id=955,
            reasoning=f"[DEBRIEF]\nSolid entry.\n\n[SORTING]\n#{exp_id} UNDER 955 | clean",
        )
    )

    assert await review_runner.has_material(trader, boundary) is True
    # Use EN lang resolver so EN parser matches `[LEDGER UPDATES]\nNO_UPDATES`
    from wiib_agent.devices.protocols import DefaultUserLangResolver

    review_runner_en = ReviewRunner(
        trader_repo, llm_factory, ledger, assembler, lang_resolver=DefaultUserLangResolver(default=AgentLang.EN)
    )
    rev_dec = await review_runner_en.review(trader, boundary)
    assert rev_dec is not None and rev_dec.kind == KIND_REVIEW and rev_dec.status == DECISION_STATUS_OK
    assert rev_dec.memory_after is not None and "Trend breakout" in rev_dec.memory_after
    assert (await exp_repo.get_experience(exp_id)).kind == KIND_RULE  # type: ignore[union-attr]

    # ReviewScheduler semaphore isolation test
    debrief_runner = DebriefRunner(trader_repo, sim, llm_factory, ledger)
    sched = ReviewScheduler(trader_repo, debrief_runner, review_runner_en)
    assert sched.try_occupy(tid) is True
    assert sched.is_busy(tid) is True
    assert sched.try_occupy(tid) is False
    sched.release(tid)
    assert sched.is_busy(tid) is False


class _CaseMarket:
    def __init__(self, bars_5m: list[KlineBarData], bars_1h: list[KlineBarData] | None = None) -> None:
        self._bars_5m = bars_5m
        self._bars_1h = bars_1h or []

    async def load_klines(self, symbol: str, interval: str, from_ms: int, to_ms: int) -> list[KlineBarData]:
        src = self._bars_1h if interval == "1h" else self._bars_5m
        return [b for b in src if from_ms <= b.open_time <= to_ms]

    async def load_mark_price(self, symbol: str) -> Decimal | None:
        return self._bars_5m[-1].close if self._bars_5m else None


def _no_unresolved_placeholders(text: str) -> None:
    hits = re.findall(r"\{\{[^}]+\}\}", text)
    assert not hits, f"Unresolved template placeholders: {hits}\n--- TEXT ---\n{text}"


@pytest.mark.asyncio
async def test_ladder_replay_case_file_builder_renderer_and_play_stats() -> None:
    from wiib_agent.devices.protocols import get_default_prompt_catalog
    from wiib_agent.trader.wake_context import PlayStatsAssembler

    base_ms = int(datetime(2026, 6, 1, 8, 0, tzinfo=UTC).timestamp() * 1000)
    # Build 5m bars from base_ms across 26h so both replay window and after-close/24h window are covered.
    bars_5m: list[KlineBarData] = []
    for i in range(320):
        t = base_ms + i * 300_000
        if i < 6:
            # Rally from 60000 -> 62400 (hits 1R=61000, 1.5R=61500, 2R=62000, below 3R=63000 initially)
            lo = Decimal("59800") + Decimal(i * 100)
            hi = Decimal("60600") + Decimal(i * 400)
            c = hi - Decimal("100")
        elif i < 12:
            # Pull back toward 59500 (still above 59000 initial stop), then bounce past 63200
            lo = Decimal("59400")
            hi = Decimal("61000")
            c = Decimal("60200")
        elif i == 12:
            lo = Decimal("60100")
            hi = Decimal("63500")
            c = Decimal("63300")
        else:
            lo = Decimal("61800")
            hi = Decimal("62600")
            c = Decimal("62200")
        bars_5m.append(
            KlineBarData(
                symbol="BTCUSDT",
                interval="5m",
                open_time=t,
                open=lo + Decimal("50"),
                high=hi,
                low=lo,
                close=c,
                volume=Decimal("100"),
                close_time=t + 299_999,
            )
        )
    bars_1h = [
        KlineBarData(
            symbol="BTCUSDT",
            interval="1h",
            open_time=base_ms + h * 3_600_000,
            open=Decimal("60000"),
            high=Decimal("63500") if h == 1 else Decimal("62600"),
            low=Decimal("59400") if h == 0 else Decimal("61800"),
            close=Decimal("62200"),
            volume=Decimal("1000"),
            close_time=base_ms + (h + 1) * 3_600_000 - 1,
        )
        for h in range(26)
    ]
    market = _CaseMarket(bars_5m, bars_1h)
    builder = CaseFileBuilder(market)
    renderer = CaseFileRenderer(get_default_prompt_catalog())

    opened_ms = base_ms + 300_000
    closed_ms = base_ms + 10 * 300_000
    pos = {
        "id": 501,
        "symbol": "BTCUSDT",
        "side": "LONG",
        "quantity": Decimal("1"),
        "entryPrice": Decimal("60000"),
        "closedPrice": Decimal("61500"),
        "closedPnl": Decimal("1490"),
        "leverage": 5,
        "createdAt": opened_ms,
        "updatedAt": closed_ms,
    }
    plan = AiTraderPlanRecord(
        id=11,
        trader_id=1,
        round_no=1,
        symbol="BTCUSDT",
        side="LONG",
        play_type="BREAKOUT",
        signals_used="EMA breakout",
        invalidation_condition="5m close < 58900",
        status=PLAN_STATUS_CLOSED,
        opened_wake_time=opened_ms,
        closed_wake_time=closed_ms,
        entry_price=Decimal("60000"),
        stop_loss_price=Decimal("59000"),
        take_profits_json=json.dumps([{"price": "62000", "percent": "100"}]),
        position_id=501,
        entry_ctx_json=json.dumps({"regime": "trend", "atr14": 480, "adx": 31}),
        entries_json=json.dumps(
            [
                {
                    "kind": "INITIAL",
                    "filledPrice": "60000",
                    "quantity": "1",
                    "stop": "59000",
                    "targets": [{"price": "62000", "percent": "100"}],
                    "placedAt": opened_ms,
                    "closedAt": opened_ms,
                    "status": "FILLED",
                }
            ]
        ),
    )

    case = await builder.build(pos, plan)
    assert case.replay is not None
    assert len(case.replay.widths) == 4
    assert case.replay.widths[0].outcome in (Outcome.TARGET, Outcome.STOP, Outcome.OPEN)
    assert case.replay.fav_r > 0 and case.replay.hold_r is not None
    assert case.path is not None and len(case.path.hourly) >= 1 and case.path.best_after == Decimal("63500")

    for lang in (AgentLang.ZH, AgentLang.EN):
        rendered = renderer.render(case, lang)
        _no_unresolved_placeholders(rendered)
        assert "BTCUSDT" in rendered and "[501]" in rendered
        guide = renderer.guide(lang)
        _no_unresolved_placeholders(guide)

    # Cancelled limit case (price crossed & stopped / not crossed)
    cancelled_plan = AiTraderPlanRecord(
        id=12,
        trader_id=1,
        round_no=1,
        symbol="BTCUSDT",
        side="LONG",
        play_type="PULLBACK",
        status="CANCELLED",
        entry_price=Decimal("59700"),
        stop_loss_price=Decimal("59000"),
        take_profits_json=json.dumps([{"price": "62000", "percent": "100"}]),
    )
    cl = await builder.cancelled_limit(cancelled_plan, base_ms + 300_000)
    assert cl is not None and cl.end != CancelledEnd.NOT_CROSSED

    win = await builder.market("BTCUSDT", base_ms, base_ms + 20 * 3_600_000)
    assert win is not None and win.high == Decimal("63500") and len(CaseFileBuilder.hourly_bars(bars_5m[:24])) >= 1

    # PlayStatsAssembler.assemble_with_replay (3 trades so replay summary threshold is met)
    assembler = PlayStatsAssembler(get_default_prompt_catalog())
    stats_1 = await assembler.assemble_with_replay([pos], [plan], builder, AgentLang.EN)
    assert stats_1 is not None and "BREAKOUT" in stats_1
    stats_en = await assembler.assemble_with_replay([pos, pos, pos], [plan, plan, plan], builder, AgentLang.EN)
    assert stats_en is not None
    _no_unresolved_placeholders(stats_en)
    replay_only = assembler.replay_lines([case.replay], AgentLang.EN)
    _no_unresolved_placeholders(replay_only)
    assert "BREAKOUT" in stats_en and "1x" in replay_only or "1R" in replay_only or "stop" in replay_only.lower()

    # Direct LadderReplay invocation with initial entry dict list
    direct = LadderReplay.replay(
        pos,
        [
            {
                "kind": "INITIAL",
                "filledPrice": "60000",
                "quantity": "1",
                "stop": "59000",
                "targets": [{"price": "62000", "percent": "100"}],
                "placedAt": opened_ms,
                "closedAt": opened_ms,
                "status": "FILLED",
            }
        ],
        bars_5m[:30],
        with_adds=False,
    )
    assert direct is not None and direct.widths[0].outcome == Outcome.TARGET


@pytest.mark.asyncio
async def test_debrief_and_review_prompts_render_casefiles_market_and_watches() -> None:
    from wiib_agent.trader.models import KIND_TRADE, WATCH_STATUS_FIRED, WATCH_TOUCH_ABOVE, AiTraderWatchRecord
    from wiib_agent.trader.wake_context import PlayStatsAssembler

    base_ms = int(datetime(2026, 6, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    bars_5m = [
        KlineBarData(
            symbol="BTCUSDT",
            interval="5m",
            open_time=base_ms + i * 300_000,
            open=Decimal("60000"),
            high=Decimal("62200"),
            low=Decimal("59600"),
            close=Decimal("61800"),
            volume=Decimal("50"),
            close_time=base_ms + (i + 1) * 300_000 - 1,
        )
        for i in range(400)
    ]
    bars_1h = [
        KlineBarData(
            symbol="BTCUSDT",
            interval="1h",
            open_time=base_ms + h * 3_600_000,
            open=Decimal("60000"),
            high=Decimal("62500"),
            low=Decimal("59200"),
            close=Decimal("61900"),
            volume=Decimal("500"),
            close_time=base_ms + (h + 1) * 3_600_000 - 1,
        )
        for h in range(48)
    ]
    market = _CaseMarket(bars_5m, bars_1h)

    class _CapturingClient(_StaticLlmClient):
        def __init__(self, text: str, tools: Sequence[ToolDef] = ()) -> None:
            super().__init__(text, tools)
            self.seen_messages: list[Sequence[LlmMessage]] = []

        async def call(self, messages: Sequence[LlmMessage], *, no_cache: bool = False, cancel_event: asyncio.Event | None = None) -> LlmResponse:
            self.seen_messages.append(list(messages))
            return await super().call(messages, no_cache=no_cache, cancel_event=cancel_event)

    class _CapFactory(_LearningLlmFactory):
        async def build_client(self, user_id: int, *, endpoint: EndpointConfig, system_prompt: str, tools: Sequence[ToolDef] = (), web_search: bool = False) -> _CapturingClient:
            c = _CapturingClient(self.text, tools)
            self.built_clients.append(c)
            return c

    trader_repo = InMemoryTraderRepository()
    exp_repo = InMemoryExperienceRepository()
    trader = AiTraderRecord(user_id=10, name="PromptBot", status=STATUS_RUNNING, symbols="BTCUSDT", sim_user_id=802, round_no=1)
    tid = await trader_repo.insert_trader(trader)
    ledger = ExperienceLedger(exp_repo, trader_repo)
    e_id = await exp_repo.insert_experience(
        ExperienceRecord(trader_id=tid, round_no=1, play_type="BREAKOUT", kind=KIND_HYPOTHESIS, slot=SLOT_ENTRY, direction=DIR_OPPORTUNITY, text="Wait for pullback confirmation", created_review_id=1)
    )

    open_ms = base_ms + 3_600_000
    close_ms = base_ms + 7_200_000
    plan_id = await trader_repo.insert_plan(
        AiTraderPlanRecord(
            trader_id=tid,
            round_no=1,
            symbol="BTCUSDT",
            side="LONG",
            play_type="BREAKOUT",
            invalidation_condition="close < 59000",
            status=PLAN_STATUS_CLOSED,
            opened_wake_time=open_ms,
            closed_wake_time=close_ms,
            entry_price=Decimal("60000"),
            stop_loss_price=Decimal("59000"),
            take_profits_json=json.dumps([{"price": "62000", "percent": "100"}]),
            position_id=990,
        )
    )
    await trader_repo.insert_decision(
        AiTraderDecisionRecord(
            trader_id=tid,
            round_no=1,
            wake_time=open_ms,
            kind=KIND_TRADE,
            status=DECISION_STATUS_OK,
            actions_json=json.dumps([{"tool": "open_position", "args": {"symbol": "BTCUSDT"}, "status": "ok"}]),
            reasoning="[ROUND CONCLUSION]\n[OVERALL]\nTrend up\n\n[BTCUSDT]\nOpened breakout long.",
        )
    )
    await trader_repo.insert_decision(
        AiTraderDecisionRecord(
            trader_id=tid,
            round_no=1,
            wake_time=close_ms,
            kind=KIND_TRADE,
            status=DECISION_STATUS_OK,
            actions_json=json.dumps([{"tool": "close_position", "args": {"symbol": "BTCUSDT"}, "status": "ok"}]),
            reasoning="[ROUND CONCLUSION]\n[BTCUSDT]\nClosed at target.",
        )
    )
    sim = _LearningSimClient()
    sim.closed.append(
        {
            "id": 990,
            "symbol": "BTCUSDT",
            "side": "LONG",
            "quantity": Decimal("1"),
            "entryPrice": Decimal("60000"),
            "closedPrice": Decimal("62000"),
            "closedPnl": Decimal("2000"),
            "leverage": 5,
            "createdAt": open_ms,
            "updatedAt": close_ms,
        }
    )

    due_ms = close_ms + WAIT_MS + BAR_MS
    llm_factory = _CapFactory(f"[DEBRIEF]\nClean breakout.\n\n[SORTING]\n#{e_id} UNDER 990 | followed rule")
    debrief_runner = DebriefRunner(trader_repo, sim, llm_factory, ledger, market_data=market, clock_ms=lambda: due_ms)
    due = await debrief_runner.next_due(trader, due_ms)
    assert due is not None and plan_id > 0
    dec = await debrief_runner.debrief(trader, due)
    assert dec.status == DECISION_STATUS_OK
    debrief_prompt = llm_factory.built_clients[-1].seen_messages[0][0].content  # type: ignore[attr-defined]
    _no_unresolved_placeholders(debrief_prompt)
    assert "BTCUSDT" in debrief_prompt and f"#{e_id}" in debrief_prompt and "Clean" not in debrief_prompt

    # Also exercise ReviewMaterialAssembler with fired watch + open held position + market OHLC
    boundary = close_ms + WAIT_MS + 3_600_000
    await trader_repo.insert_watch(
        AiTraderWatchRecord(
            trader_id=tid,
            round_no=1,
            symbol="BTCUSDT",
            for_symbol="BTCUSDT",
            kind=WATCH_TOUCH_ABOVE,
            level=Decimal("61500"),
            note="Breakout level",
            status=WATCH_STATUS_FIRED,
            fired_at=close_ms - 600_000,
            fired_price=Decimal("61550"),
            woke_at=close_ms,
        )
    )
    assembler = ReviewMaterialAssembler(trader_repo, sim, ledger, market_data=market)
    from wiib_agent.trader.models import KIND_DEBRIEF

    assert dt_to_ms(dec.wake_time) is not None
    assert dec.kind == KIND_DEBRIEF
    for lang in (AgentLang.ZH, AgentLang.EN):
        mat = await assembler.assemble(trader, base_ms, boundary, lang)
        _no_unresolved_placeholders(mat.play_stats_block)
        _no_unresolved_placeholders(mat.cases_block)
        _no_unresolved_placeholders(mat.market_block)
        _no_unresolved_placeholders(mat.watch_block)
        _no_unresolved_placeholders(mat.ledger_block)
        assert "BTCUSDT" in mat.market_block
        assert "61500" in mat.watch_block
        assert f"#{e_id}" in mat.ledger_block
        assert PlayStatsAssembler.FETCH_LIMIT == 200
