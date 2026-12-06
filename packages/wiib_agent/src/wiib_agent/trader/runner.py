"""Autonomous AI Trader Execution Engine: WakeFlows, Desks/WakeRound, TraderWakeupRunner, TraderScheduler."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from wiib_agent.devices.protocols import (
    SERIAL_TOOLS,
    DefaultUserLangResolver,
    KlineClosedEventData,
    LlmClientFactory,
    LlmMessage,
    PromptCatalogProtocol,
    ReactLoopOptions,
    ReactLoopRunner,
    SimpleReactLoopRunner,
    ToolBuilderProtocol,
    ToolDef,
    UserLangResolverProtocol,
    dumps_json,
    format_sgt,
    format_sgt_short,
    get_default_prompt_catalog,
    is_unauthorized_error,
    now_ms,
)
from wiib_agent.trader.live_hub import LiveRunHandle, TraderLiveHub, infer_reply_status
from wiib_agent.trader.models import (
    BUST_OUT_FLOOR,
    DECISION_STATUS_ERROR,
    DECISION_STATUS_OK,
    DECISION_STATUS_SKIPPED,
    KIND_ALERT,
    KIND_DRAWDOWN,
    KIND_EVENT,
    KIND_MANUAL,
    KIND_TRADE,
    KIND_WATCH,
    MAX_CONSECUTIVE_FAILURES,
    STATUS_LIQUIDATED,
    STATUS_PAUSED,
    STATUS_RUNNING,
    AiTraderDecisionRecord,
    AiTraderRecord,
    WakeIntervals,
    WakeWindow,
)
from wiib_agent.trader.sentinels import (
    EquityDropTrigger,
    PresetExecutor,
    UnreportedEventsStore,
    WakeTrigger,
    WatchSentinel,
    WatchTrigger,
)
from wiib_agent.trader.store import TraderRepository
from wiib_agent.trader.wake_context import (
    DecisionText,
    TriggerText,
    WakeAccountState,
    WakeBriefing,
    WakeObservation,
    WakeScope,
)
from wiib_common.enums import AgentLang
from wiib_common.i18n import MessageCatalog, get_message_catalog

logger = logging.getLogger(__name__)

MIN_WAKE_SECONDS = 30
MAX_WAKE_SECONDS = 900
DEADLINE_SAFETY_MS = 5_000
MAX_MODEL_CALLS = 12
MAX_MODEL_CALLS_STAGED = 13

TRIGGER_KIND_PRIORITY: tuple[str, ...] = (KIND_EVENT, KIND_DRAWDOWN, KIND_WATCH, KIND_ALERT)
_LEDGER_REF_RE = re.compile(r"#(\d{1,18})")


_REPLY_PREFIXES: tuple[str, ...] = ("REJECTED:", "ERROR:", "PARTIAL:", "UNKNOWN:")


def _parse_tool_args(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            return None
    return None


def _build_action_row(
    tool_name: str,
    args: dict[str, Any] | None,
    content: str,
    *,
    skipped: bool,
    at_ms: int,
) -> dict[str, Any]:
    status = "not_attempted" if skipped else infer_reply_status(content)
    row: dict[str, Any] = {"tool": tool_name, "status": status, "at": at_ms}
    if args is not None:
        row["args"] = args

    body = content.strip()
    upper = body.upper()
    for prefix in _REPLY_PREFIXES:
        if upper.startswith(prefix):
            body = body[len(prefix) :].strip()
            break

    if status == "rejected":
        row["rejected"] = body or content
        return row
    if status == "error":
        row["error"] = body or content
        return row

    if tool_name in SERIAL_TOOLS:
        if body.startswith(("{", "[")):
            try:
                row["result"] = json.loads(body)
                return row
            except Exception:
                pass
        row["result"] = body[:1000]
    else:
        row["result"] = content[:500]
    return row


# ==================== WakeRound & Parallel Desks ====================


@dataclass
class RoundArrivals:
    routine_boundary: int | None = None
    triggers: list[WakeTrigger] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return self.routine_boundary is None and not self.triggers


class WakeRound:
    """In-flight round handle supporting mid-run trigger interjection."""

    def __init__(self, scope: WakeScope, started_at: int, busy_elsewhere: tuple[str, ...] = ()) -> None:
        self.scope = scope
        self.started_at = started_at
        self.busy_elsewhere = busy_elsewhere
        self._routine_boundary: int | None = None
        self._triggers: list[WakeTrigger] = []

    def offer_routine(self, boundary: int) -> None:
        if self._routine_boundary is None or boundary > self._routine_boundary:
            self._routine_boundary = boundary

    def offer_trigger(self, trigger: WakeTrigger) -> None:
        self._triggers.append(trigger)

    def take(self) -> RoundArrivals:
        arr = RoundArrivals(routine_boundary=self._routine_boundary, triggers=list(self._triggers))
        self._routine_boundary = None
        self._triggers.clear()
        return arr


class TraderDesks:
    """Tracks per-trader concurrent rounds: 1 whole-book + up to 1 per tradable symbol + reset/delete occupy."""

    def __init__(self) -> None:
        self._rounds: dict[int, dict[str, WakeRound]] = {}
        self._occupied: set[int] = set()
        self._parked_triggers: dict[int, list[WakeTrigger]] = {}

    def is_book_running(self, trader_id: int) -> bool:
        return "__BOOK__" in self._rounds.get(trader_id, {})

    def is_occupied(self, trader_id: int) -> bool:
        return trader_id in self._occupied

    def active_count(self) -> int:
        return sum(len(r) for r in self._rounds.values())

    def running_at(self, trader_id: int, symbol: str, at_ms: int) -> bool:
        rounds = self._rounds.get(trader_id, {})
        for r in rounds.values():
            if r.started_at <= at_ms and (r.scope.symbol is None or r.scope.symbol == symbol.upper()):
                return True
        return False

    def try_occupy(self, trader_id: int) -> bool:
        if trader_id in self._occupied or self._rounds.get(trader_id):
            return False
        self._occupied.add(trader_id)
        return True

    def release_occupied(self, trader_id: int) -> list[WakeTrigger]:
        self._occupied.discard(trader_id)
        return self._parked_triggers.pop(trader_id, [])

    def forget(self, trader_id: int) -> None:
        self._rounds.pop(trader_id, None)
        self._occupied.discard(trader_id)
        self._parked_triggers.pop(trader_id, None)

    def start_book(self, trader_id: int, scope: WakeScope, now: int, *, routine_boundary: int | None = None) -> tuple[str, WakeRound | None]:
        if trader_id in self._occupied:
            return "DROPPED", None
        bucket = self._rounds.setdefault(trader_id, {})
        existing = bucket.get("__BOOK__")
        if existing is not None:
            if routine_boundary is not None:
                existing.offer_routine(routine_boundary)
                return "TAKEN", existing
            return "BUSY", existing
        busy_syms = tuple(k for k in bucket if k != "__BOOK__")
        rnd = WakeRound(scope=scope, started_at=now, busy_elsewhere=busy_syms)
        bucket["__BOOK__"] = rnd
        return "STARTED", rnd

    def place_trigger(
        self, trader_id: int, scope: WakeScope, trigger: WakeTrigger, now: int
    ) -> tuple[str, WakeRound | None]:
        if trader_id in self._occupied:
            self._parked_triggers.setdefault(trader_id, []).append(trigger)
            return "PARKED", None
        bucket = self._rounds.setdefault(trader_id, {})
        # Single-symbol triggers prefer their running single-symbol round, then running whole-book round, else start new single-symbol round
        if scope.single and scope.desk_key in bucket:
            bucket[scope.desk_key].offer_trigger(trigger)
            return "TAKEN", bucket[scope.desk_key]
        if "__BOOK__" in bucket:
            bucket["__BOOK__"].offer_trigger(trigger)
            return "TAKEN", bucket["__BOOK__"]
        busy_syms = tuple(k for k in bucket if k != "__BOOK__" and k != scope.desk_key)
        rnd = WakeRound(scope=scope, started_at=now, busy_elsewhere=busy_syms)
        bucket[scope.desk_key] = rnd
        return "STARTED", rnd

    def finish(self, trader_id: int, scope: WakeScope, rnd: WakeRound) -> RoundArrivals:
        bucket = self._rounds.get(trader_id)
        if bucket and bucket.get(scope.desk_key) is rnd:
            bucket.pop(scope.desk_key, None)
            if not bucket:
                self._rounds.pop(trader_id, None)
        return rnd.take()


# ==================== WakeFlows (1-3 Stage Prompting) ====================


@dataclass
class WakeBrief:
    trader: AiTraderRecord
    scope: WakeScope
    lang: AgentLang
    wake_time: int
    triggers: list[WakeTrigger] = field(default_factory=list)
    observation: str = ""
    facts_text: str = ""
    owner_note: str = ""
    has_commitments: bool = False
    last_wake_time: int | None = None
    last_seen: dict[str, int] = field(default_factory=dict)
    busy_note: str = ""
    symbols_summary: str = ""
    history_text: str = ""
    snapshot_text: str = ""
    calendar_text: str | None = None
    coin_facts: str = ""
    overview_text: str = ""

    def book_observation(self) -> str:
        return self.observation + self.busy_note


def sleep_notice(
    prompts: PromptCatalogProtocol,
    lang: AgentLang,
    window: WakeWindow | None,
    boundary_ms: int,
    interval_ms: int,
    now: int,
) -> str:
    """Window end-of-day sleep notice; empty string if full-day or not last boundary."""
    if window is None or not window.is_last_boundary(boundary_ms, interval_ms):
        return ""
    nxt = window.next_boundary_from(boundary_ms + interval_ms, interval_ms)
    if nxt < 0:
        return ""
    hours = (nxt - now) / 3_600_000.0
    return (
        "\n"
        + prompts.get(
            lang,
            "trader.wake.sleepNotice",
            {
                "window": window.text(),
                "lastBar": format_sgt_short(boundary_ms),
                "next": format_sgt_short(nxt),
                "hours": f"{hours:.1f}",
            },
        )
        + "\n"
    )


class WakeFlow:
    """Base multi-stage prompting flow for one trader wakeup."""

    def __init__(
        self,
        brief: WakeBrief,
        prompts: PromptCatalogProtocol,
        *,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        self.brief = brief
        self._prompts = prompts
        self._clock_ms = clock_ms
        self._trigger_text = TriggerText(prompts)
        self._unlocked: set[str] = set()
        self._last_reply_used_tools = False

    def opening(self) -> str:
        raise NotImplementedError

    def next_stage(
        self,
        *,
        budget_exhausted: bool,
        account_snapshot: Callable[[], str],
        fresh_snapshot: str | None = None,
    ) -> LlmMessage | None:
        return None

    def opening_allowed(self, symbol: str) -> bool:
        return True

    @property
    def final_stage_only(self) -> bool:
        return False

    @property
    def is_multi_stage(self) -> bool:
        return False

    def replied(self, reply: LlmMessage) -> None:
        self._last_reply_used_tools = reply.has_tool_calls()

    def unlock(self, symbol: str) -> None:
        self._unlocked.add(symbol.upper())

    def _book_head(self) -> str:
        b = self.brief
        interval_ms = WakeIntervals.MS.get(b.trader.interval_code, WakeIntervals.MS[WakeIntervals.DEFAULT])
        if not b.triggers:
            boundary = WakeIntervals.align(b.wake_time, interval_ms)
            return self._prompts.get(
                b.lang,
                "trader.wake.routineHeader",
                {"interval": b.trader.interval_code, "time": format_sgt_short(boundary)},
            )
        return (
            self._trigger_text.head(b.trader, b.triggers, b.wake_time, b.last_wake_time, None, b.lang)
            + self._prompts.get(b.lang, "trader.wake.triggerNotice", {"interval": b.trader.interval_code})
            + "\n"
        )

    def _facts_block(self, *, snapshot_override: str | None = None) -> str:
        b = self.brief
        interval_ms = WakeIntervals.MS.get(b.trader.interval_code, WakeIntervals.MS[WakeIntervals.DEFAULT])
        boundary = WakeIntervals.align(b.wake_time, interval_ms)
        notice = sleep_notice(
            self._prompts,
            b.lang,
            WakeWindow.of(b.trader.wake_window),
            boundary,
            interval_ms,
            self._clock_ms(),
        )
        snap = b.snapshot_text if snapshot_override is None else snapshot_override
        if b.symbols_summary or b.history_text or snap or b.calendar_text:
            snap_part = (
                f"\n{self._prompts.get(b.lang, 'trader.wake.snapshotHeader')}\n{snap}" if snap else ""
            )
            cal_part = f"\n{b.calendar_text}" if b.calendar_text else ""
            return f"{b.symbols_summary}{b.history_text}{snap_part}{cal_part}{notice}"
        if b.facts_text:
            return f"{b.facts_text}{notice}"
        return notice


class SingleStageFlow(WakeFlow):
    """Single-stage whole-book flow when no commitments, no triggers, no owner note, and no web search."""

    def opening(self) -> str:
        lang = self.brief.lang
        mark = self._prompts.get(lang, "trader.mark.conclusion")
        question = self._prompts.get(lang, "trader.wake.routineQuestion", {"mark": mark})
        return f"{self._book_head()}{self.brief.book_observation()}{self._facts_block()}{question}"


class TwoStageFlow(WakeFlow):
    """Two-stage whole-book flow: Stage 1 settle commitments -> Stage 2 scan & [SYMBOL] conclusion."""

    def __init__(
        self,
        brief: WakeBrief,
        prompts: PromptCatalogProtocol,
        *,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        super().__init__(brief, prompts, clock_ms=clock_ms)
        self._stage = 1

    @property
    def is_multi_stage(self) -> bool:
        return True

    def opening(self) -> str:
        lang = self.brief.lang
        mark = self._prompts.get(lang, "trader.mark.conclusion")
        book_q = self._trigger_text.book_questions(self.brief.triggers, lang)
        q1 = self._prompts.get(lang, "trader.wake.stageQuestion", {"mark": mark})
        return f"{self._book_head()}{self.brief.book_observation()}{book_q}{q1}{self.brief.owner_note}"

    def next_stage(
        self,
        *,
        budget_exhausted: bool,
        account_snapshot: Callable[[], str],
        fresh_snapshot: str | None = None,
    ) -> LlmMessage | None:
        if self._stage >= 2:
            return None
        self._stage = 2
        lang = self.brief.lang
        mark = self._prompts.get(lang, "trader.mark.conclusion")
        header = self._prompts.get(lang, "trader.wake.stageTwoHeader")
        key = "trader.wake.stageTwoExhausted" if budget_exhausted else "trader.wake.stageTwoQuestion"
        q2 = self._prompts.get(lang, key, {"mark": mark})
        return LlmMessage.user(f"{header}\n{self._facts_block(snapshot_override=fresh_snapshot)}{q2}")


class ThreeStageSearchFlow(WakeFlow):
    """Three-stage web-search flow:
    Stage 1 settle commitments & verify facts (`openingAllowed=False`)
    -> Stage 2 web search check (`openingAllowed=False`)
    -> Stage 3 full scan, trading (`openingAllowed=True`) & [SYMBOL] conclusion.
    """

    def __init__(
        self,
        brief: WakeBrief,
        prompts: PromptCatalogProtocol,
        *,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        super().__init__(brief, prompts, clock_ms=clock_ms)
        self._stage = "FACTS"

    @property
    def is_multi_stage(self) -> bool:
        return True

    @property
    def final_stage_only(self) -> bool:
        return True

    @property
    def needs_decision_refresh(self) -> bool:
        return self._stage == "SEARCH"

    def opening_allowed(self, symbol: str) -> bool:
        return self._stage == "DECISION" or symbol.upper() in self._unlocked

    def opening(self) -> str:
        lang = self.brief.lang
        mark = self._prompts.get(lang, "trader.mark.conclusion")
        scope = self._prompts.get(lang, "trader.wake.routineScope")
        flow = self._prompts.get(lang, "trader.wake.routineFlow")
        book_q = self._trigger_text.book_questions(self.brief.triggers, lang)
        q1 = self._prompts.get(lang, "trader.wake.factsQuestion", {"mark": mark})
        return (
            f"{self._book_head()}{self.brief.book_observation()}{self._facts_block()}"
            f"{scope}\n{flow}\n{book_q}{q1}{self.brief.owner_note}"
        )

    def next_stage(
        self,
        *,
        budget_exhausted: bool,
        account_snapshot: Callable[[], str],
        fresh_snapshot: str | None = None,
    ) -> LlmMessage | None:
        if self._stage == "FINISH" or (self._stage == "DECISION" and not self._last_reply_used_tools):
            return None
        lang = self.brief.lang
        mark = self._prompts.get(lang, "trader.mark.conclusion")
        if budget_exhausted:
            skipped = (self._prompts.get(lang, "trader.wake.searchSkipped") + "\n") if self._stage == "FACTS" else ""
            self._stage = "FINISH"
            return LlmMessage.user(skipped + self._prompts.get(lang, "trader.wake.searchClosing", {"mark": mark}))
        if self._stage == "FACTS":
            self._stage = "SEARCH"
            return LlmMessage.user(self._prompts.get(lang, "trader.wake.searchQuestion"))
        self._stage = "DECISION"
        header = self._prompts.get(lang, "trader.wake.tradingHeader", {"time": format_sgt_short(self._clock_ms())})
        snap = self.brief.snapshot_text if fresh_snapshot is None else fresh_snapshot
        snap_part = (
            f"{self._prompts.get(lang, 'trader.wake.snapshotHeader')}\n{snap}" if snap else ""
        )
        scope = self._prompts.get(lang, "trader.wake.routineScope")
        q3 = self._prompts.get(lang, "trader.wake.tradingQuestion", {"mark": mark})
        return LlmMessage.user(f"{header}\n{account_snapshot()}\n{snap_part}{scope}\n{q3}")


class SingleSymbolFlow(WakeFlow):
    """Single-symbol round flow: act on trigger -> optional web search -> watches & [SYMBOL] conclusion."""

    def __init__(
        self,
        brief: WakeBrief,
        prompts: PromptCatalogProtocol,
        *,
        web_search: bool,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        super().__init__(brief, prompts, clock_ms=clock_ms)
        self._web_search = web_search
        self._stage = "ACT"

    @property
    def is_multi_stage(self) -> bool:
        return True

    @property
    def final_stage_only(self) -> bool:
        return self._web_search

    def opening(self) -> str:
        b = self.brief
        lang = b.lang
        sym = b.scope.symbol or ""
        mark = self._prompts.get(lang, "trader.mark.conclusion")
        head = ""
        if b.triggers:
            last_seen_sym = b.last_seen.get(sym) if sym else b.last_wake_time
            head = (
                self._trigger_text.head(b.trader, b.triggers, b.wake_time, last_seen_sym, sym or None, lang)
                + self._prompts.get(lang, "trader.wake.triggerNotice", {"interval": b.trader.interval_code})
                + "\n"
            )
        scope = self._prompts.get(lang, "trader.wake.single.scope", {"symbol": sym})
        flow = self._prompts.get(
            lang, "trader.wake.single.flowSearch" if self._web_search else "trader.wake.single.flow"
        )
        q_block = self._trigger_text.questions(b.triggers, lang)
        act = self._prompts.get(lang, "trader.wake.single.actFirst", {"mark": mark})
        return (
            f"{head}{scope}\n{b.observation}{b.coin_facts}{b.overview_text}"
            f"\n{flow}\n{q_block}{act}"
        )

    def next_stage(
        self,
        *,
        budget_exhausted: bool,
        account_snapshot: Callable[[], str],
        fresh_snapshot: str | None = None,
    ) -> LlmMessage | None:
        if self._stage == "DONE" or (self._stage == "CLOSE" and not self._last_reply_used_tools):
            return None
        lang = self.brief.lang
        sym = self.brief.scope.symbol or ""
        mark = self._prompts.get(lang, "trader.mark.conclusion")
        vars_map = {"symbol": sym, "mark": mark}
        if budget_exhausted:
            self._stage = "DONE"
            return LlmMessage.user(self._prompts.get(lang, "trader.wake.single.exhausted", vars_map))
        if self._stage == "ACT" and self._web_search:
            self._stage = "SEARCH"
            return LlmMessage.user(self._prompts.get(lang, "trader.wake.single.search", vars_map))
        self._stage = "CLOSE"
        return LlmMessage.user(self._prompts.get(lang, "trader.wake.single.closing", vars_map))


class WakeFlows:
    """Factory choosing the 1-3 stage wake flow for a round."""

    def __init__(
        self,
        prompts: PromptCatalogProtocol | None = None,
        *,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        self._prompts = prompts or get_default_prompt_catalog()
        self._clock_ms = clock_ms

    def choose(self, brief: WakeBrief, *, web_search: bool) -> WakeFlow:
        if brief.scope.single:
            return SingleSymbolFlow(brief, self._prompts, web_search=web_search, clock_ms=self._clock_ms)
        if web_search:
            return ThreeStageSearchFlow(brief, self._prompts, clock_ms=self._clock_ms)
        if brief.triggers or bool(brief.owner_note.strip()) or brief.has_commitments:
            return TwoStageFlow(brief, self._prompts, clock_ms=self._clock_ms)
        return SingleStageFlow(brief, self._prompts, clock_ms=self._clock_ms)


# ==================== TraderWakeupRunner ====================


class TraderWakeupRunner:
    """Executes one trader wakeup round with budget/call caps, live trace, bust-out & failure guard."""

    MIN_WAKE_SECONDS = MIN_WAKE_SECONDS
    MAX_WAKE_SECONDS = MAX_WAKE_SECONDS
    DEADLINE_SAFETY_MS = DEADLINE_SAFETY_MS
    MAX_MODEL_CALLS = MAX_MODEL_CALLS
    MAX_MODEL_CALLS_STAGED = MAX_MODEL_CALLS_STAGED
    MAX_CONSECUTIVE_FAILURES = MAX_CONSECUTIVE_FAILURES
    BUST_OUT_FLOOR = BUST_OUT_FLOOR

    def __init__(
        self,
        repo: TraderRepository,
        sim_client: Any,
        llm_factory: LlmClientFactory,
        live_hub: TraderLiveHub,
        *,
        react_loop: ReactLoopRunner | None = None,
        tool_builder: ToolBuilderProtocol | None = None,
        prompts: PromptCatalogProtocol | None = None,
        lang_resolver: UserLangResolverProtocol | None = None,
        presets: PresetExecutor | None = None,
        unreported: UnreportedEventsStore | None = None,
        system_prompt_fn: Callable[[AiTraderRecord, AgentLang], str] | None = None,
        on_citations: Callable[[int, int, set[int], bool], Any] | None = None,
        clock_ms: Callable[[], int] = now_ms,
        market_data: Any | None = None,
        econ_repo: Any | None = None,
        prompt_assembler: Any | None = None,
        account_gates: Any | None = None,
    ) -> None:
        self._repo = repo
        self._sim = sim_client
        self._llm_factory = llm_factory
        self._hub = live_hub
        self._react_loop = react_loop or SimpleReactLoopRunner()
        self._tool_builder = tool_builder
        self._prompts = prompts or get_default_prompt_catalog()
        self._lang_resolver = lang_resolver or DefaultUserLangResolver()
        self._presets = presets
        self._unreported = unreported or UnreportedEventsStore(repo)
        self._flows = WakeFlows(self._prompts, clock_ms=clock_ms)
        self._system_prompt_fn = system_prompt_fn
        self._on_citations = on_citations
        self._clock_ms = clock_ms
        self._market = market_data
        self._econ_repo = econ_repo
        self._prompt_assembler = prompt_assembler
        self._account_gates = account_gates
        self._trigger_text = TriggerText(self._prompts)
        self._decision_text = DecisionText(self._prompts)
        self._observation = WakeObservation(
            repo, market_data=market_data, prompts=self._prompts, econ_repo=econ_repo
        )
        self._briefing = WakeBriefing(
            repo,
            sim_client,
            market_data=market_data,
            econ_repo=econ_repo,
            prompts=self._prompts,
            clock_ms=clock_ms,
        )

    @classmethod
    def wake_budget_seconds(cls, boundary_ms: int, interval_ms: int, now: int) -> int:
        deadline = boundary_ms + interval_ms - cls.DEADLINE_SAFETY_MS
        return min((deadline - now) // 1000, cls.MAX_WAKE_SECONDS)

    @classmethod
    def triggered_budget_seconds(cls, interval_ms: int) -> int:
        return min(cls.MAX_WAKE_SECONDS, (interval_ms - cls.DEADLINE_SAFETY_MS) // 1000)

    async def wake(self, trader: AiTraderRecord, boundary_ms: int, rnd: WakeRound) -> AiTraderDecisionRecord:
        return await self._wake_aligned(trader, boundary_ms, boundary_ms, KIND_TRADE, rnd)

    async def wake_manual(self, trader: AiTraderRecord, boundary_ms: int, rnd: WakeRound) -> AiTraderDecisionRecord:
        return await self._wake_aligned(trader, boundary_ms, self._clock_ms(), KIND_MANUAL, rnd)

    async def wake_triggered(
        self, trader: AiTraderRecord, triggers: Sequence[WakeTrigger], rnd: WakeRound
    ) -> AiTraderDecisionRecord:
        wake_time = self._clock_ms()
        interval_ms = WakeIntervals.MS[trader.interval_code]
        kind = KIND_ALERT
        for candidate in TRIGGER_KIND_PRIORITY:
            if any(t.kind == candidate for t in triggers):
                kind = candidate
                break
        budget = self.triggered_budget_seconds(interval_ms)
        return await self._do_wake(trader, rnd, wake_time, budget, kind, list(triggers))

    async def _wake_aligned(
        self, trader: AiTraderRecord, boundary_ms: int, wake_time: int, kind: str, rnd: WakeRound
    ) -> AiTraderDecisionRecord:
        interval_ms = WakeIntervals.MS[trader.interval_code]
        budget = self.wake_budget_seconds(boundary_ms, interval_ms, self._clock_ms())
        lang = await self._lang_resolver.of(trader.user_id)
        if budget < self.MIN_WAKE_SECONDS:
            decision = AiTraderDecisionRecord(
                trader_id=trader.id,
                round_no=trader.round_no,
                wake_time=wake_time,
                interval_code=trader.interval_code,
                kind=kind,
                symbol=rnd.scope.symbol,
                status=DECISION_STATUS_SKIPPED,
                error=self._prompts.get(lang, "trader.error.lateTrigger", {"seconds": self.MIN_WAKE_SECONDS}),
            )
            await self._repo.insert_decision(decision)
            return decision
        return await self._do_wake(trader, rnd, wake_time, budget, kind, [])

    async def _do_wake(
        self,
        trader: AiTraderRecord,
        rnd: WakeRound,
        wake_time: int,
        budget_seconds: int,
        kind: str,
        triggers: list[WakeTrigger],
    ) -> AiTraderDecisionRecord:
        start = self._clock_ms()
        deadline_ms = start + budget_seconds * 1000
        lang = await self._lang_resolver.of(trader.user_id)
        decision = AiTraderDecisionRecord(
            trader_id=trader.id,
            round_no=trader.round_no,
            wake_time=wake_time,
            interval_code=trader.interval_code,
            kind=kind,
            symbol=rnd.scope.symbol,
            status=DECISION_STATUS_OK,
        )
        run: LiveRunHandle | None = None
        taken_triggers = list(triggers)
        try:
            if self._presets is not None:
                await self._presets.await_idle(trader.id)

            assert trader.sim_user_id is not None
            equity = await self._sim.get_equity(trader.sim_user_id)
            decision.equity = equity

            positions = await self._sim.get_all_positions(trader.sim_user_id)
            pending_orders = await self._sim.get_pending_orders(trader.sim_user_id, None)
            closed_positions: list[dict[str, Any]] | None = None
            try:
                closed_positions = list(await self._sim.get_closed_positions(trader.sim_user_id, limit=200))
            except Exception as exc:
                logger.warning("[Trader] get_closed_positions failed traderId=%s: %s", trader.id, exc)

            # Reconcile plans before bust-out check so closed trades enter debrief/review
            from wiib_agent.trader.service import reconcile_trader_plans_with_events

            live_plans, raw_reconcile_events = await reconcile_trader_plans_with_events(
                self._repo,
                self._sim,
                trader,
                open_positions=positions,
                closed_positions=closed_positions,
                pending_orders=pending_orders,
            )
            if raw_reconcile_events:
                await self._unreported.add(trader.id, self._observation.plan_event_lines(raw_reconcile_events, lang))

            if equity < self.BUST_OUT_FLOOR:
                decision.status = DECISION_STATUS_OK
                decision.reasoning = self._prompts.get(lang, "trader.error.liquidatedReasoning")
                await self._repo.insert_decision(decision)
                await self._repo.update_trader_fields(
                    trader.id,
                    {
                        "status": STATUS_LIQUIDATED,
                        "paused_reason": self._prompts.get(lang, "trader.error.liquidatedReason"),
                    },
                )
                return decision

            run = self._hub.begin(
                trader_id=trader.id,
                kind=kind,
                symbol=rnd.scope.symbol,
                wake_time=wake_time,
                budget_seconds=budget_seconds,
                equity=equity,
                positions=len(positions),
                pending_orders=len(pending_orders),
            )

            endpoint = await self._llm_factory.resolve_endpoint(trader.user_id, endpoint_id=trader.llm_endpoint_id)
            if endpoint is None:
                raise RuntimeError("No BYOK LLM endpoint configured")

            web_search = bool(trader.web_search_enabled and endpoint.supports_search)
            owner_note_tuple = self._format_owner_note(trader, lang, rnd.scope.single, kind, triggers)

            reported_events = await self._unreported.read(trader.id)
            due_events = [
                e for e in reported_events if (not rnd.scope.single) or e.get("symbol") == rnd.scope.symbol
            ]

            prepared = await self._briefing.prepare(
                trader,
                rnd.scope,
                wake_time,
                kind,
                equity,
                positions,
                pending_orders,
                live_plans,
                due_events,
                triggers,
                rnd.busy_elsewhere,
                lang,
                closed_positions=closed_positions,
                owner_note_tuple=owner_note_tuple,
                consume_note_fn=self._consume_owner_note,
            )
            watch_hits = dict(prepared.watch_hits)

            brief = WakeBrief(
                trader=trader,
                scope=rnd.scope,
                lang=lang,
                wake_time=wake_time,
                triggers=list(triggers),
                observation=prepared.observation,
                owner_note=prepared.owner_note,
                has_commitments=prepared.has_commitments,
                last_wake_time=prepared.last_wake_time,
                last_seen=prepared.last_seen,
                busy_note=prepared.busy_note,
                symbols_summary=prepared.symbols_summary,
                history_text=prepared.history_text,
                snapshot_text=prepared.snapshot_text,
                calendar_text=prepared.calendar_text,
                coin_facts=prepared.coin_facts,
                overview_text=prepared.overview_text,
            )
            flow = self._flows.choose(brief, web_search=web_search)
            system_prompt = (
                self._system_prompt_fn(trader, lang)
                if self._system_prompt_fn is not None
                else self._default_system_prompt(trader, lang)
            )
            opening = flow.opening()
            run.prompt(system_prompt, opening)

            tools: list[ToolDef] = []
            latest_armed = await self._repo.list_armed_watches(trader.id, trader.round_no)
            opening_action_no = self._account_gates.of(trader.id).last_no if self._account_gates is not None else 0
            if self._tool_builder is not None:
                tools = self._tool_builder.build_trader_tools(
                    {
                        "trader": trader,
                        "scope": rnd.scope,
                        "wake_time": wake_time,
                        "deadline_ms": deadline_ms,
                        "lang": lang,
                        "opening_allowed": flow.opening_allowed,
                        "only_symbol": rnd.scope.symbol,
                        "include_web_search": web_search,
                        "opening_positions": positions,
                        "opening_orders": pending_orders,
                        "opening_armed": latest_armed,
                        "opening_action_no": opening_action_no,
                    }
                )

            client = await self._llm_factory.build_client(
                trader.user_id,
                endpoint=endpoint,
                system_prompt=system_prompt,
                tools=tools,
                web_search=web_search,
            )

            max_calls = self.MAX_MODEL_CALLS_STAGED if flow.is_multi_stage else self.MAX_MODEL_CALLS
            actions_log: list[dict[str, Any]] = []
            call_args_by_id: dict[str, dict[str, Any]] = {}
            history: list[LlmMessage] = [LlmMessage.user(opening)]
            stage_texts: list[str] = []
            total_calls = 0
            total_prompt_tokens: int | None = None
            total_completion_tokens: int | None = None
            total_tokens: int | None = None
            total_cached_tokens: int | None = None
            unlocks = (not rnd.scope.single) and web_search

            latest_positions = list(positions)
            latest_orders = list(pending_orders)
            latest_live_plans = list(live_plans)

            def _sync_coin_state(sym: str) -> str | None:
                try:
                    acct = json.loads(
                        WakeAccountState.account_state_json(
                            self._prompts,
                            lang,
                            lambda s: s.upper() == sym.upper(),
                            decision.equity or equity,
                            latest_positions,
                            latest_orders,
                            latest_live_plans,
                            self._clock_ms(),
                        )
                    )
                    acct["watches"] = [
                        {
                            "symbol": w.symbol,
                            "forSymbol": w.for_symbol,
                            "kind": w.kind,
                            "level": float(w.level) if w.level is not None else None,
                            "period": w.period,
                            "atTime": format_sgt(w.at_time) if w.at_time is not None else None,
                            "note": w.note,
                        }
                        for w in latest_armed
                        if w.for_symbol.upper() == sym.upper()
                    ]
                    return dumps_json(acct)
                except Exception:
                    return None

            def _on_model_end(_n: int, msg: LlmMessage) -> None:
                for tc in msg.tool_calls:
                    parsed = _parse_tool_args(tc.arguments)
                    if parsed is not None:
                        call_args_by_id[tc.id] = parsed
                run.call_end(msg.content, msg.tool_calls)
                flow.replied(msg)

            def _on_tool_result(tr: Any, skipped: bool) -> None:
                if skipped:
                    run.tool_skipped(tr.id, tr.name, tr.content)
                else:
                    run.tool_result(tr.id, tr.name, tr.content)
                actions_log.append(
                    _build_action_row(
                        tr.name,
                        call_args_by_id.get(tr.id),
                        tr.content,
                        skipped=skipped,
                        at_ms=self._clock_ms(),
                    )
                )

            def _drain_inbox() -> list[LlmMessage]:
                arr = rnd.take()
                if arr.empty:
                    return []
                out: list[LlmMessage] = []
                if arr.routine_boundary is not None:
                    out.append(LlmMessage.user(self._trigger_text.routine_due(trader, arr.routine_boundary, lang)))
                for trig in arr.triggers:
                    taken_triggers.append(trig)
                    if trig.symbol is not None:
                        flow.unlock(trig.symbol)
                    if isinstance(trig, WatchTrigger):
                        if trig.watch.id in watch_hits:
                            continue
                        watch_hits[trig.watch.id] = self._clock_ms()
                    c_state = _sync_coin_state(trig.symbol) if trig.symbol is not None else None
                    out.append(
                        LlmMessage.user(
                            self._trigger_text.interjection(
                                trig,
                                c_state,
                                unlocks and (trig.symbol is not None),
                                lang,
                            )
                        )
                    )
                return out

            while True:
                remaining_calls = max(1, max_calls - total_calls)
                opts = ReactLoopOptions(
                    max_calls=remaining_calls,
                    streaming=True,
                    deadline_ms=deadline_ms,
                    serial_tools=SERIAL_TOOLS,
                    inbox=_drain_inbox,
                    on_model_start=lambda _n: run.call_start(),
                    on_token=lambda chunk: run.token(chunk),
                    on_model_end=_on_model_end,
                    on_tool_result=_on_tool_result,
                    not_executed_text=self._prompts.get(lang, "llm.callLimit.notExecuted"),
                    last_call_notice=self._prompts.get(lang, "llm.callLimit.lastCall"),
                )
                loop_result = await self._react_loop.run(client, history, opts)
                history = loop_result.messages
                if loop_result.final_text:
                    stage_texts.append(loop_result.final_text)

                total_calls += loop_result.usage.model_calls
                if loop_result.usage.prompt_tokens is not None:
                    total_prompt_tokens = (total_prompt_tokens or 0) + loop_result.usage.prompt_tokens
                if loop_result.usage.completion_tokens is not None:
                    total_completion_tokens = (total_completion_tokens or 0) + loop_result.usage.completion_tokens
                if loop_result.usage.total_tokens is not None:
                    total_tokens = (total_tokens or 0) + loop_result.usage.total_tokens
                if loop_result.usage.cached_tokens is not None:
                    total_cached_tokens = (total_cached_tokens or 0) + loop_result.usage.cached_tokens

                budget_exhausted = total_calls >= max_calls
                fresh_snap: str | None = None
                fresh_acct = ""
                if flow.is_multi_stage and not budget_exhausted:
                    # Keep cached state current for any subsequent stage or interjection
                    try:
                        latest_positions = await self._sim.get_all_positions(trader.sim_user_id)
                        latest_orders = await self._sim.get_pending_orders(trader.sim_user_id, None)
                        latest_live_plans = await self._repo.list_plans(trader.id, trader.round_no, status="LIVE")
                        latest_armed = await self._repo.list_armed_watches(trader.id, trader.round_no)
                    except Exception:
                        pass
                    if not rnd.scope.single and (
                        isinstance(flow, TwoStageFlow)
                        or (isinstance(flow, ThreeStageSearchFlow) and flow.needs_decision_refresh)
                    ):
                        fresh_snap = await self._briefing.fresh_snapshot(rnd.scope, lang)
                    if isinstance(flow, ThreeStageSearchFlow) and flow.needs_decision_refresh:
                        fresh_acct = await self._briefing.fresh_account_json(
                            trader, rnd.scope, self._clock_ms(), lang
                        )

                next_msg = flow.next_stage(
                    budget_exhausted=budget_exhausted,
                    account_snapshot=lambda acct=fresh_acct: acct
                    or dumps_json({"equity": float(decision.equity or equity)}),
                    fresh_snapshot=fresh_snap,
                )
                if next_msg is None:
                    break
                run.stage(next_msg.content)
                history.append(next_msg)

            reasoning = (
                stage_texts[-1]
                if (flow.final_stage_only and stage_texts)
                else "\n\n".join(stage_texts)
            )
            if not reasoning.strip() and actions_log:
                reasoning = self._prompts.get(lang, "trader.wake.noReasoning")
            decision.reasoning = reasoning
            decision.actions_json = dumps_json(actions_log)
            decision.tool_calls = len(actions_log)
            decision.model_calls = total_calls
            decision.prompt_tokens = total_prompt_tokens
            decision.completion_tokens = total_completion_tokens
            decision.total_tokens = total_tokens
            decision.cached_tokens = total_cached_tokens
            decision.status = DECISION_STATUS_OK
            if total_calls >= max_calls:
                decision.error = self._prompts.get(lang, "trader.error.callLimit", {"limit": max_calls})

            try:
                decision.equity = await self._sim.get_equity(trader.sim_user_id)
            except Exception:
                pass
            decision.latency_ms = self._clock_ms() - start
            decision.trace_json = run.finish(
                DECISION_STATUS_OK,
                None,
                decision.equity,
                decision.latency_ms,
                decision.model_calls,
                decision.total_tokens,
            )
            await self._repo.insert_decision(decision)
            run.end(decision.id)

            if trader.consecutive_failures > 0:
                await self._repo.update_trader_fields(trader.id, {"consecutive_failures": 0})
            if due_events:
                await self._unreported.clear(trader.id, due_events)
            if watch_hits:
                await self._repo.mark_watches_woken(watch_hits)
            await self._record_citations(trader, decision, actions_log)
            return decision

        except Exception as exc:
            key_invalid = is_unauthorized_error(exc)
            msg = str(exc) or type(exc).__name__
            if isinstance(exc, TimeoutError):
                msg = self._prompts.get(lang, "trader.error.wakeTimeout", {"seconds": budget_seconds})
            missed_dd = [
                {"symbol": None, "text": self._trigger_text.missed_equity_drop(t, lang)}
                for t in taken_triggers
                if isinstance(t, EquityDropTrigger)
            ]
            if missed_dd:
                await self._unreported.add(trader.id, missed_dd)
            decision.status = DECISION_STATUS_ERROR
            decision.error = msg[:500]
            decision.latency_ms = self._clock_ms() - start
            if run is not None:
                decision.trace_json = run.finish(
                    DECISION_STATUS_ERROR,
                    decision.error,
                    decision.equity,
                    decision.latency_ms,
                    decision.model_calls,
                    decision.total_tokens,
                )
            await self._repo.insert_decision(decision)
            if run is not None:
                run.end(decision.id)
            await self._record_failure(trader, msg, lang, key_invalid)
            return decision

    async def _record_failure(
        self, trader: AiTraderRecord, last_error: str, lang: AgentLang, key_invalid: bool
    ) -> None:
        fresh = await self._repo.get_trader(trader.id)
        prev_failures = fresh.consecutive_failures if fresh is not None else trader.consecutive_failures
        failures = prev_failures + 1
        fields: dict[str, Any] = {"consecutive_failures": failures}
        if key_invalid:
            fields["status"] = STATUS_PAUSED
            fields["paused_reason"] = self._prompts.get(lang, "trader.error.keyInvalid")
        elif failures >= self.MAX_CONSECUTIVE_FAILURES:
            fields["status"] = STATUS_PAUSED
            fields["paused_reason"] = self._prompts.get(
                lang,
                "trader.error.consecutiveFailures",
                {"n": failures, "error": last_error[:150]},
            )
        await self._repo.update_trader_fields(trader.id, fields)

    def _format_owner_note(
        self, trader: AiTraderRecord, lang: AgentLang, is_single: bool, kind: str, triggers: Sequence[WakeTrigger]
    ) -> tuple[str, str | None]:
        if is_single or triggers or kind not in (KIND_TRADE, KIND_MANUAL):
            return "", None
        note = trader.owner_note
        if not note or not note.strip():
            return "", None
        if self._prompt_assembler is not None and hasattr(self._prompt_assembler, "format_owner_note"):
            return self._prompt_assembler.format_owner_note(trader, lang)
        from wiib_agent.trader.service import TraderPromptAssembler

        return TraderPromptAssembler(prompts=self._prompts).format_owner_note(trader, lang)

    async def _consume_owner_note(self, trader: AiTraderRecord, injected_note: str) -> None:
        raw = trader.owner_note_rounds
        rounds = raw if (raw is not None and raw > 0) else 1
        left = max(0, rounds - 1)
        await self._repo.decrement_owner_note(trader.id, injected_note)
        if left == 0:
            trader.owner_note = None
        trader.owner_note_rounds = left

    async def _record_citations(
        self, trader: AiTraderRecord, decision: AiTraderDecisionRecord, actions: list[dict[str, Any]]
    ) -> None:
        if self._on_citations is None or not decision.reasoning:
            return
        text = self._decision_text.conclusion_block(decision.reasoning) or decision.reasoning
        ids = DecisionText.ledger_refs(text)
        if not ids:
            return
        opened = any(a.get("tool") == "open_position" and a.get("status") == "ok" for a in actions)
        res = self._on_citations(trader.id, trader.round_no, ids, opened)
        if asyncio.iscoroutine(res):
            await res

    def _default_system_prompt(self, trader: AiTraderRecord, lang: AgentLang) -> str:
        parts = [f"You are autonomous AI trader '{trader.name}' trading {trader.symbols} on {trader.interval_code}."]
        if trader.memory:
            parts.append(trader.memory)
        if trader.custom_prompt:
            parts.append(trader.custom_prompt)
        return "\n\n".join(parts)


# ==================== TraderScheduler ====================


class TraderScheduler:
    """5m kline close clock & trigger dispatcher supporting parallel book + per-symbol rounds."""

    STALE_EVENT_MS = 300_000

    def __init__(
        self,
        repo: TraderRepository,
        runner: TraderWakeupRunner,
        watch_sentinel: WatchSentinel | None = None,
        messages: MessageCatalog | None = None,
        *,
        clock_ms: Callable[[], int] = now_ms,
        econ_gate: Any | None = None,
    ) -> None:
        self._repo = repo
        self._runner = runner
        self._watch_sentinel = watch_sentinel
        self._messages = messages or get_message_catalog()
        self._clock_ms = clock_ms
        self._econ_gate = econ_gate
        self._desks = TraderDesks()
        self._fired_boundary: dict[int, int] = {}
        self._open = True

    @staticmethod
    def boundary_of(close_time: int, interval_code: str) -> int:
        ms = WakeIntervals.MS.get(interval_code)
        if ms is None:
            return -1
        instant = close_time + 1
        return instant if instant % ms == 0 else -1

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def try_occupy(self, trader_id: int) -> bool:
        return self._desks.try_occupy(trader_id)

    def release(self, trader_id: int) -> None:
        parked = self._desks.release_occupied(trader_id)
        for trig in parked:
            asyncio.create_task(self.dispatch(trader_id, trig))

    def forget(self, trader_id: int) -> None:
        self._fired_boundary.pop(trader_id, None)
        self._desks.forget(trader_id)

    def running_at(self, trader_id: int, symbol: str, at_ms: int) -> bool:
        return self._desks.running_at(trader_id, symbol, at_ms)

    def next_routine_wake_at(self, trader: AiTraderRecord) -> int | None:
        if trader.interval_code not in WakeIntervals.CODES:
            return None
        interval_ms = WakeIntervals.MS[trader.interval_code]
        now = self._clock_ms()
        nxt = WakeIntervals.align(now, interval_ms) + interval_ms
        window = WakeWindow.of(trader.wake_window)
        if window is None:
            return nxt
        in_window = window.next_boundary_from(nxt, interval_ms)
        return None if in_window < 0 else in_window

    def manual_wake_blocked_reason(self, trader: AiTraderRecord, lang: AgentLang) -> str | None:
        if trader.interval_code not in WakeIntervals.CODES:
            return self._messages.get("trader.wake.intervalRetired", lang=lang)
        interval_ms = WakeIntervals.MS[trader.interval_code]
        now = self._clock_ms()
        boundary = WakeIntervals.align(now, interval_ms)
        if TraderWakeupRunner.wake_budget_seconds(boundary, interval_ms, now) < MIN_WAKE_SECONDS:
            return self._messages.get("trader.wake.budgetTooTight", vars={"seconds": MIN_WAKE_SECONDS}, lang=lang)
        if not self._open or self._desks.is_book_running(trader.id) or self._desks.is_occupied(trader.id):
            return self._messages.get("trader.wake.busy", lang=lang)
        return None

    async def try_manual_wake(self, trader: AiTraderRecord, lang: AgentLang = AgentLang.ZH) -> str | None:
        blocked = self.manual_wake_blocked_reason(trader, lang)
        if blocked is not None:
            return blocked
        interval_ms = WakeIntervals.MS[trader.interval_code]
        now = self._clock_ms()
        boundary = WakeIntervals.align(now, interval_ms)
        status, rnd = self._desks.start_book(trader.id, WakeScope.book(trader), now)
        if status != "STARTED" or rnd is None:
            return self._messages.get("trader.wake.busy", lang=lang)
        self._launch(trader, rnd, lambda r: self._runner.wake_manual(trader, boundary, r))
        return None

    async def on_kline_closed(self, event: KlineClosedEventData) -> None:
        if event.interval.lower() != "5m":
            return
        hits: list[WatchTrigger] = []
        if self._watch_sentinel is not None:
            hits = await self._watch_sentinel.close_hits(event.symbol, event.close_time, event.bar)
        if self._clock_ms() - (event.close_time + 1) > self.STALE_EVENT_MS:
            return
        for ic in WakeIntervals.CODES:
            boundary = self.boundary_of(event.close_time, ic)
            if boundary > 0:
                if self._econ_gate is not None:
                    await self._econ_gate.wait_released(boundary)
                await self._fire_interval(ic, boundary)
        for trig in hits:
            await self.dispatch(trig.watch.trader_id, trig)

    async def _fire_interval(self, interval_code: str, boundary: int) -> None:
        traders = await self._repo.list_by_status([STATUS_RUNNING], interval_code=interval_code)
        for trader in traders:
            window = WakeWindow.of(trader.wake_window)
            if window is not None and not window.contains(boundary):
                continue
            prev = self._fired_boundary.get(trader.id)
            if prev is not None and prev >= boundary:
                continue
            self._fired_boundary[trader.id] = boundary
            if not self._open:
                continue
            status, rnd = self._desks.start_book(
                trader.id, WakeScope.book(trader), self._clock_ms(), routine_boundary=boundary
            )
            if status == "STARTED" and rnd is not None:
                self._launch(trader, rnd, lambda r, t=trader, b=boundary: self._runner.wake(t, b, r))

    async def dispatch(self, trader_id: int, trigger: WakeTrigger) -> str:
        trader = await self._repo.get_trader(trader_id)
        if trader is None or trader.status != STATUS_RUNNING or trader.interval_code not in WakeIntervals.CODES:
            return "DROPPED"
        window = WakeWindow.of(trader.wake_window)
        if window is not None and not window.contains(self._clock_ms()):
            return "SLEEPING"
        if isinstance(trigger, WatchTrigger):
            woken = await self._repo.woken_watch_ids([trigger.watch.id])
            if trigger.watch.id in woken:
                return "SKIPPED"
        if not self._open:
            return "CLOSED"
        scope = WakeScope.of(trader, trigger.symbol)
        status, rnd = self._desks.place_trigger(trader_id, scope, trigger, self._clock_ms())
        if status == "STARTED" and rnd is not None:
            self._launch(trader, rnd, lambda r, t=trader, tr=trigger: self._runner.wake_triggered(t, [tr], r))
        return status

    def _launch(
        self,
        trader: AiTraderRecord,
        rnd: WakeRound,
        work: Callable[[WakeRound], Any],
    ) -> asyncio.Task[None]:
        async def _run() -> None:
            try:
                await work(rnd)
            except Exception as exc:
                logger.exception("[TraderScheduler] round error traderId=%s: %s", trader.id, exc)
            finally:
                unread = self._desks.finish(trader.id, rnd.scope, rnd)
                if unread.routine_boundary is not None:
                    fresh = await self._repo.get_trader(trader.id)
                    if fresh is not None and fresh.status == STATUS_RUNNING:
                        st, nxt = self._desks.start_book(
                            fresh.id, WakeScope.book(fresh), self._clock_ms(), routine_boundary=unread.routine_boundary
                        )
                        if st == "STARTED" and nxt is not None:
                            self._launch(
                                fresh,
                                nxt,
                                lambda r, t=fresh, b=unread.routine_boundary: self._runner.wake(t, b, r),
                            )
                for trig in unread.triggers:
                    await self.dispatch(trader.id, trig)

        return asyncio.create_task(_run())
