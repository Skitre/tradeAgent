"""Device 2: Single-Trade Debrief Agent (`DebriefRunner`).

- 24h counterfactual wait window (`WAIT_MS = 24h + 1 bar`), max age `<= 7d`.
- Auto-retries on failure after 1h, then 24h (max 3 total attempts).
- ReAct loop: `MAX_MODEL_CALLS = 16`, `TIMEOUT_SECONDS = 1800`, 6 read-only historical tools
  (`round_detail`, `trade_history`, `klines`, `indicators`, `kline_structure`, `news_archive`).
- Writes public `DEBRIEF` `ai_trader_decision` (`position_id` + owner-only `trace_json`)
  WITHOUT mutating `ai_trader_experience`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from wiib_agent.devices.protocols import (
    DefaultUserLangResolver,
    LlmClientFactory,
    LlmMessage,
    PromptCatalogProtocol,
    ReactLoopOptions,
    ReactLoopRunner,
    SimpleReactLoopRunner,
    SimTradeClientProtocol,
    ToolBuilderProtocol,
    ToolDef,
    UserLangResolverProtocol,
    dt_to_ms,
    dumps_json,
    format_sgt,
    get_default_prompt_catalog,
    now_ms,
)
from wiib_agent.learning.experience_ledger import (
    KIND_FINDING,
    ExperienceLedger,
    ExperienceOpParser,
)
from wiib_agent.trader.live_hub import WakeTrace
from wiib_agent.trader.models import (
    DECISION_STATUS_ERROR,
    DECISION_STATUS_OK,
    KIND_DEBRIEF,
    PLAN_STATUS_CLOSED,
    AiTraderDecisionRecord,
    AiTraderPlanRecord,
    AiTraderRecord,
)
from wiib_agent.trader.service import reconcile_trader_plans
from wiib_agent.trader.store import TraderRepository
from wiib_common.enums import AgentLang

logger = logging.getLogger(__name__)

BAR_MS = 5 * 60_000
WAIT_MS = 24 * 3_600_000
MAX_AGE_MS = 7 * 24 * 3_600_000
MAX_MODEL_CALLS = 16
TIMEOUT_SECONDS = 1800
RETRY_DELAYS_MS: tuple[int, ...] = (3_600_000, 24 * 3_600_000)

DEBRIEF_TOOL_NAMES: tuple[str, ...] = (
    "round_detail",
    "trade_history",
    "klines",
    "indicators",
    "kline_structure",
    "news_archive",
)


@dataclass(frozen=True)
class DebriefDue:
    position: dict[str, Any]
    plan: AiTraderPlanRecord


class RunningDebriefs:
    """Tracks which position each trader is currently debriefing."""

    def __init__(self) -> None:
        self._running: dict[int, int] = {}

    def start(self, trader_id: int, position_id: int) -> None:
        self._running[trader_id] = position_id

    def end(self, trader_id: int) -> None:
        self._running.pop(trader_id, None)

    def current_position(self, trader_id: int) -> int | None:
        return self._running.get(trader_id)

    def is_running(self, trader_id: int, position_id: int) -> bool:
        return self._running.get(trader_id) == position_id


class DebriefRunner:
    """Single-trade ReAct debrief agent writing `DEBRIEF` decision rows without mutating the ledger."""

    BAR_MS = BAR_MS
    WAIT_MS = WAIT_MS
    MAX_AGE_MS = MAX_AGE_MS
    MAX_MODEL_CALLS = MAX_MODEL_CALLS
    TIMEOUT_SECONDS = TIMEOUT_SECONDS
    RETRY_DELAYS_MS = RETRY_DELAYS_MS

    def __init__(
        self,
        repo: TraderRepository,
        sim_client: SimTradeClientProtocol,
        llm_factory: LlmClientFactory,
        ledger: ExperienceLedger,
        *,
        react_loop: ReactLoopRunner | None = None,
        tool_builder: ToolBuilderProtocol | None = None,
        prompts: PromptCatalogProtocol | None = None,
        lang_resolver: UserLangResolverProtocol | None = None,
        running: RunningDebriefs | None = None,
        timeout_seconds: int = TIMEOUT_SECONDS,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        self._repo = repo
        self._sim = sim_client
        self._llm_factory = llm_factory
        self._ledger = ledger
        self._react_loop = react_loop or SimpleReactLoopRunner()
        self._tool_builder = tool_builder
        self._prompts = prompts or get_default_prompt_catalog()
        self._lang_resolver = lang_resolver or DefaultUserLangResolver()
        self._parser = ExperienceOpParser(self._prompts)
        self._running = running or RunningDebriefs()
        self.timeout_seconds = timeout_seconds
        self._clock_ms = clock_ms

    @classmethod
    def due_at(cls, close_ms: int) -> int:
        close_bar = close_ms - (close_ms % cls.BAR_MS)
        return close_bar + cls.WAIT_MS + cls.BAR_MS

    @classmethod
    def ready(cls, close_ms: int, now: int) -> bool:
        return now >= cls.due_at(close_ms)

    @classmethod
    def manual_ready(cls, close_ms: int, now: int) -> bool:
        close_bar = close_ms - (close_ms % cls.BAR_MS)
        return now >= close_bar + 2 * cls.BAR_MS

    @classmethod
    def attemptable(cls, attempts: Sequence[AiTraderDecisionRecord], due_ms: int, now: int) -> bool:
        """Allow up to 3 total attempts after due_ms (initial + 1h retry + 24h retry)."""
        failed = [d.wake_time for d in attempts if d.wake_time >= due_ms and d.status != DECISION_STATUS_OK]
        if not failed:
            return True
        if len(failed) > len(cls.RETRY_DELAYS_MS):
            return False
        last_failed = max(failed)
        return now >= last_failed + cls.RETRY_DELAYS_MS[len(failed) - 1]

    def is_running_position(self, trader_id: int, position_id: int) -> bool:
        return self._running.is_running(trader_id, position_id)

    def _is_interrupted(self, d: AiTraderDecisionRecord) -> bool:
        if not d.error:
            return False
        return any(self._prompts.get(lang, "debrief.error.interrupted") == d.error for lang in (AgentLang.ZH, AgentLang.EN))

    async def next_due(self, trader: AiTraderRecord, now: int | None = None) -> DebriefDue | None:
        ts = self._clock_ms() if now is None else now
        if trader.sim_user_id is None:
            return None
        oldest = ts - self.MAX_AGE_MS
        closed_positions = await self._sim.get_closed_positions(trader.sim_user_id, limit=200)
        await reconcile_trader_plans(self._repo, self._sim, trader, closed_positions=closed_positions)
        closed_plans = await self._repo.list_plans(trader.id, trader.round_no, status=PLAN_STATUS_CLOSED)
        plan_by_pos: dict[int, AiTraderPlanRecord] = {}
        for p in closed_plans:
            if (
                not p.stale
                and p.position_id is not None
                and p.review_id is None
                and (p.closed_wake_time is None or p.closed_wake_time >= oldest)
            ):
                plan_by_pos.setdefault(p.position_id, p)
        if not plan_by_pos:
            return None

        attempts_rows = await self._repo.list_debrief_attempts(trader.id, trader.round_no, plan_by_pos.keys())
        attempts_by_pos: dict[int, list[AiTraderDecisionRecord]] = {}
        for d in attempts_rows:
            if d.position_id is not None and not self._is_interrupted(d):
                attempts_by_pos.setdefault(d.position_id, []).append(d)

        for pid in list(plan_by_pos):
            if any(d.status == DECISION_STATUS_OK for d in attempts_by_pos.get(pid, [])):
                plan_by_pos.pop(pid, None)
        if not plan_by_pos:
            return None

        candidates: list[tuple[int, dict[str, Any]]] = []
        for pos in closed_positions:
            pid = int(pos.get("id", 0))
            if pid not in plan_by_pos:
                continue
            close_ms = dt_to_ms(pos.get("updatedAt") or pos.get("updated_at"))
            if (
                close_ms >= oldest
                and self.ready(close_ms, ts)
                and self.attemptable(attempts_by_pos.get(pid, []), self.due_at(close_ms), ts)
            ):
                candidates.append((close_ms, pos))
        if not candidates:
            return None
        candidates.sort(key=lambda pair: pair[0])
        chosen_pos = candidates[0][1]
        return DebriefDue(position=chosen_pos, plan=plan_by_pos[int(chosen_pos["id"])])

    async def manual_due(
        self, trader: AiTraderRecord, position_id: int, now: int | None = None
    ) -> tuple[DebriefDue | None, str | None]:
        ts = self._clock_ms() if now is None else now
        if trader.sim_user_id is None:
            return None, "trader.debrief.notFound"
        closed = await self._sim.get_closed_positions(trader.sim_user_id, limit=200)
        await reconcile_trader_plans(self._repo, self._sim, trader, closed_positions=closed)
        pos = next((p for p in closed if int(p.get("id", -1)) == position_id), None)
        if pos is None:
            return None, "trader.debrief.notFound"
        close_ms = dt_to_ms(pos.get("updatedAt") or pos.get("updated_at"))
        if not self.manual_ready(close_ms, ts):
            return None, "trader.debrief.tooEarly"
        plan = await self._repo.get_plan_by_position(trader.id, trader.round_no, position_id)
        if plan is None:
            return None, "trader.debrief.noPlan"
        if plan.stale:
            return None, "trader.debrief.stale"
        attempts = await self._repo.list_debrief_attempts(trader.id, trader.round_no, [position_id])
        if any(d.status == DECISION_STATUS_OK for d in attempts):
            return None, "trader.debrief.done"
        return DebriefDue(position=pos, plan=plan), None

    async def debrief(self, trader: AiTraderRecord, due: DebriefDue) -> AiTraderDecisionRecord:
        pos_id = int(due.position["id"])
        self._running.start(trader.id, pos_id)
        try:
            decision = await self._run_debrief_row(trader, due)
            await self._repo.insert_decision(decision)
            return decision
        finally:
            self._running.end(trader.id)

    async def _run_debrief_row(self, trader: AiTraderRecord, due: DebriefDue) -> AiTraderDecisionRecord:
        start = self._clock_ms()
        deadline_ms = now_ms() + self.timeout_seconds * 1000
        lang = await self._lang_resolver.of(trader.user_id)
        pos = due.position
        pos_id = int(pos["id"])
        decision = AiTraderDecisionRecord(
            trader_id=trader.id,
            round_no=trader.round_no,
            wake_time=start,
            interval_code=trader.interval_code,
            kind=KIND_DEBRIEF,
            position_id=pos_id,
            status=DECISION_STATUS_OK,
        )
        trace = WakeTrace(trader.id, KIND_DEBRIEF, None, start, self.timeout_seconds, None, 0, 0)

        try:
            actives = [e for e in await self._ledger.active(trader.id, trader.round_no) if e.kind != KIND_FINDING]
            system_prompt = self._prompts.get(lang, "debrief.system")
            user_prompt = self._build_user_prompt(trader, pos, due.plan, actives, start, lang)
            trace.prompt(system_prompt, user_prompt)

            endpoint = await self._llm_factory.resolve_endpoint(trader.user_id, endpoint_id=trader.llm_endpoint_id)
            if endpoint is None:
                raise RuntimeError("No BYOK LLM endpoint configured")

            tools: list[ToolDef] = []
            if self._tool_builder is not None:
                tools = self._tool_builder.build_debrief_tools(
                    {"trader": trader, "lang": lang, "position": pos, "plan": due.plan}
                )
            else:
                tools = self._default_readonly_tools(trader)

            client = await self._llm_factory.build_client(
                trader.user_id,
                endpoint=endpoint,
                system_prompt=system_prompt,
                tools=tools,
                web_search=False,
            )

            actions_log: list[dict[str, Any]] = []
            opts = ReactLoopOptions(
                max_calls=self.MAX_MODEL_CALLS,
                streaming=False,
                deadline_ms=deadline_ms,
                on_model_start=lambda _n: trace.call_start(),
                on_model_end=lambda _n, msg: trace.call_end(msg.content, msg.tool_calls),
                on_tool_result=lambda tr, skipped: (
                    trace.tool_skipped(tr.id, tr.name, tr.content)
                    if skipped
                    else trace.tool_result(tr.id, tr.name, tr.content),
                    actions_log.append({"tool": tr.name, "status": "not_attempted" if skipped else "ok"}),
                ),
                not_executed_text=self._prompts.get(lang, "llm.callLimit.notExecuted"),
                last_call_notice=self._prompts.get(lang, "llm.callLimit.lastCall"),
            )
            result = await self._react_loop.run(client, [LlmMessage.user(user_prompt)], opts)
            decision.actions_json = dumps_json(actions_log)
            decision.tool_calls = len(actions_log)
            decision.model_calls = result.usage.model_calls
            decision.prompt_tokens = result.usage.prompt_tokens
            decision.completion_tokens = result.usage.completion_tokens
            decision.total_tokens = result.usage.total_tokens
            decision.cached_tokens = result.usage.cached_tokens

            output = (result.final_text or "").strip()
            if not output:
                decision.status = DECISION_STATUS_ERROR
                decision.error = self._prompts.get(lang, "debrief.error.emptyOutput")
            else:
                decision.reasoning = output
                rows = self._parser.debrief_classifies(output)
                if rows is None:
                    decision.status = DECISION_STATUS_ERROR
                    decision.error = self._prompts.get(lang, "debrief.error.noClassify")
                elif not rows and len(actives) > 0:
                    decision.status = DECISION_STATUS_ERROR
                    decision.error = self._prompts.get(lang, "debrief.error.noClassifyRows")
                else:
                    decision.status = DECISION_STATUS_OK
        except Exception as exc:
            decision.status = DECISION_STATUS_ERROR
            if isinstance(exc, TimeoutError):
                decision.error = self._prompts.get(lang, "debrief.error.timeout", {"seconds": self.timeout_seconds})
            else:
                decision.error = str(exc) or type(exc).__name__
            logger.warning("[DebriefRunner] failed traderId=%s posId=%s: %s", trader.id, pos_id, decision.error)

        decision.latency_ms = self._clock_ms() - start
        trace.end(
            decision.status,
            decision.error,
            None,
            decision.latency_ms,
            decision.model_calls,
            decision.total_tokens,
        )
        decision.trace_json = trace.to_json()
        return decision

    def _build_user_prompt(
        self,
        trader: AiTraderRecord,
        pos: dict[str, Any],
        plan: AiTraderPlanRecord,
        actives: Sequence[Any],
        now: int,
        lang: AgentLang,
    ) -> str:
        open_ms = dt_to_ms(pos.get("createdAt") or pos.get("created_at"))
        close_ms = dt_to_ms(pos.get("updatedAt") or pos.get("updated_at"))
        hours_since = max(0, (now - close_ms) // 3_600_000)
        subject = self._prompts.get(
            lang,
            "debrief.label.subject",
            {
                "id": pos.get("id"),
                "symbol": pos.get("symbol", ""),
                "side": pos.get("side", ""),
                "opened": format_sgt(open_ms),
                "closed": format_sgt(close_ms),
                "since": f"{hours_since}h",
                "now": format_sgt(now),
            },
        )
        owner_block = (
            trader.custom_prompt
            if (trader.custom_prompt and trader.custom_prompt.strip())
            else self._prompts.get(lang, "debrief.label.ownerInstructionsEmpty")
        )
        facts = (
            f"[{pos.get('id')}] {pos.get('symbol')} {pos.get('side')} playType={plan.play_type or 'OTHER'} "
            f"entry={pos.get('entryPrice') or pos.get('entry_price')} "
            f"close={pos.get('closedPrice') or pos.get('closed_price')} "
            f"pnl={pos.get('closedPnl') or pos.get('closed_pnl')}\n"
            f"Invalidation: {plan.invalidation_condition}"
        )
        ledger_lines = "\n".join(f"#{e.id} [{e.kind}/{e.direction}] {e.text}" for e in actives) or "(empty)"
        return "\n\n".join(
            [
                subject,
                f"{self._prompts.get(lang, 'debrief.label.ownerInstructions')}\n{owner_block}",
                facts,
                f"[Active Ledger]\n{ledger_lines}",
                self._prompts.get(lang, "debrief.label.closing"),
                self._prompts.get(lang, "debrief.label.outputLanguage"),
            ]
        )

    def _default_readonly_tools(self, trader: AiTraderRecord) -> list[ToolDef]:
        """Fallback read-only tool stubs when no external `ToolBuilderProtocol` is supplied."""

        async def _round_detail(decisionId: int = 0, call: int | None = None) -> str:  # noqa: N803
            d = await self._repo.get_decision_trace(decisionId)
            return d.trace_json if (d is not None and d.trader_id == trader.id and d.trace_json) else "{}"

        async def _trade_history(positionId: int | None = None) -> str:  # noqa: N803
            if trader.sim_user_id is None:
                return "[]"
            closed = await self._sim.get_closed_positions(trader.sim_user_id, limit=50)
            if positionId is not None:
                closed = [p for p in closed if int(p.get("id", -1)) == positionId]
            return dumps_json(closed)

        async def _stub(**kwargs: Any) -> str:
            return dumps_json({"available": False, "args": kwargs})

        return [
            ToolDef("round_detail", "Read trace of a decision round", {"type": "object"}, _round_detail),
            ToolDef("trade_history", "Read closed trade history", {"type": "object"}, _trade_history),
            ToolDef("klines", "Read historical OHLCV klines", {"type": "object"}, _stub),
            ToolDef("indicators", "Read historical indicators", {"type": "object"}, _stub),
            ToolDef("kline_structure", "Read historical kline swing structure", {"type": "object"}, _stub),
            ToolDef("news_archive", "Read historical news archive", {"type": "object"}, _stub),
        ]
