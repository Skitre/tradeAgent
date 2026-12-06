"""Device 3: Unified Daily Review Workflow (`ReviewRunner`, `ReviewMaterialAssembler`, `ReviewScheduler`).

- Triggered daily at 08:00 SGT (00:00 UTC) via 5m kline close clock, or on-demand via REST.
- Per-trader review semaphore strictly separate from trader wake locks.
- `has_material()` zero-token skip when no debriefed trades and no new open actions exist in window.
- Single tool-less LLM call (`REVIEW_TIMEOUT_SECONDS = 600`) with 6 code-computed sections:
  1. Overall round stats (equity, win rate, PnL, drawdown)
  2. Play-type breakdown + counterfactual stop/target replay metrics
  3. Up to 20 debriefed closed trades in the 24h-lagged window
  4. Period market OHLC summary for trader's symbols
  5. Watch hit/miss audit (`ai_trader_watch`)
  6. Active Experience Ledger + tallies
- Applies parsed ops + merged debrief classifications into `ExperienceLedger`, marks plans reviewed,
  settles promotions/demotions/retirements, renders & writes `ai_trader.memory` + `memory_after`.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from wiib_agent.devices.protocols import (
    DefaultUserLangResolver,
    KlineClosedEventData,
    LlmClientFactory,
    LlmMessage,
    MarketDataProviderProtocol,
    PromptCatalogProtocol,
    SimTradeClientProtocol,
    UserLangResolverProtocol,
    decimal_str,
    dt_to_ms,
    format_sgt_short,
    get_default_prompt_catalog,
    now_ms,
    sgt_day,
)
from wiib_agent.learning.debrief_runner import WAIT_MS, DebriefRunner
from wiib_agent.learning.experience_ledger import (
    KIND_FINDING,
    ChangeKind,
    ClassifyOp,
    ExperienceLedger,
    ExperienceOpParser,
    ExperienceRecord,
    LedgerChange,
    LedgerOp,
    PeriodTrade,
)
from wiib_agent.trader.live_hub import WakeTrace
from wiib_agent.trader.models import (
    DECISION_STATUS_ERROR,
    DECISION_STATUS_OK,
    INITIAL_BALANCE,
    KIND_REVIEW,
    PLAN_STATUS_CLOSED,
    STATUS_LIQUIDATED,
    STATUS_RUNNING,
    WAKE_KINDS,
    WATCH_STATUS_FIRED,
    AiTraderDecisionRecord,
    AiTraderPlanRecord,
    AiTraderRecord,
    WakeIntervals,
)
from wiib_agent.trader.service import reconcile_trader_plans
from wiib_agent.trader.store import TraderRepository
from wiib_common.enums import AgentLang

logger = logging.getLogger(__name__)

REVIEW_TIMEOUT_SECONDS = 600
REVIEW_INTERVAL_CODE = "1d"
WINDOW_LAG_MS = WAIT_MS
MAX_REVIEW_TRADES = 20
REVIEWED_STATUSES: tuple[str, ...] = (STATUS_RUNNING, STATUS_LIQUIDATED)


@dataclass
class ReviewMaterial:
    stats_block: str
    play_stats_block: str
    cases_block: str
    market_block: str
    watch_block: str
    ledger_block: str
    plan_ids: list[int] = field(default_factory=list)
    trades: dict[int, PeriodTrade] = field(default_factory=dict)
    debrief_classifies_by_pos: dict[int, list[ClassifyOp]] = field(default_factory=dict)
    actives: list[ExperienceRecord] = field(default_factory=list)
    gap_allowed_pairs: dict[int, set[int]] = field(default_factory=dict)

    def gap_lines(self, ops: Sequence[LedgerOp]) -> dict[int, list[ClassifyOp]]:
        """Filter `#id` classify lines from the review LLM to only entries created AFTER a trade's debrief."""
        out: dict[int, list[ClassifyOp]] = {}
        for op in ops:
            if not isinstance(op, ClassifyOp):
                continue
            for m in op.marks:
                allowed_exps = self.gap_allowed_pairs.get(m.position_id, set())
                if op.id in allowed_exps:
                    out.setdefault(m.position_id, []).append(ClassifyOp(id=op.id, marks=(m,)))
        return out

    def merged_classifies(self, extra_gap_lines: dict[int, list[ClassifyOp]]) -> list[ClassifyOp]:
        combined: dict[int, list[ClassifyOp]] = {
            pid: list(lines) for pid, lines in self.debrief_classifies_by_pos.items()
        }
        for pid, lines in extra_gap_lines.items():
            combined.setdefault(pid, []).extend(lines)
        return ExperienceLedger.merge_debriefs(combined, self.actives)


class ReviewMaterialAssembler:
    """Computes the 6 deterministic prompt sections for Unified Daily Review."""

    def __init__(
        self,
        repo: TraderRepository,
        sim_client: SimTradeClientProtocol,
        ledger: ExperienceLedger,
        *,
        market_data: MarketDataProviderProtocol | None = None,
        prompts: PromptCatalogProtocol | None = None,
    ) -> None:
        self._repo = repo
        self._sim = sim_client
        self._ledger = ledger
        self._market = market_data
        self._prompts = prompts or get_default_prompt_catalog()
        self._parser = ExperienceOpParser(self._prompts)

    async def last_review(self, trader_id: int, round_no: int) -> AiTraderDecisionRecord | None:
        rows = await self._repo.list_decisions(trader_id, round_no, limit=1, kinds=[KIND_REVIEW])
        ok_rows = [r for r in rows if r.status == DECISION_STATUS_OK]
        return ok_rows[0] if ok_rows else None

    async def _collect_batch(
        self, trader: AiTraderRecord, to_ms: int
    ) -> list[tuple[dict[str, Any], AiTraderPlanRecord, AiTraderDecisionRecord]]:
        if trader.sim_user_id is None:
            return []
        closed_positions = await self._sim.get_closed_positions(trader.sim_user_id, limit=200)
        await reconcile_trader_plans(self._repo, self._sim, trader, closed_positions=closed_positions)
        plans = await self._repo.list_plans(trader.id, trader.round_no, status=PLAN_STATUS_CLOSED)
        plan_by_pos: dict[int, AiTraderPlanRecord] = {}
        for p in plans:
            if not p.stale and p.position_id is not None and p.review_id is None:
                plan_by_pos.setdefault(p.position_id, p)
        if not plan_by_pos:
            return []

        debrief_rows = await self._repo.list_debrief_attempts(trader.id, trader.round_no, plan_by_pos.keys())
        ok_debrief: dict[int, AiTraderDecisionRecord] = {}
        for d in debrief_rows:
            if d.position_id is not None and d.status == DECISION_STATUS_OK:
                ok_debrief.setdefault(d.position_id, d)
        if not ok_debrief:
            return []

        batch: list[tuple[int, dict[str, Any], AiTraderPlanRecord, AiTraderDecisionRecord]] = []
        for pos in closed_positions:
            pid = int(pos.get("id", 0))
            if pid not in ok_debrief or pid not in plan_by_pos:
                continue
            close_ms = dt_to_ms(pos.get("updatedAt") or pos.get("updated_at"))
            if close_ms <= to_ms:
                batch.append((close_ms, pos, plan_by_pos[pid], ok_debrief[pid]))
        batch.sort(key=lambda item: item[0])
        return [(pos, plan, debrief) for _, pos, plan, debrief in batch[:MAX_REVIEW_TRADES]]

    async def has_new_material(self, trader: AiTraderRecord, from_ms: int, to_ms: int) -> bool:
        batch = await self._collect_batch(trader, to_ms)
        if batch:
            return True
        decisions = await self._repo.list_decisions(
            trader.id, trader.round_no, limit=100, from_ms=from_ms, to_ms=to_ms, kinds=WAKE_KINDS
        )
        return any(d.actions_json and '"open_position"' in d.actions_json for d in decisions)

    async def assemble(
        self, trader: AiTraderRecord, from_ms: int, to_ms: int, lang: AgentLang
    ) -> ReviewMaterial:
        batch = await self._collect_batch(trader, to_ms)

        # 1. Overall round stats (equity, win rate, PnL, drawdown)
        curve = await self._repo.equity_curve(trader.id, trader.round_no)
        window_eqs = [
            d.equity for d in curve if d.equity is not None and from_ms <= d.wake_time <= to_ms
        ]
        start_eq = window_eqs[0] if window_eqs else INITIAL_BALANCE
        end_eq = window_eqs[-1] if window_eqs else start_eq
        ret_pct = (
            ((end_eq - start_eq) / start_eq * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            if start_eq > 0
            else Decimal("0")
        )
        max_dd = self._max_drawdown_pct(window_eqs)
        wins = sum(1 for pos, _, _ in batch if Decimal(str(pos.get("closedPnl") or pos.get("closed_pnl") or "0")) > 0)
        losses = sum(1 for pos, _, _ in batch if Decimal(str(pos.get("closedPnl") or pos.get("closed_pnl") or "0")) < 0)
        total_pnl = sum(
            (Decimal(str(pos.get("closedPnl") or pos.get("closed_pnl") or "0")) for pos, _, _ in batch),
            Decimal("0"),
        )
        win_rate = (
            (Decimal(wins) * Decimal("100") / Decimal(len(batch))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            if batch
            else Decimal("0")
        )
        stats_block = "\n".join(
            [
                self._prompts.get(lang, "reviewer.label.statsHeader"),
                self._prompts.get(
                    lang,
                    "reviewer.label.statsEquity",
                    {"start": decimal_str(start_eq), "end": decimal_str(end_eq), "pct": decimal_str(ret_pct)},
                ),
                self._prompts.get(lang, "reviewer.label.statsDrawdown", {"dd": decimal_str(max_dd)}),
                (
                    self._prompts.get(
                        lang,
                        "reviewer.label.statsClosed",
                        {
                            "n": len(batch),
                            "wins": wins,
                            "losses": losses,
                            "winRate": decimal_str(win_rate),
                            "pnl": ExperienceLedger.format_money(total_pnl),
                        },
                    )
                    if batch
                    else self._prompts.get(lang, "reviewer.label.noClosed")
                ),
            ]
        )

        # 2. Play-type breakdown + counterfactual stop/target replay summary
        play_groups: dict[str, list[Decimal]] = {}
        for pos, plan, _ in batch:
            pt = plan.play_type or "OTHER"
            pnl = Decimal(str(pos.get("closedPnl") or pos.get("closed_pnl") or "0"))
            play_groups.setdefault(pt, []).append(pnl)
        play_lines = ["[Play-Type Breakdown & Counterfactual Summary]"]
        for pt, pnls in sorted(play_groups.items()):
            w = sum(1 for x in pnls if x > 0)
            net = sum(pnls, Decimal("0"))
            play_lines.append(f"- {pt}: n={len(pnls)} wins={w} net={ExperienceLedger.format_money(net)}")
        play_stats_block = "\n".join(play_lines) if play_groups else ""

        # 3. Up to 20 debriefed closed trades in the 24h-lagged window
        plan_ids: list[int] = []
        period_trades: dict[int, PeriodTrade] = {}
        debrief_classifies: dict[int, list[ClassifyOp]] = {}
        case_lines = [self._prompts.get(lang, "reviewer.label.casesHeader", {"guide": ""})]
        if not batch:
            case_lines.append(self._prompts.get(lang, "reviewer.label.casesNone"))
        for pos, plan, debrief in batch:
            pid = int(pos["id"])
            plan_ids.append(plan.id)
            pnl = Decimal(str(pos.get("closedPnl") or pos.get("closed_pnl") or "0"))
            close_ms = dt_to_ms(pos.get("updatedAt") or pos.get("updated_at"))
            period_trades[pid] = PeriodTrade(
                net=pnl,
                closed_day=sgt_day(close_ms),
                open_round_from=plan.opened_wake_time,
                open_round_to=plan.opened_wake_time,
            )
            parsed_cls = self._parser.debrief_classifies(debrief.reasoning or "") or []
            debrief_classifies[pid] = parsed_cls
            body = self._parser.debrief_body(debrief.reasoning or "")
            case_lines.append(
                f"[{pid}] {pos.get('symbol')} {pos.get('side')} ({plan.play_type or 'OTHER'}) "
                f"pnl={ExperienceLedger.format_money(pnl)}\n{body}"
            )
        cases_block = "\n".join(case_lines)

        # 4. Period market OHLC summary for trader's symbols
        market_lines = ["[Period Market OHLC Summary]"]
        for sym in trader.symbol_list:
            if self._market is not None:
                bars = await self._market.load_klines(sym, "1h", from_ms, to_ms)
                if bars:
                    o = bars[0].open
                    h = max(b.high for b in bars)
                    low = min(b.low for b in bars)
                    c = bars[-1].close
                    chg = ((c - o) / o * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if o > 0 else Decimal("0")
                    market_lines.append(
                        f"- {sym}: O={decimal_str(o)} H={decimal_str(h)} L={decimal_str(low)} C={decimal_str(c)} ({chg}%)"
                    )
                    continue
            market_lines.append(f"- {sym}: (no bars in window)")
        market_block = "\n".join(market_lines)

        # 5. Watch hit/miss audit
        watches = await self._repo.list_watches_in_window(trader.id, trader.round_no, from_ms, to_ms)
        watch_lines = ["[Watch Hit/Miss Audit]"]
        if not watches:
            watch_lines.append("(none)")
        for w in watches:
            hit_str = (
                f"FIRED @{decimal_str(w.fired_price)}"
                if w.status == WATCH_STATUS_FIRED
                else w.status
            )
            watch_lines.append(
                f"- #{w.id} {w.symbol} {w.kind} {decimal_str(w.level)} -> {hit_str} | note={w.note}"
            )
        watch_block = "\n".join(watch_lines)

        # 6. Active Experience Ledger + tallies
        actives = await self._ledger.active(trader.id, trader.round_no)
        tallies = await self._ledger.tallies(actives)
        retired = await self._ledger.retired(trader.id, trader.round_no)
        ledger_lines = ["[Active Experience Ledger]"]
        for e in actives:
            t = tallies[e.id]
            ledger_lines.append(
                f"#{e.id} [{e.kind}/{e.slot}/{e.direction}] play={e.play_type or 'GENERAL'} "
                f"under={t.under} segUnder={t.segment_under} net={ExperienceLedger.format_money(t.net)} "
                f"kept={t.kept} broken={t.broken} | {e.text}"
            )
        if retired:
            ledger_lines.append("[Retired]")
            for r in retired:
                ledger_lines.append(f"#{r.id} {r.text} ({r.retire_reason or ''})")
        ledger_block = "\n".join(ledger_lines)

        # Gap pairs: entries created after a trade's debrief wake_time
        gap_allowed: dict[int, set[int]] = {}
        for pos, _, debrief in batch:
            pid = int(pos["id"])
            debrief_at = debrief.wake_time
            newer = {
                e.id
                for e in actives
                if e.kind != KIND_FINDING and dt_to_ms(e.created_at) > debrief_at
            }
            if newer:
                gap_allowed[pid] = newer

        return ReviewMaterial(
            stats_block=stats_block,
            play_stats_block=play_stats_block,
            cases_block=cases_block,
            market_block=market_block,
            watch_block=watch_block,
            ledger_block=ledger_block,
            plan_ids=plan_ids,
            trades=period_trades,
            debrief_classifies_by_pos=debrief_classifies,
            actives=actives,
            gap_allowed_pairs=gap_allowed,
        )

    @staticmethod
    def _max_drawdown_pct(equities: Sequence[Decimal]) -> Decimal:
        if len(equities) < 2:
            return Decimal("0")
        peak = equities[0]
        max_dd = Decimal("0")
        for eq in equities:
            if eq > peak:
                peak = eq
            if peak > 0:
                dd = (peak - eq) * Decimal("100") / peak
                if dd > max_dd:
                    max_dd = dd
        return max_dd.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


class ReviewRunner:
    """Executes one unified daily review: single tool-less LLM call -> ledger apply/settle -> memory write."""

    REVIEW_TIMEOUT_SECONDS = REVIEW_TIMEOUT_SECONDS
    REVIEW_INTERVAL_CODE = REVIEW_INTERVAL_CODE
    WINDOW_LAG_MS = WINDOW_LAG_MS

    def __init__(
        self,
        repo: TraderRepository,
        llm_factory: LlmClientFactory,
        ledger: ExperienceLedger,
        assembler: ReviewMaterialAssembler,
        *,
        prompts: PromptCatalogProtocol | None = None,
        lang_resolver: UserLangResolverProtocol | None = None,
        timeout_seconds: int = REVIEW_TIMEOUT_SECONDS,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        self._repo = repo
        self._llm_factory = llm_factory
        self._ledger = ledger
        self._assembler = assembler
        self._prompts = prompts or get_default_prompt_catalog()
        self._lang_resolver = lang_resolver or DefaultUserLangResolver()
        self._parser = ExperienceOpParser(self._prompts)
        self.timeout_seconds = timeout_seconds
        self._clock_ms = clock_ms

    @staticmethod
    def due_boundary(close_ms: int, debrief_ms: int, now: int) -> int:
        day = WakeIntervals.MS[REVIEW_INTERVAL_CODE]
        earliest = max(close_ms + WINDOW_LAG_MS, debrief_ms, now)
        return math.ceil(earliest / day) * day

    @staticmethod
    def _window_from(last: AiTraderDecisionRecord | None) -> int:
        return 0 if last is None else max(0, last.wake_time - WINDOW_LAG_MS)

    async def has_material(self, trader: AiTraderRecord, now: int | None = None) -> bool:
        ts = self._clock_ms() if now is None else now
        try:
            last = await self._assembler.last_review(trader.id, trader.round_no)
            return await self._assembler.has_new_material(trader, self._window_from(last), ts - WINDOW_LAG_MS)
        except Exception as exc:
            logger.warning("[ReviewRunner] has_material failed traderId=%s: %s", trader.id, exc)
            return False

    async def review(self, trader: AiTraderRecord, boundary_ms: int) -> AiTraderDecisionRecord | None:
        """Run unified review; returns None (zero LLM calls) when `has_material()` is False."""
        start = self._clock_ms()
        lang = await self._lang_resolver.of(trader.user_id)
        last = await self._assembler.last_review(trader.id, trader.round_no)
        from_ms = self._window_from(last)
        to_ms = boundary_ms - WINDOW_LAG_MS

        if not await self._assembler.has_new_material(trader, from_ms, to_ms):
            return None

        decision = AiTraderDecisionRecord(
            trader_id=trader.id,
            round_no=trader.round_no,
            wake_time=boundary_ms,
            interval_code=REVIEW_INTERVAL_CODE,
            kind=KIND_REVIEW,
            status=DECISION_STATUS_OK,
        )
        trace = WakeTrace(trader.id, KIND_REVIEW, None, boundary_ms, self.timeout_seconds, None, 0, 0)

        try:
            material = await self._assembler.assemble(trader, from_ms, to_ms, lang)
            system_prompt = self._prompts.get(lang, "reviewer.system")
            user_prompt = self._build_user_prompt(trader, material, from_ms, to_ms, boundary_ms, lang)
            trace.prompt(system_prompt, user_prompt)

            endpoint = await self._llm_factory.resolve_endpoint(trader.user_id, endpoint_id=trader.llm_endpoint_id)
            if endpoint is None:
                raise RuntimeError("No BYOK LLM endpoint configured")
            client = await self._llm_factory.build_client(
                trader.user_id,
                endpoint=endpoint,
                system_prompt=system_prompt,
                tools=(),
                web_search=False,
            )

            trace.call_start()
            resp = await asyncio.wait_for(
                client.call([LlmMessage.user(user_prompt)]),
                timeout=self.timeout_seconds,
            )
            output = (resp.text or "").strip()
            trace.call_end(output, [])

            if resp.usage is not None:
                decision.model_calls = resp.usage.model_calls or 1
                decision.prompt_tokens = resp.usage.prompt_tokens
                decision.completion_tokens = resp.usage.completion_tokens
                decision.total_tokens = resp.usage.total_tokens
                decision.cached_tokens = resp.usage.cached_tokens
            else:
                decision.model_calls = 1

            if not output:
                decision.status = DECISION_STATUS_ERROR
                decision.error = self._prompts.get(lang, "reviewer.error.emptyOutput")
                await self._insert(decision, trace, start)
                return decision

            parsed = self._parser.parse(output, lang)
            gap_lines = material.gap_lines(parsed.ops)
            written = [op for op in parsed.ops if not isinstance(op, ClassifyOp)]
            decision.reasoning = output

            if not written and not gap_lines and not parsed.no_updates:
                decision.status = DECISION_STATUS_ERROR
                decision.error = self._prompts.get(lang, "reviewer.error.noOps")
                await self._insert(decision, trace, start)
                return decision

            decision.status = DECISION_STATUS_OK
            await self._insert(decision, trace, start)

            all_ops: list[LedgerOp] = [*material.merged_classifies(gap_lines), *written]
            await self._ledger.apply(trader.id, trader.round_no, decision.id, all_ops, lang, material.trades)
            await self._repo.mark_plans_reviewed(material.plan_ids, decision.id)
            changes = await self._ledger.settle(
                trader.id, trader.round_no, decision.id, bool(material.trades), lang
            )
            rendered = await self._ledger.write_memory(trader, lang)
            decision.memory_after = rendered
            await self._repo.update_decision_fields(decision.id, {"memory_after": rendered})

            if changes:
                await self._append_settled(decision, changes, lang)
            return decision

        except Exception as exc:
            if decision.id:
                logger.warning("[ReviewRunner] post-insert step failed traderId=%s: %s", trader.id, exc)
                return decision
            decision.status = DECISION_STATUS_ERROR
            if isinstance(exc, TimeoutError):
                decision.error = self._prompts.get(lang, "reviewer.error.timeout", {"seconds": self.timeout_seconds})
            else:
                decision.error = str(exc) or type(exc).__name__
            await self._insert(decision, trace, start)
            return decision

    async def _insert(self, decision: AiTraderDecisionRecord, trace: WakeTrace, start: int) -> None:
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
        await self._repo.insert_decision(decision)

    async def _append_settled(
        self, decision: AiTraderDecisionRecord, changes: Sequence[LedgerChange], lang: AgentLang
    ) -> None:
        lines = [decision.reasoning or "", "", self._prompts.get(lang, "reviewer.label.settledAppendix")]
        for c in changes:
            e = c.entry
            t = c.tally
            if c.kind == ChangeKind.PROMOTED:
                line = self._prompts.get(
                    lang,
                    "reviewer.label.settledPromoted",
                    {
                        "id": e.id,
                        "n": t.segment_under,
                        "days": t.segment_days,
                        "net": ExperienceLedger.format_money(t.segment_net),
                        "text": e.text,
                    },
                )
            elif c.kind == ChangeKind.DEMOTED:
                line = self._prompts.get(
                    lang,
                    "reviewer.label.settledDemoted",
                    {
                        "id": e.id,
                        "n": t.segment_under,
                        "net": ExperienceLedger.format_money(t.segment_net),
                        "text": e.text,
                    },
                )
            else:
                line = self._prompts.get(
                    lang,
                    "reviewer.label.settledRetired",
                    {"id": e.id, "n": ExperienceLedger.IDLE_RETIRE, "text": e.text},
                )
            lines.append(f"- {line}")
        decision.reasoning = "\n".join(lines)
        await self._repo.update_decision_fields(decision.id, {"reasoning": decision.reasoning})

    def _build_user_prompt(
        self,
        trader: AiTraderRecord,
        m: ReviewMaterial,
        from_ms: int,
        to_ms: int,
        boundary_ms: int,
        lang: AgentLang,
    ) -> str:
        from_txt = self._prompts.get(lang, "reviewer.label.windowStart") if from_ms == 0 else format_sgt_short(from_ms)
        window_line = self._prompts.get(
            lang,
            "reviewer.label.window",
            {"from": from_txt, "to": format_sgt_short(to_ms), "now": format_sgt_short(boundary_ms)},
        )
        owner = (
            trader.custom_prompt
            if (trader.custom_prompt and trader.custom_prompt.strip())
            else self._prompts.get(lang, "reviewer.label.ownerInstructionsEmpty")
        )
        sections = [
            window_line,
            f"{self._prompts.get(lang, 'reviewer.label.ownerInstructions')}\n{owner}",
            m.stats_block,
        ]
        if m.play_stats_block:
            sections.append(m.play_stats_block)
        sections.extend(
            [
                m.cases_block,
                m.market_block,
                m.watch_block,
                m.ledger_block,
                self._prompts.get(lang, "reviewer.label.closing"),
                self._prompts.get(lang, "reviewer.label.outputLanguage"),
            ]
        )
        return "\n\n".join(sections)


class ReviewScheduler:
    """08:00 SGT (00:00 UTC) daily unified review + 5m debrief scan with per-trader review semaphore."""

    STALE_EVENT_MS = 300_000

    def __init__(
        self,
        repo: TraderRepository,
        debrief_runner: DebriefRunner,
        review_runner: ReviewRunner,
        *,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        self._repo = repo
        self._debrief = debrief_runner
        self._review = review_runner
        self._clock_ms = clock_ms
        self._slots: dict[int, asyncio.Semaphore] = {}
        self._held: set[int] = set()
        self._last_boundary = -1
        self._open = True

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def _slot(self, trader_id: int) -> asyncio.Semaphore:
        return self._slots.setdefault(trader_id, asyncio.Semaphore(1))

    def is_busy(self, trader_id: int) -> bool:
        return (not self._open) or (trader_id in self._held) or self._slot(trader_id).locked()

    def try_occupy(self, trader_id: int) -> bool:
        if not self._open or trader_id in self._held:
            return False
        sem = self._slot(trader_id)
        if sem.locked():
            return False
        # Acquire synchronously (safe in single-threaded asyncio loop because not locked)
        sem._value -= 1  # noqa: SLF001
        self._held.add(trader_id)
        return True

    def release(self, trader_id: int) -> None:
        if trader_id in self._held:
            self._held.discard(trader_id)
            self._slot(trader_id).release()

    async def on_kline_closed(self, event: KlineClosedEventData) -> None:
        if event.interval.lower() != "5m":
            return
        boundary = event.close_time + 1
        if self._clock_ms() - boundary > self.STALE_EVENT_MS:
            return
        if boundary <= self._last_boundary:
            return
        self._last_boundary = boundary
        is_daily = boundary % WakeIntervals.MS["1d"] == 0  # 00:00 UTC == 08:00 SGT
        traders = await self._repo.list_by_status(REVIEWED_STATUSES)
        for t in traders:
            if not t.review_enabled:
                continue
            if is_daily:
                asyncio.create_task(self._run_unified(t.id, boundary))
            else:
                asyncio.create_task(self._debrief_if_due(t.id))

    async def _debrief_if_due(self, trader_id: int) -> None:
        if not self.try_occupy(trader_id):
            return
        try:
            trader = await self._eligible(trader_id)
            if trader is None:
                return
            due = await self._debrief.next_due(trader, self._clock_ms())
            if due is not None:
                await self._debrief.debrief(trader, due)
        finally:
            self.release(trader_id)

    async def _run_unified(self, trader_id: int, boundary: int) -> None:
        sem = self._slot(trader_id)
        await sem.acquire()
        self._held.add(trader_id)
        try:
            if not self._open:
                return
            trader = await self._eligible(trader_id)
            if trader is not None:
                await self._review.review(trader, boundary)
        finally:
            self._held.discard(trader_id)
            sem.release()

    async def _eligible(self, trader_id: int) -> AiTraderRecord | None:
        t = await self._repo.get_trader(trader_id)
        if t is None or t.status not in REVIEWED_STATUSES or not t.review_enabled:
            return None
        return t
