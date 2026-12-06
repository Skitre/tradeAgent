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
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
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
from wiib_agent.learning.case_files import CaseFileBuilder, CaseFileRenderer, humanize_duration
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
from wiib_agent.trader.wake_context import (
    DecisionText,
    PlayStatsAssembler,
    WatchText,
    money_str,
    num_str,
)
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
        self._case_builder = CaseFileBuilder(market_data)
        self._case_renderer = CaseFileRenderer(self._prompts)
        self._play_stats = PlayStatsAssembler(self._prompts)
        self._decision_text = DecisionText(self._prompts)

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
        all_plans = await self._repo.list_plans(trader.id, trader.round_no)
        closed_positions = (
            await self._sim.get_closed_positions(trader.sim_user_id, limit=PlayStatsAssembler.FETCH_LIMIT)
            if trader.sim_user_id is not None
            else []
        )
        play_stats_block = (
            await self._play_stats.assemble_with_replay(closed_positions, all_plans, self._case_builder, lang)
        ) or ""

        # 3. Up to 20 debriefed closed trades in the 24h-lagged window (with CaseFiles & Replay)
        plan_ids: list[int] = []
        period_trades: dict[int, PeriodTrade] = {}
        debrief_classifies: dict[int, list[ClassifyOp]] = {}
        actives = await self._ledger.active(trader.id, trader.round_no)
        tallies = await self._ledger.tallies(actives)
        retired = await self._ledger.retired(trader.id, trader.round_no)
        gap_allowed: dict[int, set[int]] = {}
        built_cases = [await self._case_builder.build(pos, plan) for pos, plan, _ in batch]
        debrief_by_pid = {int(pos["id"]): debrief for pos, _, debrief in batch}

        case_lines: list[str] = [
            self._prompts.get(lang, "reviewer.label.casesHeader", {"guide": self._case_renderer.guide(lang)})
        ]
        if not built_cases:
            case_lines.append(self._prompts.get(lang, "reviewer.label.casesNone"))
        else:
            for grp in CaseFileBuilder.groups(built_cases):
                play_lbl = grp.play_type or self._prompts.get(lang, "reviewer.label.caseGeneral")
                case_lines.append(
                    self._prompts.get(
                        lang,
                        "reviewer.label.caseGroup",
                        {
                            "play": play_lbl,
                            "n": len(grp.trades),
                            "wins": grp.wins,
                            "net": ExperienceLedger.format_money(grp.net),
                        },
                    )
                )
                for c in grp.trades:
                    pid = int(c.pos["id"])
                    assert c.plan is not None
                    plan_ids.append(c.plan.id)
                    debrief = debrief_by_pid[pid]
                    pnl = c.net if c.net is not None else Decimal("0")
                    close_ms = dt_to_ms(c.pos.get("updatedAt") or c.pos.get("updated_at"))
                    period_trades[pid] = PeriodTrade(
                        net=pnl,
                        closed_day=sgt_day(close_ms),
                        open_round_from=c.plan.opened_wake_time,
                        open_round_to=c.plan.opened_wake_time,
                    )
                    parsed_cls = self._parser.debrief_classifies(debrief.reasoning or "") or []
                    debrief_classifies[pid] = parsed_cls
                    newer = {
                        e.id
                        for e in actives
                        if e.kind != KIND_FINDING and dt_to_ms(e.created_at) > debrief.wake_time
                    }
                    if newer:
                        gap_allowed[pid] = newer

                    case_lines.append(self._case_renderer.render(c, lang).rstrip("\n"))
                    after_close = humanize_duration(self._prompts, max(0, debrief.wake_time - close_ms), lang)
                    case_lines.append(self._prompts.get(lang, "reviewer.label.caseDebrief", {"after": after_close}))
                    body = self._parser.debrief_body(debrief.reasoning or "")
                    for line in body.splitlines():
                        case_lines.append(f"  {line}")
                    if newer:
                        ids_text = ", ".join(f"#{eid}" for eid in sorted(newer))
                        case_lines.append(self._prompts.get(lang, "reviewer.label.caseGap", {"ids": ids_text}))

            replays = [c.replay for c in built_cases if c.replay is not None]
            if replays:
                case_lines.append(self._prompts.get(lang, "reviewer.label.caseReplaySummary"))
                case_lines.append(self._play_stats.replay_lines(replays, lang).rstrip("\n"))

        # Positions held during the window outside this batch
        in_batch_pids = {int(c.pos["id"]) for c in built_cases}
        open_positions = (
            await self._sim.get_all_positions(trader.sim_user_id) if trader.sim_user_id is not None else []
        )
        open_pids = {int(p.get("id", -1)) for p in open_positions}
        held_rows: list[str] = []
        for p in all_plans:
            if p.stale or p.position_id is None or p.position_id in in_batch_pids:
                continue
            in_win_open = p.opened_wake_time <= to_ms
            still_in_win = p.closed_wake_time is None or p.closed_wake_time > from_ms
            if not (in_win_open and still_in_win):
                continue
            state_lbl = self._prompts.get(
                lang,
                "reviewer.label.heldOpen" if (p.position_id in open_pids or (p.closed_wake_time or 0) > to_ms) else "reviewer.label.heldClosed",
            )
            entry_lbl = (
                self._prompts.get(lang, "reviewer.label.heldAverage", {"price": num_str(p.entry_price)})
                if p.entry_price is not None
                else ""
            )
            held_rows.append(
                self._prompts.get(
                    lang,
                    "reviewer.label.heldRow",
                    {
                        "id": p.position_id,
                        "symbol": p.symbol,
                        "side": p.side,
                        "play": p.play_type or self._prompts.get(lang, "reviewer.label.caseGeneral"),
                        "opened": format_sgt_short(p.opened_wake_time),
                        "entry": entry_lbl,
                        "state": state_lbl,
                    },
                )
            )
        if held_rows:
            case_lines.append(self._prompts.get(lang, "reviewer.label.heldHeader"))
            case_lines.extend(held_rows)
        cases_block = "\n".join(case_lines)

        # 4. Period market OHLC summary for trader's symbols
        m_from = max(from_ms, to_ms - 48 * 3_600_000) if from_ms > 0 else to_ms - 48 * 3_600_000
        market_lines = [self._prompts.get(lang, "reviewer.label.marketHeader")]
        for sym in trader.symbol_list:
            win = await self._case_builder.market(sym, m_from, to_ms)
            if win is not None:
                market_lines.append(
                    self._prompts.get(
                        lang,
                        "reviewer.label.marketRow",
                        {
                            "symbol": sym,
                            "open": num_str(win.open),
                            "close": num_str(win.close),
                            "low": num_str(win.low),
                            "lowAt": format_sgt_short(win.low_at),
                            "high": num_str(win.high),
                            "highAt": format_sgt_short(win.high_at),
                            "range": num_str(win.low_to_high_pct()),
                        },
                    )
                )
                continue
            if self._market is not None:
                bars = await self._market.load_klines(sym, "1h", m_from, to_ms)
                if bars:
                    o = bars[0].open
                    hi_b = max(bars, key=lambda b: b.high)
                    lo_b = min(bars, key=lambda b: b.low)
                    c_px = bars[-1].close
                    rng = ((hi_b.high - lo_b.low) / lo_b.low * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if lo_b.low > 0 else Decimal("0")
                    market_lines.append(
                        self._prompts.get(
                            lang,
                            "reviewer.label.marketRow",
                            {
                                "symbol": sym,
                                "open": num_str(o),
                                "close": num_str(c_px),
                                "low": num_str(lo_b.low),
                                "lowAt": format_sgt_short(lo_b.open_time),
                                "high": num_str(hi_b.high),
                                "highAt": format_sgt_short(hi_b.open_time),
                                "range": num_str(rng),
                            },
                        )
                    )
                    continue
            market_lines.append(self._prompts.get(lang, "reviewer.label.marketNoBars", {"symbol": sym}))
        market_block = "\n".join(market_lines)

        # 5. Watch hit/miss audit
        watches = await self._repo.list_watches_in_window(trader.id, trader.round_no, from_ms, to_ms)
        armed_now = await self._repo.list_armed_watches(trader.id, trader.round_no)
        fired_watches = [w for w in watches if w.status == WATCH_STATUS_FIRED]
        watched_syms = sorted({w.for_symbol for w in watches})
        idle_syms = [s for s in trader.symbol_list if s not in watched_syms]
        sep = self._prompts.get(lang, "reviewer.label.listSep")
        idle_text = (
            self._prompts.get(lang, "reviewer.label.watchIdle", {"symbols": sep.join(idle_syms)})
            if idle_syms
            else ""
        )
        watch_lines = [
            self._prompts.get(lang, "reviewer.label.watchHeader"),
            self._prompts.get(
                lang,
                "reviewer.label.watchSummary",
                {
                    "n": len(watches),
                    "symbols": sep.join(watched_syms) or self._prompts.get(lang, "reviewer.label.none"),
                    "hits": len(fired_watches),
                    "armed": len(armed_now),
                    "idle": idle_text,
                },
            ),
        ]
        if fired_watches:
            recent_decs = await self._repo.list_decisions(
                trader.id, trader.round_no, limit=100, from_ms=from_ms, kinds=WAKE_KINDS
            )
            dec_by_wake = {d.wake_time: d for d in recent_decs}
            for w in fired_watches:
                follow = self._prompts.get(lang, "reviewer.label.watchUnreported")
                if w.woke_at is not None and w.woke_at in dec_by_wake:
                    dec = dec_by_wake[w.woke_at]
                    acts = self._watch_actions(dec.actions_json, w.for_symbol, lang)
                    sect = self._symbol_section(dec.reasoning, w.for_symbol) or self._prompts.get(lang, "reviewer.label.none")
                    follow = self._prompts.get(
                        lang,
                        "reviewer.label.watchFollowUp",
                        {
                            "wokeAt": format_sgt_short(dec.wake_time),
                            "kind": dec.kind,
                            "actions": sep.join(acts) if acts else self._prompts.get(lang, "reviewer.label.watchNoAction"),
                            "written": self._prompts.get(
                                lang, "reviewer.label.watchWritten", {"time": format_sgt_short(dt_to_ms(dec.created_at) or dec.wake_time)}
                            ),
                            "section": sect,
                        },
                    )
                watch_lines.append(
                    self._prompts.get(
                        lang,
                        "reviewer.label.watchHit",
                        {
                            "firedAt": format_sgt_short(w.fired_at or 0),
                            "detail": WatchText.detail(w, w.fired_price, self._prompts, lang),
                            "note": WatchText.note(w, self._prompts, lang),
                            "followUp": follow,
                        },
                    )
                )
        watch_block = "\n".join(watch_lines)

        # 6. Active Experience Ledger + tallies
        non_findings = [e for e in actives if e.kind != KIND_FINDING]
        findings = [e for e in actives if e.kind == KIND_FINDING]
        ledger_lines = [self._prompts.get(lang, "reviewer.label.ledgerHeader", {"n": len(non_findings)})]
        if not non_findings:
            ledger_lines.append(self._prompts.get(lang, "reviewer.label.ledgerEmpty"))
        for e in non_findings:
            t = tallies[e.id]
            kind_lbl = self._prompts.find(lang, f"trader.label.ledgerKind.{e.kind.lower()}") or e.kind
            slot_lbl = self._prompts.find(lang, f"reviewer.op.slot.{e.slot.lower()}") or e.slot
            dir_lbl = self._prompts.find(lang, f"reviewer.op.dir.{e.direction.lower()}") or e.direction
            play_lbl = e.play_type or (self._prompts.find(lang, "reviewer.op.general") or "GENERAL")
            if e.kind == "GAP":
                tally_str = self._prompts.get(lang, "reviewer.label.ledgerTallyGap", {"kept": t.kept, "broken": t.broken})
            else:
                misc = (
                    self._prompts.get(lang, "reviewer.label.ledgerTallyMiscited", {"m": t.miscited})
                    if getattr(t, "miscited", 0) > 0
                    else ""
                )
                tally_str = self._prompts.get(
                    lang,
                    "reviewer.label.ledgerTally",
                    {
                        "n": t.under,
                        "wins": t.wins,
                        "losses": t.losses,
                        "net": money_str(t.net),
                        "days": t.days,
                        "segN": t.segment_under,
                        "segNet": money_str(t.segment_net),
                        "segDays": t.segment_days,
                        "miscited": misc,
                    },
                )
            ledger_lines.append(
                self._prompts.get(
                    lang,
                    "reviewer.label.ledgerRow",
                    {
                        "id": e.id,
                        "kind": kind_lbl,
                        "slot": slot_lbl,
                        "dir": dir_lbl,
                        "play": play_lbl,
                        "text": e.text,
                        "tally": tally_str,
                        "evidence": e.evidence or self._prompts.get(lang, "reviewer.label.none"),
                    },
                )
            )
        if findings:
            ledger_lines.append(self._prompts.get(lang, "reviewer.label.findingsHeader"))
            for f in findings:
                ledger_lines.append(
                    self._prompts.get(
                        lang,
                        "reviewer.label.findingRow",
                        {
                            "id": f.id,
                            "text": f.text,
                            "evidence": f.evidence or self._prompts.get(lang, "reviewer.label.none"),
                        },
                    )
                )
        if retired:
            ledger_lines.append(self._prompts.get(lang, "reviewer.label.retiredHeader"))
            for r in retired:
                ledger_lines.append(
                    self._prompts.get(
                        lang,
                        "reviewer.label.retiredRow",
                        {"id": r.id, "text": r.text, "reason": r.retire_reason or ""},
                    )
                )
        ledger_block = "\n".join(ledger_lines)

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

    def _watch_actions(self, raw_json: str | None, symbol: str, lang: AgentLang) -> list[str]:
        if not raw_json or not raw_json.strip():
            return []
        try:
            arr = json.loads(raw_json)
        except Exception:
            return []
        if not isinstance(arr, list):
            return []
        out: list[str] = []
        for a in arr:
            if not isinstance(a, Mapping):
                continue
            args = a.get("args") if isinstance(a.get("args"), Mapping) else {}
            asym = str(args.get("symbol") or "").upper()
            if asym and asym != symbol.upper():
                continue
            tool = str(a.get("tool") or "")
            st = str(a.get("status") or "ok")
            if st == "rejected":
                out.append(self._prompts.get(lang, "reviewer.label.watchRejected", {"tool": tool}))
            elif st == "error":
                out.append(self._prompts.get(lang, "reviewer.label.watchFailed", {"tool": tool}))
            elif st == "not_attempted":
                out.append(self._prompts.get(lang, "reviewer.label.watchNotAttempted", {"tool": tool}))
            else:
                out.append(tool)
        return out

    def _symbol_section(self, reasoning: str | None, symbol: str) -> str | None:
        block = self._decision_text.conclusion_block(reasoning)
        if not block:
            return None
        for seg in DecisionText.split_segments(block):
            if seg.symbol == symbol.upper():
                collapsed = " ".join(seg.body.strip().split())
                return collapsed[:240]
        return None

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
