"""Wake-up opening context builders aligned 1:1 with upstream Java:
`WakeScope`, `DecisionText`, `WatchText`, `TriggerText`, `PositionPath`,
`WakeAccountState`, `PlayStatsAssembler`, `EconCalendarAssembler`,
`WakeObservation`, and `WakeBriefing`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from wiib_agent.devices.protocols import (
    SGT,
    PromptCatalogProtocol,
    dt_to_ms,
    format_sgt,
    format_sgt_short,
    get_default_prompt_catalog,
    now_ms,
    sgt_day_start_ms,
)
from wiib_agent.trader.models import (
    ACTION_CLOSE,
    ACTION_MOVE_STOP,
    DECISION_STATUS_OK,
    WAKE_KINDS,
    WATCH_AT_TIME,
    WATCH_CLOSE_ABOVE,
    WATCH_CLOSE_BELOW,
    WATCH_TOUCH_ABOVE,
    WATCH_TOUCH_BELOW,
    AiTraderDecisionRecord,
    AiTraderPlanRecord,
    AiTraderRecord,
    AiTraderWatchRecord,
    WakeIntervals,
    WakeWindow,
    infer_close_manner,
)
from wiib_agent.trader.sentinels import (
    AlertTrigger,
    EquityDropTrigger,
    EventTrigger,
    WakeTrigger,
    WatchTrigger,
)
from wiib_common.enums import AgentLang
from wiib_common.schemas import TradeEvent

logger = logging.getLogger(__name__)

BAR_5M_MS = 300_000
BENCHMARK_SYMBOL = "BTCUSDT"
EQUITY_NAMES: dict[str, str] = {"NQ=F": "nq", "ES=F": "es", "^VIX": "vix"}
_Q2 = Decimal("0.01")


# ==================== Formatting & Numeric Helpers ====================


def _to_dec(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    try:
        d = Decimal(str(value))
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def num_str(value: Any) -> str:
    """Plain decimal string stripping trailing zeros without scientific notation ('?' if None)."""
    d = _to_dec(value)
    if d is None:
        return "?"
    if d == 0:
        return "0"
    text = format(d.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def money_str(value: Any) -> str:
    """Format currency value to 2 decimal places HALF_UP ('?' if None)."""
    d = _to_dec(value)
    if d is None:
        return "?"
    return format(d.quantize(_Q2, rounding=ROUND_HALF_UP), "f")


def signed_str(value: Decimal) -> str:
    text = num_str(value)
    return f"+{text}" if value >= 0 else text


def humanize_held(prompts: PromptCatalogProtocol, lang: AgentLang, elapsed_ms: int) -> str:
    minutes = max(0, elapsed_ms // 60_000)
    if minutes < 120:
        return prompts.get(lang, "trader.wake.held.minutes", {"n": minutes})
    hours = minutes // 60
    if hours < 48:
        return prompts.get(lang, "trader.wake.held.hours", {"n": hours})
    return prompts.get(lang, "trader.wake.held.days", {"n": hours // 24})


def pct_of_equity(amount: Decimal, equity: Decimal) -> Decimal:
    if equity <= 0:
        return Decimal("0")
    return (amount * Decimal("100") / equity).quantize(_Q2, rounding=ROUND_HALF_UP)


def _stop_items(obj: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    raw = obj.get(key)
    if raw is None and key == "stopLosses":
        raw = obj.get("stop_losses")
    if raw is None and key == "takeProfits":
        raw = obj.get("take_profits")
    return [dict(item) for item in raw if isinstance(item, Mapping)] if isinstance(raw, Sequence) else []


def position_loss_at_stops(pos: Mapping[str, Any]) -> Decimal:
    entry = _to_dec(pos.get("entryPrice") if pos.get("entryPrice") is not None else pos.get("entry_price"))
    qty = _to_dec(pos.get("quantity")) or Decimal("0")
    side = str(pos.get("side", "LONG")).upper()
    if entry is None or qty <= 0:
        return Decimal("0")
    stops = _stop_items(pos, "stopLosses")
    if not stops:
        return Decimal("0")
    ordered = sorted(
        stops,
        key=lambda s: _to_dec(s.get("price")) or Decimal("0"),
        reverse=(side == "LONG"),
    )
    total = Decimal("0")
    left = qty
    for sl in ordered:
        price = _to_dec(sl.get("price"))
        if price is None or left <= 0:
            continue
        sl_qty = _to_dec(sl.get("quantity")) or qty
        covered = min(sl_qty, left)
        if covered > 0:
            diff = (entry - price) if side == "LONG" else (price - entry)
            total += diff * covered
            left -= covered
    return total


def order_loss_at_stops(order: Mapping[str, Any]) -> Decimal:
    oside = str(order.get("orderSide") or order.get("order_side") or "").upper()
    limit_px = _to_dec(order.get("limitPrice") if order.get("limitPrice") is not None else order.get("limit_price"))
    if not oside.startswith("OPEN_") or limit_px is None:
        return Decimal("0")
    pseudo: dict[str, Any] = {
        "side": oside.removeprefix("OPEN_"),
        "entryPrice": limit_px,
        "quantity": order.get("quantity"),
        "stopLosses": _stop_items(order, "stopLosses"),
    }
    return position_loss_at_stops(pseudo)


def close_manner_text(prompts: PromptCatalogProtocol, pos: Mapping[str, Any], lang: AgentLang) -> str:
    key = infer_close_manner(pos)
    found = prompts.find(lang, f"reviewer.label.closeManner.{key}")
    return found if found is not None else key


def pair_closed_positions(
    closed: Sequence[Mapping[str, Any]],
    plans: Sequence[AiTraderPlanRecord],
) -> dict[int, AiTraderPlanRecord]:
    """Pair closed positions with `AiTraderPlanRecord` (direct `position_id` first, then temporal FIFO fallback)."""
    by_pid: dict[int, AiTraderPlanRecord] = {}
    used_plan_ids: set[int] = set()
    for p in plans:
        if p.position_id is not None:
            by_pid[p.position_id] = p

    out: dict[int, AiTraderPlanRecord] = {}
    unmatched: list[Mapping[str, Any]] = []
    for pos in closed:
        raw_id = pos.get("id")
        if raw_id is None:
            continue
        pid = int(raw_id)
        if pid in by_pid:
            out[pid] = by_pid[pid]
            used_plan_ids.add(by_pid[pid].id)
        else:
            unmatched.append(pos)

    if not unmatched:
        return out

    pool = sorted(
        (p for p in plans if p.position_id is None and p.id not in used_plan_ids),
        key=lambda p: p.opened_wake_time,
    )
    for pos in sorted(
        unmatched,
        key=lambda x: dt_to_ms(x.get("createdAt") or x.get("created_at")),
    ):
        pid = int(pos["id"])
        sym = str(pos.get("symbol", "")).upper()
        side = str(pos.get("side", "")).upper()
        created = dt_to_ms(pos.get("createdAt") or pos.get("created_at"))
        chosen = next(
            (
                p
                for p in pool
                if p.id not in used_plan_ids
                and p.symbol.upper() == sym
                and p.side.upper() == side
                and p.opened_wake_time <= created + 60_000
            ),
            None,
        )
        if chosen is not None:
            out[pid] = chosen
            used_plan_ids.add(chosen.id)
    return out


# ==================== WakeScope ====================


@dataclass(frozen=True)
class WakeScope:
    """Either whole-book (`symbol=None`, all tradable symbols) or single-symbol (`symbol='BTCUSDT'`)."""

    tradable: tuple[str, ...]
    symbol: str | None = None

    @property
    def single(self) -> bool:
        return self.symbol is not None

    @property
    def desk_key(self) -> str:
        return self.symbol if self.symbol is not None else "__BOOK__"

    @classmethod
    def book(cls, trader: AiTraderRecord) -> WakeScope:
        return cls(tradable=tuple(trader.symbol_list), symbol=None)

    @classmethod
    def of(cls, trader: AiTraderRecord, symbol: str | None) -> WakeScope:
        if symbol and symbol.upper() in trader.symbol_list:
            sym = symbol.upper()
            return cls(tradable=(sym,), symbol=sym)
        return cls.book(trader)


# ==================== DecisionText ====================


@dataclass(frozen=True)
class Conclusion:
    lang: AgentLang
    index: int
    mark_length: int

    def body(self, reasoning: str) -> str:
        return reasoning[self.index + self.mark_length :].strip()


@dataclass(frozen=True)
class ConclusionSegment:
    symbol: str
    body: str


class DecisionText:
    """Conclusion locator, `[SYMBOL]` splitter, and stale-plan filter."""

    SEGMENT_TAG = re.compile(r"(?m)^\s*\[([A-Z0-9]{2,20})\]\s*$")
    LEDGER_REF = re.compile(r"#(\d{1,18})(?!\d)")

    def __init__(self, prompts: PromptCatalogProtocol | None = None) -> None:
        self._prompts = prompts or get_default_prompt_catalog()

    def locate_conclusion(self, reasoning: str, lang: AgentLang) -> Conclusion | None:
        hit = self._match_conclusion(reasoning, lang)
        if hit is not None:
            return hit
        for other in AgentLang:
            if other != lang:
                hit = self._match_conclusion(reasoning, other)
                if hit is not None:
                    return hit
        return None

    def _match_conclusion(self, reasoning: str, lang: AgentLang) -> Conclusion | None:
        mark = self._prompts.get(lang, "trader.mark.conclusion")
        idx = reasoning.rfind(mark)
        return None if idx < 0 else Conclusion(lang=lang, index=idx, mark_length=len(mark))

    def conclusion_block(self, reasoning: str | None) -> str | None:
        if not reasoning or not reasoning.strip():
            return None
        c = self.locate_conclusion(reasoning, AgentLang.ZH)
        return None if c is None else reasoning[c.index :]

    @classmethod
    def split_segments(cls, conclusion_body: str) -> list[ConclusionSegment]:
        out: list[ConclusionSegment] = []
        symbol: str | None = None
        start = 0
        for m in cls.SEGMENT_TAG.finditer(conclusion_body):
            if symbol is not None:
                out.append(ConclusionSegment(symbol=symbol, body=conclusion_body[start : m.start()]))
            symbol = m.group(1)
            start = m.end()
        if symbol is not None:
            out.append(ConclusionSegment(symbol=symbol, body=conclusion_body[start:]))
        return out

    @classmethod
    def intro(cls, conclusion_body: str) -> str:
        m = cls.SEGMENT_TAG.search(conclusion_body)
        return (conclusion_body[: m.start()] if m else conclusion_body).strip()

    @classmethod
    def ledger_refs(cls, text: str) -> set[int]:
        return {int(m.group(1)) for m in cls.LEDGER_REF.finditer(text)}

    @staticmethod
    def _covers(plan: AiTraderPlanRecord, start_ms: int, end_ms: int) -> bool:
        closed_at = plan.closed_wake_time if plan.closed_wake_time is not None else 2**62
        return plan.opened_wake_time <= end_ms and start_ms <= closed_at

    @classmethod
    def _stale_segment(cls, symbol: str, start_ms: int, end_ms: int, plans: Sequence[AiTraderPlanRecord]) -> bool:
        has_stale = False
        for p in plans:
            if p.symbol.upper() == symbol.upper() and cls._covers(p, start_ms, end_ms):
                if not p.stale:
                    return False
                has_stale = True
        return has_stale

    @classmethod
    def _in_stale_lifetime(
        cls, start_ms: int, end_ms: int, symbol: str | None, plans: Sequence[AiTraderPlanRecord]
    ) -> bool:
        sym_up = symbol.upper() if symbol else None
        return any(
            p.stale and (sym_up is None or p.symbol.upper() == sym_up) and cls._covers(p, start_ms, end_ms)
            for p in plans
        )

    def stale_filtered(self, decision: AiTraderDecisionRecord, plans: Sequence[AiTraderPlanRecord]) -> str | None:
        reasoning = decision.reasoning or ""
        if not any(p.stale for p in plans):
            return reasoning
        created_ms = dt_to_ms(decision.created_at) or decision.wake_time
        span_from = min(decision.wake_time, created_ms)
        span_to = max(decision.wake_time, created_ms)
        c = self.locate_conclusion(reasoning, AgentLang.ZH) if reasoning.strip() else None
        if c is not None and self.SEGMENT_TAG.search(c.body(reasoning)):
            body_start = c.index + c.mark_length
            body = reasoning[body_start:]
            out: list[str] = [reasoning[:body_start]]
            symbol: str | None = None
            seg_start = 0
            for m in self.SEGMENT_TAG.finditer(body):
                if symbol is None:
                    out.append(body[: m.start()])
                elif not self._stale_segment(symbol, span_from, span_to, plans):
                    out.append(body[seg_start : m.start()])
                symbol = m.group(1)
                seg_start = m.start()
            if symbol is not None and not self._stale_segment(symbol, span_from, span_to, plans):
                out.append(body[seg_start:])
            return "".join(out)
        return None if self._in_stale_lifetime(span_from, span_to, decision.symbol, plans) else reasoning

    @staticmethod
    def stale_action(action: Mapping[str, Any], wake_time: int, plans: Sequence[AiTraderPlanRecord]) -> bool:
        args = action.get("args") if isinstance(action.get("args"), Mapping) else None
        tool = action.get("tool")
        pos_id_raw = args.get("positionId") if args is not None else None
        pos_id = int(pos_id_raw) if pos_id_raw is not None and not isinstance(pos_id_raw, bool) else None
        for p in plans:
            if not p.stale:
                continue
            if p.position_id is not None and pos_id is not None and pos_id == p.position_id:
                return True
            if (
                tool == "open_position"
                and p.opened_wake_time == wake_time
                and args is not None
                and str(p.symbol).upper() == str(args.get("symbol", "")).upper()
                and str(p.side).upper() == str(args.get("side", "")).upper()
            ):
                return True
        return False

    @classmethod
    def stale_filtered_tool_names(
        cls, decision: AiTraderDecisionRecord, plans: Sequence[AiTraderPlanRecord]
    ) -> list[str]:
        if not decision.actions_json or not decision.actions_json.strip():
            return []
        try:
            arr = json.loads(decision.actions_json)
        except Exception:
            return []
        if not isinstance(arr, list):
            return []
        out: list[str] = []
        for a in arr:
            if not isinstance(a, Mapping) or not a.get("tool"):
                continue
            if cls.stale_action(a, decision.wake_time, plans):
                continue
            out.append(str(a["tool"]))
        return out


# ==================== WatchText ====================


class WatchText:
    """Formats fired/armed watch conditions and standing order actions."""

    _KEY_MAP: dict[str, str] = {
        WATCH_TOUCH_ABOVE: "touchAbove",
        WATCH_TOUCH_BELOW: "touchBelow",
        WATCH_CLOSE_ABOVE: "closeAbove",
        WATCH_CLOSE_BELOW: "closeBelow",
        WATCH_AT_TIME: "atTime",
    }

    @classmethod
    def _key(cls, kind: str) -> str:
        return cls._KEY_MAP.get(kind, "atTime")

    @classmethod
    def for_tag(cls, watch: AiTraderWatchRecord, prompts: PromptCatalogProtocol, lang: AgentLang) -> str:
        if not watch.for_symbol or watch.for_symbol == watch.symbol:
            return ""
        return prompts.get(lang, "trader.wake.watch.forTag", {"symbol": watch.for_symbol})

    @classmethod
    def detail(
        cls, watch: AiTraderWatchRecord, price: Decimal | None, prompts: PromptCatalogProtocol, lang: AgentLang
    ) -> str:
        return prompts.get(
            lang,
            f"trader.wake.watch.{cls._key(watch.kind)}",
            {
                "symbol": watch.symbol,
                "level": num_str(watch.level),
                "period": str(watch.period or ""),
                "at": "" if watch.at_time is None else format_sgt(watch.at_time),
                "price": num_str(price),
            },
        ) + cls.for_tag(watch, prompts, lang)

    @classmethod
    def armed(cls, watch: AiTraderWatchRecord, prompts: PromptCatalogProtocol, lang: AgentLang) -> str:
        return prompts.get(
            lang,
            f"trader.wake.armed.{cls._key(watch.kind)}",
            {"level": num_str(watch.level), "period": str(watch.period or "")},
        )

    @classmethod
    def action(cls, watch: AiTraderWatchRecord, prompts: PromptCatalogProtocol, lang: AgentLang) -> str:
        a = watch.parsed_action()
        if a is None:
            return ""
        typ = str(a.get("type", "")).upper()
        key = "moveStop" if typ == ACTION_MOVE_STOP else ("close" if typ == ACTION_CLOSE else "cancelOrder")
        return prompts.get(
            lang,
            f"trader.wake.preset.{key}",
            {
                "symbol": a.get("symbol", ""),
                "side": a.get("side", ""),
                "positionId": a.get("positionId", "") if a.get("positionId") is not None else "",
                "orderId": a.get("orderId", "") if a.get("orderId") is not None else "",
                "stop": num_str(a.get("stopLossPrice")),
                "percent": num_str(a.get("closePercent")),
            },
        )

    @classmethod
    def note(cls, watch: AiTraderWatchRecord, prompts: PromptCatalogProtocol, lang: AgentLang) -> str:
        if watch.action_ok is None:
            return watch.note
        key = "trader.wake.preset.done" if watch.action_ok else "trader.wake.preset.failed"
        return prompts.get(lang, key, {"note": watch.note, "result": watch.action_result or ""})


# ==================== TriggerText ====================


class TriggerText:
    """Renders trigger opening headlines, `lastWakeLine`, missed equity drops, and mid-run interjections."""

    def __init__(self, prompts: PromptCatalogProtocol | None = None) -> None:
        self._prompts = prompts or get_default_prompt_catalog()

    def head(
        self,
        trader: AiTraderRecord,
        triggers: Sequence[WakeTrigger],
        wake_time: int,
        last_wake_time: int | None,
        symbol: str | None,
        lang: AgentLang,
    ) -> str:
        lines: list[str] = []
        batch = len(triggers) > 1
        if batch:
            lines.append(self._prompts.get(lang, "trader.wake.triggerBatch", {"n": len(triggers)}))
        for t in triggers:
            rendered = self.line(t, lang)
            lines.append(f"- {rendered}" if batch else rendered)
        lines.append(self.last_wake_line(trader, wake_time, last_wake_time, symbol, lang))
        return "\n".join(lines) + "\n"

    def line(self, trigger: WakeTrigger, lang: AgentLang) -> str:
        if isinstance(trigger, AlertTrigger):
            time_str = format_sgt_short(trigger.fired_at)
            direction = self._prompts.get(lang, f"trader.wake.direction.{trigger.direction.lower()}")
            return self._prompts.get(
                lang,
                "trader.wake.alertHeader",
                {
                    "time": time_str,
                    "symbol": trigger.symbol,
                    "amplitude": num_str(trigger.amplitude_pct),
                    "direction": direction,
                    "price": num_str(trigger.price),
                },
            )
        if isinstance(trigger, EventTrigger):
            ev = trigger.event
            return self._prompts.get(
                lang,
                "trader.wake.eventHeader",
                {"time": format_sgt_short(ev.at), "detail": self._event_detail(ev, lang)},
            )
        if isinstance(trigger, WatchTrigger):
            return self._prompts.get(
                lang,
                "trader.wake.watchHeader",
                {
                    "time": format_sgt(trigger.fired_at),
                    "detail": WatchText.detail(trigger.watch, trigger.price, self._prompts, lang),
                    "note": WatchText.note(trigger.watch, self._prompts, lang),
                },
            )
        if isinstance(trigger, EquityDropTrigger):
            return self._prompts.get(lang, "trader.wake.equityDropHeader", self._equity_drop_facts(trigger))
        return str(trigger)

    def missed_equity_drop(self, trigger: EquityDropTrigger, lang: AgentLang) -> str:
        return self._prompts.get(lang, "trader.wake.eventEquityDropMissed", self._equity_drop_facts(trigger)) + "\n"

    def _equity_drop_facts(self, trigger: EquityDropTrigger) -> dict[str, Any]:
        return {
            "time": format_sgt_short(trigger.fired_at),
            "equity": money_str(trigger.equity),
            "peak": money_str(trigger.peak),
            "peakTime": format_sgt_short(trigger.peak_at if trigger.peak_at is not None else trigger.fired_at),
            "drop": num_str(trigger.drop_pct),
            "threshold": num_str(trigger.threshold_pct),
        }

    def book_questions(self, triggers: Sequence[WakeTrigger], lang: AgentLang) -> str:
        if any(isinstance(t, EquityDropTrigger) for t in triggers):
            return self._prompts.get(lang, "trader.wake.equityDropQuestion") + "\n"
        return ""

    def questions(self, triggers: Sequence[WakeTrigger], lang: AgentLang) -> str:
        seen: list[str] = []
        for t in triggers:
            qk = self._question_kind(t)
            if qk not in seen:
                seen.append(qk)
        out: list[str] = []
        for qk in seen:
            text = self._prompts.find(lang, f"trader.wake.single.question.{qk}")
            if text:
                out.append(text + "\n")
        return "".join(out)

    def interjection(
        self,
        trigger: WakeTrigger,
        coin_state: str | None,
        unlocked: bool,
        lang: AgentLang,
    ) -> str:
        whole_account = isinstance(trigger, EventTrigger) and trigger.event.type == TradeEvent.CROSS_LIQUIDATION
        qkey = "crossLiquidation" if whole_account else self._question_kind(trigger)
        lines = [
            self._prompts.get(lang, "trader.wake.interject.head") + self.line(trigger, lang),
            self._prompts.get(lang, f"trader.wake.interject.{qkey}"),
        ]
        if coin_state is not None and trigger.symbol is not None:
            lines.append(
                self._prompts.get(lang, "trader.wake.interject.state", {"symbol": trigger.symbol, "state": coin_state})
            )
        if unlocked and trigger.symbol is not None:
            lines.append(self._prompts.get(lang, "trader.wake.interject.unlock", {"symbol": trigger.symbol}))
        return "\n".join(lines)

    def routine_due(self, trader: AiTraderRecord, boundary_ms: int, lang: AgentLang) -> str:
        return self._prompts.get(
            lang,
            "trader.wake.interject.routine",
            {"interval": trader.interval_code, "time": format_sgt_short(boundary_ms)},
        )

    @staticmethod
    def _question_kind(trigger: WakeTrigger) -> str:
        if isinstance(trigger, AlertTrigger):
            return "alert"
        if isinstance(trigger, WatchTrigger):
            return "watch"
        if isinstance(trigger, EquityDropTrigger):
            return "equityDrop"
        if isinstance(trigger, EventTrigger):
            return "limitFilled" if trigger.event.type == TradeEvent.LIMIT_FILLED else "stopped"
        return "alert"

    def _event_detail(self, ev: TradeEvent, lang: AgentLang) -> str:
        key_map = {
            TradeEvent.STOP_LOSS: "stopLoss",
            TradeEvent.LIQUIDATION: "liquidation",
            TradeEvent.CROSS_LIQUIDATION: "crossLiquidation",
            TradeEvent.LIMIT_FILLED: "limitFilled",
        }
        key = key_map.get(ev.type, "other")
        return self._prompts.get(
            lang,
            f"trader.wake.event.{key}",
            {
                "type": ev.type,
                "symbol": str(ev.symbol),
                "side": str(ev.side),
                "qty": num_str(ev.quantity),
                "price": num_str(ev.price),
            },
        )

    def last_wake_line(
        self,
        trader: AiTraderRecord,
        triggered_at: int,
        last_wake_time: int | None,
        symbol: str | None,
        lang: AgentLang,
    ) -> str:
        interval_ms = WakeIntervals.MS.get(trader.interval_code, WakeIntervals.MS[WakeIntervals.DEFAULT])
        nxt = WakeIntervals.align(triggered_at, interval_ms) + interval_ms
        window = WakeWindow.of(trader.wake_window)
        if window is not None:
            in_win = window.next_boundary_from(nxt, interval_ms)
            if in_win > 0:
                nxt = in_win
        to_next_min = max(1, (nxt - triggered_at) // 60_000)
        if symbol is not None and last_wake_time is None:
            return self._prompts.get(lang, "trader.wake.alertFirstSeen", {"symbol": symbol, "minutes": to_next_min})
        if last_wake_time is None:
            last_wake = self._prompts.get(lang, "trader.wake.alertNoWake")
        else:
            last_wake = self._prompts.get(
                lang,
                "trader.wake.alertWakeAt",
                {
                    "time": format_sgt_short(last_wake_time),
                    "minutes": max(1, (triggered_at - last_wake_time) // 60_000),
                },
            )
        if symbol is None:
            return self._prompts.get(lang, "trader.wake.alertLastWake", {"lastWake": last_wake, "minutes": to_next_min})
        return self._prompts.get(
            lang, "trader.wake.alertLastSeen", {"symbol": symbol, "lastWake": last_wake, "minutes": to_next_min}
        )


# ==================== PositionPath ====================


@dataclass(frozen=True)
class MarketWindow:
    from_ms: int
    to_ms: int
    open: Decimal
    high: Decimal
    high_at: int
    low: Decimal
    low_at: int
    close: Decimal
    change_pct: Decimal


class PositionPath:
    """Computes `sinceLastWake` OHLC windows and 1h/4h/24h changes from closed 5m bars."""

    def __init__(self, market_data: Any | None = None) -> None:
        self._market = market_data

    async def _market_window(self, symbol: str, from_ms: int, to_ms: int) -> MarketWindow | None:
        if self._market is None or not hasattr(self._market, "load_klines") or to_ms <= from_ms:
            return None
        try:
            bars = await self._market.load_klines(symbol, "5m", from_ms, to_ms)
        except Exception:
            return None
        closed = [b for b in bars if getattr(b, "close_time", 0) <= to_ms and getattr(b, "open_time", 0) >= from_ms]
        if not closed:
            # Allow mocks returning bars whose open_time lies in [from_ms, to_ms)
            closed = [b for b in bars if from_ms <= getattr(b, "open_time", 0) < to_ms]
        if not closed:
            return None
        first = closed[0]
        last = closed[-1]
        hi_bar = max(closed, key=lambda b: b.high)
        lo_bar = min(closed, key=lambda b: b.low)
        o = first.open
        c = last.close
        chg = ((c - o) * Decimal("100") / o).quantize(_Q2, rounding=ROUND_HALF_UP) if o > 0 else Decimal("0")
        return MarketWindow(
            from_ms=first.open_time,
            to_ms=last.close_time if getattr(last, "close_time", 0) > last.open_time else last.open_time + BAR_5M_MS,
            open=o,
            high=hi_bar.high,
            high_at=hi_bar.open_time,
            low=lo_bar.low,
            low_at=lo_bar.open_time,
            close=c,
            change_pct=chg,
        )

    async def build(self, pos: Mapping[str, Any], last_seen_ms: int | None, wake_time: int) -> MarketWindow | None:
        opened = dt_to_ms(pos.get("createdAt") or pos.get("created_at"))
        if opened <= 0:
            return None
        from_ms = opened if last_seen_ms is None else max(last_seen_ms, opened)
        from_bar = WakeIntervals.align(from_ms, BAR_5M_MS)
        to_bar = WakeIntervals.align(wake_time, BAR_5M_MS)
        return await self._market_window(str(pos.get("symbol", "")), from_bar, to_bar)

    async def symbol(
        self, symbol: str, last_seen_ms: int | None, wake_time: int, interval_ms: int
    ) -> MarketWindow | None:
        to_bar = WakeIntervals.align(wake_time, BAR_5M_MS)
        from_raw = (to_bar - interval_ms) if last_seen_ms is None else last_seen_ms
        from_bar = WakeIntervals.align(from_raw, BAR_5M_MS)
        return await self._market_window(symbol, from_bar, to_bar)

    async def changes(self, symbol: str, now: int) -> list[Decimal | None]:
        horizons = (3_600_000, 4 * 3_600_000, 24 * 3_600_000)
        if self._market is None or not hasattr(self._market, "load_klines"):
            return [None, None, None]
        to_bar = WakeIntervals.align(now, BAR_5M_MS)
        try:
            bars = await self._market.load_klines(symbol, "5m", to_bar - horizons[-1], to_bar)
        except Exception:
            return [None, None, None]
        if not bars:
            return [None, None, None]
        latest = bars[-1]
        out: list[Decimal | None] = []
        for h in horizons:
            target = to_bar - h
            ref = next((b for b in bars if abs(b.open_time - target) <= BAR_5M_MS), None)
            if ref is None or ref.open <= 0:
                out.append(None)
            else:
                out.append(((latest.close - ref.open) * Decimal("100") / ref.open).quantize(_Q2, rounding=ROUND_HALF_UP))
        return out

    async def last_closed_bar(self, symbol: str, wake_time: int, interval_ms: int) -> MarketWindow | None:
        aligned = WakeIntervals.align(wake_time, interval_ms)
        return await self._market_window(symbol, aligned - interval_ms, aligned)


# ==================== WakeAccountState ====================


class WakeAccountState:
    """Renders full `[Account]` JSON with risk metrics, paths, and plans."""

    @classmethod
    def account_state_json(
        cls,
        prompts: PromptCatalogProtocol,
        lang: AgentLang,
        shown: Callable[[str], bool],
        equity: Decimal,
        positions: Sequence[Mapping[str, Any]],
        pending_orders: Sequence[Mapping[str, Any]],
        plans: Sequence[AiTraderPlanRecord],
        wake_time: int,
        paths: Mapping[int, MarketWindow] | None = None,
    ) -> str:
        plan_by_key = {(p.symbol.upper(), p.side.upper()): p for p in plans}
        shown_positions = [p for p in positions if shown(str(p.get("symbol", "")))]
        shown_orders = [o for o in pending_orders if shown(str(o.get("symbol", "")))]

        total_pos_loss = sum((position_loss_at_stops(p) for p in positions), Decimal("0"))
        total_ord_loss = sum((order_loss_at_stops(o) for o in pending_orders), Decimal("0"))

        out: dict[str, Any] = {
            "equity": float(equity.quantize(_Q2, rounding=ROUND_HALF_UP)),
            "nowSingapore": format_sgt(wake_time),
            "lossAtAllStopsPctOfEquity": float(pct_of_equity(total_pos_loss, equity)),
            "lossIfPendingFillPctOfEquity": float(pct_of_equity(total_ord_loss, equity)),
            "positions": cls._positions_json(
                prompts, lang, equity, shown_positions, plan_by_key, wake_time, paths or {}
            ),
        }
        if shown_orders:
            out["pendingOrders"] = cls._pending_orders_json(
                prompts, lang, equity, shown_orders, plan_by_key, wake_time
            )
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def _positions_json(
        cls,
        prompts: PromptCatalogProtocol,
        lang: AgentLang,
        equity: Decimal,
        positions: Sequence[Mapping[str, Any]],
        plan_by_key: Mapping[tuple[str, str], AiTraderPlanRecord],
        wake_time: int,
        paths: Mapping[int, MarketWindow],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for p in positions:
            pid = int(p.get("id") or p.get("positionId") or 0)
            sym = str(p.get("symbol", "")).upper()
            side = str(p.get("side", "LONG")).upper()
            entry = _to_dec(p.get("entryPrice") if p.get("entryPrice") is not None else p.get("entry_price"))
            mark = _to_dec(p.get("markPrice") if p.get("markPrice") is not None else p.get("mark_price"))
            qty = _to_dec(p.get("quantity"))
            liq = _to_dec(p.get("liquidationPrice") if p.get("liquidationPrice") is not None else p.get("liquidation_price"))
            upnl = _to_dec(p.get("unrealizedPnl") if p.get("unrealizedPnl") is not None else p.get("unrealized_pnl"))

            row: dict[str, Any] = {
                "positionId": pid,
                "symbol": sym,
                "side": side,
                "quantity": float(qty) if qty is not None else None,
                "leverage": p.get("leverage"),
                "entryPrice": float(entry) if entry is not None else None,
                "markPrice": float(mark) if mark is not None else None,
                "liquidationPrice": float(liq) if liq is not None else None,
                "unrealizedPnl": float(upnl) if upnl is not None else None,
            }

            sl_items = _stop_items(p, "stopLosses")
            sl_prices = [_to_dec(s.get("price")) for s in sl_items]
            valid_sl_prices = [sp for sp in sl_prices if sp is not None]
            if valid_sl_prices:
                row["currentStopLoss"] = [float(sp) for sp in valid_sl_prices]
                if mark is not None and mark > 0:
                    nearest = min(valid_sl_prices, key=lambda sp: abs(sp - mark))
                    dist_pct = ((abs(nearest - mark) * Decimal("100")) / mark).quantize(_Q2, rounding=ROUND_HALF_UP)
                    row["stopDistancePct"] = float(dist_pct)
                row["lossAtStopPctOfEquity"] = float(pct_of_equity(position_loss_at_stops(p), equity))

            tp_items = _stop_items(p, "takeProfits")
            if tp_items:
                row["currentTakeProfit"] = [
                    {
                        "price": float(_to_dec(tp.get("price")) or 0),
                        "quantity": float(_to_dec(tp.get("quantity")) or 0),
                    }
                    for tp in tp_items
                ]

            w = paths.get(pid)
            if w is not None:
                row["sinceLastWake"] = {
                    "from": format_sgt_short(w.from_ms),
                    "to": format_sgt_short(w.to_ms),
                    "open": float(w.open),
                    "high": float(w.high),
                    "highAt": format_sgt_short(w.high_at),
                    "low": float(w.low),
                    "lowAt": format_sgt_short(w.low_at),
                    "close": float(w.close),
                    "changePct": float(w.change_pct),
                }

            plan = plan_by_key.get((sym, side))
            if plan is not None:
                if entry is not None and mark is not None and plan.stop_loss_price is not None:
                    one_r = abs(entry - plan.stop_loss_price)
                    if one_r > 0:
                        move = (mark - entry) if side == "LONG" else (entry - mark)
                        row["unrealizedR"] = float((move / one_r).quantize(_Q2, rounding=ROUND_HALF_UP))
                opened = dt_to_ms(p.get("createdAt") or p.get("created_at")) or plan.opened_wake_time
                plan_json: dict[str, Any] = {
                    "playType": plan.play_type,
                    "signalsUsed": plan.signals_used,
                    "invalidationCondition": plan.invalidation_condition,
                    "entryPrice": float(plan.entry_price) if plan.entry_price is not None else None,
                    "originalStop": float(plan.stop_loss_price) if plan.stop_loss_price is not None else None,
                    "openedAt": format_sgt_short(opened),
                    "heldFor": humanize_held(prompts, lang, wake_time - opened),
                }
                if plan.take_profits_json:
                    try:
                        targets = json.loads(plan.take_profits_json)
                        if isinstance(targets, list) and targets:
                            plan_json["targets"] = targets
                    except Exception:
                        pass
                if plan.revisions_json:
                    try:
                        revs = json.loads(plan.revisions_json)
                        if isinstance(revs, list) and revs:
                            fmt_revs: list[dict[str, Any]] = []
                            for r in revs:
                                if not isinstance(r, Mapping):
                                    continue
                                item = dict(r)
                                if isinstance(item.get("time"), (int, float)):
                                    item["time"] = format_sgt_short(int(item["time"]))
                                fmt_revs.append(item)
                            if fmt_revs:
                                plan_json["revisions"] = fmt_revs
                    except Exception:
                        pass
                entries = cls._entries_summary(plan.entries_json)
                if entries is not None:
                    plan_json["entries"] = entries
                row["plan"] = plan_json
            rows.append(row)
        return rows

    @classmethod
    def _pending_orders_json(
        cls,
        prompts: PromptCatalogProtocol,
        lang: AgentLang,
        equity: Decimal,
        pending_orders: Sequence[Mapping[str, Any]],
        plan_by_key: Mapping[tuple[str, str], AiTraderPlanRecord],
        wake_time: int,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for o in pending_orders:
            sym = str(o.get("symbol", "")).upper()
            oside = str(o.get("orderSide") or o.get("order_side") or "").upper()
            qty = _to_dec(o.get("quantity"))
            limit_px = _to_dec(o.get("limitPrice") if o.get("limitPrice") is not None else o.get("limit_price"))
            row: dict[str, Any] = {
                "orderId": o.get("orderId") or o.get("order_id") or o.get("id"),
                "symbol": sym,
                "orderSide": oside,
                "quantity": float(qty) if qty is not None else None,
                "limitPrice": float(limit_px) if limit_px is not None else None,
                "leverage": o.get("leverage"),
                "stopLosses": _stop_items(o, "stopLosses"),
                "takeProfits": _stop_items(o, "takeProfits"),
                "lossAtStopPctOfEquity": float(pct_of_equity(order_loss_at_stops(o), equity)),
            }
            if oside.startswith("OPEN_"):
                side = oside.removeprefix("OPEN_")
                plan = plan_by_key.get((sym, side))
                if plan is not None:
                    placed = dt_to_ms(o.get("createdAt") or o.get("created_at")) or plan.opened_wake_time
                    plan_json: dict[str, Any] = {
                        "playType": plan.play_type,
                        "invalidationCondition": plan.invalidation_condition,
                        "placedAt": format_sgt_short(placed),
                        "pendingFor": humanize_held(prompts, lang, wake_time - placed),
                    }
                    entries = cls._entries_summary(plan.entries_json)
                    if entries is not None:
                        plan_json["entries"] = entries
                    row["plan"] = plan_json
            rows.append(row)
        return rows

    @staticmethod
    def _entries_summary(entries_json: str | None) -> list[dict[str, Any]] | None:
        if not entries_json:
            return None
        try:
            loaded = json.loads(entries_json)
        except Exception:
            return None
        if not isinstance(loaded, list):
            return None
        out: list[dict[str, Any]] = []
        for e in loaded:
            if not isinstance(e, Mapping):
                continue
            item: dict[str, Any] = {}
            price = e.get("limitPrice") if e.get("limitPrice") is not None else e.get("filledPrice")
            if price is not None:
                item["price"] = price
            if e.get("quantity") is not None:
                item["quantity"] = e.get("quantity")
            if e.get("status") is not None:
                item["status"] = e.get("status")
            if "add" in e:
                item["add"] = bool(e.get("add"))
            out.append(item)
        return out


# ==================== PlayStatsAssembler ====================


class PlayStatsAssembler:
    """Renders per-round thesis / entry-type / symbol track record."""

    MAX_TRADES = 50
    MIN_SAMPLE = 5
    FETCH_LIMIT = 200

    def __init__(self, prompts: PromptCatalogProtocol | None = None) -> None:
        self._prompts = prompts or get_default_prompt_catalog()

    def assemble(
        self,
        closed_positions: Sequence[Mapping[str, Any]],
        plans: Sequence[AiTraderPlanRecord],
        lang: AgentLang,
    ) -> str | None:
        try:
            return self._build(closed_positions, plans, lang, extra="")
        except Exception as exc:
            logger.warning("[PlayStats] assembly failed: %s", exc)
            return None

    async def assemble_with_replay(
        self,
        closed_positions: Sequence[Mapping[str, Any]],
        plans: Sequence[AiTraderPlanRecord],
        case_files: Any,
        lang: AgentLang,
    ) -> str | None:
        """Play-type breakdown + counterfactual stop/target replay lines for PromptGen & Review."""
        try:
            if not closed_positions:
                return None
            plan_by_pid = pair_closed_positions(closed_positions, plans)
            replays = []
            count = 0
            for pos in closed_positions:
                raw_id = pos.get("id")
                if raw_id is None:
                    continue
                plan = plan_by_pid.get(int(raw_id))
                pnl = _to_dec(pos.get("closedPnl") if pos.get("closedPnl") is not None else pos.get("closed_pnl"))
                if plan is None or not plan.play_type or pnl is None or plan.stale:
                    continue
                count += 1
                rep = await case_files.replay(pos, plan)
                if rep is not None:
                    replays.append(rep)
                if count >= self.MAX_TRADES:
                    break
            extra = self.replay_lines(replays, lang) if len(replays) >= self.MIN_SAMPLE else ""
            return self._build(closed_positions, plans, lang, extra=extra)
        except Exception as exc:
            logger.warning("[PlayStats] replay assembly failed: %s", exc)
            return None

    def replay_lines(self, replays: Sequence[Any], lang: AgentLang) -> str:
        from wiib_agent.learning.case_files import CaseFileBuilder

        summary = CaseFileBuilder.summarize(replays)
        sep = self._prompts.get(lang, "trader.label.playStatsEntrySep")
        row_strs: list[str] = []
        for w in summary.widths:
            if w.width == Decimal("1"):
                width_label = self._prompts.get(lang, "trader.label.playStatsReplayOriginal")
            else:
                width_label = self._prompts.get(
                    lang, "trader.label.playStatsReplayWidth", {"width": num_str(w.width)}
                )
            r_val = w.r.quantize(_Q2, rounding=ROUND_HALF_UP)
            row_strs.append(
                self._prompts.get(
                    lang,
                    "trader.label.playStatsReplayRow",
                    {
                        "width": width_label,
                        "target": w.target,
                        "stop": w.stop,
                        "open": w.open,
                        "r": signed_str(r_val),
                    },
                )
            )
        lines: list[str] = [
            self._prompts.get(
                lang,
                "trader.label.playStatsReplayLine",
                {"n": summary.trades, "rows": sep.join(row_strs)},
            )
        ]
        if summary.managed > 0:
            adds = (
                ""
                if summary.with_adds == 0
                else self._prompts.get(lang, "trader.label.playStatsManageAdds", {"n": summary.with_adds})
            )
            lines.append(
                self._prompts.get(
                    lang,
                    "trader.label.playStatsManageLine",
                    {
                        "n": summary.managed,
                        "actual": signed_str(summary.actual_r.quantize(_Q2, rounding=ROUND_HALF_UP)),
                        "untouched": signed_str(summary.untouched_r.quantize(_Q2, rounding=ROUND_HALF_UP)),
                        "adds": adds,
                    },
                )
            )
        return "\n".join(lines) + "\n"

    def _build(
        self,
        closed_positions: Sequence[Mapping[str, Any]],
        plans: Sequence[AiTraderPlanRecord],
        lang: AgentLang,
        *,
        extra: str = "",
    ) -> str | None:
        if not closed_positions:
            return None
        plan_by_pid = pair_closed_positions(closed_positions, plans)
        settled: list[tuple[Mapping[str, Any], AiTraderPlanRecord, Decimal]] = []
        for pos in closed_positions:
            raw_id = pos.get("id")
            if raw_id is None:
                continue
            plan = plan_by_pid.get(int(raw_id))
            pnl = _to_dec(pos.get("closedPnl") if pos.get("closedPnl") is not None else pos.get("closed_pnl"))
            if plan is None or not plan.play_type or pnl is None or plan.stale:
                continue
            settled.append((pos, plan, pnl))
            if len(settled) >= self.MAX_TRADES:
                break
        if not settled:
            return None

        by_play: dict[str, list[Decimal]] = {}
        by_entry: dict[str, list[Decimal]] = {}
        unknown_entry = 0
        by_symbol: dict[str, list[Decimal]] = {}
        for pos, plan, pnl in settled:
            by_play.setdefault(str(plan.play_type), []).append(pnl)
            etype = self._entry_type(plan)
            if etype is None:
                unknown_entry += 1
            else:
                by_entry.setdefault(etype, []).append(pnl)
            by_symbol.setdefault(str(pos.get("symbol", "")).upper(), []).append(pnl)

        lines: list[str] = [self._prompts.get(lang, "trader.label.playStatsHeader", {"n": len(settled)})]
        for play, pnls in sorted(by_play.items(), key=lambda kv: len(kv[1]), reverse=True):
            lines.append(self._play_row(play, pnls, lang))
        if by_entry:
            entry_rows = self._bucket_rows(
                list(by_entry.items()),
                lambda e: self._prompts.get(lang, f"trader.label.playStatsEntry.{e.lower()}"),
                lang,
            )
            unk = (
                ""
                if unknown_entry == 0
                else self._prompts.get(lang, "trader.label.playStatsEntryUnknown", {"n": unknown_entry})
            )
            lines.append(
                self._prompts.get(lang, "trader.label.playStatsEntryLine", {"rows": entry_rows, "unknown": unk})
            )
        sym_buckets = sorted(by_symbol.items(), key=lambda kv: len(kv[1]), reverse=True)
        lines.append(
            self._prompts.get(
                lang,
                "trader.label.playStatsSymbolLine",
                {"rows": self._bucket_rows(sym_buckets, lambda s: s, lang)},
            )
        )
        if extra:
            lines.append(extra.rstrip("\n"))
        lines.append(self._prompts.get(lang, "trader.label.playStatsFooter"))
        return "\n".join(lines) + "\n"

    @staticmethod
    def _entry_type(plan: AiTraderPlanRecord) -> str | None:
        if plan.entries_json:
            try:
                entries = json.loads(plan.entries_json)
                if isinstance(entries, list):
                    initial = [e for e in entries if isinstance(e, Mapping) and not e.get("add")]
                    if len(initial) > 1:
                        return "LADDER"
                    if len(initial) == 1:
                        return "MARKET" if initial[0].get("limitPrice") is None else "LIMIT"
            except Exception:
                pass
        if plan.entry_ctx_json:
            try:
                ctx = json.loads(plan.entry_ctx_json)
                typ = str(ctx.get("orderType", "")).upper()
                if typ in ("LIMIT", "MARKET", "LADDER"):
                    return typ
            except Exception:
                pass
        return None

    def _play_row(self, play: str, pnls: Sequence[Decimal], lang: AgentLang) -> str:
        n = len(pnls)
        if n < self.MIN_SAMPLE:
            return self._prompts.get(lang, "trader.label.playStatsRowSmall", {"play": play, "n": n})
        wins = sum(1 for p in pnls if p > 0)
        total = sum(pnls, Decimal("0")).quantize(_Q2, rounding=ROUND_HALF_UP)
        pnl_str = f"+{format(total, 'f')}" if total >= 0 else format(total, "f")
        return self._prompts.get(
            lang,
            "trader.label.playStatsRow",
            {"play": play, "n": n, "wins": wins, "losses": n - wins, "pnl": pnl_str},
        )

    def _bucket_rows(
        self,
        buckets: Sequence[tuple[str, list[Decimal]]],
        name_fn: Callable[[str], str],
        lang: AgentLang,
    ) -> str:
        sep = self._prompts.get(lang, "trader.label.playStatsEntrySep")
        parts: list[str] = []
        for k, pnls in buckets:
            n = len(pnls)
            label = name_fn(k)
            if n < self.MIN_SAMPLE:
                parts.append(self._prompts.get(lang, "trader.label.playStatsBucketRowSmall", {"name": label, "n": n}))
            else:
                wins = sum(1 for p in pnls if p > 0)
                total = sum(pnls, Decimal("0")).quantize(_Q2, rounding=ROUND_HALF_UP)
                pnl_str = f"+{format(total, 'f')}" if total >= 0 else format(total, "f")
                parts.append(
                    self._prompts.get(
                        lang,
                        "trader.label.playStatsBucketRow",
                        {"name": label, "n": n, "wins": wins, "losses": n - wins, "pnl": pnl_str},
                    )
                )
        return sep.join(parts)


# ==================== EconCalendarAssembler ====================


class EconCalendarAssembler:
    """Renders `[Economic calendar]` US high-impact events in 3 sections."""

    PAST_WINDOW_MS = 72 * 3_600_000
    COUNTRY = "US"

    def __init__(self, econ_repo: Any | None = None, prompts: PromptCatalogProtocol | None = None) -> None:
        self._repo = econ_repo
        self._prompts = prompts or get_default_prompt_catalog()

    async def assemble(self, now_ms_val: int, since_ms: int, lang: AgentLang) -> str | None:
        if self._repo is None or not hasattr(self._repo, "select_window"):
            return None
        try:
            end_of_day = sgt_day_start_ms(now_ms_val) + 86_400_000
            all_rows = await self._repo.select_window(now_ms_val - self.PAST_WINDOW_MS, end_of_day)
        except Exception as exc:
            logger.warning("[EconCalendar] query failed: %s", exc)
            return None
        rows = [r for r in all_rows if getattr(r, "country", None) == self.COUNTRY]
        if not rows:
            return None
        lines: list[str] = [self._prompts.get(lang, "trader.calendar.header")]
        self._append_section(
            lines,
            lang,
            "trader.calendar.justPublished",
            [r for r in rows if since_ms <= r.event_time <= now_ms_val],
            just_published=True,
        )
        self._append_section(
            lines,
            lang,
            "trader.calendar.published",
            [r for r in rows if r.event_time < since_ms],
            just_published=False,
        )
        self._append_section(
            lines,
            lang,
            "trader.calendar.upcoming",
            [r for r in rows if r.event_time > now_ms_val],
            just_published=False,
        )
        return "\n".join(lines) + "\n"

    def _append_section(
        self,
        lines: list[str],
        lang: AgentLang,
        label_key: str,
        rows: Sequence[Any],
        *,
        just_published: bool,
    ) -> None:
        if not rows:
            return
        lines.append(self._prompts.get(lang, label_key))
        for r in rows:
            numeric = r.forecast is not None or r.previous is not None
            parts = [f"- {format_sgt_short(r.event_time)} {r.title}"]
            if r.actual is not None:
                parts.append(self._prompts.get(lang, "trader.calendar.actual") + str(r.actual))
            elif just_published and numeric:
                parts.append(self._prompts.get(lang, "trader.calendar.actualPending"))
            if r.forecast is not None:
                parts.append(self._prompts.get(lang, "trader.calendar.forecast") + str(r.forecast))
            if r.previous is not None:
                parts.append(self._prompts.get(lang, "trader.calendar.previous") + str(r.previous))
            lines.append(" ".join(parts))


# ==================== WakeObservation & WakeBriefing ====================


@dataclass(frozen=True)
class RecentWake:
    wake_time: int
    status: str
    equity: Decimal | None
    error: str | None
    tools: list[str]
    symbol: str | None


@dataclass(frozen=True)
class BookConclusion:
    wake_time: int
    equity: Decimal | None
    reasoning: str


@dataclass(frozen=True)
class Segment:
    wake_time: int
    lang: AgentLang
    body: str


@dataclass(frozen=True)
class ObservationPack:
    text: str
    busy: bool
    last_seen: dict[str, int]


class WakeObservation:
    """Assembles observation packs, quotes/snapshots, per-symbol digests, and recent trajectory."""

    RECENT_DECISIONS = 5
    RECENT_LOOKBACK = 30
    CONCLUSION_CANDIDATES = 5

    def __init__(
        self,
        repo: Any,
        *,
        market_data: Any | None = None,
        prompts: PromptCatalogProtocol | None = None,
        econ_repo: Any | None = None,
    ) -> None:
        self._repo = repo
        self._market = market_data
        self._prompts = prompts or get_default_prompt_catalog()
        self._decision_text = DecisionText(self._prompts)
        self._path = PositionPath(market_data)
        self._play_stats = PlayStatsAssembler(self._prompts)
        self._calendar = EconCalendarAssembler(econ_repo, self._prompts)

    @staticmethod
    def board(tradable: Collection[str]) -> list[str]:
        out: list[str] = []
        up = {s.upper() for s in tradable}
        if BENCHMARK_SYMBOL not in up:
            out.append(BENCHMARK_SYMBOL)
        out.extend(sorted(up))
        return out

    async def quotes(self, symbols: Collection[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if self._market is None:
            return out
        prem_fn = getattr(self._market, "premium_index", None)
        if prem_fn is not None:
            for sym in symbols:
                try:
                    data = await prem_fn(sym)
                    if isinstance(data, Mapping) and _to_dec(data.get("markPrice")) is not None:
                        out[sym] = dict(data)
                except Exception as exc:
                    logger.debug("[WakeObservation] quote fetch failed %s: %s", sym, exc)
            return out
        mark_fn = getattr(self._market, "get_mark_price", None)
        if mark_fn is not None:
            for sym in symbols:
                try:
                    px = await mark_fn(sym)
                    if px is not None:
                        out[sym] = {"markPrice": px}
                except Exception:
                    pass
        return out

    async def recent_wakes(
        self, trader: AiTraderRecord, wake_time: int, plans: Sequence[AiTraderPlanRecord]
    ) -> list[RecentWake]:
        rows = await self._repo.list_decisions(
            trader.id,
            trader.round_no,
            limit=self.RECENT_LOOKBACK,
            to_ms=wake_time,
            kinds=WAKE_KINDS,
        )
        return [
            RecentWake(
                wake_time=d.wake_time,
                status=d.status,
                equity=d.equity,
                error=d.error,
                tools=DecisionText.stale_filtered_tool_names(d, plans),
                symbol=d.symbol,
            )
            for d in rows
        ]

    async def last_seen(
        self, trader: AiTraderRecord, wake_time: int, symbols: Collection[str]
    ) -> dict[str, int]:
        rows = await self._repo.list_decisions(
            trader.id,
            trader.round_no,
            limit=100,
            to_ms=wake_time,
            kinds=WAKE_KINDS,
        )
        ok_rows = [r for r in rows if r.status == DECISION_STATUS_OK]
        out: dict[str, int] = {}
        for sym in symbols:
            hit = next((r for r in ok_rows if r.symbol is None or r.symbol.upper() == sym.upper()), None)
            if hit is not None:
                out[sym] = hit.wake_time
        return out

    async def last_book_conclusion(
        self, trader: AiTraderRecord, wake_time: int, plans: Sequence[AiTraderPlanRecord]
    ) -> BookConclusion | None:
        rows = await self._repo.list_decisions(
            trader.id,
            trader.round_no,
            limit=50,
            to_ms=wake_time,
            kinds=WAKE_KINDS,
        )
        candidates = [r for r in rows if r.status == DECISION_STATUS_OK and r.symbol is None][
            : self.CONCLUSION_CANDIDATES
        ]
        for d in candidates:
            reasoning = self._decision_text.stale_filtered(d, plans)
            if reasoning and self._decision_text.conclusion_block(reasoning) is not None:
                return BookConclusion(wake_time=d.wake_time, equity=d.equity, reasoning=reasoning)
        return None

    async def latest_segments(
        self,
        trader: AiTraderRecord,
        wake_time: int,
        symbols: Collection[str],
        plans: Sequence[AiTraderPlanRecord],
    ) -> dict[str, Segment]:
        rows = await self._repo.list_decisions(
            trader.id,
            trader.round_no,
            limit=100,
            to_ms=wake_time,
            kinds=WAKE_KINDS,
        )
        ok_rows = sorted(
            (r for r in rows if r.status == DECISION_STATUS_OK),
            key=lambda r: (r.id, r.wake_time),
            reverse=True,
        )
        out: dict[str, Segment] = {}
        for sym in sorted({s.upper() for s in symbols}):
            tag = f"[{sym}]"
            candidates = [r for r in ok_rows if r.reasoning and tag in r.reasoning][: self.CONCLUSION_CANDIDATES]
            for d in candidates:
                seg = self._segment_of(d, sym, plans)
                if seg is not None:
                    out[sym] = seg
                    break
        return out

    def _segment_of(
        self, d: AiTraderDecisionRecord, symbol: str, plans: Sequence[AiTraderPlanRecord]
    ) -> Segment | None:
        reasoning = self._decision_text.stale_filtered(d, plans)
        if not reasoning or not reasoning.strip():
            return None
        c = self._decision_text.locate_conclusion(reasoning, AgentLang.ZH)
        if c is None:
            return None
        for seg in DecisionText.split_segments(c.body(reasoning)):
            if seg.symbol == symbol:
                return Segment(wake_time=d.wake_time, lang=c.lang, body=seg.body.strip())
        return None

    def losses_today(
        self,
        scope: WakeScope,
        closed_positions: Sequence[Mapping[str, Any]] | None,
        plans: Sequence[AiTraderPlanRecord],
        wake_time: int,
        lang: AgentLang,
    ) -> str:
        if not closed_positions:
            return ""
        plan_by_pid = pair_closed_positions(closed_positions, plans)
        day_start = sgt_day_start_ms(wake_time)
        counts: dict[str, list[int]] = {}
        for pos in closed_positions:
            raw_id = pos.get("id")
            if raw_id is None:
                continue
            pnl = _to_dec(pos.get("closedPnl") if pos.get("closedPnl") is not None else pos.get("closed_pnl"))
            closed_ms = dt_to_ms(pos.get("updatedAt") or pos.get("updated_at"))
            plan = plan_by_pid.get(int(raw_id))
            sym = str(pos.get("symbol", "")).upper()
            side = str(pos.get("side", "")).upper()
            if (
                pnl is None
                or pnl >= 0
                or closed_ms < day_start
                or (plan is not None and plan.stale)
                or (scope.single and scope.symbol != sym)
            ):
                continue
            bucket = counts.setdefault(f"{sym} {side}", [0, 0])
            bucket[0] += 1
            if infer_close_manner(pos) == "stopLoss":
                bucket[1] += 1
        if not counts:
            return ""
        sep = self._prompts.get(lang, "trader.wake.lossesTodaySep")
        rows = sep.join(
            self._prompts.get(
                lang,
                "trader.wake.lossesTodayRow",
                {"position": k, "n": v[0], "stops": v[1]},
            )
            for k, v in sorted(counts.items())
        )
        return self._prompts.get(lang, "trader.wake.lossesToday", {"rows": rows}) + "\n"

    def plan_event_lines(self, raw_events: Sequence[Mapping[str, Any]], lang: AgentLang) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ev in raw_events:
            plan: AiTraderPlanRecord = ev["plan"]
            typ = str(ev.get("type", ""))
            if typ == "CLOSED":
                pos = ev["position"]
                price = pos.get("closedPrice") if pos.get("closedPrice") is not None else pos.get("closed_price")
                pnl = pos.get("closedPnl") if pos.get("closedPnl") is not None else pos.get("closed_pnl")
                text = self._prompts.get(
                    lang,
                    "trader.wake.eventClosed",
                    {
                        "symbol": plan.symbol,
                        "side": plan.side,
                        "manner": close_manner_text(self._prompts, pos, lang),
                        "price": num_str(price),
                        "pnl": money_str(pnl),
                        "playType": str(plan.play_type or ""),
                        "invalidation": plan.invalidation_condition or "?",
                    },
                )
            elif typ == "FILLED":
                text = self._prompts.get(
                    lang, "trader.wake.eventFilled", {"symbol": plan.symbol, "side": plan.side}
                )
            else:
                text = self._prompts.get(
                    lang, "trader.wake.eventCancelled", {"symbol": plan.symbol, "side": plan.side}
                )
            out.append({"symbol": plan.symbol, "text": text + "\n"})
        return out

    async def assemble(
        self,
        trader: AiTraderRecord,
        scope: WakeScope,
        equity: Decimal,
        positions: Sequence[Mapping[str, Any]],
        pending_orders: Sequence[Mapping[str, Any]],
        losses_today_line: str,
        live_plans: Sequence[AiTraderPlanRecord],
        plan_events_text: str,
        book: BookConclusion | None,
        segments: Mapping[str, Segment],
        wake_time: int,
        lang: AgentLang,
        fired_quietly: Sequence[AiTraderWatchRecord],
        armed: Sequence[AiTraderWatchRecord],
        marks: Mapping[str, Decimal],
    ) -> ObservationPack:
        shown: Callable[[str], bool] = (lambda s: s.upper() == scope.symbol) if scope.single else (lambda _s: True)
        shown_positions = [p for p in positions if shown(str(p.get("symbol", "")))]
        shown_orders = [o for o in pending_orders if shown(str(o.get("symbol", "")))]

        parts: list[str] = []
        ev_block = self._events_block(plan_events_text, fired_quietly, lang)
        if ev_block:
            parts.append(ev_block)

        watched: list[str] = [scope.symbol] if (scope.single and scope.symbol) else self.board(scope.tradable)
        for p in shown_positions:
            sym = str(p.get("symbol", "")).upper()
            if sym and sym not in watched:
                watched.append(sym)
        last_seen_map = await self.last_seen(trader, wake_time, watched)

        paths: dict[int, MarketWindow] = {}
        for p in shown_positions:
            pid = int(p.get("id") or p.get("positionId") or 0)
            sym = str(p.get("symbol", "")).upper()
            w = await self._path.build(p, last_seen_map.get(sym), wake_time)
            if w is not None:
                paths[pid] = w

        acct_json = WakeAccountState.account_state_json(
            self._prompts,
            lang,
            shown,
            equity,
            positions,
            pending_orders,
            live_plans,
            wake_time,
            paths,
        )
        parts.append("\n" + self._prompts.get(lang, "trader.wake.accountHeader") + "\n" + acct_json + "\n" + losses_today_line)

        if scope.single and scope.symbol:
            parts.append("\n" + self._coin_conclusion(scope.symbol, segments.get(scope.symbol), lang))
        else:
            parts.append("\n" + self._last_conclusion(book, segments, scope.tradable, lang))

        comm = await self._commitments(trader, shown_positions, shown_orders, live_plans, armed, segments, marks, wake_time, lang)
        if comm:
            parts.append(comm)
        busy = bool(fired_quietly or plan_events_text or comm)
        return ObservationPack(text="".join(parts), busy=busy, last_seen=last_seen_map)

    def _events_block(
        self, plan_events: str, fired_quietly: Sequence[AiTraderWatchRecord], lang: AgentLang
    ) -> str:
        if not plan_events and not fired_quietly:
            return ""
        lines: list[str] = ["\n" + self._prompts.get(lang, "trader.wake.eventsHeader")]
        for w in fired_quietly:
            lines.append(
                self._prompts.get(
                    lang,
                    "trader.wake.eventWatchFired",
                    {
                        "time": format_sgt(w.fired_at or 0),
                        "detail": WatchText.detail(w, w.fired_price, self._prompts, lang),
                        "note": WatchText.note(w, self._prompts, lang),
                    },
                )
            )
        return "\n".join(lines) + "\n" + plan_events

    def _coin_conclusion(self, symbol: str, seg: Segment | None, lang: AgentLang) -> str:
        header = self._prompts.get(lang, "trader.wake.single.lastConclusionHeader", {"symbol": symbol})
        if seg is None:
            return f"{header}\n{self._prompts.get(lang, 'trader.wake.lastSegmentNone', {'symbol': symbol})}\n"
        seg_hdr = self._prompts.get(lang, "trader.wake.lastSegment", {"symbol": symbol, "time": format_sgt_short(seg.wake_time)})
        return f"{header}\n{seg_hdr}\n{seg.body}\n"

    def _last_conclusion(
        self,
        book: BookConclusion | None,
        segments: Mapping[str, Segment],
        symbols: Collection[str],
        lang: AgentLang,
    ) -> str:
        if book is None and not segments:
            return self._prompts.get(lang, "trader.wake.lastConclusionNone") + "\n"
        lines: list[str] = [self._prompts.get(lang, "trader.wake.lastConclusionHeader")]
        if book is not None:
            c = self._decision_text.locate_conclusion(book.reasoning, lang)
            if c is not None:
                intro = DecisionText.intro(c.body(book.reasoning))
                if intro:
                    eq_str = (
                        format(book.equity.quantize(Decimal("1"), rounding=ROUND_HALF_UP), "f")
                        if book.equity is not None
                        else "?"
                    )
                    lines.append(
                        self._prompts.get(
                            lang,
                            "trader.wake.lastBookIntro",
                            {"time": format_sgt_short(book.wake_time), "equity": eq_str},
                        )
                    )
                    lines.append(intro)
        for sym, seg in segments.items():
            lines.append(
                self._prompts.get(
                    lang, "trader.wake.lastSegment", {"symbol": sym, "time": format_sgt_short(seg.wake_time)}
                )
            )
            lines.append(seg.body)
        for sym in sorted({s.upper() for s in symbols}):
            if sym not in segments:
                lines.append(self._prompts.get(lang, "trader.wake.lastSegmentNone", {"symbol": sym}))
        return "\n".join(lines) + "\n"

    async def _commitments(
        self,
        trader: AiTraderRecord,
        positions: Sequence[Mapping[str, Any]],
        pending_orders: Sequence[Mapping[str, Any]],
        live_plans: Sequence[AiTraderPlanRecord],
        armed: Sequence[AiTraderWatchRecord],
        segments: Mapping[str, Segment],
        marks: Mapping[str, Decimal],
        wake_time: int,
        lang: AgentLang,
    ) -> str:
        interval_ms = WakeIntervals.MS.get(trader.interval_code, WakeIntervals.MS[WakeIntervals.DEFAULT])
        plan_by_key = {(p.symbol.upper(), p.side.upper()): p for p in live_plans}
        last_bars: dict[str, str] = {}
        lines: list[str] = []

        for p in positions:
            sym = str(p.get("symbol", "")).upper()
            side = str(p.get("side", "LONG")).upper()
            plan = plan_by_key.get((sym, side))
            if sym not in last_bars:
                w = await self._path.last_closed_bar(sym, wake_time, interval_ms)
                last_bars[sym] = (
                    ""
                    if w is None
                    else self._prompts.get(
                        lang,
                        "trader.wake.commitBar",
                        {
                            "interval": trader.interval_code,
                            "open": num_str(w.open),
                            "high": num_str(w.high),
                            "low": num_str(w.low),
                            "close": num_str(w.close),
                        },
                    )
                )
            lines.append(
                self._prompts.get(
                    lang,
                    "trader.wake.commitPosition",
                    {
                        "symbol": sym,
                        "side": side,
                        "invalidation": plan.invalidation_condition if (plan and plan.invalidation_condition) else "?",
                        "bar": last_bars[sym],
                    },
                )
            )

        for o in pending_orders:
            oside = str(o.get("orderSide") or o.get("order_side") or "").upper()
            if not oside.startswith("OPEN_"):
                continue
            sym = str(o.get("symbol", "")).upper()
            side = oside.removeprefix("OPEN_")
            plan = plan_by_key.get((sym, side))
            limit_px = _to_dec(o.get("limitPrice") if o.get("limitPrice") is not None else o.get("limit_price"))
            placed = dt_to_ms(o.get("createdAt") or o.get("created_at")) or wake_time
            lines.append(
                self._prompts.get(
                    lang,
                    "trader.wake.commitOrder",
                    {
                        "symbol": sym,
                        "side": oside,
                        "limit": num_str(limit_px),
                        "pendingFor": humanize_held(self._prompts, lang, wake_time - placed),
                        "invalidation": plan.invalidation_condition if (plan and plan.invalidation_condition) else "?",
                        "distance": self._distance(limit_px, marks.get(sym), lang),
                    },
                )
            )

        for w in armed:
            if w.kind == WATCH_AT_TIME and w.at_time is not None:
                minutes = max(0, (w.at_time - wake_time + 59_999) // 60_000)
                line = self._prompts.get(
                    lang,
                    "trader.wake.commitWatchTime",
                    {
                        "symbol": w.symbol,
                        "at": format_sgt(w.at_time),
                        "note": w.note,
                        "forTag": WatchText.for_tag(w, self._prompts, lang),
                        "minutes": minutes,
                    },
                )
            else:
                line = self._prompts.get(
                    lang,
                    "trader.wake.commitWatchPrice",
                    {
                        "symbol": w.symbol,
                        "condition": WatchText.armed(w, self._prompts, lang),
                        "note": w.note,
                        "forTag": WatchText.for_tag(w, self._prompts, lang),
                        "distance": self._distance(w.level, marks.get(w.symbol), lang),
                    },
                )
            lines.append(line + WatchText.action(w, self._prompts, lang))

        armed_for = {w.for_symbol.upper() for w in armed}
        for sym, wait in self._wait_lines(segments).items():
            suffix = "" if sym.upper() in armed_for else self._prompts.get(lang, "trader.wake.commitWaitUnarmed")
            lines.append(self._prompts.get(lang, "trader.wake.commitWait", {"symbol": sym, "wait": wait}) + suffix)

        if not lines:
            return ""
        return "\n" + self._prompts.get(lang, "trader.wake.commitHeader") + "\n" + "\n".join(lines) + "\n"

    def _distance(self, level: Decimal | None, mark: Decimal | None, lang: AgentLang) -> str:
        if level is None or mark is None or level <= 0:
            return ""
        pct = ((mark - level) * Decimal("100") / level).quantize(_Q2, rounding=ROUND_HALF_UP)
        key = "trader.wake.commitBelow" if pct < 0 else "trader.wake.commitAbove"
        return self._prompts.get(
            lang,
            key,
            {"mark": num_str(mark), "level": num_str(level), "pct": num_str(abs(pct))},
        )

    def _wait_lines(self, segments: Mapping[str, Segment]) -> dict[str, str]:
        out: dict[str, str] = {}
        for sym, seg in segments.items():
            wait_long = re.escape(self._prompts.get(seg.lang, "trader.mark.waitLong"))
            wait_short = re.escape(self._prompts.get(seg.lang, "trader.mark.wait"))
            m = re.search(rf"(?m)^\s*(?:{wait_long}|{wait_short})\s*[:：]\s*(.+?)\s*$", seg.body)
            if not m:
                continue
            val = m.group(1)
            stripped_val = re.sub(r"[。.\s]+$", "", val)
            wait_none = self._prompts.get(seg.lang, "trader.mark.waitNone")
            if stripped_val.lower() != wait_none.lower():
                out[sym] = val
        return out

    async def _changes_text(self, symbol: str, now: int, lang: AgentLang) -> str:
        no_data = self._prompts.get(lang, "trader.wake.noData")
        vals = await self._path.changes(symbol, now)
        return " / ".join(no_data if v is None else f"{signed_str(v)}%" for v in vals)

    def _reference_tag(self, symbol: str, tradable: Collection[str], lang: AgentLang) -> str:
        up = {s.upper() for s in tradable}
        return "" if symbol.upper() in up else self._prompts.get(lang, "trader.wake.referenceTag")

    async def symbols_summary(
        self,
        trader: AiTraderRecord,
        rows: Sequence[str],
        tradable: Collection[str],
        last_seen_map: Mapping[str, int],
        wake_time: int,
        lang: AgentLang,
    ) -> str:
        interval_ms = WakeIntervals.MS.get(trader.interval_code, WakeIntervals.MS[WakeIntervals.DEFAULT])
        lines: list[str] = []
        for sym in rows:
            w = await self._path.symbol(sym, last_seen_map.get(sym), wake_time, interval_ms)
            if w is None:
                continue
            lines.append(
                self._prompts.get(
                    lang,
                    "trader.wake.symbolsRow",
                    {
                        "tag": self._reference_tag(sym, tradable, lang),
                        "symbol": sym,
                        "from": format_sgt_short(w.from_ms),
                        "to": format_sgt_short(w.to_ms),
                        "open": num_str(w.open),
                        "high": num_str(w.high),
                        "highAt": format_sgt_short(w.high_at),
                        "low": num_str(w.low),
                        "lowAt": format_sgt_short(w.low_at),
                        "close": num_str(w.close),
                        "changePct": num_str(w.change_pct),
                    },
                )
            )
        if not lines:
            return ""
        return "\n" + self._prompts.get(lang, "trader.wake.symbolsHeader") + "\n" + "\n".join(lines) + "\n"

    async def coin_facts(
        self,
        trader: AiTraderRecord,
        symbol: str,
        last_seen_map: Mapping[str, int],
        wake_time: int,
        quotes_map: Mapping[str, Mapping[str, Any]],
        now: int,
        lang: AgentLang,
    ) -> str:
        summary = await self.symbols_summary(trader, [symbol], [symbol], last_seen_map, wake_time, lang)
        parts: list[str] = [summary] if summary else []
        q = quotes_map.get(symbol)
        if q is not None:
            prefix = "" if summary else "\n"
            parts.append(
                prefix
                + self._prompts.get(
                    lang,
                    "trader.wake.single.quote",
                    {
                        "symbol": symbol,
                        "price": num_str(q.get("markPrice")),
                        "changes": await self._changes_text(symbol, now, lang),
                        "funding": str(q.get("lastFundingRate") if q.get("lastFundingRate") is not None else ""),
                    },
                )
                + "\n"
            )
        return "".join(parts)

    async def snapshot(
        self,
        quotes_map: Mapping[str, Mapping[str, Any]],
        tradable: Collection[str],
        now: int,
        lang: AgentLang,
    ) -> str:
        lines: list[str] = []
        for sym in self.board(tradable):
            q = quotes_map.get(sym)
            if q is None:
                continue
            lines.append(
                self._prompts.get(
                    lang,
                    "trader.wake.snapshotRow",
                    {
                        "symbol": sym,
                        "tag": self._reference_tag(sym, tradable, lang),
                        "price": num_str(q.get("markPrice")),
                        "changes": await self._changes_text(sym, now, lang),
                        "funding": str(q.get("lastFundingRate") if q.get("lastFundingRate") is not None else ""),
                    },
                )
            )
        if self._market is not None and hasattr(self._market, "snapshot"):
            try:
                eq_rows = await self._market.snapshot()
            except Exception:
                eq_rows = []
            filtered = [e for e in (eq_rows or []) if _extract_field(e, "symbol") in EQUITY_NAMES]
            if filtered:
                lines.append(self._prompts.get(lang, "trader.wake.equitiesHeader"))
                for e in filtered:
                    esym = str(_extract_field(e, "symbol"))
                    ename = self._prompts.get(lang, f"trader.wake.equity.{EQUITY_NAMES[esym]}")
                    px = _extract_field(e, "price")
                    chg = _to_dec(_extract_field(e, "changePct1d", "change_pct_1d")) or Decimal("0")
                    tms = int(_extract_field(e, "timeMs", "time_ms") or now)
                    lines.append(
                        self._prompts.get(
                            lang,
                            "trader.wake.equityRow",
                            {
                                "name": ename,
                                "price": num_str(px),
                                "change": signed_str(chg),
                                "time": format_sgt(tms),
                            },
                        )
                    )
        return ("\n".join(lines) + "\n") if lines else ""

    async def account_overview(
        self,
        symbol: str,
        equity: Decimal,
        available: Decimal | None,
        positions: Sequence[Mapping[str, Any]],
        pending_orders: Sequence[Mapping[str, Any]],
        quotes_map: Mapping[str, Mapping[str, Any]],
        now: int,
        lang: AgentLang,
    ) -> str:
        total_loss = sum((position_loss_at_stops(p) for p in positions), Decimal("0"))
        lines: list[str] = [
            "\n" + self._prompts.get(lang, "trader.wake.single.accountHeader"),
            self._prompts.get(
                lang,
                "trader.wake.single.accountLine",
                {
                    "equity": money_str(equity),
                    "available": "?" if available is None else money_str(available),
                    "lossAtStops": num_str(pct_of_equity(total_loss, equity)),
                },
            ),
        ]
        others = False
        for p in positions:
            psym = str(p.get("symbol", "")).upper()
            if psym == symbol.upper():
                continue
            others = True
            upnl = p.get("unrealizedPnl") if p.get("unrealizedPnl") is not None else p.get("unrealized_pnl")
            entry = p.get("entryPrice") if p.get("entryPrice") is not None else p.get("entry_price")
            lines.append(
                self._prompts.get(
                    lang,
                    "trader.wake.single.otherPosition",
                    {
                        "symbol": psym,
                        "side": str(p.get("side", "")).upper(),
                        "quantity": num_str(p.get("quantity")),
                        "entry": num_str(entry),
                        "leverage": p.get("leverage", ""),
                        "pnl": money_str(upnl),
                        "lossAtStop": num_str(pct_of_equity(position_loss_at_stops(p), equity)),
                    },
                )
            )
        for o in pending_orders:
            osym = str(o.get("symbol", "")).upper()
            oside = str(o.get("orderSide") or o.get("order_side") or "").upper()
            if osym == symbol.upper() or not oside.startswith("OPEN_"):
                continue
            others = True
            limit_px = o.get("limitPrice") if o.get("limitPrice") is not None else o.get("limit_price")
            lines.append(
                self._prompts.get(
                    lang,
                    "trader.wake.single.otherOrder",
                    {
                        "symbol": osym,
                        "side": oside.removeprefix("OPEN_"),
                        "limit": num_str(limit_px),
                        "quantity": num_str(o.get("quantity")),
                        "lossAtStop": num_str(pct_of_equity(order_loss_at_stops(o), equity)),
                    },
                )
            )
        if not others:
            lines.append(self._prompts.get(lang, "trader.wake.single.otherNone"))
        bm = quotes_map.get(BENCHMARK_SYMBOL)
        if symbol.upper() != BENCHMARK_SYMBOL and bm is not None:
            lines.append(
                self._prompts.get(
                    lang,
                    "trader.wake.single.benchmark",
                    {
                        "price": num_str(bm.get("markPrice")),
                        "changes": await self._changes_text(BENCHMARK_SYMBOL, now, lang),
                    },
                )
            )
        return "\n".join(lines) + "\n"

    def history(
        self,
        recent: Sequence[RecentWake],
        closed_positions: Sequence[Mapping[str, Any]] | None,
        plans: Sequence[AiTraderPlanRecord],
        lang: AgentLang,
    ) -> str:
        parts: list[str] = []
        traj = self._trajectory(recent, lang)
        if traj:
            parts.append("\n" + traj)
        if closed_positions:
            stats = self._play_stats.assemble(closed_positions, plans, lang)
            if stats:
                parts.append("\n" + stats)
        return "".join(parts)

    def _trajectory(self, recent: Sequence[RecentWake], lang: AgentLang) -> str:
        if not recent:
            return ""
        lines: list[str] = [self._prompts.get(lang, "trader.wake.trajectoryHeader")]
        for w in recent[: self.RECENT_DECISIONS]:
            row = f"- {format_sgt_short(w.wake_time)} [{w.status}]"
            if w.symbol:
                row += " " + self._prompts.get(lang, "trader.wake.trajectorySingle", {"symbol": w.symbol})
            if w.equity is not None:
                eq_int = format(w.equity.quantize(Decimal("1"), rounding=ROUND_HALF_UP), "f")
                row += " " + self._prompts.get(lang, "trader.label.equity", {"value": eq_int})
            if w.error and w.error.strip():
                row += " " + w.error.strip()
            if w.tools:
                counts: dict[str, int] = {}
                for name in w.tools:
                    counts[name] = counts.get(name, 0) + 1
                counted = ", ".join(k if v == 1 else f"{k}×{v}" for k, v in counts.items())
                row += " " + self._prompts.get(lang, "trader.wake.trajectoryTools", {"tools": counted})
            lines.append(row)
        return "\n".join(lines) + "\n"

    def busy_elsewhere(self, scope: WakeScope, busy_symbols: Collection[str], lang: AgentLang) -> str:
        if scope.single or not busy_symbols:
            return ""
        joined = ", ".join(sorted({s.upper() for s in busy_symbols}))
        return "\n" + self._prompts.get(lang, "trader.wake.busyElsewhere", {"symbols": joined}) + "\n"


def _extract_field(obj: Any, *keys: str) -> Any:
    if isinstance(obj, Mapping):
        for k in keys:
            if k in obj and obj[k] is not None:
                return obj[k]
        return None
    for k in keys:
        if hasattr(obj, k):
            val = getattr(obj, k)
            if val is not None:
                return val
    return None


@dataclass
class PreparedBriefing:
    observation: str
    has_commitments: bool
    last_wake_time: int | None
    last_seen: dict[str, int]
    busy_note: str
    symbols_summary: str
    history_text: str
    snapshot_text: str
    calendar_text: str | None
    coin_facts: str
    overview_text: str
    owner_note: str
    injected_note: str | None
    due_events: list[dict[str, Any]]
    watch_hits: dict[int, int]
    reported_watch_ids: list[int]
    closed_positions_cache: list[dict[str, Any]] | None = None


class WakeBriefing:
    """Prepares all code-computed observation and market/calendar blocks for a wake-up round."""

    def __init__(
        self,
        repo: Any,
        sim_client: Any,
        *,
        market_data: Any | None = None,
        econ_repo: Any | None = None,
        prompts: PromptCatalogProtocol | None = None,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        self._repo = repo
        self._sim = sim_client
        self._prompts = prompts or get_default_prompt_catalog()
        self._clock_ms = clock_ms
        self._obs = WakeObservation(repo, market_data=market_data, prompts=self._prompts, econ_repo=econ_repo)
        self._cal = EconCalendarAssembler(econ_repo, self._prompts)

    @staticmethod
    def last_real_wake(recent: Sequence[RecentWake]) -> int | None:
        for r in recent:
            if r.status != "SKIPPED":
                return r.wake_time
        return None

    async def prepare(
        self,
        trader: AiTraderRecord,
        scope: WakeScope,
        wake_time: int,
        kind: str,
        equity: Decimal,
        positions: Sequence[Mapping[str, Any]],
        pending_orders: Sequence[Mapping[str, Any]],
        live_plans: Sequence[AiTraderPlanRecord],
        due_events: list[dict[str, Any]],
        triggers: Sequence[WakeTrigger],
        busy_elsewhere: Sequence[str],
        lang: AgentLang,
        *,
        closed_positions: list[dict[str, Any]] | None = None,
        owner_note_tuple: tuple[str, str | None] = ("", None),
        consume_note_fn: Callable[[AiTraderRecord, str], Awaitable[Any]] | None = None,
    ) -> PreparedBriefing:
        all_plans = await self._repo.list_plans(trader.id, trader.round_no)
        recent = [] if scope.single else await self._obs.recent_wakes(trader, wake_time, all_plans)
        busy_set = {s.upper() for s in busy_elsewhere}

        trigger_watch_ids = {t.watch.id for t in triggers if isinstance(t, WatchTrigger)}
        if hasattr(self._repo, "list_fired_unreported_watches"):
            fired_raw = await self._repo.list_fired_unreported_watches(trader.id, trader.round_no)
        else:
            fired_raw = []
        quiet = [
            w
            for w in fired_raw
            if w.id not in trigger_watch_ids
            and ((w.for_symbol.upper() == scope.symbol) if scope.single else (w.for_symbol.upper() not in busy_set))
        ]

        armed_all = await self._repo.list_armed_watches(trader.id, trader.round_no)
        armed = [w for w in armed_all if w.for_symbol.upper() == scope.symbol] if scope.single else armed_all

        quoted_syms: list[str] = (
            [BENCHMARK_SYMBOL, scope.symbol] if (scope.single and scope.symbol) else WakeObservation.board(scope.tradable)
        )
        for w in armed:
            sym_u = w.symbol.upper()
            if sym_u not in quoted_syms:
                quoted_syms.append(sym_u)
        quotes_map = await self._obs.quotes(quoted_syms)
        marks: dict[str, Decimal] = {}
        for sym, q in quotes_map.items():
            mp = _to_dec(q.get("markPrice"))
            if mp is not None:
                marks[sym] = mp

        if closed_positions is None and trader.sim_user_id is not None:
            try:
                closed_positions = list(
                    await self._sim.get_closed_positions(trader.sim_user_id, limit=PlayStatsAssembler.FETCH_LIMIT)
                )
            except Exception as exc:
                logger.warning("[WakeBriefing] get_closed_positions failed traderId=%s: %s", trader.id, exc)
                closed_positions = None

        losses_line = self._obs.losses_today(scope, closed_positions, all_plans, wake_time, lang)
        events_text = "".join(str(e.get("text", "")) for e in due_events)
        book_conc = None if scope.single else await self._obs.last_book_conclusion(trader, wake_time, all_plans)
        segments = await self._obs.latest_segments(trader, wake_time, scope.tradable, all_plans)

        pack = await self._obs.assemble(
            trader=trader,
            scope=scope,
            equity=equity,
            positions=positions,
            pending_orders=pending_orders,
            losses_today_line=losses_line,
            live_plans=live_plans,
            plan_events_text=events_text,
            book=book_conc,
            segments=segments,
            wake_time=wake_time,
            lang=lang,
            fired_quietly=quiet,
            armed=armed,
            marks=marks,
        )

        owner_note_text, injected_note = owner_note_tuple
        if injected_note is not None and consume_note_fn is not None:
            await consume_note_fn(trader, injected_note)

        now_val = self._clock_ms()
        interval_ms = WakeIntervals.MS.get(trader.interval_code, WakeIntervals.MS[WakeIntervals.DEFAULT])
        calendar_text: str | None = None
        overview_text = ""
        coin_facts_text = ""
        symbols_sum = ""
        history_text = ""
        snapshot_text = ""

        if scope.single and scope.symbol:
            available: Decimal | None = None
            bal_fn = getattr(self._sim, "get_balance_detail", None)
            if bal_fn is not None and trader.sim_user_id is not None:
                try:
                    bal = await bal_fn(trader.sim_user_id)
                    available = _to_dec(bal.get("available")) if isinstance(bal, Mapping) else None
                except Exception:
                    available = None
            overview_text = await self._obs.account_overview(
                scope.symbol, equity, available, positions, pending_orders, quotes_map, now_val, lang
            )
            coin_facts_text = await self._obs.coin_facts(
                trader, scope.symbol, pack.last_seen, wake_time, quotes_map, now_val, lang
            )
        else:
            since_ms = WakeIntervals.align(wake_time, interval_ms) - interval_ms
            calendar_text = await self._cal.assemble(now_val, since_ms, lang)
            symbols_sum = await self._obs.symbols_summary(
                trader, WakeObservation.board(scope.tradable), scope.tradable, pack.last_seen, wake_time, lang
            )
            history_text = self._obs.history(recent, closed_positions, all_plans, lang)
            snapshot_text = await self._obs.snapshot(quotes_map, scope.tradable, now_val, lang)

        watch_hits: dict[int, int] = {wid: wake_time for wid in trigger_watch_ids}
        for w in quiet:
            watch_hits[w.id] = wake_time

        return PreparedBriefing(
            observation=pack.text,
            has_commitments=pack.busy,
            last_wake_time=self.last_real_wake(recent),
            last_seen=pack.last_seen,
            busy_note=self._obs.busy_elsewhere(scope, busy_elsewhere, lang),
            symbols_summary=symbols_sum,
            history_text=history_text,
            snapshot_text=snapshot_text,
            calendar_text=calendar_text,
            coin_facts=coin_facts_text,
            overview_text=overview_text,
            owner_note=owner_note_text,
            injected_note=injected_note,
            due_events=due_events,
            watch_hits=watch_hits,
            reported_watch_ids=list(trigger_watch_ids) + [w.id for w in quiet],
            closed_positions_cache=closed_positions,
        )

    async def fresh_snapshot(self, scope: WakeScope, lang: AgentLang) -> str:
        board_syms = WakeObservation.board(scope.tradable)
        quotes_map = await self._obs.quotes(board_syms)
        return await self._obs.snapshot(quotes_map, scope.tradable, self._clock_ms(), lang)

    async def fresh_account_json(
        self,
        trader: AiTraderRecord,
        scope: WakeScope,
        wake_time: int,
        lang: AgentLang,
    ) -> str:
        assert trader.sim_user_id is not None
        equity = await self._sim.get_equity(trader.sim_user_id)
        positions = await self._sim.get_all_positions(trader.sim_user_id)
        pending = await self._sim.get_pending_orders(trader.sim_user_id, None)
        live = await self._repo.list_plans(trader.id, trader.round_no, status="LIVE")
        shown: Callable[[str], bool] = (lambda s: s.upper() == scope.symbol) if scope.single else (lambda _s: True)
        return WakeAccountState.account_state_json(
            self._prompts, lang, shown, equity, positions, pending, live, wake_time
        )

    async def coin_state_json(
        self,
        trader: AiTraderRecord,
        symbol: str,
        wake_time: int,
        lang: AgentLang,
    ) -> str | None:
        if trader.sim_user_id is None:
            return None
        try:
            equity = await self._sim.get_equity(trader.sim_user_id)
            positions = await self._sim.get_all_positions(trader.sim_user_id)
            pending = await self._sim.get_pending_orders(trader.sim_user_id, None)
            live = await self._repo.list_plans(trader.id, trader.round_no, status="LIVE")
            armed = [
                w
                for w in await self._repo.list_armed_watches(trader.id, trader.round_no)
                if w.for_symbol.upper() == symbol.upper()
            ]
            acct = json.loads(
                WakeAccountState.account_state_json(
                    self._prompts, lang, lambda s: s.upper() == symbol.upper(), equity, positions, pending, live, wake_time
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
                for w in armed
            ]
            return json.dumps(acct, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            return None


# ==================== EntryContextCapturer & EconCalendarGate ====================


class EntryContextCapturer:
    """Captures 1h technical, calendar proximity, and funding snapshot at order entry into `entry_ctx_json`."""

    EVENT_LOOKAROUND_MS = 12 * 3_600_000
    INDICATOR_BARS = 192

    def __init__(self, market_data: Any | None = None, econ_repo: Any | None = None) -> None:
        self._market = market_data
        self._econ = econ_repo

    async def capture(
        self,
        symbol: str,
        order_type: str,
        entry_ref: Decimal,
        stop_price: Decimal,
        leverage: int,
        now_ms_val: int,
    ) -> str:
        sym = symbol.strip().upper()
        stop_dist = abs(entry_ref - stop_price)
        stop_pct = (
            ((stop_dist * Decimal("100")) / entry_ref).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
            if entry_ref > 0
            else Decimal("0")
        )
        out: dict[str, Any] = {
            "orderType": order_type,
            "leverage": leverage,
            "placedAt": now_ms_val,
            "hourBj": datetime.fromtimestamp(now_ms_val / 1000.0, tz=SGT).hour,
            "stopPct": float(stop_pct),
        }

        if self._market is not None and hasattr(self._market, "fetch_klines") and hasattr(self._market, "calc_indicators"):
            try:
                bars = await self._market.fetch_klines(sym, "1h", self.INDICATOR_BARS)
                closed = [b for b in bars if getattr(b, "close_time", 0) <= now_ms_val] or list(bars)
                if closed:
                    ind = self._market.calc_indicators(closed)
                    atr = _to_dec(ind.get("atr14"))
                    if atr is not None and atr > 0:
                        out["atr1h"] = float(atr)
                        out["stopAtr"] = float((stop_dist / atr).quantize(_Q2, rounding=ROUND_HALF_UP))
                    adx = _to_dec(ind.get("adx"))
                    if adx is not None:
                        out["adx1h"] = float(adx)
                    boll_bw = _to_dec(ind.get("boll_bandwidth"))
                    if boll_bw is not None:
                        out["bollBw1h"] = float(boll_bw)
            except Exception as exc:
                logger.warning("[EntryContext] indicator fetch failed %s: %s", sym, exc)

        if self._econ is not None and hasattr(self._econ, "select_window"):
            try:
                events = await self._econ.select_window(
                    now_ms_val - self.EVENT_LOOKAROUND_MS,
                    now_ms_val + self.EVENT_LOOKAROUND_MS,
                )
                us_events = [e for e in events if getattr(e, "country", None) == EconCalendarAssembler.COUNTRY]
                if us_events:
                    nearest = min(us_events, key=lambda r: abs(r.event_time - now_ms_val))
                    out["eventMin"] = int((nearest.event_time - now_ms_val) / 60_000)
                    out["eventTitle"] = nearest.title
            except Exception as exc:
                logger.warning("[EntryContext] calendar lookup failed: %s", exc)

        if self._market is not None and hasattr(self._market, "premium_index"):
            try:
                prem = await self._market.premium_index(sym)
                if isinstance(prem, Mapping) and prem.get("lastFundingRate") is not None:
                    out["funding"] = str(prem["lastFundingRate"])
            except Exception as exc:
                logger.warning("[EntryContext] funding lookup failed %s: %s", sym, exc)

        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


class EconCalendarGate:
    """Single-flight pre-wake gate waiting up to `max_wait_ms` for pending US numeric calendar actuals."""

    LOOKBACK_MS = 10 * 60_000

    def __init__(
        self,
        econ_repo: Any | None = None,
        sync_fn: Callable[[int, int], Awaitable[Any]] | None = None,
        *,
        poll_ms: int = 5_000,
        max_wait_ms: int = 30_000,
        clock_ms: Callable[[], int] = now_ms,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._repo = econ_repo
        self._sync_fn = sync_fn
        self._poll_ms = poll_ms
        self._max_wait_ms = max_wait_ms
        self._clock_ms = clock_ms
        self._sleep_fn = sleep_fn
        self._last_boundary: int = -1
        self._gate_task: asyncio.Task[None] | None = None

    async def wait_released(self, boundary_ms: int) -> None:
        """Await release for `boundary_ms`; concurrent callers on the same boundary share one poll task."""
        if boundary_ms != self._last_boundary:
            self._last_boundary = boundary_ms
            if await self._has_pending(boundary_ms):
                self._gate_task = asyncio.create_task(self._poll_until_released(boundary_ms))
            else:
                self._gate_task = None
        if self._gate_task is not None:
            try:
                await self._gate_task
            except Exception as exc:
                logger.warning("[EconGate] wait failed boundary=%s: %s", boundary_ms, exc)

    async def _has_pending(self, boundary_ms: int) -> bool:
        if self._repo is None or not hasattr(self._repo, "select_window"):
            return False
        try:
            rows = await self._repo.select_window(boundary_ms - self.LOOKBACK_MS, boundary_ms)
            return any(
                getattr(r, "country", None) == EconCalendarAssembler.COUNTRY
                and getattr(r, "actual", None) is None
                and (getattr(r, "forecast", None) is not None or getattr(r, "previous", None) is not None)
                for r in rows
            )
        except Exception as exc:
            logger.warning("[EconGate] pending check failed, releasing: %s", exc)
            return False

    async def _poll_until_released(self, boundary_ms: int) -> None:
        start = self._clock_ms()
        logger.info("[EconGate] boundary=%s hit macro release; waiting for actuals", boundary_ms)
        while True:
            if self._sync_fn is not None:
                try:
                    await self._sync_fn(boundary_ms - self.LOOKBACK_MS, boundary_ms)
                except Exception as exc:
                    logger.warning("[EconGate] sync poll failed: %s", exc)
            waited = self._clock_ms() - start
            if not await self._has_pending(boundary_ms):
                logger.info("[EconGate] boundary=%s actuals settled (waited %sms)", boundary_ms, waited)
                return
            if waited >= self._max_wait_ms:
                logger.warning("[EconGate] boundary=%s timed out after %sms, releasing", boundary_ms, self._max_wait_ms)
                return
            await self._sleep_fn(self._poll_ms / 1000.0)
