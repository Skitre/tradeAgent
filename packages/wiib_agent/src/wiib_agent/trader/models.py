"""Domain models, wire views, WakeIntervals, WakeWindow, and WatchAction for AI Trader."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import Field

from wiib_agent.devices.protocols import SGT, now_ms, utc_now
from wiib_common.schemas import CamelModel

INITIAL_BALANCE = Decimal("10000")
MAX_PER_USER = 3
MAX_ROUNDS_KEPT = 10
MAX_SYMBOLS = 3
MAX_CUSTOM_PROMPT = 4000
BUST_OUT_FLOOR = Decimal("100")
MAX_CONSECUTIVE_FAILURES = 5
MAX_NOTE_CHARS = 500
MAX_NOTE_ROUNDS = 24
EQUITY_DROP_PCT_MIN = Decimal("1")
EQUITY_DROP_PCT_MAX = Decimal("90")

STATUS_PAUSED = "PAUSED"
STATUS_RUNNING = "RUNNING"
STATUS_LIQUIDATED = "LIQUIDATED"

DECISION_STATUS_OK = "OK"
DECISION_STATUS_ERROR = "ERROR"
DECISION_STATUS_SKIPPED = "SKIPPED"

KIND_TRADE = "TRADE"
KIND_ALERT = "ALERT"
KIND_MANUAL = "MANUAL"
KIND_EVENT = "EVENT"
KIND_WATCH = "WATCH"
KIND_DRAWDOWN = "DRAWDOWN"
KIND_REVIEW = "REVIEW"
KIND_DEBRIEF = "DEBRIEF"
KIND_PRESET = "PRESET"

WAKE_KINDS: tuple[str, ...] = (
    KIND_TRADE,
    KIND_ALERT,
    KIND_MANUAL,
    KIND_EVENT,
    KIND_WATCH,
    KIND_DRAWDOWN,
)

PLAN_STATUS_LIVE = "LIVE"
PLAN_STATUS_CLOSED = "CLOSED"

WATCH_STATUS_ARMED = "ARMED"
WATCH_STATUS_FIRED = "FIRED"
WATCH_STATUS_REPLACED = "REPLACED"

WATCH_TOUCH_ABOVE = "TOUCH_ABOVE"
WATCH_TOUCH_BELOW = "TOUCH_BELOW"
WATCH_CLOSE_ABOVE = "CLOSE_ABOVE"
WATCH_CLOSE_BELOW = "CLOSE_BELOW"
WATCH_AT_TIME = "AT_TIME"

ACTION_MOVE_STOP = "MOVE_STOP"
ACTION_CLOSE = "CLOSE"
ACTION_CANCEL_ORDER = "CANCEL_ORDER"


class WakeIntervals:
    """Heartbeat interval codes and alignment math."""

    MS: dict[str, int] = {
        "5m": 300_000,
        "15m": 900_000,
        "1h": 3_600_000,
        "4h": 14_400_000,
        "1d": 86_400_000,
    }
    CODES: frozenset[str] = frozenset({"1h", "4h"})
    DEFAULT: str = "1h"

    @staticmethod
    def align(epoch_ms: int, interval_ms: int) -> int:
        return epoch_ms - (epoch_ms % interval_ms)


@dataclass(frozen=True)
class WakeWindow:
    """SGT (UTC+8) inclusive 5-minute granularity wake window (`HH:mm-HH:mm`), supporting midnight crossing."""

    from_min: int
    to_min: int

    _FORMAT = re.compile(r"^(\d{2}):(\d{2})-(\d{2}):(\d{2})$")
    _DAY_MS = 86_400_000

    @classmethod
    def parse(cls, text: str | None) -> WakeWindow | None:
        if text is None or not text.strip():
            return None
        match = cls._FORMAT.match(text.strip())
        if not match:
            raise ValueError("trader.config.window.format")
        from_min = cls._minute_of_day(match.group(1), match.group(2))
        to_min = cls._minute_of_day(match.group(3), match.group(4))
        if from_min == to_min:
            raise ValueError("trader.config.window.sameEnds")
        return cls(from_min=from_min, to_min=to_min)

    @staticmethod
    def _minute_of_day(hh: str, mm: str) -> int:
        h = int(hh)
        m = int(mm)
        if h > 23 or m > 59:
            raise ValueError("trader.config.window.badTime")
        if m % 5 != 0:
            raise ValueError("trader.config.window.minuteStep")
        return h * 60 + m

    @classmethod
    def of(cls, wake_window: str | None) -> WakeWindow | None:
        try:
            return cls.parse(wake_window)
        except ValueError:
            return None

    def contains(self, epoch_ms: int) -> bool:
        dt = datetime.fromtimestamp(epoch_ms / 1000, tz=SGT)
        minute = dt.hour * 60 + dt.minute
        if self.from_min <= self.to_min:
            return self.from_min <= minute <= self.to_min
        return minute >= self.from_min or minute <= self.to_min

    def next_boundary_from(self, aligned_epoch_ms: int, interval_ms: int) -> int:
        t = aligned_epoch_ms
        steps = self._DAY_MS // interval_ms
        for _ in range(steps + 1):
            if self.contains(t):
                return t
            t += interval_ms
        return -1

    def is_last_boundary(self, boundary_ms: int, interval_ms: int) -> bool:
        return self.contains(boundary_ms) and not self.contains(boundary_ms + interval_ms)

    def text(self) -> str:
        return f"{self.from_min // 60:02d}:{self.from_min % 60:02d}-{self.to_min // 60:02d}:{self.to_min % 60:02d}"


class TraderSpec(CamelModel):
    """Hard risk guardrails enforced on every AI Trader."""

    leverage_min: int = 3
    leverage_max: int = 20
    margin_pct_max: Decimal = Decimal("20")
    allow_multi_position: bool = True
    allow_hedge: bool = False

    @classmethod
    def defaults(cls) -> TraderSpec:
        return cls(
            leverage_min=3,
            leverage_max=20,
            margin_pct_max=Decimal("20"),
            allow_multi_position=True,
            allow_hedge=False,
        )


LEVERAGE_HARD_MAX = 125
MARGIN_PCT_HARD_MIN = Decimal("0.1")
MARGIN_PCT_HARD_MAX = Decimal("50")


@dataclass
class AiTraderRecord:
    id: int = 0
    user_id: int = 0
    name: str = ""
    status: str = STATUS_PAUSED
    paused_reason: str | None = None
    symbols: str = "BTCUSDT"
    interval_code: str = WakeIntervals.DEFAULT
    custom_prompt: str | None = None
    memory: str | None = None
    owner_note: str | None = None
    owner_note_rounds: int = 0
    unreported_events: str | None = None
    sim_user_id: int | None = None
    round_no: int = 1
    consecutive_failures: int = 0
    leverage_min: int = 3
    leverage_max: int = 20
    margin_pct_max: Decimal = Decimal("20")
    allow_multi_position: bool = True
    allow_hedge: bool = False
    review_enabled: bool = True
    learned_restriction_hold: bool = False
    alert_enabled: bool = True
    alert_threshold_mult: Decimal = Decimal("1.0")
    equity_drop_pct: Decimal | None = None
    equity_peak: Decimal | None = None
    equity_peak_at: int | None = None
    web_search_enabled: bool = False
    wake_window: str | None = None
    llm_endpoint_id: int | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    @property
    def spec(self) -> TraderSpec:
        return TraderSpec(
            leverage_min=self.leverage_min,
            leverage_max=self.leverage_max,
            margin_pct_max=self.margin_pct_max,
            allow_multi_position=self.allow_multi_position,
            allow_hedge=self.allow_hedge,
        )

    @property
    def symbol_list(self) -> list[str]:
        if not self.symbols:
            return []
        return [s.strip().upper() for s in self.symbols.split(",") if s.strip()]


@dataclass
class AiTraderDecisionRecord:
    id: int = 0
    trader_id: int = 0
    round_no: int = 1
    wake_time: int = 0
    interval_code: str = WakeIntervals.DEFAULT
    kind: str = KIND_TRADE
    symbol: str | None = None
    status: str = DECISION_STATUS_OK
    equity: Decimal | None = None
    reasoning: str | None = None
    actions_json: str | None = None
    tool_calls: int = 0
    model_calls: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    latency_ms: int | None = None
    error: str | None = None
    memory_after: str | None = None
    trace_json: str | None = None
    position_id: int | None = None
    created_at: datetime = field(default_factory=utc_now)
    has_trace: bool = False


@dataclass
class AiTraderPlanRecord:
    id: int = 0
    trader_id: int = 0
    round_no: int = 1
    symbol: str = ""
    side: str = "LONG"
    play_type: str | None = None
    signals_used: str | None = None
    invalidation_condition: str = ""
    entry_price: Decimal | None = None
    stop_loss_price: Decimal | None = None
    take_profits_json: str | None = None
    opened_wake_time: int = 0
    revisions_json: str | None = None
    status: str = PLAN_STATUS_LIVE
    closed_wake_time: int | None = None
    stale: bool = False
    position_id: int | None = None
    entry_ctx_json: str | None = None
    order_group: str | None = None
    entries_json: str | None = None
    review_id: int | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)


@dataclass
class AiTraderWatchRecord:
    id: int = 0
    trader_id: int = 0
    round_no: int = 1
    symbol: str = ""
    for_symbol: str = ""
    kind: str = WATCH_TOUCH_ABOVE
    level: Decimal | None = None
    period: str | None = None
    at_time: int | None = None
    note: str = ""
    status: str = WATCH_STATUS_ARMED
    fired_at: int | None = None
    fired_price: Decimal | None = None
    woke_at: int | None = None
    action_json: str | None = None
    action_result: str | None = None
    action_ok: bool | None = None
    created_wake_time: int = field(default_factory=now_ms)
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    def parsed_action(self) -> dict[str, Any] | None:
        if not self.action_json:
            return None
        try:
            loaded = json.loads(self.action_json)
            return loaded if isinstance(loaded, dict) else None
        except Exception:
            return None


# ==================== REST Request / Response Models ====================


class TraderPublicView(CamelModel):
    id: int
    name: str
    model: str | None = None
    status: str
    paused_reason: str | None = None
    symbols: str
    interval_code: str
    round_no: int
    equity: Decimal
    pnl_pct: Decimal
    mine: bool
    wake_window: str | None = None


class TraderOwnerView(CamelModel):
    pub: TraderPublicView
    llm_endpoint_id: int | None = None
    custom_prompt: str | None = None
    spec: TraderSpec
    alert_enabled: bool = True
    alert_threshold_mult: Decimal = Decimal("1.0")
    equity_drop_pct: Decimal | None = None
    review_enabled: bool = True
    learned_restriction_hold: bool = False
    web_search_enabled: bool = False
    wake_window: str | None = None


class AiTraderPlanView(CamelModel):
    id: int
    trader_id: int
    round_no: int
    symbol: str
    side: str
    play_type: str | None = None
    signals_used: str | None = None
    invalidation_condition: str
    entry_price: Decimal | None = None
    stop_loss_price: Decimal | None = None
    take_profits_json: str | None = None
    entries_json: str | None = None
    opened_wake_time: int
    revisions_json: str | None = None
    stale: bool | None = False


class TraderWatchView(CamelModel):
    id: int
    symbol: str
    for_symbol: str
    kind: str
    level: Decimal | None = None
    period: str | None = None
    at_time: int | None = None
    note: str
    action_json: str | None = None
    created_wake_time: int


class TraderDetailView(CamelModel):
    trader: TraderPublicView
    positions: list[dict[str, Any]] = Field(default_factory=list)
    pending_orders: list[dict[str, Any]] = Field(default_factory=list)
    plans: list[AiTraderPlanView] = Field(default_factory=list)
    memory: str | None = None
    last_review_at: int | None = None
    next_wake_at: int | None = None
    watches: list[TraderWatchView] = Field(default_factory=list)


class AiTraderDecisionView(CamelModel):
    id: int
    trader_id: int
    round_no: int
    wake_time: int
    interval_code: str
    kind: str
    symbol: str | None = None
    position_id: int | None = None
    status: str
    equity: Decimal | None = None
    reasoning: str | None = None
    actions_json: str | None = None
    tool_calls: int = 0
    model_calls: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    latency_ms: int | None = None
    error: str | None = None
    created_at: str
    has_trace: bool = False


class TraderEquityPoint(CamelModel):
    at: int
    equity: Decimal


class TradeDecisionRef(CamelModel):
    id: int
    wake_time: int
    kind: str
    reasoning: str | None = None
    reason: str | None = None


class TradeRecordView(CamelModel):
    position_id: int
    symbol: str
    side: str
    leverage: int | None = None
    entry_price: Decimal
    closed_price: Decimal | None = None
    closed_pnl: Decimal | None = None
    opened_at: int
    closed_at: int
    close_manner_key: str
    plan: AiTraderPlanView | None = None
    open_decision: TradeDecisionRef | None = None
    close_decision: TradeDecisionRef | None = None
    debrief: TradeDecisionRef | None = None
    debriefable: bool = False
    debriefing: bool = False
    debrief_error: str | None = None
    review: TradeDecisionRef | None = None
    review_due_at: int | None = None


class TraderActionPanel(CamelModel):
    name: str
    status: str
    paused_reason: str | None = None
    last_wake_at: int | None = None
    next_wake_at: int | None = None
    wake_blocked_reason: str | None = None
    today_wakes: dict[str, int] = Field(default_factory=dict)
    last_review_at: int | None = None
    last_review_status: str | None = None
    has_review_material: bool = False
    review_blocked_reason: str | None = None
    note: str | None = None
    note_rounds: int = 0
    note_max_rounds: int = MAX_NOTE_ROUNDS
    note_max_chars: int = MAX_NOTE_CHARS


class TraderActionResult(CamelModel):
    ok: bool
    message: str


class TraderUpsertRequest(CamelModel):
    name: str = ""
    symbols: str = ""
    interval_code: str = WakeIntervals.DEFAULT
    custom_prompt: str | None = None
    llm_endpoint_id: int | None = None
    spec: TraderSpec | None = None
    alert_enabled: bool | None = True
    alert_threshold_mult: Decimal | None = Decimal("1.0")
    equity_drop_pct: Decimal | None = None
    review_enabled: bool | None = True
    learned_restriction_hold: bool | None = False
    web_search_enabled: bool | None = False
    wake_window: str | None = None


class PromptPreviewRequest(CamelModel):
    interval_code: str | None = None
    symbols: str | None = None
    spec: TraderSpec | None = None
    wake_window: str | None = None


class ResetRequest(CamelModel):
    carry_notes: bool | None = True


class PlanStaleRequest(CamelModel):
    stale: bool | None = None


class NoteRequest(CamelModel):
    note: str | None = None
    rounds: int | None = None


class ExperiencePinRequest(CamelModel):
    pinned: bool | None = None


class ExperienceRetireRequest(CamelModel):
    reason: str | None = None


def infer_close_manner(position: Mapping[str, Any]) -> str:
    """Language-independent close manner code: takeProfit | stopLoss | manual | liquidated | UNKNOWN."""
    status = str(position.get("status", "")).upper()
    reason = str(
        position.get("closedBy")
        or position.get("closed_by")
        or position.get("closeReason")
        or position.get("close_reason")
        or ""
    ).upper()
    if status == "LIQUIDATED" or "LIQUIDAT" in reason:
        return "liquidated"
    if "STOP_LOSS" in reason or reason == "SL":
        return "stopLoss"
    if "TAKE_PROFIT" in reason or reason == "TP":
        return "takeProfit"
    if status == "CLOSED":
        return "manual"
    return "UNKNOWN"
