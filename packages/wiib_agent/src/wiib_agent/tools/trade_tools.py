"""All 9 serial AI Trader trade/account tools + TradeGuard, TraderSpec, SeenAccount, and AccountGate."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_DOWN, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from wiib_agent.llm.prompts import PromptCatalog, get_prompt_catalog
from wiib_agent.llm.types import CURRENT_TOOL_CALL_ID, ToolDef
from wiib_common.enums import AgentLang
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.market.symbols import (
    ALL_CRYPTO_SET,
    FuturesFeeRates,
    TradeFilter,
    TradeFilterDefaults,
    to_decimal,
)
from wiib_common.schemas import (
    FuturesBracketDTO,
    FuturesCloseRequest,
    FuturesOpenRequest,
    FuturesOrderProtectionRequest,
    FuturesOrderResponse,
    FuturesPositionDTO,
    FuturesStopLossRequest,
    FuturesTakeProfitRequest,
    SlTpItem,
)

logger = logging.getLogger(__name__)

SGT_ZONE = ZoneInfo("Asia/Singapore")
SGT_FMT = "%Y-%m-%d %H:%M"
SGT_SHORT_FMT = "%m-%d %H:%M"

# All 9 trade/account tools are marked serial so a batch containing any of them runs sequentially.
SERIAL_TOOLS: frozenset[str] = frozenset(
    {
        "get_account",
        "open_position",
        "close_position",
        "reverse_position",
        "set_stop_loss",
        "set_take_profit",
        "write_plan",
        "cancel_order",
        "set_watch",
    }
)

PLAY_TYPES: frozenset[str] = frozenset(
    {"BREAKOUT", "PULLBACK", "REVERSAL", "TREND_FOLLOW", "RANGE", "NEWS", "FUNDING", "OTHER"}
)

WATCH_KINDS: frozenset[str] = frozenset({"TOUCH_ABOVE", "TOUCH_BELOW", "CLOSE_ABOVE", "CLOSE_BELOW", "AT_TIME"})
WATCH_PERIODS: tuple[str, ...] = ("5m", "15m", "1h", "4h", "1d")
ACTION_MOVE_STOP = "MOVE_STOP"
ACTION_CLOSE = "CLOSE"
ACTION_CANCEL_ORDER = "CANCEL_ORDER"


def format_sgt(epoch_ms: int) -> str:
    return datetime.fromtimestamp(epoch_ms / 1000.0, tz=SGT_ZONE).strftime(SGT_FMT)


def format_sgt_short(epoch_ms: int) -> str:
    return datetime.fromtimestamp(epoch_ms / 1000.0, tz=SGT_ZONE).strftime(SGT_SHORT_FMT)


def parse_sgt(text: str) -> int:
    dt = datetime.strptime(text.strip(), SGT_FMT).replace(tzinfo=SGT_ZONE)
    return int(dt.timestamp() * 1000)


def _plain(v: Decimal) -> str:
    s = format(v.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def _dec(val: Any) -> Decimal | None:
    if val is None:
        return None
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


# ==================== Value Objects & TraderSpec ====================


class TradeActions:
    OK = "ok"
    ERROR = "error"
    UNKNOWN = "unknown"
    PARTIAL = "partial"
    REJECTED = "rejected"
    NOT_ATTEMPTED = "not_attempted"
    LIQUIDATED = "liquidated"
    UNAVAILABLE = "unavailable"

    PREFIXED = (REJECTED, ERROR, UNKNOWN, PARTIAL)

    @staticmethod
    def reply_prefix(status: str) -> str:
        return f"{status.upper()}: "

    @classmethod
    def reply_status(cls, reply: str) -> str:
        for st in cls.PREFIXED:
            if reply.startswith(f"{st.upper()}:"):
                return st
        return cls.OK


@dataclass(frozen=True, slots=True)
class TraderSpec:
    """Hard owner-configured risk guardrails enforced by TradeGuard (alias: TraderRiskConfig)."""

    LEVERAGE_HARD_MAX = 125
    MARGIN_PCT_HARD_MIN = Decimal("0.1")
    MARGIN_PCT_HARD_MAX = Decimal("50")
    DEF_LEV_MIN = 3
    DEF_LEV_MAX = 20
    DEF_MARGIN_MAX = Decimal("20")

    leverage_min: int = 3
    leverage_max: int = 20
    margin_pct_max: Decimal = Decimal("20")
    allow_multi_position: bool = True
    allow_hedge: bool = False


TraderRiskConfig = TraderSpec


@dataclass(frozen=True, slots=True)
class EntryRung:
    quantity: Decimal
    limit_price: Decimal | None = None

    def price(self, mark: Decimal) -> Decimal:
        return mark if self.limit_price is None else self.limit_price

    @property
    def order_type(self) -> str:
        return "MARKET" if self.limit_price is None else "LIMIT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantity": float(self.quantity),
            "limitPrice": float(self.limit_price) if self.limit_price is not None else None,
        }


@dataclass(frozen=True, slots=True)
class TargetRung:
    price: Decimal
    percent: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {"price": float(self.price), "percent": float(self.percent)}

    @staticmethod
    def share(percent: Decimal, position_qty: Decimal, symbol: str) -> Decimal:
        hundred = Decimal("100")
        if percent == hundred:
            return position_qty
        qty = (position_qty * percent / hundred).quantize(Decimal("0.00000001"), rounding=ROUND_FLOOR)
        flt = TradeFilterDefaults.futures(symbol)
        if flt is None or flt.step_size <= 0:
            return qty
        units = (qty / flt.step_size).to_integral_value(rounding=ROUND_DOWN)
        return units * flt.step_size

    @classmethod
    def quantities(cls, rungs: Sequence[TargetRung], position_qty: Decimal, symbol: str) -> list[Decimal]:
        hundred = Decimal("100")
        covered = sum((r.percent for r in rungs), Decimal("0"))
        out: list[Decimal] = []
        used = Decimal("0")
        for idx, rung in enumerate(rungs):
            if idx == len(rungs) - 1 and covered == hundred:
                qty = position_qty - used
            else:
                qty = cls.share(rung.percent, position_qty, symbol)
            used += qty
            out.append(qty)
        return out

    @staticmethod
    def text(rungs: Sequence[TargetRung]) -> str:
        return " / ".join(f"{_plain(r.price)}({_plain(r.percent)}%)" for r in rungs)


@dataclass(frozen=True, slots=True)
class WatchAction:
    type: str
    position_id: int | None = None
    stop_loss_price: Decimal | None = None
    close_percent: Decimal | None = None
    order_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type}
        if self.position_id is not None:
            out["positionId"] = self.position_id
        if self.stop_loss_price is not None:
            out["stopLossPrice"] = float(self.stop_loss_price)
        if self.close_percent is not None:
            out["closePercent"] = float(self.close_percent)
        if self.order_id is not None:
            out["orderId"] = self.order_id
        return out


@dataclass(frozen=True, slots=True)
class WatchSpec:
    kind: str
    note: str
    level: Decimal | None = None
    period: str | None = None
    at: str | None = None
    action: WatchAction | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "note": self.note}
        if self.level is not None:
            out["level"] = float(self.level)
        if self.period is not None:
            out["period"] = self.period
        if self.at is not None:
            out["at"] = self.at
        if self.action is not None:
            out["action"] = self.action.to_dict()
        return out


@dataclass(frozen=True, slots=True)
class ArmedWatchRecord:
    """Minimal view of an armed row in `ai_trader_watch` needed by TradeTools/SeenAccount."""

    symbol: str
    for_symbol: str
    kind: str
    level: Decimal | None = None
    period: str | None = None
    at_time: int | None = None
    note: str = ""
    action_json: str | None = None


@dataclass(frozen=True, slots=True)
class PosSnap:
    """Unified account occupancy snapshot for open positions (filled=True) and pending opens (filled=False)."""

    symbol: str
    side: str
    leverage: int | None
    filled: bool
    pending_margin: Decimal = Decimal("0")


@dataclass(frozen=True, slots=True)
class OpenReq:
    symbol: str | None
    side: str | None
    entries: list[EntryRung]
    leverage: int | None
    stop_loss_price: Decimal | None
    take_profits: list[TargetRung]
    play_type: str | None
    signals_used: str | None
    invalidation_condition: str | None

    def quantity(self) -> Decimal:
        return sum((e.quantity for e in self.entries), Decimal("0"))

    def notional(self, mark: Decimal) -> Decimal:
        return sum((e.quantity * e.price(mark) for e in self.entries), Decimal("0"))

    def entry_price(self, mark: Decimal) -> Decimal:
        return (self.notional(mark) / self.quantity()).quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)

    def order_type(self) -> str:
        return "LADDER" if len(self.entries) > 1 else self.entries[0].order_type


# ==================== TradeGuard ====================


class TradeGuard:
    """Hard deterministic guardrail rejecting invalid AI trade/watch parameters before hitting sim."""

    PLAY_TYPES = PLAY_TYPES
    MAX_LIMIT_DEVIATION = Decimal("0.05")
    WATCH_PERIODS = WATCH_PERIODS
    MAX_TARGET_RUNGS = 3
    MAX_ENTRY_RUNGS = 5
    SIM_SPLIT_LIMIT = 4

    @staticmethod
    def extreme_price(prices: Sequence[Decimal | None], is_long: bool) -> Decimal | None:
        valid = [p for p in prices if p is not None]
        if not valid:
            return None
        return max(valid) if is_long else min(valid)

    @staticmethod
    def validate_bracket(
        notional: Decimal,
        leverage: int,
        brackets: Sequence[FuturesBracketDTO] | None,
        prompts: PromptCatalog,
        lang: AgentLang,
    ) -> str | None:
        if not brackets:
            return None
        for b in brackets:
            if b.notional_floor <= notional < b.notional_cap and leverage <= b.max_leverage:
                return None
        caps = [b.notional_cap for b in brackets if leverage <= b.max_leverage]
        cap = max(caps) if caps else Decimal("0")
        return prompts.get(
            lang,
            "trader.guard.bracketExceeded",
            {"leverage": leverage, "notional": _plain(notional), "cap": _plain(cap)},
        )

    @classmethod
    def validate_targets(
        cls,
        rungs: Sequence[TargetRung],
        prompts: PromptCatalog,
        lang: AgentLang,
    ) -> str | None:
        shaped = len(rungs) <= cls.MAX_TARGET_RUNGS and all(
            r.price is not None and r.price > 0 and r.percent is not None and r.percent > 0 for r in rungs
        )
        total_pct = sum((r.percent for r in rungs), Decimal("0")) if shaped else Decimal("0")
        if not shaped or total_pct > Decimal("100"):
            return prompts.get(lang, "trader.guard.targetRungsInvalid", {"max": cls.MAX_TARGET_RUNGS})
        return None

    @staticmethod
    def target_quantities(
        rungs: Sequence[TargetRung],
        position_qty: Decimal,
        symbol: str,
        prompts: PromptCatalog,
        lang: AgentLang,
    ) -> str | None:
        quantities = TargetRung.quantities(rungs, position_qty, symbol)
        for idx, q in enumerate(quantities):
            if q <= 0:
                return prompts.get(
                    lang,
                    "trader.guard.targetRungTooSmall",
                    {"n": idx + 1, "symbol": symbol, "quantity": _plain(position_qty)},
                )
        return None

    @classmethod
    def validate_open(
        cls,
        req: OpenReq,
        equity: Decimal,
        mark_price: Decimal,
        symbol_whitelist: set[str] | frozenset[str],
        cfg: TraderSpec,
        existing: Sequence[PosSnap] | None,
        prompts: PromptCatalog | None = None,
        lang: AgentLang = AgentLang.EN,
    ) -> str | None:
        cat = prompts or get_prompt_catalog()
        if not req.symbol or req.symbol not in symbol_whitelist:
            return cat.get(lang, "trader.guard.symbolNotWhitelisted", {"whitelist": sorted(symbol_whitelist)})

        flt: TradeFilter | None = TradeFilterDefaults.futures(req.symbol)
        is_long = req.side == "LONG"
        if not is_long and req.side != "SHORT":
            return cat.get(lang, "trader.guard.sideInvalid")

        if (
            not req.entries
            or len(req.entries) > cls.MAX_ENTRY_RUNGS
            or sum(1 for e in req.entries if e.limit_price is None) > 1
        ):
            return cat.get(lang, "trader.guard.entryRungsInvalid", {"max": cls.MAX_ENTRY_RUNGS})

        if any(e.quantity is None or e.quantity <= 0 for e in req.entries):
            return cat.get(lang, "trader.guard.quantityPositive")

        if req.leverage is None or req.leverage < cfg.leverage_min or req.leverage > cfg.leverage_max:
            return cat.get(
                lang,
                "trader.guard.leverageRange",
                {"min": cfg.leverage_min, "max": cfg.leverage_max, "given": str(req.leverage)},
            )

        if not req.play_type or req.play_type not in cls.PLAY_TYPES:
            return cat.get(lang, "trader.guard.playTypeInvalid", {"types": sorted(cls.PLAY_TYPES)})

        if not req.invalidation_condition or not req.invalidation_condition.strip():
            return cat.get(lang, "trader.guard.invalidationRequired")

        for entry in req.entries:
            if entry.limit_price is not None:
                deviation = abs(entry.limit_price - mark_price) / mark_price
                if deviation > cls.MAX_LIMIT_DEVIATION:
                    pct = (deviation * Decimal("100")).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                    return cat.get(lang, "trader.guard.limitTooFar", {"pct": str(pct), "mark": _plain(mark_price)})
                marketable = entry.limit_price >= mark_price if is_long else entry.limit_price <= mark_price
                if marketable:
                    rule_key = "trader.guard.limitMarketableLong" if is_long else "trader.guard.limitMarketableShort"
                    return cat.get(
                        lang,
                        "trader.guard.limitMarketable",
                        {
                            "rule": cat.get(lang, rule_key),
                            "limit": _plain(entry.limit_price),
                            "mark": _plain(mark_price),
                        },
                    )

        snaps = list(existing or ())
        is_add_on = any(p.filled and p.symbol == req.symbol and p.side == req.side for p in snaps)

        # Symbol-level leverage consistency
        sym_lev = next((p.leverage for p in snaps if p.symbol == req.symbol and p.leverage is not None), None)
        if sym_lev is not None and sym_lev != req.leverage:
            return cat.get(lang, "trader.guard.symbolLeverageMismatch", {"symbol": req.symbol, "lev": sym_lev})

        if not cfg.allow_multi_position and not is_add_on and any(
            p.symbol != req.symbol or p.side != req.side for p in snaps
        ):
            occupied = "、".join(f"{p.symbol} {p.side}" for p in snaps)
            return cat.get(lang, "trader.guard.singlePositionOnly", {"occupied": occupied})

        if not cfg.allow_hedge and any(p.symbol == req.symbol and p.side != req.side for p in snaps):
            return cat.get(lang, "trader.guard.hedgeNotAllowed", {"symbol": req.symbol})

        entry_ref = req.entry_price(mark_price)
        if not is_add_on:
            pending_margin = sum(
                (p.pending_margin for p in snaps if not p.filled and p.symbol == req.symbol and p.side == req.side),
                Decimal("0"),
            )
            margin = (req.notional(mark_price) / Decimal(req.leverage)).quantize(
                Decimal("0.00000001"), rounding=ROUND_HALF_UP
            ) + pending_margin
            pct = (margin * Decimal("100") / equity).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
            if pct > cfg.margin_pct_max:
                room = max(
                    Decimal("0"),
                    (equity * cfg.margin_pct_max / Decimal("100")).quantize(
                        Decimal("0.00000001"), rounding=ROUND_HALF_UP
                    )
                    - pending_margin,
                )
                return cat.get(
                    lang,
                    "trader.guard.marginOverMax",
                    {
                        "margin": str(margin.quantize(Decimal("1"), rounding=ROUND_HALF_UP)),
                        "pct": _plain(pct),
                        "max": _plain(cfg.margin_pct_max),
                        "lev": req.leverage,
                        "qtyMax": cls._qty_at_cap(room, req.leverage, entry_ref, flt),
                    },
                )

        for entry in req.entries:
            price = entry.price(mark_price)
            if flt is not None:
                if entry.quantity < flt.min_qty or (entry.quantity % flt.step_size) != 0:
                    return cat.get(
                        lang,
                        "trader.guard.qtyStep",
                        {
                            "symbol": req.symbol,
                            "step": _plain(flt.step_size),
                            "min": _plain(flt.min_qty),
                            "given": _plain(entry.quantity),
                        },
                    )
                notional = entry.quantity * price
                if notional < flt.min_notional:
                    return cat.get(
                        lang,
                        "trader.guard.minNotional",
                        {
                            "symbol": req.symbol,
                            "notional": _plain(notional.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
                            "min": _plain(flt.min_notional),
                        },
                    )

        if req.stop_loss_price is None:
            return cat.get(lang, "trader.guard.stopLossRequired")

        if req.stop_loss_price <= 0:
            example_factor = Decimal("0.98") if is_long else Decimal("1.02")
            example = _plain((entry_ref * example_factor).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            hint_key = "trader.guard.stopLossHintLong" if is_long else "trader.guard.stopLossHintShort"
            return cat.get(
                lang,
                "trader.guard.stopLossPositive",
                {
                    "given": _plain(req.stop_loss_price),
                    "entry": _plain(entry_ref),
                    "hint": cat.get(lang, hint_key, {"example": example}),
                },
            )

        targets_err = cls.validate_targets(req.take_profits, cat, lang)
        if targets_err is not None:
            return targets_err

        for entry in req.entries:
            price = entry.price(mark_price)
            if (req.stop_loss_price >= price) if is_long else (req.stop_loss_price <= price):
                rule_key = "trader.guard.stopLossRuleLong" if is_long else "trader.guard.stopLossRuleShort"
                return cat.get(
                    lang,
                    "trader.guard.stopLossDirection",
                    {"rule": cat.get(lang, rule_key), "entry": _plain(price)},
                )
            for rung in req.take_profits:
                if (rung.price <= price) if is_long else (rung.price >= price):
                    rule_key = "trader.guard.takeProfitRuleLong" if is_long else "trader.guard.takeProfitRuleShort"
                    return cat.get(lang, "trader.guard.takeProfitDirection", {"rule": cat.get(lang, rule_key)})
            qty_err = cls.target_quantities(req.take_profits, entry.quantity, req.symbol, cat, lang)
            if qty_err is not None:
                return qty_err
        return None

    @classmethod
    def validate_watch(
        cls,
        specs: Sequence[WatchSpec],
        mark_price: Decimal | None,
        now_ms: int,
        prompts: PromptCatalog | None = None,
        lang: AgentLang = AgentLang.EN,
    ) -> str | None:
        cat = prompts or get_prompt_catalog()
        for spec in specs:
            if not spec.kind or spec.kind not in WATCH_KINDS:
                return cat.get(lang, "trader.guard.watchKindInvalid", {"kinds": sorted(WATCH_KINDS)})

        counts = {"up": 0, "down": 0, "time": 0}
        for spec in specs:
            if spec.kind in ("TOUCH_ABOVE", "CLOSE_ABOVE"):
                counts["up"] += 1
            elif spec.kind in ("TOUCH_BELOW", "CLOSE_BELOW"):
                counts["down"] += 1
            else:
                counts["time"] += 1
        for side in ("up", "down", "time"):
            if counts[side] > 1:
                return cat.get(
                    lang,
                    "trader.guard.watchOnePerSide",
                    {"side": cat.get(lang, f"trader.guard.watchSide.{side}"), "given": counts[side]},
                )

        for spec in specs:
            if spec.kind == "AT_TIME":
                at_ms = cls.parse_watch_time(spec.at)
                if at_ms is None:
                    return cat.get(
                        lang,
                        "trader.guard.watchTimeInvalid",
                        {"given": str(spec.at), "now": format_sgt(now_ms)},
                    )
                if at_ms <= now_ms:
                    return cat.get(
                        lang,
                        "trader.guard.watchTimePast",
                        {"given": str(spec.at), "now": format_sgt(now_ms)},
                    )
                continue
            if spec.level is None or spec.level <= 0:
                return cat.get(lang, "trader.guard.watchLevelRequired", {"kind": spec.kind})
            if spec.kind.startswith("CLOSE_") and (not spec.period or spec.period not in WATCH_PERIODS):
                return cat.get(lang, "trader.guard.watchPeriodInvalid", {"periods": list(WATCH_PERIODS)})
            if spec.kind.startswith("TOUCH_") and mark_price is not None:
                already_met = (
                    (spec.kind == "TOUCH_ABOVE" and spec.level <= mark_price)
                    or (spec.kind == "TOUCH_BELOW" and spec.level >= mark_price)
                )
                if already_met:
                    return cat.get(
                        lang,
                        "trader.guard.watchAlreadyMet",
                        {"kind": spec.kind, "level": _plain(spec.level), "mark": _plain(mark_price)},
                    )

        for spec in specs:
            if not spec.note or not spec.note.strip():
                return cat.get(lang, "trader.guard.watchNoteRequired", {"kind": spec.kind})

        for spec in specs:
            act = spec.action
            if act is None:
                continue
            if act.type == ACTION_MOVE_STOP:
                shaped = act.position_id is not None and act.stop_loss_price is not None and act.stop_loss_price > 0
            elif act.type == ACTION_CLOSE:
                shaped = (
                    act.position_id is not None
                    and act.close_percent is not None
                    and Decimal("0") < act.close_percent <= Decimal("100")
                )
            elif act.type == ACTION_CANCEL_ORDER:
                shaped = act.order_id is not None
            else:
                shaped = False
            if not shaped:
                return cat.get(lang, "trader.guard.watchActionInvalid")
        return None

    @staticmethod
    def parse_watch_time(text: str | None) -> int | None:
        if not text:
            return None
        try:
            return parse_sgt(text)
        except ValueError:
            return None

    @staticmethod
    def _qty_at_cap(margin_room: Decimal, leverage: int, entry_ref: Decimal, flt: TradeFilter | None) -> str:
        qty = (margin_room * Decimal(leverage) / entry_ref).quantize(Decimal("0.000001"), rounding=ROUND_FLOOR)
        if flt is not None and flt.step_size > 0:
            units = (qty / flt.step_size).to_integral_value(rounding=ROUND_DOWN)
            qty = units * flt.step_size
        return _plain(qty)


# ==================== AccountGate & SeenAccount ====================


@dataclass(frozen=True, slots=True)
class AccountChange:
    no: int
    by: Any
    symbol: str
    text: str


class AccountGate:
    """Per-trader async mutex serializing write tools across concurrent whole-book & single-symbol rounds."""

    KEEP = 50

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._recent: deque[AccountChange] = deque(maxlen=self.KEEP)
        self._last_no = 0

    async def exclusive(self, fn: Callable[[], Awaitable[Any]]) -> Any:
        async with self._lock:
            return await fn()

    def record(self, by: Any, symbol: str, text: str) -> None:
        self._last_no += 1
        self._recent.append(AccountChange(no=self._last_no, by=by, symbol=symbol, text=text))

    @property
    def last_no(self) -> int:
        return self._last_no

    def changes(self, not_by: Any) -> list[AccountChange]:
        return [c for c in self._recent if c.by is not not_by]


class AccountGates:
    """Registry holding one shared `AccountGate` per `trader_id`."""

    def __init__(self) -> None:
        self._gates: dict[int, AccountGate] = {}

    def of(self, trader_id: int) -> AccountGate:
        gate = self._gates.get(trader_id)
        if gate is None:
            gate = AccountGate()
            self._gates[trader_id] = gate
        return gate

    def forget(self, trader_id: int) -> None:
        self._gates.pop(trader_id, None)


@dataclass(frozen=True, slots=True)
class CoinView:
    positions: str
    orders: str
    watches: str

    def text(self) -> str:
        return f'{{"positions":{self.positions},"pendingOrders":{self.orders},"watches":{self.watches}}}'


class SeenAccount:
    """Optimistic concurrency snapshot of positions, pending orders, and watches seen by a wake round."""

    def __init__(self) -> None:
        self._positions: dict[str, str] = {}
        self._orders: dict[str, str] = {}
        self._watches: dict[str, str] = {}
        self._held: list[FuturesPositionDTO] = []
        self._looked: bool = False
        self._action_no: int = 0
        self._action_no_of: dict[str, int] = {}

    @property
    def looked(self) -> bool:
        return self._looked

    def look(
        self,
        all_positions: Sequence[FuturesPositionDTO],
        all_orders: Sequence[FuturesOrderResponse],
        last_action_no: int,
    ) -> None:
        self._positions.clear()
        self._orders.clear()
        for p in all_positions:
            if p.symbol not in self._positions:
                self._positions[p.symbol] = self._positions_of(p.symbol, all_positions)
        for o in all_orders:
            if o.symbol not in self._orders:
                self._orders[o.symbol] = self._orders_of(o.symbol, all_orders)
        self._held = list(all_positions)
        self._looked = True
        self._action_no = last_action_no
        self._action_no_of.clear()

    def look_watches(self, armed: Sequence[ArmedWatchRecord]) -> None:
        self._watches.clear()
        for w in armed:
            if w.for_symbol not in self._watches:
                self._watches[w.for_symbol] = self._watches_of(w.for_symbol, armed)

    def look_coin(
        self,
        symbol: str,
        all_positions: Sequence[FuturesPositionDTO],
        all_orders: Sequence[FuturesOrderResponse],
        armed: Sequence[ArmedWatchRecord],
        last_action_no: int,
    ) -> None:
        self._positions[symbol] = self._positions_of(symbol, all_positions)
        self._orders[symbol] = self._orders_of(symbol, all_orders)
        self._watches[symbol] = self._watches_of(symbol, armed)
        self._held = [p for p in self._held if p.symbol != symbol] + [p for p in all_positions if p.symbol == symbol]
        self._looked = True
        self._action_no_of[symbol] = last_action_no

    def look_holdings(self, all_positions: Sequence[FuturesPositionDTO]) -> None:
        self._held = list(all_positions)

    def action_no(self, symbol: str) -> int:
        return self._action_no_of.get(symbol, self._action_no)

    def seen(self, symbol: str) -> CoinView:
        return CoinView(
            positions=self._positions.get(symbol, "[]"),
            orders=self._orders.get(symbol, "[]"),
            watches=self._watches.get(symbol, "[]"),
        )

    def seen_others(self, except_symbol: str) -> str:
        return self.holdings_of(self._held, except_symbol)

    @classmethod
    def now(
        cls,
        symbol: str,
        all_positions: Sequence[FuturesPositionDTO],
        all_orders: Sequence[FuturesOrderResponse],
        armed: Sequence[ArmedWatchRecord],
    ) -> CoinView:
        return CoinView(
            positions=cls._positions_of(symbol, all_positions),
            orders=cls._orders_of(symbol, all_orders),
            watches=cls._watches_of(symbol, armed),
        )

    @staticmethod
    def holdings_of(all_positions: Sequence[FuturesPositionDTO], except_symbol: str) -> str:
        rows = [
            {
                "symbol": p.symbol,
                "positionId": p.id,
                "side": p.side,
                "quantity": float(p.quantity),
            }
            for p in sorted(all_positions, key=lambda x: x.id)
            if p.symbol != except_symbol
        ]
        return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _positions_of(symbol: str, all_positions: Sequence[FuturesPositionDTO]) -> str:
        rows: list[dict[str, Any]] = []
        for p in all_positions:
            if p.symbol != symbol:
                continue
            row: dict[str, Any] = {
                "positionId": p.id,
                "side": p.side,
                "quantity": float(p.quantity),
                "entryPrice": float(p.entry_price),
            }
            if p.stop_losses is not None:
                row["stopLosses"] = [float(sl.price) for sl in p.stop_losses]
            if p.take_profits is not None:
                row["takeProfits"] = [
                    {"price": float(tp.price), "quantity": float(tp.quantity) if tp.quantity is not None else None}
                    for tp in p.take_profits
                ]
            rows.append(row)
        return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _orders_of(symbol: str, all_orders: Sequence[FuturesOrderResponse]) -> str:
        rows: list[dict[str, Any]] = []
        for o in all_orders:
            if o.symbol != symbol:
                continue
            rows.append(
                {
                    "orderId": o.order_id,
                    "orderSide": o.order_side,
                    "limitPrice": float(o.limit_price) if o.limit_price is not None else None,
                    "quantity": float(o.quantity),
                    "stopLosses": [sl.to_camel_dict() for sl in o.stop_losses] if o.stop_losses is not None else None,
                    "takeProfits": [tp.to_camel_dict() for tp in o.take_profits] if o.take_profits is not None else None,
                }
            )
        return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _watches_of(for_symbol: str, armed: Sequence[ArmedWatchRecord]) -> str:
        rows: list[dict[str, Any]] = []
        for w in armed:
            if w.for_symbol != for_symbol:
                continue
            row: dict[str, Any] = {
                "symbol": w.symbol,
                "kind": w.kind,
                "level": float(w.level) if w.level is not None else None,
                "period": w.period,
                "atTime": w.at_time,
                "note": w.note,
            }
            if w.action_json:
                row["action"] = json.loads(w.action_json)
            rows.append(row)
        return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))


# ==================== StopOrders & OpenFacts Helpers ====================


class StopOrders:
    """Stop-loss calculation and tightening rules shared by set_stop_loss and PresetExecutor."""

    @staticmethod
    def effective(pos: FuturesPositionDTO) -> list[SlTpItem]:
        if not pos.stop_losses:
            return []
        is_long = pos.side == "LONG"
        ordered = sorted(pos.stop_losses, key=lambda sl: sl.price, reverse=is_long)
        left = pos.quantity
        out: list[SlTpItem] = []
        for sl in ordered:
            sl_qty = sl.quantity if sl.quantity is not None else pos.quantity
            qty = min(sl_qty, left)
            if qty > 0:
                out.append(SlTpItem(id=sl.id, price=sl.price, quantity=qty))
                left -= qty
        return out

    @classmethod
    def loss_at_stops(cls, pos: FuturesPositionDTO) -> Decimal:
        is_long = pos.side == "LONG"
        total = Decimal("0")
        for sl in cls.effective(pos):
            diff = (pos.entry_price - sl.price) if is_long else (sl.price - pos.entry_price)
            total += diff * (sl.quantity or Decimal("0"))
        return total

    @classmethod
    def order_loss_at_stops(cls, order: FuturesOrderResponse) -> Decimal:
        if not order.order_side or not order.order_side.startswith("OPEN_") or order.limit_price is None:
            return Decimal("0")
        pseudo = FuturesPositionDTO(
            id=0,
            user_id=0,
            symbol=order.symbol,
            side=order.order_side[len("OPEN_") :],
            leverage=order.leverage,
            quantity=order.quantity,
            entry_price=order.limit_price,
            margin=Decimal("0"),
            stop_losses=order.stop_losses,
            status="OPEN",
        )
        return cls.loss_at_stops(pseudo)

    @staticmethod
    def tightest(pos: FuturesPositionDTO) -> Decimal | None:
        if not pos.stop_losses:
            return None
        return TradeGuard.extreme_price([sl.price for sl in pos.stop_losses], pos.side == "LONG")

    @staticmethod
    def pct_of_equity(amount: Decimal, equity: Decimal) -> Decimal:
        if equity <= 0:
            return Decimal("0")
        return (amount * Decimal("100") / equity).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


class OpenFacts:
    """Computes round-trip fee, stop distance %, equity risk %, and reward/risk for open_position receipts."""

    @staticmethod
    def compute(req: OpenReq, mark: Decimal, equity: Decimal) -> dict[str, Any]:
        entry_ref = req.entry_price(mark)
        notional = req.notional(mark)
        fee = Decimal("0")
        for e in req.entries:
            open_rate = FuturesFeeRates.TAKER if e.limit_price is None else FuturesFeeRates.MAKER
            fee += e.quantity * e.price(mark) * (open_rate + FuturesFeeRates.TAKER)
        stop_dist = abs(entry_ref - (req.stop_loss_price or entry_ref))
        loss_at_stop = stop_dist * req.quantity() + fee
        out: dict[str, Any] = {
            "quantity": float(req.quantity()),
            "entryRef": float(entry_ref),
            "notional": float(notional.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
            "feeRoundTrip": float(fee.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
            "stopDistancePct": float(StopOrders.pct_of_equity(stop_dist, entry_ref)),
            "lossAtStop": float(loss_at_stop.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
            "riskPctOfEquity": float(StopOrders.pct_of_equity(loss_at_stop, equity)),
        }
        if req.take_profits and loss_at_stop > 0:
            gain = -fee
            for e in req.entries:
                qtys = TargetRung.quantities(req.take_profits, e.quantity, req.symbol or "")
                for idx, qty in enumerate(qtys):
                    gain += abs(req.take_profits[idx].price - e.price(mark)) * qty
            out["gainAtTargets"] = float(gain.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            out["rewardRiskAfterFees"] = float((gain / loss_at_stop).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            out["targetsCoverPct"] = float(sum((t.percent for t in req.take_profits), Decimal("0")))
        return out


# ==================== Injectable Service Protocols ====================


class SimTradeServiceProtocol(Protocol):
    async def get_balance_detail(self, sim_user_id: int) -> Mapping[str, Any]: ...
    async def get_equity(self, sim_user_id: int) -> Decimal: ...
    async def get_all_positions(self, sim_user_id: int) -> list[FuturesPositionDTO]: ...
    async def get_pending_orders(self, sim_user_id: int, symbol: str | None = None) -> list[FuturesOrderResponse]: ...
    async def get_brackets(self, symbols: Sequence[str]) -> dict[str, list[FuturesBracketDTO]]: ...
    async def open_position(self, sim_user_id: int, req: FuturesOpenRequest) -> FuturesOrderResponse: ...
    async def close_position(self, sim_user_id: int, req: FuturesCloseRequest) -> FuturesOrderResponse: ...
    async def set_stop_loss(self, sim_user_id: int, req: FuturesStopLossRequest) -> None: ...
    async def set_take_profit(self, sim_user_id: int, req: FuturesTakeProfitRequest) -> None: ...
    async def set_order_protection(
        self, sim_user_id: int, order_id: int, req: FuturesOrderProtectionRequest
    ) -> None: ...
    async def cancel_order(self, sim_user_id: int, order_id: int) -> FuturesOrderResponse: ...


class TraderPlanStoreProtocol(Protocol):
    async def get_live_order_group(self, trader_id: int, round_no: int, symbol: str, side: str) -> str | None: ...
    async def has_live_plan(self, trader_id: int, round_no: int, symbol: str, side: str) -> bool: ...
    async def save_plan(
        self,
        *,
        trader_id: int,
        round_no: int,
        symbol: str,
        side: str,
        play_type: str,
        signals_used: str,
        invalidation_condition: str,
        entry_price: Decimal,
        stop_loss_price: Decimal | None,
        take_profits: Sequence[TargetRung],
        opened_wake_time: int,
        position_id: int | None,
        order_group: str | None,
        covers_plan: bool,
        lang: AgentLang,
        entry_ctx_json: str | None = None,
        entries_json: str | None = None,
    ) -> None: ...
    async def revise_plan(
        self,
        *,
        trader_id: int,
        round_no: int,
        symbol: str,
        side: str,
        revision_type: str,
        change: str,
        reason: str,
    ) -> None: ...
    async def cancel_entries(
        self,
        *,
        trader_id: int,
        round_no: int,
        cancelled_orders: Sequence[FuturesOrderResponse],
        reason: str,
        at_ms: int,
        lang: AgentLang,
    ) -> None: ...


class TraderWatchStoreProtocol(Protocol):
    async def armed(self, trader_id: int, round_no: int) -> list[ArmedWatchRecord]: ...
    async def replace(
        self,
        *,
        trader_id: int,
        round_no: int,
        for_symbol: str,
        symbol: str,
        specs: Sequence[WatchSpec],
        action_jsons: Sequence[str | None],
        wake_time: int,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class WakeCtx:
    trader_id: int
    round_no: int
    interval: str
    wake_time: int
    deadline_ms: int
    risk: TraderSpec
    lang: AgentLang = AgentLang.EN
    only_symbol: str | None = None


@dataclass(slots=True)
class _AccountSnap:
    positions: list[FuturesPositionDTO]
    pending: list[FuturesOrderResponse]

    def snaps(self) -> list[PosSnap]:
        out = [PosSnap(p.symbol, p.side, p.leverage, True, Decimal("0")) for p in self.positions]
        for o in self.pending:
            if not o.order_side or not o.order_side.startswith("OPEN_") or o.limit_price is None:
                continue
            margin = (o.quantity * o.limit_price / Decimal(o.leverage)).quantize(
                Decimal("0.00000001"), rounding=ROUND_HALF_UP
            )
            out.append(PosSnap(o.symbol, o.order_side[len("OPEN_") :], o.leverage, False, margin))
        return out

    def position(self, position_id: int) -> FuturesPositionDTO | None:
        return next((p for p in self.positions if p.id == position_id), None)

    def same_side(self, symbol: str, side: str) -> FuturesPositionDTO | None:
        return next((p for p in self.positions if p.symbol == symbol and p.side == side), None)

    def pending_opens(self, symbol: str, side: str) -> list[FuturesOrderResponse]:
        target_side = f"OPEN_{side}"
        return [o for o in self.pending if o.symbol == symbol and o.order_side == target_side]


# ==================== TradeTools (9 Serial Tools) ====================


class TradeTools:
    """All 9 serial AI Trader trade/account tools bound to one wake round."""

    SERIAL_TOOLS = SERIAL_TOOLS

    def __init__(
        self,
        *,
        sim: SimTradeServiceProtocol,
        sim_user_id: int,
        symbol_whitelist: set[str] | frozenset[str],
        mark_price: Callable[[str], Awaitable[Decimal]],
        plan_store: TraderPlanStoreProtocol,
        watch_store: TraderWatchStoreProtocol,
        ctx: WakeCtx,
        gate: AccountGate,
        watch_symbols: set[str] | frozenset[str] = ALL_CRYPTO_SET,
        opening_allowed: Callable[[str], bool] | None = None,
        prompts: PromptCatalog | None = None,
        messages: MessageCatalog | None = None,
        entry_context_fn: Callable[[str, str, Decimal, Decimal, int, int], Awaitable[str | None]] | None = None,
    ) -> None:
        self.sim = sim
        self.sim_user_id = sim_user_id
        self.symbol_whitelist = frozenset(symbol_whitelist)
        self.watch_symbols = frozenset(watch_symbols)
        self.mark_price = mark_price
        self.plan_store = plan_store
        self.watch_store = watch_store
        self.ctx = ctx
        self.gate = gate
        self.opening_allowed = opening_allowed or (lambda _sym: True)
        self.prompts = prompts or get_prompt_catalog()
        self.messages = messages or get_message_catalog()
        self._entry_context_fn = entry_context_fn
        self.seen = SeenAccount()
        self._touched: list[str] = []
        self._actions: list[dict[str, Any]] = []

    @property
    def actions(self) -> list[dict[str, Any]]:
        return list(self._actions)

    def see_opening(
        self,
        positions: Sequence[FuturesPositionDTO],
        pending: Sequence[FuturesOrderResponse],
        armed: Sequence[ArmedWatchRecord],
        last_action_no: int,
    ) -> None:
        self.seen.look(positions, pending, last_action_no)
        self.seen.look_watches(armed)

    async def _account(self) -> _AccountSnap:
        positions = await self.sim.get_all_positions(self.sim_user_id)
        pending = await self.sim.get_pending_orders(self.sim_user_id, None)
        return _AccountSnap(positions=positions, pending=pending)

    def _round_expired(self) -> bool:
        return int(time.time() * 1000) > self.ctx.deadline_ms

    def _other_symbol(self, symbol: str | None) -> str | None:
        if self.ctx.only_symbol is None or self.ctx.only_symbol == symbol:
            return None
        return self.prompts.get(
            self.ctx.lang,
            "trader.reject.otherSymbol",
            {"symbol": self.ctx.only_symbol, "given": str(symbol)},
        )

    def _changed_by(self, symbol: str, others: bool) -> str:
        lines = [
            c.text
            for c in self.gate.changes(self)
            if (others != (c.symbol == symbol)) and c.no > self.seen.action_no(c.symbol)
        ]
        if not lines:
            return ""
        return self.prompts.get(self.ctx.lang, "trader.reject.changedBy", {"changes": "；".join(lines)})

    async def _changed_since(self, tool: str, symbol: str, opening: bool, acct: _AccountSnap) -> str | None:
        if not self.seen.looked:
            if symbol not in self._touched:
                self._touched.append(symbol)
            return None
        armed = await self.watch_store.armed(self.ctx.trader_id, self.ctx.round_no)
        before = self.seen.seen(symbol)
        now = SeenAccount.now(symbol, acct.positions, acct.pending, armed)
        others_before = self.seen.seen_others(symbol)
        others_now = SeenAccount.holdings_of(acct.positions, symbol)
        notices: list[str] = []
        if before != now:
            notices.append(
                self.prompts.get(
                    self.ctx.lang,
                    "trader.reject.changed",
                    {
                        "tool": tool,
                        "symbol": symbol,
                        "by": self._changed_by(symbol, False),
                        "before": before.text(),
                        "now": now.text(),
                    },
                )
            )
            self.seen.look_coin(symbol, acct.positions, acct.pending, armed, self.gate.last_no)
        if opening and others_before != others_now:
            notices.append(
                self.prompts.get(
                    self.ctx.lang,
                    "trader.reject.othersChanged",
                    {
                        "tool": tool,
                        "by": self._changed_by(symbol, True),
                        "before": others_before,
                        "now": others_now,
                    },
                )
            )
            self.seen.look_holdings(acct.positions)
        if not notices:
            if symbol not in self._touched:
                self._touched.append(symbol)
            return None
        return "\n".join(notices)

    async def _blocked(self, tool: str, symbol: str, acct: _AccountSnap) -> str | None:
        other = self._other_symbol(symbol)
        if other is not None:
            return other
        return await self._changed_since(tool, symbol, False, acct)

    async def _acting(self, tool: str, args: dict[str, Any], body: Callable[[], Awaitable[str]]) -> str:
        async def _guarded() -> str:
            self._touched.clear()
            reply = await body()
            if self._touched:
                try:
                    acct = await self._account()
                    armed = await self.watch_store.armed(self.ctx.trader_id, self.ctx.round_no)
                    last_no = self.gate.last_no
                    for sym in self._touched:
                        self.seen.look_coin(sym, acct.positions, acct.pending, armed, last_no)
                except Exception as exc:
                    logger.warning("[TradeTools] post-action account refresh failed: %s", exc)
                if not reply.startswith(TradeActions.reply_prefix(TradeActions.REJECTED)) and not reply.startswith(
                    TradeActions.reply_prefix(TradeActions.ERROR)
                ):
                    action_str = f"{tool} {json.dumps(args, ensure_ascii=False, separators=(',', ':'))}"
                    if len(action_str) > 200:
                        action_str = action_str[:200] + "…"
                    round_label = (
                        self.prompts.get(self.ctx.lang, "trader.reject.roundBook")
                        if self.ctx.only_symbol is None
                        else self.prompts.get(
                            self.ctx.lang, "trader.reject.roundSingle", {"symbol": self.ctx.only_symbol}
                        )
                    )
                    line = self.prompts.get(
                        self.ctx.lang,
                        "trader.reject.changedLine",
                        {
                            "round": round_label,
                            "time": format_sgt_short(int(time.time() * 1000)),
                            "action": action_str,
                        },
                    )
                    for sym in self._touched:
                        self.gate.record(self, sym, line)
            return reply

        return await self.gate.exclusive(_guarded)

    def _record(self, entry: dict[str, Any]) -> None:
        call_id = CURRENT_TOOL_CALL_ID.get()
        if call_id:
            entry["callId"] = call_id
        entry["at"] = int(time.time() * 1000)
        self._actions.append(entry)

    def _ok(self, tool: str, args: dict[str, Any] | None, payload: Any) -> str:
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        rec: dict[str, Any] = {"tool": tool, "status": TradeActions.OK}
        if args is not None:
            rec["args"] = args
        if len(text) > 1000 and tool != "open_position":
            rec["result"] = text[:1000] + "…"
        else:
            try:
                rec["result"] = json.loads(text)
            except Exception:
                rec["result"] = text
        self._record(rec)
        return text

    def _rejected(self, tool: str, args: dict[str, Any], reason: str) -> str:
        self._record({"tool": tool, "args": args, "rejected": reason})
        return TradeActions.reply_prefix(TradeActions.REJECTED) + reason

    def _fail(self, tool: str, args: dict[str, Any] | None, reason: str) -> str:
        rec: dict[str, Any] = {"tool": tool, "status": TradeActions.ERROR, "error": reason[:300]}
        if args is not None:
            rec["args"] = args
        self._record(rec)
        return TradeActions.reply_prefix(TradeActions.ERROR) + reason[:300]

    def _expired(self, tool: str, args: dict[str, Any]) -> str:
        return self._rejected(tool, args, self.prompts.get(self.ctx.lang, "trader.reject.expired"))

    # ==================== Tool Handlers ====================

    async def get_account(self, _args: dict[str, Any] | None = None) -> str:
        try:
            snap = await self.account_snapshot()
            return self._ok("get_account", None, snap)
        except Exception as exc:
            return self._fail("get_account", None, str(exc))

    async def account_snapshot(self) -> str:
        last_no = self.gate.last_no
        balance = await self.sim.get_balance_detail(self.sim_user_id)
        positions = await self.sim.get_all_positions(self.sim_user_id)
        pending = await self.sim.get_pending_orders(self.sim_user_id, None)
        armed = await self.watch_store.armed(self.ctx.trader_id, self.ctx.round_no)

        eq = _dec(balance.get("equity"))
        bal = _dec(balance.get("balance"))
        avail = _dec(balance.get("available"))
        equity = eq if eq is not None else (bal if bal is not None else Decimal("0"))
        total_stop_loss = sum((StopOrders.loss_at_stops(p) for p in positions), Decimal("0"))
        pending_stop_loss = sum((StopOrders.order_loss_at_stops(o) for o in pending), Decimal("0"))

        out: dict[str, Any] = {
            "equity": float(equity),
            "lossAtAllStopsPctOfEquity": float(StopOrders.pct_of_equity(total_stop_loss, equity)),
            "available": float(avail if avail is not None else Decimal("0")),
            "walletBalance": float(bal if bal is not None else Decimal("0")),
            "positions": [
                {
                    "positionId": p.id,
                    "symbol": p.symbol,
                    "side": p.side,
                    "quantity": float(p.quantity),
                    "entryPrice": float(p.entry_price),
                    "leverage": p.leverage,
                    "margin": float(p.margin),
                    "unrealizedPnl": float(p.unrealized_pnl) if p.unrealized_pnl is not None else None,
                    "liquidationPrice": float(p.liquidation_price) if p.liquidation_price is not None else None,
                    "stopLosses": [sl.to_camel_dict() for sl in p.stop_losses] if p.stop_losses else [],
                    "takeProfits": [tp.to_camel_dict() for tp in p.take_profits] if p.take_profits else [],
                    "lossAtStopPctOfEquity": float(StopOrders.pct_of_equity(StopOrders.loss_at_stops(p), equity)),
                }
                for p in positions
            ],
            "pendingOrders": [
                {
                    **o.to_camel_dict(),
                    "lossAtStopPctOfEquity": float(StopOrders.pct_of_equity(StopOrders.order_loss_at_stops(o), equity)),
                }
                for o in pending
            ],
            "lossIfPendingFillPctOfEquity": float(StopOrders.pct_of_equity(pending_stop_loss, equity)),
            "watches": [
                {
                    "symbol": w.symbol,
                    "forSymbol": w.for_symbol,
                    "kind": w.kind,
                    "level": float(w.level) if w.level is not None else None,
                    "period": w.period,
                    "atTime": format_sgt(w.at_time) if w.at_time is not None else None,
                    "note": w.note,
                    **({"action": json.loads(w.action_json)} if w.action_json else {}),
                }
                for w in armed
            ],
        }
        self.seen.look(positions, pending, last_no)
        self.seen.look_watches(armed)
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    async def open_position(self, args: dict[str, Any]) -> str:
        symbol = args.get("symbol")
        side = args.get("side")
        raw_entries = args.get("entries") or []
        entries = [
            EntryRung(
                quantity=to_decimal(e["quantity"]),
                limit_price=_dec(e.get("limitPrice")),
            )
            for e in raw_entries
            if isinstance(e, Mapping) and e.get("quantity") is not None
        ]
        leverage = int(args["leverage"]) if args.get("leverage") is not None else None
        stop_loss_price = _dec(args.get("stopLossPrice"))
        raw_tps = args.get("takeProfits") or []
        take_profits = [
            TargetRung(price=to_decimal(t["price"]), percent=to_decimal(t["percent"]))
            for t in raw_tps
            if isinstance(t, Mapping) and t.get("price") is not None and t.get("percent") is not None
        ]
        req = OpenReq(
            symbol=symbol,
            side=side,
            entries=entries,
            leverage=leverage,
            stop_loss_price=stop_loss_price,
            take_profits=take_profits,
            play_type=args.get("playType"),
            signals_used=args.get("signalsUsed"),
            invalidation_condition=args.get("invalidationCondition"),
        )
        arg_summary = {
            "symbol": symbol,
            "side": side,
            "leverage": leverage,
            "stopLossPrice": float(stop_loss_price) if stop_loss_price is not None else None,
            "entries": [e.to_dict() for e in entries],
            "takeProfits": [t.to_dict() for t in take_profits],
            "playType": req.play_type,
            "signalsUsed": req.signals_used,
            "invalidationCondition": req.invalidation_condition,
        }

        async def _body() -> str:
            if self._round_expired():
                return self._expired("open_position", arg_summary)
            if not symbol or symbol not in self.symbol_whitelist:
                return self._rejected(
                    "open_position",
                    arg_summary,
                    self.prompts.get(
                        self.ctx.lang,
                        "trader.reject.symbolNotWhitelisted",
                        {"whitelist": sorted(self.symbol_whitelist), "given": str(symbol)},
                    ),
                )
            other = self._other_symbol(symbol)
            if other is not None:
                return self._rejected("open_position", arg_summary, other)
            if not self.opening_allowed(symbol):
                return self._rejected(
                    "open_position", arg_summary, self.prompts.get(self.ctx.lang, "trader.reject.openingStage")
                )
            try:
                mark = await self.mark_price(symbol)
                acct = await self._account()
                equity = await self.sim.get_equity(self.sim_user_id)
                reject = await self._validate_open_full(req, acct, equity, mark)
                if reject is not None:
                    return self._rejected("open_position", arg_summary, reject)
                changed = await self._changed_since("open_position", symbol, True, acct)
                if changed is not None:
                    return self._rejected("open_position", arg_summary, changed)
                receipt = await self._execute_open(req, acct, equity, mark)
                status = receipt.get("status", TradeActions.OK)
                if status == TradeActions.OK:
                    return self._ok("open_position", arg_summary, receipt)
                if status == TradeActions.REJECTED:
                    return self._fail("open_position", arg_summary, str(receipt.get("reason") or "rejected"))
                self._record(
                    {
                        "tool": "open_position",
                        "args": arg_summary,
                        "status": status,
                        "error": receipt.get("reason"),
                        "result": receipt,
                    }
                )
                return TradeActions.reply_prefix(status) + json.dumps(receipt, ensure_ascii=False, separators=(",", ":"))
            except Exception as exc:
                return self._fail("open_position", arg_summary, str(exc))

        return await self._acting("open_position", arg_summary, _body)

    async def _validate_open_full(self, req: OpenReq, acct: _AccountSnap, equity: Decimal, mark: Decimal) -> str | None:
        reject = TradeGuard.validate_open(
            req, equity, mark, self.symbol_whitelist, self.ctx.risk, acct.snaps(), self.prompts, self.ctx.lang
        )
        if reject is not None:
            return reject
        assert req.symbol is not None and req.side is not None and req.leverage is not None
        same_side = acct.same_side(req.symbol, req.side)
        prices: set[Decimal] = set()
        if same_side is not None and same_side.take_profits:
            ordered = sorted(same_side.take_profits, key=lambda tp: tp.price, reverse=(req.side != "LONG"))
            left = same_side.quantity
            for tp in ordered:
                if left <= 0:
                    break
                prices.add(tp.price)
                left -= tp.quantity or Decimal("0")
        pending_opens = acct.pending_opens(req.symbol, req.side)
        for o in pending_opens:
            if o.take_profits:
                for tp in o.take_profits:
                    prices.add(tp.price)
        hanging = len(prices)
        for tp in req.take_profits:
            prices.add(tp.price)
        if len(prices) > TradeGuard.SIM_SPLIT_LIMIT:
            return self.prompts.get(
                self.ctx.lang,
                "trader.reject.targetRungsOnAdd",
                {"hanging": hanging, "limit": TradeGuard.SIM_SPLIT_LIMIT},
            )
        total = req.notional(mark)
        if same_side is not None:
            total += same_side.quantity * mark
        for o in pending_opens:
            if o.limit_price is not None:
                total += o.quantity * o.limit_price
        brackets_map = await self.sim.get_brackets([req.symbol])
        return TradeGuard.validate_bracket(
            total, req.leverage, brackets_map.get(req.symbol), self.prompts, self.ctx.lang
        )

    async def _execute_open(self, req: OpenReq, acct: _AccountSnap, equity: Decimal, mark: Decimal) -> dict[str, Any]:
        assert req.symbol is not None and req.side is not None and req.leverage is not None
        same_side = acct.same_side(req.symbol, req.side)
        covers_plan = same_side is not None or bool(acct.pending_opens(req.symbol, req.side))
        entry_ref = req.entry_price(mark)
        existing_group = (
            await self.plan_store.get_live_order_group(self.ctx.trader_id, self.ctx.round_no, req.symbol, req.side)
            if covers_plan
            else None
        )
        group_id = existing_group or str(uuid.uuid4())
        limits_first = sorted(req.entries, key=lambda e: e.limit_price is None)
        results: list[dict[str, Any]] = []
        placed_orders: list[FuturesOrderResponse] = []
        status = TradeActions.OK
        error: str | None = None
        position_id: int | None = same_side.id if same_side is not None else None

        for entry in limits_first:
            if status != TradeActions.OK:
                results.append(
                    {
                        "quantity": float(entry.quantity),
                        "limitPrice": float(entry.limit_price) if entry.limit_price is not None else None,
                        "status": TradeActions.NOT_ATTEMPTED,
                    }
                )
                continue
            tp_qtys = TargetRung.quantities(req.take_profits, entry.quantity, req.symbol)
            open_req = FuturesOpenRequest(
                symbol=req.symbol,
                side=req.side,
                margin_mode="CROSS",
                quantity=entry.quantity,
                leverage=req.leverage,
                order_type=entry.order_type,
                limit_price=entry.limit_price,
                memo=f"ai_trader:{req.play_type}",
                client_request_id=str(uuid.uuid4()),
                group_id=group_id,
                stop_losses=[SlTpItem(price=req.stop_loss_price, quantity=entry.quantity)]
                if req.stop_loss_price is not None
                else [],
                take_profits=[
                    SlTpItem(price=req.take_profits[i].price, quantity=tp_qtys[i]) for i in range(len(tp_qtys))
                ],
            )
            try:
                resp = await self.sim.open_position(self.sim_user_id, open_req)
                placed_orders.append(resp)
                if resp.position_id is not None:
                    position_id = resp.position_id
                results.append({**resp.to_camel_dict(), "status": resp.status.lower()})
            except Exception as exc:
                reason = str(exc)[:300]
                results.append(
                    {
                        "quantity": float(entry.quantity),
                        "limitPrice": float(entry.limit_price) if entry.limit_price is not None else None,
                        "status": TradeActions.REJECTED,
                        "reason": reason,
                    }
                )
                # Withdraw previously placed pending limit orders in this batch
                any_remaining = False
                for placed in placed_orders:
                    if placed.status == "PENDING":
                        try:
                            await self.sim.cancel_order(self.sim_user_id, placed.order_id)
                        except Exception:
                            any_remaining = True
                    else:
                        any_remaining = True
                status = TradeActions.PARTIAL if any_remaining else TradeActions.REJECTED
                error = reason

        if status != TradeActions.REJECTED:
            entry_ctx_json: str | None = None
            order_type = (
                "LADDER"
                if len(req.entries) > 1
                else ("MARKET" if req.entries[0].limit_price is None else "LIMIT")
            )
            if self._entry_context_fn is not None and req.stop_loss_price is not None:
                try:
                    entry_ctx_json = await self._entry_context_fn(
                        req.symbol,
                        order_type,
                        entry_ref,
                        req.stop_loss_price,
                        req.leverage,
                        int(time.time() * 1000),
                    )
                except Exception as exc:
                    logger.warning("[TradeTools] EntryContext capture failed: %s", exc)

            entries_payload: list[dict[str, Any]] = []
            for idx, placed in enumerate(placed_orders):
                entry_spec = limits_first[idx]
                placed_status = "FILLED" if placed.status.upper() == "FILLED" else "PENDING"
                entries_payload.append(
                    {
                        "orderId": placed.order_id,
                        "limitPrice": float(entry_spec.limit_price) if entry_spec.limit_price is not None else None,
                        "quantity": float(entry_spec.quantity),
                        "stop": float(req.stop_loss_price) if req.stop_loss_price is not None else None,
                        "targets": [tp.to_dict() for tp in req.take_profits],
                        "status": placed_status,
                        "filledPrice": float(placed.filled_price)
                        if getattr(placed, "filled_price", None) is not None
                        else None,
                        "fee": float(placed.fee) if getattr(placed, "fee", None) is not None else None,
                        "placedAt": self.ctx.wake_time,
                        "closedAt": self.ctx.wake_time if placed_status == "FILLED" else None,
                        "add": bool(covers_plan),
                    }
                )
            entries_json_str = json.dumps(entries_payload, ensure_ascii=False, separators=(",", ":")) if entries_payload else None

            try:
                await self.plan_store.save_plan(
                    trader_id=self.ctx.trader_id,
                    round_no=self.ctx.round_no,
                    symbol=req.symbol,
                    side=req.side,
                    play_type=req.play_type or "OTHER",
                    signals_used=req.signals_used or "",
                    invalidation_condition=req.invalidation_condition or "",
                    entry_price=entry_ref,
                    stop_loss_price=req.stop_loss_price,
                    take_profits=req.take_profits,
                    opened_wake_time=self.ctx.wake_time,
                    position_id=position_id,
                    order_group=group_id,
                    covers_plan=covers_plan,
                    lang=self.ctx.lang,
                    entry_ctx_json=entry_ctx_json,
                    entries_json=entries_json_str,
                )
            except Exception as exc:
                logger.warning("[TradeTools] Failed persisting plan: %s", exc)

        receipt: dict[str, Any] = {
            "status": status,
            "entries": results,
            "facts": {"batch": OpenFacts.compute(req, mark, equity)},
        }
        if error is not None:
            receipt["reason"] = error
        return receipt

    async def close_position(self, args: dict[str, Any]) -> str:
        position_id = int(args["positionId"])
        quantity = to_decimal(args["quantity"])
        reason = str(args.get("reason") or "")
        arg_summary = {"positionId": position_id, "quantity": float(quantity), "reason": reason}

        async def _body() -> str:
            if self._round_expired():
                return self._expired("close_position", arg_summary)
            try:
                acct = await self._account()
                pos = acct.position(position_id)
                if pos is None:
                    return self._rejected(
                        "close_position",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.reject.positionIdNotFound"),
                    )
                blocked = await self._blocked("close_position", pos.symbol, acct)
                if blocked is not None:
                    return self._rejected("close_position", arg_summary, blocked)
                close_req = FuturesCloseRequest(
                    position_id=position_id,
                    quantity=quantity,
                    order_type="MARKET",
                    client_request_id=str(uuid.uuid4()),
                )
                resp = await self.sim.close_position(self.sim_user_id, close_req)
                await self._safe_revise(
                    pos.symbol,
                    pos.side,
                    self.prompts.get(self.ctx.lang, "trader.revise.close"),
                    _plain(quantity),
                    reason,
                )
                if quantity >= pos.quantity:
                    await self._safe_close_plan(pos.symbol, pos.side, pos.id)
                return self._ok("close_position", arg_summary, resp.to_camel_dict())
            except Exception as exc:
                return self._fail("close_position", arg_summary, str(exc))

        return await self._acting("close_position", arg_summary, _body)

    async def reverse_position(self, args: dict[str, Any]) -> str:
        position_id = int(args["positionId"])
        quantity = to_decimal(args["quantity"])
        leverage = int(args["leverage"])
        stop_loss_price = _dec(args.get("stopLossPrice"))
        raw_tps = args.get("takeProfits") or []
        take_profits = [
            TargetRung(price=to_decimal(t["price"]), percent=to_decimal(t["percent"]))
            for t in raw_tps
            if isinstance(t, Mapping) and t.get("price") is not None and t.get("percent") is not None
        ]
        play_type = args.get("playType")
        signals_used = str(args.get("signalsUsed") or "")
        invalidation_condition = str(args.get("invalidationCondition") or "")
        arg_summary: dict[str, Any] = {
            "positionId": position_id,
            "quantity": float(quantity),
            "leverage": leverage,
            "stopLossPrice": float(stop_loss_price) if stop_loss_price is not None else None,
            "takeProfits": [t.to_dict() for t in take_profits],
            "playType": play_type,
            "signalsUsed": signals_used,
            "invalidationCondition": invalidation_condition,
        }

        async def _body() -> str:
            if self._round_expired():
                return self._expired("reverse_position", arg_summary)
            try:
                before = await self._account()
                pos = before.position(position_id)
                if pos is None:
                    return self._rejected(
                        "reverse_position",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.reject.positionIdNotFound"),
                    )
                other = self._other_symbol(pos.symbol)
                if other is not None:
                    return self._rejected("reverse_position", arg_summary, other)
                if not self.opening_allowed(pos.symbol):
                    return self._rejected(
                        "reverse_position",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.reject.openingStage"),
                    )
                changed = await self._changed_since("reverse_position", pos.symbol, True, before)
                if changed is not None:
                    return self._rejected("reverse_position", arg_summary, changed)

                new_side = "SHORT" if pos.side == "LONG" else "LONG"
                req = OpenReq(
                    symbol=pos.symbol,
                    side=new_side,
                    entries=[EntryRung(quantity=quantity, limit_price=None)],
                    leverage=leverage,
                    stop_loss_price=stop_loss_price,
                    take_profits=take_profits,
                    play_type=play_type,
                    signals_used=signals_used,
                    invalidation_condition=invalidation_condition,
                )
                arg_summary["symbol"] = pos.symbol
                arg_summary["side"] = new_side
                # Simulate post-close account before closing
                after_close = _AccountSnap(
                    positions=[p for p in before.positions if p.id != position_id],
                    pending=[
                        o
                        for o in before.pending
                        if not (o.symbol == pos.symbol and o.order_side == f"OPEN_{pos.side}" and o.group_id)
                    ],
                )
                mark = await self.mark_price(pos.symbol)
                equity = await self.sim.get_equity(self.sim_user_id)
                reject = await self._validate_open_full(req, after_close, equity, mark)
                if reject is not None:
                    return self._rejected("reverse_position", arg_summary, reject)

                close_resp = await self.sim.close_position(
                    self.sim_user_id,
                    FuturesCloseRequest(
                        position_id=position_id,
                        quantity=pos.quantity,
                        order_type="MARKET",
                        client_request_id=str(uuid.uuid4()),
                    ),
                )
                legs: dict[str, Any] = {
                    "close": {"tool": "close_position", "result": close_resp.to_camel_dict()},
                    "open": {"tool": "open_position", "status": TradeActions.NOT_ATTEMPTED},
                }
                if close_resp.status == "LIQUIDATED":
                    await self._safe_close_plan(pos.symbol, pos.side, pos.id)
                    legs["close"]["status"] = TradeActions.LIQUIDATED
                    err = self.prompts.get(self.ctx.lang, "trader.reject.reverseLiquidated")
                    rec = {"tool": "reverse_position", "args": arg_summary, "status": TradeActions.PARTIAL, "result": legs, "error": err}
                    self._record(rec)
                    return TradeActions.reply_prefix(TradeActions.PARTIAL) + json.dumps(rec, ensure_ascii=False, separators=(",", ":"))

                legs["close"]["status"] = TradeActions.OK
                await self._safe_revise(
                    pos.symbol,
                    pos.side,
                    self.prompts.get(self.ctx.lang, "trader.revise.close"),
                    _plain(close_resp.quantity),
                    signals_used,
                )
                await self._safe_close_plan(pos.symbol, pos.side, pos.id)

                after = await self._account()
                mark2 = await self.mark_price(pos.symbol)
                equity2 = await self.sim.get_equity(self.sim_user_id)
                reject2 = await self._validate_open_full(req, after, equity2, mark2)
                if reject2 is not None:
                    legs["open"] = {"tool": "open_position", "status": TradeActions.REJECTED, "rejected": reject2}
                    rec = {"tool": "reverse_position", "args": arg_summary, "status": TradeActions.PARTIAL, "result": legs, "error": reject2}
                    self._record(rec)
                    return TradeActions.reply_prefix(TradeActions.PARTIAL) + json.dumps(rec, ensure_ascii=False, separators=(",", ":"))

                opened = await self._execute_open(req, after, equity2, mark2)
                open_status = opened.get("status", TradeActions.OK)
                legs["open"] = {"tool": "open_position", "status": open_status, "result": opened}
                overall = TradeActions.OK if open_status == TradeActions.OK else TradeActions.PARTIAL
                rec = {"tool": "reverse_position", "args": arg_summary, "status": overall, "result": legs}
                if opened.get("reason"):
                    rec["error"] = opened["reason"]
                self._record(rec)
                prefix = "" if overall == TradeActions.OK else TradeActions.reply_prefix(overall)
                return prefix + json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
            except Exception as exc:
                return self._fail("reverse_position", arg_summary, str(exc))

        return await self._acting("reverse_position", arg_summary, _body)

    async def set_stop_loss(self, args: dict[str, Any]) -> str:
        position_id = int(args["positionId"])
        new_stop = to_decimal(args["stopLossPrice"])
        reason = str(args.get("reason") or "")
        arg_summary = {"positionId": position_id, "stopLossPrice": float(new_stop), "reason": reason}

        async def _body() -> str:
            if self._round_expired():
                return self._expired("set_stop_loss", arg_summary)
            try:
                acct = await self._account()
                pos = acct.position(position_id)
                if pos is None:
                    return self._rejected(
                        "set_stop_loss",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.reject.positionIdNotFound"),
                    )
                if not reason.strip():
                    return self._rejected(
                        "set_stop_loss",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.reject.stopReasonRequired"),
                    )
                blocked = await self._blocked("set_stop_loss", pos.symbol, acct)
                if blocked is not None:
                    return self._rejected("set_stop_loss", arg_summary, blocked)

                is_long = pos.side == "LONG"
                mark = await self.mark_price(pos.symbol)
                if (new_stop >= mark) if is_long else (new_stop <= mark):
                    rule_key = "trader.reject.stopRuleLong" if is_long else "trader.reject.stopRuleShort"
                    return self._rejected(
                        "set_stop_loss",
                        arg_summary,
                        self.prompts.get(
                            self.ctx.lang,
                            "trader.reject.stopWrongSide",
                            {
                                "mark": _plain(mark),
                                "rule": self.prompts.get(self.ctx.lang, rule_key),
                                "given": _plain(new_stop),
                            },
                        ),
                    )
                tightest = StopOrders.tightest(pos)
                if tightest is not None and ((new_stop < tightest) if is_long else (new_stop > tightest)):
                    return self._rejected(
                        "set_stop_loss",
                        arg_summary,
                        self.prompts.get(
                            self.ctx.lang, "trader.reject.stopOnlyTighter", {"current": _plain(tightest)}
                        ),
                    )
                await self.sim.set_stop_loss(
                    self.sim_user_id,
                    FuturesStopLossRequest(position_id=position_id, stop_losses=[SlTpItem(price=new_stop)]),
                )
                prev_label = _plain(tightest) if tightest is not None else self.prompts.get(self.ctx.lang, "trader.revise.none")
                await self._safe_revise(
                    pos.symbol,
                    pos.side,
                    self.prompts.get(self.ctx.lang, "trader.revise.moveStop"),
                    f"{prev_label}→{_plain(new_stop)}",
                    reason,
                )
                return self._ok(
                    "set_stop_loss",
                    arg_summary,
                    {"ok": True, "from": float(tightest) if tightest is not None else None, "pending": []},
                )
            except Exception as exc:
                return self._fail("set_stop_loss", arg_summary, str(exc))

        return await self._acting("set_stop_loss", arg_summary, _body)

    async def set_take_profit(self, args: dict[str, Any]) -> str:
        position_id = int(args["positionId"])
        raw_tps = args.get("takeProfits") or []
        rungs = [
            TargetRung(price=to_decimal(t["price"]), percent=to_decimal(t["percent"]))
            for t in raw_tps
            if isinstance(t, Mapping) and t.get("price") is not None and t.get("percent") is not None
        ]
        reason = str(args.get("reason") or "")
        arg_summary = {"positionId": position_id, "takeProfits": [r.to_dict() for r in rungs], "reason": reason}

        async def _body() -> str:
            if self._round_expired():
                return self._expired("set_take_profit", arg_summary)
            try:
                acct = await self._account()
                pos = acct.position(position_id)
                if pos is None:
                    return self._rejected(
                        "set_take_profit",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.reject.positionIdNotFound"),
                    )
                if not reason.strip():
                    return self._rejected(
                        "set_take_profit",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.reject.targetReasonRequired"),
                    )
                invalid = TradeGuard.validate_targets(rungs, self.prompts, self.ctx.lang)
                if invalid is not None:
                    return self._rejected("set_take_profit", arg_summary, invalid)
                blocked = await self._blocked("set_take_profit", pos.symbol, acct)
                if blocked is not None:
                    return self._rejected("set_take_profit", arg_summary, blocked)

                is_long = pos.side == "LONG"
                if rungs:
                    mark = await self.mark_price(pos.symbol)
                    for rung in rungs:
                        if (rung.price <= mark) if is_long else (rung.price >= mark):
                            rule_key = "trader.reject.targetRuleLong" if is_long else "trader.reject.targetRuleShort"
                            return self._rejected(
                                "set_take_profit",
                                arg_summary,
                                self.prompts.get(
                                    self.ctx.lang,
                                    "trader.reject.targetWrongSide",
                                    {
                                        "mark": _plain(mark),
                                        "rule": self.prompts.get(self.ctx.lang, rule_key),
                                        "given": _plain(rung.price),
                                    },
                                ),
                            )
                    qty_err = TradeGuard.target_quantities(rungs, pos.quantity, pos.symbol, self.prompts, self.ctx.lang)
                    if qty_err is not None:
                        return self._rejected("set_take_profit", arg_summary, qty_err)

                qtys = TargetRung.quantities(rungs, pos.quantity, pos.symbol)
                items = [SlTpItem(price=rungs[i].price, quantity=qtys[i]) for i in range(len(qtys))]
                await self.sim.set_take_profit(
                    self.sim_user_id,
                    FuturesTakeProfitRequest(position_id=position_id, take_profits=items),
                )
                after_txt = TargetRung.text(rungs) if rungs else self.prompts.get(self.ctx.lang, "trader.revise.none")
                await self._safe_revise(
                    pos.symbol,
                    pos.side,
                    self.prompts.get(self.ctx.lang, "trader.revise.moveTarget"),
                    after_txt,
                    reason,
                )
                return self._ok("set_take_profit", arg_summary, {"ok": True, "pending": []})
            except Exception as exc:
                return self._fail("set_take_profit", arg_summary, str(exc))

        return await self._acting("set_take_profit", arg_summary, _body)

    async def write_plan(self, args: dict[str, Any]) -> str:
        position_id = int(args["positionId"])
        play_type = args.get("playType")
        signals_used = str(args.get("signalsUsed") or "")
        invalidation_condition = str(args.get("invalidationCondition") or "")
        arg_summary = {
            "positionId": position_id,
            "playType": play_type,
            "signalsUsed": signals_used,
            "invalidationCondition": invalidation_condition,
        }

        async def _body() -> str:
            try:
                positions = await self.sim.get_all_positions(self.sim_user_id)
                pos = next((p for p in positions if p.id == position_id), None)
                if pos is None:
                    return self._rejected(
                        "write_plan",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.reject.positionIdNotFound"),
                    )
                other = self._other_symbol(pos.symbol)
                if other is not None:
                    return self._rejected("write_plan", arg_summary, other)
                if await self.plan_store.has_live_plan(self.ctx.trader_id, self.ctx.round_no, pos.symbol, pos.side):
                    return self._rejected(
                        "write_plan",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.reject.planAlreadyExists"),
                    )
                if not play_type or play_type not in PLAY_TYPES:
                    return self._rejected(
                        "write_plan",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.guard.playTypeInvalid", {"types": sorted(PLAY_TYPES)}),
                    )
                if not invalidation_condition.strip():
                    return self._rejected(
                        "write_plan",
                        arg_summary,
                        self.prompts.get(self.ctx.lang, "trader.guard.invalidationRequired"),
                    )
                await self.plan_store.save_plan(
                    trader_id=self.ctx.trader_id,
                    round_no=self.ctx.round_no,
                    symbol=pos.symbol,
                    side=pos.side,
                    play_type=play_type,
                    signals_used=signals_used,
                    invalidation_condition=invalidation_condition,
                    entry_price=pos.entry_price,
                    stop_loss_price=StopOrders.tightest(pos),
                    take_profits=[],
                    opened_wake_time=self.ctx.wake_time,
                    position_id=pos.id,
                    order_group=None,
                    covers_plan=False,
                    lang=self.ctx.lang,
                )
                return self._ok("write_plan", arg_summary, {"ok": True})
            except Exception as exc:
                return self._fail("write_plan", arg_summary, str(exc))

        return await self._acting("write_plan", arg_summary, _body)

    async def cancel_order(self, args: dict[str, Any]) -> str:
        raw_ids = args.get("orderIds") or []
        order_ids = [int(x) for x in raw_ids]
        reason = str(args.get("reason") or "")
        arg_summary = {"orderIds": order_ids, "reason": reason}

        async def _body() -> str:
            if self._round_expired():
                return self._expired("cancel_order", arg_summary)
            if not reason.strip():
                return self._rejected(
                    "cancel_order",
                    arg_summary,
                    self.prompts.get(self.ctx.lang, "trader.reject.cancelReasonRequired"),
                )
            if not order_ids:
                return self._rejected(
                    "cancel_order",
                    arg_summary,
                    self.prompts.get(self.ctx.lang, "trader.reject.orderIdsRequired"),
                )
            try:
                acct = await self._account()
            except Exception as exc:
                return self._fail("cancel_order", arg_summary, str(exc))

            symbol_of = {o.order_id: o.symbol for o in acct.pending}
            blocked_on: dict[str, str | None] = {}
            rows: list[dict[str, Any]] = []
            cancelled: list[FuturesOrderResponse] = []
            failures: list[str] = []
            held = 0

            for oid in dict.fromkeys(order_ids):
                sym = symbol_of.get(oid)
                if sym is not None and sym not in blocked_on:
                    blocked_on[sym] = await self._blocked("cancel_order", sym, acct)
                blk = blocked_on.get(sym) if sym is not None else None
                if blk is not None:
                    rows.append({"orderId": oid, "status": "failed", "reason": blk})
                    failures.append(f"#{oid} {blk}")
                    held += 1
                    continue
                try:
                    resp = await self.sim.cancel_order(self.sim_user_id, oid)
                    cancelled.append(resp)
                    rows.append(
                        {
                            "orderId": oid,
                            "symbol": resp.symbol,
                            "orderSide": resp.order_side,
                            "limitPrice": float(resp.limit_price) if resp.limit_price is not None else None,
                            "quantity": float(resp.quantity),
                            "status": "cancelled",
                        }
                    )
                except Exception as exc:
                    msg = str(exc)[:300]
                    rows.append({"orderId": oid, "status": "failed", "reason": msg})
                    failures.append(f"#{oid} {msg}")

            if cancelled:
                try:
                    await self.plan_store.cancel_entries(
                        trader_id=self.ctx.trader_id,
                        round_no=self.ctx.round_no,
                        cancelled_orders=cancelled,
                        reason=reason,
                        at_ms=int(time.time() * 1000),
                        lang=self.ctx.lang,
                    )
                except Exception as exc:
                    logger.warning("[TradeTools] cancel_entries update failed: %s", exc)

            receipt = {"orders": rows}
            if not failures:
                return self._ok("cancel_order", arg_summary, receipt)
            err = " / ".join(failures)
            if held == len(failures):
                return self._rejected("cancel_order", arg_summary, err)
            if not cancelled:
                return self._fail("cancel_order", arg_summary, err)
            self._record(
                {"tool": "cancel_order", "args": arg_summary, "status": TradeActions.PARTIAL, "error": err, "result": receipt}
            )
            return TradeActions.reply_prefix(TradeActions.PARTIAL) + json.dumps(receipt, ensure_ascii=False, separators=(",", ":"))

        return await self._acting("cancel_order", arg_summary, _body)

    async def set_watch(self, args: dict[str, Any]) -> str:
        symbol = args.get("symbol")
        for_symbol = args.get("forSymbol")
        raw_watches = args.get("watches")
        arg_summary: dict[str, Any] = {"symbol": symbol, "watches": raw_watches}
        if for_symbol and str(for_symbol).strip():
            arg_summary["forSymbol"] = str(for_symbol).strip()

        async def _body() -> str:
            if self._round_expired():
                return self._expired("set_watch", arg_summary)
            if not symbol or symbol not in self.watch_symbols:
                return self._rejected(
                    "set_watch",
                    arg_summary,
                    self.prompts.get(
                        self.ctx.lang, "trader.guard.watchSymbolInvalid", {"symbols": sorted(self.watch_symbols)}
                    ),
                )
            owner = (
                str(for_symbol).strip()
                if for_symbol and str(for_symbol).strip()
                else (self.ctx.only_symbol or symbol)
            )
            if owner not in self.symbol_whitelist:
                return self._rejected(
                    "set_watch",
                    arg_summary,
                    self.prompts.get(
                        self.ctx.lang,
                        "trader.guard.watchForInvalid",
                        {"given": owner, "whitelist": sorted(self.symbol_whitelist)},
                    ),
                )
            other = self._other_symbol(owner)
            if other is not None:
                return self._rejected("set_watch", arg_summary, other)
            if raw_watches is None or not isinstance(raw_watches, list):
                return self._rejected(
                    "set_watch", arg_summary, self.prompts.get(self.ctx.lang, "trader.guard.watchListRequired")
                )

            specs: list[WatchSpec] = []
            for item in raw_watches:
                if not isinstance(item, Mapping):
                    continue
                act_raw = item.get("action")
                act = (
                    WatchAction(
                        type=str(act_raw.get("type") or ""),
                        position_id=int(act_raw["positionId"]) if act_raw.get("positionId") is not None else None,
                        stop_loss_price=_dec(act_raw.get("stopLossPrice")),
                        close_percent=_dec(act_raw.get("closePercent")),
                        order_id=int(act_raw["orderId"]) if act_raw.get("orderId") is not None else None,
                    )
                    if isinstance(act_raw, Mapping)
                    else None
                )
                specs.append(
                    WatchSpec(
                        kind=str(item.get("kind") or ""),
                        level=_dec(item.get("level")),
                        period=item.get("period"),
                        at=item.get("at"),
                        note=str(item.get("note") or ""),
                        action=act,
                    )
                )

            try:
                needs_mark = any(s.kind.startswith("TOUCH_") for s in specs)
                mark = await self.mark_price(symbol) if needs_mark else None
                err = TradeGuard.validate_watch(specs, mark, int(time.time() * 1000), self.prompts, self.ctx.lang)
                if err is not None:
                    return self._rejected("set_watch", arg_summary, err)

                acct = await self._account()
                presets: list[str | None] = []
                for spec in specs:
                    if spec.action is None:
                        presets.append(None)
                        continue
                    bound, bind_err = self._bind_watch_action(spec.action, acct)
                    if bind_err is not None:
                        return self._rejected("set_watch", arg_summary, bind_err)
                    presets.append(json.dumps(bound, ensure_ascii=False, separators=(",", ":")))

                changed = await self._changed_since("set_watch", owner, False, acct)
                if changed is not None:
                    return self._rejected("set_watch", arg_summary, changed)

                await self.watch_store.replace(
                    trader_id=self.ctx.trader_id,
                    round_no=self.ctx.round_no,
                    for_symbol=owner,
                    symbol=symbol,
                    specs=specs,
                    action_jsons=presets,
                    wake_time=self.ctx.wake_time,
                )
                return self._ok("set_watch", arg_summary, {"ok": True, "armed": len(specs)})
            except Exception as exc:
                return self._fail("set_watch", arg_summary, str(exc))

        return await self._acting("set_watch", arg_summary, _body)

    def _bind_watch_action(self, act: WatchAction, acct: _AccountSnap) -> tuple[dict[str, Any], str | None]:
        stored = act.to_dict()
        if act.type == ACTION_CANCEL_ORDER:
            order = next((o for o in acct.pending if o.order_id == act.order_id), None)
            if order is None:
                return stored, self.prompts.get(self.ctx.lang, "trader.reject.orderIdNotFound")
            stored["symbol"] = order.symbol
            stored["side"] = order.order_side
            return stored, self._other_symbol(order.symbol)

        pos = next((p for p in acct.positions if p.id == act.position_id), None)
        if pos is None:
            return stored, self.prompts.get(self.ctx.lang, "trader.reject.positionIdNotFound")
        other = self._other_symbol(pos.symbol)
        if other is not None:
            return stored, other
        if act.type == ACTION_MOVE_STOP and act.stop_loss_price is not None:
            tightest = StopOrders.tightest(pos)
            is_long = pos.side == "LONG"
            if tightest is not None and ((act.stop_loss_price < tightest) if is_long else (act.stop_loss_price > tightest)):
                return stored, self.prompts.get(
                    self.ctx.lang, "trader.reject.stopOnlyTighter", {"current": _plain(tightest)}
                )
        stored["symbol"] = pos.symbol
        stored["side"] = pos.side
        return stored, None

    async def _safe_revise(self, symbol: str, side: str, rev_type: str, change: str, reason: str) -> None:
        try:
            await self.plan_store.revise_plan(
                trader_id=self.ctx.trader_id,
                round_no=self.ctx.round_no,
                symbol=symbol,
                side=side,
                revision_type=rev_type,
                change=change,
                reason=reason,
            )
        except Exception as exc:
            logger.warning("[TradeTools] plan revision failed: %s", exc)

    async def _safe_close_plan(self, symbol: str, side: str, position_id: int | None) -> None:
        closer = getattr(self.plan_store, "close_plan", None)
        if closer is None:
            return
        try:
            await closer(
                trader_id=self.ctx.trader_id,
                round_no=self.ctx.round_no,
                symbol=symbol,
                side=side,
                position_id=position_id,
                closed_wake_time=self.ctx.wake_time,
            )
        except Exception as exc:
            logger.warning("[TradeTools] plan close failed: %s", exc)

    # ==================== ToolDef Export (9 Serial Tools) ====================

    def tool_defs(self) -> list[ToolDef]:
        """Return all 9 trade/account ToolDefs with JSON schemas and serial=True."""
        return [
            ToolDef(
                name="get_account",
                description="Get current balance, equity, positions, pending orders, and active watches.",
                input_schema={"type": "object", "properties": {}, "required": []},
                handler=self.get_account,
                serial=True,
            ),
            ToolDef(
                name="open_position",
                description="Open or add to a perpetual futures position with required stop loss and thesis.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string", "description": "Symbol, e.g. BTCUSDT"},
                        "side": {"type": "string", "enum": ["LONG", "SHORT"], "description": "LONG or SHORT"},
                        "entries": {
                            "type": "array",
                            "description": "1-5 entry rungs {quantity, limitPrice}; omit limitPrice for market, at most one market rung",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "quantity": {"type": "number", "description": "Quantity in coins"},
                                    "limitPrice": {"type": "number", "description": "Resting limit price; omit for market entry"},
                                },
                                "required": ["quantity"],
                            },
                        },
                        "leverage": {"type": "integer", "description": "Leverage inside owner's configured range"},
                        "stopLossPrice": {"type": "number", "description": "Stop-loss price, REQUIRED"},
                        "takeProfits": {
                            "type": "array",
                            "description": "Take-profit rungs, optional: up to 3, each {price, percent}",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "price": {"type": "number", "description": "Take-profit price of this rung"},
                                    "percent": {"type": "number", "description": "Percent of position this rung closes"},
                                },
                                "required": ["price", "percent"],
                            },
                        },
                        "playType": {
                            "type": "string",
                            "enum": sorted(PLAY_TYPES),
                            "description": "Thesis label",
                        },
                        "signalsUsed": {"type": "string", "description": "One sentence citing concrete data behind this trade"},
                        "invalidationCondition": {"type": "string", "description": "Market condition proving this thesis wrong"},
                    },
                    "required": [
                        "symbol",
                        "side",
                        "entries",
                        "leverage",
                        "stopLossPrice",
                        "playType",
                        "signalsUsed",
                        "invalidationCondition",
                    ],
                },
                handler=self.open_position,
                serial=True,
            ),
            ToolDef(
                name="close_position",
                description="Market close part or all of an open position.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "positionId": {"type": "integer", "description": "Position id from [Account] or get_account"},
                        "quantity": {"type": "number", "description": "Quantity in coins to close"},
                        "reason": {"type": "string", "description": "One sentence: why close now"},
                    },
                    "required": ["positionId", "quantity", "reason"],
                },
                handler=self.close_position,
                serial=True,
            ),
            ToolDef(
                name="reverse_position",
                description="Close an existing position entirely and open the opposite direction.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "positionId": {"type": "integer", "description": "Existing position id to close entirely"},
                        "quantity": {"type": "number", "description": "NEW opposite position size in coins"},
                        "leverage": {"type": "integer", "description": "NEW position leverage inside configured range"},
                        "stopLossPrice": {"type": "number", "description": "NEW position stop-loss price, REQUIRED"},
                        "takeProfits": {
                            "type": "array",
                            "description": "NEW position take-profit rungs, optional, up to 3 {price, percent}",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "price": {"type": "number"},
                                    "percent": {"type": "number"},
                                },
                                "required": ["price", "percent"],
                            },
                        },
                        "playType": {"type": "string", "enum": sorted(PLAY_TYPES)},
                        "signalsUsed": {"type": "string", "description": "Concrete evidence for the new trade and why reverse now"},
                        "invalidationCondition": {"type": "string", "description": "Market condition invalidating the NEW thesis"},
                    },
                    "required": [
                        "positionId",
                        "quantity",
                        "leverage",
                        "stopLossPrice",
                        "playType",
                        "signalsUsed",
                        "invalidationCondition",
                    ],
                },
                handler=self.reverse_position,
                serial=True,
            ),
            ToolDef(
                name="set_stop_loss",
                description="Tighten the stop-loss price on an open position.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "positionId": {"type": "integer", "description": "Position id from [Account] or get_account"},
                        "stopLossPrice": {"type": "number", "description": "New stop-loss price"},
                        "reason": {"type": "string", "description": "Why you move the stop now"},
                    },
                    "required": ["positionId", "stopLossPrice", "reason"],
                },
                handler=self.set_stop_loss,
                serial=True,
            ),
            ToolDef(
                name="set_take_profit",
                description="Replace all take-profit rungs on an open position (empty array removes them).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "positionId": {"type": "integer", "description": "Position id from [Account] or get_account"},
                        "takeProfits": {
                            "type": "array",
                            "description": "Whole new set of take-profit rungs {price, percent}; empty array clears all",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "price": {"type": "number"},
                                    "percent": {"type": "number"},
                                },
                                "required": ["price", "percent"],
                            },
                        },
                        "reason": {"type": "string", "description": "Why you change the targets now"},
                    },
                    "required": ["positionId", "takeProfits", "reason"],
                },
                handler=self.set_take_profit,
                serial=True,
            ),
            ToolDef(
                name="write_plan",
                description="File a thesis plan for an open position without one.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "positionId": {"type": "integer", "description": "Position id"},
                        "playType": {"type": "string", "enum": sorted(PLAY_TYPES)},
                        "signalsUsed": {"type": "string", "description": "Concrete data behind holding this position"},
                        "invalidationCondition": {"type": "string", "description": "Market condition proving this thesis wrong"},
                    },
                    "required": ["positionId", "playType", "signalsUsed", "invalidationCondition"],
                },
                handler=self.write_plan,
                serial=True,
            ),
            ToolDef(
                name="cancel_order",
                description="Cancel one or more pending limit orders.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "orderIds": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "One or more order ids from pendingOrders",
                        },
                        "reason": {"type": "string", "description": "Why these pending orders should be cancelled"},
                    },
                    "required": ["orderIds", "reason"],
                },
                handler=self.cancel_order,
                serial=True,
            ),
            ToolDef(
                name="set_watch",
                description="Set price/candle/time watches (and optional preset risk-reducing actions) for a symbol.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string", "description": "Symbol whose price or candle these conditions watch"},
                        "watches": {
                            "type": "array",
                            "description": "Whole new list for this symbol (max 1 up, 1 down, 1 AT_TIME); empty array clears",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "kind": {"type": "string", "enum": sorted(WATCH_KINDS)},
                                    "level": {"type": "number"},
                                    "period": {"type": "string", "enum": list(WATCH_PERIODS)},
                                    "at": {"type": "string", "description": "Singapore time yyyy-MM-dd HH:mm"},
                                    "note": {"type": "string"},
                                    "action": {
                                        "type": "object",
                                        "properties": {
                                            "type": {
                                                "type": "string",
                                                "enum": [ACTION_MOVE_STOP, ACTION_CLOSE, ACTION_CANCEL_ORDER],
                                            },
                                            "positionId": {"type": "integer"},
                                            "stopLossPrice": {"type": "number"},
                                            "closePercent": {"type": "number"},
                                            "orderId": {"type": "integer"},
                                        },
                                        "required": ["type"],
                                    },
                                },
                                "required": ["kind", "note"],
                            },
                        },
                        "forSymbol": {
                            "type": "string",
                            "description": "Tradable symbol these conditions are set for; omit if same as symbol",
                        },
                    },
                    "required": ["symbol", "watches"],
                },
                handler=self.set_watch,
                serial=True,
            ),
        ]
