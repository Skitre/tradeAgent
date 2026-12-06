"""Trade fact-sheet builder, counterfactual 5m LadderReplay, and i18n CaseFileRenderer.

Aligned 1:1 with upstream Java `CaseFileBuilder`, `LadderReplay`, and `CaseFileRenderer`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import StrEnum
from typing import Any

from wiib_agent.devices.protocols import (
    SGT,
    KlineBarData,
    PromptCatalogProtocol,
    dt_to_ms,
    format_sgt_short,
    get_default_prompt_catalog,
)
from wiib_agent.tools.trade_tools import TargetRung
from wiib_agent.trader.models import AiTraderPlanRecord, infer_close_manner
from wiib_common.enums import AgentLang
from wiib_common.market.symbols import FuturesFeeRates

BAR_5M_MS = 300_000
HOUR_MS = 3_600_000
AFTER_SHORT_MS = 4 * HOUR_MS
AFTER_LONG_MS = 24 * HOUR_MS
DIRECTION_MS = 24 * HOUR_MS
STOP_WIDTHS: tuple[Decimal, ...] = (
    Decimal("1"),
    Decimal("1.5"),
    Decimal("2"),
    Decimal("3"),
)
MAX_HOURLY = 24

_Q2 = Decimal("0.01")


def _dec(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    try:
        d = Decimal(str(val))
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def _floor_bar(epoch_ms: int, step_ms: int = BAR_5M_MS) -> int:
    return epoch_ms - (epoch_ms % step_ms)


def _plain(v: Decimal | None) -> str:
    if v is None:
        return "?"
    if v == 0:
        return "0"
    s = format(v.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def _price_scale(v: Decimal) -> int:
    t = v.normalize()
    digits = len(t.as_tuple().digits)
    exp = t.as_tuple().exponent
    scale = -exp if isinstance(exp, int) and exp < 0 else 0
    return max(2, 6 - (digits - scale))


def _price_str(v: Decimal | None) -> str:
    if v is None:
        return "?"
    sc = _price_scale(v)
    rounded = v.quantize(Decimal(10) ** (-sc), rounding=ROUND_HALF_UP)
    return _plain(rounded)


def _signed_str(v: Decimal | None) -> str:
    if v is None:
        return "?"
    if v == 0:
        return "+0"
    text = format(v, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    text = text or "0"
    return f"+{text}" if v >= 0 else text


def _hm(epoch_ms: int) -> str:
    return datetime.fromtimestamp(epoch_ms / 1000.0, tz=SGT).strftime("%H:%M")


def humanize_duration(prompts: PromptCatalogProtocol, ms: int, lang: AgentLang) -> str:
    mins = max(0, ms // 60_000)
    if mins < 120:
        return prompts.get(lang, "reviewer.label.duration.minutes", {"n": mins})
    hours = mins // 60
    if hours < 48:
        return prompts.get(lang, "reviewer.label.duration.hours", {"n": hours})
    return prompts.get(lang, "reviewer.label.duration.days", {"n": hours // 24})


def _parse_entries(plan: AiTraderPlanRecord | None) -> list[dict[str, Any]]:
    if plan is None or not plan.entries_json:
        return []
    try:
        loaded = json.loads(plan.entries_json)
        return [dict(item) for item in loaded if isinstance(item, Mapping)] if isinstance(loaded, list) else []
    except Exception:
        return []


def _parse_targets(raw_targets: Any) -> list[TargetRung]:
    if isinstance(raw_targets, str):
        try:
            raw_targets = json.loads(raw_targets)
        except Exception:
            return []
    if not isinstance(raw_targets, Sequence) or isinstance(raw_targets, (str, bytes)):
        return []
    out: list[TargetRung] = []
    for t in raw_targets:
        if not isinstance(t, Mapping):
            continue
        p = _dec(t.get("price"))
        pct = _dec(t.get("percent") if t.get("percent") is not None else t.get("closePercent"))
        if p is not None and pct is not None:
            out.append(TargetRung(price=p, percent=pct))
    return out


class Outcome(StrEnum):
    TARGET = "TARGET"
    STOP = "STOP"
    OPEN = "OPEN"


class CancelledEnd(StrEnum):
    NOT_CROSSED = "NOT_CROSSED"
    STOPPED = "STOPPED"
    TARGETS_DONE = "TARGETS_DONE"
    UNDECIDED = "UNDECIDED"


@dataclass(frozen=True)
class WidthOutcome:
    width: Decimal
    outcome: Outcome
    r: Decimal | None


@dataclass(frozen=True)
class Replay:
    actual_r: Decimal | None
    fav_r: Decimal | None
    adv_r: Decimal | None
    hold_r: Decimal | None
    span_ms: int
    widths: tuple[WidthOutcome, ...]
    with_adds: bool

    def untouched(self) -> WidthOutcome:
        return self.widths[0]


@dataclass(frozen=True)
class WidthTally:
    width: Decimal
    target: int
    stop: int
    open: int
    r: Decimal


@dataclass(frozen=True)
class ReplaySummary:
    trades: int
    widths: tuple[WidthTally, ...]
    managed: int
    actual_r: Decimal
    untouched_r: Decimal
    with_adds: int


@dataclass(frozen=True)
class TradePath:
    mfe_price: Decimal | None = None
    mfe_at: int | None = None
    mfe_r: Decimal | None = None
    mae_price: Decimal | None = None
    mae_r: Decimal | None = None
    min_to_half_r: int | None = None
    min_to_1r: int | None = None
    first_back_at: int | None = None
    hourly: tuple[KlineBarData, ...] = ()
    best_after_4h: Decimal | None = None
    best_after: Decimal | None = None
    targets_after: int | None = None
    after_ms: int = 0


@dataclass(frozen=True)
class TradeCase:
    pos: Mapping[str, Any]
    plan: AiTraderPlanRecord | None
    entry_ctx: Mapping[str, Any] | None
    path: TradePath
    replay: Replay | None

    @property
    def play_type(self) -> str | None:
        return self.plan.play_type if self.plan is not None else None

    @property
    def net(self) -> Decimal | None:
        return _dec(self.pos.get("closedPnl") if self.pos.get("closedPnl") is not None else self.pos.get("closed_pnl"))

    @property
    def win(self) -> bool:
        n = self.net
        return n is not None and n > 0


@dataclass(frozen=True)
class CancelledLimit:
    plan: AiTraderPlanRecord
    entry: Mapping[str, Any] | None
    limit: Decimal
    stop: Decimal | None
    targets: tuple[TargetRung, ...]
    cancelled_at: int
    crossed_at: int | None
    end: CancelledEnd
    reached_targets: int


@dataclass(frozen=True)
class SetupGroup:
    play_type: str | None
    trades: tuple[TradeCase, ...]
    wins: int
    net: Decimal


@dataclass(frozen=True)
class MarketWindow:
    symbol: str
    from_ms: int
    to_ms: int
    open: Decimal
    high: Decimal
    high_at: int
    low: Decimal
    low_at: int
    close: Decimal

    def low_to_high_pct(self) -> Decimal:
        if self.low <= 0:
            return Decimal("0")
        return ((self.high - self.low) * Decimal("100") / self.low).quantize(_Q2, rounding=ROUND_HALF_UP)

    def change_pct(self) -> Decimal:
        if self.open <= 0:
            return Decimal("0")
        return ((self.close - self.open) * Decimal("100") / self.open).quantize(_Q2, rounding=ROUND_HALF_UP)


class _ReplayEntryState:
    __slots__ = ("original", "targets", "price", "left", "filled_bar", "next_target")

    def __init__(self, original: Mapping[str, Any], symbol: str, is_long: bool) -> None:
        self.original = original
        qty = _dec(original.get("quantity")) or Decimal("0")
        rungs = _parse_targets(original.get("targets"))
        if rungs and qty > 0:
            qtys = TargetRung.quantities(rungs, qty, symbol)
            paired = [(rungs[i].price, qtys[i]) for i in range(len(qtys))]
            paired.sort(key=lambda pair: pair[0], reverse=not is_long)
            self.targets = paired
        else:
            self.targets = []
        self.price: Decimal | None = None
        self.left: Decimal = Decimal("0")
        self.filled_bar: int = 0
        self.next_target: int = 0


class LadderReplay:
    """Bar-by-bar 5m counterfactual replay for multi-rung and single-rung initial batches."""

    @classmethod
    def replay(
        cls,
        pos: Mapping[str, Any],
        initial: Sequence[Mapping[str, Any]],
        bars: Sequence[KlineBarData],
        with_adds: bool,
    ) -> Replay | None:
        if not initial or not bars:
            return None
        if any(str(e.get("status", "")).upper() == "UNKNOWN" for e in initial):
            return None

        total_qty = Decimal("0")
        notional = Decimal("0")
        for e in initial:
            q = _dec(e.get("quantity")) or Decimal("0")
            px = _dec(e.get("limitPrice")) if e.get("limitPrice") is not None else _dec(e.get("filledPrice"))
            if px is None or q <= 0:
                return None
            total_qty += q
            notional += px * q
        if total_qty <= 0:
            return None

        stop0 = _dec(initial[0].get("stop"))
        if stop0 is None:
            return None
        entry_ref = notional / total_qty
        distance = abs(entry_ref - stop0)
        if distance <= 0:
            return None
        budget = total_qty * distance
        if budget <= 0:
            return None

        sym = str(pos.get("symbol", "")).upper()
        is_long = str(pos.get("side", "LONG")).upper() == "LONG"

        walks = [
            cls._walk(initial, bars, sym, is_long, entry_ref, distance, budget, w)
            for w in STOP_WIDTHS
        ]
        first_fill = walks[0][1]
        fill_bar = walks[0][2]
        if first_fill is None or fill_bar is None:
            return None

        end = fill_bar + DIRECTION_MS
        favourable = Decimal("0")
        adverse = Decimal("0")
        hold: Decimal | None = None
        for b in bars:
            if b.open_time < first_fill or b.open_time >= end:
                continue
            best = b.close if b.open_time == fill_bar else (b.high if is_long else b.low)
            fav_exc = (best - entry_ref) if is_long else (entry_ref - best)
            adv_exc = (entry_ref - b.low) if is_long else (b.high - entry_ref)
            if fav_exc > favourable:
                favourable = fav_exc
            if adv_exc > adverse:
                adverse = adv_exc
            if b.open_time + BAR_5M_MS >= end:
                hold_exc = (b.close - entry_ref) if is_long else (entry_ref - b.close)
                hold = (hold_exc / distance).quantize(_Q2, rounding=ROUND_HALF_UP)

        covered_to = bars[-1].open_time + BAR_5M_MS
        span_ms = DIRECTION_MS if covered_to >= end else max(0, covered_to - first_fill)

        closed_pnl = _dec(pos.get("closedPnl") if pos.get("closedPnl") is not None else pos.get("closed_pnl"))
        funding = _dec(pos.get("fundingFeeTotal") if pos.get("fundingFeeTotal") is not None else pos.get("funding_fee_total")) or Decimal("0")
        actual_r = ((closed_pnl + funding) / budget).quantize(_Q2, rounding=ROUND_HALF_UP) if closed_pnl is not None else None

        return Replay(
            actual_r=actual_r,
            fav_r=(favourable / distance).quantize(_Q2, rounding=ROUND_HALF_UP),
            adv_r=-(adverse / distance).quantize(_Q2, rounding=ROUND_HALF_UP),
            hold_r=hold,
            span_ms=span_ms,
            widths=tuple(w[0] for w in walks),
            with_adds=with_adds,
        )

    @classmethod
    def _walk(
        cls,
        initial: Sequence[Mapping[str, Any]],
        bars: Sequence[KlineBarData],
        symbol: str,
        is_long: bool,
        reference: Decimal,
        distance: Decimal,
        budget: Decimal,
        width: Decimal,
    ) -> tuple[WidthOutcome, int | None, int | None]:
        entries = [_ReplayEntryState(e, symbol, is_long) for e in initial]
        stop = reference - distance * width if is_long else reference + distance * width
        risk = budget * width
        gain = Decimal("0")
        fees = Decimal("0")
        first_fill: int | None = None
        fill_bar: int | None = None
        touched_target = False

        for b in bars:
            for e in entries:
                if e.price is not None:
                    continue
                orig = e.original
                market = orig.get("limitPrice") is None
                closed_at = int(orig.get("closedAt") or 0)
                filled_actual = str(orig.get("status", "")).upper() == "FILLED" and (
                    (b.open_time > _floor_bar(closed_at)) if market else (b.open_time + BAR_5M_MS > closed_at)
                )
                if not filled_actual and not cls._crosses_limit(orig, b, is_long):
                    continue
                px = _dec(orig.get("filledPrice")) if filled_actual else _dec(orig.get("limitPrice"))
                if px is None:
                    continue
                qty = _dec(orig.get("quantity")) or Decimal("0")
                e.price = px
                e.left = qty
                e.filled_bar = _floor_bar(closed_at) if market else b.open_time
                fee_val = _dec(orig.get("fee")) if filled_actual else None
                fees += fee_val if fee_val is not None else (px * qty * FuturesFeeRates.MAKER)
                if first_fill is None:
                    first_fill = b.open_time
                    fill_bar = e.filled_bar

            if first_fill is None:
                continue

            stopped = (b.low <= stop) if is_long else (b.high >= stop)
            if stopped:
                for e in entries:
                    if e.left <= 0 or e.price is None:
                        continue
                    gain += cls._pnl(e.price, stop, e.left, is_long)
                    fees += stop * e.left * FuturesFeeRates.TAKER
                out_kind = Outcome.TARGET if touched_target else Outcome.STOP
                r_val = ((gain - fees) / risk).quantize(_Q2, rounding=ROUND_HALF_UP)
                return WidthOutcome(width=width, outcome=out_kind, r=r_val), first_fill, fill_bar

            for e in entries:
                if e.left <= 0 or e.filled_bar == b.open_time or e.price is None:
                    continue
                while e.next_target < len(e.targets):
                    t_price, t_qty = e.targets[e.next_target]
                    reached = (b.high >= t_price) if is_long else (b.low <= t_price)
                    if not reached:
                        break
                    e.next_target += 1
                    touched_target = True
                    settled_qty = min(t_qty, e.left)
                    gain += cls._pnl(e.price, t_price, settled_qty, is_long)
                    fees += t_price * settled_qty * FuturesFeeRates.TAKER
                    e.left -= settled_qty

            if all(e.left <= 0 for e in entries):
                r_val = ((gain - fees) / risk).quantize(_Q2, rounding=ROUND_HALF_UP)
                return WidthOutcome(width=width, outcome=Outcome.TARGET, r=r_val), first_fill, fill_bar

        return WidthOutcome(width=width, outcome=Outcome.OPEN, r=None), first_fill, fill_bar

    @staticmethod
    def crosses(bar: KlineBarData, limit: Decimal, is_long: bool) -> bool:
        return (bar.low < limit) if is_long else (bar.high > limit)

    @classmethod
    def _crosses_limit(cls, entry: Mapping[str, Any], bar: KlineBarData, is_long: bool) -> bool:
        limit = _dec(entry.get("limitPrice"))
        if limit is None:
            return False
        placed_at = int(entry.get("placedAt") or 0)
        if bar.open_time <= _floor_bar(placed_at):
            return False
        return cls.crosses(bar, limit, is_long)

    @staticmethod
    def _pnl(entry: Decimal, exit_price: Decimal, quantity: Decimal, is_long: bool) -> Decimal:
        diff = (exit_price - entry) if is_long else (entry - exit_price)
        return diff * quantity


class CaseFileBuilder:
    """Builds `TradeCase` (5m path + replay), `CancelledLimit`, `ReplaySummary`, and `MarketWindow`."""

    def __init__(self, market_data: Any | None = None) -> None:
        self._market = market_data

    @staticmethod
    def has_filled_adds(plan: AiTraderPlanRecord | None) -> bool:
        return any(e.get("add") and str(e.get("status", "")).upper() == "FILLED" for e in _parse_entries(plan))

    @staticmethod
    def entry_ctx(plan: AiTraderPlanRecord | None) -> dict[str, Any] | None:
        if plan is None or not plan.entry_ctx_json:
            return None
        try:
            loaded = json.loads(plan.entry_ctx_json)
            return dict(loaded) if isinstance(loaded, Mapping) else None
        except Exception:
            return None

    async def _load_5m(self, symbol: str, from_ms: int, to_ms: int) -> list[KlineBarData]:
        if self._market is None or not hasattr(self._market, "load_klines") or to_ms <= from_ms:
            return []
        try:
            return list(await self._market.load_klines(symbol, "5m", from_ms, to_ms))
        except Exception:
            return []

    async def build(self, pos: Mapping[str, Any], plan: AiTraderPlanRecord | None) -> TradeCase:
        open_ms = dt_to_ms(pos.get("createdAt") or pos.get("created_at"))
        close_ms = dt_to_ms(pos.get("updatedAt") or pos.get("updated_at"))
        open_bar = _floor_bar(open_ms)
        close_bar = _floor_bar(close_ms)
        initial_placed = [
            _floor_bar(int(e["placedAt"]))
            for e in _parse_entries(plan)
            if not e.get("add") and e.get("placedAt") is not None
        ]
        replay_start = min(initial_placed) if initial_placed else open_bar
        bars = await self._load_5m(str(pos.get("symbol", "")), replay_start, close_bar + AFTER_LONG_MS)
        in_and_after = [b for b in bars if b.open_time >= open_bar]
        path = self._build_path(pos, plan, in_and_after, open_ms, open_bar, close_ms, close_bar)
        rep = self._replay_with_bars(pos, plan, bars, open_bar)
        return TradeCase(pos=pos, plan=plan, entry_ctx=self.entry_ctx(plan), path=path, replay=rep)

    async def replay(self, pos: Mapping[str, Any], plan: AiTraderPlanRecord | None) -> Replay | None:
        open_ms = dt_to_ms(pos.get("createdAt") or pos.get("created_at"))
        close_ms = dt_to_ms(pos.get("updatedAt") or pos.get("updated_at"))
        open_bar = _floor_bar(open_ms)
        close_bar = _floor_bar(close_ms)
        initial_placed = [
            _floor_bar(int(e["placedAt"]))
            for e in _parse_entries(plan)
            if not e.get("add") and e.get("placedAt") is not None
        ]
        replay_start = min(initial_placed) if initial_placed else open_bar
        bars = await self._load_5m(str(pos.get("symbol", "")), replay_start, close_bar + AFTER_LONG_MS)
        return self._replay_with_bars(pos, plan, bars, open_bar)

    def _replay_with_bars(
        self,
        pos: Mapping[str, Any],
        plan: AiTraderPlanRecord | None,
        bars: Sequence[KlineBarData],
        open_bar: int,
    ) -> Replay | None:
        initial = [e for e in _parse_entries(plan) if not e.get("add")]
        if initial:
            return LadderReplay.replay(pos, initial, bars, self.has_filled_adds(plan))

        entry = _dec(pos.get("entryPrice") if pos.get("entryPrice") is not None else pos.get("entry_price"))
        stop = plan.stop_loss_price if plan is not None else None
        if entry is None or stop is None:
            return None
        r = abs(entry - stop)
        if r <= 0:
            return None
        after = [b for b in bars if b.open_time > open_bar]
        if not after:
            return None

        is_long = str(pos.get("side", "LONG")).upper() == "LONG"
        fav = Decimal("0")
        adv = Decimal("0")
        hold = Decimal("0")
        for b in after:
            if b.open_time >= open_bar + DIRECTION_MS:
                break
            fav_exc = (b.high - entry) if is_long else (entry - b.low)
            adv_exc = (entry - b.low) if is_long else (b.high - entry)
            if fav_exc > fav:
                fav = fav_exc
            if adv_exc > adv:
                adv = adv_exc
            hold = (b.close - entry) if is_long else (entry - b.close)

        covered_to = after[-1].open_time + BAR_5M_MS
        span_ms = DIRECTION_MS if covered_to >= open_bar + DIRECTION_MS else max(0, covered_to - open_bar - BAR_5M_MS)
        rungs = _parse_targets(plan.take_profits_json if plan is not None else None)
        rungs.sort(key=lambda t: abs(t.price - entry))
        ctx = self.entry_ctx(plan)
        open_rate = FuturesFeeRates.MAKER if (ctx and ctx.get("orderType") == "LIMIT") else FuturesFeeRates.TAKER
        widths = tuple(
            self._walk_single(after, is_long, entry, r * w, rungs, w, open_rate)
            for w in STOP_WIDTHS
        )
        closed_pnl = _dec(pos.get("closedPnl") if pos.get("closedPnl") is not None else pos.get("closed_pnl"))
        funding = _dec(pos.get("fundingFeeTotal") if pos.get("fundingFeeTotal") is not None else pos.get("funding_fee_total")) or Decimal("0")
        opened_qty = _dec(pos.get("openedQuantity") if pos.get("openedQuantity") is not None else pos.get("opened_quantity") or pos.get("quantity"))
        actual_r = (
            ((closed_pnl + funding) / (opened_qty * r)).quantize(_Q2, rounding=ROUND_HALF_UP)
            if (closed_pnl is not None and opened_qty is not None and opened_qty > 0)
            else None
        )
        return Replay(
            actual_r=actual_r,
            fav_r=(fav / r).quantize(_Q2, rounding=ROUND_HALF_UP),
            adv_r=-(adv / r).quantize(_Q2, rounding=ROUND_HALF_UP),
            hold_r=((hold / r).quantize(_Q2, rounding=ROUND_HALF_UP) if span_ms >= DIRECTION_MS else None),
            span_ms=span_ms,
            widths=widths,
            with_adds=self.has_filled_adds(plan),
        )

    @staticmethod
    def _walk_single(
        bars: Sequence[KlineBarData],
        is_long: bool,
        entry: Decimal,
        stop_dist: Decimal,
        rungs: Sequence[TargetRung],
        width: Decimal,
        open_rate: Decimal,
    ) -> WidthOutcome:
        left = Decimal("1")
        gain = Decimal("0")
        fee = entry * open_rate
        stop_price = entry - stop_dist if is_long else entry + stop_dist
        nxt = 0
        for b in bars:
            adv_exc = (entry - b.low) if is_long else (b.high - entry)
            if adv_exc >= stop_dist:
                fee += left * stop_price * FuturesFeeRates.TAKER
                r_val = ((gain - left * stop_dist - fee) / stop_dist).quantize(_Q2, rounding=ROUND_HALF_UP)
                return WidthOutcome(width=width, outcome=Outcome.STOP if nxt == 0 else Outcome.TARGET, r=r_val)
            fav_exc = (b.high - entry) if is_long else (entry - b.low)
            while nxt < len(rungs) and fav_exc >= abs(rungs[nxt].price - entry):
                share = rungs[nxt].percent / Decimal("100")
                gain += share * abs(rungs[nxt].price - entry)
                fee += share * rungs[nxt].price * FuturesFeeRates.TAKER
                left -= share
                nxt += 1
            if left <= 0:
                r_val = ((gain - fee) / stop_dist).quantize(_Q2, rounding=ROUND_HALF_UP)
                return WidthOutcome(width=width, outcome=Outcome.TARGET, r=r_val)
        return WidthOutcome(width=width, outcome=Outcome.OPEN, r=None)

    @classmethod
    def _build_path(
        cls,
        pos: Mapping[str, Any],
        plan: AiTraderPlanRecord | None,
        bars: Sequence[KlineBarData],
        open_ms: int,
        open_bar: int,
        close_ms: int,
        close_bar: int,
    ) -> TradePath:
        if not bars:
            return TradePath()
        is_long = str(pos.get("side", "LONG")).upper() == "LONG"
        entry = _dec(pos.get("entryPrice") if pos.get("entryPrice") is not None else pos.get("entry_price"))
        exit_px = _dec(pos.get("closedPrice") if pos.get("closedPrice") is not None else pos.get("closed_price"))
        if entry is None or exit_px is None:
            return TradePath()
        stop_px = plan.stop_loss_price if plan is not None else None
        stop_dist = abs(entry - stop_px) if (stop_px is not None and abs(entry - stop_px) > 0) else None

        in_trade: list[KlineBarData] = []
        mfe_exc: Decimal | None = None
        mfe_at: int | None = None
        mae_exc: Decimal | None = None
        min_half_r: int | None = None
        min_1r: int | None = None
        first_back: int | None = None
        best_4h: Decimal | None = None
        best_after: Decimal | None = None

        for b in bars:
            if b.open_time <= close_bar:
                in_trade.append(b)
                fav_px, fav_at = cls._seen_fav(b, exit_px, is_long, open_bar, close_bar, close_ms)
                fav_exc = (fav_px - entry) if is_long else (entry - fav_px)
                adv_exc = (entry - b.low) if is_long else (b.high - entry)
                if mfe_exc is None or fav_exc > mfe_exc:
                    mfe_exc = fav_exc
                    mfe_at = fav_at
                if mae_exc is None or adv_exc > mae_exc:
                    mae_exc = adv_exc
                if stop_dist is not None:
                    mins = max(0, (fav_at - open_ms) // 60_000)
                    if min_half_r is None and fav_exc >= stop_dist * Decimal("0.5"):
                        min_half_r = mins
                    if min_1r is None and fav_exc >= stop_dist:
                        min_1r = mins
                settled = exit_px if b.open_time == close_bar else b.close
                if first_back is None and b.open_time > open_bar and ((settled < entry) if is_long else (settled > entry)):
                    first_back = b.open_time
            elif b.open_time <= close_bar + AFTER_LONG_MS:
                cand = b.high if is_long else b.low
                if b.open_time <= close_bar + AFTER_SHORT_MS:
                    best_4h = cand if best_4h is None else ((max(best_4h, cand)) if is_long else min(best_4h, cand))
                best_after = cand if best_after is None else ((max(best_after, cand)) if is_long else min(best_after, cand))

        if mfe_exc is not None and mfe_exc < 0:
            mfe_exc = None
            mfe_at = None

        covered_to = bars[-1].open_time + BAR_5M_MS
        after_ms = (
            0
            if best_after is None
            else (AFTER_LONG_MS if covered_to >= close_bar + AFTER_LONG_MS else max(0, covered_to - close_bar - BAR_5M_MS))
        )
        rungs = _parse_targets(plan.take_profits_json if plan is not None else None)
        targets_after = (
            None
            if (best_after is None or not rungs)
            else sum(1 for r in rungs if (best_after >= r.price if is_long else best_after <= r.price))
        )
        mfe_px = None if mfe_exc is None else (entry + mfe_exc if is_long else entry - mfe_exc)
        mae_px = None if mae_exc is None else (entry - mae_exc if is_long else entry + mae_exc)
        mfe_r = None if (mfe_exc is None or stop_dist is None) else (abs(mfe_exc) / stop_dist).quantize(_Q2, rounding=ROUND_HALF_UP)
        mae_r = None if (mae_exc is None or stop_dist is None) else (abs(mae_exc) / stop_dist).quantize(_Q2, rounding=ROUND_HALF_UP)
        return TradePath(
            mfe_price=mfe_px,
            mfe_at=mfe_at,
            mfe_r=mfe_r,
            mae_price=mae_px,
            mae_r=mae_r,
            min_to_half_r=min_half_r,
            min_to_1r=min_1r,
            first_back_at=first_back,
            hourly=tuple(cls.hourly_bars(in_trade)),
            best_after_4h=best_4h if after_ms >= AFTER_SHORT_MS else None,
            best_after=best_after,
            targets_after=targets_after,
            after_ms=after_ms,
        )

    @staticmethod
    def _seen_fav(
        b: KlineBarData, exit_px: Decimal, is_long: bool, open_bar: int, close_bar: int, close_ms: int
    ) -> tuple[Decimal, int]:
        first = b.open_time == open_bar
        last = b.open_time == close_bar
        if last:
            exit_better = first or ((exit_px >= b.open) if is_long else (exit_px <= b.open))
            return (exit_px, close_ms) if exit_better else (b.open, b.open_time)
        if first:
            return b.close, b.open_time + BAR_5M_MS
        return (b.high if is_long else b.low), b.open_time

    async def cancelled_limit(
        self, plan: AiTraderPlanRecord, from_ms: int, *, entry: Mapping[str, Any] | None = None
    ) -> CancelledLimit | None:
        limit = _dec(entry["limitPrice"]) if entry is not None else plan.entry_price
        stop = _dec(entry.get("stop")) if entry is not None else plan.stop_loss_price
        targets = (
            _parse_targets(entry.get("targets"))
            if entry is not None
            else _parse_targets(plan.take_profits_json)
        )
        cancelled_at = int(entry.get("closedAt") or from_ms) if entry is not None else (plan.closed_wake_time or from_ms)
        if limit is None:
            return None
        bars = await self._load_5m(plan.symbol, from_ms, from_ms + AFTER_LONG_MS)
        if not bars:
            return None

        is_long = plan.side.upper() == "LONG"
        cross_idx = 0
        while cross_idx < len(bars) and not LadderReplay.crosses(bars[cross_idx], limit, is_long):
            cross_idx += 1
        if cross_idx == len(bars):
            best = max(b.high for b in bars) if is_long else min(b.low for b in bars)
            hit_cnt = sum(1 for r in targets if (best >= r.price if is_long else best <= r.price))
            return CancelledLimit(
                plan=plan,
                entry=entry,
                limit=limit,
                stop=stop,
                targets=tuple(targets),
                cancelled_at=cancelled_at,
                crossed_at=None,
                end=CancelledEnd.NOT_CROSSED,
                reached_targets=hit_cnt,
            )

        sorted_rungs = sorted(targets, key=lambda r: abs(r.price - limit))
        hit = 0
        left = Decimal("100")
        stopped = False
        for i in range(cross_idx, len(bars)):
            if left <= 0 or stopped:
                break
            b = bars[i]
            if stop is not None and ((b.low <= stop) if is_long else (b.high >= stop)):
                stopped = True
                break
            while i > cross_idx and hit < len(sorted_rungs):
                tp = sorted_rungs[hit]
                if (b.high >= tp.price) if is_long else (b.low <= tp.price):
                    left -= tp.percent
                    hit += 1
                else:
                    break
        end = CancelledEnd.STOPPED if stopped else (CancelledEnd.TARGETS_DONE if left <= 0 else CancelledEnd.UNDECIDED)
        return CancelledLimit(
            plan=plan,
            entry=entry,
            limit=limit,
            stop=stop,
            targets=tuple(targets),
            cancelled_at=cancelled_at,
            crossed_at=bars[cross_idx].open_time,
            end=end,
            reached_targets=hit,
        )

    async def market(self, symbol: str, from_ms: int, to_ms: int) -> MarketWindow | None:
        bars = await self._load_5m(symbol, from_ms, to_ms)
        if not bars:
            return None
        hi = max(bars, key=lambda b: b.high)
        lo = min(bars, key=lambda b: b.low)
        return MarketWindow(
            symbol=symbol,
            from_ms=bars[0].open_time,
            to_ms=bars[-1].open_time + BAR_5M_MS,
            open=bars[0].open,
            high=hi.high,
            high_at=hi.open_time,
            low=lo.low,
            low_at=lo.open_time,
            close=bars[-1].close,
        )

    @staticmethod
    def summarize(replays: Sequence[Replay]) -> ReplaySummary:
        tallies: list[WidthTally] = []
        for idx, width in enumerate(STOP_WIDTHS):
            t_cnt = s_cnt = o_cnt = 0
            r_sum = Decimal("0")
            for rep in replays:
                wo = rep.widths[idx]
                if wo.outcome == Outcome.TARGET:
                    t_cnt += 1
                elif wo.outcome == Outcome.STOP:
                    s_cnt += 1
                else:
                    o_cnt += 1
                if wo.r is not None:
                    r_sum += wo.r
            tallies.append(WidthTally(width=width, target=t_cnt, stop=s_cnt, open=o_cnt, r=r_sum))
        managed = [r for r in replays if r.actual_r is not None and r.untouched().r is not None]
        return ReplaySummary(
            trades=len(replays),
            widths=tuple(tallies),
            managed=len(managed),
            actual_r=sum((r.actual_r or Decimal("0") for r in managed), Decimal("0")),
            untouched_r=sum((r.untouched().r or Decimal("0") for r in managed), Decimal("0")),
            with_adds=sum(1 for r in managed if r.with_adds),
        )

    @staticmethod
    def groups(cases: Sequence[TradeCase]) -> list[SetupGroup]:
        by_play: dict[str, list[TradeCase]] = {}
        for c in cases:
            by_play.setdefault(c.play_type or "", []).append(c)
        out: list[SetupGroup] = []
        for k, grp in by_play.items():
            wins = sum(1 for c in grp if c.win)
            net = sum((c.net or Decimal("0") for c in grp), Decimal("0"))
            out.append(SetupGroup(play_type=k or None, trades=tuple(grp), wins=wins, net=net))
        out.sort(key=lambda g: (0 if len(g.trades) >= 2 else 1, -abs(g.net)))
        return out

    @staticmethod
    def hourly_bars(bars: Sequence[KlineBarData]) -> list[KlineBarData]:
        out: list[KlineBarData] = []
        cur_hour = -1
        o = h = lo = c = Decimal("0")
        close_t = 0
        sym = ""
        for b in bars:
            sym = b.symbol
            hour = _floor_bar(b.open_time, HOUR_MS)
            if hour != cur_hour:
                if cur_hour >= 0:
                    out.append(KlineBarData(symbol=sym, interval="1h", open_time=cur_hour, close_time=close_t, open=o, high=h, low=lo, close=c, volume=Decimal("0")))
                cur_hour = hour
                o, h, lo = b.open, b.high, b.low
            else:
                h = max(h, b.high)
                lo = min(lo, b.low)
            c = b.close
            close_t = b.close_time
        if cur_hour >= 0:
            out.append(KlineBarData(symbol=sym, interval="1h", open_time=cur_hour, close_time=close_t, open=o, high=h, low=lo, close=c, volume=Decimal("0")))
        return out


class CaseFileRenderer:
    """Renders per-trade fact sheet text using `reviewer.label.case*` prompts."""

    def __init__(self, prompts: PromptCatalogProtocol | None = None) -> None:
        self._prompts = prompts or get_default_prompt_catalog()

    def guide(self, lang: AgentLang) -> str:
        return self._prompts.get(lang, "reviewer.label.caseGuide")

    def render(self, c: TradeCase, lang: AgentLang) -> str:
        none = self._prompts.get(lang, "reviewer.label.none")
        p = c.path
        lines: list[str] = [self._trade_line(c.pos, c.plan, lang) + (self._prompts.get(lang, "reviewer.label.caseWithAdds") if CaseFileBuilder.has_filled_adds(c.plan) else "")]
        entries_str = self._entries_line(c.plan, lang)
        if entries_str:
            lines.append(entries_str.rstrip("\n"))
        lines.append(
            self._prompts.get(
                lang,
                "reviewer.label.casePath",
                {
                    "mfe": none if p.mfe_price is None else _price_str(p.mfe_price),
                    "mfeAt": none if p.mfe_at is None else _hm(p.mfe_at),
                    "mfeR": none if p.mfe_r is None else f"{_signed_str(p.mfe_r)}R",
                    "mae": none if p.mae_price is None else _price_str(p.mae_price),
                    "maeR": none if p.mae_r is None else f"{_signed_str(-p.mae_r)}R",
                    "tHalf": none if p.min_to_half_r is None else str(p.min_to_half_r),
                    "t1": none if p.min_to_1r is None else str(p.min_to_1r),
                    "firstBack": none if p.first_back_at is None else _hm(p.first_back_at),
                    "after": self._after_exit(p, c.pos, c.plan, lang),
                },
            )
        )
        if c.replay is not None:
            lines.append(self.replay_line(c.replay, p.after_ms, lang))
        if p.hourly:
            subset = p.hourly[-MAX_HOURLY:]
            prefix = "… " if len(subset) < len(p.hourly) else ""
            closes = prefix + " ".join(_price_str(b.close) for b in subset)
            lines.append(self._prompts.get(lang, "reviewer.label.caseHourly", {"closes": closes}))
        if c.plan is None:
            lines.append(self._prompts.get(lang, "reviewer.label.caseNoPlan"))
        else:
            lines.append(
                self._prompts.get(
                    lang,
                    "reviewer.label.casePlan",
                    {
                        "signals": c.plan.signals_used or "—",
                        "invalidation": c.plan.invalidation_condition or "—",
                        "revisions": self._revisions(c.plan.revisions_json, lang, none),
                    },
                )
            )
        if c.entry_ctx is not None:
            lines.append(self._ctx_line(c.entry_ctx, c.pos, lang))
        return "\n".join(lines) + "\n"

    def targets_text(self, rungs: Sequence[TargetRung], lang: AgentLang) -> str:
        if not rungs:
            return self._prompts.get(lang, "reviewer.label.none")
        return ", ".join(f"{_plain(r.price)}({_plain(r.percent)}%)" for r in rungs)

    def _after_exit(
        self, p: TradePath, pos: Mapping[str, Any], plan: AiTraderPlanRecord | None, lang: AgentLang
    ) -> str:
        if p.after_ms <= 0:
            return self._prompts.get(lang, "reviewer.label.caseAfterNone")
        none = self._prompts.get(lang, "reviewer.label.none")
        key = "reviewer.label.caseAfterFull" if p.after_ms >= AFTER_LONG_MS else "reviewer.label.caseAfterPartial"
        rungs = _parse_targets(plan.take_profits_json if plan is not None else None)
        if not rungs:
            targets_str = self._prompts.get(lang, "reviewer.label.caseNoTarget")
        else:
            targets_str = self._prompts.get(
                lang,
                "reviewer.label.caseTargetsAfter",
                {"hit": p.targets_after or 0, "total": len(rungs)},
            )
        return self._prompts.get(
            lang,
            key,
            {
                "best4": none if p.best_after_4h is None else _price_str(p.best_after_4h),
                "best": none if p.best_after is None else _price_str(p.best_after),
                "gap4": self._beyond_exit(p.best_after_4h, pos, none),
                "gap": self._beyond_exit(p.best_after, pos, none),
                "targets": targets_str,
                "span": humanize_duration(self._prompts, p.after_ms, lang),
            },
        )

    @staticmethod
    def _beyond_exit(best: Decimal | None, pos: Mapping[str, Any], none: str) -> str:
        exit_px = _dec(pos.get("closedPrice") if pos.get("closedPrice") is not None else pos.get("closed_price"))
        if best is None or exit_px is None:
            return none
        is_long = str(pos.get("side", "LONG")).upper() == "LONG"
        gap = (best - exit_px) if is_long else (exit_px - best)
        sc = _price_scale(exit_px)
        return _signed_str(gap.quantize(Decimal(10) ** (-sc), rounding=ROUND_HALF_UP))

    def replay_line(self, r: Replay, after_ms: int, lang: AgentLang) -> str:
        none = self._prompts.get(lang, "reviewer.label.none")
        widths: list[str] = []
        for w in r.widths:
            if w.outcome == Outcome.TARGET:
                out_str = self._prompts.get(lang, "reviewer.label.replayTarget", {"r": f"{_signed_str(w.r)}R"})
            elif w.outcome == Outcome.STOP:
                out_str = self._prompts.get(lang, "reviewer.label.replayStop", {"r": f"{_signed_str(w.r)}R"})
            else:
                out_str = self._prompts.get(lang, "reviewer.label.replayOpen")
            if w.width == Decimal("1"):
                widths.append(self._prompts.get(lang, "reviewer.label.replayOriginal", {"outcome": out_str}))
            else:
                widths.append(
                    self._prompts.get(
                        lang,
                        "reviewer.label.replayWidth",
                        {"width": _plain(w.width), "outcome": out_str},
                    )
                )
        any_open = any(w.outcome == Outcome.OPEN for w in r.widths)
        if after_ms >= AFTER_LONG_MS or not any_open:
            walked = ""
        elif after_ms == 0:
            walked = self._prompts.get(lang, "reviewer.label.replayWalkedNone")
        else:
            walked = self._prompts.get(
                lang, "reviewer.label.replayWalked", {"span": humanize_duration(self._prompts, after_ms, lang)}
            )
        span_text = (
            humanize_duration(self._prompts, r.span_ms, lang)
            if r.span_ms < DIRECTION_MS
            else self._prompts.get(lang, "reviewer.label.replaySpanFull")
        )
        return self._prompts.get(
            lang,
            "reviewer.label.caseReplay",
            {
                "actual": none if r.actual_r is None else f"{_signed_str(r.actual_r)}R",
                "span": span_text,
                "fav": none if r.fav_r is None else f"{_signed_str(r.fav_r)}R",
                "adv": none if r.adv_r is None else f"{_signed_str(r.adv_r)}R",
                "hold": self._prompts.get(lang, "reviewer.label.replayHoldShort")
                if r.hold_r is None
                else f"{_signed_str(r.hold_r)}R",
                "widths": self._prompts.get(lang, "reviewer.label.replaySep").join(widths),
                "walked": walked,
            },
        )

    def _trade_line(self, pos: Mapping[str, Any], plan: AiTraderPlanRecord | None, lang: AgentLang) -> str:
        none = self._prompts.get(lang, "reviewer.label.none")
        opened = dt_to_ms(pos.get("createdAt") or pos.get("created_at"))
        closed = dt_to_ms(pos.get("updatedAt") or pos.get("updated_at"))
        entry = _dec(pos.get("entryPrice") if pos.get("entryPrice") is not None else pos.get("entry_price"))
        exit_px = _dec(pos.get("closedPrice") if pos.get("closedPrice") is not None else pos.get("closed_price"))
        pnl = _dec(pos.get("closedPnl") if pos.get("closedPnl") is not None else pos.get("closed_pnl"))
        funding = _dec(pos.get("fundingFeeTotal") if pos.get("fundingFeeTotal") is not None else pos.get("funding_fee_total"))
        key = infer_close_manner(pos)
        manner = self._prompts.find(lang, f"reviewer.label.closeManner.{key}") or key
        rungs = _parse_targets(plan.take_profits_json if plan is not None else None)
        return self._prompts.get(
            lang,
            "reviewer.label.caseTrade",
            {
                "id": pos.get("id"),
                "symbol": pos.get("symbol", ""),
                "side": pos.get("side", ""),
                "opened": format_sgt_short(opened),
                "closed": format_sgt_short(closed),
                "held": humanize_duration(self._prompts, max(0, closed - opened), lang),
                "entry": _price_str(entry),
                "stop": none if (plan is None or plan.stop_loss_price is None) else _price_str(plan.stop_loss_price),
                "target": self.targets_text(rungs, lang),
                "exit": _price_str(exit_px),
                "manner": manner,
                "pnl": _signed_str(pnl),
                "funding": none if funding is None else _signed_str(funding),
            },
        )

    def _entries_line(self, plan: AiTraderPlanRecord | None, lang: AgentLang) -> str:
        entries = _parse_entries(plan)
        if not entries or (len(entries) == 1 and str(entries[0].get("status", "")).upper() == "FILLED"):
            return ""
        rows: list[str] = []
        planned = Decimal("0")
        filled = Decimal("0")
        for e in entries:
            qty = _dec(e.get("quantity")) or Decimal("0")
            planned += qty
            st = str(e.get("status", "")).upper()
            if st == "FILLED":
                filled += qty
                state = self._prompts.get(
                    lang,
                    "reviewer.label.entryFilled",
                    {"price": _price_str(_dec(e.get("filledPrice"))), "time": format_sgt_short(int(e.get("closedAt") or 0))},
                )
            elif st == "CANCELLED":
                state = self._prompts.get(
                    lang,
                    "reviewer.label.entryCancelled",
                    {
                        "time": format_sgt_short(int(e.get("closedAt") or 0)),
                        "reason": str(e.get("reason") or self._prompts.find(lang, "trader.cancelReason.unknown") or "unknown"),
                    },
                )
            elif st == "UNKNOWN":
                state = self._prompts.get(lang, "reviewer.label.entryUnknown")
            else:
                state = self._prompts.get(lang, "reviewer.label.entryPending")
            lp = _dec(e.get("limitPrice"))
            price_text = self._prompts.get(lang, "reviewer.label.entryMarket") if lp is None else _price_str(lp)
            add_tag = self._prompts.get(lang, "reviewer.label.entryAdd") if e.get("add") else ""
            rows.append(
                self._prompts.get(
                    lang,
                    "reviewer.label.entryRow",
                    {"price": price_text, "qty": _plain(qty), "add": add_tag, "state": state},
                )
            )
        return (
            self._prompts.get(
                lang,
                "reviewer.label.caseEntries",
                {"entries": " / ".join(rows), "planned": _plain(planned), "filled": _plain(filled)},
            )
            + "\n"
        )

    def _ctx_line(self, ctx: Mapping[str, Any], pos: Mapping[str, Any], lang: AgentLang) -> str:
        none = self._prompts.get(lang, "reviewer.label.none")
        opened = dt_to_ms(pos.get("createdAt") or pos.get("created_at"))
        placed_at = ctx.get("placedAt")
        pending_str = ""
        if ctx.get("orderType") == "LIMIT" and placed_at is not None:
            pending_ms = opened - int(placed_at)
            if pending_ms >= 0:
                pending_str = self._prompts.get(
                    lang, "reviewer.label.casePending", {"held": humanize_duration(self._prompts, pending_ms, lang)}
                )
        return self._prompts.get(
            lang,
            "reviewer.label.caseCtx",
            {
                "pending": pending_str,
                "adx": self._ctx_val(ctx, "adx1h", none),
                "bollBw": self._ctx_val(ctx, "bollBw1h", none),
                "atr": self._ctx_val(ctx, "atr1h", none),
                "stopAtr": self._ctx_val(ctx, "stopAtr", none),
                "stopPct": self._ctx_val(ctx, "stopPct", none),
                "eventMin": self._ctx_val(ctx, "eventMin", none),
                "eventTitle": self._ctx_val(ctx, "eventTitle", ""),
                "hour": self._ctx_val(ctx, "hourBj", none),
                "funding": self._ctx_val(ctx, "funding", none),
                "orderType": self._ctx_val(ctx, "orderType", none),
                "leverage": self._ctx_val(ctx, "leverage", none),
            },
        )

    @staticmethod
    def _ctx_val(ctx: Mapping[str, Any], key: str, default: str) -> str:
        val = ctx.get(key)
        if val is None:
            return default
        if isinstance(val, (Decimal, int, float)) and not isinstance(val, bool):
            d = _dec(val)
            return _plain(d) if d is not None else default
        return str(val)

    def _revisions(self, raw_json: str | None, lang: AgentLang, none: str) -> str:
        if not raw_json or not raw_json.strip():
            return none
        try:
            arr = json.loads(raw_json)
        except Exception:
            return none
        if not isinstance(arr, list) or not arr:
            return none
        parts: list[str] = []
        for r in arr:
            if not isinstance(r, Mapping):
                continue
            reason = str(r.get("reason") or "")
            if len(reason) > 60:
                reason = reason[:60] + "…"
            parts.append(
                self._prompts.get(
                    lang,
                    "reviewer.label.caseRevision",
                    {"type": str(r.get("type") or ""), "change": str(r.get("change") or ""), "reason": reason},
                )
            )
        return "；".join(parts) if parts else none
