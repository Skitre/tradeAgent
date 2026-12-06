"""Trader Sentinels & Event Listeners: Volatility, Watch, PresetExecutor, TradeEvent, EquityDrop."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from typing import Any

from wiib_agent.devices.protocols import (
    DefaultUserLangResolver,
    KlineBarData,
    KlineClosedEventData,
    PromptCatalogProtocol,
    SimTradeClientProtocol,
    UserLangResolverProtocol,
    decimal_str,
    dumps_json,
    format_sgt_short,
    get_default_prompt_catalog,
    now_ms,
)
from wiib_agent.trader.models import (
    ACTION_CLOSE,
    ACTION_MOVE_STOP,
    DECISION_STATUS_ERROR,
    DECISION_STATUS_OK,
    KIND_ALERT,
    KIND_DRAWDOWN,
    KIND_EVENT,
    KIND_PRESET,
    KIND_WATCH,
    PLAN_STATUS_LIVE,
    STATUS_RUNNING,
    WATCH_AT_TIME,
    WATCH_CLOSE_ABOVE,
    WATCH_CLOSE_BELOW,
    WATCH_TOUCH_ABOVE,
    WATCH_TOUCH_BELOW,
    AiTraderDecisionRecord,
    AiTraderRecord,
    AiTraderWatchRecord,
    WakeIntervals,
    WakeWindow,
)
from wiib_agent.trader.store import TraderRepository
from wiib_common.enums import AgentLang
from wiib_common.market.symbols import TradeFilterDefaults
from wiib_common.redis_client import RedisClient
from wiib_common.schemas import TradeEvent

logger = logging.getLogger(__name__)


# ==================== Trigger Events ====================


@dataclass(frozen=True)
class AlertTrigger:
    symbol: str
    amplitude_pct: Decimal
    price: Decimal
    direction: str  # UP | DOWN | FLAT
    fired_at: int

    @property
    def kind(self) -> str:
        return KIND_ALERT


@dataclass(frozen=True)
class WatchTrigger:
    watch: AiTraderWatchRecord
    price: Decimal
    fired_at: int

    @property
    def kind(self) -> str:
        return KIND_WATCH

    @property
    def symbol(self) -> str | None:
        return self.watch.for_symbol


@dataclass(frozen=True)
class EventTrigger:
    event: TradeEvent

    @property
    def kind(self) -> str:
        return KIND_EVENT

    @property
    def symbol(self) -> str | None:
        return self.event.symbol


@dataclass(frozen=True)
class EquityDropTrigger:
    peak: Decimal
    peak_at: int | None
    equity: Decimal
    drop_pct: Decimal
    threshold_pct: Decimal
    fired_at: int

    @property
    def kind(self) -> str:
        return KIND_DRAWDOWN

    @property
    def symbol(self) -> str | None:
        return None


WakeTrigger = AlertTrigger | WatchTrigger | EventTrigger | EquityDropTrigger
TriggerCallback = Callable[[int, WakeTrigger], Any]


async def _fire_callback(cb: TriggerCallback | None, trader_id: int, trigger: WakeTrigger) -> None:
    if cb is None:
        return
    res = cb(trader_id, trigger)
    if asyncio.iscoroutine(res):
        await res


# ==================== 1. VolatilitySentinel ====================


class PriceWindow:
    """5-minute rolling high/low price window with 1s sampling."""

    WINDOW_MS = 5 * 60_000

    def __init__(self) -> None:
        self._ticks: deque[tuple[int, Decimal]] = deque()

    def add(self, at_ms: int, price: Decimal) -> None:
        self._ticks.append((at_ms, price))
        cutoff = at_ms - self.WINDOW_MS
        while self._ticks and self._ticks[0][0] < cutoff:
            self._ticks.popleft()

    def amplitude_pct(self) -> Decimal:
        if len(self._ticks) < 2:
            return Decimal("0")
        prices = [p for _, p in self._ticks]
        lo = min(prices)
        hi = max(prices)
        if lo <= 0:
            return Decimal("0")
        return ((hi - lo) * Decimal("100") / lo).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

    def direction(self) -> str:
        if len(self._ticks) < 2:
            return "FLAT"
        first = self._ticks[0][1]
        last = self._ticks[-1][1]
        if last > first:
            return "UP"
        if last < first:
            return "DOWN"
        return "FLAT"


class _VolatilityIncident:
    """Edge-triggered incident tracking which traders have not yet been woken in the current swing."""

    def __init__(self, candidates: list[tuple[AiTraderRecord, Decimal]]) -> None:
        self._pending = list(candidates)

    def due(self, amplitude_pct: Decimal) -> list[AiTraderRecord]:
        fired: list[AiTraderRecord] = []
        remaining: list[tuple[AiTraderRecord, Decimal]] = []
        for trader, threshold in self._pending:
            if amplitude_pct >= threshold:
                fired.append(trader)
            else:
                remaining.append((trader, threshold))
        self._pending = remaining
        return fired

    def pending_ids(self) -> list[int]:
        return [t.id for t, _ in self._pending]


class VolatilitySentinel:
    """Subscribes to `feed:price` mark-price ticks and fires edge-triggered `ALERT` wakes.

    Exact 5m base thresholds:
    - BTCUSDT, BNBUSDT: 0.6%
    - ETHUSDT: 0.7%
    - SOLUSDT, DOGEUSDT, XRPUSDT: 0.9%
    - HYPEUSDT: 1.2%
    - ZECUSDT: 1.6%
    Multiplied by `trader.alert_threshold_mult` (>= 1.0); rearms when amplitude drops below `0.8 * base`.
    Only wakes traders currently holding a position or pending order in that symbol.
    """

    BASE_THRESHOLD_PCT: dict[str, Decimal] = {
        "BTCUSDT": Decimal("0.6"),
        "BNBUSDT": Decimal("0.6"),
        "ETHUSDT": Decimal("0.7"),
        "SOLUSDT": Decimal("0.9"),
        "DOGEUSDT": Decimal("0.9"),
        "XRPUSDT": Decimal("0.9"),
        "HYPEUSDT": Decimal("1.2"),
        "ZECUSDT": Decimal("1.6"),
    }
    WINDOW_MS = PriceWindow.WINDOW_MS
    SAMPLE_INTERVAL_MS = 1_000
    REARM_RATIO = Decimal("0.8")

    def __init__(
        self,
        repo: TraderRepository,
        sim_client: SimTradeClientProtocol,
        on_trigger: TriggerCallback | None = None,
    ) -> None:
        self._repo = repo
        self._sim = sim_client
        self._on_trigger = on_trigger
        self._windows: dict[str, PriceWindow] = {}
        self._last_sample_at: dict[str, int] = {}
        self._incidents: dict[str, _VolatilityIncident] = {}
        self.alerting = True

    @classmethod
    def effective_threshold(cls, symbol: str, mult: Decimal | None) -> Decimal:
        base = cls.BASE_THRESHOLD_PCT[symbol]
        m = Decimal("1.0") if (mult is None or mult < Decimal("1.0")) else mult
        return base * m

    async def on_price_tick(self, symbol: str, price: Decimal, at_ms: int | None = None) -> list[AlertTrigger]:
        ts = now_ms() if at_ms is None else at_ms
        sym = symbol.upper()
        base = self.BASE_THRESHOLD_PCT.get(sym)
        if base is None:
            return []

        last = self._last_sample_at.get(sym)
        if last is not None and ts - last < self.SAMPLE_INTERVAL_MS:
            return []
        self._last_sample_at[sym] = ts

        window = self._windows.setdefault(sym, PriceWindow())
        window.add(ts, price)
        amp = window.amplitude_pct()

        if amp < base * self.REARM_RATIO:
            self._incidents.pop(sym, None)
            return []

        if amp < base or not self.alerting:
            return []

        direction = window.direction()
        incident = self._incidents.get(sym)
        if incident is None:
            incident = await self._build_incident(sym)
            self._incidents[sym] = incident

        fired_triggers: list[AlertTrigger] = []
        for trader in incident.due(amp):
            if await self._engaged(trader, sym):
                trigger = AlertTrigger(
                    symbol=sym,
                    amplitude_pct=amp,
                    price=price,
                    direction=direction,
                    fired_at=ts,
                )
                fired_triggers.append(trigger)
                await _fire_callback(self._on_trigger, trader.id, trigger)
        return fired_triggers

    async def _build_incident(self, symbol: str) -> _VolatilityIncident:
        running = await self._repo.list_by_status([STATUS_RUNNING])
        candidates: list[tuple[AiTraderRecord, Decimal]] = []
        for t in running:
            if not t.alert_enabled:
                continue
            if symbol not in t.symbol_list:
                continue
            candidates.append((t, self.effective_threshold(symbol, t.alert_threshold_mult)))
        return _VolatilityIncident(candidates)

    async def _engaged(self, trader: AiTraderRecord, symbol: str) -> bool:
        if trader.sim_user_id is None:
            return False
        try:
            positions = await self._sim.get_all_positions(trader.sim_user_id)
            if any(str(p.get("symbol", "")).upper() == symbol for p in positions):
                return True
            pending = await self._sim.get_pending_orders(trader.sim_user_id, symbol)
            return bool(pending)
        except Exception as exc:
            logger.warning("[VolatilitySentinel] engaged check failed traderId=%s: %s", trader.id, exc)
            return False

    async def on_pubsub_message(self, payload: str | Mapping[str, Any], at_ms: int | None = None) -> list[AlertTrigger]:
        tick = parse_mark_price_tick(payload)
        if tick is None:
            return []
        return await self.on_price_tick(tick[0], tick[1], at_ms=at_ms)


def parse_mark_price_tick(payload: str | Mapping[str, Any]) -> tuple[str, Decimal] | None:
    """Parse `feed:price` Redis Pub/Sub payload (`type=markprice`, `symbol`, `price`)."""
    try:
        data = json.loads(payload) if isinstance(payload, str) else dict(payload)
    except Exception:
        return None
    if str(data.get("type", "")).lower() not in ("", "markprice", "mark_price"):
        return None
    sym = data.get("symbol") or data.get("s")
    raw_px = data.get("price") or data.get("mp") or data.get("p")
    if not sym or raw_px is None:
        return None
    try:
        px = Decimal(str(raw_px))
        return (str(sym).upper(), px) if px > 0 else None
    except Exception:
        return None


# ==================== 2. PresetExecutor ====================


class PresetExecutor:
    """Executes watch action presets (`MOVE_STOP`, `CLOSE`, `CANCEL_ORDER`) directly via `sim`
    without calling the LLM, records a `PRESET` decision row and plan revision.

    Returns `wake = True` when the action is `CLOSE` or fails/unknown; returns `False` on
    successful `MOVE_STOP` or `CANCEL_ORDER`.
    """

    def __init__(
        self,
        repo: TraderRepository,
        sim_client: SimTradeClientProtocol,
        prompts: PromptCatalogProtocol | None = None,
        lang_resolver: UserLangResolverProtocol | None = None,
        *,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        self._repo = repo
        self._sim = sim_client
        self._prompts = prompts or get_default_prompt_catalog()
        self._lang_resolver = lang_resolver or DefaultUserLangResolver()
        self._clock_ms = clock_ms
        self._in_flight: dict[int, set[asyncio.Task[bool]]] = {}
        self._locks: dict[int, asyncio.Lock] = {}

    def _lock_for(self, trader_id: int) -> asyncio.Lock:
        return self._locks.setdefault(trader_id, asyncio.Lock())

    def is_busy(self, trader_id: int) -> bool:
        tasks = self._in_flight.get(trader_id)
        return bool(tasks)

    async def await_idle(self, trader_id: int) -> None:
        tasks = list(self._in_flight.get(trader_id, ()))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def execute(self, watch: AiTraderWatchRecord, price: Decimal, at_ms: int) -> bool:
        """Execute preset action synchronously under per-trader lock; returns whether to wake LLM."""
        async with self._lock_for(watch.trader_id):
            trader = await self._repo.get_trader(watch.trader_id)
            if trader is None or trader.sim_user_id is None:
                return False
            lang = await self._lang_resolver.of(trader.user_id)
            action = watch.parsed_action() or {}
            action_type = str(action.get("type", "")).upper()

            try:
                if action_type == ACTION_MOVE_STOP:
                    ok, text = await self._move_stop(trader, watch, action, lang)
                elif action_type == ACTION_CLOSE:
                    ok, text = await self._close(trader, watch, action, lang)
                else:
                    ok, text = await self._cancel_order(trader, watch, action, lang)
            except Exception as exc:
                logger.warning("[PresetExecutor] failed traderId=%s watchId=%s: %s", trader.id, watch.id, exc)
                ok = False
                text = str(exc)

            watch.action_ok = ok
            watch.action_result = text
            await self._repo.record_watch_action(watch.id, ok, text)
            await self._insert_timeline(trader, watch, action, price, at_ms, ok, text, lang)
            return (not ok) or (action_type == ACTION_CLOSE)

    def submit(self, watch: AiTraderWatchRecord, price: Decimal, at_ms: int) -> asyncio.Task[bool]:
        bucket = self._in_flight.setdefault(watch.trader_id, set())
        task = asyncio.create_task(self.execute(watch, price, at_ms))
        bucket.add(task)
        task.add_done_callback(lambda t: bucket.discard(t))
        return task

    async def _find_position(self, trader: AiTraderRecord, position_id: int) -> dict[str, Any] | None:
        assert trader.sim_user_id is not None
        positions = await self._sim.get_all_positions(trader.sim_user_id)
        for p in positions:
            if int(p.get("id", -1)) == position_id:
                return p
        return None

    async def _move_stop(
        self, trader: AiTraderRecord, watch: AiTraderWatchRecord, action: dict[str, Any], lang: AgentLang
    ) -> tuple[bool, str]:
        assert trader.sim_user_id is not None
        pos_id = int(action.get("positionId", 0))
        pos = await self._find_position(trader, pos_id)
        if pos is None:
            return False, self._prompts.get(lang, "trader.preset.positionGone")

        stop_price = Decimal(str(action["stopLossPrice"]))
        side = str(pos.get("side", "LONG")).upper()
        mark_px = Decimal(str(pos.get("markPrice") or pos.get("entryPrice") or "0"))
        if mark_px > 0:
            if side == "LONG" and stop_price >= mark_px:
                return False, self._prompts.get(
                    lang,
                    "trader.preset.stopWrongSide",
                    {"stop": decimal_str(stop_price), "mark": decimal_str(mark_px)},
                )
            if side == "SHORT" and stop_price <= mark_px:
                return False, self._prompts.get(
                    lang,
                    "trader.preset.stopWrongSide",
                    {"stop": decimal_str(stop_price), "mark": decimal_str(mark_px)},
                )

        # Must not loosen the tightest existing stop loss (preset only reduces risk)
        cur_stops = pos.get("stopLosses") or []
        cur_stop: Decimal | None = None
        if cur_stops and isinstance(cur_stops, list):
            stop_prices = [
                Decimal(str(item["price"]))
                for item in cur_stops
                if isinstance(item, dict) and item.get("price") is not None
            ]
            if stop_prices:
                cur_stop = max(stop_prices) if side == "LONG" else min(stop_prices)
        elif pos.get("stopLossPrice") is not None:
            cur_stop = Decimal(str(pos["stopLossPrice"]))

        if cur_stop is not None and (
            (side == "LONG" and stop_price < cur_stop) or (side == "SHORT" and stop_price > cur_stop)
        ):
            return False, self._prompts.get(
                lang,
                "trader.preset.stopLooser",
                {"stop": decimal_str(stop_price), "current": decimal_str(cur_stop)},
            )

        qty = Decimal(str(pos.get("quantity", "0")))
        await self._sim.set_stop_loss(
            trader.sim_user_id,
            pos_id,
            [{"price": float(stop_price), "quantity": float(qty)}],
        )
        from_txt = self._prompts.get(lang, "trader.revise.none") if cur_stop is None else decimal_str(cur_stop)
        await self._append_revision(
            trader,
            str(pos.get("symbol", watch.symbol)),
            side,
            self._prompts.get(lang, "trader.revise.presetMoveStop"),
            f"{from_txt}→{decimal_str(stop_price)}",
            watch.note,
        )
        return True, self._prompts.get(
            lang,
            "trader.preset.movedStop",
            {
                "symbol": pos.get("symbol", watch.symbol),
                "side": side,
                "from": from_txt,
                "to": decimal_str(stop_price),
            },
        )

    async def _close(
        self, trader: AiTraderRecord, watch: AiTraderWatchRecord, action: dict[str, Any], lang: AgentLang
    ) -> tuple[bool, str]:
        assert trader.sim_user_id is not None
        pos_id = int(action.get("positionId", 0))
        pos = await self._find_position(trader, pos_id)
        if pos is None:
            return False, self._prompts.get(lang, "trader.preset.positionGone")

        close_pct = Decimal(str(action.get("closePercent", "100")))
        pos_qty = Decimal(str(pos.get("quantity", "0")))
        symbol = str(pos.get("symbol", watch.symbol)).upper()
        if close_pct >= Decimal("100"):
            qty = pos_qty
        else:
            raw_qty = pos_qty * close_pct / Decimal("100")
            flt = TradeFilterDefaults.futures(symbol)
            if flt is not None and flt.step_size > 0:
                units = (raw_qty / flt.step_size).to_integral_value(rounding=ROUND_DOWN)
                qty = units * flt.step_size
            else:
                qty = raw_qty.quantize(Decimal("0.00000001"), rounding=ROUND_DOWN)
            if qty <= 0:
                qty = pos_qty
        resp = await self._sim.close_position(
            trader.sim_user_id,
            {
                "positionId": pos_id,
                "quantity": float(qty),
                "orderType": "MARKET",
                "clientRequestId": str(uuid.uuid4()),
            },
        )
        filled_px = Decimal(str(resp.get("filledPrice") or pos.get("markPrice") or "0"))
        side = str(pos.get("side", "LONG")).upper()
        await self._append_revision(
            trader,
            str(pos.get("symbol", watch.symbol)),
            side,
            self._prompts.get(lang, "trader.revise.presetClose"),
            decimal_str(qty),
            watch.note,
        )
        if qty >= pos_qty:
            live_plan = await self._repo.get_live_plan(trader.id, trader.round_no, str(pos.get("symbol", watch.symbol)), side)
            if live_plan is not None:
                await self._repo.close_plan(live_plan.id, self._clock_ms(), position_id=pos_id)
        return True, self._prompts.get(
            lang,
            "trader.preset.closed",
            {
                "symbol": pos.get("symbol", watch.symbol),
                "side": side,
                "qty": decimal_str(qty),
                "price": decimal_str(filled_px),
            },
        )

    async def _cancel_order(
        self, trader: AiTraderRecord, watch: AiTraderWatchRecord, action: dict[str, Any], lang: AgentLang
    ) -> tuple[bool, str]:
        assert trader.sim_user_id is not None
        order_id = int(action.get("orderId", 0))
        await self._sim.cancel_order(trader.sim_user_id, order_id)
        return True, self._prompts.get(
            lang,
            "trader.preset.cancelled",
            {
                "symbol": action.get("symbol", watch.symbol),
                "side": action.get("side", ""),
                "orderId": order_id,
            },
        )

    async def _append_revision(
        self, trader: AiTraderRecord, symbol: str, side: str, rev_type: str, change: str, reason: str
    ) -> None:
        plan = await self._repo.get_live_plan(trader.id, trader.round_no, symbol, side)
        if plan is not None:
            await self._repo.append_plan_revision(plan.id, self._clock_ms(), rev_type, change, reason)

    async def _insert_timeline(
        self,
        trader: AiTraderRecord,
        watch: AiTraderWatchRecord,
        action: dict[str, Any],
        price: Decimal,
        at_ms: int,
        ok: bool,
        text: str,
        lang: AgentLang,
    ) -> None:
        detail = f"{watch.symbol} {watch.kind} {decimal_str(watch.level)} @{decimal_str(price)}"
        reasoning = self._prompts.get(
            lang,
            "trader.preset.timeline",
            {"detail": detail, "note": watch.note, "result": text},
        )
        action_row: dict[str, Any] = {
            "tool": "preset",
            "args": action,
            "status": "ok" if ok else "error",
            "result" if ok else "error": text,
            "at": self._clock_ms(),
        }
        decision = AiTraderDecisionRecord(
            trader_id=trader.id,
            round_no=trader.round_no,
            wake_time=at_ms,
            interval_code=trader.interval_code,
            kind=KIND_PRESET,
            symbol=None,
            status=DECISION_STATUS_OK if ok else DECISION_STATUS_ERROR,
            equity=None,
            reasoning=reasoning,
            actions_json=dumps_json([action_row]),
            tool_calls=1,
            error=None if ok else text,
        )
        await self._repo.insert_decision(decision)


# ==================== 3. WatchSentinel ====================


class WatchSentinel:
    """Monitors armed watches for `TOUCH_ABOVE`, `TOUCH_BELOW`, `AT_TIME`, `CLOSE_ABOVE`, `CLOSE_BELOW`."""

    def __init__(
        self,
        repo: TraderRepository,
        preset_executor: PresetExecutor,
        on_trigger: TriggerCallback | None = None,
    ) -> None:
        self._repo = repo
        self._presets = preset_executor
        self._on_trigger = on_trigger
        self._armed: dict[str, list[AiTraderWatchRecord]] = {}

    async def reload(self) -> int:
        watches = await self._repo.list_armed_watches()
        by_symbol: dict[str, list[AiTraderWatchRecord]] = {}
        for w in watches:
            by_symbol.setdefault(w.symbol.upper(), []).append(w)
        self._armed = by_symbol
        return len(watches)

    async def on_price_tick(
        self, symbol: str, price: Decimal, at_ms: int | None = None
    ) -> list[WatchTrigger]:
        ts = now_ms() if at_ms is None else at_ms
        sym = symbol.upper()
        candidates = list(self._armed.get(sym, ()))
        if not candidates:
            return []

        fired_plain: list[WatchTrigger] = []
        for w in candidates:
            hit = False
            if w.kind == WATCH_TOUCH_ABOVE and w.level is not None:
                hit = price >= w.level
            elif w.kind == WATCH_TOUCH_BELOW and w.level is not None:
                hit = price <= w.level
            elif w.kind == WATCH_AT_TIME and w.at_time is not None:
                hit = ts >= w.at_time

            if hit and await self._fire(w, price, ts):
                trigger = WatchTrigger(watch=w, price=price, fired_at=ts)
                if w.action_json:
                    wake = await self._presets.execute(w, price, ts)
                    if wake:
                        fired_plain.append(trigger)
                        await _fire_callback(self._on_trigger, w.trader_id, trigger)
                else:
                    fired_plain.append(trigger)
                    await _fire_callback(self._on_trigger, w.trader_id, trigger)
        return fired_plain

    async def close_hits(
        self, symbol: str, close_time: int, bar: KlineBarData
    ) -> list[WatchTrigger]:
        """Evaluate `CLOSE_ABOVE` / `CLOSE_BELOW` watches matching this kline boundary."""
        sym = symbol.upper()
        candidates = list(self._armed.get(sym, ()))
        if not candidates:
            return []

        close_px = bar.close
        instant = close_time + 1
        hits: list[WatchTrigger] = []
        for w in candidates:
            if w.kind not in (WATCH_CLOSE_ABOVE, WATCH_CLOSE_BELOW) or w.level is None or not w.period:
                continue
            period_ms = WakeIntervals.MS.get(w.period)
            if period_ms is None or instant % period_ms != 0:
                continue
            hit = close_px >= w.level if w.kind == WATCH_CLOSE_ABOVE else close_px <= w.level
            if hit and await self._fire(w, close_px, instant):
                trigger = WatchTrigger(watch=w, price=close_px, fired_at=instant)
                if w.action_json:
                    wake = await self._presets.execute(w, close_px, instant)
                    if wake:
                        await _fire_callback(self._on_trigger, w.trader_id, trigger)
                else:
                    hits.append(trigger)
        return hits

    async def _fire(self, watch: AiTraderWatchRecord, price: Decimal, at_ms: int) -> bool:
        won = await self._repo.fire_watch_cas(watch.id, at_ms, price)
        bucket = self._armed.get(watch.symbol.upper())
        if bucket:
            self._armed[watch.symbol.upper()] = [x for x in bucket if x.id != watch.id]
        return won


# ==================== 4. TradeEventListener ====================


class UnreportedEventsStore:
    """Persists unreported event lines (`[{symbol, text}]`) on `ai_trader.unreported_events`."""

    def __init__(self, repo: TraderRepository) -> None:
        self._repo = repo

    async def add(self, trader_id: int, lines: list[dict[str, Any]]) -> None:
        if not lines:
            return
        trader = await self._repo.get_trader(trader_id)
        if trader is None:
            return
        existing: list[dict[str, Any]] = []
        if trader.unreported_events:
            try:
                loaded = json.loads(trader.unreported_events)
                if isinstance(loaded, list):
                    existing = loaded
            except Exception:
                existing = []
        existing.extend(lines)
        await self._repo.update_trader_fields(trader_id, {"unreported_events": dumps_json(existing)})

    async def read(self, trader_id: int) -> list[dict[str, Any]]:
        trader = await self._repo.get_trader(trader_id)
        if trader is None or not trader.unreported_events:
            return []
        try:
            loaded = json.loads(trader.unreported_events)
            return loaded if isinstance(loaded, list) else []
        except Exception:
            return []

    async def clear(self, trader_id: int, reported: list[dict[str, Any]]) -> None:
        if not reported:
            return
        current = await self.read(trader_id)
        remaining = list(current)
        for item in reported:
            if item in remaining:
                remaining.remove(item)
        await self._repo.update_trader_fields(
            trader_id,
            {"unreported_events": dumps_json(remaining) if remaining else None},
        )


class TradeEventListener:
    """Consumes Redis Stream `stream:trade-event` (group `agent`).

    - Ignores events older than 5m (`STALE_MS = 300_000`) for waking.
    - Wakes on `STOP_LOSS`, `LIQUIDATION`, `CROSS_LIQUIDATION`, `LIMIT_FILLED`.
    - NEVER wakes on `TAKE_PROFIT` (appends partial TP to `unreported_events` if position remains open).
    """

    STREAM = "stream:trade-event"
    GROUP = "agent"
    STALE_MS = 300_000

    def __init__(
        self,
        repo: TraderRepository,
        sim_client: SimTradeClientProtocol,
        unreported: UnreportedEventsStore,
        on_trigger: TriggerCallback | None = None,
        prompts: PromptCatalogProtocol | None = None,
        lang_resolver: UserLangResolverProtocol | None = None,
        *,
        clock_ms: Callable[[], int] = now_ms,
        stream_key: str = STREAM,
    ) -> None:
        self._repo = repo
        self._sim = sim_client
        self._unreported = unreported
        self._on_trigger = on_trigger
        self._prompts = prompts or get_default_prompt_catalog()
        self._lang_resolver = lang_resolver or DefaultUserLangResolver()
        self._clock_ms = clock_ms
        self._stream_key = stream_key

    async def on_event(self, event: TradeEvent) -> list[EventTrigger]:
        traders = await self._repo.list_by_sim_user(event.user_id, STATUS_RUNNING)
        if not traders:
            return []
        stale = (self._clock_ms() - event.at) > self.STALE_MS
        fired: list[EventTrigger] = []
        for t in traders:
            await self._sync_plan(t, event)
            if event.type == TradeEvent.TAKE_PROFIT:
                await self._note_take_profit(t, event)
            elif stale:
                logger.info(
                    "[TradeEvent] ignoring stale event >5m traderId=%s type=%s at=%s",
                    t.id,
                    event.type,
                    event.at,
                )
            else:
                trigger = EventTrigger(event=event)
                fired.append(trigger)
                await _fire_callback(self._on_trigger, t.id, trigger)
        return fired

    async def _sync_plan(self, trader: AiTraderRecord, event: TradeEvent) -> None:
        if trader.sim_user_id is None:
            return
        if event.type == TradeEvent.LIMIT_FILLED:
            if event.position_id is not None and event.symbol and event.side:
                plan = await self._repo.get_live_plan(trader.id, trader.round_no, event.symbol, event.side)
                if plan is not None and plan.position_id is None:
                    await self._repo.link_plan_position(plan.id, event.position_id)
            return

        if event.type not in (
            TradeEvent.STOP_LOSS,
            TradeEvent.TAKE_PROFIT,
            TradeEvent.LIQUIDATION,
            TradeEvent.CROSS_LIQUIDATION,
        ):
            return

        plan = (
            await self._repo.get_plan_by_position(trader.id, trader.round_no, event.position_id)
            if event.position_id is not None
            else None
        )
        if (plan is None or plan.status != PLAN_STATUS_LIVE) and event.symbol and event.side:
            plan = await self._repo.get_live_plan(trader.id, trader.round_no, event.symbol, event.side)
        if plan is None or plan.status != PLAN_STATUS_LIVE:
            return

        positions = await self._sim.get_all_positions(trader.sim_user_id)
        still_open = any(
            p.get("id") is not None and event.position_id is not None and int(p["id"]) == event.position_id
            for p in positions
        )
        if not still_open:
            await self._repo.close_plan(plan.id, event.at or self._clock_ms(), position_id=event.position_id)

    async def _note_take_profit(self, trader: AiTraderRecord, event: TradeEvent) -> None:
        if trader.sim_user_id is None:
            return
        positions = await self._sim.get_all_positions(trader.sim_user_id)
        still_open = any(p.get("id") is not None and int(p["id"]) == event.position_id for p in positions)
        if not still_open:
            return
        lang = await self._lang_resolver.of(trader.user_id)
        line_text = (
            self._prompts.get(
                lang,
                "trader.wake.eventTakeProfit",
                {
                    "symbol": event.symbol or "",
                    "side": event.side or "",
                    "time": format_sgt_short(event.at),
                    "qty": decimal_str(event.quantity),
                    "price": decimal_str(event.price),
                },
            )
            + "\n"
        )
        await self._unreported.add(trader.id, [{"symbol": event.symbol, "text": line_text}])

    async def poll_once(self, redis: RedisClient, consumer: str = "agent-1", count: int = 20) -> int:
        """Read and process one batch from Redis Stream consumer group `agent`."""
        await redis.xgroup_create(self._stream_key, self.GROUP, start_id="0", mkstream=True)
        entries = await redis.xreadgroup(self.GROUP, consumer, {self._stream_key: ">"}, count=count, block_ms=100)
        processed = 0
        for _stream, messages in entries:
            for msg_id, fields in messages:
                raw_json = fields.get("json")
                if raw_json:
                    try:
                        event = TradeEvent.model_validate_json(raw_json)
                        await self.on_event(event)
                    except Exception as exc:
                        logger.warning("[TradeEvent] failed record id=%s: %s", msg_id, exc)
                await redis.xack(self._stream_key, self.GROUP, msg_id)
                processed += 1
        return processed


# ==================== 5. EquityDropSentinel ====================


class EquityDropSentinel:
    """5-minute close drawdown sentinel tracking `equity_peak` and firing whole-book `DRAWDOWN` wakes."""

    STALE_EVENT_MS = 300_000

    def __init__(
        self,
        repo: TraderRepository,
        sim_client: SimTradeClientProtocol,
        on_trigger: TriggerCallback | None = None,
        *,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        self._repo = repo
        self._sim = sim_client
        self._on_trigger = on_trigger
        self._clock_ms = clock_ms
        self._checked_close_time = 0

    async def on_kline_closed(self, event: KlineClosedEventData) -> list[EquityDropTrigger]:
        if event.interval.lower() != "5m":
            return []
        now = self._clock_ms()
        if now - (event.close_time + 1) > self.STALE_EVENT_MS:
            return []
        if event.close_time <= self._checked_close_time:
            return []
        self._checked_close_time = event.close_time
        return await self.check_all(now)

    async def check_all(self, now: int | None = None) -> list[EquityDropTrigger]:
        ts = self._clock_ms() if now is None else now
        traders = await self._repo.list_with_equity_drop(STATUS_RUNNING)
        fired: list[EquityDropTrigger] = []
        for t in traders:
            try:
                trig = await self._check_one(t, ts)
                if trig is not None:
                    fired.append(trig)
            except Exception as exc:
                logger.warning("[EquityDropSentinel] check failed traderId=%s: %s", t.id, exc)
        return fired

    async def _check_one(self, trader: AiTraderRecord, now: int) -> EquityDropTrigger | None:
        if trader.sim_user_id is None or trader.equity_drop_pct is None:
            return None
        equity = await self._sim.get_equity(trader.sim_user_id)
        peak = trader.equity_peak
        if peak is None or equity > peak:
            await self._mark_peak(trader, equity, now)
            return None
        if peak <= 0:
            return None
        drop_pct = ((peak - equity) * Decimal("100") / peak).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if drop_pct < trader.equity_drop_pct:
            return None
        window = WakeWindow.of(trader.wake_window)
        if window is not None and not window.contains(now):
            return None
        trigger = EquityDropTrigger(
            peak=peak,
            peak_at=trader.equity_peak_at,
            equity=equity,
            drop_pct=drop_pct,
            threshold_pct=trader.equity_drop_pct,
            fired_at=now,
        )
        await self._mark_peak(trader, equity, now)
        await _fire_callback(self._on_trigger, trader.id, trigger)
        return trigger

    async def _mark_peak(self, trader: AiTraderRecord, equity: Decimal, now: int) -> None:
        await self._repo.update_trader_fields(
            trader.id,
            {"equity_peak": equity, "equity_peak_at": now},
            where={"round_no": trader.round_no},
            require_equity_drop=True,
        )
