"""Core strategy SPI, rolling 5m market view, anti-repaint ZigZag, risk sizing, and runtime."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_DOWN, ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any

from wiib_common.db import Database
from wiib_common.market import KlineBar, TradeFilter, TradeFilterDefaults
from wiib_common.schemas import CamelModel, FuturesPositionDTO
from wiib_quant.strategy.protocols import (
    ForceOrderServiceProtocol,
    KlineHistoryStoreProtocol,
    maybe_await,
)

logger = logging.getLogger(__name__)

BASE_INTERVAL_MILLIS: int = 300_000  # 5m
DEFAULT_INTERVAL: str = "5m"
LIVE_VIEW_CAPACITY: int = 14_000
LIVE_SEED_BARS: int = 12_000

_Q8 = Decimal("0.00000001")
_Q4 = Decimal("0.0001")


def decimal_plain(value: Decimal) -> str:
    """Format Decimal without scientific notation or trailing fractional zeros."""
    normalized = value.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


# ==================== Bar Aggregation ====================


class KlineAggregator:
    """Epoch-aligned bar resampler matching `com.mawai.wiibquant.research.kline.KlineAggregator`."""

    @staticmethod
    def aggregate(bars: Sequence[KlineBar] | None, horizon_millis: int) -> list[KlineBar]:
        if not bars:
            return []
        if horizon_millis <= 0:
            raise ValueError(f"horizon_millis must be positive: {horizon_millis}")

        out: list[KlineBar] = []
        cur_bucket: int | None = None
        bucket_open_time = 0
        last_close_time = 0
        o = h = lo = c = Decimal("0")
        vol = Decimal("0")

        for b in bars:
            bucket = b.open_time // horizon_millis
            if bucket != cur_bucket:
                if cur_bucket is not None:
                    out.append(KlineBar(bucket_open_time, last_close_time, o, h, lo, c, vol))
                cur_bucket = bucket
                bucket_open_time = bucket * horizon_millis
                o = b.open
                h = b.high
                lo = b.low
                c = b.close
                vol = b.volume
                last_close_time = b.close_time
            else:
                if b.high > h:
                    h = b.high
                if b.low < lo:
                    lo = b.low
                c = b.close
                vol = vol + b.volume
                last_close_time = b.close_time

        if cur_bucket is not None:
            out.append(KlineBar(bucket_open_time, last_close_time, o, h, lo, c, vol))
        return out


# ==================== Signals, Policy, State, Operations ====================


@dataclass(frozen=True, slots=True)
class StrategyRiskPolicy:
    """Per-strategy risk parameters (min RR, max leverage, risk % per trade)."""

    min_risk_reward: Decimal = Decimal("1.2")
    max_leverage: int = 5
    risk_per_trade_pct: float = 0.01

    @classmethod
    def defaults(cls) -> StrategyRiskPolicy:
        return cls()


@dataclass(frozen=True, slots=True)
class StrategySignal:
    """Complete trading plan emitted by a strategy on bar close."""

    strategy_id: str
    symbol: str
    side: str  # "LONG" | "SHORT"
    is_long: bool
    entry_ref_price: Decimal
    stop_loss_price: Decimal
    take_profit_price: Decimal | None
    score: float
    reason: str
    bar_close_time: int
    order_type: str  # "MARKET" | "LIMIT" | "STOP"

    def leg_fingerprint(self) -> str:
        """Deduplication fingerprint matching `StrategyRuntime` & `StrategyKlineBacktestEngine`."""
        return f"{self.order_type}:{self.side}:{decimal_plain(self.entry_ref_price)}"


class SignalText(CamelModel):
    """Frontend i18next message key + interpolation vars (`StrategySignalState.Text`)."""

    key: str
    vars: dict[str, Any] = {}

    @classmethod
    def of(cls, key: str, **vars: Any) -> SignalText:
        return cls(key=key, vars=dict(vars))


class StrategySignalState(CamelModel):
    """Read-only monitoring snapshot for `/api/ai/strategies/signals`."""

    strategy_id: str
    symbol: str
    state: SignalText
    metrics: list[SignalText] = []


@dataclass(frozen=True, slots=True)
class OpenResult:
    """Outcome of `TradingOperations.open_position_with_result`."""

    success: bool
    position_id: int | None
    message: str

    @classmethod
    def from_message(cls, message: str | None) -> OpenResult:
        ok = bool(message and message.startswith("开仓成功"))
        return cls(success=ok, position_id=None, message=message or "")


class TradingOperations(ABC):
    """Execution abstraction shared by backtest simulator and live position hooks."""

    @abstractmethod
    def open_position(
        self,
        side: str,
        quantity: Decimal,
        leverage: int,
        order_type: str,
        limit_price: Decimal | None,
        stop_loss_price: Decimal | None,
        take_profit_price: Decimal | None,
        memo: str | None,
    ) -> str: ...

    def open_position_with_result(
        self,
        side: str,
        quantity: Decimal,
        leverage: int,
        order_type: str,
        limit_price: Decimal | None,
        stop_loss_price: Decimal | None,
        take_profit_price: Decimal | None,
        memo: str | None,
    ) -> OpenResult:
        msg = self.open_position(
            side, quantity, leverage, order_type, limit_price, stop_loss_price, take_profit_price, memo
        )
        return OpenResult.from_message(msg)

    @abstractmethod
    def close_position(self, position_id: int, quantity: Decimal | None) -> str: ...

    def close_position_with_reason(self, position_id: int, quantity: Decimal | None, reason: str) -> str:
        return self.close_position(position_id, quantity)

    @abstractmethod
    def set_stop_loss(self, position_id: int, stop_loss_price: Decimal, quantity: Decimal | None) -> str: ...

    @abstractmethod
    def set_take_profit(self, position_id: int, take_profit_price: Decimal, quantity: Decimal | None) -> str: ...


# ==================== Strategy Market View & Context ====================


class StrategyMarketView(ABC):
    """Replayable OHLCV view interface shared between live runtime and backtests."""

    BASE_INTERVAL_MILLIS: int = BASE_INTERVAL_MILLIS

    @abstractmethod
    def closed_bars(self, horizon_millis: int, max_count: int) -> list[KlineBar]: ...

    @abstractmethod
    def has_base_gap(self) -> bool: ...

    @abstractmethod
    def base_gap_description(self) -> str | None: ...

    @abstractmethod
    def now_ms(self) -> int: ...


@dataclass(slots=True)
class StrategyContext:
    """Execution context bundling symbol, market view, optional tools, and metadata."""

    symbol: str
    view: StrategyMarketView
    tools: TradingOperations | None = None
    now_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class WindowedMarketView(StrategyMarketView):
    """Rolling 5m bar buffer with on-demand resampling (15m/1h/4h) and strict gap detection.

    Default capacity is 14,000 bars in live runtime (seeded with 12,000 bars) and 50,000 in backtests.
    """

    def __init__(self, max_bars: int = LIVE_VIEW_CAPACITY) -> None:
        if max_bars <= 0:
            raise ValueError("max_bars must be positive")
        self._base_5m: list[KlineBar] = []
        self._max_bars = max_bars
        self._base_gap_description: str | None = None
        self._base_gap_count: int = 0

    def __len__(self) -> int:
        return len(self._base_5m)

    @property
    def max_bars(self) -> int:
        return self._max_bars

    def append(self, bar: KlineBar | None) -> None:
        """Append bar in ascending open_time order; silently ignore duplicates or out-of-order bars."""
        if bar is None:
            return
        if self._base_5m and bar.open_time <= self._base_5m[-1].open_time:
            return
        prev = self._base_5m[-1] if self._base_5m else None
        new_gap = self._new_base_gap(prev, bar)
        self._base_5m.append(bar)
        if new_gap is not None:
            self._base_gap_count += 1
            if self._base_gap_description is None:
                self._base_gap_description = new_gap
        if len(self._base_5m) > self._max_bars:
            del self._base_5m[: len(self._base_5m) - self._max_bars]
            if self._base_gap_count > 0:
                self._refresh_base_gap()

    def closed_bars(self, horizon_millis: int, max_count: int) -> list[KlineBar]:
        if max_count <= 0:
            return []
        if horizon_millis == BASE_INTERVAL_MILLIS:
            bars = self._base_5m
        else:
            source = self._aggregation_source(horizon_millis, max_count)
            agg = KlineAggregator.aggregate(source, horizon_millis)
            # Drop trailing incomplete bucket: close_time must reach bucket right edge (open + horizon - 1)
            if agg:
                last = agg[-1]
                if last.close_time < last.open_time + horizon_millis - 1:
                    agg.pop()
            bars = agg
        if len(bars) <= max_count:
            return list(bars)
        return list(bars[-max_count:])

    def has_base_gap(self) -> bool:
        return self._base_gap_description is not None

    def base_gap_description(self) -> str | None:
        return self._base_gap_description

    def now_ms(self) -> int:
        return self._base_5m[-1].close_time if self._base_5m else 0

    @classmethod
    def first_base_gap_description(cls, bars: Sequence[KlineBar] | None) -> str | None:
        return cls._first_base_gap(bars)

    def _aggregation_source(self, horizon_millis: int, max_count: int) -> Sequence[KlineBar]:
        if (
            max_count <= 0
            or horizon_millis <= BASE_INTERVAL_MILLIS
            or horizon_millis % BASE_INTERVAL_MILLIS != 0
            or max_count >= 2**31 - 1
        ):
            return self._base_5m
        bars_per_bucket = horizon_millis // BASE_INTERVAL_MILLIS
        needed = max(1, max_count + 2) * bars_per_bucket
        if len(self._base_5m) <= needed:
            return self._base_5m
        return self._base_5m[-needed:]

    def _refresh_base_gap(self) -> None:
        self._base_gap_description = self._first_base_gap(self._base_5m)
        self._base_gap_count = 0 if self._base_gap_description is None else 1

    @classmethod
    def _first_base_gap(cls, bars: Sequence[KlineBar] | None) -> str | None:
        if not bars:
            return None
        for i, bar in enumerate(bars):
            gap = cls._new_base_gap(bars[i - 1] if i > 0 else None, bar)
            if gap is not None:
                return gap
        return None

    @staticmethod
    def _new_base_gap(prev: KlineBar | None, bar: KlineBar) -> str | None:
        expected_close = bar.open_time + BASE_INTERVAL_MILLIS - 1
        if bar.close_time != expected_close:
            return (
                f"5m K线时间不合法 openTime={bar.open_time} "
                f"closeTime={bar.close_time} expectedClose={expected_close}"
            )
        if prev is not None:
            expected_open = prev.open_time + BASE_INTERVAL_MILLIS
            if bar.open_time != expected_open:
                return (
                    f"5m K线缺口 prevOpenTime={prev.open_time} "
                    f"expectedOpenTime={expected_open} actualOpenTime={bar.open_time}"
                )
        return None


# ==================== Anti-Repaint Swing Detector ====================


class PivotType(StrEnum):
    HIGH = "HIGH"
    LOW = "LOW"


@dataclass(frozen=True, slots=True)
class Pivot:
    bar_index: int
    price: Decimal
    type: PivotType


class SwingDetector:
    """Anti-repaint SMA-ATR ZigZag swing detector.

    Emits ONLY confirmed pivots (once close reverses by >= reversal_atr_mult * atr[i]);
    unconfirmed in-progress extremes are never returned.
    """

    @staticmethod
    def confirmed_pivots(
        bars: Sequence[KlineBar] | None,
        atr_period: int,
        reversal_atr_mult: float,
    ) -> list[Pivot]:
        pivots: list[Pivot] = []
        if not bars or len(bars) <= atr_period + 1:
            return pivots

        atr = SwingDetector.atr_series(bars, atr_period)
        direction = 0  # 0=undetermined, 1=upswing(tracking HIGH), -1=downswing(tracking LOW)
        ext_high = bars[atr_period].high
        ext_low = bars[atr_period].low
        ext_high_idx = atr_period
        ext_low_idx = atr_period

        for i in range(atr_period + 1, len(bars)):
            b = bars[i]
            close = float(b.close)
            threshold = reversal_atr_mult * atr[i]

            if direction >= 0 and b.high > ext_high:
                ext_high = b.high
                ext_high_idx = i
            if direction <= 0 and b.low < ext_low:
                ext_low = b.low
                ext_low_idx = i

            confirm_high = direction >= 0 and close <= float(ext_high) - threshold
            confirm_low = direction <= 0 and close >= float(ext_low) + threshold
            if direction == 0 and confirm_high and confirm_low:
                if ext_high_idx >= ext_low_idx:
                    confirm_low = False
                else:
                    confirm_high = False

            if confirm_high:
                pivots.append(Pivot(ext_high_idx, ext_high, PivotType.HIGH))
                direction = -1
                ext_low_idx = min(ext_high_idx + 1, i)
                ext_low = bars[ext_low_idx].low
                for j in range(ext_low_idx + 1, i + 1):
                    if bars[j].low < ext_low:
                        ext_low = bars[j].low
                        ext_low_idx = j
            elif confirm_low:
                pivots.append(Pivot(ext_low_idx, ext_low, PivotType.LOW))
                direction = 1
                ext_high_idx = min(ext_low_idx + 1, i)
                ext_high = bars[ext_high_idx].high
                for j in range(ext_high_idx + 1, i + 1):
                    if bars[j].high > ext_high:
                        ext_high = bars[j].high
                        ext_high_idx = j

        return pivots

    @staticmethod
    def atr_series(bars: Sequence[KlineBar], period: int) -> list[float]:
        """Simple moving average of True Range; returns NaN for i < period - 1."""
        n = len(bars)
        if n == 0:
            return []
        tr = [0.0] * n
        atr = [math.nan] * n
        tr[0] = float(bars[0].high - bars[0].low)
        for i in range(1, n):
            h = float(bars[i].high)
            lo = float(bars[i].low)
            pc = float(bars[i - 1].close)
            tr[i] = max(h - lo, abs(h - pc), abs(lo - pc))
        running = 0.0
        for i in range(n):
            running += tr[i]
            if i >= period:
                running -= tr[i - period]
            if i >= period - 1:
                atr[i] = running / period
        return atr


# ==================== Risk-Based Position Sizer ====================


class PositionSizer:
    """Single source of truth for position sizing shared by backtests and SimExecutionService.

    qty = floor_8(equity * risk_per_trade_pct / |entry - sl|)
    margin = ceil_8(qty * entry / effective_leverage) capped at 15% of equity
    finally floored to TradeFilter step_size and validated against min_qty & min_notional.
    """

    MAX_MARGIN_PCT: Decimal = Decimal("0.15")

    @staticmethod
    def effective_leverage(requested_leverage: int, policy: StrategyRiskPolicy | None) -> int:
        p = policy or StrategyRiskPolicy.defaults()
        return max(1, min(requested_leverage, max(1, p.max_leverage)))

    @staticmethod
    def risk_sized_qty(
        equity: Decimal | None,
        entry: Decimal | None,
        stop_loss: Decimal | None,
        policy: StrategyRiskPolicy | None,
        effective_leverage: int,
        trade_filter: TradeFilter | None,
    ) -> Decimal:
        if entry is None or entry <= 0 or stop_loss is None or equity is None or equity <= 0:
            return Decimal("0")
        risk_distance = abs(entry - stop_loss)
        if risk_distance <= 0:
            return Decimal("0")

        p = policy or StrategyRiskPolicy.defaults()
        risk_pct_f = (
            p.risk_per_trade_pct if p.risk_per_trade_pct > 0 else StrategyRiskPolicy.defaults().risk_per_trade_pct
        )
        risk_pct = Decimal(str(risk_pct_f))
        lev = Decimal(str(max(1, effective_leverage)))

        qty = (equity * risk_pct / risk_distance).quantize(_Q8, rounding=ROUND_DOWN)
        margin = (qty * entry / lev).quantize(_Q8, rounding=ROUND_CEILING)
        max_margin = equity * PositionSizer.MAX_MARGIN_PCT
        if margin > max_margin:
            qty = (max_margin * lev / entry).quantize(_Q8, rounding=ROUND_DOWN)

        return PositionSizer.apply_filter(qty, entry, trade_filter)

    @staticmethod
    def apply_filter(
        qty: Decimal | None,
        price: Decimal | None,
        trade_filter: TradeFilter | None,
    ) -> Decimal:
        if qty is None:
            return Decimal("0")
        if trade_filter is None or qty <= 0:
            return qty
        floored = TradeFilterDefaults.floor_to_step(qty, trade_filter.step_size)
        if floored is None or floored < trade_filter.min_qty:
            return Decimal("0")
        if price is not None and (price * floored) < trade_filter.min_notional:
            return Decimal("0")
        return floored


# ==================== Liquidation Cascade Tag (Tag-Only) ====================


class LiquidationCascadeLeg:
    """Tag-only 30m liquidation cascade confirmation leg (never blocks signals).

    LONG signals check SELL liquidations (longs liquidated);
    SHORT signals check BUY liquidations (shorts liquidated).
    """

    DEFAULT_WINDOW_MINUTES: int = 30
    DEFAULT_THRESHOLD_USDT: Decimal = Decimal("500000")

    @staticmethod
    def evaluate(
        recent: Sequence[Any] | None,
        signal_is_long: bool,
        notional_threshold: Decimal | None = DEFAULT_THRESHOLD_USDT,
    ) -> str:
        if not recent:
            return "liq_cascade=ABSENT"

        wash_side = "SELL" if signal_is_long else "BUY"
        threshold = Decimal("0") if notional_threshold is None else notional_threshold
        total = Decimal("0")

        for order in recent:
            if isinstance(order, Mapping):
                side_raw = order.get("side")
                amt_raw = order.get("amount")
                if amt_raw is None:
                    px_raw = order.get("avg_price") if "avg_price" in order else order.get("price")
                    qty_raw = order.get("quantity") if "quantity" in order else order.get("origQty")
                    if px_raw is not None and qty_raw is not None:
                        px = px_raw if isinstance(px_raw, Decimal) else Decimal(str(px_raw))
                        qty = qty_raw if isinstance(qty_raw, Decimal) else Decimal(str(qty_raw))
                        amt_raw = px * qty
            else:
                side_raw = getattr(order, "side", None)
                amt_raw = getattr(order, "amount", None)
                if amt_raw is None:
                    px_raw = getattr(order, "avg_price", None)
                    qty_raw = getattr(order, "quantity", None)
                    if px_raw is not None and qty_raw is not None:
                        px = px_raw if isinstance(px_raw, Decimal) else Decimal(str(px_raw))
                        qty = qty_raw if isinstance(qty_raw, Decimal) else Decimal(str(qty_raw))
                        amt_raw = px * qty
            side = (str(side_raw).strip().upper()) if side_raw is not None else ""
            if side != wash_side or amt_raw is None:
                continue
            amt = amt_raw if isinstance(amt_raw, Decimal) else Decimal(str(amt_raw))
            if amt > 0:
                total += amt

        return "liq_cascade=PASS" if total >= threshold else "liq_cascade=FAIL"


# ==================== Strategy Signal PG Recorder ====================


_INSERT_SIGNAL_SQL = """
INSERT INTO strategy_signal
    (strategy_id, symbol, side, mode, entry_ref_price, stop_loss, take_profit, score, reason, leg_tags, bar_close_time)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
ON CONFLICT (strategy_id, symbol, bar_close_time) DO NOTHING
"""


class StrategySignalRecorder:
    """Persists LIVE signals into PostgreSQL `strategy_signal` (idempotent on uk_strategy_signal)."""

    LIVE_MODE: str = "LIVE"

    def __init__(self, db: Database | None) -> None:
        self.db = db

    async def record(self, signal: StrategySignal | None, leg_tags: str | None) -> bool:
        if signal is None or self.db is None:
            return False
        try:
            score_dec = Decimal(str(signal.score)).quantize(_Q4, rounding=ROUND_HALF_UP)
            await self.db.execute(
                _INSERT_SIGNAL_SQL,
                signal.strategy_id,
                signal.symbol,
                signal.side,
                self.LIVE_MODE,
                signal.entry_ref_price,
                signal.stop_loss_price,
                signal.take_profit_price,
                score_dec,
                signal.reason,
                leg_tags,
                signal.bar_close_time,
            )
            logger.info(
                "[StrategySignal] mode=%s strategy=%s symbol=%s side=%s tags=%s",
                self.LIVE_MODE,
                signal.strategy_id,
                signal.symbol,
                signal.side,
                leg_tags,
            )
            return True
        except Exception as exc:
            # Signal recording is observational; failures never halt strategy execution.
            logger.warning(
                "[StrategySignal] record failed strategy=%s symbol=%s msg=%s",
                signal.strategy_id,
                signal.symbol,
                exc,
            )
            return False


# ==================== Pluggable Strategy SPI ====================


class TradingStrategySpi(ABC):
    """Pluggable strategy SPI fed every closed 5m bar."""

    @abstractmethod
    def id(self) -> str: ...

    @abstractmethod
    def symbols(self) -> list[str]: ...

    @abstractmethod
    def risk_policy(self) -> StrategyRiskPolicy: ...

    @abstractmethod
    def on_bar_closed(self, symbol: str, view: StrategyMarketView) -> StrategySignal | None: ...

    def on_position_opened(
        self,
        symbol: str,
        signal: StrategySignal,
        position_id: int | None,
        actual_entry_price: Decimal,
        view: StrategyMarketView | None,
        tools: TradingOperations | None,
    ) -> None:
        return None

    def on_position_bar_closed(
        self,
        symbol: str,
        position: FuturesPositionDTO,
        view: StrategyMarketView,
        tools: TradingOperations,
    ) -> None:
        return None

    def signal_state(self, symbol: str, view: StrategyMarketView) -> StrategySignalState | None:
        return None


# ==================== Live Strategy Runtime ====================


class StrategyRuntime:
    """5m closed-bar live strategy runtime with lazy 12,000-bar view seeding & execution dispatch."""

    SEED_BARS: int = LIVE_SEED_BARS
    VIEW_CAPACITY: int = LIVE_VIEW_CAPACITY

    def __init__(
        self,
        strategies: Sequence[TradingStrategySpi],
        kline_history_store: KlineHistoryStoreProtocol,
        recorder: StrategySignalRecorder,
        force_order_service: ForceOrderServiceProtocol | None,
        execution_service: Any,
        *,
        enabled: bool = False,
        enabled_ids: str = "FIBO",
        liquidation_window_minutes: int = LiquidationCascadeLeg.DEFAULT_WINDOW_MINUTES,
        liquidation_threshold: Decimal = LiquidationCascadeLeg.DEFAULT_THRESHOLD_USDT,
    ) -> None:
        self.strategies = list(strategies)
        self.kline_history_store = kline_history_store
        self.recorder = recorder
        self.force_order_service = force_order_service
        self.execution_service = execution_service
        self.enabled = enabled
        self.enabled_ids = enabled_ids
        self.liquidation_window_minutes = liquidation_window_minutes
        self.liquidation_threshold = liquidation_threshold

        self._views: dict[str, WindowedMarketView] = {}
        self._view_locks: dict[str, asyncio.Lock] = {}
        self._last_recorded_leg: dict[str, str] = {}

    def _lock_for(self, symbol: str) -> asyncio.Lock:
        lock = self._view_locks.get(symbol)
        if lock is None:
            lock = asyncio.Lock()
            self._view_locks[symbol] = lock
        return lock

    async def on_kline_closed(self, symbol: str, interval: str, bar: KlineBar | None) -> None:
        """Handle a closed kline event from `stream:kline:closed`."""
        if not self.enabled or not self.strategies:
            return
        if interval.strip().lower() != DEFAULT_INTERVAL:
            return
        norm = self._normalize_symbol(symbol)
        if not self._enabled_strategies_for(norm):
            return
        await self.evaluate(norm, bar)

    async def _view_for(self, symbol: str) -> WindowedMarketView:
        """Lazy seed outside dict lock to avoid holding per-symbol lock across backfill I/O."""
        view = self._views.get(symbol)
        if view is not None:
            return view
        fresh = await self._seed_view(symbol)
        existing = self._views.setdefault(symbol, fresh)
        return existing

    async def evaluate(self, symbol: str, event_bar: KlineBar | None) -> None:
        """Process one 5m closed bar for all enabled strategies watching `symbol`."""
        try:
            view = await self._view_for(symbol)
            async with self._lock_for(symbol):
                if event_bar is not None:
                    if not await self._fill_gap(symbol, view, event_bar):
                        return
                    view.append(event_bar)

                for strategy in self._enabled_strategies_for(symbol):
                    # Position hook executes BEFORE new signal evaluation (mirrors backtest engine)
                    if self.execution_service is not None:
                        await maybe_await(self.execution_service.on_position_bar_closed(symbol, strategy, view))

                    signal = strategy.on_bar_closed(symbol, view)
                    leg_key = f"{strategy.id()}:{symbol}"
                    if signal is not None:
                        fp = signal.leg_fingerprint()
                        prev_fp = self._last_recorded_leg.get(leg_key)
                        self._last_recorded_leg[leg_key] = fp
                        if fp != prev_fp:
                            tags = await self._leg_tags(symbol, signal.is_long)
                            await self.recorder.record(signal, tags)
                        if self.execution_service is not None:
                            await maybe_await(self.execution_service.on_signal(symbol, signal, strategy))
                    else:
                        self._last_recorded_leg.pop(leg_key, None)
                        if self.execution_service is not None:
                            await maybe_await(self.execution_service.no_signal(symbol, strategy.id()))

                    if self.execution_service is not None:
                        await maybe_await(self.execution_service.tick(symbol, view.now_ms()))
        except Exception as exc:
            logger.warning("[StrategyRuntime] evaluate failed symbol=%s msg=%s", symbol, exc)

    async def _fill_gap(self, symbol: str, view: WindowedMarketView, event_bar: KlineBar) -> bool:
        last = view.closed_bars(BASE_INTERVAL_MILLIS, 1)
        if not last:
            return True
        from_ms = last[0].open_time + BASE_INTERVAL_MILLIS
        if event_bar.open_time <= from_ms:
            return True
        try:
            await maybe_await(self.kline_history_store.backfill_missing(symbol, from_ms, event_bar.open_time))
            missing_bars = await maybe_await(
                self.kline_history_store.load(symbol, DEFAULT_INTERVAL, from_ms, event_bar.open_time)
            )
            for b in missing_bars:
                view.append(b)
            return True
        except Exception as exc:
            logger.warning(
                "[StrategyRuntime] gap fill failed, skipping bar symbol=%s openTime=%d msg=%s",
                symbol,
                event_bar.open_time,
                exc,
            )
            return False

    async def signal_states(self) -> list[StrategySignalState]:
        """Return live signal state snapshots for all enabled strategies x symbols."""
        if not self.enabled:
            return []
        ids = self._enabled_id_set()
        out: list[StrategySignalState] = []
        for strategy in self.strategies:
            if strategy.id().upper() not in ids:
                continue
            for symbol in strategy.symbols():
                try:
                    view = await self._view_for(symbol)
                    async with self._lock_for(symbol):
                        state = strategy.signal_state(symbol, view)
                        if state is not None:
                            out.append(state)
                except Exception as exc:
                    logger.warning(
                        "[StrategyRuntime] signal_state failed strategy=%s symbol=%s msg=%s",
                        strategy.id(),
                        symbol,
                        exc,
                    )
        return out

    async def _seed_view(self, symbol: str) -> WindowedMarketView:
        now = int(time.time() * 1000)
        window_ms = self.SEED_BARS * BASE_INTERVAL_MILLIS
        try:
            await maybe_await(self.kline_history_store.backfill_missing(symbol, now - window_ms, now))
        except Exception as exc:
            logger.warning("[StrategyRuntime] seed backfill failed symbol=%s msg=%s", symbol, exc)

        latest_close = await maybe_await(self.kline_history_store.latest_close_time(symbol, DEFAULT_INTERVAL))
        to_ms = latest_close if latest_close is not None else int(time.time() * 1000)
        from_ms = to_ms - window_ms
        view = WindowedMarketView(self.VIEW_CAPACITY)
        bars = await maybe_await(self.kline_history_store.load(symbol, DEFAULT_INTERVAL, from_ms, to_ms))
        for b in bars:
            view.append(b)
        gap = view.base_gap_description()
        if gap is not None:
            logger.warning("[StrategyRuntime] seed has 5m gap symbol=%s %s", symbol, gap)
        logger.info("[StrategyRuntime] seed symbol=%s bars=%d toMs=%d", symbol, len(view), to_ms)
        return view

    def _enabled_strategies_for(self, symbol: str) -> list[TradingStrategySpi]:
        ids = self._enabled_id_set()
        return [s for s in self.strategies if s.id().upper() in ids and symbol in s.symbols()]

    def _enabled_id_set(self) -> set[str]:
        if not self.enabled_ids or not self.enabled_ids.strip():
            return set()
        return {part.strip().upper() for part in self.enabled_ids.split(",") if part.strip()}

    async def _leg_tags(self, symbol: str, signal_is_long: bool) -> str:
        if self.force_order_service is None:
            return "liq_cascade=ABSENT"
        try:
            recent = await maybe_await(
                self.force_order_service.get_recent(symbol, max(1, self.liquidation_window_minutes))
            )
            return LiquidationCascadeLeg.evaluate(recent, signal_is_long, self.liquidation_threshold)
        except Exception as exc:
            logger.debug("[StrategyRuntime] force_order read failed symbol=%s msg=%s", symbol, exc)
            return "liq_cascade=ERROR"

    @staticmethod
    def _normalize_symbol(symbol: str | None) -> str:
        return symbol.strip().upper() if symbol else ""
