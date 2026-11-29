"""FIBO retracement strategy (passive maker LIMIT pullback with 1h HTF trend gate)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from wiib_common.market import KlineBar
from wiib_quant.strategy.core import (
    BASE_INTERVAL_MILLIS,
    PivotType,
    SignalText,
    StrategyMarketView,
    StrategyRiskPolicy,
    StrategySignal,
    StrategySignalState,
    SwingDetector,
    TradingOperations,
    TradingStrategySpi,
    decimal_plain,
)

_Q8 = Decimal("0.00000001")
_Q4 = Decimal("0.0001")
_LONG_MIN = -(2**63)


@dataclass(frozen=True, slots=True)
class FiboGrid:
    """Fibonacci retracement and extension grid for an up or down impulse leg."""

    leg_start: Decimal
    leg_end: Decimal
    is_up_leg: bool

    def retracement(self, ratio: float) -> Decimal:
        """Retracement level backing off from leg_end by ratio * signed_range."""
        leg_range = self.leg_end - self.leg_start
        return self.leg_end - leg_range * Decimal(str(ratio))

    def extension(self, ext_ratio: float) -> Decimal:
        """Extension level projecting from leg_start along the leg by ext_ratio * signed_range."""
        leg_range = self.leg_end - self.leg_start
        return self.leg_start + leg_range * Decimal(str(ext_ratio))


class FiboLevels:
    """Namespace alias matching Java `FiboLevels.FiboGrid`."""

    FiboGrid = FiboGrid


@dataclass(frozen=True, slots=True)
class FiboParams:
    """FIBO strategy parameters (exact parity with Java `FiboParams.defaults()`)."""

    swing_tf_millis: int = 900_000  # 15m
    atr_period: int = 14
    reversal_atr_mult: float = 2.0
    min_leg_atr_mult: float = 4.0
    entry_fib: float = 0.66
    invalidation_ratio: float = 1.0
    sl_fib_ratio: float = 1.0
    sl_buffer_atr_mult: float = 0.1
    tp_extension_ratio: float = 1.0
    order_timeout_bars: int = 12  # 12 x 5m = 1h
    swing_lookback_bars: int = 144  # 144 x 15m = 36h
    tp_r_multiple: float = 0.0  # 0 = use extension
    trend_filter_on: bool = True
    trend_align_on: bool = True

    @classmethod
    def defaults(cls) -> FiboParams:
        return cls()


@dataclass(frozen=True, slots=True)
class _Leg:
    key: int
    start_price: Decimal
    end_price: Decimal
    up_leg: bool
    end_open_time: int


@dataclass(slots=True)
class _SymbolState:
    consumed_leg_key: int = _LONG_MIN
    active_leg: _Leg | None = None
    order_start_close_time: int = _LONG_MIN


class FiboRetracementStrategy(TradingStrategySpi):
    """FIBO passive LIMIT retracement strategy (`BTCUSDT`, `ETHUSDT`).

    - 15m anti-repaint ZigZag (`atr14`, `rev=2.0*ATR`, `minLeg=4.0*ATR`)
    - 1h HTF trend gate (`close > SMA50 > SMA200` for LONG; reversed for SHORT)
    - Passive LIMIT entry at `0.66` retracement (`maxLev=5`, `minRR=1.2`)
    - SL = `1.0` retracement +/- `0.1*ATR`, TP = `1.0` extension (prior extreme)
    - Leg consumed permanently on invalidation, 144x15m age, 12x5m order timeout, or fill.
    """

    ID: str = "FIBO"
    DEFAULT_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
    TREND_TF_MULT: int = 4
    TREND_SMA_PERIOD: int = 200
    TREND_FAST_SMA_PERIOD: int = 50

    def __init__(
        self,
        params: FiboParams | None = None,
        symbols: Sequence[str] | None = None,
    ) -> None:
        self._params = params or FiboParams.defaults()
        self._symbols = list(symbols) if symbols is not None else list(self.DEFAULT_SYMBOLS)
        self._risk_policy = StrategyRiskPolicy.defaults()
        self._states: dict[str, _SymbolState] = {}

    def id(self) -> str:
        return self.ID

    def symbols(self) -> list[str]:
        return list(self._symbols)

    def risk_policy(self) -> StrategyRiskPolicy:
        return self._risk_policy

    def on_bar_closed(self, symbol: str, view: StrategyMarketView) -> StrategySignal | None:
        if symbol not in self._symbols:
            return None
        if view.has_base_gap():
            return None

        state = self._states.setdefault(symbol, _SymbolState())
        swing_bars = view.closed_bars(self._params.swing_tf_millis, self._params.swing_lookback_bars)
        if len(swing_bars) <= self._params.atr_period + 2:
            return None

        atr = self._last_atr(swing_bars)
        latest = self._latest_confirmed_leg(swing_bars, atr)
        if (
            latest is not None
            and latest.key != state.consumed_leg_key
            and (state.active_leg is None or latest.key != state.active_leg.key)
        ):
            state.active_leg = latest
            state.order_start_close_time = view.now_ms()

        leg = state.active_leg
        if leg is None or leg.key == state.consumed_leg_key:
            return None

        grid = FiboGrid(leg.start_price, leg.end_price, leg.up_leg)
        last = swing_bars[-1]

        # Invalidation / leg expiry / order timeout consumes leg permanently
        if self._is_invalidated(leg, grid, last) or self._is_leg_expired(leg, last):
            self._consume(state, leg)
            return None

        age_ms = view.now_ms() - state.order_start_close_time
        if age_ms > self._params.order_timeout_bars * BASE_INTERVAL_MILLIS:
            self._consume(state, leg)
            return None

        # HTF trend gate: blocks order without consuming leg
        if self._params.trend_filter_on:
            htf = view.closed_bars(
                self.TREND_TF_MULT * self._params.swing_tf_millis,
                self.TREND_SMA_PERIOD + 1,
            )
            if not self.trend_gate(htf, leg.up_leg, self._params.trend_align_on):
                return None

        # Passive maker guard
        limit = grid.retracement(self._params.entry_fib)
        already_passed = (last.close <= limit) if leg.up_leg else (last.close >= limit)
        if already_passed:
            return None

        stop = self._buffered_stop(grid, self._params.sl_fib_ratio, self._sl_buffer(atr), leg.up_leg)
        risk = abs(limit - stop)
        if risk <= 0:
            return None

        if self._params.tp_r_multiple > 0:
            take_profit = self._r_multiple_tp(limit, risk, self._params.tp_r_multiple, leg.up_leg)
        else:
            take_profit = grid.extension(self._params.tp_extension_ratio)

        sane = (stop < limit < take_profit) if leg.up_leg else (stop > limit > take_profit)
        if not sane:
            return None

        rr = (abs(take_profit - limit) / risk).quantize(_Q4, rounding=ROUND_HALF_UP)
        if rr < self._risk_policy.min_risk_reward:
            return None

        side = "LONG" if leg.up_leg else "SHORT"
        reason = (
            f"Fibo黄金口袋{side} leg={format(leg.start_price, 'f')}->{format(leg.end_price, 'f')} "
            f"limit={format(limit, 'f')} rr={format(rr, 'f')}"
        )
        score = min(1.0, float(rr) / 3.0)
        return StrategySignal(
            strategy_id=self.ID,
            symbol=symbol,
            side=side,
            is_long=leg.up_leg,
            entry_ref_price=limit,
            stop_loss_price=stop,
            take_profit_price=take_profit,
            score=score,
            reason=reason,
            bar_close_time=last.close_time,
            order_type="LIMIT",
        )

    def on_position_opened(
        self,
        symbol: str,
        signal: StrategySignal,
        position_id: int | None,
        actual_entry_price: Decimal,
        view: StrategyMarketView | None,
        tools: TradingOperations | None,
    ) -> None:
        state = self._states.setdefault(symbol, _SymbolState())
        if state.active_leg is not None:
            self._consume(state, state.active_leg)

    def signal_state(self, symbol: str, view: StrategyMarketView) -> StrategySignalState:
        swing_bars = view.closed_bars(self._params.swing_tf_millis, self._params.swing_lookback_bars)
        tf_min = self._params.swing_tf_millis // 60_000
        if len(swing_bars) <= self._params.atr_period + 2:
            return StrategySignalState(
                strategy_id=self.ID,
                symbol=symbol,
                state=SignalText.of("warmup"),
                metrics=[
                    SignalText.of(
                        "warmup",
                        tf=f"{tf_min}m",
                        have=len(swing_bars),
                        need=self._params.atr_period + 3,
                    )
                ],
            )

        last = swing_bars[-1]
        state = self._states.get(symbol)
        leg = state.active_leg if state is not None else None
        if leg is None or (state is not None and leg.key == state.consumed_leg_key):
            return StrategySignalState(
                strategy_id=self.ID,
                symbol=symbol,
                state=SignalText.of("fibo.noLeg"),
                metrics=[SignalText.of("price", v=decimal_plain(last.close))],
            )

        grid = FiboGrid(leg.start_price, leg.end_price, leg.up_leg)
        limit = grid.retracement(self._params.entry_fib)
        px = float(last.close)
        gap = (float(limit) - px) / px * 100.0 if px > 0 else math.nan

        trend_gate_state = "off"
        trend_blocked = False
        if self._params.trend_filter_on:
            htf = view.closed_bars(
                self.TREND_TF_MULT * self._params.swing_tf_millis,
                self.TREND_SMA_PERIOD + 1,
            )
            trend_blocked = not self.trend_gate(htf, leg.up_leg, self._params.trend_align_on)
            trend_gate_state = "blocked" if trend_blocked else "pass"

        passed = (last.close <= limit) if leg.up_leg else (last.close >= limit)
        if trend_blocked:
            state_text = SignalText.of("fibo.trendBlocked")
        elif passed:
            state_text = SignalText.of("fibo.passed")
        else:
            state_text = SignalText.of("fibo.armed", fib=self._params.entry_fib)

        return StrategySignalState(
            strategy_id=self.ID,
            symbol=symbol,
            state=state_text,
            metrics=[
                SignalText.of(
                    "fibo.leg",
                    context="up" if leg.up_leg else "down",
                    **{"from": decimal_plain(leg.start_price), "to": decimal_plain(leg.end_price)},
                ),
                SignalText.of("fibo.limit", fib=self._params.entry_fib, v=decimal_plain(limit)),
                SignalText.of("price", v=decimal_plain(last.close)),
                SignalText.of("fibo.toLimit", v=f"{gap:+.2f}%"),
                SignalText.of("fibo.trendGate", context=trend_gate_state),
            ],
        )

    def _latest_confirmed_leg(self, swing_bars: Sequence[KlineBar], atr: float) -> _Leg | None:
        pivots = SwingDetector.confirmed_pivots(
            swing_bars,
            self._params.atr_period,
            self._params.reversal_atr_mult,
        )
        if len(pivots) < 2:
            return None

        start = pivots[-2]
        end = pivots[-1]
        up_leg = start.type == PivotType.LOW and end.type == PivotType.HIGH
        down_leg = start.type == PivotType.HIGH and end.type == PivotType.LOW
        if not up_leg and not down_leg:
            return None

        leg_len = abs(float(end.price - start.price))
        if math.isnan(atr) or atr <= 0.0 or leg_len < self._params.min_leg_atr_mult * atr:
            return None

        end_idx = min(end.bar_index, len(swing_bars) - 1)
        end_open_time = swing_bars[end_idx].open_time
        key = end_open_time * 10 + (1 if up_leg else 2)
        return _Leg(key, start.price, end.price, up_leg, end_open_time)

    def _is_invalidated(self, leg: _Leg, grid: FiboGrid, bar: KlineBar) -> bool:
        invalidation = grid.retracement(self._params.invalidation_ratio)
        return (bar.close < invalidation) if leg.up_leg else (bar.close > invalidation)

    def _is_leg_expired(self, leg: _Leg, last: KlineBar) -> bool:
        max_age_ms = self._params.swing_lookback_bars * self._params.swing_tf_millis
        return (last.close_time - leg.end_open_time) > max_age_ms

    @staticmethod
    def _buffered_stop(grid: FiboGrid, ratio: float, buf: Decimal, up_leg: bool) -> Decimal:
        anchor = grid.retracement(ratio)
        stop = (anchor - buf) if up_leg else (anchor + buf)
        return stop.quantize(_Q8, rounding=ROUND_HALF_UP)

    @staticmethod
    def _r_multiple_tp(entry: Decimal, risk: Decimal, r: float, up_leg: bool) -> Decimal:
        off = risk * Decimal(str(r))
        return (entry + off) if up_leg else (entry - off)

    def _last_atr(self, bars: Sequence[KlineBar]) -> float:
        atr = SwingDetector.atr_series(bars, self._params.atr_period)
        return atr[-1]

    @staticmethod
    def _sma_close(bars: Sequence[KlineBar], period: int) -> float:
        start = len(bars) - period
        return sum(float(bars[i].close) for i in range(start, len(bars))) / period

    @classmethod
    def trend_gate(cls, htf: Sequence[KlineBar], want_up: bool, align_on: bool) -> bool:
        if len(htf) < cls.TREND_SMA_PERIOD:
            return False
        htf_up = float(htf[-1].close) > cls._sma_close(htf, cls.TREND_SMA_PERIOD)
        if want_up != htf_up:
            return False
        return not (align_on and not cls.ma_aligned(htf, want_up))

    @classmethod
    def ma_aligned(cls, htf: Sequence[KlineBar], want_up: bool) -> bool:
        if len(htf) < cls.TREND_SMA_PERIOD:
            return False
        sma_fast = cls._sma_close(htf, cls.TREND_FAST_SMA_PERIOD)
        sma_slow = cls._sma_close(htf, cls.TREND_SMA_PERIOD)
        close = float(htf[-1].close)
        if want_up:
            return sma_fast > sma_slow and close > sma_fast
        return sma_fast < sma_slow and close < sma_fast

    def _sl_buffer(self, atr: float) -> Decimal:
        raw = atr * self._params.sl_buffer_atr_mult if math.isfinite(atr) and atr > 0.0 else 0.0
        return Decimal(str(raw)).quantize(_Q8, rounding=ROUND_HALF_UP)

    @staticmethod
    def _consume(state: _SymbolState, leg: _Leg) -> None:
        state.consumed_leg_key = leg.key
        state.active_leg = None
