"""SMC FVG Fill strategy & structural primitives (research / test-only; NOT wired in live active strategies)."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

from wiib_common.market import KlineBar
from wiib_quant.strategy.core import (
    BASE_INTERVAL_MILLIS,
    PivotType,
    StrategyMarketView,
    StrategyRiskPolicy,
    StrategySignal,
    SwingDetector,
    TradingOperations,
    TradingStrategySpi,
    decimal_plain,
)

_TWO = Decimal("2")
_Q8 = Decimal("0.00000001")
_Q4 = Decimal("0.0001")
_LONG_MIN = -(2**63)


@dataclass(frozen=True, slots=True)
class SmcParams:
    """SMC FVG strategy parameters matching Java `SmcParams.defaults()`."""

    bias_tf_millis: int = 14_400_000  # 4h
    struct_tf_millis: int = 3_600_000  # 1h
    atr_period: int = 14
    reversal_atr_mult: float = 2.0
    displacement_atr_mult: float = 1.5
    discount_filter_on: bool = True
    sl_buffer_atr_mult: float = 0.1
    order_timeout_bars: int = 576  # 2 days of 5m bars
    fvg_lookback_bars: int = 120  # 5 days of 1h bars
    bias_lookback_bars: int = 360  # 60 days of 4h bars

    @classmethod
    def defaults(cls) -> SmcParams:
        return cls()


@dataclass(frozen=True, slots=True)
class Fvg:
    """3-bar Fair Value Gap (FVG)."""

    bar_index: int
    formed_open_time: int
    lower: Decimal
    upper: Decimal
    bullish: bool

    def mid(self) -> Decimal:
        return (self.lower + self.upper) / _TWO

    def key(self) -> int:
        return self.formed_open_time * 10 + (1 if self.bullish else 2)


@dataclass(frozen=True, slots=True)
class SwingRange:
    """Most recent confirmed HIGH/LOW pivot range defining Premium/Discount equilibrium."""

    high: Decimal
    low: Decimal

    def equilibrium(self) -> Decimal:
        return (self.high + self.low) / _TWO


class SmcStructures:
    """Pure SMC geometric primitives (FVG, mitigation, HH+HL/LH+LL structural bias, swing range)."""

    Fvg = Fvg
    SwingRange = SwingRange

    @staticmethod
    def find_fvgs(
        bars: Sequence[KlineBar] | None,
        atr_period: int,
        displacement_atr_mult: float,
    ) -> list[Fvg]:
        out: list[Fvg] = []
        if not bars or len(bars) < 3:
            return out
        atr = SwingDetector.atr_series(bars, atr_period)
        for i in range(2, len(bars)):
            b1 = bars[i - 2]
            b2 = bars[i - 1]
            b3 = bars[i]
            bullish = b1.high < b3.low
            bearish = b1.low > b3.high
            if not bullish and not bearish:
                continue
            if displacement_atr_mult > 0:
                a = atr[i - 1]
                body = abs(float(b2.close - b2.open))
                if math.isnan(a) or a <= 0.0 or body < displacement_atr_mult * a:
                    continue
            if bullish:
                out.append(Fvg(i, b3.open_time, b1.high, b3.low, True))
            else:
                out.append(Fvg(i, b3.open_time, b3.high, b1.low, False))
        return out

    @staticmethod
    def mitigated(fvg: Fvg, bars: Sequence[KlineBar]) -> bool:
        for i in range(fvg.bar_index + 1, len(bars)):
            crossed = (bars[i].low <= fvg.lower) if fvg.bullish else (bars[i].high >= fvg.upper)
            if crossed:
                return True
        return False

    @staticmethod
    def mid_touched(fvg: Fvg, bars: Sequence[KlineBar]) -> bool:
        mid = fvg.mid()
        for i in range(fvg.bar_index + 1, len(bars)):
            touched = (bars[i].low <= mid) if fvg.bullish else (bars[i].high >= mid)
            if touched:
                return True
        return False

    @staticmethod
    def structure_bias(
        bars: Sequence[KlineBar],
        atr_period: int,
        reversal_atr_mult: float,
    ) -> int:
        pivots = SwingDetector.confirmed_pivots(bars, atr_period, reversal_atr_mult)
        h2: Decimal | None = None
        h1: Decimal | None = None
        l2: Decimal | None = None
        l1: Decimal | None = None
        for p in reversed(pivots):
            if h1 is not None and l1 is not None:
                break
            if p.type == PivotType.HIGH:
                if h2 is None:
                    h2 = p.price
                elif h1 is None:
                    h1 = p.price
            else:
                if l2 is None:
                    l2 = p.price
                elif l1 is None:
                    l1 = p.price
        if h1 is None or l1 is None or h2 is None or l2 is None:
            return 0
        if h2 > h1 and l2 > l1:
            return 1
        if h2 < h1 and l2 < l1:
            return -1
        return 0

    @staticmethod
    def swing_range(
        bars: Sequence[KlineBar],
        atr_period: int,
        reversal_atr_mult: float,
    ) -> SwingRange | None:
        pivots = SwingDetector.confirmed_pivots(bars, atr_period, reversal_atr_mult)
        high: Decimal | None = None
        low: Decimal | None = None
        for p in reversed(pivots):
            if high is not None and low is not None:
                break
            if p.type == PivotType.HIGH and high is None:
                high = p.price
            elif p.type == PivotType.LOW and low is None:
                low = p.price
        if high is None or low is None or high <= low:
            return None
        return SwingRange(high, low)


@dataclass(frozen=True, slots=True)
class _Plan:
    fvg_key: int
    is_long: bool
    limit: Decimal
    stop: Decimal
    take_profit: Decimal
    rr: Decimal
    reason: str


@dataclass(slots=True)
class _SymbolState:
    consumed_keys: OrderedDict[int, None] = field(default_factory=OrderedDict)
    armed_key: int | None = None
    armed_at_ms: int = 0
    bias_bucket: int = _LONG_MIN
    bias: int = 0
    struct_bucket: int = _LONG_MIN
    plan: _Plan | None = None


class FvgFillStrategy(TradingStrategySpi):
    """SMC FVG midpoint LIMIT fill strategy (`SMC_FVG`, research/test-only)."""

    ID: str = "SMC_FVG"
    CONSUMED_CAP: int = 128

    def __init__(
        self,
        params: SmcParams | None = None,
        symbols: Sequence[str] | None = None,
    ) -> None:
        self._params = params or SmcParams.defaults()
        self._symbols = list(symbols) if symbols is not None else ["BTCUSDT", "ETHUSDT"]
        self._risk_policy = StrategyRiskPolicy.defaults()
        self._states: dict[str, _SymbolState] = {}

    def id(self) -> str:
        return self.ID

    def symbols(self) -> list[str]:
        return list(self._symbols)

    def risk_policy(self) -> StrategyRiskPolicy:
        return self._risk_policy

    def on_bar_closed(self, symbol: str, view: StrategyMarketView) -> StrategySignal | None:
        if symbol not in self._symbols or view.has_base_gap():
            return None
        state = self._states.setdefault(symbol, _SymbolState())
        now = view.now_ms()

        bias_bucket = (now + 1) // self._params.bias_tf_millis
        if bias_bucket != state.bias_bucket:
            state.bias_bucket = bias_bucket
            bias_bars = view.closed_bars(self._params.bias_tf_millis, self._params.bias_lookback_bars)
            state.bias = (
                0
                if len(bias_bars) <= self._params.atr_period + 2
                else SmcStructures.structure_bias(
                    bias_bars, self._params.atr_period, self._params.reversal_atr_mult
                )
            )

        struct_bucket = (now + 1) // self._params.struct_tf_millis
        if struct_bucket != state.struct_bucket:
            state.struct_bucket = struct_bucket
            state.plan = None if state.bias == 0 else self._build_plan(state, view)

        plan = state.plan
        if plan is None:
            return None

        if now - state.armed_at_ms > self._params.order_timeout_bars * BASE_INTERVAL_MILLIS:
            self._consume(state, plan.fvg_key)
            return None

        base = view.closed_bars(BASE_INTERVAL_MILLIS, 1)
        if not base:
            return None
        last_5m = base[-1]
        passed = (last_5m.close <= plan.limit) if plan.is_long else (last_5m.close >= plan.limit)
        if passed:
            self._consume(state, plan.fvg_key)
            return None

        score = min(1.0, float(plan.rr) / 3.0)
        return StrategySignal(
            strategy_id=self.ID,
            symbol=symbol,
            side="LONG" if plan.is_long else "SHORT",
            is_long=plan.is_long,
            entry_ref_price=plan.limit,
            stop_loss_price=plan.stop,
            take_profit_price=plan.take_profit,
            score=score,
            reason=plan.reason,
            bar_close_time=last_5m.close_time,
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
        if state.armed_key is not None:
            self._consume(state, state.armed_key)

    def _build_plan(self, state: _SymbolState, view: StrategyMarketView) -> _Plan | None:
        want_long = state.bias > 0
        struct_bars = view.closed_bars(self._params.struct_tf_millis, self._params.fvg_lookback_bars)
        if len(struct_bars) <= self._params.atr_period + 2:
            return None

        fvgs = SmcStructures.find_fvgs(
            struct_bars,
            self._params.atr_period,
            self._params.displacement_atr_mult,
        )
        cand: Fvg | None = None
        for f in reversed(fvgs):
            if f.bullish != want_long or f.key() in state.consumed_keys:
                continue
            if SmcStructures.mitigated(f, struct_bars) or SmcStructures.mid_touched(f, struct_bars):
                continue
            cand = f
            break
        if cand is None:
            state.armed_key = None
            return None

        swing_range = SmcStructures.swing_range(
            struct_bars, self._params.atr_period, self._params.reversal_atr_mult
        )
        if swing_range is None:
            return None

        limit = cand.mid()
        if self._params.discount_filter_on:
            eq = swing_range.equilibrium()
            in_zone = (limit < eq) if want_long else (limit > eq)
            if not in_zone:
                return None

        atr = SwingDetector.atr_series(struct_bars, self._params.atr_period)
        last_atr = atr[-1]
        if math.isfinite(last_atr) and last_atr > 0.0:
            buf = Decimal(str(last_atr * self._params.sl_buffer_atr_mult)).quantize(_Q8, rounding=ROUND_HALF_UP)
        else:
            buf = Decimal("0")

        stop = (cand.lower - buf) if want_long else (cand.upper + buf)
        take_profit = swing_range.high if want_long else swing_range.low

        risk = abs(limit - stop)
        if risk <= 0:
            return None
        sane = (stop < limit < take_profit) if want_long else (stop > limit > take_profit)
        if not sane:
            return None
        rr = (abs(take_profit - limit) / risk).quantize(_Q4, rounding=ROUND_HALF_UP)
        if rr < self._risk_policy.min_risk_reward:
            return None

        if state.armed_key is None or state.armed_key != cand.key():
            state.armed_key = cand.key()
            state.armed_at_ms = view.now_ms()

        side = "LONG" if want_long else "SHORT"
        reason = (
            f"FVG回补{side} zone=[{decimal_plain(cand.lower)},{decimal_plain(cand.upper)}] "
            f"limit={decimal_plain(limit)} rr={format(rr, 'f')}"
        )
        return _Plan(cand.key(), want_long, limit, stop, take_profit, rr, reason)

    @classmethod
    def _consume(cls, state: _SymbolState, key: int) -> None:
        state.consumed_keys[key] = None
        if len(state.consumed_keys) > cls.CONSUMED_CAP:
            state.consumed_keys.popitem(last=False)
        state.armed_key = None
        state.plan = None
