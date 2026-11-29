"""TURTLE Donchian channel breakout strategy (4H 90-bar entry / 15-bar channel exit)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from wiib_common.market import KlineBar
from wiib_common.schemas import FuturesPositionDTO
from wiib_quant.strategy.core import (
    BASE_INTERVAL_MILLIS,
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


@dataclass(frozen=True, slots=True)
class TurtleParams:
    """TURTLE strategy parameters matching Java `TurtleParams.defaults()`."""

    decision_tf_millis: int = 14_400_000  # 4H
    entry_lookback: int = 90
    exit_lookback: int = 15
    atr_period: int = 20
    stop_atr_mult: float = 2.0
    stop_entry: bool = True

    @classmethod
    def defaults(cls) -> TurtleParams:
        return cls()


@dataclass(frozen=True, slots=True)
class _ChannelCache:
    bucket_id: int
    upper: Decimal
    lower: Decimal
    atr: float


class TurtleStrategy(TradingStrategySpi):
    """TURTLE 4H Donchian trend-following breakout strategy (`SOLUSDT`, `ETHUSDT`, `DOGEUSDT`, `BNBUSDT`).

    - `maxLeverage = 20`, no fixed TP (`take_profit_price = None`)
    - Intraday `STOP` mode (`stop_entry=True`): reaffirms STOP on closer channel bound every 5m
    - Close-confirmed `MARKET` mode (`stop_entry=False`): evaluates on 4H close vs prior 90 bars
    - `SL = entry -/+ 2.0 * ATR(20)`
    - `on_position_bar_closed`: exits via `CHANNEL_EXIT` when 4H close breaches prior 15-bar channel
    """

    ID: str = "TURTLE"
    DEFAULT_SYMBOLS: tuple[str, ...] = ("SOLUSDT", "ETHUSDT", "DOGEUSDT", "BNBUSDT")

    def __init__(
        self,
        params: TurtleParams | None = None,
        symbols: Sequence[str] | None = None,
    ) -> None:
        self._params = params or TurtleParams.defaults()
        self._symbols = list(symbols) if symbols is not None else list(self.DEFAULT_SYMBOLS)
        self._risk_policy = StrategyRiskPolicy(Decimal("1.2"), 20, 0.01)
        self._channel_cache: dict[str, _ChannelCache] = {}

    def id(self) -> str:
        return self.ID

    def symbols(self) -> list[str]:
        return list(self._symbols)

    def risk_policy(self) -> StrategyRiskPolicy:
        return self._risk_policy

    def on_bar_closed(self, symbol: str, view: StrategyMarketView) -> StrategySignal | None:
        if symbol not in self._symbols or view.has_base_gap():
            return None
        if self._params.stop_entry:
            return self._stop_entry_signal(symbol, view)
        if not self._decision_bucket_closed(view):
            return None

        need = max(self._params.entry_lookback + 1, self._params.atr_period + 1)
        bars = view.closed_bars(self._params.decision_tf_millis, need)
        if len(bars) < need:
            return None

        trigger = bars[-1]
        history = bars[len(bars) - self._params.entry_lookback - 1 : len(bars) - 1]
        upper = self._max_high(history)
        lower = self._min_low(history)
        atr = self._last_atr(bars)
        if not (atr > 0.0) or not math.isfinite(atr):
            return None

        if trigger.close > upper:
            return self._build_signal(symbol, True, trigger.close, upper, atr, trigger.close_time, "MARKET")
        if trigger.close < lower:
            return self._build_signal(symbol, False, trigger.close, lower, atr, trigger.close_time, "MARKET")
        return None

    def _stop_entry_signal(self, symbol: str, view: StrategyMarketView) -> StrategySignal | None:
        bucket_id = (view.now_ms() + 1) // self._params.decision_tf_millis
        cache = self._channel_cache.get(symbol)
        if cache is None or cache.bucket_id != bucket_id:
            need = max(self._params.entry_lookback, self._params.atr_period + 1)
            buckets = view.closed_bars(self._params.decision_tf_millis, need)
            if len(buckets) < need:
                return None
            history = buckets[-self._params.entry_lookback :]
            atr = self._last_atr(buckets)
            if not (atr > 0.0) or not math.isfinite(atr):
                return None
            cache = _ChannelCache(bucket_id, self._max_high(history), self._min_low(history), atr)
            self._channel_cache[symbol] = cache

        base = view.closed_bars(BASE_INTERVAL_MILLIS, 1)
        if not base:
            return None
        last_5m = base[-1]
        close = last_5m.close
        upper = cache.upper
        lower = cache.lower
        near_long = abs(upper - close) <= abs(close - lower)
        if near_long:
            return self._build_signal(symbol, True, upper, upper, cache.atr, last_5m.close_time, "STOP")
        return self._build_signal(symbol, False, lower, lower, cache.atr, last_5m.close_time, "STOP")

    def on_position_bar_closed(
        self,
        symbol: str,
        position: FuturesPositionDTO,
        view: StrategyMarketView,
        tools: TradingOperations,
    ) -> None:
        if symbol not in self._symbols or view.has_base_gap() or not self._decision_bucket_closed(view):
            return
        need = self._params.exit_lookback + 1
        bars = view.closed_bars(self._params.decision_tf_millis, need)
        if len(bars) < need:
            return

        current = bars[-1]
        history = bars[len(bars) - self._params.exit_lookback - 1 : len(bars) - 1]
        is_long = position.side.upper() == "LONG"
        should_exit = (current.close < self._min_low(history)) if is_long else (current.close > self._max_high(history))
        if should_exit:
            tools.close_position_with_reason(position.id, position.quantity, "CHANNEL_EXIT")

    def signal_state(self, symbol: str, view: StrategyMarketView) -> StrategySignalState:
        tf_hours = self._params.decision_tf_millis // 3_600_000
        need = max(self._params.entry_lookback, self._params.atr_period + 1)
        buckets = view.closed_bars(self._params.decision_tf_millis, need)
        if len(buckets) < need:
            return StrategySignalState(
                strategy_id=self.ID,
                symbol=symbol,
                state=SignalText.of("warmup"),
                metrics=[SignalText.of("warmup", tf=f"{tf_hours}H", have=len(buckets), need=need)],
            )

        history = buckets[-self._params.entry_lookback :]
        upper = self._max_high(history)
        lower = self._min_low(history)
        base = view.closed_bars(BASE_INTERVAL_MILLIS, 1)
        close = buckets[-1].close if not base else base[-1].close
        px = float(close)
        up_gap = (float(upper) - px) / px * 100.0 if px > 0 else math.nan
        dn_gap = (float(lower) - px) / px * 100.0 if px > 0 else math.nan
        near_long = abs(upper - close) <= abs(close - lower)

        if self._params.stop_entry:
            state = SignalText.of("turtle.stopLong" if near_long else "turtle.stopShort")
        else:
            state = SignalText.of("turtle.waitClose", tf=f"{tf_hours}H")

        return StrategySignalState(
            strategy_id=self.ID,
            symbol=symbol,
            state=state,
            metrics=[
                SignalText.of("turtle.upper", n=self._params.entry_lookback, v=decimal_plain(upper)),
                SignalText.of("turtle.lower", n=self._params.entry_lookback, v=decimal_plain(lower)),
                SignalText.of("price", v=decimal_plain(close)),
                SignalText.of("turtle.toUpper", v=f"{up_gap:+.2f}%"),
                SignalText.of("turtle.toLower", v=f"{dn_gap:+.2f}%"),
            ],
        )

    def _build_signal(
        self,
        symbol: str,
        is_long: bool,
        entry_ref: Decimal,
        channel: Decimal,
        atr: float,
        bar_close_time: int,
        order_type: str,
    ) -> StrategySignal:
        distance = Decimal(str(atr * self._params.stop_atr_mult))
        stop = ((entry_ref - distance) if is_long else (entry_ref + distance)).quantize(_Q8, rounding=ROUND_HALF_UP)
        side = "LONG" if is_long else "SHORT"
        mode_zh = "盘中触价" if order_type == "STOP" else "突破"
        reason = f"Turtle{side} {self._params.entry_lookback}桶{mode_zh} channel={format(channel, 'f')} atr={atr:.8f}"
        return StrategySignal(
            strategy_id=self.ID,
            symbol=symbol,
            side=side,
            is_long=is_long,
            entry_ref_price=entry_ref,
            stop_loss_price=stop,
            take_profit_price=None,
            score=1.0,
            reason=reason,
            bar_close_time=bar_close_time,
            order_type=order_type,
        )

    def _decision_bucket_closed(self, view: StrategyMarketView) -> bool:
        now = view.now_ms()
        return now > 0 and (now + 1) % self._params.decision_tf_millis == 0

    def _last_atr(self, bars: Sequence[KlineBar]) -> float:
        return SwingDetector.atr_series(bars, self._params.atr_period)[-1]

    @staticmethod
    def _max_high(bars: Sequence[KlineBar]) -> Decimal:
        return max(b.high for b in bars)

    @staticmethod
    def _min_low(bars: Sequence[KlineBar]) -> Decimal:
        return min(b.low for b in bars)
