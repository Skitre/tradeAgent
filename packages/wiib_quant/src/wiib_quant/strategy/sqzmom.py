"""SQZMOM Squeeze Momentum strategy (SHORT-only on 4H release, LazyBear Pine parity)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from wiib_common.market import KlineBar
from wiib_quant.strategy.core import (
    SignalText,
    StrategyMarketView,
    StrategyRiskPolicy,
    StrategySignal,
    StrategySignalState,
    TradingStrategySpi,
)

_Q8 = Decimal("0.00000001")


@dataclass(frozen=True, slots=True)
class SqzMomParams:
    """SQZMOM parameters matching Java `SqzMomParams.defaults()`."""

    decision_tf_millis: int = 14_400_000  # 4H
    length: int = 20
    squeeze_min_bars: int = 6
    sl_atr_mult: float = 1.5
    tp_r_multiple: float = 2.0

    @classmethod
    def defaults(cls) -> SqzMomParams:
        return cls()


@dataclass(frozen=True, slots=True)
class SqzMomInd:
    """Indicator snapshot on latest closed decision bar."""

    val: float
    val_prev: float
    released: bool
    sqz_run_before: int
    sqz_now: bool
    atr: float


class SqueezeMomentumStrategy(TradingStrategySpi):
    """SHORT-only Squeeze Momentum breakout strategy (`SOLUSDT`, `DOGEUSDT`, `XRPUSDT`).

    - Evaluates strictly on 4H close: `(now_ms + 1) % decision_tf_millis == 0`
    - LazyBear squeeze (`L=20`): `sqz_on = pop_stdev(close, L) < SMA(TR, L)`, `sqz_off = pop_stdev > SMA(TR)`
    - Requires `sqz_run_before >= 6` releasing (`sqz_on[n-2] and sqz_off[n-1]`)
    - Requires accelerating negative LSMA momentum: `val < 0 and val < val_prev`
    - MARKET entry, `SL = close + 1.5*ATR`, `TP = close - 2.0*risk`, `maxLev = 5`
    """

    ID: str = "SQZMOM"
    DEFAULT_SYMBOLS: tuple[str, ...] = ("SOLUSDT", "DOGEUSDT", "XRPUSDT")

    def __init__(
        self,
        params: SqzMomParams | None = None,
        symbols: Sequence[str] | None = None,
    ) -> None:
        self._params = params or SqzMomParams.defaults()
        self._symbols = list(symbols) if symbols is not None else list(self.DEFAULT_SYMBOLS)
        self._risk_policy = StrategyRiskPolicy.defaults()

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
        if (view.now_ms() + 1) % self._params.decision_tf_millis != 0:
            return None

        min_bars = 2 * self._params.length + 1
        bars = view.closed_bars(
            self._params.decision_tf_millis,
            min_bars + self._params.squeeze_min_bars + 30,
        )
        if len(bars) < min_bars:
            return None

        ind = self.compute(bars, self._params.length)
        if ind is None or not ind.released or ind.sqz_run_before < self._params.squeeze_min_bars:
            return None
        if not (ind.val < 0.0 and ind.val < ind.val_prev) or not math.isfinite(ind.val):
            return None
        if not (ind.atr > 0.0):
            return None

        trig = bars[-1]
        entry_ref = trig.close
        stop = (entry_ref + Decimal(str(ind.atr * self._params.sl_atr_mult))).quantize(_Q8, rounding=ROUND_HALF_UP)
        risk = stop - entry_ref
        if risk <= 0:
            return None
        tp = (entry_ref - risk * Decimal(str(self._params.tp_r_multiple))).quantize(_Q8, rounding=ROUND_HALF_UP)
        if tp <= 0:
            return None

        reason = f"SQZMOM释放SHORT sqzRun={ind.sqz_run_before} val={ind.val:.4f}"
        score = min(1.0, ind.sqz_run_before / 12.0)
        return StrategySignal(
            strategy_id=self.ID,
            symbol=symbol,
            side="SHORT",
            is_long=False,
            entry_ref_price=entry_ref,
            stop_loss_price=stop,
            take_profit_price=tp,
            score=score,
            reason=reason,
            bar_close_time=trig.close_time,
            order_type="MARKET",
        )

    def signal_state(self, symbol: str, view: StrategyMarketView) -> StrategySignalState:
        tf_hours = self._params.decision_tf_millis // 3_600_000
        min_bars = 2 * self._params.length + 1
        bars = view.closed_bars(
            self._params.decision_tf_millis,
            min_bars + self._params.squeeze_min_bars + 30,
        )
        if len(bars) < min_bars:
            return StrategySignalState(
                strategy_id=self.ID,
                symbol=symbol,
                state=SignalText.of("warmup"),
                metrics=[
                    SignalText.of("warmup", tf=f"{tf_hours}H", have=len(bars), need=min_bars)
                ],
            )
        ind = self.compute(bars, self._params.length)
        if ind is None:
            return StrategySignalState(
                strategy_id=self.ID,
                symbol=symbol,
                state=SignalText.of("warmup"),
                metrics=[],
            )

        red_accel = math.isfinite(ind.val) and ind.val < 0.0 and ind.val < ind.val_prev
        if not math.isfinite(ind.val):
            momo = "na"
        elif ind.val < 0.0:
            momo = "redAccel" if red_accel else "redDecel"
        else:
            momo = "greenAccel" if ind.val > ind.val_prev else "greenDecel"

        cur_run = (ind.sqz_run_before + 1) if ind.sqz_now else 0
        if ind.sqz_now:
            if cur_run >= self._params.squeeze_min_bars:
                state = SignalText.of("sqzmom.full")
            else:
                state = SignalText.of("sqzmom.building", count=self._params.squeeze_min_bars - cur_run)
        elif ind.released and ind.sqz_run_before >= self._params.squeeze_min_bars:
            state = SignalText.of("sqzmom.fired" if red_accel else "sqzmom.skipped")
        else:
            state = SignalText.of("sqzmom.idle")

        return StrategySignalState(
            strategy_id=self.ID,
            symbol=symbol,
            state=state,
            metrics=[
                SignalText.of("sqzmom.squeeze", v="ON" if ind.sqz_now else "OFF"),
                SignalText.of("sqzmom.run", cur=cur_run, need=self._params.squeeze_min_bars),
                SignalText.of("sqzmom.momo", context=momo),
                SignalText.of("sqzmom.momoValue", v=f"{ind.val:.4f}"),
            ],
        )

    @staticmethod
    def compute(bars: Sequence[KlineBar], length: int) -> SqzMomInd | None:
        n = len(bars)
        if n < 2 * length + 1:
            return None
        c = [0.0] * n
        h = [0.0] * n
        lo = [0.0] * n
        tr = [0.0] * n
        for i, b in enumerate(bars):
            c[i] = float(b.close)
            h[i] = float(b.high)
            lo[i] = float(b.low)
            if i == 0:
                tr[0] = h[0] - lo[0]
            else:
                tr[i] = max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1]))

        on = [False] * n
        off = [False] * n
        d = [0.0] * n
        atr_last = 0.0

        for i in range(length - 1, n):
            start = i - length + 1
            basis = 0.0
            tr_sum = 0.0
            hh = -math.inf
            ll = math.inf
            for j in range(start, i + 1):
                basis += c[j]
                tr_sum += tr[j]
                if h[j] > hh:
                    hh = h[j]
                if lo[j] < ll:
                    ll = lo[j]
            basis /= length
            var = 0.0
            for j in range(start, i + 1):
                e = c[j] - basis
                var += e * e
            sd = math.sqrt(var / length)  # Population stdev (/ L), matching LazyBear Pine
            range_ma = tr_sum / length
            on[i] = sd < range_ma
            off[i] = sd > range_ma
            d[i] = c[i] - ((hh + ll) / 2.0 + basis) / 2.0
            atr_last = range_ma

        val = SqueezeMomentumStrategy.lsma_endpoint(d, n - 1, length)
        val_prev = SqueezeMomentumStrategy.lsma_endpoint(d, n - 2, length)
        released = off[n - 1] and on[n - 2]
        run = 0
        idx = n - 2
        while idx >= length - 1 and on[idx]:
            run += 1
            idx -= 1
        return SqzMomInd(val, val_prev, released, run, on[n - 1], atr_last)

    @staticmethod
    def lsma_endpoint(y: Sequence[float], end_idx: int, length: int) -> float:
        """OLS linear regression endpoint at x = length - 1 (Pine `linreg(src, len, 0)`)."""
        start = end_idx - length + 1
        sum_x = length * (length - 1) / 2.0
        sum_xx = (length - 1) * length * (2 * length - 1) / 6.0
        sum_y = 0.0
        sum_xy = 0.0
        for k in range(length):
            yk = y[start + k]
            sum_y += yk
            sum_xy += k * yk
        slope = (length * sum_xy - sum_x * sum_y) / (length * sum_xx - sum_x * sum_x)
        intercept = (sum_y - slope * sum_x) / length
        return intercept + slope * (length - 1)
