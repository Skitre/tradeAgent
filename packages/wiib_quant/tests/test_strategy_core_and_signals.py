"""Tests for strategy core primitives, PositionSizer, SwingDetector, all 4 strategies, and execution tracks."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest

from wiib_common.market import KlineBar, TradeFilterDefaults
from wiib_common.schemas import FuturesOrderResponse, FuturesPositionDTO
from wiib_quant.strategy import (
    BASE_INTERVAL_MILLIS,
    ExecutionPriceConsumer,
    FiboLevels,
    FiboParams,
    FiboRetracementStrategy,
    ForceOrderRecord,
    FvgFillStrategy,
    LiquidationCascadeLeg,
    PivotType,
    PositionSizer,
    SimExecutionService,
    SmcParams,
    SmcStructures,
    SqueezeMomentumStrategy,
    SqzMomParams,
    StrategyAccountRegistry,
    StrategyRiskPolicy,
    StrategyRuntime,
    StrategySignal,
    StrategySignalRecorder,
    SwingDetector,
    TestnetExecutionService,
    TestnetOrderResponse,
    TestnetPositionRisk,
    TradingOperations,
    TurtleParams,
    TurtleStrategy,
    WindowedMarketView,
    default_live_strategies,
)


def make_5m_bar(
    index: int,
    o: float,
    h: float,
    lo: float,
    c: float,
    v: float = 100.0,
    start_ms: int = 1_704_067_200_000,  # 2024-01-01T00:00:00Z (aligned to 4H/1H/15m/5m)
) -> KlineBar:
    open_t = start_ms + index * BASE_INTERVAL_MILLIS
    return KlineBar(
        open_time=open_t,
        close_time=open_t + BASE_INTERVAL_MILLIS - 1,
        open=Decimal(str(o)),
        high=Decimal(str(h)),
        low=Decimal(str(lo)),
        close=Decimal(str(c)),
        volume=Decimal(str(v)),
    )


def make_bar(open_ms: int, interval_ms: int, o: float, h: float, lo: float, c: float, v: float = 10.0) -> KlineBar:
    return KlineBar(
        open_time=open_ms,
        close_time=open_ms + interval_ms - 1,
        open=Decimal(str(o)),
        high=Decimal(str(h)),
        low=Decimal(str(lo)),
        close=Decimal(str(c)),
        volume=Decimal(str(v)),
    )


# ==================== PositionSizer ====================


def test_position_sizer_risk_formula_and_margin_cap_and_filters() -> None:
    policy = StrategyRiskPolicy(min_risk_reward=Decimal("1.2"), max_leverage=5, risk_per_trade_pct=0.01)
    assert PositionSizer.effective_leverage(20, policy) == 5
    assert PositionSizer.effective_leverage(3, policy) == 3
    assert PositionSizer.effective_leverage(0, policy) == 1

    # 1% risk on $10,000 equity = $100; risk distance = 1000 -> raw qty = 0.1 BTC
    # Notional = 0.1 * 50000 = $5000; margin @ 5x = $1000 <= 15% ($1500) -> no cap
    qty = PositionSizer.risk_sized_qty(
        equity=Decimal("10000"),
        entry=Decimal("50000"),
        stop_loss=Decimal("49000"),
        policy=policy,
        effective_leverage=5,
        trade_filter=TradeFilterDefaults.futures("BTCUSDT"),
    )
    assert qty == Decimal("0.100")

    # Very tight stop ($100 distance) -> risk qty = 1.0 BTC -> margin = $10,000 > $1,500 (15% cap)
    # Clamped qty = 1500 * 5 / 50000 = 0.150 BTC
    capped_qty = PositionSizer.risk_sized_qty(
        equity=Decimal("10000"),
        entry=Decimal("50000"),
        stop_loss=Decimal("49900"),
        policy=policy,
        effective_leverage=5,
        trade_filter=TradeFilterDefaults.futures("BTCUSDT"),
    )
    assert capped_qty == Decimal("0.150")

    # Below minNotional ($50 for BTCUSDT): 0.0005 BTC * 50000 = $25 -> 0
    tiny_qty = PositionSizer.risk_sized_qty(
        equity=Decimal("100"),
        entry=Decimal("50000"),
        stop_loss=Decimal("48000"),
        policy=policy,
        effective_leverage=5,
        trade_filter=TradeFilterDefaults.futures("BTCUSDT"),
    )
    assert tiny_qty == Decimal("0")

    # Step size floor alignment (SOLUSDT step=0.01, minNotional=5)
    sol_qty = PositionSizer.risk_sized_qty(
        equity=Decimal("10000"),
        entry=Decimal("100"),
        stop_loss=Decimal("93"),  # 100 / 7 = 14.28571428 -> floored to 14.28
        policy=policy,
        effective_leverage=5,
        trade_filter=TradeFilterDefaults.futures("SOLUSDT"),
    )
    assert sol_qty == Decimal("14.28")


# ==================== WindowedMarketView & LiquidationCascadeLeg ====================


def test_windowed_market_view_resampling_capacity_and_gap_detection() -> None:
    view = WindowedMarketView(max_bars=10)
    # Append 7 bars (2 full 15m buckets + 1 incomplete 5m bar)
    for i in range(7):
        view.append(make_5m_bar(i, 100 + i, 105 + i, 95 + i, 101 + i, v=10))
    assert not view.has_base_gap()

    # Duplicate / out-of-order ignored
    view.append(make_5m_bar(6, 999, 999, 999, 999))
    assert len(view) == 7

    bars_15m = view.closed_bars(900_000, 10)
    assert len(bars_15m) == 2
    assert bars_15m[0].open == Decimal("100")
    assert bars_15m[0].close == Decimal("103")
    assert bars_15m[0].volume == Decimal("30")

    # Introduce a missing 5m bar gap (jump from index 6 to index 8)
    view.append(make_5m_bar(8, 108, 110, 106, 109))
    assert view.has_base_gap()
    assert "缺口" in (view.base_gap_description() or "")

    # Rolling eviction clears gap once gap slides out of window
    for i in range(9, 25):
        view.append(make_5m_bar(i, 100, 102, 99, 101))
    assert len(view) == 10
    assert not view.has_base_gap()


def test_liquidation_cascade_leg_tags() -> None:
    assert LiquidationCascadeLeg.evaluate([], True) == "liq_cascade=ABSENT"
    orders = [
        ForceOrderRecord("BTCUSDT", "SELL", Decimal("300000")),
        ForceOrderRecord("BTCUSDT", "SELL", Decimal("250000")),
        ForceOrderRecord("BTCUSDT", "BUY", Decimal("100000")),
    ]
    assert LiquidationCascadeLeg.evaluate(orders, True, Decimal("500000")) == "liq_cascade=PASS"
    assert LiquidationCascadeLeg.evaluate(orders, False, Decimal("500000")) == "liq_cascade=FAIL"


# ==================== SwingDetector Anti-Repaint ====================


def test_swing_detector_anti_repaint_invariant() -> None:
    # Build alternating trend legs: flat warmup -> rally -> pullback -> rally -> drop
    prices = (
        [100.0] * 16
        + [100.0 + i * 2.0 for i in range(1, 15)]  # peaks at 128
        + [128.0 - i * 3.0 for i in range(1, 12)]  # troughs at 95
        + [95.0 + i * 3.5 for i in range(1, 12)]   # peaks at 133.5
        + [133.5 - i * 4.0 for i in range(1, 10)]  # confirms HIGH at 133.5
    )
    bars = [make_bar(i * 900_000, 900_000, p, p + 1.0, p - 1.0, p) for i, p in enumerate(prices)]

    full_pivots = SwingDetector.confirmed_pivots(bars, atr_period=14, reversal_atr_mult=2.0)
    assert len(full_pivots) >= 2
    assert {p.type for p in full_pivots} == {PivotType.HIGH, PivotType.LOW}

    # Anti-repaint: every prefix's confirmed pivots must be an exact prefix of full_pivots
    prev_len = 0
    for end in range(16, len(bars) + 1):
        prefix_pivots = SwingDetector.confirmed_pivots(bars[:end], atr_period=14, reversal_atr_mult=2.0)
        assert len(prefix_pivots) >= prev_len
        assert prefix_pivots == full_pivots[: len(prefix_pivots)]
        prev_len = len(prefix_pivots)


# ==================== FIBO Strategy ====================


def test_fibo_strategy_generates_limit_signal_with_htf_trend_gate_and_consumes_leg() -> None:
    assert [s.id() for s in default_live_strategies()] == ["FIBO", "SQZMOM", "TURTLE"]

    # Grid math check
    grid = FiboLevels.FiboGrid(Decimal("100"), Decimal("200"), True)
    assert grid.retracement(0.66) == Decimal("134.00")
    assert grid.extension(1.0) == Decimal("200.0")

    # Build >= 201h of 5m bars (2420+ bars) in steady uptrend so 1h close > SMA50 > SMA200,
    # then carve a clean 15m LOW -> HIGH confirmed impulse leg with slight pullback (above 0.66).
    view = WindowedMarketView(max_bars=14_000)
    idx = 0
    # 210 hours of gradual uptrend (2520 bars) from 100 -> 200
    for h_idx in range(210 * 12):
        p = 100.0 + (h_idx / (210 * 12)) * 100.0
        view.append(make_5m_bar(idx, p, p + 0.5, p - 0.5, p))
        idx += 1

    # Dip to establish a confirmed LOW around 190
    for step in range(12):  # 4 x 15m bars
        p = 200.0 - (step + 1) * 1.0
        view.append(make_5m_bar(idx, p, p + 0.4, p - 0.4, p))
        idx += 1
    # Strong rally to 230 (leg length 40 >> 4*ATR)
    for step in range(18):  # 6 x 15m bars
        p = 188.0 + (step + 1) * 2.4
        view.append(make_5m_bar(idx, p, p + 0.4, p - 0.4, p))
        idx += 1
    # Pullback to ~220 (reverses > 2*ATR from 231.2 confirming HIGH, yet stays above 0.66 retracement ~203)
    for step in range(9):  # 3 x 15m bars
        p = 231.0 - (step + 1) * 1.2
        view.append(make_5m_bar(idx, p, p + 0.3, p - 0.3, p))
        idx += 1

    strat = FiboRetracementStrategy(FiboParams.defaults(), ["BTCUSDT"])
    sig = strat.on_bar_closed("BTCUSDT", view)
    assert sig is not None
    assert sig.strategy_id == "FIBO"
    assert sig.side == "LONG"
    assert sig.order_type == "LIMIT"
    assert sig.stop_loss_price < sig.entry_ref_price
    assert sig.take_profit_price is not None and sig.take_profit_price > sig.entry_ref_price

    # Signal state reports armed
    st = strat.signal_state("BTCUSDT", view)
    assert st.state.key == "fibo.armed"

    # Once filled, leg is permanently consumed -> no duplicate signal on same leg
    strat.on_position_opened("BTCUSDT", sig, 1, sig.entry_ref_price, view, None)
    assert strat.on_bar_closed("BTCUSDT", view) is None
    assert strat.signal_state("BTCUSDT", view).state.key == "fibo.noLeg"


# ==================== SQZMOM Strategy ====================


def test_sqzmom_strategy_short_only_on_4h_release() -> None:
    view = WindowedMarketView(max_bars=14_000)
    # Build 50 x 4H bars (= 50 * 48 = 2400 5m bars)
    # Bars 0..34: calm, Bars 35..48: tight close stdev with wide wicks (TR > stdev => sqzOn >= 10),
    # Bar 49: sharp bearish breakdown (close drops hard -> stdev > SMA(TR) => sqzOff + negative accel LSMA)
    idx = 0
    for b4h in range(50):
        if b4h < 49:
            # Oscillate closes very slightly around 100 while high-low wicks are 6.0 wide -> TR=6, stdev ~ 0.1 -> sqzOn
            base = 100.0 + (0.05 if b4h % 2 == 0 else -0.05)
            h_4h, l_4h, c_4h = base + 3.0, base - 3.0, base
        else:
            # Breakdown bar: huge close drop from 100 -> 60 -> stdev spikes > SMA(TR), LSMA sharply negative
            base = 100.0
            h_4h, l_4h, c_4h = 100.5, 59.5, 60.0

        for sub in range(48):
            if sub == 0:
                o, hi, lo, cl = base, h_4h, l_4h, base
            elif sub == 47:
                o, hi, lo, cl = base, max(base, c_4h), min(base, c_4h), c_4h
            else:
                o, hi, lo, cl = base, base + 0.1, base - 0.1, base
            view.append(make_5m_bar(idx, o, hi, lo, cl))
            idx += 1

    strat = SqueezeMomentumStrategy(SqzMomParams.defaults(), ["SOLUSDT"])
    # On exact 4H boundary -> SHORT MARKET signal
    sig = strat.on_bar_closed("SOLUSDT", view)
    assert sig is not None
    assert sig.strategy_id == "SQZMOM"
    assert sig.side == "SHORT"
    assert not sig.is_long
    assert sig.order_type == "MARKET"
    assert sig.stop_loss_price > sig.entry_ref_price
    assert sig.take_profit_price is not None and sig.take_profit_price < sig.entry_ref_price
    assert strat.signal_state("SOLUSDT", view).state.key == "sqzmom.fired"

    # Next 5m bar is NOT a 4H close -> must return None
    view.append(make_5m_bar(idx, 60.0, 61.0, 59.0, 60.5))
    assert strat.on_bar_closed("SOLUSDT", view) is None

    # Verify bullish breakout (upward mirror) produces NO signal (SHORT-only)
    bull_view = WindowedMarketView(max_bars=14_000)
    idx2 = 0
    for b4h in range(50):
        if b4h < 49:
            base = 100.0 + (0.05 if b4h % 2 == 0 else -0.05)
            h_4h, l_4h, c_4h = base + 3.0, base - 3.0, base
        else:
            base = 100.0
            h_4h, l_4h, c_4h = 140.5, 99.5, 140.0
        for sub in range(48):
            if sub == 0:
                o, hi, lo, cl = base, h_4h, l_4h, base
            elif sub == 47:
                o, hi, lo, cl = base, max(base, c_4h), min(base, c_4h), c_4h
            else:
                o, hi, lo, cl = base, base + 0.1, base - 0.1, base
            bull_view.append(make_5m_bar(idx2, o, hi, lo, cl))
            idx2 += 1
    assert strat.on_bar_closed("SOLUSDT", bull_view) is None


# ==================== TURTLE Strategy ====================


class _RecordingOps(TradingOperations):
    def __init__(self) -> None:
        self.closed: list[tuple[int, Decimal | None, str]] = []

    def open_position(self, *args: Any, **kwargs: Any) -> str:
        return "ok"

    def close_position(self, position_id: int, quantity: Decimal | None) -> str:
        self.closed.append((position_id, quantity, "SIGNAL_CLOSE"))
        return "ok"

    def close_position_with_reason(self, position_id: int, quantity: Decimal | None, reason: str) -> str:
        self.closed.append((position_id, quantity, reason))
        return "ok"

    def set_stop_loss(self, position_id: int, stop_loss_price: Decimal, quantity: Decimal | None) -> str:
        return "ok"

    def set_take_profit(self, position_id: int, take_profit_price: Decimal, quantity: Decimal | None) -> str:
        return "ok"


def test_turtle_strategy_stop_entry_and_channel_exit() -> None:
    view = WindowedMarketView(max_bars=14_000)
    # 92 x 4H bars with range [90, 110], ending close near 108 (closer to upper=110 -> LONG STOP)
    idx = 0
    for b4h in range(92):
        lo_p = 90.0 if b4h < 70 else 95.0
        hi_p = 110.0
        cl_p = 108.0 if b4h == 91 else 100.0
        for sub in range(48):
            o = 100.0 if sub == 0 else cl_p
            hi = hi_p if sub == 0 else max(o, cl_p) + 0.5
            lo = lo_p if sub == 0 else min(o, cl_p) - 0.5
            view.append(make_5m_bar(idx, o, hi, lo, cl_p))
            idx += 1

    strat = TurtleStrategy(TurtleParams.defaults(), ["SOLUSDT"])
    assert strat.risk_policy().max_leverage == 20
    sig = strat.on_bar_closed("SOLUSDT", view)
    assert sig is not None
    assert sig.strategy_id == "TURTLE"
    assert sig.side == "LONG"
    assert sig.order_type == "STOP"
    assert sig.entry_ref_price == Decimal("110.0")
    assert sig.take_profit_price is None
    assert sig.stop_loss_price < sig.entry_ref_price

    # Append a 4H bar closing below prior 15-bar low (95.0) -> triggers CHANNEL_EXIT on LONG
    for _sub in range(48):
        view.append(make_5m_bar(idx, 96.0, 96.5, 92.0, 93.0))
        idx += 1

    pos = FuturesPositionDTO(
        id=42,
        user_id=1,
        symbol="SOLUSDT",
        side="LONG",
        leverage=20,
        quantity=Decimal("10"),
        entry_price=Decimal("110"),
        margin=Decimal("55"),
        status="OPEN",
    )
    ops = _RecordingOps()
    strat.on_position_bar_closed("SOLUSDT", pos, view, ops)
    assert ops.closed == [(42, Decimal("10"), "CHANNEL_EXIT")]


# ==================== SMC_FVG Strategy & Structures ====================


def test_smc_structures_and_fvg_fill_strategy() -> None:
    # Unit test SmcStructures.find_fvgs, mitigated, mid_touched
    bars = [make_bar(i * 3_600_000, 3_600_000, 100, 101, 99, 100) for i in range(16)]
    # Bar 16 (b1): high=101; Bar 17 (b2): huge displacement body 101 -> 115; Bar 18 (b3): low=112
    bars.append(make_bar(16 * 3_600_000, 3_600_000, 100, 101, 99.5, 100.5))
    bars.append(make_bar(17 * 3_600_000, 3_600_000, 101, 116, 100.5, 115))
    bars.append(make_bar(18 * 3_600_000, 3_600_000, 115, 118, 112, 117))
    fvgs = SmcStructures.find_fvgs(bars, atr_period=14, displacement_atr_mult=1.5)
    assert len(fvgs) == 1
    fvg = fvgs[0]
    assert fvg.bullish
    assert fvg.lower == Decimal("101")
    assert fvg.upper == Decimal("112")
    assert fvg.mid() == Decimal("106.5")
    assert not SmcStructures.mitigated(fvg, bars)
    assert not SmcStructures.mid_touched(fvg, bars)

    # Touch mid -> mid_touched True, mitigated False
    bars.append(make_bar(19 * 3_600_000, 3_600_000, 117, 117, 106, 110))
    assert SmcStructures.mid_touched(fvg, bars)
    assert not SmcStructures.mitigated(fvg, bars)

    # Break below lower -> mitigated True
    bars.append(make_bar(20 * 3_600_000, 3_600_000, 110, 111, 100, 102))
    assert SmcStructures.mitigated(fvg, bars)

    # End-to-end FvgFillStrategy with 4h HH+HL bias & 1h bullish FVG in discount zone
    class _FakeView(WindowedMarketView):
        def __init__(self, bars_4h: list[KlineBar], bars_1h: list[KlineBar], last_5m: KlineBar) -> None:
            super().__init__(100)
            self._b4 = bars_4h
            self._b1 = bars_1h
            self._b5 = last_5m

        def closed_bars(self, horizon_millis: int, max_count: int) -> list[KlineBar]:
            if horizon_millis == 14_400_000:
                return self._b4[-max_count:]
            if horizon_millis == 3_600_000:
                return self._b1[-max_count:]
            return [self._b5]

        def has_base_gap(self) -> bool:
            return False

        def now_ms(self) -> int:
            return self._b5.close_time

    # 4H HH+HL series: low1=100 -> high1=130 -> low2=110 -> high2=150 -> pullback to 138 confirms high2
    p4 = (
        [105.0] * 16
        + [104.0, 102.0, 100.0, 106.0, 112.0, 120.0, 130.0]  # LOW 100, HIGH 130
        + [124.0, 118.0, 110.0, 116.0, 125.0, 138.0, 150.0]  # LOW 110, HIGH 150
        + [142.0, 135.0]                                     # confirms HIGH 150
    )
    bars_4h = [make_bar(i * 14_400_000, 14_400_000, p, p + 0.5, p - 0.5, p) for i, p in enumerate(p4)]
    assert SmcStructures.structure_bias(bars_4h, 14, 2.0) == 1

    # 1H series with swing range [100, 160] (eq=130) and an unmitigated bullish FVG in discount [108, 114] (mid=111 < 130)
    p1 = (
        [120.0] * 16
        + [115.0, 108.0, 100.0, 108.0, 120.0, 140.0, 160.0]  # LOW 100, HIGH 160
        + [150.0, 138.0, 126.0, 116.0, 107.0]                # confirms HIGH 160, pulls down to 107
    )
    bars_1h = [make_bar(i * 3_600_000, 3_600_000, p, p + 0.5, p - 0.5, p) for i, p in enumerate(p1)]
    t_base = len(bars_1h) * 3_600_000
    # Add 3-bar bullish FVG in discount: b1 high=108, b2 strong body 108->126, b3 low=120 -> mid=114 < eq=130, TP=160
    bars_1h.append(make_bar(t_base, 3_600_000, 107, 108, 106.5, 107.5))
    bars_1h.append(make_bar(t_base + 3_600_000, 3_600_000, 108, 127, 107.5, 126))
    bars_1h.append(make_bar(t_base + 2 * 3_600_000, 3_600_000, 126, 128, 120, 127))
    last_5m = make_bar(t_base + 3 * 3_600_000 - BASE_INTERVAL_MILLIS, BASE_INTERVAL_MILLIS, 126.5, 127.5, 126.0, 127.0)

    smc = FvgFillStrategy(SmcParams.defaults(), ["BTCUSDT"])
    sig = smc.on_bar_closed("BTCUSDT", _FakeView(bars_4h, bars_1h, last_5m))
    assert sig is not None
    assert sig.strategy_id == "SMC_FVG"
    assert sig.side == "LONG"
    assert sig.order_type == "LIMIT"
    assert sig.entry_ref_price == Decimal("114")
    assert sig.take_profit_price == Decimal("160.5")

    # Fill consumes FVG key permanently
    smc.on_position_opened("BTCUSDT", sig, 99, sig.entry_ref_price, None, None)
    assert smc.on_bar_closed("BTCUSDT", _FakeView(bars_4h, bars_1h, last_5m)) is None


# ==================== Execution Services & Consumer ====================


class _FakeSimClient:
    def __init__(self) -> None:
        self.accounts: dict[str, int] = {}
        self.next_uid = 1000
        self.next_order_id = 1
        self.next_pos_id = 10
        self.equity = Decimal("10000")
        self.open_orders: dict[int, FuturesOrderResponse] = {}
        self.positions: dict[int, FuturesPositionDTO] = {}
        self.cancelled: list[int] = []
        self.closed_reqs: list[Any] = []
        self.fail_open_with_timeout = False

    async def ensure_account(self, username: str, initial_balance: Decimal) -> int:
        if username not in self.accounts:
            self.next_uid += 1
            self.accounts[username] = self.next_uid
        return self.accounts[username]

    async def get_balance_detail(self, user_id: int) -> dict[str, Any]:
        return {"balance": str(self.equity), "equity": str(self.equity)}

    async def get_equity(self, user_id: int) -> Decimal:
        return self.equity

    async def get_positions(self, user_id: int, symbol: str | None = None) -> list[FuturesPositionDTO]:
        return [p for p in self.positions.values() if p.user_id == user_id and (symbol is None or p.symbol == symbol)]

    async def get_all_positions(self, user_id: int) -> list[FuturesPositionDTO]:
        return await self.get_positions(user_id, None)

    async def get_closed_positions(self, user_id: int, limit: int = 200) -> list[FuturesPositionDTO]:
        return []

    async def get_pending_orders(self, user_id: int, symbol: str | None = None) -> list[FuturesOrderResponse]:
        return [
            o
            for o in self.open_orders.values()
            if o.user_id == user_id and o.status == "PENDING" and (symbol is None or o.symbol == symbol)
        ]

    async def get_order(self, user_id: int, order_id: int) -> FuturesOrderResponse:
        return self.open_orders[order_id]

    async def open_position(self, user_id: int, req: Any) -> FuturesOrderResponse:
        if self.fail_open_with_timeout:
            raise TimeoutError("sim timeout")
        oid = self.next_order_id
        self.next_order_id += 1
        if req.order_type == "MARKET":
            pid = self.next_pos_id
            self.next_pos_id += 1
            pos = FuturesPositionDTO(
                id=pid,
                user_id=user_id,
                symbol=req.symbol,
                side=req.side,
                leverage=req.leverage,
                quantity=req.quantity,
                entry_price=Decimal("100"),
                margin=Decimal("50"),
                status="OPEN",
                created_at=datetime.now(tz=UTC).replace(tzinfo=None),
            )
            self.positions[pid] = pos
            resp = FuturesOrderResponse(
                order_id=oid,
                user_id=user_id,
                position_id=pid,
                symbol=req.symbol,
                order_side=f"OPEN_{req.side}",
                order_type="MARKET",
                quantity=req.quantity,
                leverage=req.leverage,
                filled_price=Decimal("100"),
                status="FILLED",
            )
        else:
            resp = FuturesOrderResponse(
                order_id=oid,
                user_id=user_id,
                symbol=req.symbol,
                order_side=f"OPEN_{req.side}",
                order_type="LIMIT",
                quantity=req.quantity,
                leverage=req.leverage,
                limit_price=req.limit_price,
                status="PENDING",
            )
        self.open_orders[oid] = resp
        return resp

    async def close_position(self, user_id: int, req: Any) -> FuturesOrderResponse:
        self.closed_reqs.append(req)
        pos = self.positions.get(req.position_id)
        if pos is not None:
            pos.status = "CLOSED"
        return FuturesOrderResponse(
            order_id=999,
            user_id=user_id,
            position_id=req.position_id,
            symbol=pos.symbol if pos else "SOLUSDT",
            order_side="CLOSE_LONG",
            order_type="MARKET",
            quantity=req.quantity,
            leverage=1,
            status="FILLED",
        )

    async def cancel_order(self, user_id: int, order_id: int) -> FuturesOrderResponse:
        self.cancelled.append(order_id)
        order = self.open_orders[order_id]
        order.status = "CANCELLED"
        return order


@pytest.mark.asyncio
async def test_sim_execution_state_machine_and_price_consumer() -> None:
    sim_client = _FakeSimClient()
    turtle = TurtleStrategy(TurtleParams.defaults(), ["SOLUSDT"])
    registry = StrategyAccountRegistry(sim_client, [turtle])
    await registry.ensure_accounts_on_startup()

    exec_svc = SimExecutionService(
        sim_client,
        registry,
        enabled=True,
        symbols_csv="SOLUSDT,BTCUSDT",
        leverage=20,
        order_timeout_bars=12,
        retry_interval_sec=0.0,
    )

    stop_sig = StrategySignal(
        strategy_id="TURTLE",
        symbol="SOLUSDT",
        side="LONG",
        is_long=True,
        entry_ref_price=Decimal("110"),
        stop_loss_price=Decimal("100"),
        take_profit_price=None,
        score=1.0,
        reason="test",
        bar_close_time=BASE_INTERVAL_MILLIS - 1,
        order_type="STOP",
    )
    await exec_svc.on_signal("SOLUSDT", stop_sig, turtle)
    assert exec_svc.get_state_name("TURTLE", "SOLUSDT") == "ARMED"

    # ExecutionPriceConsumer ignores markprice ticks and triggers on futures tick >= 110
    consumer = ExecutionPriceConsumer(exec_svc)
    assert not await consumer.handle_raw_message('{"type":"markprice","symbol":"SOLUSDT","price":"115"}')
    assert exec_svc.get_state_name("TURTLE", "SOLUSDT") == "ARMED"

    assert await consumer.handle_raw_message('{"type":"futures","symbol":"SOLUSDT","price":"109.5"}')
    assert exec_svc.get_state_name("TURTLE", "SOLUSDT") == "ARMED"

    assert await consumer.handle_raw_message('{"type":"futures","symbol":"SOLUSDT","price":"110.5"}')
    assert exec_svc.get_state_name("TURTLE", "SOLUSDT") == "POSITION"

    # LIMIT order timeout after 12 bars -> cancelled -> FLAT
    fibo = FiboRetracementStrategy(FiboParams.defaults(), ["BTCUSDT"])
    limit_sig = StrategySignal(
        strategy_id="FIBO",
        symbol="BTCUSDT",
        side="LONG",
        is_long=True,
        entry_ref_price=Decimal("50000"),
        stop_loss_price=Decimal("49000"),
        take_profit_price=Decimal("52000"),
        score=0.8,
        reason="fibo",
        bar_close_time=1_000_000,
        order_type="LIMIT",
    )
    await exec_svc.on_signal("BTCUSDT", limit_sig, fibo)
    assert exec_svc.get_state_name("FIBO", "BTCUSDT") == "WORKING"

    await exec_svc.tick("BTCUSDT", 1_000_000 + 12 * BASE_INTERVAL_MILLIS)
    assert exec_svc.get_state_name("FIBO", "BTCUSDT") == "FLAT"
    assert len(sim_client.cancelled) == 1

    # Timeout failure sets recovered=False so next call reconciles
    sim_client.fail_open_with_timeout = True
    await exec_svc.on_signal("BTCUSDT", limit_sig, fibo)
    assert exec_svc.get_state_name("FIBO", "BTCUSDT") == "FLAT"
    assert not exec_svc._states["FIBO:BTCUSDT"].recovered


class _FakeTestnetClient:
    def __init__(self) -> None:
        self.symbols = ["BTCUSDT", "ETHUSDT"]
        self.placed: list[Any] = []
        self.cancelled_all: list[str] = []
        self.order_status = "NEW"
        self.pos_amt = Decimal("0.5")

    async def set_leverage(self, symbol: str, leverage: int) -> dict[str, Any]:
        return {"leverage": leverage}

    async def place_order(self, req: Any) -> TestnetOrderResponse:
        self.placed.append(req)
        return TestnetOrderResponse(
            symbol=req.symbol,
            order_id=100 + len(self.placed),
            client_order_id=req.new_client_order_id,
            side=req.side,
            type=req.type,
            price=req.price,
            avg_price=req.price,
            status="NEW",
        )

    async def query_order(self, symbol: str, order_id: int | None = None, orig_client_order_id: str | None = None) -> TestnetOrderResponse:
        return TestnetOrderResponse(
            symbol=symbol,
            order_id=order_id,
            status=self.order_status,
            avg_price=Decimal("2000"),
        )

    async def cancel_order(self, symbol: str, order_id: int | None = None, orig_client_order_id: str | None = None) -> TestnetOrderResponse:
        return TestnetOrderResponse(symbol=symbol, order_id=order_id, status="CANCELED")

    async def get_position_risk(self, symbol: str | None = None) -> list[TestnetPositionRisk]:
        return [TestnetPositionRisk(symbol="ETHUSDT", position_amt=self.pos_amt)]

    async def cancel_all_open_orders(self, symbol: str) -> dict[str, Any]:
        self.cancelled_all.append(symbol)
        return {"code": 200, "msg": "ok"}


@pytest.mark.asyncio
async def test_testnet_execution_service_gtx_and_sl_tp_cleanup() -> None:
    tc = _FakeTestnetClient()
    svc = TestnetExecutionService(
        tc,
        enabled=True,
        symbols_csv="ETHUSDT",
        fixed_margin_usdt=50.0,
        leverage=20,
    )
    fibo = FiboRetracementStrategy(FiboParams.defaults(), ["ETHUSDT"])
    sig = StrategySignal(
        strategy_id="FIBO",
        symbol="ETHUSDT",
        side="LONG",
        is_long=True,
        entry_ref_price=Decimal("2000.00"),
        stop_loss_price=Decimal("1950.00"),
        take_profit_price=Decimal("2100.00"),
        score=0.9,
        reason="fibo",
        bar_close_time=1_700_000_000_000,
        order_type="LIMIT",
    )
    await svc.on_signal("ETHUSDT", sig, fibo)
    assert svc.get_state_name("ETHUSDT") == "WORKING"
    assert tc.placed[0].time_in_force == "GTX"
    # $50 * 20 / 2000 = 0.500 ETH
    assert tc.placed[0].quantity == Decimal("0.500")

    # Fill triggers -SL and -TP conditional closePosition=True orders
    tc.order_status = "FILLED"
    await svc.tick("ETHUSDT", 1_700_000_300_000)
    assert svc.get_state_name("ETHUSDT") == "POSITION"
    assert len(tc.placed) == 3
    assert tc.placed[1].type == "STOP_MARKET" and tc.placed[1].close_position is True
    assert tc.placed[1].new_client_order_id.endswith("-SL")
    assert tc.placed[2].type == "TAKE_PROFIT_MARKET" and tc.placed[2].close_position is True
    assert tc.placed[2].new_client_order_id.endswith("-TP")

    # Position closes -> cancels remaining conditional order & returns to FLAT
    tc.pos_amt = Decimal("0")
    await svc.tick("ETHUSDT", 1_700_000_600_000)
    assert svc.get_state_name("ETHUSDT") == "FLAT"
    assert tc.cancelled_all == ["ETHUSDT"]


@pytest.mark.asyncio
async def test_strategy_runtime_dedup_recording() -> None:
    class _MemStore:
        DEFAULT_INTERVAL = "5m"
        DEFAULT_BAR_MILLIS = 300_000

        async def load(self, symbol: str, interval: str, from_ms: int, to_ms: int) -> list[KlineBar]:
            return []

        async def backfill_missing(self, symbol: str, from_ms: int, to_ms: int) -> int:
            return 0

        async def latest_close_time(self, symbol: str, interval: str = "5m") -> int | None:
            return None

    class _AlwaysSignal(FiboRetracementStrategy):
        def on_bar_closed(self, symbol: str, view: Any) -> StrategySignal | None:
            return StrategySignal(
                strategy_id="FIBO",
                symbol=symbol,
                side="LONG",
                is_long=True,
                entry_ref_price=Decimal("50000"),
                stop_loss_price=Decimal("49000"),
                take_profit_price=Decimal("52000"),
                score=0.5,
                reason="stub",
                bar_close_time=view.now_ms(),
                order_type="LIMIT",
            )

    recorded: list[tuple[StrategySignal, str | None]] = []

    class _SpyRecorder(StrategySignalRecorder):
        async def record(self, signal: StrategySignal | None, leg_tags: str | None) -> bool:
            if signal is not None:
                recorded.append((signal, leg_tags))
            return True

    runtime = StrategyRuntime(
        strategies=[_AlwaysSignal(FiboParams.defaults(), ["BTCUSDT"])],
        kline_history_store=_MemStore(),  # type: ignore[arg-type]
        recorder=_SpyRecorder(None),
        force_order_service=None,
        execution_service=None,
        enabled=True,
        enabled_ids="FIBO",
    )
    await runtime.on_kline_closed("BTCUSDT", "5m", make_5m_bar(0, 50000, 50100, 49900, 50050))
    await runtime.on_kline_closed("BTCUSDT", "5m", make_5m_bar(1, 50050, 50150, 50000, 50100))
    # Same leg fingerprint reaffirmed twice -> recorded only once
    assert len(recorded) == 1
    assert recorded[0][1] == "liq_cascade=ABSENT"
