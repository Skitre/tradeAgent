"""Tests for BacktestTradingTools (4-point OHLC walk, fees, slippage), engines, orchestrator, and task queue."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from wiib_common.enums import AgentLang
from wiib_common.i18n import RequestLang
from wiib_common.market import KlineBar
from wiib_quant.backtest import (
    BacktestConfig,
    BacktestListener,
    BacktestOrchestrator,
    BacktestSetupException,
    BacktestTaskService,
    BacktestTradingTools,
    PortfolioBacktestEngine,
    StrategyKlineBacktestEngine,
    TaskRejectedException,
    TaskState,
)
from wiib_quant.strategy import (
    BASE_INTERVAL_MILLIS,
    StrategyMarketView,
    StrategyRiskPolicy,
    StrategySignal,
    TradingStrategySpi,
    TurtleParams,
    TurtleStrategy,
)


def make_5m_bar(
    index: int,
    o: float,
    h: float,
    lo: float,
    c: float,
    v: float = 100.0,
    start_ms: int = 1_704_067_200_000,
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


# ==================== BacktestTradingTools 4-Point Walk, SL-Before-TP, Fees & Slippage ====================


def test_backtest_trading_tools_4point_walk_and_entry_clamping() -> None:
    # Bullish bar [O=100, L=90, H=115, C=112]:
    # A LONG LIMIT filled at 95 on this bar fills on segment [100 -> 90] (or entry=95 on downward leg),
    # then segment [90 -> 115] hits TP=110.
    # Conversely, if SL=92 and TP=110: downward segment [100 -> 90] clamps at entry=95 -> [95 -> 90] hits SL=92 first!
    tools = BacktestTradingTools(Decimal("10000"), "BTCUSDT")
    tools.set_current_price(Decimal("95"))
    res = tools.open_position_with_result(
        "LONG",
        Decimal("1"),
        5,
        "LIMIT",
        Decimal("95"),
        Decimal("92"),
        Decimal("110"),
        "FIBO",
    )
    assert res.success
    tools.mark_open_bar_index(0)
    tools.tick_bar(Decimal("100"), Decimal("115"), Decimal("90"), Decimal("112"), 0)

    trades = tools.get_closed_trades()
    assert len(trades) == 1
    assert trades[0].exit_reason == "SL"
    assert trades[0].exit_price == Decimal("92")
    # Maker open fee = 95 * 0.0002 = 0.019; Taker SL close fee = 92 * 0.0005 = 0.046
    assert trades[0].fee == Decimal("0.06500000")
    assert trades[0].pnl == Decimal("-3.06500000")

    # Entry-segment clamping: bullish bar [O=100, L=90, H=115, C=112]
    # A LONG STOP filled at 105 on segment [90 -> 115]: must NOT trigger SL=95 from the earlier [100 -> 90] segment!
    tools2 = BacktestTradingTools(Decimal("10000"), "BTCUSDT")
    tools2.set_current_price(Decimal("105"))
    res2 = tools2.open_position_with_result(
        "LONG",
        Decimal("1"),
        5,
        "MARKET",
        Decimal("105"),
        Decimal("95"),
        Decimal("112"),
        "TURTLE",
    )
    assert res2.success
    tools2.mark_open_bar_index(0)
    tools2.tick_bar(Decimal("100"), Decimal("115"), Decimal("90"), Decimal("112"), 0)
    trades2 = tools2.get_closed_trades()
    assert len(trades2) == 1
    assert trades2[0].exit_reason == "TP"
    assert trades2[0].exit_price == Decimal("112")
    # Taker open (105*0.0005=0.0525) + Maker TP close (112*0.0002=0.0224) = 0.0749
    assert trades2[0].fee == Decimal("0.07490000")
    assert trades2[0].pnl == Decimal("6.92510000")


def test_backtest_trading_tools_conservative_sl_before_tp_and_exit_slippage() -> None:
    cfg = BacktestConfig(taker_fee_rate=Decimal("0.0005"), maker_fee_rate=Decimal("0.0002"), slippage_bps=10.0)
    tools = BacktestTradingTools(Decimal("10000"), "ETHUSDT", config=cfg)
    tools.set_current_price(Decimal("100"))
    tools.open_position_with_result("LONG", Decimal("1"), 5, "MARKET", Decimal("100"), Decimal("95"), Decimal("105"), "TEST")
    tools.mark_open_bar_index(0)

    # Bar 1: existing position is armed from start; segment [100 -> 110] or bearish [100 -> 110]
    # Test single-segment dual breach (gap bar: O=100, L=90, H=110, C=100 -> seg [100,90] hits SL, seg [90,110] has BOTH 95 and 105)
    # Specifically, for existing position with SL=95 & TP=105 on bar [O=100, H=106, L=94, C=102]:
    # Bullish path [100, 94, 106, 102] -> segment 0 [100, 94] hits SL first.
    # For same-segment tie: start at O=90, H=110, L=90, C=110 -> seg [90, 110] contains BOTH SL=95 and TP=105 -> SL wins!
    tools.tick_bar(Decimal("90"), Decimal("110"), Decimal("90"), Decimal("110"), 1)
    trades = tools.get_closed_trades()
    assert len(trades) == 1
    assert trades[0].exit_reason == "SL"
    # 10 bps adverse exit slippage on LONG SL=95 -> 95 * (1 - 0.001) = 94.905
    assert trades[0].exit_price == Decimal("94.905")


# ==================== Single-Symbol & Portfolio Engines ====================


class _ScriptedStrategy(TradingStrategySpi):
    """Emits one LIMIT signal on bar 0, then stays quiet."""

    def __init__(self, symbol: str = "BTCUSDT") -> None:
        self._sym = symbol
        self.fired = False

    def id(self) -> str:
        return "FIBO"

    def symbols(self) -> list[str]:
        return [self._sym]

    def risk_policy(self) -> StrategyRiskPolicy:
        return StrategyRiskPolicy.defaults()

    def on_bar_closed(self, symbol: str, view: StrategyMarketView) -> StrategySignal | None:
        if not self.fired and len(view.closed_bars(BASE_INTERVAL_MILLIS, 10)) >= 1:
            self.fired = True
            return StrategySignal(
                strategy_id="FIBO",
                symbol=symbol,
                side="LONG",
                is_long=True,
                entry_ref_price=Decimal("50000"),
                stop_loss_price=Decimal("49000"),
                take_profit_price=Decimal("52000"),
                score=0.9,
                reason="scripted",
                bar_close_time=view.now_ms(),
                order_type="LIMIT",
            )
        return None


def test_single_symbol_engine_events_and_summary() -> None:
    bars = [
        make_5m_bar(0, 50500, 50600, 50400, 50550),  # signal LIMIT @ 50000
        make_5m_bar(1, 50550, 50600, 49900, 50300),  # touches 50000 -> fills LIMIT
        make_5m_bar(2, 50300, 52200, 50200, 52100),  # hits TP 52000
    ]
    events: list[tuple[str, int, dict[str, Any]]] = []

    class _Listener(BacktestListener):
        def on_event(self, event_type: str, bar_time_ms: int, data: dict[str, Any]) -> None:
            events.append((event_type, bar_time_ms, data))

    engine = StrategyKlineBacktestEngine(
        _ScriptedStrategy("BTCUSDT"),
        "BTCUSDT",
        bars,
        initial_balance=Decimal("100000"),
        leverage=5,
        warmup_bars=0,
    )
    res = engine.run(_Listener())
    assert res.total_trades() == 1
    assert res.wins() == 1
    assert res.losses() == 0
    assert res.win_rate() == 1.0
    assert res.net_profit() > 0
    assert [e[0] for e in events] == ["SIGNAL", "ENTRY_FILL", "EXIT"]
    summary = res.summary_dict()
    assert set(summary.keys()) == {
        "totalTrades",
        "wins",
        "losses",
        "winRate",
        "profitFactor",
        "netProfit",
        "totalFees",
        "sharpeRatio",
        "maxDrawdownPct",
        "avgHoldBars",
        "avgR",
        "returnPct",
        "finalEquity",
    }


def test_portfolio_backtest_engine_n1_parity_with_single_symbol_engine() -> None:
    # Build 120 4H bars with breakout so Turtle fires at least once
    params = TurtleParams(
        decision_tf_millis=14_400_000,
        entry_lookback=10,
        exit_lookback=4,
        atr_period=10,
        stop_atr_mult=2.0,
        stop_entry=True,
    )
    bars: list[KlineBar] = []
    idx = 0
    for b4 in range(30):
        base = 100.0 if b4 < 15 else (100.0 + (b4 - 14) * 3.0 if b4 < 23 else 124.0 - (b4 - 22) * 4.0)
        for _sub in range(48):
            bars.append(make_5m_bar(idx, base, base + 1.0, base - 1.0, base))
            idx += 1

    trading_start = bars[12 * 48].close_time
    trading_end = bars[-1].close_time + 1

    single = StrategyKlineBacktestEngine(
        TurtleStrategy(params, ["SOLUSDT"]),
        "SOLUSDT",
        bars,
        initial_balance=Decimal("10000"),
        leverage=20,
        warmup_bars=0,
        trading_start_ms=trading_start,
        trading_end_ms=trading_end,
    ).run()

    portfolio = PortfolioBacktestEngine(
        symbols=["SOLUSDT"],
        bars_by_symbol={"SOLUSDT": bars},
        initial_balance=Decimal("10000"),
        leverage=20,
        trading_start_ms=trading_start,
        trading_end_ms=trading_end,
        params=params,
    ).run()

    assert single.total_trades() >= 1
    assert portfolio.total_trades() == single.total_trades()
    assert portfolio.final_equity() == single.final_equity()


# ==================== BacktestOrchestrator & BacktestTaskService ====================


class _MemKlineStore:
    DEFAULT_INTERVAL = "5m"
    DEFAULT_BAR_MILLIS = 300_000

    def __init__(self, bars_by_symbol: dict[str, list[KlineBar]]) -> None:
        self.bars_by_symbol = bars_by_symbol

    async def load(self, symbol: str, interval: str, from_ms: int, to_ms: int) -> list[KlineBar]:
        return [b for b in self.bars_by_symbol.get(symbol, []) if from_ms <= b.open_time < to_ms]

    async def earliest_open_time(self, symbol: str, interval: str = "5m") -> int | None:
        bars = self.bars_by_symbol.get(symbol, [])
        return bars[0].open_time if bars else None

    async def latest_open_time(self, symbol: str, interval: str = "5m") -> int | None:
        bars = self.bars_by_symbol.get(symbol, [])
        return bars[-1].open_time if bars else None

    async def latest_close_time(self, symbol: str, interval: str = "5m") -> int | None:
        bars = self.bars_by_symbol.get(symbol, [])
        return bars[-1].close_time if bars else None

    async def backfill(self, symbol: str, from_ms: int, to_ms: int) -> int:
        return 0

    async def backfill_missing(self, symbol: str, from_ms: int, to_ms: int) -> int:
        return 0


@pytest.mark.asyncio
async def test_orchestrator_warmups_and_gap_validation() -> None:
    store = _MemKlineStore({})
    orch = BacktestOrchestrator(store)
    assert orch.warmup_ms("FIBO") == 201 * 3_600_000
    assert orch.warmup_ms("TURTLE") == 94 * 14_400_000
    assert orch.warmup_ms("SQZMOM") == 86 * 14_400_000

    with pytest.raises(BacktestSetupException) as exc_info:
        await orch.prepare("FIBO", "BTCUSDT", 1_704_067_200_000, 1_704_153_600_000)
    assert exc_info.value.msg_key == "quant.backtest.noKlineInRange"

    # Bars with a gap fail fast
    gapped = [make_5m_bar(0, 100, 101, 99, 100), make_5m_bar(2, 100, 101, 99, 100)]
    orch_gap = BacktestOrchestrator(_MemKlineStore({"BTCUSDT": gapped}))
    with pytest.raises(BacktestSetupException) as exc_gap:
        await orch_gap.prepare("FIBO", "BTCUSDT", gapped[0].open_time, gapped[-1].close_time + 1)
    assert exc_gap.value.msg_key == "quant.backtest.klineGap"


@pytest.mark.asyncio
async def test_backtest_task_service_dedup_queue_lru_cursor_and_i18n() -> None:
    bars = [make_5m_bar(i, 50000 + i, 50010 + i, 49990 + i, 50005 + i) for i in range(40)]
    store = _MemKlineStore({"BTCUSDT": bars})
    orch = BacktestOrchestrator(store)
    svc = BacktestTaskService(orch)

    t0 = bars[0].open_time
    t1 = bars[-1].close_time + 1

    # Submit + fingerprint dedup reuse
    tid1 = svc.submit(1, "FIBO", "BTCUSDT", t0, t1, Decimal("100000"), 5)
    tid1_dup = svc.submit(2, "FIBO", "BTCUSDT", t0, t1, Decimal("100000.00"), 5)
    assert tid1_dup == tid1

    st = await svc.wait_for(tid1)
    assert st.state == TaskState.DONE.value
    assert st.total_bars == len(bars)

    # Cursor polling events
    ev_page1 = svc.events(tid1, after=-1, limit=1)
    assert len(ev_page1.events) == 1
    assert ev_page1.events[0].type == "TASK_START"
    assert ev_page1.next_after == 0
    ev_page2 = svc.events(tid1, after=ev_page1.next_after, limit=100)
    assert any(e.type == "TASK_DONE" for e in ev_page2.events)

    # Paginated klines & result
    kp = svc.klines(tid1, offset=5, limit=10)
    assert kp.total == len(bars)
    assert kp.offset == 5
    assert len(kp.rows) == 10
    res = svc.result(tid1)
    assert res.task_id == tid1
    assert len(res.equity) <= 2000

    # Failed task renders error in caller's locale at read time (ZH vs EN) and is NOT deduped
    tid_fail = svc.submit(3, "FIBO", "BTCUSDT", t1 + 10_000_000, t1 + 20_000_000, Decimal("100000"), 5)
    st_fail = await svc.wait_for(tid_fail)
    assert st_fail.state == TaskState.FAILED.value

    tok = RequestLang.set(AgentLang.EN)
    try:
        en_status = svc.status(tid_fail)
        assert en_status.error is not None and "no 5m candles" in en_status.error
        en_events = svc.events(tid_fail, after=-1, limit=10)
        assert en_events.events[-1].type == "TASK_FAILED"
        assert "no 5m candles" in en_events.events[-1].data["message"]
    finally:
        RequestLang.reset(tok)

    # Re-submitting failed fingerprint creates a NEW task
    tid_retry = svc.submit(3, "FIBO", "BTCUSDT", t1 + 10_000_000, t1 + 20_000_000, Decimal("100000"), 5)
    assert tid_retry != tid_fail
    await svc.wait_for(tid_retry)
    await svc.shutdown()


def test_backtest_task_service_caps_and_lru_eviction() -> None:
    # auto_start=False lets us inspect QUEUED / queuePos / userTaskActive / queueFull / LRU deterministically
    store = _MemKlineStore({})
    svc = BacktestTaskService(BacktestOrchestrator(store), auto_start=False)

    # Fill 4 queued slots with 4 distinct users
    q_ids = [
        svc.submit(u, "FIBO", "BTCUSDT", 1000 + u, 2000 + u, Decimal("100000"), 5)
        for u in range(1, 5)
    ]
    assert [svc.status(tid).queue_pos for tid in q_ids] == [1, 2, 3, 4]

    # Same user cannot submit a 2nd active task
    with pytest.raises(TaskRejectedException) as e_user:
        svc.submit(1, "TURTLE", "BTCUSDT", 9000, 10000, Decimal("100000"), 5)
    assert e_user.value.msg_key == "quant.backtest.userTaskActive"

    # 5th distinct user hits MAX_QUEUED = 4
    with pytest.raises(TaskRejectedException) as e_full:
        svc.submit(5, "TURTLE", "BTCUSDT", 9000, 10000, Decimal("100000"), 5)
    assert e_full.value.msg_key == "quant.backtest.queueFull"

    # Mark all 4 as DONE and submit 5 more -> LRU cap = 8 evicts oldest terminal task
    for i, tid in enumerate(q_ids):
        svc._tasks[tid].state = TaskState.DONE
        svc._tasks[tid].last_touch_ms = 1000 + i
    # Touch q_ids[0] so q_ids[1] becomes the oldest LRU victim
    svc._tasks[q_ids[0]].last_touch_ms = 9999

    for u in range(10, 15):
        new_id = svc.submit(u, "FIBO", "BTCUSDT", 50_000 + u, 60_000 + u, Decimal("100000"), 5)
        svc._tasks[new_id].state = TaskState.DONE
        svc._tasks[new_id].last_touch_ms = 2000 + u

    assert len(svc._tasks) == BacktestTaskService.MAX_TASKS
    assert q_ids[1] not in svc._tasks
    assert q_ids[0] in svc._tasks
