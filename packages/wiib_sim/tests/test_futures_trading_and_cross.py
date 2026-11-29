"""End-to-end stateful tests for trading, hedge mode, merge, cross-margin, liquidation, SL/TP, limits, and funding."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

import pytest
import pytest_asyncio
from test_futures_harness import (
    FakeAtomicLedgerRepo,
    FakeBankruptcyHook,
    FakeBookFillPricer,
    FakeNotificationHook,
    FakeTradeFilterRegistry,
    InMemoryFuturesRepo,
    RealRedisLimitOrderIndex,
    connect_real_redis,
    ephemeral_redis_server,
)

from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.redis_client import CacheService, RedisClient
from wiib_common.schemas import (
    FuturesAddMarginRequest,
    FuturesAdjustLeverageRequest,
    FuturesOrderProtectionRequest,
    FuturesReduceMarginRequest,
    SlTpItem,
    TradeEvent,
)
from wiib_sim.futures.brackets import FuturesLeverageBracketRegistry
from wiib_sim.futures.cross_margin import CrossBandRegistry, CrossLiquidationService, CrossMarginService
from wiib_sim.futures.helpers import (
    NOTIF_TYPE_CROSS_LIQUIDATION,
    NOTIF_TYPE_LIQUIDATION,
    NOTIF_TYPE_STOP_LOSS,
    ClosedPositionCleanup,
    FuturesPrices,
    TradeEventPublisher,
    TradeNotificationService,
)
from wiib_sim.futures.locks import FairLockRegistry
from wiib_sim.futures.models import (
    FuturesClosePayload,
    FuturesOpenPayload,
    FuturesOrderRow,
    PriceTick,
    TradeHit,
)
from wiib_sim.futures.position_index import FuturesPositionIndexService
from wiib_sim.futures.settlement import (
    FundingRateService,
    FuturesLiquidationService,
    FuturesRiskService,
    FuturesSettlementService,
)
from wiib_sim.futures.trading import FuturesMarginService, FuturesQueryService, FuturesTradingService


@pytest.fixture(scope="module")
def _redis_url() -> Iterator[str]:
    with ephemeral_redis_server() as url:
        yield url


@pytest_asyncio.fixture
async def real_redis(_redis_url: str) -> AsyncIterator[RedisClient]:
    async with connect_real_redis(_redis_url) as client:
        yield client


@dataclass
class FuturesStack:
    repo: InMemoryFuturesRepo
    ledger: FakeAtomicLedgerRepo
    cache: CacheService
    locks: FairLockRegistry
    brackets: FuturesLeverageBracketRegistry
    prices: FuturesPrices
    pos_index: FuturesPositionIndexService
    limit_index: RealRedisLimitOrderIndex
    band_reg: CrossBandRegistry
    cross_margin: CrossMarginService
    cross_liq: CrossLiquidationService
    cleanup: ClosedPositionCleanup
    events: TradeEventPublisher
    notifs: FakeNotificationHook
    trade_notifs: TradeNotificationService
    bankruptcy: FakeBankruptcyHook
    risk: FuturesRiskService
    liq: FuturesLiquidationService
    settlement: FuturesSettlementService
    trading: FuturesTradingService
    margin: FuturesMarginService
    query: FuturesQueryService
    clock: list[int]


def build_stack(redis: RedisClient) -> FuturesStack:
    clock = [1_700_000_000_000]
    repo = InMemoryFuturesRepo(now_ms_fn=lambda: clock[0])
    ledger = FakeAtomicLedgerRepo(repo)
    cache = CacheService(redis)
    locks = FairLockRegistry()
    brackets = FuturesLeverageBracketRegistry()
    prices = FuturesPrices(cache, now_ms_fn=lambda: clock[0])
    pos_index = FuturesPositionIndexService(repo, cache, brackets)
    limit_index = RealRedisLimitOrderIndex(cache)
    band_reg = CrossBandRegistry()
    bankruptcy = FakeBankruptcyHook(repo)
    notifs = FakeNotificationHook()
    events = TradeEventPublisher(redis)
    trade_notifs = TradeNotificationService(events, notifs, now_ms_fn=lambda: clock[0])
    cleanup = ClosedPositionCleanup(repo, pos_index, ledger, limit_index)
    pricer = FakeBookFillPricer()
    filters = FakeTradeFilterRegistry()

    cross_margin = CrossMarginService(
        repo, ledger, prices, brackets, pos_index, redis, band_reg, bankruptcy_hook=bankruptcy
    )
    risk = FuturesRiskService(
        repo,
        ledger,
        locks,
        prices,
        pos_index,
        brackets,
        cross_margin,
        pricer,
        filters,
        cleanup,
        trade_notifs,
        bankruptcy_hook=bankruptcy,
        now_ms_fn=lambda: clock[0],
    )
    cross_liq = CrossLiquidationService(
        repo,
        cross_margin,
        band_reg,
        locks,
        prices,
        pricer,
        filters,
        limit_index,
        cleanup,
        trade_notifs,
        bankruptcy_hook=bankruptcy,
        stop_loss_executor=risk.batch_trigger_stop_loss,
        now_ms_fn=lambda: clock[0],
    )
    liq = FuturesLiquidationService(
        repo, cache, risk, pos_index, cross_liq, prices, now_ms_fn=lambda: clock[0]
    )
    settlement = FuturesSettlementService(
        repo,
        ledger,
        locks,
        brackets,
        prices,
        pos_index,
        risk,
        cross_margin,
        cross_liq,
        events,
        limit_index,
        cleanup,
        now_ms_fn=lambda: clock[0],
    )
    trading = FuturesTradingService(
        repo,
        ledger,
        locks,
        cache,
        pos_index,
        brackets,
        cross_margin,
        filters,
        risk,
        pricer,
        prices,
        limit_index,
        cleanup,
        now_ms_fn=lambda: clock[0],
    )
    margin = FuturesMarginService(repo, ledger, locks, pos_index, brackets, cross_margin, prices)
    query = FuturesQueryService(repo, pos_index, brackets, cross_margin, prices)
    return FuturesStack(
        repo=repo,
        ledger=ledger,
        cache=cache,
        locks=locks,
        brackets=brackets,
        prices=prices,
        pos_index=pos_index,
        limit_index=limit_index,
        band_reg=band_reg,
        cross_margin=cross_margin,
        cross_liq=cross_liq,
        cleanup=cleanup,
        events=events,
        notifs=notifs,
        trade_notifs=trade_notifs,
        bankruptcy=bankruptcy,
        risk=risk,
        liq=liq,
        settlement=settlement,
        trading=trading,
        margin=margin,
        query=query,
        clock=clock,
    )


async def set_price(stack: FuturesStack, symbol: str, price: Decimal) -> None:
    await stack.cache.set_mark_price(symbol, price, stack.clock[0])
    await stack.cache.set_futures_price(symbol, price)
    stack.cache._price_l1.clear()


class TestTradingHedgeMergeAndConflicts:
    @pytest.mark.asyncio
    async def test_hedge_mode_same_side_merge_and_conflict_codes(self, real_redis: RedisClient) -> None:
        st = build_stack(real_redis)
        st.repo.add_user(1, Decimal("50000.00"))
        await set_price(st, "BTCUSDT", Decimal("100000"))

        # Open LONG ISOLATED 10x qty 0.1 (value 10000, margin 1000, taker fee 4.00)
        o1 = await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="BTCUSDT",
                side="LONG",
                margin_mode="ISOLATED",
                quantity=Decimal("0.1"),
                leverage=10,
                order_type="MARKET",
                stop_losses=[SlTpItem(price=Decimal("95000"), quantity=Decimal("0.1"))],
            ),
        )
        assert o1.status == "FILLED"
        assert o1.margin_amount == Decimal("1000.00")
        assert o1.commission == Decimal("4.00")
        assert st.repo.users[1].balance == Decimal("48996.00")

        # Conflict 1765: trying to open CROSS on same symbol
        with pytest.raises(BizException) as e_mode:
            await st.trading.open_position(
                1,
                FuturesOpenPayload(
                    symbol="BTCUSDT",
                    side="SHORT",
                    margin_mode="CROSS",
                    quantity=Decimal("0.1"),
                    leverage=10,
                    order_type="MARKET",
                ),
            )
        assert e_mode.value.code == ErrorCode.FUTURES_MARGIN_MODE_CONFLICT.code

        # Conflict 1764: trying to open different leverage (20x) on same symbol
        with pytest.raises(BizException) as e_lev:
            await st.trading.open_position(
                1,
                FuturesOpenPayload(
                    symbol="BTCUSDT",
                    side="SHORT",
                    margin_mode="ISOLATED",
                    quantity=Decimal("0.1"),
                    leverage=20,
                    order_type="MARKET",
                ),
            )
        assert e_lev.value.code == ErrorCode.FUTURES_LEVERAGE_MISMATCH.code

        # Hedge mode: open SHORT ISOLATED 10x simultaneously
        o_short = await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="BTCUSDT",
                side="SHORT",
                margin_mode="ISOLATED",
                quantity=Decimal("0.1"),
                leverage=10,
                order_type="MARKET",
            ),
        )
        assert o_short.position_id != o1.position_id

        # Same-side merge into LONG at 110000 qty 0.1 -> weighted avg entry = 105000
        await set_price(st, "BTCUSDT", Decimal("110000"))
        o_merge = await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="BTCUSDT",
                side="LONG",
                margin_mode="ISOLATED",
                quantity=Decimal("0.1"),
                leverage=10,
                order_type="MARKET",
                stop_losses=[SlTpItem(price=Decimal("95000"), quantity=Decimal("0.1"))],
            ),
        )
        assert o_merge.position_id == o1.position_id
        merged_pos = await st.repo.select_position_by_id(o1.position_id)  # type: ignore[arg-type]
        assert merged_pos is not None
        assert merged_pos.quantity == Decimal("0.2")
        assert merged_pos.entry_price == Decimal("105000.00000000")
        assert merged_pos.stop_losses is not None and len(merged_pos.stop_losses) == 1
        assert merged_pos.stop_losses[0].quantity == Decimal("0.2")

        # Isolated leverage adjust down -> 1763 FUTURES_LEVERAGE_ONLY_UP
        with pytest.raises(BizException) as e_down:
            await st.margin.adjust_leverage(1, FuturesAdjustLeverageRequest(symbol="BTCUSDT", leverage=5))
        assert e_down.value.code == ErrorCode.FUTURES_LEVERAGE_ONLY_UP.code

        # Isolated add margin & reduce margin constraints (1760)
        assert o1.position_id is not None
        await st.margin.add_margin(1, FuturesAddMarginRequest(position_id=o1.position_id, amount=Decimal("500.00")))
        # Reducing too much violates MM / markIM -> 1760
        with pytest.raises(BizException) as e_low:
            await st.margin.reduce_margin(1, FuturesReduceMarginRequest(position_id=o1.position_id, amount=Decimal("2500.00")))
        assert e_low.value.code == ErrorCode.FUTURES_MARGIN_TOO_LOW.code

        # Valid reduce margin succeeds
        await st.margin.reduce_margin(1, FuturesReduceMarginRequest(position_id=o1.position_id, amount=Decimal("200.00")))

        # Reverse LONG position -> closes LONG and opens SHORT (merges into existing SHORT!)
        rev = await st.trading.reverse_position(1, o1.position_id)
        assert rev.closed.status == "FILLED"
        assert rev.opened is not None
        assert rev.open_error is None

        # Close all remaining positions
        res_all = await st.trading.close_all_positions(1)
        assert res_all.closed_count == 1
        assert res_all.failures == []

    @pytest.mark.asyncio
    async def test_limit_order_cancel_protection_and_fill(self, real_redis: RedisClient) -> None:
        st = build_stack(real_redis)
        st.repo.add_user(1, Decimal("20000.00"))
        await set_price(st, "BTCUSDT", Decimal("100000"))

        # Resting limit open LONG at 95000 (below mark 100000 -> rests on book, maker fee 0.02%)
        lo = await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="BTCUSDT",
                side="LONG",
                margin_mode="ISOLATED",
                quantity=Decimal("0.1"),
                leverage=10,
                order_type="LIMIT",
                limit_price=Decimal("95000"),
                group_id="grp-1",
            ),
        )
        assert lo.status == "PENDING"
        # Frozen = margin(950) + maker_fee(9500 * 0.0002 = 1.90) = 951.90
        assert lo.frozen_amount == Decimal("951.90")
        assert st.repo.users[1].frozen_balance == Decimal("951.90")

        # Update pending protection (set SL, leave TP None)
        await st.trading.set_order_protection(
            1,
            lo.order_id,
            FuturesOrderProtectionRequest(
                stop_losses=[SlTpItem(price=Decimal("90000"), quantity=Decimal("0.1"))],
                take_profits=None,
            ),
        )
        updated_lo = await st.repo.select_order_by_id(lo.order_id)
        assert updated_lo is not None and updated_lo.stop_losses is not None and len(updated_lo.stop_losses) == 1

        # Exact equality tick (95000) must NOT trigger (strict crossing!)
        now = st.clock[0] + 1000
        hits_eq = await st.settlement.limit_hits("BTCUSDT", [PriceTick.of_price(Decimal("95000"), now)])
        assert hits_eq == []

        # Strictly below tick (94999) triggers and fills at maker limitPrice 95000!
        hits_cross = await st.settlement.limit_hits("BTCUSDT", [PriceTick.of_price(Decimal("94999"), now)])
        assert len(hits_cross) == 1
        await TradeHit.run_by_user(hits_cross)

        filled_lo = await st.repo.select_order_by_id(lo.order_id)
        assert filled_lo is not None and filled_lo.status == "FILLED"
        assert filled_lo.filled_price == Decimal("95000")
        assert filled_lo.commission == Decimal("1.90")
        assert st.repo.users[1].frozen_balance == Decimal("0.00")

        # Emitted LIMIT_FILLED TradeEvent to stream:trade-event
        stream_events = await real_redis.xrange(TradeEvent.STREAM)
        assert any(json.loads(e[1]["json"])["type"] == "LIMIT_FILLED" for e in stream_events)

        # Place another resting isolated limit order and cancel it -> unfreezes cleanly
        lo2 = await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="BTCUSDT",
                side="LONG",
                margin_mode="ISOLATED",
                quantity=Decimal("0.1"),
                leverage=10,
                order_type="LIMIT",
                limit_price=Decimal("92000"),
            ),
        )
        assert st.repo.users[1].frozen_balance == lo2.frozen_amount
        cancelled = await st.trading.cancel_order(1, lo2.order_id)
        assert cancelled.status == "CANCELLED"
        assert st.repo.users[1].frozen_balance == Decimal("0.00")


class TestCrossMarginSafeBandAndLiquidation:
    @pytest.mark.asyncio
    async def test_cross_snapshot_safe_band_and_epoch_invalidation(self, real_redis: RedisClient) -> None:
        st = build_stack(real_redis)
        st.repo.add_user(1, Decimal("10000.00"))
        await set_price(st, "BTCUSDT", Decimal("100000"))

        # Cross open LONG 0.5 BTC at 100000, 10x -> notional 50000, usedMargin 5000, fee 20 -> balance 9980
        o = await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="BTCUSDT",
                side="LONG",
                margin_mode="CROSS",
                quantity=Decimal("0.5"),
                leverage=10,
                order_type="MARKET",
            ),
        )
        assert o.status == "FILLED"
        assert st.repo.users[1].balance == Decimal("9980.00")
        assert await st.cross_margin.users_on_symbol("BTCUSDT") == {"1"}

        # Cross margin adjust rejected with 1761
        with pytest.raises(BizException) as e_adj:
            await st.margin.add_margin(1, FuturesAddMarginRequest(position_id=o.position_id, amount=Decimal("100")))  # type: ignore[arg-type]
        assert e_adj.value.code == ErrorCode.FUTURES_CROSS_MARGIN_ADJUST.code

        # Cross leverage bidirectional: 10x -> 5x (needs 5000 more margin -> fails 1762 since available = 4980!)
        with pytest.raises(BizException) as e_avail:
            await st.margin.adjust_leverage(1, FuturesAdjustLeverageRequest(symbol="BTCUSDT", leverage=5))
        assert e_avail.value.code == ErrorCode.FUTURES_CROSS_AVAILABLE_NOT_ENOUGH.code

        # Cross leverage 10x -> 20x succeeds and halves usedMargin to 2500
        await st.margin.adjust_leverage(1, FuturesAdjustLeverageRequest(symbol="BTCUSDT", leverage=20))
        snap = await st.cross_margin.snapshot(1)
        assert snap.used_margin == Decimal("2500.00")
        assert snap.equity == Decimal("9980.00")
        assert snap.maintenance_margin == Decimal("200.0000")  # 50000 * 0.004
        assert snap.available == Decimal("7480.00")
        assert not snap.liquidatable

        # Check user builds safe band:
        # E - mm = 9780; (U - mm)/2 = (2500 - 200)/2 = 1150 -> min = 1150
        # halfWidth = floor_8(0.7 * 1150 / 50000) = floor_8(0.0161) = 0.01610000
        await st.cross_liq.check_user(1)
        hw = CrossBandRegistry.half_width(snap.equity, snap.used_margin, snap.maintenance_margin, Decimal("50000"))
        assert hw == Decimal("0.01610000")
        # Inside [98390, 101610] -> should_check == False
        assert not st.band_reg.should_check(1, "BTCUSDT", Decimal("101000"))
        # Outside -> should_check == True
        assert st.band_reg.should_check(1, "BTCUSDT", Decimal("102000"))

        # Monotonic epoch invalidation kills band immediately
        st.band_reg.bump(1)
        assert st.band_reg.should_check(1, "BTCUSDT", Decimal("100000"))

    @pytest.mark.asyncio
    async def test_cross_liquidation_proportional_fee_cap_and_sl_superseded(self, real_redis: RedisClient) -> None:
        st = build_stack(real_redis)
        st.repo.add_user(1, Decimal("1000.00"))
        await set_price(st, "BTCUSDT", Decimal("100000"))
        await set_price(st, "ETHUSDT", Decimal("2000"))

        # Open two cross positions: 0.1 BTC (notional 10k, 20x -> margin 500, fee 4) and 2 ETH (notional 4k, 20x -> margin 200, fee 1.60)
        o_btc = await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="BTCUSDT",
                side="LONG",
                margin_mode="CROSS",
                quantity=Decimal("0.1"),
                leverage=20,
                order_type="MARKET",
                stop_losses=[SlTpItem(price=Decimal("93000"), quantity=Decimal("0.1"))],
            ),
        )
        await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="ETHUSDT",
                side="LONG",
                margin_mode="CROSS",
                quantity=Decimal("2"),
                leverage=20,
                order_type="MARKET",
            ),
        )
        # Resting cross open limit order (will be cancelled with CROSS_LIQUIDATED)
        o_lim = await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="ETHUSDT",
                side="SHORT",
                margin_mode="CROSS",
                quantity=Decimal("0.5"),
                leverage=20,
                order_type="LIMIT",
                limit_price=Decimal("2500"),
            ),
        )

        # Drop BTC to 90500: BTC uPnl = -950, ETH uPnl = 0, balance = 994.40 -> equity = 44.40 <= total MM (36.2 + 16 = 52.20)!
        await set_price(st, "BTCUSDT", Decimal("90500"))

        # Manual close on liquidatable cross account must raise 1766 FUTURES_LIQUIDATING
        with pytest.raises(BizException) as e_liq:
            await st.trading.close_position(
                1,
                FuturesClosePayload(position_id=o_btc.position_id, quantity=None, order_type="MARKET"),  # type: ignore[arg-type]
            )
        assert e_liq.value.code == ErrorCode.FUTURES_LIQUIDATING.code

        # Cross SL trigger checks liquidatable() FIRST -> cross liquidation runs instead of SL!
        btc_pos = await st.repo.select_position_by_id(o_btc.position_id)  # type: ignore[arg-type]
        assert btc_pos is not None and btc_pos.stop_losses is not None
        await st.cross_liq.trigger_stop_loss(
            btc_pos,
            [btc_pos.stop_losses[0].id],  # type: ignore[list-item]
            Decimal("90500"),
            st.clock[0],
        )

        # Both positions liquidated, resting cross order cancelled with CROSS_LIQUIDATED
        assert await st.repo.select_open_positions(user_id=1) == []
        lim_row = await st.repo.select_order_by_id(o_lim.order_id)
        assert lim_row is not None and lim_row.status == "CANCELLED" and lim_row.cancel_reason == "CROSS_LIQUIDATED"

        # Verify proportional fee cap: balance was 994.40, pnl = -950, comm = 3.62 + 1.60 = 5.22 -> room = 39.18
        # Nominal liq fees: BTC 9050*0.0125=113.13, ETH 4000*0.0125=50.00 (total 163.13 > 39.18) -> capped to exact 39.18 -> final balance 0.00!
        assert st.repo.users[1].balance == Decimal("0.00")
        liq_orders = [o for o in st.repo.orders.values() if o.status == "LIQUIDATED"]
        assert len(liq_orders) == 2
        assert sum((o.liquidation_fee or Decimal("0") for o in liq_orders), Decimal("0")) == Decimal("39.18")
        # Merged notification type 6 + post-commit bankrupt_if_nothing_left triggered
        assert any(n["type"] == NOTIF_TYPE_CROSS_LIQUIDATION and n["quantity"] == Decimal("2") for n in st.notifs.notifications)
        assert 1 in st.bankruptcy.bankrupt_if_nothing_left_calls

    def test_cap_fees_cent_remainder_distribution(self) -> None:
        o1 = FuturesOrderRow(0, 1, "BTCUSDT", "CLOSE_LONG", "MARKET", Decimal("1"), 10, "LIQUIDATED", liquidation_fee=Decimal("10.00"))
        o2 = FuturesOrderRow(0, 1, "ETHUSDT", "CLOSE_LONG", "MARKET", Decimal("1"), 10, "LIQUIDATED", liquidation_fee=Decimal("10.00"))
        o3 = FuturesOrderRow(0, 1, "SOLUSDT", "CLOSE_LONG", "MARKET", Decimal("1"), 10, "LIQUIDATED", liquidation_fee=Decimal("10.00"))
        CrossLiquidationService.cap_fees([o1, o2, o3], Decimal("30.00"), Decimal("10.00"))
        fees = [o1.liquidation_fee, o2.liquidation_fee, o3.liquidation_fee]
        assert sum(fees, Decimal("0")) == Decimal("10.00")
        assert fees == [Decimal("3.34"), Decimal("3.33"), Decimal("3.33")]

    @pytest.mark.asyncio
    async def test_cross_underwater_triggers_immediate_bankrupt_now(self, real_redis: RedisClient) -> None:
        st = build_stack(real_redis)
        st.repo.add_user(2, Decimal("1000.00"))
        await set_price(st, "BTCUSDT", Decimal("100000"))

        await st.trading.open_position(
            2,
            FuturesOpenPayload(
                symbol="BTCUSDT",
                side="LONG",
                margin_mode="CROSS",
                quantity=Decimal("0.1"),
                leverage=20,
                order_type="MARKET",
            ),
        )
        # Crash BTC to 80000 -> pnl = -2000 -> underwater balance < 0 -> bankrupt_now!
        await set_price(st, "BTCUSDT", Decimal("80000"))
        assert await st.cross_liq.check_user(2) is True
        assert 2 in st.bankruptcy.bankrupt_now_calls
        assert st.repo.users[2].is_bankrupt is True


class TestSlTpAndFundingRate:
    @pytest.mark.asyncio
    async def test_sl_over_tp_same_tick_and_isolated_liq_cleanup(self, real_redis: RedisClient) -> None:
        st = build_stack(real_redis)
        st.repo.add_user(1, Decimal("20000.00"))
        await set_price(st, "BTCUSDT", Decimal("100000"))

        o = await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="BTCUSDT",
                side="LONG",
                margin_mode="ISOLATED",
                quantity=Decimal("0.1"),
                leverage=10,
                order_type="MARKET",
                stop_losses=[SlTpItem(price=Decimal("95000"), quantity=Decimal("0.1"))],
                take_profits=[SlTpItem(price=Decimal("105000"), quantity=Decimal("0.1"))],
            ),
        )
        # Wide 1m candle hitting BOTH SL (95000) and TP (105000) on tick 0 -> SL executes first and closes full position!
        bar_tick = PriceTick(open=Decimal("100000"), low=Decimal("94000"), high=Decimal("106000"), at=st.clock[0] + 10_000)
        hits = await st.liq.stop_hits("BTCUSDT", [bar_tick])
        assert len(hits) == 2
        await TradeHit.run_by_user(hits)

        pos = await st.repo.select_position_by_id(o.position_id)  # type: ignore[arg-type]
        assert pos is not None and pos.status == "CLOSED"
        statuses = [ord_.status for ord_ in st.repo.orders.values() if ord_.position_id == o.position_id]
        assert "STOP_LOSS" in statuses
        assert "TAKE_PROFIT" not in statuses
        assert any(n["type"] == NOTIF_TYPE_STOP_LOSS for n in st.notifs.notifications)

    @pytest.mark.asyncio
    async def test_funding_rate_interval_jump_and_3tier_isolated_fallback(self, real_redis: RedisClient) -> None:
        st = build_stack(real_redis)
        # User 1: isolated LONG with enough balance (Tier 1: balance)
        st.repo.add_user(1, Decimal("500.00"))
        # User 2: isolated LONG with 0 balance & margin 100 (Tier 2: deduct from margin)
        st.repo.add_user(2, Decimal("1004.00"))
        # User 3: isolated LONG with 0 balance & margin 50 < fee 100 (Tier 3: zero margin + liq check!)
        st.repo.add_user(3, Decimal("104.00"))

        await set_price(st, "BTCUSDT", Decimal("100000"))

        # Open 3 isolated positions:
        # User 1: qty 0.01 (notional 1000, 10x -> margin 100, fee 0.40) -> left bal 399.60
        o1 = await st.trading.open_position(
            1,
            FuturesOpenPayload(
                symbol="BTCUSDT", side="LONG", margin_mode="ISOLATED", quantity=Decimal("0.01"), leverage=10, order_type="MARKET"
            ),
        )
        # User 2: qty 0.1 (notional 10000, 10x -> margin 1000, fee 4.00) -> left bal 0.00
        o2 = await st.trading.open_position(
            2,
            FuturesOpenPayload(
                symbol="BTCUSDT", side="LONG", margin_mode="ISOLATED", quantity=Decimal("0.1"), leverage=10, order_type="MARKET"
            ),
        )
        # User 3: qty 0.1 (notional 10000, 100x -> margin 100, fee 4.00) -> left bal 0.00
        o3 = await st.trading.open_position(
            3,
            FuturesOpenPayload(
                symbol="BTCUSDT", side="LONG", margin_mode="ISOLATED", quantity=Decimal("0.1"), leverage=100, order_type="MARKET"
            ),
        )
        # Backdate created_at so all 3 opened before funding settlement time
        seen_next_ms = st.clock[0]
        past = datetime.fromtimestamp((seen_next_ms - 60_000) / 1000.0)
        for pid in (o1.position_id, o2.position_id, o3.position_id):
            assert pid is not None
            st.repo.positions[pid].created_at = past

        class FakeFundingRest:
            def __init__(self, payload: str) -> None:
                self.payload = payload
                self.calls = 0

            async def get_funding_rate_history(self, symbol: str, limit: int = 10) -> str:
                self.calls += 1
                return self.payload

        # Funding rate = 1.5% (0.015) -> u1 fee=15 (bal), u2 fee=150 (margin 1000->850), u3 fee=150 (> margin 100 -> zeroed + liquidated!)
        rest = FakeFundingRest(json.dumps([{"fundingTime": seen_next_ms + 500, "fundingRate": "0.015"}]))
        funding_svc = FundingRateService(
            rest,  # type: ignore[arg-type]
            st.cache,
            st.repo,
            st.settlement,
            now_ms_fn=lambda: st.clock[0],
            request_gap_sec=0.0,
        )

        # 1st observation: records seen_next, no charge
        await st.cache.put_funding_rate("BTCUSDT", Decimal("0.015"), seen_next_ms, st.clock[0])
        await funding_svc.settle_due()
        assert rest.calls == 0

        # Interval change BEFORE due time (now < seen - 60s): updates seen_next without charging
        st.clock[0] = seen_next_ms - 120_000
        await st.cache.put_funding_rate("BTCUSDT", Decimal("0.015"), seen_next_ms + 3_600_000, st.clock[0])
        await funding_svc.settle_due()
        assert rest.calls == 0

        # Reset seen_next back to seen_next_ms and advance wall clock past due time with rolled nextTime
        await st.cache.set("futures:funding:next:BTCUSDT", str(seen_next_ms))
        st.clock[0] = seen_next_ms + 10_000
        await st.cache.put_funding_rate("BTCUSDT", Decimal("0.015"), seen_next_ms + 28_800_000, st.clock[0])
        await funding_svc.settle_due()
        assert rest.calls == 1

        # Verify Tier 1 (User 1 paid 15.00 from balance)
        assert st.repo.users[1].balance == Decimal("384.60")
        assert st.repo.positions[o1.position_id].funding_fee_total == Decimal("15.00")  # type: ignore[index]

        # Verify Tier 2 (User 2 paid 150.00 from margin: 1000 -> 850)
        assert st.repo.users[2].balance == Decimal("0.00")
        assert st.repo.positions[o2.position_id].margin == Decimal("850.00")  # type: ignore[index]
        assert st.repo.positions[o2.position_id].funding_fee_total == Decimal("150.00")  # type: ignore[index]

        # Verify Tier 3 (User 3 margin zeroed 100 -> 0 and immediately liquidated because 0 <= MM(40)!)
        p3 = st.repo.positions[o3.position_id]  # type: ignore[index]
        assert p3.margin == Decimal("0")
        assert p3.status == "LIQUIDATED"
        assert any(n["user_id"] == 3 and n["type"] == NOTIF_TYPE_LIQUIDATION for n in st.notifs.notifications)

    @pytest.mark.asyncio
    async def test_trade_hit_run_by_user_supports_spot_action_hits(self) -> None:
        from wiib_sim.futures.models import TradeHit as FuturesTradeHit
        from wiib_sim.spot.price_tick import TradeHit as SpotTradeHit

        executed: list[str] = []

        async def _spot_fill() -> None:
            executed.append("spot_limit")

        async def _fut_sl() -> None:
            executed.append("fut_sl")

        async def _fut_tp() -> None:
            executed.append("fut_tp")

        hits = [
            FuturesTradeHit(tick=1, stop_loss=False, user_id=7, run=_fut_tp),
            SpotTradeHit(tick=0, stop_loss=False, user_id=7, action=_spot_fill),
            FuturesTradeHit(tick=1, stop_loss=True, user_id=7, run=_fut_sl),
        ]
        await FuturesTradeHit.run_by_user(hits)
        assert executed == ["spot_limit", "fut_sl", "fut_tp"]
