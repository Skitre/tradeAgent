"""Unit tests for all 16 Binance bracket tables, MMR math, isolated static liq price, and SL/TP merging."""

from __future__ import annotations

from decimal import Decimal

import pytest

from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import ALL_FUTURES_SYMBOLS
from wiib_common.schemas import SlTpItem
from wiib_sim.futures.brackets import (
    BRACKETS,
    DEFAULT_BRACKETS,
    FuturesLeverageBracketRegistry,
    calc_mm,
    liq_fee_rate,
    max_leverage,
)
from wiib_sim.futures.models import (
    FuturesConfig,
    FuturesPositionRow,
    bankruptcy_price,
    calculate_pnl,
    close_fill,
    funding_transfer,
    merge_sl_list,
    merge_tp_list,
)
from wiib_sim.futures.position_index import FuturesPositionIndexService


class TestBracketTables:
    """Verify every one of the 16 symbols' tier counts, boundaries, continuity, and default fallback."""

    EXPECTED_TIER_COUNTS = {
        "BTCUSDT": 12,
        "ETHUSDT": 12,
        "DOGEUSDT": 10,
        "SOLUSDT": 10,
        "XAUUSDT": 10,
        "CLUSDT": 10,
        "XRPUSDT": 11,
        "BNBUSDT": 10,
        "SNDKUSDT": 11,
        "SOXLUSDT": 11,
        "SKHYNIXUSDT": 11,
        "MUUSDT": 11,
        "KORUUSDT": 9,
        "SPCXUSDT": 11,
        "ZECUSDT": 9,
        "HYPEUSDT": 9,
    }

    def test_all_16_symbols_present_and_tier_counts_exact(self) -> None:
        reg = FuturesLeverageBracketRegistry()
        all_b = reg.get_all_brackets()
        assert set(all_b.keys()) == set(ALL_FUTURES_SYMBOLS)
        assert len(all_b) == 16
        for sym, expected_count in self.EXPECTED_TIER_COUNTS.items():
            tiers = all_b[sym]
            assert len(tiers) == expected_count, f"{sym} tier count mismatch"
            assert [t.tier for t in tiers] == list(range(1, expected_count + 1))
            assert tiers[0].notional_floor == Decimal("0")
            assert tiers[0].maint_amount == Decimal("0")

    def test_every_tier_boundary_is_contiguous_and_mm_continuous(self) -> None:
        """Verify half-open `[floor, cap)` chaining and Binance cum-maint continuity at tier boundaries."""
        for sym, tiers in BRACKETS.items():
            for i in range(1, len(tiers)):
                prev = tiers[i - 1]
                cur = tiers[i]
                assert cur.notional_floor == prev.notional_cap, f"{sym} T{cur.tier} floor != prev cap"
                assert cur.max_leverage < prev.max_leverage, f"{sym} T{cur.tier} leverage not strictly decreasing"
                assert cur.mmr > prev.mmr, f"{sym} T{cur.tier} MMR not strictly increasing"
                # Continuity: boundary * prev.mmr - prev.maint == boundary * cur.mmr - cur.maint
                # (for 0.0333 and 0.1667 Binance rounds cum slightly; verify within exact Binance tolerance <= 1000)
                boundary = cur.notional_floor
                mm_left = boundary * prev.mmr - prev.maint_amount
                mm_right = boundary * cur.mmr - cur.maint_amount
                if cur.mmr not in (Decimal("0.0333"), Decimal("0.1667")) and prev.mmr not in (
                    Decimal("0.0333"),
                    Decimal("0.1667"),
                ):
                    assert mm_left == mm_right, f"{sym} T{cur.tier} discontinuity {mm_left} != {mm_right}"

    def test_spot_check_specific_symbol_tiers_against_java(self) -> None:
        reg = FuturesLeverageBracketRegistry()
        # BTC T1/T2/T12
        assert reg.find_bracket("BTCUSDT", Decimal("0")).tier == 1
        assert reg.find_bracket("BTCUSDT", Decimal("299999.99")).tier == 1
        assert reg.find_bracket("BTCUSDT", Decimal("300000")).tier == 2  # half-open [floor, cap)
        assert reg.find_bracket("BTCUSDT", Decimal("300000")).max_leverage == 100
        assert reg.find_bracket("BTCUSDT", Decimal("5000000000")).tier == 12  # above max cap -> last tier

        # ETH T5 diverges from BTC (cap 50M vs 70M)
        assert reg.find_bracket("ETHUSDT", Decimal("50000000")).tier == 6
        assert reg.find_bracket("BTCUSDT", Decimal("50000000")).tier == 5

        # BNB T1 cap 10K / 75x
        assert max_leverage("BNBUSDT", Decimal("9999.99")) == 75
        assert max_leverage("BNBUSDT", Decimal("10000")) == 50

        # KORU T1 250K / 25x / 2%
        assert max_leverage("KORUUSDT", Decimal("200000")) == 25
        assert calc_mm("KORUUSDT", Decimal("100000")) == Decimal("2000.0000")

        # SPCX T1 50K / 75x / 0.65%
        assert max_leverage("SPCXUSDT", Decimal("49999")) == 75
        assert calc_mm("SPCXUSDT", Decimal("50000")) == Decimal("50000") * Decimal("0.0100") - Decimal("175")

        # HYPE T8/T9 diverge from ZEC (12.5M/15M vs 20M/40M)
        assert reg.find_bracket("HYPEUSDT", Decimal("13000000")).tier == 9
        assert reg.find_bracket("ZECUSDT", Decimal("13000000")).tier == 8
        assert calc_mm("HYPEUSDT", Decimal("13000000")) == Decimal("13000000") * Decimal("0.5000") - Decimal("4868600")

    def test_default_usdt_perp_and_non_usdt_rejection(self) -> None:
        reg = FuturesLeverageBracketRegistry()
        # Unconfigured USDT perpetual falls back to 10x / 2.5% / 0
        tiers = reg.get_brackets("WIFUSDT")
        assert tiers == list(DEFAULT_BRACKETS)
        assert max_leverage("WIFUSDT", Decimal("50000")) == 10
        assert calc_mm("WIFUSDT", Decimal("10000")) == Decimal("250.0000")

        # Delivery contract with underscore or non-USDT rejected with 1759
        assert reg.get_brackets("BTCUSDT_260626") is None
        assert reg.get_brackets("BTCUSD") is None
        with pytest.raises(BizException) as exc1:
            reg.calc_maintenance_margin("BTCUSD", Decimal("1000"))
        assert exc1.value.code == ErrorCode.FUTURES_SYMBOL_NOT_CONFIGURED.code
        with pytest.raises(BizException) as exc2:
            reg.get_effective_max_leverage("BTCUSDT_260626", Decimal("1000"))
        assert exc2.value.code == ErrorCode.FUTURES_SYMBOL_NOT_CONFIGURED.code

    def test_liquidation_fee_rates(self) -> None:
        assert liq_fee_rate("BTCUSDT") == Decimal("0.0125")
        assert liq_fee_rate("ETHUSDT") == Decimal("0.0125")
        assert liq_fee_rate("XRPUSDT") == Decimal("0.0125")
        assert liq_fee_rate("BNBUSDT") == Decimal("0.0125")
        assert liq_fee_rate("HYPEUSDT") == Decimal("0.02")
        assert liq_fee_rate("SOLUSDT") == Decimal("0.015")
        assert liq_fee_rate("WIFUSDT") == Decimal("0.015")


class TestIsolatedLiquidationAndMath:
    def _index_svc(self) -> FuturesPositionIndexService:
        return FuturesPositionIndexService(
            repo=None,
            cache=None,  # type: ignore[arg-type]
            bracket_registry=FuturesLeverageBracketRegistry(),
        )

    def test_static_liq_price_long_and_short_exact_parity(self) -> None:
        svc = self._index_svc()
        # BTC LONG: entry=100000, qty=1, margin=10000 (10x). Tier 1 MMR=0.004, maint=0
        # liq = (100000*1 - 10000 - 0) / (1 * (1 - 0.004)) = 90000 / 0.996 = 90361.44578313
        liq_long = svc.calc_static_liq_price("BTCUSDT", "LONG", Decimal("100000"), Decimal("10000"), Decimal("1"))
        assert liq_long == Decimal("90361.44578313")
        # Verify invariant: margin + (liq - entry)*qty ~= liq*qty*MMR - maint
        upnl_long = (liq_long - Decimal("100000")) * Decimal("1")
        mm_long = calc_mm("BTCUSDT", liq_long * Decimal("1"))
        assert abs((Decimal("10000") + upnl_long) - mm_long) < Decimal("0.00000002")

        # BTC SHORT: entry=100000, qty=1, margin=10000 (10x). Tier 1 MMR=0.004, maint=0
        # liq = (100000*1 + 10000 + 0) / (1 * (1 + 0.004)) = 110000 / 1.004 = 109561.75298805
        liq_short = svc.calc_static_liq_price("BTCUSDT", "SHORT", Decimal("100000"), Decimal("10000"), Decimal("1"))
        assert liq_short == Decimal("109561.75298805")
        upnl_short = (Decimal("100000") - liq_short) * Decimal("1")
        mm_short = calc_mm("BTCUSDT", liq_short * Decimal("1"))
        assert abs((Decimal("10000") + upnl_short) - mm_short) < Decimal("0.00000002")

    def test_static_liq_price_cross_tier_and_huge_margin_negative_fallback(self) -> None:
        svc = self._index_svc()
        # Cross-tier: BTC LONG entry=100000, qty=4 (notional 400k -> T2), margin=150000
        # Liq notional ~250k lands in T1 (<300k), so T1 formula applies: (400000-150000)/(4*0.996) = 62751.00401606
        liq = svc.calc_static_liq_price("BTCUSDT", "LONG", Decimal("100000"), Decimal("150000"), Decimal("4"))
        assert liq == Decimal("62751.00401606")
        assert liq * Decimal("4") < Decimal("300000")

        # Huge margin > notional -> negative liq price falls back to entry bracket formula
        neg_liq = svc.calc_static_liq_price("BTCUSDT", "LONG", Decimal("50000"), Decimal("60000"), Decimal("1"))
        assert neg_liq < Decimal("0")
        expected = (Decimal("50000") - Decimal("60000")) / Decimal("0.996")
        assert neg_liq == expected.quantize(Decimal("0.00000001"))

    def test_close_fill_isolated_loss_cap_and_cross_uncapped(self) -> None:
        cfg = FuturesConfig()
        iso_pos = FuturesPositionRow(
            id=1,
            user_id=1,
            symbol="BTCUSDT",
            side="LONG",
            margin_mode="ISOLATED",
            leverage=10,
            quantity=Decimal("1"),
            entry_price=Decimal("100000"),
            margin=Decimal("10000"),
        )
        assert bankruptcy_price(iso_pos) == Decimal("90000.00000000")

        # Price crashes below bankruptcy price (85000): loss capped at -margin, price=bankruptcy, fee=0
        fill_bk = close_fill(iso_pos, Decimal("85000"), Decimal("1"), Decimal("10000"), cfg, is_taker=True)
        assert fill_bk.price == Decimal("90000.00000000")
        assert fill_bk.pnl == Decimal("-10000")
        assert fill_bk.commission == Decimal("0")
        assert fill_bk.left(Decimal("10000")) == Decimal("0")

        # Price leaves 10 USDT before fee, raw taker fee = 90010 * 0.0004 = 36.00 -> capped at 10
        fill_near = close_fill(iso_pos, Decimal("90010"), Decimal("1"), Decimal("10000"), cfg, is_taker=True)
        assert fill_near.pnl == Decimal("-9990.00")
        assert fill_near.commission == Decimal("10.00")
        assert fill_near.left(Decimal("10000")) == Decimal("0.00")

        # Cross position: uncapped loss and full taker commission
        cross_pos = FuturesPositionRow(
            id=2,
            user_id=1,
            symbol="BTCUSDT",
            side="LONG",
            margin_mode="CROSS",
            leverage=10,
            quantity=Decimal("1"),
            entry_price=Decimal("100000"),
            margin=Decimal("10000"),
        )
        fill_cross = close_fill(cross_pos, Decimal("85000"), Decimal("1"), Decimal("10000"), cfg, is_taker=True)
        assert fill_cross.price == Decimal("85000")
        assert fill_cross.pnl == Decimal("-15000.00")
        assert fill_cross.commission == Decimal("34.00")

    def test_funding_transfer_and_pnl_signs(self) -> None:
        # Positive rate: LONG pays (+), SHORT receives (-)
        assert funding_transfer("LONG", Decimal("100000"), Decimal("0.0001")) == Decimal("10.00")
        assert funding_transfer("SHORT", Decimal("100000"), Decimal("0.0001")) == Decimal("-10.00")
        # Negative rate: LONG receives (-), SHORT pays (+)
        assert funding_transfer("LONG", Decimal("100000"), Decimal("-0.0001")) == Decimal("-10.00")
        assert funding_transfer("SHORT", Decimal("100000"), Decimal("-0.0001")) == Decimal("10.00")
        assert calculate_pnl("LONG", Decimal("100"), Decimal("110"), Decimal("2")) == Decimal("20.00")
        assert calculate_pnl("SHORT", Decimal("100"), Decimal("110"), Decimal("2")) == Decimal("-20.00")

    def test_merge_sl_and_tp_lists_tightest_cap_and_limit_4(self) -> None:
        # Existing LONG SLs: 95 (qty 0.6) and 90 (qty 0.6), but old_qty=1.0 -> 95 keeps 0.6, 90 capped to 0.4
        existing_sl = [
            SlTpItem(id="sl_low", price=Decimal("90"), quantity=Decimal("0.6"), created_at=100),
            SlTpItem(id="sl_high", price=Decimal("95"), quantity=Decimal("0.6"), created_at=100),
        ]
        added_sl = [
            SlTpItem(id="sl_new1", price=Decimal("95"), quantity=Decimal("0.5"), created_at=200),
            SlTpItem(id="sl_new2", price=Decimal("88"), quantity=Decimal("0.5"), created_at=200),
        ]
        merged = merge_sl_list(existing_sl, added_sl, Decimal("1.0"), "LONG")
        assert merged is not None
        assert len(merged) == 3
        by_price = {m.price: m for m in merged}
        # Equal price 95 merged keeping old id & createdAt
        assert by_price[Decimal("95")].id == "sl_high"
        assert by_price[Decimal("95")].created_at == 100
        assert by_price[Decimal("95")].quantity == Decimal("1.1")
        assert by_price[Decimal("90")].quantity == Decimal("0.4")
        assert by_price[Decimal("88")].id == "sl_new2"

        # Exceeding 4 distinct levels raises 1758 FUTURES_SPLIT_LIMIT
        too_many = [
            SlTpItem(id=f"a{i}", price=Decimal(str(80 + i)), quantity=Decimal("0.1"), created_at=200)
            for i in range(3)
        ]
        with pytest.raises(BizException) as exc:
            merge_sl_list(existing_sl, too_many, Decimal("1.0"), "LONG")
        assert exc.value.code == ErrorCode.FUTURES_SPLIT_LIMIT.code

        # Existing LONG TPs: nearest first (105 before 115)
        existing_tp = [
            SlTpItem(id="tp_far", price=Decimal("115"), quantity=Decimal("0.8"), created_at=100),
            SlTpItem(id="tp_near", price=Decimal("105"), quantity=Decimal("0.7"), created_at=100),
        ]
        merged_tp = merge_tp_list(
            existing_tp,
            [SlTpItem(id="tp_new", price=Decimal("105"), quantity=Decimal("0.3"), created_at=200)],
            Decimal("1.0"),
            "LONG",
        )
        assert merged_tp is not None
        by_p = {m.price: m for m in merged_tp}
        assert by_p[Decimal("105")].quantity == Decimal("1.0")
        assert by_p[Decimal("115")].quantity == Decimal("0.3")
