"""Unit & async tests for wiib_quant.indicators (CryptoIndicatorCalculator, KlineStructureCalculator, market_data)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from wiib_common.enums import KlineInterval
from wiib_common.market.binance_rest import BinanceRestClient, KlineBar
from wiib_common.market.depth_cache import DepthStreamCache, OrderFlowAggregator, OrderFlowMetrics
from wiib_quant.indicators import (
    BuildFeaturesBuilder,
    CacheExpiry,
    CollectDataNode,
    CryptoIndicatorCalculator,
    DerivSeries,
    ForceOrderRecord,
    ForceOrderStore,
    KlineFetcher,
    KlineHistoryWarmup,
    KlineStreamConsumer,
    KlineStructureCalculator,
    MarketDataService,
    StructureParams,
)


def _d(v: str | int | float) -> Decimal:
    return Decimal(str(v))


def _make_trend_klines(n: int = 120, *, start: float = 100.0, step: float = 1.0) -> list[list[Decimal]]:
    rows: list[list[Decimal]] = []
    for i in range(n):
        c = _d(start + i * step)
        h = c + _d("2")
        lo = c - _d("2")
        vol = _d(100 + (i % 10) * 10)
        taker = vol * _d("0.6")
        ot = _d(1_700_000_000_000 + i * 300_000)
        ct = ot + _d(299_999)
        rows.append([h, lo, c, vol, taker, ot, ct])
    return rows


def _make_bars_from_closes(closes: list[str], *, start_ms: int = 1_700_000_000_000) -> list[KlineBar]:
    bars: list[KlineBar] = []
    for i, c_str in enumerate(closes):
        c = _d(c_str)
        o = c - _d("0.5")
        h = c + _d("1")
        lo = c - _d("1")
        ot = start_ms + i * 300_000
        bars.append(KlineBar(ot, ot + 299_999, o, h, lo, c, _d(100 + i)))
    return bars


# ==================== CryptoIndicatorCalculator ====================


def test_calc_all_insufficient_bars_returns_error() -> None:
    rows = _make_trend_klines(29)
    assert CryptoIndicatorCalculator.calc_all(rows) == {"error": "K线数据不足"}
    assert CryptoIndicatorCalculator.calc_all(None) == {"error": "K线数据不足"}


def test_calc_all_exact_ma_ema_rsi_macd_boll_atr_kdj_adx_obv_volume() -> None:
    # Linearly increasing series: c_i = 101 + i for i = 0..109 (110 bars)
    rows = _make_trend_klines(110, start=101.0, step=1.0)
    res = CryptoIndicatorCalculator.calc_all(rows)

    # Last close is 210. MA7 = avg(204..210) = 207.00000000
    assert res["ma7"] == _d("207.00000000")
    # MA25 = avg(186..210) = 198.00000000
    assert res["ma25"] == _d("198.00000000")
    # MA99 = avg(112..210) = 161.00000000
    assert res["ma99"] == _d("161.00000000")
    assert res["ma_alignment"] == 1
    assert res["ema12"] > res["ema20"] > res["ema26"]
    assert res["ema12"].as_tuple().exponent == -8

    # Monotonic up: avgLoss == 0 -> RSI == 100
    assert res["rsi14"] == _d("100")
    assert res["rsi14_trend"] == "sideways"

    # MACD on monotonic up: DIF > 0, DEA > 0, hist = (DIF - DEA) * 2
    assert res["macd_dif"] > _d("0")
    assert res["macd_dea"] > _d("0")
    expected_hist = ((res["macd_dif"] - res["macd_dea"]) * _d("2")).quantize(_d("0.00000001"))
    assert res["macd_hist"] == expected_hist
    assert "macd_hist_trend" in res

    # Bollinger(20, 2): closes 191..210 -> mean 200.5, pop var = (20^2 - 1)/12 = 33.25
    assert res["boll_mid"] == _d("200.50000000")
    assert res["boll_upper"] > res["boll_mid"] > res["boll_lower"]
    assert res["boll_pb"] > _d("90")
    assert res["boll_bandwidth"] > _d("0")

    # TR_i = max(|H_i - L_i|=4, |H_i - C_{i-1}|=3, |L_i - C_{i-1}|=1) = 4 -> ATR14 = 4.00000000
    assert res["atr14"] == _d("4.00000000")

    # KDJ: close near top of 9-bar range -> K, D high
    assert res["kdj_k"] > _d("80")
    assert res["kdj_d"] > _d("80")
    assert res["kdj_j"] == (res["kdj_k"] * _d("3") - res["kdj_d"] * _d("2")).quantize(_d("0.01")) or abs(
        res["kdj_j"] - (res["kdj_k"] * _d("3") - res["kdj_d"] * _d("2"))
    ) <= _d("0.02")

    # ADX: pure uptrend -> +DM=1, -DM=0 -> +DI=25.00, -DI=0.00, DX=100, ADX=100.00
    assert res["plus_di"] == _d("25.00")
    assert res["minus_di"] == _d("0.00")
    assert res["adx"] == _d("100.00")

    # OBV: monotonic rising
    assert res["obv"] > _d("0")
    assert res["obv_ma20"] > _d("0")
    assert res["obv_trend"] == "rising_5"
    assert res["close_trend"] == "rising_5"
    assert res["volume_ma20"] > _d("0")
    assert res["volume_ratio"] is not None


def test_calc_all_macd_golden_and_death_cross_and_short_series_defaults() -> None:
    # 30 bars (< 35): macd defaults to 0 and omits ma99
    short = _make_trend_klines(30, start=100.0, step=0.5)
    r_short = CryptoIndicatorCalculator.calc_all(short)
    assert "ma99" not in r_short
    assert r_short["macd_dif"] == _d("0")
    assert r_short["macd_dea"] == _d("0")
    assert r_short["macd_hist"] == _d("0")

    # Golden cross: long downtrend followed by sharp rally so DIF crosses above DEA on final bar
    closes_down = [_d(200 - i) for i in range(45)]
    # Ramp until exact golden cross
    found_golden = False
    series = list(closes_down)
    for _step in range(1, 25):
        series.append(series[-1] + _d(4))
        m = CryptoIndicatorCalculator.macd_full(series, 12, 26, 9)
        if m.get("macd_cross") == "golden":
            found_golden = True
            assert m["macd_dif"] > m["macd_dea"]
            assert m["macd_hist"] > _d("0")
            break
    assert found_golden

    # Death cross: long uptrend followed by sharp drop
    closes_up = [_d(100 + i) for i in range(45)]
    found_death = False
    series_d = list(closes_up)
    for _step in range(1, 25):
        series_d.append(series_d[-1] - _d(4))
        m = CryptoIndicatorCalculator.macd_full(series_d, 12, 26, 9)
        if m.get("macd_cross") == "death":
            found_death = True
            assert m["macd_dif"] < m["macd_dea"]
            assert m["macd_hist"] < _d("0")
            break
    assert found_death


def test_calc_all_boll_scale_invariance_and_research_snapshot() -> None:
    # Mirrors upstream CryptoIndicatorCalculatorTest
    tiny = []
    scaled = []
    for i in range(30):
        c = _d("0.00001") if i % 2 == 0 else _d("0.00002")
        big = c * _d("1000000")
        tiny.append([c, c, c, _d("100")])
        scaled.append([big, big, big, _d("100")])

    a = CryptoIndicatorCalculator.calc_all(tiny)
    b = CryptoIndicatorCalculator.calc_all(scaled)
    assert a["boll_bandwidth"] == b["boll_bandwidth"]
    assert a["boll_pb"] == b["boll_pb"]

    # tailMeanExcludingLast(1..31, 30) == 15.50000000
    mean = CryptoIndicatorCalculator.tail_mean_excluding_last([_d(i) for i in range(1, 32)], 30)
    assert mean == _d("15.50000000")

    # calc_research_snapshot includes atr_spike_ratio when enough bars
    klines = _make_trend_klines(50, start=101.0, step=1.0)
    snap = CryptoIndicatorCalculator.calc_research_snapshot(klines, last_closed=False)
    for key in ("atr14_closed", "atr_mean_30_closed", "atr_spike_ratio", "rsi14", "adx", "plus_di", "minus_di"):
        assert key in snap
    assert snap["atr_spike_ratio"] == _d("1.0000")

    # Taker buy ratio
    assert CryptoIndicatorCalculator.calc_taker_buy_ratio(klines, 10) == pytest.approx(0.6)
    assert CryptoIndicatorCalculator.calc_taker_buy_ratio(klines[:2], 10) == 0.5


# ==================== KlineStructureCalculator ====================


def test_structure_all_12_sections_neutral_and_anti_repaint() -> None:
    # Create wave with clear swings at idx 12 (peak) and idx 24 (trough), total 40 bars
    bars: list[KlineBar] = []
    for i in range(40):
        if i <= 12:
            base = 100 + i * 2
        elif i <= 24:
            base = 124 - (i - 12) * 3
        else:
            base = 88 + (i - 24) * 2
        c = _d(base)
        o = c - _d("0.5")
        h = c + _d("1")
        lo = c - _d("1")
        ot = 1_700_000_000_000 + i * 300_000
        bars.append(KlineBar(ot, ot + 299_999, o, h, lo, c, _d(100 + (i % 7) * 50)))

    p = StructureParams(swing_window=4, equal_segments=3, last_n=10, focus_radius=2, ma_periods=(10, 20))
    out = KlineStructureCalculator.compute(bars, p)

    expected_keys = {
        "errors",
        "warnings",
        "meta",
        "range",
        "bar_stats",
        "swings",
        "segments_equal",
        "segments_swing",
        "volume",
        "volatility",
        "ma_context",
        "levels",
        "focus_bars",
    }
    assert set(out.keys()) == expected_keys
    assert out["errors"] == []

    # Pure neutral: NO FVG, OB, or regime labels anywhere
    serialized = json.dumps(out, default=str).lower()
    for forbidden in ("fvg", "order_block", "regime", "bullish_bias", "bearish_bias"):
        assert forbidden not in serialized

    # Anti-repaint: no swing within last swing_window bars (idx >= 36) or first 4 bars (idx < 4)
    swing_indices = [s["idx"] for s in out["swings"]]
    assert all(4 <= idx < 36 for idx in swing_indices)
    assert 12 in swing_indices
    assert 24 in swing_indices

    # Swing segments share boundary bars -> sum(volume_sum) > total volume
    assert len(out["segments_swing"]) >= 2
    seg_vol_sum = sum(seg["volume_sum"] for seg in out["segments_swing"])
    assert seg_vol_sum > out["volume"]["total"]
    assert out["segments_swing"][0]["i1"] - 1 == out["segments_swing"][1]["i0"]

    # Equal segments partition [0, 40)
    assert len(out["segments_equal"]) == 3
    assert sum(seg["bar_count"] for seg in out["segments_equal"]) == 40

    # Volatility: atr14 matches CryptoIndicatorCalculator.atr identically
    calc_atr = CryptoIndicatorCalculator.atr(
        [b.high for b in bars], [b.low for b in bars], [b.close for b in bars], 14
    )
    assert calc_atr is not None
    assert out["volatility"]["atr14"] == Decimal(format(calc_atr.normalize(), "f").rstrip("0").rstrip("."))
    assert out["volatility"]["avg_tr_14"] is not None

    # Levels: 24 midpoint vol_bins, top <= 8 sorted descending
    assert out["levels"]["vol_bin_count"] == 24
    vol_bins = out["levels"]["vol_bins"]
    assert 1 <= len(vol_bins) <= 8
    vols_desc = [b["volume"] for b in vol_bins]
    assert vols_desc == sorted(vols_desc, reverse=True)

    # Focus bars
    assert len(out["focus_bars"]["last"]) == 10
    assert any(b["idx"] == out["range"]["high_idx"] for b in out["focus_bars"]["around_high"])


def test_structure_validation_errors_warnings_and_h_before_l() -> None:
    assert KlineStructureCalculator.compute(None)["errors"] == ["bars is null"]
    assert KlineStructureCalculator.compute([])["errors"] == ["bars is empty"]

    bad_bars = [
        KlineBar(i * 60_000, i * 60_000 + 59_999, _d(10), _d(9), _d(11), _d(10), _d(-1))
        for i in range(4)
    ]
    bad_out = KlineStructureCalculator.compute(bad_bars)
    assert bad_out["errors"][-1] == "..."
    # Each bar emits 2 errors; breaks once len(errors) >= 5 (after bar[2] = 6 errors) + "..."
    assert len(bad_out["errors"]) == 7

    # Single engulfing bar in middle of 11-bar flat series -> both H and L emitted, H before L
    bars = _make_bars_from_closes(["100"] * 11)
    bars[5] = KlineBar(bars[5].open_time, bars[5].close_time, _d(100), _d(150), _d(50), _d(100), _d(500))
    out = KlineStructureCalculator.compute(bars, StructureParams(swing_window=3))
    swings_at_5 = [s for s in out["swings"] if s["idx"] == 5]
    assert [s["type"] for s in swings_at_5] == ["H", "L"]
    assert "short_series:bar_count=11" in out["warnings"]


# ==================== CacheExpiry, KlineFetcher, Collect/Build/Readings, Stream & Warmup ====================


def test_cache_expiry_edge_guard_and_bar_cap() -> None:
    # Within 2s of 5m boundary (300_000): expire at fetched + 2000
    assert CacheExpiry.at(300_500, 60_000, 300_000) == 302_500
    # Mid-bar: min(fetched + 60_000, next_boundary)
    assert CacheExpiry.at(580_000, 60_000, 300_000) == 600_000
    assert CacheExpiry.at(310_000, 60_000, 300_000) == 370_000
    # interval <= 0: pure TTL
    assert CacheExpiry.at(10_000, 5_000, 0) == 15_000


async def test_kline_fetcher_single_flight_slice_and_closed_window_ttl() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        lim = int(request.url.params["limit"])
        raw = [
            [1_700_000_000_000 + i * 300_000, "100", "105", "95", str(100 + i), "10", 1_700_000_299_999 + i * 300_000, "0", 1, "5"]
            for i in range(lim)
        ]
        return httpx.Response(200, text=json.dumps(raw))

    now_val = [1_700_100_010_000]
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    binance = BinanceRestClient(http_client=http_client, now_ms=lambda: now_val[0])
    fetcher = KlineFetcher(binance, ttl_ms=60_000, now_ms=lambda: now_val[0])

    # Concurrent calls coalesce into 1 upstream call
    a, b = await asyncio.gather(
        fetcher.fetch("BTCUSDT", "5m", 50),
        fetcher.fetch("BTCUSDT", "5m", 50),
    )
    assert calls == 1
    assert len(a) == 50 and len(b) == 50

    # Shorter request slices from cache without network call
    c = await fetcher.fetch("BTCUSDT", "5m", 20)
    assert calls == 1
    assert len(c) == 20
    assert c[-1] == a[-1]

    # Historical already-closed window gets 24h TTL
    hist = await fetcher.fetch("BTCUSDT", "5m", 10, end_time_ms=1_700_000_000_000)
    assert calls == 2 and len(hist) == 10
    now_val[0] += 12 * 3_600_000  # +12h still cached
    hist2 = await fetcher.fetch("BTCUSDT", "5m", 10, end_time_ms=1_700_000_000_000)
    assert calls == 2 and len(hist2) == 10
    await http_client.aclose()


async def test_build_features_and_market_readings_all_sections_and_flags() -> None:
    now_ms = 1_700_050_000_000
    # Build 35 closed 5m bars + 1 unclosed bar at end
    kline_rows_5m = []
    for i in range(36):
        ot = now_ms - (35 - i) * 300_000
        ct = ot + 299_999 if i < 35 else now_ms + 60_000
        kline_rows_5m.append(
            [ot, "100", "105", "95", str(100 + i), "50", ct, "5000", 10, "30"]
        )
    raw_data: dict[str, Any] = {
        "kline_map": {"BTCUSDT": {"5m": json.dumps(kline_rows_5m)}},
        "ticker_map": {"BTCUSDT": json.dumps({"lastPrice": "135.5"})},
        "spot_ticker_map": {"BTCUSDT": json.dumps({"lastPrice": "135.0"})},
        "funding_rate_map": {
            "BTCUSDT": json.dumps(
                {
                    "lastFundingRate": "0.0001",
                    "nextFundingTime": now_ms + 3600_000,
                    "markPrice": "135.4",
                    "indexPrice": "135.2",
                }
            )
        },
        "orderbook_map": {"BTCUSDT": json.dumps({"bids": [["135", "2"], ["134", "3"]], "asks": [["136", "4"]]})},
        "spot_orderbook_map": {"BTCUSDT": json.dumps({"bids": [["135", "1"]], "asks": [["136", "2"]]})},
        "oi_hist_map": {
            "BTCUSDT": json.dumps(
                [
                    {"sumOpenInterest": "1000", "sumOpenInterestValue": "135000", "timestamp": now_ms - 3600_000}
                    for _ in range(13)
                ]
            )
        },
        "long_short_ratio_map": {
            "BTCUSDT": json.dumps(
                [
                    {"longShortRatio": "1.2", "longAccount": "0.55", "shortAccount": "0.45", "timestamp": now_ms - 300_000},
                    {"longShortRatio": "1.5", "longAccount": "0.60", "shortAccount": "0.40", "timestamp": now_ms},
                ]
            )
        },
        "top_trader_position_map": {
            "BTCUSDT": json.dumps(
                [
                    {"longShortRatio": "1.1", "timestamp": now_ms - 600_000},
                    {"longShortRatio": "1.3", "timestamp": now_ms},
                ]
            )
        },
        "taker_long_short_map": {
            "BTCUSDT": json.dumps(
                [{"buyVol": "100", "sellVol": "80", "buySellRatio": "1.25", "timestamp": now_ms}]
            )
        },
        "force_orders_map": {
            "BTCUSDT": json.dumps(
                [
                    {"side": "SELL", "price": "135", "origQty": "10", "time": now_ms - 60_000},
                    {"side": "BUY", "price": "135", "origQty": "5", "time": now_ms - 600_000},
                ]
            )
        },
        "fear_greed_data": json.dumps({"data": [{"value": "76"}]}),
        "dvol_data": json.dumps({"result": {"data": [[now_ms, 50, 52, 49, 51.5]]}}),
    }

    mock_of = AsyncMock(spec=OrderFlowAggregator)
    mock_of.has_data.return_value = True
    mock_of.get_metrics.return_value = OrderFlowMetrics(
        buy_usdt=120_000.0, sell_usdt=80_000.0, large_buy_usdt=60_000.0, large_sell_usdt=0.0, trade_count=25
    )
    mock_of.get_last_update_ms.return_value = now_ms - 45_000  # >30s -> STALE_AGG_TRADE

    builder = BuildFeaturesBuilder(mock_of, KlineInterval.M5, now_ms=lambda: now_ms)
    res = await builder.build_features("BTCUSDT", raw_data)
    snap = res["feature_snapshot"]
    readings = res["readings"]

    assert snap.last_price == _d("135.5")
    assert snap.spot_perp_basis_bps == pytest.approx(37.04)
    assert snap.fear_greed_index == 76
    assert snap.fear_greed_label == "EXTREME_GREED"
    assert snap.dvol_index == 51.5
    assert snap.atr is not None
    # Quality flags: missing 1m, 15m, 1h, 4h, 1d -> PARTIAL_KLINE_DATA + STALE_AGG_TRADE
    assert "MISSING_TF_1M" in snap.quality_flags
    assert "PARTIAL_KLINE_DATA" in snap.quality_flags
    assert "STALE_AGG_TRADE" in snap.quality_flags
    assert "NO_ORDERBOOK" not in snap.quality_flags

    # All 9 MarketReadings sections populated
    for sec in (
        "accountLongShort",
        "openInterest",
        "topTraderPositionLongShort",
        "takerVolume5m",
        "funding",
        "liquidations",
        "futuresBookTop5",
        "spotBookTop5",
        "trades3m",
    ):
        assert sec in readings
    assert readings["liquidations"]["last5m"]["longUsd"] == _d("1350")
    assert readings["liquidations"]["last30m"]["shortUsd"] == _d("675")
    assert readings["futuresBookTop5"]["bidQty"] == _d("5")
    assert readings["trades3m"]["count"] == 25


async def test_collect_data_node_market_data_service_stream_consumer_and_warmup() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/klines"):
            rows = [
                [1_700_000_000_000 + i * 60_000, "100", "102", "99", "101", "10", 1_700_000_059_999 + i * 60_000, "0", 1, "5"]
                for i in range(35)
            ]
            return httpx.Response(200, text=json.dumps(rows))
        if path.endswith("/ticker/24hr"):
            return httpx.Response(200, text=json.dumps({"lastPrice": "101.0"}))
        if path.endswith("/premiumIndex"):
            return httpx.Response(
                200,
                text=json.dumps({"lastFundingRate": "0.0001", "nextFundingTime": 1_700_000_000_000, "markPrice": "101", "indexPrice": "101"}),
            )
        if path.endswith("/depth"):
            return httpx.Response(200, text=json.dumps({"bids": [["100", "1"]], "asks": [["102", "1"]]}))
        if path.endswith("/fundingRate"):
            return httpx.Response(200, text=json.dumps([{"fundingRate": "0.0001"}]))
        return httpx.Response(200, text="[]")

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    binance = BinanceRestClient(http_client=http_client)
    mock_force_store = AsyncMock()
    mock_force_store.get_recent.return_value = [
        ForceOrderRecord("BTCUSDT", "SELL", _d("100"), _d("2"), 1_700_000_000_000)
    ]

    node = CollectDataNode(binance, force_order_store=mock_force_store)
    collected = await node.collect("BTCUSDT", pre_fetched_fear_greed='{"data":[{"value":"50"}]}')
    assert collected["data_available"] is True
    assert set(collected["kline_map"]["BTCUSDT"].keys()) == {"1m", "5m", "15m", "1h", "4h", "1d"}

    # MarketDataService raw cache + orderbook WS preference
    mock_depth = AsyncMock(spec=DepthStreamCache)
    mock_depth.get_fresh_depth.return_value = '{"bids":[["99","5"]],"asks":[["101","5"]]}'
    mds = MarketDataService(binance, depth_cache=mock_depth)
    assert await mds.orderbook("BTCUSDT") == '{"bids":[["99","5"]],"asks":[["101","5"]]}'
    assert await mds.funding_history("BTCUSDT") is not None
    assert await mds.derivatives_series(DerivSeries.OPEN_INTEREST, "BTCUSDT", "5m", 10) == "[]"

    # KlineStreamConsumer: auto-ACK even when listener raises
    mock_redis = AsyncMock()
    received = []

    async def bad_listener(ev: Any) -> None:
        received.append(ev)
        raise RuntimeError("boom")

    consumer = KlineStreamConsumer(mock_redis, listeners=[bad_listener])
    ev = await consumer.process_record(
        "1-0",
        {
            "symbol": "BTCUSDT",
            "interval": "5m",
            "openTime": "1000",
            "closeTime": "300999",
            "open": "100",
            "high": "105",
            "low": "99",
            "close": "104",
            "volume": "20",
        },
    )
    assert ev is not None and ev.symbol == "BTCUSDT" and len(received) == 1
    mock_redis.xack.assert_awaited_once_with("stream:kline:closed", "quant", "1-0")

    # KlineHistoryWarmup: iterates symbols and isolates single-symbol errors
    mock_store = AsyncMock()
    mock_store.backfill_missing.side_effect = [12, RuntimeError("net err")]
    warmup = KlineHistoryWarmup(mock_store, symbols=("BTCUSDT", "ETHUSDT"), now_ms=lambda: 200 * 86_400_000)
    res_map = await warmup.run()
    assert res_map == {"BTCUSDT": 12}
    assert mock_store.backfill_missing.await_count == 2
    await http_client.aclose()


async def test_force_order_store_uses_naive_sgt_cutoff_and_reads_amount() -> None:
    captured: list[tuple[str, tuple[Any, ...]]] = []

    class FakeDb:
        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            captured.append((sql, args))
            return [
                {
                    "symbol": "BTCUSDT",
                    "side": "SELL",
                    "avg_price": _d("100000"),
                    "quantity": _d("2"),
                    "amount": _d("200500.00"),
                    "trade_time": datetime(2026, 7, 8, 12, 15, 0),
                }
            ]

    # 04:30 UTC == 12:30 Asia/Singapore -> minus 30m == naive 12:00:00 SGT
    fixed_utc = datetime(2026, 7, 8, 4, 30, 0, tzinfo=UTC)
    store = ForceOrderStore(FakeDb(), now_fn=lambda: fixed_utc)  # type: ignore[arg-type]
    records = await store.get_recent("BTCUSDT", 30)

    assert len(captured) == 1
    sql, args = captured[0]
    assert "NOW()" not in sql
    assert "trade_time > $2" in sql
    assert args == ("BTCUSDT", datetime(2026, 7, 8, 12, 0, 0))
    assert args[1].tzinfo is None
    assert len(records) == 1
    assert records[0].amount == _d("200500.00")

    # Fallback amount = avg_price * quantity when omitted
    fallback = ForceOrderRecord("BTCUSDT", "SELL", _d("100"), _d("2.5"), 1_700_000_000_000)
    assert fallback.amount == _d("250.0")


async def test_kline_history_warmup_stop_cancels_inflight_task() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class HangingStore:
        async def backfill_missing(self, symbol: str, from_ms: int, to_ms: int) -> int:
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return 0

    warmup = KlineHistoryWarmup(HangingStore(), symbols=("BTCUSDT",))  # type: ignore[arg-type]
    task = warmup.start()
    await started.wait()
    await warmup.stop()
    assert task.cancelled() or task.done()
    assert cancelled.is_set()
    assert warmup._task is None
