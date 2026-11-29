"""Unit tests for wiib_common.market: symbols, fees, BinanceRestClient, KlineHistoryStore, PolymarketPriceClient."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import httpx
import pytest

from wiib_common.market import (
    ALL_CRYPTO_SYMBOLS,
    ALL_FUTURES_SYMBOLS,
    ALL_SPOT_SYMBOLS,
    BSTOCK_SYMBOLS,
    CRYPTO_SPOT_SYMBOLS,
    NON_CRYPTO_FUTURES_SYMBOLS,
    WATCH_SYMBOLS,
    BinanceRestClient,
    BinanceWeightMeter,
    FuturesFeeRates,
    KlineBar,
    KlineHistoryStore,
    PolymarketPriceClient,
    PredictionFee,
    TradeFilterDefaults,
    normalize_symbol,
    parse_raw_klines,
    round2,
    round2_ceil,
    round4,
    round4_down,
    round8,
)


def test_symbols_filters_fees_and_rounding() -> None:
    assert len(CRYPTO_SPOT_SYMBOLS) == 7
    assert len(BSTOCK_SYMBOLS) == 10
    assert len(ALL_SPOT_SYMBOLS) == 17
    assert len(ALL_FUTURES_SYMBOLS) == 16
    assert len(ALL_CRYPTO_SYMBOLS) == 8
    assert len(NON_CRYPTO_FUTURES_SYMBOLS) == 8
    assert WATCH_SYMBOLS == ("BTCUSDT", "ETHUSDT")
    assert normalize_symbol("eth") == "ETHUSDT"
    assert normalize_symbol("dogeusdc") == "DOGEUSDT"
    with pytest.raises(ValueError):
        normalize_symbol("SOLUSDT")

    # Filters
    btc_fut = TradeFilterDefaults.futures("BTCUSDT")
    assert btc_fut is not None
    assert btc_fut.step_size == Decimal("0.001")
    assert btc_fut.min_notional == Decimal("50")
    assert TradeFilterDefaults.floor_to_step(Decimal("1.2349"), Decimal("0.01")) == Decimal("1.23")

    # Fees
    assert FuturesFeeRates.MAKER == Decimal("0.0002")
    assert FuturesFeeRates.TAKER == Decimal("0.0004")
    assert FuturesFeeRates.liq_fee_rate("BTCUSDT") == Decimal("0.0125")
    assert FuturesFeeRates.liq_fee_rate("HYPEUSDT") == Decimal("0.02")
    assert FuturesFeeRates.liq_fee_rate("SOLUSDT") == Decimal("0.015")
    assert FuturesFeeRates.liq_fee_rate("NEWCOINUSDT") == Decimal("0.015")

    # PredictionFee: 100 contracts at p=0.5 => 100 * 0.07 * 0.25 = 1.7500
    assert PredictionFee.commission(Decimal("100"), Decimal("0.5")) == Decimal("1.7500")
    assert PredictionFee.commission(Decimal("10"), Decimal("0.8")) == Decimal("0.1120")

    # Rounding helpers
    assert round2(Decimal("1.005")) == Decimal("1.01")
    assert round2_ceil(Decimal("1.001")) == Decimal("1.01")
    assert round4(Decimal("1.23455")) == Decimal("1.2346")
    assert round4_down(Decimal("1.23459")) == Decimal("1.2345")
    assert round8(Decimal("0.123456789")) == Decimal("0.12345679")


async def test_binance_rest_circuit_breaker_weight_slim_and_fear_greed() -> None:
    clock = [1_000_000]
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "alternative.me" in url:
            return httpx.Response(200, json={"data": [{"value": "72"}]})
        if "trigger429" in url:
            return httpx.Response(
                429,
                headers={"Retry-After": "180", BinanceWeightMeter.HEADER: "2350"},
                text="rate limited",
            )
        if "/fapi/v1/klines" in url:
            sample = [[1000, "10", "12", "9", "11", "100", 1999, "1100", 5, "60", "660", "0"]]
            return httpx.Response(200, headers={BinanceWeightMeter.HEADER: "420"}, json=sample)
        if "/api/v3/ticker/24hr" in url:
            # Verify no double encoding (%255B)
            assert "%255B" not in url
            assert "%5B" in url
            return httpx.Response(200, headers={BinanceWeightMeter.HEADER: "9999"}, json=[])
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        client = BinanceRestClient(http_client=hc, now_ms=lambda: clock[0])

        # 1. Futures klines light slices 12 cols -> 10 cols & records fapi weight
        slim = await client.get_futures_klines_light("BTCUSDT", "5m", limit=10)
        assert slim is not None
        parsed = json.loads(slim)
        assert len(parsed[0]) == 10
        assert parsed[0][9] == "60"
        assert client.weight.reading().used == 420

        # 2. Spot weight header must NOT pollute fapi weight meter
        assert await client.get_24h_tickers(["BTCUSDT", "ETHUSDT"]) == "[]"
        assert client.weight.reading().used == 420

        # 3. Trigger 429 with Retry-After=180s -> blocks for 180_000ms (> 120_000ms floor)
        assert await client.get_futures_24h_ticker("trigger429") is None
        assert client.blocked is True
        assert client.blocked_until == 1_000_000 + 180_000
        assert client.weight.reading().used == 2350

        # 4. Subsequent Binance call is skipped (zero HTTP calls made)
        count_before = len(calls)
        assert await client.get_ticker_price("BTCUSDT") is None
        assert len(calls) == count_before

        # 5. Fear & Greed bypasses Binance circuit breaker!
        fg = await client.get_fear_greed_index(1)
        assert fg is not None and "72" in fg

        # 6. After 60s, weight meter becomes stale -> reports 0; still blocked until 180s
        clock[0] += 61_000
        assert client.weight.reading().used == 0
        assert client.blocked is True

        # 7. After 180s, breaker opens again
        clock[0] += 120_000
        assert client.blocked is False
        assert await client.get_ticker_price("BTCUSDT") == "{}"


async def test_kline_store_helpers_and_backfill() -> None:
    assert KlineHistoryStore.normalize_symbol(" btcusdt ") == "BTCUSDT"
    with pytest.raises(ValueError):
        KlineHistoryStore.normalize_symbol("   ")
    assert KlineHistoryStore.align_up(300_001, 300_000) == 600_000
    assert KlineHistoryStore.align_up(600_000, 300_000) == 600_000

    gaps = KlineHistoryStore.missing_ranges(0, 1_500_000, 300_000, {300_000, 600_000, 1_200_000})
    assert gaps == [(0, 300_000), (900_000, 1_200_000), (1_500_000, 1_800_000)]

    bars = parse_raw_klines(
        json.dumps(
            [
                [0, "100", "110", "95", "105", "10", 299_999],
                [300_000, "105", "120", "101", "115", "20", 599_999],
            ]
        )
    )
    assert len(KlineBar.closed(bars, now_ms=400_000)) == 1
    assert KlineBar.low_high_after(bars, since_ms=299_999) == (Decimal("101"), Decimal("120"))

    # Mock DB backfill_missing
    class _FakeDB:
        def __init__(self) -> None:
            self.rows: dict[int, tuple[Any, ...]] = {}

        async def fetch(self, _query: str, *args: Any) -> list[dict[str, Any]]:
            return [{"open_time": ot} for ot in sorted(self.rows)]

        async def executemany(self, _query: str, rows: list[tuple[Any, ...]]) -> None:
            for r in rows:
                self.rows[int(r[2])] = r

    raw_resp = json.dumps(
        [
            [300_000, "100", "101", "99", "100.5", "5", 599_999],
            [600_000, "100.5", "102", "100", "101", "6", 899_999],
        ]
    )

    def binance_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=raw_resp)

    async with httpx.AsyncClient(transport=httpx.MockTransport(binance_handler)) as hc:
        rest = BinanceRestClient(http_client=hc)
        db = _FakeDB()
        store = KlineHistoryStore(db=db, binance_rest=rest)  # type: ignore[arg-type]
        inserted = await store.backfill_missing("btcusdt", 300_000, 900_000)
        assert inserted == 2
        assert sorted(db.rows.keys()) == [300_000, 600_000]
        # Second call sees zero gaps -> zero inserts
        assert await store.backfill_missing("btcusdt", 300_000, 900_000) == 0


async def test_polymarket_price_and_gamma_client() -> None:
    ws = 1_700_000_100
    url = PolymarketPriceClient.build_price_url(ws)
    assert "twapEnabled=true" in url
    assert "twapLookbackSeconds=60" in url
    assert "variant=fiveminute" in url
    assert PolymarketPriceClient.event_slug(ws) == f"btc-updown-5m-{ws}"

    def handler(request: httpx.Request) -> httpx.Response:
        if "crypto-price" in str(request.url):
            return httpx.Response(
                200,
                json={"openPrice": 95123.45, "closePrice": 95200.12, "completed": True},
            )
        if "gamma-api.polymarket.com" in str(request.url):
            return httpx.Response(
                200,
                headers={"Date": "Fri, 27 Nov 2026 10:00:00 GMT"},
                json={
                    "markets": [
                        {
                            "slug": f"btc-updown-5m-{ws}",
                            "outcomes": '["Down","Up"]',
                            "clobTokenIds": '["tok-down","tok-up"]',
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        pm = PolymarketPriceClient(http_client=hc)
        price = await pm.fetch_crypto_price(ws)
        assert price is not None
        assert price.open_price == Decimal("95123.45")
        assert price.close_price == Decimal("95200.12")
        assert price.completed is True

        gamma = await pm.fetch_gamma_event(PolymarketPriceClient.event_slug(ws))
        assert gamma is not None
        assert gamma.up_token_id == "tok-up"
        assert gamma.down_token_id == "tok-down"
        assert gamma.upstream_time_ms is not None and gamma.upstream_time_ms > 0
