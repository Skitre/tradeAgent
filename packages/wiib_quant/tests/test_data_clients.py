"""Unit & async tests for wiib_quant.clients (Binance Testnet, SimTradeClient/SimOrderRetry, and external feeds)."""

from __future__ import annotations

import hashlib
import hmac
import json
import locale
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from decimal import Decimal
from urllib.parse import parse_qsl

import httpx
import pytest

from wiib_common.enums import AgentLang, ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.schemas import (
    FuturesAdjustLeverageRequest,
    FuturesCloseRequest,
    FuturesOpenRequest,
    FuturesOrderProtectionRequest,
    FuturesStopLossRequest,
    FuturesTakeProfitRequest,
    NewsEventItem,
    SlTpItem,
)
from wiib_quant.clients import (
    BinanceApiException,
    BinanceFuturesTestnetClient,
    BinanceFuturesTestnetConfig,
    BinanceSigner,
    BlockBeatsClient,
    BlockBeatsConfig,
    CrossAssetService,
    DefiLlamaClient,
    DeribitClient,
    DeribitOptionBook,
    FundFlowService,
    HyperliquidBucket,
    HyperliquidClient,
    NewsCache,
    NewsFlashLocalizer,
    NewsTranslation,
    PlaceOrderRequest,
    RateLimitedException,
    SimBizException,
    SimOrderRetry,
    SimTradeClient,
    TftcClient,
    YahooFinanceClient,
    compute_deribit_iv_metrics,
)

# ==================== BinanceFuturesTestnetClient ====================


async def test_binance_testnet_hmac_signature_whitelist_and_all_11_endpoints() -> None:
    secret = "test-secret-key-123"
    api_key = "test-api-key-abc"
    captured: list[tuple[str, str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        raw_qs = request.url.query.decode("utf-8")
        captured.append((request.method, request.url.path, raw_qs, dict(request.headers)))

        # Verify HMAC-SHA256 signature on every single request
        assert request.headers["x-mbx-apikey"] == api_key
        assert request.headers["content-length"] == "0"
        assert request.content == b""
        query_without_sig, sig_part = raw_qs.rsplit("&signature=", 1)
        expected_sig = hmac.new(secret.encode(), query_without_sig.encode(), hashlib.sha256).hexdigest()
        assert sig_part == expected_sig
        assert "recvWindow=5000" in query_without_sig
        assert "timestamp=1700000000000" in query_without_sig

        path = request.url.path
        if path == "/fapi/v3/account":
            return httpx.Response(200, json={"totalWalletBalance": "1000.50", "availableBalance": "900.25"})
        if path == "/fapi/v3/positionRisk":
            return httpx.Response(200, json=[{"symbol": "BTCUSDT", "positionAmt": "0.1", "unRealizedProfit": "12.5"}])
        if path == "/fapi/v1/order":
            return httpx.Response(200, json={"orderId": 42, "symbol": "BTCUSDT", "status": "NEW"})
        if path in ("/fapi/v1/openOrders", "/fapi/v1/allOrders"):
            return httpx.Response(200, json=[{"orderId": 42, "symbol": "BTCUSDT", "status": "FILLED"}])
        if path == "/fapi/v1/allOpenOrders":
            return httpx.Response(200, json={"code": 200, "msg": "success"})
        if path == "/fapi/v1/leverage":
            return httpx.Response(200, json={"symbol": "BTCUSDT", "leverage": 20, "maxNotionalValue": "500000"})
        if path == "/fapi/v1/userTrades":
            return httpx.Response(200, json=[{"id": 1, "orderId": 42, "symbol": "BTCUSDT", "price": "50000", "maker": True}])
        if path == "/fapi/v1/income":
            return httpx.Response(200, json=[{"symbol": "BTCUSDT", "incomeType": "REALIZED_PNL", "income": "15.2"}])
        return httpx.Response(404, json={"code": -1, "msg": "not found"})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = BinanceFuturesTestnetConfig(api_key=api_key, secret_key=secret)
    client = BinanceFuturesTestnetClient(cfg, http_client=http_client, now_ms=lambda: 1_700_000_000_000)

    # Whitelist enforcement
    with pytest.raises(ValueError, match="whitelist"):
        await client.get_open_orders("SOLUSDT")
    with pytest.raises(ValueError, match="leverage"):
        await client.set_leverage("BTCUSDT", 200)

    # All 11 SIGNED endpoints
    acct = await client.get_account()
    assert acct.total_wallet_balance == Decimal("1000.50")

    risks = await client.get_position_risk("BTCUSDT")
    assert risks[0].un_realized_profit == Decimal("12.5")

    order = await client.place_order(
        PlaceOrderRequest(
            symbol="BTCUSDT",
            side="BUY",
            type="LIMIT",
            quantity=Decimal("1E-5"),  # Must serialize without scientific notation!
            price=Decimal("50000.5"),
            time_in_force="GTX",
            reduce_only=False,
        )
    )
    assert order.order_id == 42
    # Check plain decimal & lowercase bool in query string
    place_qs = captured[-1][2]
    assert "quantity=0.00001" in place_qs
    assert "reduceOnly=false" in place_qs

    assert (await client.query_order("BTCUSDT", order_id=42)).order_id == 42
    assert (await client.cancel_order("BTCUSDT", order_id=42)).order_id == 42
    assert len(await client.get_open_orders("BTCUSDT")) == 1
    assert (await client.cancel_all_open_orders("BTCUSDT")).code == 200
    assert (await client.set_leverage("BTCUSDT", 20)).leverage == 20
    assert (await client.get_user_trades("BTCUSDT", limit=50))[0].maker is True
    assert len(await client.get_all_orders("BTCUSDT", limit=50)) == 1
    assert (await client.get_income("BTCUSDT", income_type="REALIZED_PNL"))[0].income == Decimal("15.2")

    assert len(captured) == 11
    await http_client.aclose()


async def test_binance_testnet_error_parsing_and_zero_config_guard() -> None:
    # Zero-config startup allowed, SIGNED request raises RuntimeError
    unconfigured = BinanceFuturesTestnetClient(BinanceFuturesTestnetConfig())
    assert unconfigured.configured is False
    with pytest.raises(RuntimeError, match="secret_key"):
        await unconfigured.get_account()
    await unconfigured.close()

    # Golden signature check
    sig = BinanceSigner("NhqPtmdSJYdKjVHjAuwjgCO4xvknX3f6k").sign("symbol=BTCUSDT&recvWindow=5000&timestamp=1")
    assert len(sig) == 64 and sig == sig.lower()

    # Error response parsing
    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(400, json={"code": -2010, "msg": "Account has insufficient balance"})
        )
    )
    client = BinanceFuturesTestnetClient(
        BinanceFuturesTestnetConfig(api_key="k", secret_key="s"), http_client=http_client
    )
    with pytest.raises(BinanceApiException) as exc_info:
        await client.get_account()
    assert exc_info.value.http_status == 400
    assert exc_info.value.code == -2010
    assert "insufficient" in (exc_info.value.msg or "")
    await http_client.aclose()


# ==================== SimTradeClient & SimOrderRetry ====================


async def test_sim_trade_client_wraps_all_27_internal_endpoints() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-internal-token"] == "secret-tok"
        seen.append((request.method, request.url.path))
        path = request.url.path
        if path.startswith("/internal/behavior/"):
            return httpx.Response(200, json={"ok": True, "endpoint": path})
        if path.startswith("/internal/user/"):
            return httpx.Response(200, text="en")

        order_payload = {
            "orderId": 10,
            "symbol": "BTCUSDT",
            "orderSide": "OPEN_LONG",
            "orderType": "MARKET",
            "quantity": "0.1",
            "leverage": 5,
            "status": "FILLED",
        }
        pos_payload = {
            "id": 99,
            "userId": 7,
            "symbol": "BTCUSDT",
            "side": "LONG",
            "leverage": 5,
            "quantity": "0.1",
            "entryPrice": "60000",
            "margin": "1200",
            "status": "OPEN",
        }
        if path.endswith(("/open", "/close")) or "/cancel/" in path or "/order/" in path and not path.endswith("/protection"):
            return httpx.Response(200, json={"code": 0, "msg": None, "data": order_payload})
        if path.endswith(("/stop-loss", "/take-profit", "/protection", "/watch", "/leverage", "/delete-account")):
            return httpx.Response(200, json={"code": 0, "msg": None, "data": None})
        if path.endswith(("/pending-orders", "/orders")):
            return httpx.Response(200, json={"code": 0, "msg": None, "data": [order_payload]})
        if path.endswith(("/positions", "/closed-positions")):
            return httpx.Response(200, json={"code": 0, "msg": None, "data": [pos_payload]})
        if path.endswith("/balance"):
            return httpx.Response(200, json={"code": 0, "msg": None, "data": {"userId": 7, "balance": "10000", "equity": "10250.5"}})
        if path.endswith("/ledger"):
            return httpx.Response(200, json={"code": 0, "msg": None, "data": []})
        if path.endswith("/position-history"):
            return httpx.Response(200, json={"code": 0, "msg": None, "data": {"records": [], "total": 0, "size": 20, "current": 1, "pages": 0}})
        if path.endswith("/brackets"):
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "msg": None,
                    "data": {
                        "BTCUSDT": [
                            {"tier": 1, "notionalFloor": "0", "notionalCap": "300000", "maxLeverage": 150, "mmr": "0.004", "maintAmount": "0"}
                        ]
                    },
                },
            )
        if path.endswith("/ensure-account"):
            return httpx.Response(200, json={"code": 0, "msg": None, "data": {"userId": 1001, "balance": "10000"}})
        return httpx.Response(404)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sim = SimTradeClient("http://sim.local", "secret-tok", http_client=http_client)

    # All 19 /internal/futures/** endpoints
    assert (await sim.open_position(7, FuturesOpenRequest(symbol="BTCUSDT", side="LONG", quantity=Decimal("0.1"), leverage=5, order_type="MARKET"))).order_id == 10
    assert (await sim.close_position(7, FuturesCloseRequest(position_id=99, quantity=Decimal("0.1"), order_type="MARKET"))).order_id == 10
    await sim.set_stop_loss(7, FuturesStopLossRequest(position_id=99, stop_losses=[SlTpItem(price=Decimal("58000"))]))
    await sim.set_take_profit(7, FuturesTakeProfitRequest(position_id=99, take_profits=[SlTpItem(price=Decimal("65000"))]))
    assert (await sim.cancel_order(7, 10)).order_id == 10
    assert (await sim.get_order(7, 10)).order_id == 10
    assert len(await sim.get_pending_orders(7, "BTCUSDT")) == 1
    await sim.set_order_protection(7, 10, FuturesOrderProtectionRequest(stop_losses=[SlTpItem(price=Decimal("58000"))]))
    assert len(await sim.get_group_orders(7, "grp-1")) == 1
    assert len(await sim.get_positions(7, "BTCUSDT")) == 1
    assert len(await sim.get_closed_positions(7, 50)) == 1
    assert await sim.get_equity(7) == Decimal("10250.50000000")
    assert await sim.get_ledger(7, limit=30) == []
    assert (await sim.get_position_history(7, 1, 20)).total == 0
    await sim.watch_symbols(["BTCUSDT"])
    await sim.adjust_leverage(7, FuturesAdjustLeverageRequest(symbol="BTCUSDT", leverage=10))
    assert (await sim.get_brackets(["BTCUSDT"]))["BTCUSDT"][0].max_leverage == 150
    assert await sim.ensure_account("quant-FIBO", Decimal("10000")) == 1001
    await sim.delete_account("ai_trader_t1_r1")

    # All 7 /internal/behavior/** endpoints
    assert "user-profile" in await sim.get_behavior_user_profile(7)
    assert "portfolio-summary" in await sim.get_behavior_portfolio_summary(7)
    assert "asset-snapshots" in await sim.get_behavior_asset_snapshots(7)
    assert "crypto-stats" in await sim.get_behavior_crypto_stats(7)
    assert "bstock-stats" in await sim.get_behavior_bstock_stats(7)
    assert "futures-stats" in await sim.get_behavior_futures_stats(7)
    assert "prediction-stats" in await sim.get_behavior_prediction_stats(7)

    # /internal/user/{id}/lang
    assert await sim.get_user_lang(7) == "en"
    assert len(seen) == 27
    await http_client.aclose()


async def test_sim_order_retry_rules() -> None:
    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    # 1. Retries 2x at 2s on code 1106 (ORDER_IN_FLIGHT) and succeeds on 3rd attempt
    attempts = 0

    async def call_1106_then_ok() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise SimBizException(ErrorCode.ORDER_IN_FLIGHT.code, "in flight")
        return "filled"

    assert await SimOrderRetry.send(call_1106_then_ok, sleeper=fake_sleep) == "filled"
    assert attempts == 3
    assert sleeps == [2.0, 2.0]

    # 2. Retries on plain BizException(1106) and transport error, exhausting -> UnknownOutcome
    sleeps.clear()
    attempts = 0

    async def always_timeout() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("read timed out")
        raise BizException(ErrorCode.ORDER_IN_FLIGHT)

    with pytest.raises(SimOrderRetry.UnknownOutcome):
        await SimOrderRetry.send(always_timeout, sleeper=fake_sleep)
    assert attempts == 3
    assert sleeps == [2.0, 2.0]

    # 3. NEVER retries 1105 (ORDER_PROCESSING)
    sleeps.clear()
    attempts = 0

    async def fail_1105() -> str:
        nonlocal attempts
        attempts += 1
        raise SimBizException(ErrorCode.ORDER_PROCESSING.code, "lock contention")

    with pytest.raises(SimBizException) as exc1105:
        await SimOrderRetry.send(fail_1105, sleeper=fake_sleep)
    assert exc1105.value.code == 1105
    assert attempts == 1
    assert sleeps == []

    # 4. NEVER retries normal business errors (e.g. 1751 FUTURES_INSUFFICIENT_BALANCE)
    attempts = 0

    async def fail_biz() -> str:
        nonlocal attempts
        attempts += 1
        raise SimBizException(ErrorCode.FUTURES_INSUFFICIENT_BALANCE.code, "not enough")

    with pytest.raises(SimBizException) as exc_biz:
        await SimOrderRetry.send(fail_biz, sleeper=fake_sleep)
    assert exc_biz.value.code == 1751
    assert attempts == 1
    assert "not enough" in SimTradeClient.describe(exc_biz.value, lang=AgentLang.EN)


# ==================== Feeds: BlockBeats, FundFlow, CrossAsset, Deribit, Hyperliquid ====================


async def test_blockbeats_cache_and_localizer() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.headers["api-key"] == "bb-key"
        if calls == 1:
            return httpx.Response(
                200,
                json={
                    "status": 0,
                    "data": {
                        "data": [
                            {
                                "id": 101,
                                "title": "中文标题",
                                "content": "<p>正文 <b>加粗</b></p>",
                                "url": "https://x.com/1",
                                "create_time": "2026-07-09 00:30:12",
                            }
                        ]
                    },
                },
            )
        return httpx.Response(500, text="upstream down")

    now_val = [1_000_000]
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = BlockBeatsConfig(api_key="bb-key", expiry_ms=600_000)
    client = BlockBeatsClient(cfg, http_client=http_client)
    cache = NewsCache(client, cfg, now_ms=lambda: now_val[0])

    first = await cache.get_flashes()
    assert len(first) == 1 and first[0].plain_content() == "正文 加粗"
    # Within 10m TTL -> cached
    now_val[0] += 300_000
    assert len(await cache.get_flashes()) == 1 and calls == 1
    # Expired + upstream failure -> stale fallback
    now_val[0] += 400_000
    stale = await cache.get_flashes()
    assert len(stale) == 1 and calls == 2

    # Localizer: ZH skips DB; EN swaps translated columns individually
    class FakeRepo:
        def __init__(self) -> None:
            self.queried = 0

        async def select_translations(self, ids: list[int]) -> list[NewsTranslation]:
            self.queried += 1
            return [NewsTranslation(source_id=101, title_en="EN Title", content_en=None)]

        async def search(self, keyword: str | None, from_ms: int, to_ms: int, limit: int) -> list[NewsEventItem]:
            return [
                NewsEventItem(
                    id=101,
                    title="中文",
                    content="原文",
                    title_en="EN Title",
                    content_en="EN Body",
                    url="https://x.com/1",
                    published_at=1_700_000_000_000,
                )
            ]

    repo = FakeRepo()
    loc = NewsFlashLocalizer(repo)  # type: ignore[arg-type]
    zh = await loc.localize(first, AgentLang.ZH)
    assert repo.queried == 0 and zh[0].translated is False and zh[0].title == "中文标题"

    en = await loc.localize(first, AgentLang.EN)
    assert repo.queried == 1 and en[0].translated is True
    assert en[0].title == "EN Title" and en[0].plain == "正文 加粗"

    found = await loc.search("EN", 0, 2_000_000_000_000, 10, AgentLang.EN)
    assert found[0].title == "EN Title" and found[0].plain == "EN Body"
    await http_client.aclose()


async def test_fund_flow_cross_asset_and_deribit_iv() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "llama.fi" in url:
            return httpx.Response(
                200,
                json={
                    "peggedAssets": [
                        {
                            "pegType": "peggedUSD",
                            "gecko_id": "tether",
                            "circulating": {"peggedUSD": 120_000_000_000},
                            "circulatingPrevWeek": {"peggedUSD": 119_000_000_000},
                            "circulatingPrevMonth": {"peggedUSD": 115_000_000_000},
                        },
                        {
                            "pegType": "peggedUSD",
                            "gecko_id": "usd-coin",
                            "circulating": {"peggedUSD": 40_000_000_000},
                            "circulatingPrevWeek": {"peggedUSD": 39_500_000_000},
                            "circulatingPrevMonth": {"peggedUSD": 38_000_000_000},
                        },
                        {
                            "pegType": "peggedEUR",
                            "gecko_id": "eurc",
                            "circulating": {"peggedUSD": 999_000_000},
                        },
                    ]
                },
            )
        if "tftc.io" in url:
            return httpx.Response(
                200,
                json={
                    "updatedThrough": "2026-07-08",
                    "attribution": "TFTC CC BY 4.0",
                    "days": [
                        {"date": "2026-07-07", "netFlowUsd": 100_000_000, "perEtfUsd": {"IBIT": 100_000_000}},
                        {
                            "date": "2026-07-08",
                            "netFlowUsd": 250_000_000,
                            "totalNetAssetsUsd": 100_000_000_000,
                            "perEtfUsd": {"IBIT": 200_000_000, "FBTC": 50_000_000, "GBTC": 0},
                        },
                        {"date": "2026-07-09", "netFlowUsd": None},
                    ],
                },
            )
        if "yahoo.com" in url:
            return httpx.Response(
                200,
                json={
                    "chart": {
                        "result": [
                            {
                                "meta": {
                                    "regularMarketPrice": 5500.0,
                                    "chartPreviousClose": 5000.0,
                                    "regularMarketChangePercent": 1.234,
                                    "regularMarketTime": 1_700_000_000,
                                }
                            }
                        ]
                    }
                },
            )
        if "deribit.com" in url and "get_book_summary_by_currency" in url:
            ccy = dict(parse_qsl(request.url.query.decode())).get("currency")
            if ccy == "USDC":
                return httpx.Response(
                    200,
                    json={
                        "result": [
                            {"instrument_name": "XRP_USDC-3JAN26-1d52-C", "mark_iv": 65.0, "underlying_price": 1.5},
                            {"instrument_name": "SOL_USDC-3JAN26-150-C", "mark_iv": 70.0, "underlying_price": 150.0},
                        ]
                    },
                )
            return httpx.Response(200, json={"result": []})
        return httpx.Response(404)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    ff = FundFlowService(TftcClient(http_client=http_client), DefiLlamaClient(http_client=http_client))
    stables = await ff.stablecoins()
    assert stables is not None
    assert stables.total is not None and stables.total.mcap_musd == Decimal("160000.0")
    assert stables.usdt is not None and stables.usdt.change_7d_musd == Decimal("1000.0")
    assert stables.usdc is not None and stables.usdc.change_30d_musd == Decimal("2000.0")

    etf = await ff.etf_flows()
    assert etf is not None
    assert etf.cumulative_net_flow_musd == Decimal("350.0")
    assert etf.total_net_assets_musd == Decimal("100000.0")
    assert "GBTC" not in etf.latest_per_etf_musd

    # CrossAssetService: all 9 symbols in fixed order
    ca = CrossAssetService(YahooFinanceClient(http_client=http_client))
    quotes = await ca.snapshot()
    assert len(quotes) == 9
    assert [q.symbol for q in quotes] == [
        "^GSPC", "^IXIC", "ES=F", "NQ=F", "DX-Y.NYB", "^TNX", "^VIX", "GC=F", "CL=F"
    ]
    assert quotes[0].change_pct_5d == Decimal("10.00")
    assert quotes[0].change_pct_1d == Decimal("1.23")

    # Deribit linear filtering + decimal strike 1d52 + single-digit day 3JAN26 + IV skew/slope
    deribit = DeribitClient(http_client=http_client)
    assert DeribitClient.supports("BTC") and DeribitClient.has_dvol("BTC")
    assert DeribitClient.supports("XRP") and not DeribitClient.has_dvol("XRP")
    assert not DeribitClient.supports("DOGE")
    xrp_raw = await deribit.get_book_summary_by_currency("XRP")
    book = DeribitOptionBook.parse(xrp_raw)
    assert not book.is_empty
    only_quotes = next(iter(book.by_expiry.values()))
    assert len(only_quotes) == 1 and only_quotes[0].strike == pytest.approx(1.52)

    # Full ATM IV, 25d skew ([1.05S,1.08S] vs [0.92S,0.95S]), term slope
    iv_book = json.dumps(
        {
            "result": [
                {"instrument_name": "BTC-10JAN26-100000-C", "mark_iv": 50.0, "underlying_price": 100000},
                {"instrument_name": "BTC-10JAN26-106000-C", "mark_iv": 58.0, "underlying_price": 100000},
                {"instrument_name": "BTC-10JAN26-94000-P", "mark_iv": 52.0, "underlying_price": 100000},
                {"instrument_name": "BTC-10JAN26-90000-P", "mark_iv": 54.0, "underlying_price": 100000},
                {"instrument_name": "BTC-24JAN26-100000-C", "mark_iv": 55.0, "underlying_price": 100000},
                {"instrument_name": "BTC-24JAN26-106000-C", "mark_iv": 60.0, "underlying_price": 100000},
                {"instrument_name": "BTC-24JAN26-94000-P", "mark_iv": 57.0, "underlying_price": 100000},
                {"instrument_name": "BTC-24JAN26-90000-P", "mark_iv": 59.0, "underlying_price": 100000},
            ]
        }
    )
    atm_iv, skew, slope = compute_deribit_iv_metrics(
        iv_book, Decimal("100000"), datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
    )
    assert atm_iv == pytest.approx(50.0)
    assert skew == pytest.approx(6.0)
    assert slope == pytest.approx(5.0)
    await http_client.aclose()


def test_deribit_option_book_locale_independent_expiry_parsing() -> None:
    payload = json.dumps(
        {
            "result": [
                {"instrument_name": "BTC-3JAN26-90000-C", "mark_iv": 55.2, "underlying_price": 91000},
                {"instrument_name": "ETH-25sep26-3000-P", "mark_iv": 62.0, "underlying_price": 3100},
                {"instrument_name": "BTC-31FEB26-90000-C", "mark_iv": 50.0, "underlying_price": 91000},
                {"instrument_name": "BTC-3FOO26-90000-C", "mark_iv": 50.0, "underlying_price": 91000},
            ]
        }
    )
    prev_locale = locale.setlocale(locale.LC_TIME)
    try:
        for candidate in ("zh_CN.UTF-8", "fr_FR.UTF-8", "de_DE.UTF-8"):
            try:
                locale.setlocale(locale.LC_TIME, candidate)
                break
            except locale.Error:
                continue
        book = DeribitOptionBook.parse(payload)
        assert list(book.by_expiry.keys()) == [date(2026, 1, 3), date(2026, 9, 25)]
        assert len(book.by_expiry[date(2026, 1, 3)]) == 1
        assert book.by_expiry[date(2026, 1, 3)][0].mark_iv == pytest.approx(55.2)
    finally:
        locale.setlocale(locale.LC_TIME, prev_locale)


async def test_hyperliquid_dual_buckets_429_freeze_and_streaming_leaderboard() -> None:
    clock = [0]  # Intentionally start at 0 to verify first-refill handling
    slept: list[float] = []
    should_429 = [False]

    async def fake_sleep(sec: float) -> None:
        slept.append(sec)
        clock[0] += int(sec * 1000)

    async def fake_post(body: str) -> str:
        if should_429[0]:
            raise RateLimitedException()
        req = json.loads(body)
        if req["type"] == "userRole":
            return json.dumps({"role": "user"})
        if req["type"] == "subAccounts":
            return "null"
        if req["type"] == "metaAndAssetCtxs":
            return json.dumps([{"universe": [{"name": "BTC"}]}, [{"markPx": "90000", "openInterest": "100"}]])
        return json.dumps({"marginSummary": {"accountValue": "1500000"}, "assetPositions": []})

    async def fake_lb_stream(_url: str) -> AsyncIterator[str]:
        payload = (
            '{"leaderboardRows":['
            '{"ethAddress":"0xaaa","accountValue":"500000","windowPerformances":[["day",{"pnl":"1"}]]},'
            '{"ethAddress":"0xbad","accountValue":"not-a-number"},'
            '{"ethAddress":"0xsmall","accountValue":"100000"},'
            '{"ethAddress":"0xbbb","accountValue":"300000"}'
            "]}"
        )
        # Split into tiny chunks to test streaming across boundaries
        for i in range(0, len(payload), 17):
            yield payload[i : i + 17]

    client = HyperliquidClient(
        pool_weight_per_minute=120,
        poll_weight_per_minute=40,
        max_in_flight=8,
        now_ms=lambda: clock[0],
        sleeper=fake_sleep,
        post_fn=fake_post,
        leaderboard_stream_fn=fake_lb_stream,
    )

    # 1. Dual bucket independence: drain POOL (2 x 60 = 120), POLL still has full 40
    assert await client.user_role("0x1", HyperliquidBucket.POOL) == "user"
    assert await client.user_role("0x2", HyperliquidBucket.POOL) == "user"
    assert await client.available_weight(HyperliquidBucket.POOL) == pytest.approx(0.0)
    assert await client.available_weight(HyperliquidBucket.POLL) == pytest.approx(40.0)

    # Next POOL user_role (weight 60) must sleep 30s (60 / 120 * 60s = 30s)
    assert await client.user_role("0x3", HyperliquidBucket.POOL) == "user"
    assert slept[-1] == pytest.approx(30.0)

    # 2. HTTP 429 triggers shared 60s freeze on BOTH buckets
    should_429[0] = True
    t_before_429 = clock[0]
    with pytest.raises(RateLimitedException):
        await client.clearinghouse_state("0x1", HyperliquidBucket.POLL)
    assert client.frozen_until == t_before_429 + 60_000

    # Even POOL (which has tokens) must wait 60s during shared freeze
    should_429[0] = False
    slept.clear()
    assert await client.sub_accounts("0x1", HyperliquidBucket.POOL) == []
    assert slept == [pytest.approx(60.0)]

    # 3. Streaming S3 leaderboard parses chunks, filters >= 300k, skips malformed row
    addrs = await client.leaderboard(Decimal("300000"))
    assert addrs == ["0xaaa", "0xbbb"]

    # 4. metaAndAssetCtxs
    ctxs = await client.meta_and_asset_ctxs(HyperliquidBucket.POLL)
    assert len(ctxs) == 1 and ctxs[0].coin == "BTC" and ctxs[0].mark_px == Decimal("90000")
    await client.close()
