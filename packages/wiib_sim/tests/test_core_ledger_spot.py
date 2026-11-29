"""Core tests for AtomicLedgerRepo, BookFillPricer, TradeFilterRegistry, Margin, Bankruptcy, Spot/bStock, and Klines."""

from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from wiib_common.config import Settings
from wiib_common.enums import ErrorCode, LedgerBizType, LedgerWallet
from wiib_common.exceptions import BizException, register_exception_handlers
from wiib_common.market.binance_rest import BinanceRestClient
from wiib_common.market.depth_cache import DepthStreamCache
from wiib_common.redis_client import CacheService, RedisClient, RedisLockUtil
from wiib_common.schemas import CryptoOrderRequest
from wiib_sim.admin.registry import build_core_services, get_core_routers
from wiib_sim.ledger import AtomicLedgerRepo, BankruptcyService, LedgerMeta, MarginAccountService, TradingConfig
from wiib_sim.social import AssetValuationService
from wiib_sim.spot import (
    BookFillPricer,
    BStockService,
    CryptoOrderService,
    CryptoPositionService,
    LimitOrderIndex,
    PriceTick,
    TradeFilterRegistry,
)

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_core_harness import (  # noqa: E402
    FakeDatabase,
    assert_ledger_sum_invariant,
    redis_client_fixture,  # noqa: F401
    redis_server_url_fixture,  # noqa: F401
)

# ==================== 1. AtomicLedgerRepo & Sum Invariant ====================


@pytest.mark.asyncio
async def test_ledger_all_11_user_and_2_position_mutations_preserve_sum_invariant() -> None:
    db = FakeDatabase()
    repo = AtomicLedgerRepo(db)  # type: ignore[arg-type]
    db.seed_user(user_id=10, username="ledger_user", balance=Decimal("10000.00"))

    # 1-3. deduct / add / settle (can go negative)
    assert await repo.atomic_deduct_balance(None, 10, Decimal("250.00"), LedgerMeta(LedgerBizType.SPOT_BUY, symbol="BTCUSDT")) == Decimal("9750.00")
    assert await repo.atomic_add_balance(None, 10, Decimal("50.00"), LedgerMeta(LedgerBizType.SPOT_SETTLE, symbol="BTCUSDT")) == Decimal("9800.00")
    # Failed deduct returns None & writes no row
    assert await repo.atomic_deduct_balance(None, 10, Decimal("99999.00"), LedgerMeta(LedgerBizType.SPOT_BUY)) is None

    # 4-6. freeze / unfreeze / consume frozen
    bf = await repo.atomic_freeze_balance(None, 10, Decimal("1000.00"), LedgerMeta(LedgerBizType.SPOT_LIMIT_FREEZE))
    assert bf is not None and bf.balance == Decimal("8800.00") and bf.frozen_balance == Decimal("1000.00")
    bf2 = await repo.atomic_unfreeze_balance(None, 10, Decimal("400.00"), LedgerMeta(LedgerBizType.SPOT_LIMIT_UNFREEZE))
    assert bf2 is not None and bf2.balance == Decimal("9200.00") and bf2.frozen_balance == Decimal("600.00")
    assert await repo.atomic_consume_frozen(None, 10, Decimal("600.00"), LedgerMeta(LedgerBizType.SPOT_LIMIT_DEDUCT)) == Decimal("0.00")

    # 7-8. transfer to game & transfer back + game add/deduct
    bg = await repo.atomic_transfer_to_game(None, 10, Decimal("200.00"), Decimal("198.00"), LedgerMeta(LedgerBizType.WALLET_TRANSFER_OUT, fee=Decimal("2.00")))
    assert bg is not None and bg.balance == Decimal("9000.00") and bg.game_balance == Decimal("198.00")
    assert await repo.atomic_deduct_game_balance(None, 10, Decimal("50.00"), LedgerMeta(LedgerBizType.PREDICTION_BUY)) == Decimal("148.00")
    assert await repo.atomic_add_game_balance(None, 10, Decimal("80.00"), LedgerMeta(LedgerBizType.PREDICTION_SETTLE)) == Decimal("228.00")
    bg2 = await repo.atomic_transfer_to_balance(None, 10, Decimal("100.00"), Decimal("99.00"), LedgerMeta(LedgerBizType.WALLET_TRANSFER_IN, fee=Decimal("1.00")))
    assert bg2 is not None and bg2.balance == Decimal("9099.00") and bg2.game_balance == Decimal("128.00")

    # 9-11. margin loan, interest accrue, repay margin (partial -> filters zero-delta rows cleanly)
    assert await repo.atomic_add_margin_loan(None, 10, Decimal("5000.00"), LedgerMeta(LedgerBizType.MARGIN_LOAN)) == Decimal("5000.00")
    assert await repo.atomic_accrue_margin_interest(None, 10, Decimal("12.50"), date(2026, 5, 1), LedgerMeta(LedgerBizType.MARGIN_INTEREST_ACCRUE)) == Decimal("12.50")
    ci = await repo.atomic_repay_margin(None, 10, Decimal("12.50"), Decimal("1000.00"), Decimal("0.00"), LedgerMeta(LedgerBizType.SPOT_SETTLE))
    assert ci is not None and ci.margin_interest_accrued == Decimal("0.00") and ci.margin_loan_principal == Decimal("4000.00")
    # Verify credited=0 produced NO 0-delta BALANCE row
    assert all(r["delta"] != 0 for r in db.tables["user_ledger"])

    # Cross settlement allowing negative balance
    neg = await repo.atomic_settle_balance(None, 10, Decimal("-9200.00"), LedgerMeta(LedgerBizType.CROSS_LIQUIDATION))
    assert neg == Decimal("-101.00")
    assert_ledger_sum_invariant(db, 10)

    # FuturesPosition funding fee mutations (POSITION_MARGIN excluded from user sum check)
    db.tables["futures_position"].append(
        {
            "id": 77,
            "user_id": 10,
            "symbol": "BTCUSDT",
            "side": "LONG",
            "margin_mode": "ISOLATED",
            "leverage": 10,
            "quantity": Decimal("1"),
            "entry_price": Decimal("50000"),
            "margin": Decimal("100.00"),
            "funding_fee_total": Decimal("0.00"),
            "status": "OPEN",
            "created_at": datetime.now(),
            "updated_at": datetime.now(),
        }
    )
    after_m = await repo.atomic_deduct_funding_fee_from_margin(None, 10, 77, Decimal("30.00"))
    assert after_m == Decimal("70.00")
    zero_after = await repo.atomic_zero_margin_for_funding(None, 10, 77, Decimal("70.00"))
    assert zero_after == Decimal("0.00")
    pos_rows = [r for r in db.tables["user_ledger"] if r["wallet"] == LedgerWallet.POSITION_MARGIN.value]
    assert len(pos_rows) == 2
    assert pos_rows[0]["delta"] == Decimal("-30.00") and pos_rows[0]["balance_after"] == Decimal("70.00")
    assert pos_rows[1]["delta"] == Decimal("-70.00") and pos_rows[1]["balance_after"] == Decimal("0.00")
    assert_ledger_sum_invariant(db, 10)


# ==================== 2. BookFillPricer & TradeFilterRegistry ====================


@pytest.mark.asyncio
async def test_book_fill_pricer_vwap_overflow_and_stale_book_clamp(redis_client: RedisClient) -> None:
    now = 1_700_000_000_000
    depth_cache = DepthStreamCache(redis_client)
    pricer = BookFillPricer(depth_cache, redis_client, now_ms=lambda: now)

    # Spot depth with 2 ask levels (overflow beyond level 2 fills at level 2 price)
    spot_book = json.dumps(
        {
            "asks": [["100.00", "2.0"], ["102.00", "3.0"]],
            "bids": [["99.00", "1.0"], ["97.00", "2.0"]],
        }
    )
    await depth_cache.on_spot_depth_update("BTCUSDT", spot_book, now - 200)

    # Buy 4.0 -> 2@100 + 2@102 = 404 / 4 = 101.00000000
    px = await pricer.spot("BTCUSDT", True, Decimal("4"), Decimal("99.5"))
    assert px == Decimal("101.00000000")

    # Buy 10.0 -> overflows 20 levels: 2@100 + 3@102 + 5@102 = 1016 / 10 = 101.60000000
    px_over = await pricer.spot("BTCUSDT", True, Decimal("10"), Decimal("99.5"))
    assert px_over == Decimal("101.60000000")

    # Newer spot trade in stream triggers stale-book clamp (worse-for-taker: max for buy, min for sell)
    await redis_client.xadd(
        "market:spot-trade:BTCUSDT",
        {"ts": str(now - 50), "p": "105.50", "q": "0.1", "bm": "0", "rt": str(now - 50)},
    )
    clamped_buy = await pricer.spot("BTCUSDT", True, Decimal("4"), Decimal("99.5"))
    assert clamped_buy == Decimal("105.50")

    # Limit marketability: limit 103 cannot be reached because clamped price is 105.50 > 103
    assert await pricer.spot_within_limit("BTCUSDT", True, Decimal("4"), Decimal("103"), Decimal("99.5")) is None
    # Limit 106 IS immediately marketable at 105.50
    assert await pricer.spot_within_limit("BTCUSDT", True, Decimal("4"), Decimal("106"), Decimal("99.5")) == Decimal("105.50")

    # Futures stale-book clamp compares book["E"] < latest.ts
    fut_book = json.dumps({"E": now - 500, "asks": [["100", "5"]], "bids": [["99", "5"]]})
    await depth_cache.on_depth_update("ETHUSDT", fut_book, now - 100)
    await redis_client.xadd(
        "market:orderflow:ETHUSDT",
        {"ts": str(now - 200), "p": "96.25", "q": "1", "bm": "1", "rt": str(now - 200)},
    )
    clamped_sell = await pricer.futures("ETHUSDT", False, Decimal("2"), Decimal("99"))
    assert clamped_sell == Decimal("96.25")

    # Stale snapshot (> 1000ms) falls back directly to fallback
    await depth_cache.on_depth_update("SOLUSDT", fut_book, now - 1500)
    assert await pricer.futures("SOLUSDT", True, Decimal("1"), Decimal("150.12")) == Decimal("150.12")
    # Triggered order with stale price_at (> 1000ms) returns trigger price immediately
    assert await pricer.futures("ETHUSDT", False, Decimal("2"), Decimal("98.00"), price_at=now - 1200) == Decimal("98.00")


@pytest.mark.asyncio
async def test_trade_filter_registry_validation_and_binance_refresh() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if "/fapi/v1/exchangeInfo" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "symbols": [
                        {
                            "symbol": "BTCUSDT",
                            "liquidationFee": "0.013000",
                            "filters": [
                                {"filterType": "LOT_SIZE", "stepSize": "0.002", "minQty": "0.002"},
                                {"filterType": "MIN_NOTIONAL", "notional": "100"},
                            ],
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "symbols": [
                    {
                        "symbol": "BTCUSDT",
                        "filters": [
                            {"filterType": "LOT_SIZE", "stepSize": "0.0001", "minQty": "0.0001"},
                            {"filterType": "NOTIONAL", "minNotional": "10"},
                        ],
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    rest = BinanceRestClient(http_client=client)
    reg = TradeFilterRegistry(rest)

    # Defaults before refresh
    assert reg.liquidation_fee("BTCUSDT", Decimal("1000")) == Decimal("12.50")
    reg.validate_spot_buy("BTCUSDT", Decimal("0.001"), Decimal("50000"))
    with pytest.raises(BizException) as exc:
        reg.validate_spot_buy("BTCUSDT", Decimal("0.000001"), Decimal("50000"))
    assert exc.value.code == ErrorCode.TRADE_STEP_INVALID.code

    with pytest.raises(BizException) as exc2:
        reg.validate_spot_buy("BTCUSDT", Decimal("0.0001"), Decimal("10"))
    assert exc2.value.code == ErrorCode.TRADE_MIN_NOTIONAL.code

    # Reduce-only sell exempts minNotional; full sell also exempts stepSize (dust close)
    reg.validate_spot_sell("BTCUSDT", Decimal("0.000003"), Decimal("0.000003"))
    with pytest.raises(BizException) as exc3:
        reg.validate_spot_sell("BTCUSDT", Decimal("0.000003"), Decimal("0.001"))
    assert exc3.value.code == ErrorCode.TRADE_STEP_INVALID.code

    # Refresh overrides BTCUSDT cleanly
    await reg.refresh_from_binance()
    assert reg.liquidation_fee("BTCUSDT", Decimal("1000")) == Decimal("13.00")
    assert reg.get_futures_filter("BTCUSDT").step_size == Decimal("0.002")  # type: ignore[union-attr]
    assert reg.get_spot_filter("BTCUSDT").min_notional == Decimal("10")  # type: ignore[union-attr]
    await client.aclose()


# ==================== 3. Spot Margin, Interest, Repay, Bankruptcy & Strict-Crossing Limit ====================


@pytest.mark.asyncio
async def test_spot_margin_borrow_interest_repay_and_bankruptcy_lifecycle(redis_client: RedisClient) -> None:
    db = FakeDatabase()
    db.seed_user(user_id=1, username="trader", balance=Decimal("1000.00"), game_balance=Decimal("500.00"), with_initial_ledger=False)
    # Seed initial ledger for both BALANCE and GAME so invariant starts exact
    repo = AtomicLedgerRepo(db)  # type: ignore[arg-type]
    await repo.record_initial_grant(None, 1, Decimal("1000.00"))
    db.tables["user_ledger"].append(
        {
            "id": db.next_id("user_ledger"),
            "user_id": 1,
            "wallet": "GAME",
            "biz_type": "INITIAL_GRANT",
            "delta": Decimal("500.00"),
            "balance_after": Decimal("500.00"),
            "fee": None,
            "ref_type": None,
            "ref_id": None,
            "symbol": None,
            "remark": "seed",
            "created_at": datetime.now(),
        }
    )
    bankrupt_day = date.today()
    recover_day = bankrupt_day + timedelta(days=1)

    # Also seed an AI trader sub-account that goes bankrupt -> must be skipped at 09:00 recovery!
    db.seed_user(
        user_id=2,
        username="ai_trader_t1_r1",
        linux_do_id="internal:ai_trader_t1_r1",
        balance=Decimal("0.00"),
        is_bankrupt=True,
        bankrupt_reset_date=recover_day,
        with_initial_ledger=False,
    )

    cfg = TradingConfig()
    cache = CacheService(redis_client)
    depth_cache = DepthStreamCache(redis_client)
    lock = RedisLockUtil(redis_client)
    now_ms = int(time.time() * 1000)
    await cache.set_crypto_price("BTCUSDT", Decimal("10000.00"))
    await depth_cache.on_spot_depth_update("BTCUSDT", json.dumps({"asks": [["10000", "10"]], "bids": [["10000", "10"]]}), now_ms)

    margin_svc = MarginAccountService(db, repo, cfg)  # type: ignore[arg-type]
    pos_svc = CryptoPositionService(db, cache)  # type: ignore[arg-type]
    bstock_svc = BStockService(db, cache)  # type: ignore[arg-type]
    pricer = BookFillPricer(depth_cache, redis_client, now_ms=lambda: now_ms)
    filters = TradeFilterRegistry()
    limit_idx = LimitOrderIndex(cache)
    order_svc = CryptoOrderService(
        db=db,  # type: ignore[arg-type]
        ledger_repo=repo,
        position_service=pos_svc,
        margin_service=margin_svc,
        trading_config=cfg,
        trade_filters=filters,
        book_pricer=pricer,
        limit_index=limit_idx,
        bstock_service=bstock_svc,
        cache_service=cache,
        depth_cache=depth_cache,
        redis_lock=lock,
        now_ms=lambda: now_ms,
    )
    valuation = AssetValuationService(db, cache)  # type: ignore[arg-type]
    bankruptcy = BankruptcyService(db, repo, cfg, pos_svc, valuation, limit_idx)  # type: ignore[arg-type]

    # Limit buy with leverage > 1 rejected (1205)
    with pytest.raises(BizException) as exc:
        await order_svc.buy(1, CryptoOrderRequest(symbol="BTCUSDT", quantity=Decimal("0.1"), order_type="LIMIT", limit_price=Decimal("9000"), leverage_multiple=5))
    assert exc.value.code == ErrorCode.LEVERAGE_ONLY_FOR_MARKET_BUY.code

    # Market buy 0.5 BTC @ 10000 with 10x leverage -> amount=5000, margin=500, borrowed=4500, fee=5, cash_need=505
    buy_resp = await order_svc.buy(
        1,
        CryptoOrderRequest(symbol="BTCUSDT", quantity=Decimal("0.5"), order_type="MARKET", leverage_multiple=10),
    )
    assert buy_resp.status == "FILLED"
    u1 = db.tables["user"][0]
    assert u1["balance"] == Decimal("495.00")
    assert u1["margin_loan_principal"] == Decimal("4500.00")
    assert_ledger_sum_invariant(db, 1)

    # Accrue 4 days of 0.05%/day interest -> 4500 * 0.0005 * 4 = 9.00
    today = date.today() + timedelta(days=3)  # anchor was today - 1 => 4 days total
    assert await margin_svc.accrue_daily_interest(today) == 1
    assert u1["margin_interest_accrued"] == Decimal("9.00")
    assert_ledger_sum_invariant(db, 1)

    # Partial sell 0.1 BTC @ 10000 -> amount=1000, fee=1.00, net=999.00
    # Strict repayment priority: 9.00 interest -> 990.00 principal -> 0.00 balance
    await order_svc.sell(1, CryptoOrderRequest(symbol="BTCUSDT", quantity=Decimal("0.1"), order_type="MARKET"))
    assert u1["margin_interest_accrued"] == Decimal("0.00")
    assert u1["margin_loan_principal"] == Decimal("3510.00")
    assert u1["balance"] == Decimal("495.00")
    assert_ledger_sum_invariant(db, 1)

    # Crash BTC price to 7000 -> remaining 0.4 BTC MV = 2800; cashNet = 495 - 3510 = -3015;
    # total trading side = -3015 + 2800 = -215 <= 0 (even though game_balance = 500 > 215!)
    await cache.set_crypto_price("BTCUSDT", Decimal("7000.00"))
    assert await bankruptcy.check_and_liquidate_all(today=bankrupt_day) == 1
    assert u1["is_bankrupt"] is True
    assert u1["balance"] == Decimal("0")
    assert u1["game_balance"] == Decimal("0")  # excluded from rescue, YET zeroed out!
    assert u1["margin_loan_principal"] == Decimal("0")
    assert u1["bankrupt_reset_date"] == recover_day
    assert_ledger_sum_invariant(db, 1)

    # Next-day 09:00 recovery restores user 1 to 10000 and skips AI trader user 2
    recovered = await bankruptcy.reset_bankrupt_users(today=recover_day)
    assert recovered == 1
    assert u1["is_bankrupt"] is False
    assert u1["balance"] == Decimal("10000.00")
    assert db.tables["user"][1]["is_bankrupt"] is True  # ai_trader skipped!
    assert_ledger_sum_invariant(db, 1)


@pytest.mark.asyncio
async def test_spot_strict_crossing_limit_matching_and_bstock_settle(redis_client: RedisClient) -> None:
    db = FakeDatabase()
    db.seed_user(user_id=1, username="maker", balance=Decimal("10000.00"))
    db.seed_bstock(symbol="NVDABUSDT", ticker="NVDA", name="英伟达")
    repo = AtomicLedgerRepo(db)  # type: ignore[arg-type]
    cfg = TradingConfig()
    cache = CacheService(redis_client)
    depth_cache = DepthStreamCache(redis_client)
    lock = RedisLockUtil(redis_client)
    now_ms = int(time.time() * 1000)

    await cache.set_crypto_price("NVDABUSDT", Decimal("120.00"))
    await depth_cache.on_spot_depth_update("NVDABUSDT", json.dumps({"asks": [["120.50", "100"]], "bids": [["119.50", "100"]]}), now_ms)

    margin_svc = MarginAccountService(db, repo, cfg)  # type: ignore[arg-type]
    pos_svc = CryptoPositionService(db, cache)  # type: ignore[arg-type]
    bstock_svc = BStockService(db, cache)  # type: ignore[arg-type]
    pricer = BookFillPricer(depth_cache, redis_client, now_ms=lambda: now_ms)
    filters = TradeFilterRegistry()
    limit_idx = LimitOrderIndex(cache)
    order_svc = CryptoOrderService(
        db=db,  # type: ignore[arg-type]
        ledger_repo=repo,
        position_service=pos_svc,
        margin_service=margin_svc,
        trading_config=cfg,
        trade_filters=filters,
        book_pricer=pricer,
        limit_index=limit_idx,
        bstock_service=bstock_svc,
        cache_service=cache,
        depth_cache=depth_cache,
        redis_lock=lock,
        now_ms=lambda: now_ms,
    )

    # Place resting limit buy at 110.00 for 10 NVDABUSDT -> freezes 1100 + 1.10 = 1101.10
    order = await order_svc.buy(
        1,
        CryptoOrderRequest(symbol="NVDABUSDT", quantity=Decimal("10"), order_type="LIMIT", limit_price=Decimal("110.00")),
    )
    assert order.status == "PENDING"
    assert db.tables["user"][0]["frozen_balance"] == Decimal("1101.10")

    order_created_ms = PriceTick.to_epoch_ms(db.tables["crypto_order"][0]["created_at"])

    # Exact equality (110.00) must NOT trigger!
    hits_eq = await order_svc.limit_hits("NVDABUSDT", [PriceTick.of_price(Decimal("110.00"), order_created_ms + 500)])
    assert hits_eq == []

    # Tick BEFORE order creation must NOT trigger!
    hits_old = await order_svc.limit_hits("NVDABUSDT", [PriceTick.of_price(Decimal("108.00"), order_created_ms - 500)])
    assert hits_old == []

    # Strict crossing (< 110.00) AFTER creation triggers and fills at maker limitPrice 110.00!
    hits = await order_svc.limit_hits("NVDABUSDT", [PriceTick.of_price(Decimal("108.50"), order_created_ms + 1000)])
    assert len(hits) == 1
    await hits[0].action()
    assert db.tables["crypto_order"][0]["status"] == "FILLED"
    assert db.tables["crypto_order"][0]["filled_price"] == Decimal("110.00")
    assert db.tables["user"][0]["frozen_balance"] == Decimal("0.00")
    assert_ledger_sum_invariant(db, 1)

    # Market sell bStock -> emits BSTOCK_SETTLE (not SPOT_SETTLE)
    sell_resp = await order_svc.sell(1, CryptoOrderRequest(symbol="NVDABUSDT", quantity=Decimal("10"), order_type="MARKET"))
    assert sell_resp.status == "FILLED"
    settle_rows = [r for r in db.tables["user_ledger"] if r["biz_type"] == LedgerBizType.BSTOCK_SETTLE.value]
    assert len(settle_rows) == 1
    assert_ledger_sum_invariant(db, 1)


@pytest.mark.asyncio
async def test_kline_raw_array_caching_and_bstock_24h_cache(redis_client: RedisClient) -> None:
    db = FakeDatabase()
    db.seed_user(user_id=1, username="admin", balance=Decimal("10000.00"))
    db.seed_bstock(symbol="NVDABUSDT", ticker="NVDA", name="英伟达")
    calls = {"kline": 0, "ticker": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/v3/klines" in url:
            calls["kline"] += 1
            # 12-column Binance klines; service must slice to 10 cols!
            row = [1700000000000, "100", "105", "99", "104", "10", 1700000059999, "1040", 50, "5", "520", "0"]
            return httpx.Response(200, json=[row])
        if "/api/v3/ticker/24hr" in url:
            calls["ticker"] += 1
            return httpx.Response(
                200,
                json=[{"symbol": "NVDABUSDT", "lastPrice": "135.20", "priceChangePercent": "3.5", "highPrice": "138", "lowPrice": "130", "quoteVolume": "5000000"}],
            )
        return httpx.Response(404)

    http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    rest = BinanceRestClient(http_client=http)
    services = build_core_services(db=db, redis=redis_client, settings=Settings(), binance_rest=rest)  # type: ignore[arg-type]

    app = FastAPI()
    register_exception_handlers(app)
    for r in get_core_routers(services):
        app.include_router(r)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # GET /api/crypto/klines without endTime -> raw 10-column JSON array (NOT wrapped in Result!)
        r1 = await client.get("/api/crypto/klines?symbol=BTCUSDT&interval=1m&limit=10")
        assert r1.status_code == 200
        arr = r1.json()
        assert isinstance(arr, list) and len(arr[0]) == 10
        assert calls["kline"] == 1

        # Second call hits Redis kline:v2 cache
        r2 = await client.get("/api/crypto/klines?symbol=BTCUSDT&interval=1m&limit=10")
        assert r2.json() == arr and calls["kline"] == 1

        # Historical GET with endTime works directly in single-user mode (no login guard, no local rate limit)
        r3 = await client.get("/api/bstock/klines?symbol=NVDABUSDT&interval=5m&endTime=1700000000000")
        assert r3.status_code == 200 and isinstance(r3.json(), list) and len(r3.json()[0]) == 10
        assert calls["kline"] == 2

        # Upstream BinanceRestClient circuit breaker is still respected on cache miss
        rest._blocked_until = int(time.time() * 1000) + 60_000
        assert rest.blocked is True
        r4 = await client.get("/api/crypto/klines?symbol=ETHUSDT&interval=5m&limit=10")
        assert r4.status_code == 200 and r4.json() is None
        assert calls["kline"] == 2
        rest._blocked_until = 0

        # bStock list uses 15s cached 24h ticker
        b1 = await client.get("/api/bstock/list")
        b2 = await client.get("/api/bstock/NVDABUSDT")
        assert b1.json()["data"][0]["price"] == 135.2
        assert b2.json()["data"]["changePct"] == 3.5
        assert calls["ticker"] == 1

    await http.aclose()
