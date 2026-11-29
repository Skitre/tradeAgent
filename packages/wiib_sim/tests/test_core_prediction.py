"""Core tests for PredictionService, PredictionFee, partial sell split, tie->UP, void refund, and stream consumer."""

from __future__ import annotations

import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from wiib_common.enums import ErrorCode, LedgerBizType
from wiib_common.exceptions import BizException, register_exception_handlers
from wiib_common.market.symbols import PredictionFee
from wiib_common.redis_client import CacheService, MarketBroadcaster, PredictionQuote, RedisClient, RedisLockUtil
from wiib_common.schemas import PredictionBuyRequest
from wiib_sim.ledger import AtomicLedgerRepo
from wiib_sim.prediction import PredictionRoundConsumer, PredictionService, create_prediction_router

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_core_harness import (  # noqa: E402
    FakeDatabase,
    assert_ledger_sum_invariant,
    redis_client_fixture,  # noqa: F401
    redis_server_url_fixture,  # noqa: F401
)


def _seed_game_user(db: FakeDatabase, user_id: int, username: str, game_balance: Decimal) -> None:
    db.seed_user(user_id=user_id, username=username, balance=Decimal("10000.00"), game_balance=game_balance)
    if game_balance != 0:
        db.tables["user_ledger"].append(
            {
                "id": db.next_id("user_ledger"),
                "user_id": user_id,
                "wallet": "GAME",
                "biz_type": "INITIAL_GRANT",
                "delta": game_balance,
                "balance_after": game_balance,
                "fee": None,
                "ref_type": None,
                "ref_id": None,
                "symbol": None,
                "remark": "seed-game",
                "created_at": datetime.now(),
            }
        )


@pytest.mark.asyncio
async def test_prediction_fee_buy_partial_sell_split_and_tie_up_settlement(redis_client: RedisClient) -> None:
    # Fee formula verification: 0.07 * p * (1 - p) -> peaks at 0.0175/share at p = 0.50
    assert PredictionFee.per_share(Decimal("0.50")) == Decimal("0.0175")
    assert PredictionFee.commission(Decimal("100"), Decimal("0.50")) == Decimal("1.7500")

    db = FakeDatabase()
    _seed_game_user(db, 1, "alice", Decimal("1000.00"))
    _seed_game_user(db, 2, "bob", Decimal("1000.00"))

    clock_sec = [1_700_000_100]  # window_start = 1_700_000_100 (multiple of 300)
    ws = 1_700_000_100
    assert ws % 300 == 0

    repo = AtomicLedgerRepo(db)  # type: ignore[arg-type]
    cache = CacheService(redis_client)
    lock = RedisLockUtil(redis_client)
    broadcaster = MarketBroadcaster(redis_client)
    svc = PredictionService(
        db=db,  # type: ignore[arg-type]
        ledger_repo=repo,
        cache_service=cache,
        redis_lock=lock,
        broadcaster=broadcaster,
        now_ms=lambda: clock_sec[0] * 1000,
    )

    # Create round + publish Polymarket quote
    await cache.put_polymarket_open_price(ws, Decimal("95000.00"))
    await cache.put_prediction_quote(
        PredictionQuote(
            window_start=ws,
            up_bid=Decimal("0.60"),
            up_ask=Decimal("0.50"),
            down_bid=Decimal("0.40"),
            down_ask=Decimal("0.50"),
        )
    )
    rnd = await svc.create_new_round()
    assert rnd is not None and rnd.status == "OPEN" and rnd.start_price == Decimal("95000.00")

    # Amount outside [1, 10000] rejected (1904)
    with pytest.raises(BizException) as exc:
        await svc.buy(1, PredictionBuyRequest(side="UP", amount=Decimal("0.50")))
    assert exc.value.code == ErrorCode.PREDICTION_AMOUNT_INVALID.code

    # User 1 buys $100 UP @ 0.50 -> 200 contracts, cost=100, buy_fee=3.50, total_deduct=103.50
    bet1 = await svc.buy(1, PredictionBuyRequest(side="UP", amount=Decimal("100")))
    assert bet1.contracts == Decimal("200.0000")
    assert bet1.cost == Decimal("100.0000")
    assert db.tables["user"][0]["game_balance"] == Decimal("896.5000")
    assert db.tables["user"][0]["balance"] == Decimal("10000.00")  # isolated from main balance!

    # Partial sell 50 of 200 contracts @ bid=0.60 -> revenue=30.00, sell_fee=round4(50*0.07*0.6*0.4)=0.8400, net=29.1600
    sold_child = await svc.sell(1, bet1.id, Decimal("50"))
    assert sold_child.status == "SOLD"
    assert sold_child.contracts == Decimal("50.0000")
    assert sold_child.cost == Decimal("25.0000")
    assert sold_child.payout == Decimal("29.1600")
    # Remaining ACTIVE bet has 150 contracts, cost=75, buy_fee=2.6250
    orig_bet = next(b for b in db.tables["prediction_bet"] if b["id"] == bet1.id)
    assert orig_bet["status"] == "ACTIVE"
    assert orig_bet["contracts"] == Decimal("150.0000")
    assert orig_bet["cost"] == Decimal("75.0000")
    assert orig_bet["buy_fee"] == Decimal("2.6250")

    # User 2 buys $50 DOWN @ 0.50 -> 100 contracts, cost=50, fee=1.75
    bet2 = await svc.buy(2, PredictionBuyRequest(side="DOWN", amount=Decimal("50")))
    assert bet2.contracts == Decimal("100.0000")

    # Lock & settle via exact tie (end_price == start_price == 95000.00) -> MUST resolve UP!
    await svc.lock_round(ws)
    await cache.put_polymarket_close_price(ws, Decimal("95000.00"))
    settled = await svc.settle_round(ws)
    assert settled is not None and settled.status == "SETTLED" and settled.outcome == "UP"

    # User 1's remaining 150 UP contracts win $150.00; User 2's DOWN bet loses ($0)
    assert db.tables["user"][0]["game_balance"] == Decimal("896.5000") + Decimal("29.1600") + Decimal("150.0000")
    assert db.tables["user"][1]["game_balance"] == Decimal("1000.00") - Decimal("51.7500")
    assert_ledger_sum_invariant(db, 1)
    assert_ledger_sum_invariant(db, 2)

    # Check PnL & live activity username
    pnl1 = await svc.get_user_pnl(1)
    assert pnl1.won_bets == 1 and pnl1.active_bets == 0
    live = await svc.get_live_activity()
    assert any(item.username == "alice" for item in live)


@pytest.mark.asyncio
async def test_prediction_void_refund_excludes_buy_fee_and_stream_consumer(redis_client: RedisClient) -> None:
    db = FakeDatabase()
    _seed_game_user(db, 1, "voiduser", Decimal("500.00"))

    ws = 1_700_000_400
    clock_sec = [ws + 10]
    repo = AtomicLedgerRepo(db)  # type: ignore[arg-type]
    cache = CacheService(redis_client)
    lock = RedisLockUtil(redis_client)
    broadcaster = MarketBroadcaster(redis_client)
    svc = PredictionService(
        db=db,  # type: ignore[arg-type]
        ledger_repo=repo,
        cache_service=cache,
        redis_lock=lock,
        broadcaster=broadcaster,
        now_ms=lambda: clock_sec[0] * 1000,
    )
    consumer = PredictionRoundConsumer(redis_client, svc)
    await redis_client.xgroup_create(consumer.STREAM, consumer.GROUP, id="0", mkstream=True)

    # Drive create via stream:prediction:round
    await redis_client.xadd(consumer.STREAM, {"type": "create", "windowStart": str(ws)})
    assert await consumer.poll_once() == 1
    assert db.tables["prediction_round"][0]["status"] == "OPEN"

    await cache.put_prediction_quote(
        PredictionQuote(window_start=ws, up_bid=Decimal("0.49"), up_ask=Decimal("0.50"), down_bid=Decimal("0.49"), down_ask=Decimal("0.50"))
    )
    await svc.buy(1, PredictionBuyRequest(side="UP", amount=Decimal("100")))
    # Deducted cost (100) + buy_fee (3.50) = 103.50 -> remaining 396.50
    assert db.tables["user"][0]["game_balance"] == Decimal("396.5000")

    # Lock via stream
    await redis_client.xadd(consumer.STREAM, {"type": "lock", "windowStart": str(ws)})
    assert await consumer.poll_once() == 1

    # Attempt settle at +1000s with active bet & missing price -> deferred (< 3600s)
    clock_sec[0] = ws + 1000
    assert await svc.settle_round(ws) is None
    assert db.tables["prediction_round"][0]["status"] == "LOCKED"

    # Attempt settle at +3601s -> VOID, refunds cost (100.00) ONLY, NOT buy_fee (3.50)!
    clock_sec[0] = ws + 3601
    voided = await svc.settle_round(ws)
    assert voided is not None and voided.outcome == "VOID" and voided.status == "SETTLED"
    assert db.tables["user"][0]["game_balance"] == Decimal("496.5000")
    refund_rows = [r for r in db.tables["user_ledger"] if r["biz_type"] == LedgerBizType.PREDICTION_REFUND.value]
    assert len(refund_rows) == 1 and refund_rows[0]["delta"] == Decimal("100.0000")
    assert_ledger_sum_invariant(db, 1)

    # Empty round voids after 600s (2 windows)
    ws2 = ws + 300
    await svc.create_new_round(ws2)
    await svc.lock_round(ws2)
    clock_sec[0] = ws2 + 500
    assert await svc.settle_round(ws2) is None
    clock_sec[0] = ws2 + 601
    voided2 = await svc.settle_round(ws2)
    assert voided2 is not None and voided2.outcome == "VOID"


@pytest.mark.asyncio
async def test_prediction_routes_single_user_mode(redis_client: RedisClient) -> None:
    db = FakeDatabase()
    _seed_game_user(db, 1, "puser", Decimal("200.00"))

    repo = AtomicLedgerRepo(db)  # type: ignore[arg-type]
    svc = PredictionService(
        db=db,  # type: ignore[arg-type]
        ledger_repo=repo,
        cache_service=CacheService(redis_client),
        redis_lock=RedisLockUtil(redis_client),
        broadcaster=MarketBroadcaster(redis_client),
    )
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(create_prediction_router(svc))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/prediction/current")
        assert resp.status_code == 200 and resp.json()["code"] == 0
        assert resp.json()["data"]["status"] == "OPEN"
