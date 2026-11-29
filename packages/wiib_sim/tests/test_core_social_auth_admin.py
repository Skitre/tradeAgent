"""Core tests for Wallet, Unlimited Reset, Trade Notifications, Position History, Snapshots, PublicTrades, Single-User Auth, and Admin Tasks."""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from wiib_common.auth import InternalApiMiddleware
from wiib_common.config import Settings
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException, register_exception_handlers
from wiib_common.i18n import RequestLangMiddleware
from wiib_common.redis_client import CacheService, RedisClient
from wiib_sim.admin import build_core_services, get_core_routers
from wiib_sim.ledger import AtomicLedgerRepo, TradingConfig
from wiib_sim.social import (
    AccountResetService,
    AssetSnapshotService,
    AssetValuationService,
    NotificationService,
    PositionHistoryService,
    PublicTradeService,
    WalletService,
)
from wiib_sim.spot import CryptoPositionService, LimitOrderIndex

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_core_harness import (  # noqa: E402
    FakeDatabase,
    assert_ledger_sum_invariant,
    redis_client_fixture,  # noqa: F401
    redis_server_url_fixture,  # noqa: F401
)

# ==================== 1. Dual-Wallet Transfer & Unlimited Local Reset ====================


@pytest.mark.asyncio
async def test_wallet_transfer_1pct_fee_cross_guard_and_unlimited_reset(redis_client: RedisClient) -> None:
    db = FakeDatabase()
    db.seed_user(user_id=1, username="admin", linux_do_id="local-admin", balance=Decimal("1000.00"), lang="en")
    db.seed_user(user_id=2, username="quant-FIBO", linux_do_id="internal:quant-FIBO", balance=Decimal("10000.00"))
    db.seed_user(user_id=3, username="ai_trader_t7_r1", linux_do_id="internal:ai_trader_t7_r1", balance=Decimal("5000.00"))

    repo = AtomicLedgerRepo(db)  # type: ignore[arg-type]
    blocked_flag = {"block": False}

    async def _guard(_conn: Any, _uid: int, _amt: Decimal) -> None:
        if blocked_flag["block"]:
            raise BizException(ErrorCode.FUTURES_CROSS_AVAILABLE_NOT_ENOUGH)

    wallet = WalletService(db, repo, assert_can_afford=_guard)  # type: ignore[arg-type]

    # Invalid scale (> 2 decimals) -> 1951
    with pytest.raises(BizException) as exc:
        await wallet.transfer(1, "TO_GAME", Decimal("10.005"))
    assert exc.value.code == ErrorCode.WALLET_TRANSFER_INVALID.code

    # Cross margin affordability guard blocks TO_GAME -> 1762
    blocked_flag["block"] = True
    with pytest.raises(BizException) as exc2:
        await wallet.transfer(1, "TO_GAME", Decimal("500.00"))
    assert exc2.value.code == ErrorCode.FUTURES_CROSS_AVAILABLE_NOT_ENOUGH.code
    blocked_flag["block"] = False

    # TO_GAME 500 -> 1% fee (5.00) destroyed, balance=500, game_balance=495
    res1 = await wallet.transfer(1, "TO_GAME", Decimal("500.00"))
    assert res1 == {"balance": Decimal("500.00"), "gameBalance": Decimal("495.00")}

    # TO_BALANCE 100 -> 1% fee (1.00) destroyed, balance=599, game_balance=395
    res2 = await wallet.transfer(1, "TO_BALANCE", Decimal("100.00"))
    assert res2 == {"balance": Decimal("599.00"), "gameBalance": Decimal("395.00")}
    assert_ledger_sum_invariant(db, 1)

    limit_idx = LimitOrderIndex(CacheService(redis_client))
    reset_svc = AccountResetService(db, repo, limit_idx, TradingConfig())  # type: ignore[arg-type]

    # quant-* cannot reset (2002) & username mismatch rejected (2002)
    with pytest.raises(BizException) as r_err1:
        await reset_svc.reset_with_guard(2, "quant-FIBO", "quant-FIBO")
    assert r_err1.value.code == ErrorCode.RESET_NOT_ALLOWED.code
    with pytest.raises(BizException) as r_err2:
        await reset_svc.reset_with_guard(1, "admin", "wrong")
    assert r_err2.value.code == ErrorCode.RESET_NOT_ALLOWED.code

    # First reset restores initial balance + INITIAL_GRANT and preserves lang/linux_do_id
    await reset_svc.reset_with_guard(1, "admin", "admin")
    assert db.tables["user"][0]["balance"] == Decimal("10000.00")
    assert db.tables["user"][0]["game_balance"] == Decimal("0")
    assert db.tables["user"][0]["lang"] == "en"
    assert db.tables["user"][0]["linux_do_id"] == "local-admin"
    assert_ledger_sum_invariant(db, 1)

    # Immediate second reset ALSO succeeds (no weekly cooldown in single-user local mode!)
    await wallet.transfer(1, "TO_GAME", Decimal("100.00"))
    assert db.tables["user"][0]["balance"] == Decimal("9900.00")
    await reset_svc.reset_with_guard(1, "admin", "admin")
    assert db.tables["user"][0]["balance"] == Decimal("10000.00")
    assert db.tables["user"][0]["game_balance"] == Decimal("0")
    assert_ledger_sum_invariant(db, 1)

    # delete_quant_account deletes ai_trader_* internal account and rejects human/quant- accounts
    await reset_svc.delete_quant_account("ai_trader_t7_r1")
    assert all(u["username"] != "ai_trader_t7_r1" for u in db.tables["user"])
    with pytest.raises(BizException):
        await reset_svc.delete_quant_account("quant-FIBO")


# ==================== 2. Trade Notifications (types 3..6) & Extracted PositionHistoryService ====================


@pytest.mark.asyncio
async def test_trade_notifications_types_3_to_6_and_position_history_service() -> None:
    db = FakeDatabase()
    db.seed_user(user_id=1, username="admin", linux_do_id="local-admin")
    pushed: list[int] = []

    async def _push(uid: int) -> None:
        pushed.append(uid)

    notif_svc = NotificationService(db, push_unread=_push)  # type: ignore[arg-type]

    # Only trade notification constants (types 3..6) exist — comment like/reply types removed
    assert not hasattr(NotificationService, "TYPE_LIKE")
    assert not hasattr(NotificationService, "TYPE_REPLY")
    assert NotificationService.TYPE_ISOLATED_LIQ == 3
    assert NotificationService.TYPE_STOP_LOSS == 4
    assert NotificationService.TYPE_TAKE_PROFIT == 5
    assert NotificationService.TYPE_CROSS_LIQ == 6

    await notif_svc.create_trade_notification(
        user_id=1,
        notif_type=NotificationService.TYPE_ISOLATED_LIQ,
        symbol="BTCUSDT",
        side="LONG",
        quantity=Decimal("0.1"),
        price=Decimal("58000"),
        pnl=Decimal("-200"),
    )
    await notif_svc.create_trade_notification(
        user_id=1,
        notif_type=NotificationService.TYPE_STOP_LOSS,
        symbol="ETHUSDT",
        side="SHORT",
        quantity=Decimal("1.0"),
        price=Decimal("3100"),
        pnl=Decimal("-50"),
    )
    await notif_svc.create_trade_notification(
        user_id=1,
        notif_type=NotificationService.TYPE_TAKE_PROFIT,
        symbol="SOLUSDT",
        side="LONG",
        quantity=Decimal("5.0"),
        price=Decimal("180"),
        pnl=Decimal("125"),
    )
    await notif_svc.create_trade_notification(
        user_id=1,
        notif_type=NotificationService.TYPE_CROSS_LIQ,
        quantity=Decimal("2"),
        pnl=Decimal("-900"),
    )
    await notif_svc.push_unread_now(1)
    assert pushed == [1]

    assert await notif_svc.count_unread(1) == 4
    items = await notif_svc.recent(1)
    assert len(items) == 4
    assert {item.type for item in items} == {3, 4, 5, 6}
    assert all(item.comment_id is None and item.actor_id is None for item in items)

    await notif_svc.mark_all_read(1)
    assert await notif_svc.count_unread(1) == 0

    # Extracted PositionHistoryService works directly with closed & liquidated positions + fills
    now = datetime.now()
    db.tables["futures_position"].append(
        {
            "id": 101,
            "user_id": 1,
            "symbol": "BTCUSDT",
            "side": "LONG",
            "margin_mode": "ISOLATED",
            "leverage": 10,
            "quantity": Decimal("0"),
            "entry_price": Decimal("60000"),
            "margin": Decimal("0"),
            "funding_fee_total": Decimal("5.00"),
            "status": "CLOSED",
            "memo": "TREND",
            "created_at": now - timedelta(hours=2),
            "updated_at": now - timedelta(hours=1),
        }
    )
    db.tables["futures_order"].extend(
        [
            {
                "id": 1001,
                "user_id": 1,
                "position_id": 101,
                "symbol": "BTCUSDT",
                "order_side": "OPEN_LONG",
                "order_type": "MARKET",
                "status": "FILLED",
                "quantity": Decimal("0.1"),
                "filled_price": Decimal("60000"),
                "filled_amount": Decimal("6000"),
                "margin_amount": Decimal("600"),
                "commission": Decimal("3.00"),
                "liquidation_fee": None,
                "realized_pnl": None,
                "updated_at": now - timedelta(hours=2),
            },
            {
                "id": 1002,
                "user_id": 1,
                "position_id": 101,
                "symbol": "BTCUSDT",
                "order_side": "CLOSE_LONG",
                "order_type": "MARKET",
                "status": "TAKE_PROFIT",
                "quantity": Decimal("0.1"),
                "filled_price": Decimal("62000"),
                "filled_amount": Decimal("6200"),
                "margin_amount": None,
                "commission": Decimal("2.00"),
                "liquidation_fee": None,
                "realized_pnl": Decimal("200.00"),
                "updated_at": now - timedelta(hours=1),
            },
        ]
    )

    ph_svc = PositionHistoryService(db)  # type: ignore[arg-type]
    page = await ph_svc.page(1, symbol="btcusdt", page_num=1, page_size=20)
    assert page.total == 1
    rec = page.records[0]
    assert rec.id == 101 and rec.symbol == "BTCUSDT" and rec.memo == "TREND"
    assert rec.realized_pnl == Decimal("190.00")  # 200 - 3 - 2 - 5 funding
    assert rec.close_avg_price == Decimal("62000.00000000")
    assert len(rec.fills) == 2
    assert (await ph_svc.page(1, symbol="ETHUSDT")).total == 0


# ==================== 3. Snapshots (Strict Consecutive Days) & Public Trades ====================


@pytest.mark.asyncio
async def test_snapshots_strict_daily_and_unified_trades(redis_client: RedisClient) -> None:
    db = FakeDatabase()
    db.seed_user(user_id=1, username="admin", linux_do_id="local-admin", balance=Decimal("12000.00"))
    db.seed_user(user_id=2, username="quant-FIBO", linux_do_id="internal:quant-FIBO", balance=Decimal("15000.00"))
    db.seed_user(user_id=3, username="ai_trader_t7_r1", linux_do_id="internal:ai_trader_t7_r1", balance=Decimal("11000.00"))
    db.tables["ai_trader"].append({"id": 7, "sim_user_id": 3, "name": "Claude-1h"})

    now = datetime.now()
    for oid, uid, sym, side, px, amt in [
        (1, 1, "BTCUSDT", "SELL", Decimal("100"), Decimal("2000")),
        (2, 2, "BTCUSDT", "SELL", Decimal("100"), Decimal("5000")),
    ]:
        db.tables["crypto_order"].append(
            {
                "id": oid,
                "user_id": uid,
                "symbol": sym,
                "order_side": side,
                "order_type": "MARKET",
                "quantity": Decimal("10"),
                "leverage": 1,
                "limit_price": None,
                "frozen_amount": None,
                "filled_price": px,
                "filled_amount": amt,
                "commission": Decimal("0"),
                "status": "FILLED",
                "created_at": now - timedelta(seconds=oid),
                "updated_at": now,
            }
        )
    db.tables["futures_order"].append(
        {
            "id": 10,
            "user_id": 3,
            "position_id": 99,
            "symbol": "ETHUSDT",
            "order_side": "OPEN_LONG",
            "order_type": "MARKET",
            "quantity": Decimal("1"),
            "filled_price": Decimal("3000"),
            "filled_amount": Decimal("3000"),
            "commission": Decimal("0"),
            "status": "FILLED",
            "created_at": now,
            "updated_at": now,
        }
    )

    cache = CacheService(redis_client)
    cfg = TradingConfig()
    pos_svc = CryptoPositionService(db, cache)  # type: ignore[arg-type]
    val_svc = AssetValuationService(db, cache)  # type: ignore[arg-type]
    pub_svc = PublicTradeService(db)  # type: ignore[arg-type]
    snap_svc = AssetSnapshotService(db, pos_svc, val_svc, cfg, today_fn=lambda: date(2026, 5, 10))  # type: ignore[arg-type]

    # Unified trades: real actorType / actorName / traderId and no alias or userId field
    pub_page = await pub_svc.page_all(page_num=1, page_size=10)
    assert pub_page.total == 3
    first_dict = pub_page.records[0].to_camel_dict()
    assert "userId" not in first_dict and "alias" not in first_dict
    by_type = {t.actor_type: t for t in pub_page.records}
    assert by_type["USER"].actor_name == "admin" and by_type["USER"].trader_id is None
    assert by_type["STRATEGY"].actor_name == "FIBO" and by_type["STRATEGY"].trader_id is None
    assert by_type["AI_TRADER"].actor_name == "Claude-1h" and by_type["AI_TRADER"].trader_id == 7

    # actor_type filter works for USER, AI_TRADER, STRATEGY
    assert (await pub_svc.page_all(actor_type="USER")).total == 1
    assert (await pub_svc.page_all(actor_type="AI_TRADER")).total == 1
    assert (await pub_svc.page_all(actor_type="STRATEGY")).total == 1

    # AssetSnapshotService strict consecutive-day monthly grid (May 1 & May 2 have prev; May 5 has gap -> dropped!)
    for d, total in [
        (date(2026, 4, 30), Decimal("10000")),
        (date(2026, 5, 1), Decimal("10500")),
        (date(2026, 5, 2), Decimal("10300")),
        (date(2026, 5, 5), Decimal("12000")),  # May 4 missing -> MUST be dropped!
    ]:
        db.tables["user_asset_snapshot"].append(
            {
                "id": db.next_id("user_asset_snapshot"),
                "user_id": 1,
                "snapshot_date": d,
                "total_assets": total,
                "profit": total - Decimal("10000"),
                "profit_pct": (total - Decimal("10000")) / Decimal("100"),
                "bstock_profit": Decimal("0"),
                "crypto_profit": total - Decimal("10000"),
                "commodity_profit": Decimal("0"),
                "prediction_profit": Decimal("0"),
                "created_at": now,
            }
        )
    monthly = await snap_svc.get_monthly(1, "2026-05")
    assert [m.date for m in monthly] == [date(2026, 5, 1), date(2026, 5, 2)]
    assert monthly[0].daily_profit == Decimal("500")
    assert monthly[1].daily_profit == Decimal("-200")

    # Personal 4-category cumulative PnL (exact USDT profit for user 1, not 0..100 percentile)
    avgs = await snap_svc.get_category_averages(1)
    assert avgs.crypto_profit == Decimal("2000.00")
    assert avgs.bstock_profit == Decimal("0.00")
    assert avgs.commodity_profit == Decimal("0.00")
    assert avgs.prediction_profit == Decimal("0.00")


# ==================== 4. Single-User Auth, Removed Routes 404, Admin Tasks & Internal User Lang ====================


@pytest.mark.asyncio
async def test_single_user_auth_admin_tasks_and_internal_user_lang(redis_client: RedisClient) -> None:
    db = FakeDatabase()
    settings = Settings(INTERNAL_API_TOKEN="secret-tok")
    services = build_core_services(db=db, redis=redis_client, settings=settings)  # type: ignore[arg-type]

    app = FastAPI()
    app.add_middleware(RequestLangMiddleware)
    app.add_middleware(InternalApiMiddleware, internal_api_token="secret-tok")
    register_exception_handlers(app)
    for r in get_core_routers(services):
        app.include_router(r)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # GET /api/auth/current with NO satoken header auto-ensures user id=1 and returns UserDTO
        cur = (await client.get("/api/auth/current")).json()
        assert cur["code"] == 0
        assert cur["data"]["id"] == 1
        assert cur["data"]["username"] == "admin"
        assert cur["data"]["balance"] == 10000.0
        assert_ledger_sum_invariant(db, 1)

        # Removed login/OAuth/password/logout/invite/comment/ranking/profile-public endpoints are all 404
        for method, path in [
            ("GET", "/api/auth/mode"),
            ("POST", "/api/auth/register"),
            ("POST", "/api/auth/login/password"),
            ("GET", "/api/auth/callback/linuxdo"),
            ("GET", "/api/auth/callback/google"),
            ("POST", "/api/auth/login/local"),
            ("POST", "/api/auth/logout"),
            ("POST", "/api/admin/invite-code/generate"),
            ("GET", "/api/admin/invite-code/list"),
            ("POST", "/api/admin/invite-code/1/disable"),
            ("GET", "/api/comments"),
            ("POST", "/api/comments"),
            ("GET", "/api/ranking"),
            ("GET", "/api/ranking/me"),
            ("GET", "/api/user/profile-public"),
            ("POST", "/api/user/profile-public"),
        ]:
            resp = await client.request(method, path)
            assert resp.status_code == 200 and resp.json()["code"] == 404, (
                f"Expected Result(code=404) for removed route {method} {path}, got {resp.status_code} {resp.text}"
            )

        # Kept /api/admin/task/** routes work directly without satoken
        rate_set = (
            await client.post("/api/admin/task/margin/daily-interest-rate", json={"dailyInterestRate": "0.001"})
        ).json()
        assert rate_set["code"] == 0 and rate_set["data"] == 0.001
        rate_get = (await client.get("/api/admin/task/margin/daily-interest-rate")).json()
        assert rate_get["code"] == 0 and rate_get["data"] == 0.001

        # Kept /api/notifications{,/unread,/read-all} work directly without satoken
        await services.notification_service.create_trade_notification(
            user_id=1,
            notif_type=NotificationService.TYPE_STOP_LOSS,
            symbol="BTCUSDT",
            side="LONG",
            quantity=Decimal("0.1"),
            price=Decimal("59000"),
            pnl=Decimal("-100"),
        )
        assert (await client.get("/api/notifications/unread")).json()["data"] == 1
        notifs = (await client.get("/api/notifications")).json()["data"]
        assert len(notifs) == 1 and notifs[0]["type"] == 4 and notifs[0]["symbol"] == "BTCUSDT"
        assert (await client.post("/api/notifications/read-all")).json()["code"] == 0
        assert (await client.get("/api/notifications/unread")).json()["data"] == 0

        # User lang update & internal user lang raw text endpoint
        assert (await client.put("/api/user/lang", json={"lang": "en"})).json()["code"] == 0
        assert (await client.get("/api/user/lang")).json()["data"] == "en"

        unauth_internal = await client.get("/internal/user/1/lang")
        assert unauth_internal.status_code == 401
        lang_resp = await client.get("/internal/user/1/lang", headers={"X-Internal-Token": "secret-tok"})
        assert lang_resp.status_code == 200 and lang_resp.text == "en"
        missing_lang = await client.get("/internal/user/9999/lang", headers={"X-Internal-Token": "secret-tok"})
        assert missing_lang.status_code == 200 and missing_lang.text == ""
