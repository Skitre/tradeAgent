"""End-to-end integration tests for the complete `wiib_sim` FastAPI app, scheduler, and cross-domain wiring."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from fastapi import FastAPI
from fastapi.routing import APIRoute, APIWebSocketRoute
from starlette.testclient import TestClient

from wiib_common.auth import DEFAULT_USER_ID, INTERNAL_TOKEN_HEADER
from wiib_common.config import Settings
from wiib_common.redis_client import MarketBroadcaster, RedisClient
from wiib_sim.app import SimRuntime, create_app
from wiib_sim.app import app as module_app
from wiib_sim.futures import CROSS_SYM_PREFIX, CROSS_USER_SYMS_PREFIX, CROSS_USERS_KEY
from wiib_sim.futures.protocols import (
    AtomicLedgerRepoProtocol,
    BankruptcyHookProtocol,
    BehaviorDepsProtocol,
    BookFillPricerProtocol,
    KlineCacheProtocol,
    LedgerQueryProtocol,
    LimitOrderIndexProtocol,
    NotificationHookProtocol,
    PositionHistoryProtocol,
    SpotLimitHitsProtocol,
    TradeFilterRegistryProtocol,
    UserAccountHookProtocol,
)
from wiib_sim.tasks import SIM_SCHEDULED_JOB_IDS, UTC, SimScheduler

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_core_harness import (  # noqa: E402
    FakeDatabase,
    redis_client_fixture,  # noqa: F401
    redis_server_url_fixture,  # noqa: F401
)

_PARAM_RE = re.compile(r"\{[^}]+\}")


def _norm_path(path: str) -> str:
    return _PARAM_RE.sub("{*}", path)


def _extract_routes(fastapi_app: FastAPI) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()

    def _walk(routes: list[Any], prefix: str = "") -> None:
        for route in routes:
            if isinstance(route, APIRoute):
                for method in route.methods or ():
                    if method in ("HEAD", "OPTIONS"):
                        continue
                    found.add((method, _norm_path(prefix + route.path)))
            elif isinstance(route, APIWebSocketRoute):
                found.add(("WS", _norm_path(prefix + route.path)))
            elif hasattr(route, "original_router"):
                inc_ctx = getattr(route, "include_context", None)
                sub_prefix = prefix + (getattr(inc_ctx, "prefix", "") or "")
                _walk(list(route.original_router.routes), sub_prefix)

    _walk(list(fastapi_app.routes))
    return found


# Exhaustive route table for single-user local `wiib_sim` (100 routes kept; 29 removed)
EXPECTED_SIM_ROUTES: set[tuple[str, str]] = {
    # Auth (1)
    ("GET", "/api/auth/current"),
    # bStock Market & Orders (9)
    ("GET", "/api/bstock/list"),
    ("GET", "/api/bstock/price"),
    ("GET", "/api/bstock/klines"),
    ("GET", "/api/bstock/{*}"),
    ("POST", "/api/bstock/order/buy"),
    ("POST", "/api/bstock/order/sell"),
    ("POST", "/api/bstock/order/cancel/{*}"),
    ("GET", "/api/bstock/order/list"),
    ("GET", "/api/bstock/order/positions"),
    # Crypto Spot Market & Orders (9)
    ("GET", "/api/crypto/klines"),
    ("GET", "/api/crypto/price"),
    ("POST", "/api/crypto/order/buy"),
    ("POST", "/api/crypto/order/sell"),
    ("POST", "/api/crypto/order/cancel/{*}"),
    ("GET", "/api/crypto/order/list"),
    ("GET", "/api/crypto/order/position"),
    ("GET", "/api/crypto/order/positions"),
    ("GET", "/api/crypto/order/live"),
    # Perpetual Futures (21)
    ("POST", "/api/futures/open"),
    ("POST", "/api/futures/close"),
    ("POST", "/api/futures/close-all"),
    ("POST", "/api/futures/reverse/{*}"),
    ("POST", "/api/futures/cancel/{*}"),
    ("POST", "/api/futures/margin"),
    ("POST", "/api/futures/margin/reduce"),
    ("POST", "/api/futures/leverage"),
    ("GET", "/api/futures/cross-account"),
    ("POST", "/api/futures/stop-loss"),
    ("POST", "/api/futures/take-profit"),
    ("GET", "/api/futures/positions"),
    ("GET", "/api/futures/position-history"),
    ("GET", "/api/futures/orders"),
    ("GET", "/api/futures/live"),
    ("GET", "/api/futures/force-orders"),
    ("GET", "/api/futures/force-orders/latest"),
    ("GET", "/api/futures/klines"),
    ("GET", "/api/futures/brackets"),
    ("GET", "/api/futures/funding-rate"),
    ("GET", "/api/futures/trade-filters"),
    # Prediction Market (8)
    ("GET", "/api/prediction/current"),
    ("POST", "/api/prediction/buy"),
    ("POST", "/api/prediction/sell/{*}"),
    ("GET", "/api/prediction/bets"),
    ("GET", "/api/prediction/rounds"),
    ("GET", "/api/prediction/pnl"),
    ("GET", "/api/prediction/live"),
    ("GET", "/api/prediction/price-history"),
    # User, Wallet, Ledger, Trades, Notifications (16)
    ("POST", "/api/user/reset"),
    ("GET", "/api/user/portfolio"),
    ("GET", "/api/user/asset-realtime"),
    ("GET", "/api/user/asset-history"),
    ("GET", "/api/user/asset-daily"),
    ("GET", "/api/user/category-averages"),
    ("GET", "/api/user/lang"),
    ("PUT", "/api/user/lang"),
    ("POST", "/api/wallet/transfer"),
    ("GET", "/api/wallet/transfer/preview"),
    ("GET", "/api/ledger"),
    ("GET", "/api/ledger/biz-types"),
    ("GET", "/api/trades/public"),
    ("GET", "/api/notifications"),
    ("GET", "/api/notifications/unread"),
    ("POST", "/api/notifications/read-all"),
    # Admin Tasks & Feed Monitor Proxy (7)
    ("GET", "/api/monitor/streams"),
    ("POST", "/api/monitor/streams/{*}/retry"),
    ("POST", "/api/admin/task/bankruptcy/check"),
    ("POST", "/api/admin/task/margin/accrue-interest"),
    ("GET", "/api/admin/task/margin/daily-interest-rate"),
    ("POST", "/api/admin/task/margin/daily-interest-rate"),
    ("POST", "/api/admin/task/asset-snapshot"),
    # Internal Futures (19 — full wiib-alpha & wiib-agent/quant contract)
    ("POST", "/internal/futures/{*}/open"),
    ("POST", "/internal/futures/{*}/close"),
    ("POST", "/internal/futures/{*}/stop-loss"),
    ("POST", "/internal/futures/{*}/take-profit"),
    ("POST", "/internal/futures/{*}/cancel/{*}"),
    ("GET", "/internal/futures/{*}/order/{*}"),
    ("GET", "/internal/futures/{*}/pending-orders"),
    ("POST", "/internal/futures/{*}/order/{*}/protection"),
    ("GET", "/internal/futures/{*}/orders"),
    ("GET", "/internal/futures/{*}/positions"),
    ("GET", "/internal/futures/{*}/closed-positions"),
    ("GET", "/internal/futures/{*}/balance"),
    ("GET", "/internal/futures/{*}/ledger"),
    ("GET", "/internal/futures/{*}/position-history"),
    ("POST", "/internal/futures/watch"),
    ("POST", "/internal/futures/{*}/leverage"),
    ("GET", "/internal/futures/brackets"),
    ("POST", "/internal/futures/ensure-account"),
    ("POST", "/internal/futures/delete-account"),
    # Internal Behavior (7)
    ("GET", "/internal/behavior/{*}/user-profile"),
    ("GET", "/internal/behavior/{*}/portfolio-summary"),
    ("GET", "/internal/behavior/{*}/asset-snapshots"),
    ("GET", "/internal/behavior/{*}/crypto-stats"),
    ("GET", "/internal/behavior/{*}/bstock-stats"),
    ("GET", "/internal/behavior/{*}/futures-stats"),
    ("GET", "/internal/behavior/{*}/prediction-stats"),
    # Internal User (1)
    ("GET", "/internal/user/{*}/lang"),
    # Health & WebSocket (2)
    ("GET", "/health"),
    ("WS", "/ws/quotes"),
}

REMOVED_SIM_ROUTES: set[tuple[str, str]] = {
    ("GET", "/api/auth/mode"),
    ("POST", "/api/auth/register"),
    ("POST", "/api/auth/login/password"),
    ("GET", "/api/auth/callback/linuxdo"),
    ("GET", "/api/auth/callback/google"),
    ("POST", "/api/auth/login/local"),
    ("POST", "/api/auth/logout"),
    ("GET", "/api/user/profile-public"),
    ("POST", "/api/user/profile-public"),
    ("GET", "/api/ranking"),
    ("GET", "/api/ranking/me"),
    ("GET", "/api/ranking/users/{*}"),
    ("GET", "/api/ranking/users/{*}/trades"),
    ("GET", "/api/ranking/users/{*}/position-history"),
    ("GET", "/api/comments"),
    ("GET", "/api/comments/{*}/children"),
    ("GET", "/api/comments/context/{*}"),
    ("POST", "/api/comments"),
    ("POST", "/api/comments/{*}/vote"),
    ("PUT", "/api/comments/{*}"),
    ("DELETE", "/api/comments/{*}"),
    ("POST", "/api/comments/mute"),
    ("POST", "/api/admin/invite-code/generate"),
    ("GET", "/api/admin/invite-code/list"),
    ("POST", "/api/admin/invite-code/{*}/disable"),
    ("GET", "/internal/handoff/status"),
    ("POST", "/internal/handoff/yield"),
    ("POST", "/internal/handoff/takeover"),
    ("POST", "/internal/handoff/resume"),
}


def test_all_expected_rest_and_ws_routes_mounted_and_protocols_bound() -> None:
    assert isinstance(module_app, FastAPI)

    cfg = Settings(internal_api_token="test-internal-token", tz="Asia/Singapore")
    app = create_app(cfg, connect_db=False, start_background=False, run_cold_start=False)
    mounted = _extract_routes(app)

    missing = EXPECTED_SIM_ROUTES - mounted
    assert not missing, f"Missing expected wiib_sim routes: {sorted(missing)}"
    assert len(EXPECTED_SIM_ROUTES) == 100
    assert not (REMOVED_SIM_ROUTES & mounted), f"Removed routes still mounted: {sorted(REMOVED_SIM_ROUTES & mounted)}"

    # Verify all cross-package protocols & callbacks are concretely wired
    rt: SimRuntime = app.state.runtime
    assert isinstance(rt.core.ledger_repo, AtomicLedgerRepoProtocol)
    assert isinstance(rt.core.book_pricer, BookFillPricerProtocol)
    assert isinstance(rt.core.trade_filters, TradeFilterRegistryProtocol)
    assert isinstance(rt.core.limit_index, LimitOrderIndexProtocol)
    assert isinstance(rt.core.bankruptcy_service, BankruptcyHookProtocol)
    assert isinstance(rt.core.notification_service, NotificationHookProtocol)
    assert isinstance(rt.core.kline_cache, KlineCacheProtocol)
    assert isinstance(rt.core.ledger_repo, LedgerQueryProtocol)
    assert isinstance(rt.core.position_history_service, PositionHistoryProtocol)
    assert isinstance(rt.user_account_hook, UserAccountHookProtocol)
    assert isinstance(rt.behavior_deps, BehaviorDepsProtocol)
    assert isinstance(rt.trade_stream_consumer.spot_limit_hits, SpotLimitHitsProtocol)

    assert rt.core.wallet_service.assert_can_afford is not None
    assert rt.core.wallet_service.cross_preview_provider is not None
    assert rt.core.crypto_order_service.assert_can_afford is not None
    assert rt.core.bankruptcy_service.futures_position_unregister is not None
    assert rt.core.account_reset_service.futures_index_unregister is not None
    assert rt.core.account_reset_service.futures_index_register is not None
    assert rt.cross_margin.bankruptcy_hook is rt.core.bankruptcy_service
    assert rt.futures_risk.bankruptcy_hook is rt.core.bankruptcy_service
    assert rt.cross_liquidation.bankruptcy_hook is rt.core.bankruptcy_service
    assert rt.cross_liquidation.stop_loss_executor == rt.futures_risk.batch_trigger_stop_loss
    assert rt.trade_notifications.notification_hook is rt.core.notification_service


def test_source_tree_has_zero_removed_subsystem_references() -> None:
    src_root = Path(__file__).resolve().parent.parent / "src" / "wiib_sim"
    forbidden = re.compile(
        r"\b(handover|HandoverManager|RequestGate|SessionStore|TokenBucketLimiter|RateLimiterType|"
        r"invite_code|InviteCodeService|comment_service|CommentService|ranking_service|RankingService|"
        r"UserProfileService|ResetQuotaService|profile_public|muted_until|password_hash|google_id)\b"
    )
    hits: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        for m in forbidden.finditer(text):
            hits.append(f"{py_file.relative_to(src_root)}: {m.group(0)}")
    assert hits == [], f"Unexpected references to removed subsystems: {hits}"


@pytest.mark.asyncio
async def test_sim_scheduler_registers_all_13_jobs_and_runs_directly_active() -> None:
    def _mock_svc(*methods: str) -> Any:
        obj = type("MockSvc", (), {})()
        for m in methods:
            setattr(obj, m, AsyncMock(return_value=None))
        return obj

    cross_liq = _mock_svc("sweep_all")
    fut_liq = _mock_svc("sweep_all")
    trade_consumer = _mock_svc("sweep", "open", "close")
    fut_settle = _mock_svc("execute_triggered_orders", "reconcile_limit_order_index")
    trader_syms = _mock_svc("refresh")
    funding = _mock_svc("settle_due")
    prediction = _mock_svc("sweep_stuck_rounds")
    crypto_orders = _mock_svc("execute_triggered_orders", "reconcile_limit_order_index")
    pos_index = _mock_svc("reconcile_position_index")
    snapshots = _mock_svc("snapshot_all")
    filters = _mock_svc("refresh_from_binance")
    bankruptcy = _mock_svc("reset_bankrupt_users", "check_and_liquidate_all")
    margin = _mock_svc("accrue_daily_interest")

    ws_relay = _mock_svc("start", "stop")
    sim_monitor = type("MockMonitor", (), {"start": lambda self: None, "stop": AsyncMock()})()
    pred_consumer = _mock_svc("start", "stop")
    match_consumer = _mock_svc("open", "close")

    sched = SimScheduler(
        tz_name="Asia/Singapore",
        cross_liquidation=cross_liq,
        futures_liquidation=fut_liq,
        trade_stream_consumer=trade_consumer,
        futures_settlement=fut_settle,
        trader_symbol_service=trader_syms,
        funding_rate_service=funding,
        prediction_service=prediction,
        crypto_order_service=crypto_orders,
        position_index=pos_index,
        snapshot_service=snapshots,
        trade_filters=filters,
        bankruptcy_service=bankruptcy,
        margin_service=margin,
        ws_relay=ws_relay,
        sim_monitor=sim_monitor,
        prediction_consumer=pred_consumer,
        match_price_consumer=match_consumer,
    )

    # All 13 APScheduler jobs (+ SimMonitorTask 5s loop = 14 total scheduled jobs; refresh_ranking removed)
    assert set(sched.scheduled_job_ids()) == set(SIM_SCHEDULED_JOB_IDS)
    assert len(sched.scheduled_job_ids()) == 13
    assert "refresh_ranking" not in sched.scheduled_job_ids()

    jobs_by_id = {j.id: j for j in sched.scheduler.get_jobs()}
    assert isinstance(jobs_by_id["sweep_cross_accounts"].trigger, IntervalTrigger)
    assert jobs_by_id["sweep_cross_accounts"].trigger.interval == timedelta(seconds=30)
    assert jobs_by_id["sweep_futures_liquidation"].trigger.interval == timedelta(seconds=30)
    assert jobs_by_id["sweep_trade_triggers"].trigger.interval == timedelta(seconds=30)
    assert jobs_by_id["sweep_futures_triggered_orders"].trigger.interval == timedelta(seconds=30)
    assert jobs_by_id["refresh_trader_symbols"].trigger.interval == timedelta(seconds=60)
    assert jobs_by_id["settle_funding_fees"].trigger.interval == timedelta(seconds=60)

    # Verify UTC timezone on refresh_trade_filters vs local TZ on local cron jobs
    tf_trigger = jobs_by_id["refresh_trade_filters"].trigger
    assert isinstance(tf_trigger, CronTrigger)
    assert tf_trigger.timezone == UTC

    pred_trigger = jobs_by_id["sweep_stuck_prediction_rounds"].trigger
    assert isinstance(pred_trigger, CronTrigger)
    assert str(pred_trigger.timezone) == "Asia/Singapore"

    # Directly active without handover gating; in_flight drains back to 0
    await sched.run_sweep_cross_accounts()
    await sched.run_sweep_futures_liquidation()
    await sched.run_sweep_trade_triggers()
    await sched.run_sweep_futures_triggered_orders()
    await sched.run_refresh_trader_symbols()
    await sched.run_settle_funding_fees()
    await sched.run_sweep_stuck_prediction_rounds()
    await sched.run_crypto_hourly_maintenance()
    await sched.run_futures_hourly_maintenance()
    await sched.run_daily_asset_snapshot()
    await sched.run_refresh_trade_filters()
    await sched.run_reset_bankrupt_users()
    await sched.run_accrue_interest_and_check_bankruptcy()

    assert sched.in_flight == 0
    cross_liq.sweep_all.assert_awaited_once()
    fut_liq.sweep_all.assert_awaited_once()
    trade_consumer.sweep.assert_awaited_once()
    fut_settle.execute_triggered_orders.assert_awaited_once()
    trader_syms.refresh.assert_awaited_once()
    funding.settle_due.assert_awaited_once()
    prediction.sweep_stuck_rounds.assert_awaited_once()
    crypto_orders.execute_triggered_orders.assert_awaited_once()
    crypto_orders.reconcile_limit_order_index.assert_awaited_once()
    fut_settle.reconcile_limit_order_index.assert_awaited_once()
    pos_index.reconcile_position_index.assert_awaited_once()
    snapshots.snapshot_all.assert_awaited_once()
    filters.refresh_from_binance.assert_awaited_once()
    bankruptcy.reset_bankrupt_users.assert_awaited_once()
    margin.accrue_daily_interest.assert_awaited_once()
    bankruptcy.check_and_liquidate_all.assert_awaited_once()


@pytest.mark.asyncio
async def test_lifespan_single_user_auth_i18n_and_internal_against_real_redis(redis_client: RedisClient) -> None:
    db = FakeDatabase()
    cfg = Settings(internal_api_token="sim-secret-token", tz="Asia/Singapore")
    app = create_app(
        cfg,
        redis=redis_client,
        db=db,  # type: ignore[arg-type]
        connect_db=True,
        start_background=True,
        run_cold_start=True,
        refresh_filters_on_startup=False,
    )

    rt: SimRuntime = app.state.runtime
    await rt.startup()
    try:
        assert rt.scheduler.consumers_open is True
        # Cold-start unconditionally reserves id=1 ('admin', 'local-admin')
        assert len(db.tables["user"]) == 1
        assert db.tables["user"][0]["id"] == DEFAULT_USER_ID
        assert db.tables["user"][0]["username"] == "admin"
        assert db.tables["user"][0]["linux_do_id"] == "local-admin"

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. /health reports ready & 13 scheduled jobs (no handover role)
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            h_body = r_health.json()
            assert h_body["status"] == "ok"
            assert h_body["service"] == "sim"
            assert h_body["ready"] is True
            assert "role" not in h_body
            assert h_body["scheduledJobs"] == 13

            # 2. Single-user GET /api/auth/current succeeds directly with NO satoken header
            r_me = await client.get("/api/auth/current")
            assert r_me.status_code == 200
            me_data = r_me.json()["data"]
            assert me_data["id"] == 1
            assert me_data["username"] == "admin"
            assert me_data["balance"] == 10000.0

            # 3. HTTP 200 Result envelope + X-Lang localization on BizException
            r_en = await client.post("/api/user/reset", json={"confirmUsername": "wrong"}, headers={"X-Lang": "en"})
            r_zh = await client.post("/api/user/reset", json={"confirmUsername": "wrong"}, headers={"X-Lang": "zh"})
            assert r_en.status_code == 200 and r_zh.status_code == 200
            body_en, body_zh = r_en.json(), r_zh.json()
            assert body_en["code"] == 2002 and body_zh["code"] == 2002
            assert body_en["msg"] != body_zh["msg"]

            # 4. Internal API auth guard (401 without token; 200 with X-Internal-Token)
            r_unauth_int = await client.get("/internal/user/1/lang")
            assert r_unauth_int.status_code == 401

            int_headers = {INTERNAL_TOKEN_HEADER: "sim-secret-token"}
            # Handover endpoints removed -> Result(code=404)
            r_handoff = await client.get("/internal/handoff/status", headers=int_headers)
            assert r_handoff.status_code == 200 and r_handoff.json()["code"] == 404

            r_lang_unset = await client.get("/internal/user/1/lang", headers=int_headers)
            assert r_lang_unset.status_code == 200 and r_lang_unset.text == ""

            r_set_lang = await client.put("/api/user/lang", json={"lang": "en"})
            assert r_set_lang.status_code == 200 and r_set_lang.json()["code"] == 0

            r_lang = await client.get("/internal/user/1/lang", headers=int_headers)
            assert r_lang.status_code == 200 and r_lang.text == "en"

            r_brackets = await client.get("/internal/futures/brackets?symbols=BTCUSDT,ETHUSDT", headers=int_headers)
            assert r_brackets.status_code == 200
            b_data = r_brackets.json()["data"]
            assert "BTCUSDT" in b_data and "ETHUSDT" in b_data

            # Quant sub-account gets userId >= 2 because id=1 was reserved on startup
            r_ensure = await client.post(
                "/internal/futures/ensure-account",
                params={"username": "quant-FIBO", "initialBalance": "50000"},
                headers=int_headers,
            )
            assert r_ensure.status_code == 200
            assert r_ensure.json()["data"]["userId"] >= 2
            assert Decimal(str(r_ensure.json()["data"]["balance"])) == Decimal("50000")
    finally:
        await rt.shutdown()
        assert rt.scheduler.consumers_open is False


def test_websocket_gateway_relay_and_notification_push_end_to_end(redis_server_url: str) -> None:
    db = FakeDatabase()
    cfg = Settings(internal_api_token="ws-secret-token", tz="Asia/Singapore")
    redis = RedisClient.from_url(redis_server_url)
    app = create_app(
        cfg,
        redis=redis,
        db=db,  # type: ignore[arg-type]
        connect_db=True,
        start_background=True,
        run_cold_start=True,
        refresh_filters_on_startup=False,
    )

    with TestClient(app) as client, client.websocket_connect("/ws/quotes") as ws:
        # 1. Ping/pong heartbeat
        ws.send_text(json.dumps({"op": "ping"}))
        assert json.loads(ws.receive_text()) == {"op": "pong"}

        # 2. Subscribe to /topic/crypto/BTCUSDT & verify real Redis Pub/Sub relay
        ws.send_text(json.dumps({"op": "sub", "dest": "/topic/crypto/BTCUSDT"}))

        async def _publish_tick() -> None:
            pub = RedisClient.from_url(redis_server_url)
            try:
                await asyncio.sleep(0.05)
                await pub.publish(
                    MarketBroadcaster.CRYPTO_CHANNEL,
                    'BTCUSDT|{"price":"95000.5","ws":true}',
                )
            finally:
                await pub.close()

        asyncio.run(_publish_tick())
        msg = json.loads(ws.receive_text())
        assert msg["dest"] == "/topic/crypto/BTCUSDT"
        assert json.loads(msg["body"]) == {"price": "95000.5", "ws": True}

        # 3. /ws/quotes auto-binds to DEFAULT_USER_ID=1 so /user/queue/notification always delivers
        rt: SimRuntime = app.state.runtime
        ws.send_text(json.dumps({"op": "sub", "dest": "/user/queue/notification"}))
        assert rt.ws_manager.user_connection_count(DEFAULT_USER_ID) == 1

        delivered = client.portal.call(rt.notification_push.push_unread, DEFAULT_USER_ID, 3)
        assert delivered == 1
        notif_msg = json.loads(ws.receive_text())
        assert notif_msg["dest"] == "/user/queue/notification"
        assert json.loads(notif_msg["body"]) == {"unread": 3}


@pytest.mark.asyncio
async def test_bankruptcy_cancels_processing_orders_and_clears_cross_redis_keys_post_commit(
    redis_client: RedisClient,
) -> None:
    db = FakeDatabase()
    db.seed_user(user_id=50, username="cross_bankrupt", balance=Decimal("-50.00"))
    db.seed_user(user_id=51, username="cross_reset", balance=Decimal("5000.00"))

    now = datetime.now()
    for uid, pos_id in ((50, 501), (51, 511)):
        db.tables["futures_position"].append(
            {
                "id": pos_id,
                "user_id": uid,
                "symbol": "BTCUSDT",
                "side": "LONG",
                "margin_mode": "CROSS",
                "leverage": 10,
                "quantity": Decimal("0.1"),
                "entry_price": Decimal("60000"),
                "margin": Decimal("600"),
                "funding_fee_total": Decimal("0"),
                "stop_losses": None,
                "take_profits": None,
                "status": "OPEN",
                "closed_price": None,
                "closed_pnl": None,
                "memo": None,
                "created_at": now,
                "updated_at": now,
            }
        )
    # Seed a PROCESSING futures order for user 50
    db.tables["futures_order"].append(
        {
            "id": 9001,
            "user_id": 50,
            "position_id": 501,
            "symbol": "BTCUSDT",
            "order_side": "CLOSE_LONG",
            "order_type": "LIMIT",
            "margin_mode": "CROSS",
            "quantity": Decimal("0.1"),
            "leverage": 10,
            "limit_price": Decimal("65000"),
            "status": "PROCESSING",
            "cancel_reason": None,
            "created_at": now,
            "updated_at": now,
        }
    )

    cfg = Settings(internal_api_token="cross-token", tz="Asia/Singapore")
    app = create_app(
        cfg,
        redis=redis_client,
        db=db,  # type: ignore[arg-type]
        connect_db=True,
        start_background=False,
        run_cold_start=True,
        refresh_filters_on_startup=False,
    )
    rt: SimRuntime = app.state.runtime
    await rt.startup()
    try:
        # Both users are indexed in Redis cross-margin sets after cold start
        assert await redis_client.smembers(CROSS_USERS_KEY) == {"50", "51"}
        assert await redis_client.smembers(f"{CROSS_SYM_PREFIX}BTCUSDT") == {"50", "51"}
        assert await redis_client.smembers(f"{CROSS_USER_SYMS_PREFIX}50") == {"BTCUSDT"}
        assert await redis_client.smembers(f"{CROSS_USER_SYMS_PREFIX}51") == {"BTCUSDT"}

        # 1. Bankruptcy cancels PROCESSING order AND removes user 50 from all cross Redis sets post-commit
        assert await rt.core.bankruptcy_service.bankrupt_now(50) is True
        order_9001 = next(o for o in db.tables["futures_order"] if o["id"] == 9001)
        assert order_9001["status"] == "CANCELLED"
        assert order_9001["cancel_reason"] == "BANKRUPT"
        assert "50" not in await redis_client.smembers(CROSS_USERS_KEY)
        assert "50" not in await redis_client.smembers(f"{CROSS_SYM_PREFIX}BTCUSDT")
        assert await redis_client.smembers(f"{CROSS_USER_SYMS_PREFIX}50") == set()

        # 2. AccountResetService.reset removes user 51 from all cross Redis sets post-commit
        await rt.core.account_reset_service.reset(51)
        assert await redis_client.smembers(CROSS_USERS_KEY) == set()
        assert await redis_client.smembers(f"{CROSS_SYM_PREFIX}BTCUSDT") == set()
        assert await redis_client.smembers(f"{CROSS_USER_SYMS_PREFIX}51") == set()
    finally:
        await rt.shutdown()


@pytest.mark.asyncio
async def test_scheduler_daily_jobs_use_configured_local_tz_not_os_tz() -> None:
    def _mock_svc(*methods: str) -> Any:
        obj = type("MockSvc", (), {})()
        for m in methods:
            setattr(obj, m, AsyncMock(return_value=None))
        return obj

    # 2026-11-27 16:05 UTC == 2026-11-28 00:05 Asia/Singapore
    utc_moment = datetime(2026, 11, 27, 16, 5, 0, tzinfo=UTC)

    snapshots = _mock_svc("snapshot_all")
    bankruptcy = _mock_svc("reset_bankrupt_users", "check_and_liquidate_all")
    margin = _mock_svc("accrue_daily_interest")

    sched = SimScheduler(
        tz_name="Asia/Singapore",
        cross_liquidation=_mock_svc("sweep_all"),
        futures_liquidation=_mock_svc("sweep_all"),
        trade_stream_consumer=_mock_svc("sweep", "open", "close"),
        futures_settlement=_mock_svc("execute_triggered_orders", "reconcile_limit_order_index"),
        trader_symbol_service=_mock_svc("refresh"),
        funding_rate_service=_mock_svc("settle_due"),
        prediction_service=_mock_svc("sweep_stuck_rounds"),
        crypto_order_service=_mock_svc("execute_triggered_orders", "reconcile_limit_order_index"),
        position_index=_mock_svc("reconcile_position_index"),
        snapshot_service=snapshots,
        trade_filters=_mock_svc("refresh_from_binance"),
        bankruptcy_service=bankruptcy,
        margin_service=margin,
        ws_relay=_mock_svc("start", "stop"),
        sim_monitor=type("MockMonitor", (), {"start": lambda self: None, "stop": AsyncMock()})(),
        prediction_consumer=_mock_svc("start", "stop"),
        match_price_consumer=_mock_svc("open", "close"),
        now_fn=lambda: utc_moment,
    )

    await sched.run_daily_asset_snapshot()
    await sched.run_reset_bankrupt_users()
    await sched.run_accrue_interest_and_check_bankruptcy()

    # SGT local date is 2026-11-28 -> yesterday is 2026-11-27 (not UTC yesterday 2026-11-26)
    snapshots.snapshot_all.assert_awaited_once_with(date(2026, 11, 27))
    bankruptcy.reset_bankrupt_users.assert_awaited_once_with(date(2026, 11, 28))
    margin.accrue_daily_interest.assert_awaited_once_with(date(2026, 11, 28))
    bankruptcy.check_and_liquidate_all.assert_awaited_once_with(date(2026, 11, 28))
