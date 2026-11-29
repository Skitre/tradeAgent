"""FastAPI route & schema contract tests for /api/futures/** (21), /internal/futures/** (19), and /internal/behavior/** (7)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from test_futures_harness import connect_real_redis, ephemeral_redis_server
from test_futures_trading_and_cross import build_stack, set_price

from wiib_common.auth import InternalApiMiddleware
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import register_exception_handlers
from wiib_common.redis_client import RedisClient
from wiib_common.schemas import CryptoPositionDTO, UserDTO
from wiib_sim.behavior import BehaviorDataService, classify_leverage_usage, create_behavior_router
from wiib_sim.futures import (
    FundingRateService,
    InternalOrderIdempotency,
    TraderSymbolService,
    create_futures_router,
    create_internal_futures_router,
)
from wiib_sim.futures.models import ForceOrderDTO


@pytest.fixture(scope="module")
def _redis_url() -> Iterator[str]:
    with ephemeral_redis_server() as url:
        yield url


@pytest_asyncio.fixture
async def real_redis(_redis_url: str) -> AsyncIterator[RedisClient]:
    async with connect_real_redis(_redis_url) as client:
        yield client


class _FakeKlineCache:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int, int | None]] = []

    async def futures_klines(
        self, symbol: str, interval: str, limit: int, end_time: int | None
    ) -> str | None:
        self.calls.append((symbol, interval, limit, end_time))
        return json.dumps([[1700000000000, "100", "110", "90", "105", "50", 1700000059999, "5000", 10, "25"]])


class _FakeUserAccountHook:
    def __init__(self, repo: Any) -> None:
        self.repo = repo
        self.deleted: list[str] = []

    async def get_user_portfolio(self, user_id: int) -> UserDTO:
        u = self.repo.users[user_id]
        return UserDTO(
            id=u.id,
            username=u.username,
            balance=u.balance,
            frozen_balance=u.frozen_balance,
            position_market_value=Decimal("250.00"),
            margin_loan_principal=Decimal("0"),
            margin_interest_accrued=Decimal("0"),
            total_assets=u.balance + u.frozen_balance + Decimal("250.00"),
            profit=Decimal("250.00"),
            profit_pct=Decimal("2.50"),
        )

    async def futures_equity(self, user_id: int, balance: Decimal, frozen_balance: Decimal) -> Decimal:
        return balance + frozen_balance

    async def ensure_quant_account(self, username: str, initial_balance: Decimal) -> dict[str, Any]:
        # Match concrete `UserService.ensure_quant_account` returning a user row Mapping (`id`, `balance`, ...)
        for u in self.repo.users.values():
            if u.username == username:
                return {"id": u.id, "username": u.username, "balance": u.balance, "frozen_balance": u.frozen_balance}
        uid = max(self.repo.users.keys(), default=0) + 1
        self.repo.add_user(uid, initial_balance, username=username)
        return {"id": uid, "username": username, "balance": initial_balance, "frozen_balance": Decimal("0")}

    async def delete_quant_account(self, username: str) -> None:
        self.deleted.append(username)


class _FakeBehaviorDb:
    """Minimal Database fake implementing fetchrow/fetch/fetchval for all 7 behavior queries."""

    def __init__(self, existing_user_ids: set[int]) -> None:
        self.existing = existing_user_ids

    async def fetchrow(self, query: str, *args: Any, conn: Any = None) -> dict[str, Any] | None:
        uid = int(args[0])
        if uid not in self.existing:
            return None
        return {
            "balance": Decimal("12000.00"),
            "frozen_balance": Decimal("100.00"),
            "bankrupt_count": 1,
            "is_bankrupt": False,
            "bankrupt_at": None,
            "created_at": datetime(2026, 1, 1, 12, 0, 0),
        }

    async def fetch(self, query: str, *args: Any, conn: Any = None) -> list[dict[str, Any]]:
        if "user_asset_snapshot" in query:
            return [
                {
                    "id": 1,
                    "user_id": int(args[0]),
                    "snapshot_date": date(2026, 11, 20),
                    "total_assets": Decimal("12100.00"),
                    "profit": Decimal("2100.00"),
                    "profit_pct": Decimal("21.0000"),
                    "bstock_profit": Decimal("100.00"),
                    "crypto_profit": Decimal("1500.00"),
                    "commodity_profit": Decimal("300.00"),
                    "prediction_profit": Decimal("200.00"),
                    "created_at": datetime(2026, 11, 20, 0, 0, 0),
                }
            ]
        if "SUM(COALESCE(realized_pnl" in query and "GROUP BY symbol" in query:
            return [
                {"symbol": "BTCUSDT", "amount": Decimal("500.00")},
                {"symbol": "XAUUSDT", "amount": Decimal("120.00")},
                {"symbol": "SNDKUSDT", "amount": Decimal("-50.00")},
                {"symbol": "OLDCOINUSDT", "amount": Decimal("10.00")},
            ]
        if "COUNT(*) AS cnt" in query and "GROUP BY symbol" in query:
            return [
                {"symbol": "BTCUSDT", "cnt": 4},
                {"symbol": "XAUUSDT", "cnt": 2},
                {"symbol": "SNDKUSDT", "cnt": 1},
            ]
        return []

    async def fetchval(self, query: str, *args: Any, conn: Any = None) -> Any:
        if "crypto_order" in query and "NOT IN (SELECT symbol FROM bstock)" in query:
            if "order_side = 'BUY'" in query:
                return Decimal("3000.00")
            if "order_side = 'SELL'" in query:
                return Decimal("3400.00")
            if "AVG(leverage)" in query:
                return Decimal("3.5")
        if "crypto_order" in query and "IN (SELECT symbol FROM bstock)" in query:
            if "order_side = 'BUY'" in query:
                return Decimal("1000.00")
            if "order_side = 'SELL'" in query:
                return Decimal("1100.00")
        if "futures_order" in query:
            if "SUM(COALESCE(realized_pnl" in query:
                return Decimal("580.00")
            if "COUNT(*)" in query:
                return 7
            if "long_count" in query:
                return "LONG"
            if "AVG(leverage)" in query:
                return Decimal("15.0")
        if "futures_position" in query:
            if "stop_losses IS NOT NULL" in query:
                return Decimal("0.75")
            if "status = 'LIQUIDATED'" in query:
                return 1
        if "prediction_bet" in query:
            if "COUNT(*)" in query:
                return 12
            if "SUM(COALESCE(payout" in query:
                return Decimal("88.50")
            if "100.0 * SUM" in query:
                return Decimal("58.33")
            if "up_count" in query:
                return "UP"
        return 0


class _FakeBehaviorDeps:
    def __init__(self, hook: _FakeUserAccountHook) -> None:
        self._hook = hook

    async def get_user_portfolio(self, user_id: int) -> UserDTO:
        return await self._hook.get_user_portfolio(user_id)

    async def get_crypto_positions(self, user_id: int) -> list[CryptoPositionDTO]:
        return [
            CryptoPositionDTO(id=1, user_id=user_id, symbol="BTCUSDT", quantity=Decimal("0.1"), avg_cost=Decimal("60000")),
            CryptoPositionDTO(id=2, user_id=user_id, symbol="NVDABUSDT", quantity=Decimal("5"), avg_cost=Decimal("120")),
        ]

    async def is_bstock_symbol(self, symbol: str) -> bool:
        return symbol == "NVDABUSDT"


def _build_test_app(redis: RedisClient) -> tuple[FastAPI, Any]:
    st = build_stack(redis)
    st.repo.add_user(1, Decimal("50000.00"), username="alice")
    st.repo.force_orders.append(
        ForceOrderDTO(
            id=101,
            symbol="BTCUSDT",
            side="SELL",
            price=Decimal("95000"),
            avg_price=Decimal("94990"),
            quantity=Decimal("0.5"),
            amount=Decimal("47495.00"),
            trade_time=datetime(2026, 11, 27, 10, 0, 0),
        )
    )
    account_hook = _FakeUserAccountHook(st.repo)
    trader_syms = TraderSymbolService(redis, st.repo)
    funding = FundingRateService(None, st.cache, st.repo, st.settlement)  # type: ignore[arg-type]
    idem = InternalOrderIdempotency(redis)

    app = FastAPI()
    register_exception_handlers(app)
    app.add_middleware(InternalApiMiddleware, internal_api_token="secret-token")

    kline_cache = _FakeKlineCache()
    app.state.test_kline_cache = kline_cache
    app.include_router(
        create_futures_router(
            trading_service=st.trading,
            margin_service=st.margin,
            query_service=st.query,
            risk_service=st.risk,
            cross_margin=st.cross_margin,
            funding_service=funding,
            bracket_registry=st.brackets,
            kline_cache=kline_cache,
        )
    )
    app.include_router(
        create_internal_futures_router(
            repo=st.repo,
            trading_service=st.trading,
            margin_service=st.margin,
            query_service=st.query,
            risk_service=st.risk,
            cross_margin=st.cross_margin,
            idempotency=idem,
            trader_symbol_service=trader_syms,
            bracket_registry=st.brackets,
            cache=st.cache,
            user_account_hook=account_hook,
        )
    )
    behavior_svc = BehaviorDataService(
        db=_FakeBehaviorDb({1}),  # type: ignore[arg-type]
        deps=_FakeBehaviorDeps(account_hook),
    )
    app.include_router(create_behavior_router(behavior_svc))
    return app, st


class TestPublicAndInternalFuturesRoutes:
    @pytest.mark.asyncio
    async def test_all_21_public_futures_endpoints(self, real_redis: RedisClient) -> None:
        app, st = _build_test_app(real_redis)
        await set_price(st, "BTCUSDT", Decimal("100000"))
        await st.cache.put_funding_rate("BTCUSDT", Decimal("0.0001"), 1700028800000, 1700000000000)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r_brackets = await client.get("/api/futures/brackets")
            assert r_brackets.status_code == 200 and r_brackets.json()["code"] == 0
            assert len(r_brackets.json()["data"]) == 16

            r_fr = await client.get("/api/futures/funding-rate", params={"symbol": "BTCUSDT"})
            assert r_fr.json()["data"]["rate"] == 0.0001

            r_klines = await client.get("/api/futures/klines", params={"symbol": "BTCUSDT"})
            assert r_klines.status_code == 200
            raw_k = r_klines.json()
            assert isinstance(raw_k, list) and len(raw_k[0]) == 10
            assert app.state.test_kline_cache.calls[-1] == ("BTCUSDT", "1m", 500, None)

            # Historical /klines with endTime works directly (single-user local mode, no login guard)
            r_klines_hist = await client.get(
                "/api/futures/klines", params={"symbol": "BTCUSDT", "endTime": 1700000000000}
            )
            assert isinstance(r_klines_hist.json(), list)
            assert app.state.test_kline_cache.calls[-1] == ("BTCUSDT", "1m", 500, 1700000000000)

            assert (await client.get("/api/futures/force-orders")).json()["data"]["total"] == 1
            assert (await client.get("/api/futures/force-orders/latest")).json()["data"]["id"] == 101
            assert (await client.get("/api/futures/live")).json()["code"] == 0

            # Trade filters work directly in single-user mode
            r_tf = await client.get("/api/futures/trade-filters")
            assert "BTCUSDT" in r_tf.json()["data"]["futures"]
            assert "NVDABUSDT" in r_tf.json()["data"]["spot"]

            # Public /open rejects non-configured dynamic symbol with 1602
            r_bad_sym = await client.post(
                "/api/futures/open",
                json={"symbol": "WIFUSDT", "side": "LONG", "quantity": 10, "leverage": 5, "orderType": "MARKET"},
            )
            assert r_bad_sym.json()["code"] == ErrorCode.CRYPTO_SYMBOL_INVALID.code

            # Open isolated LONG, set SL & TP, add/reduce margin, adjust leverage, list positions & orders
            r_open = await client.post(
                "/api/futures/open",
                json={
                    "symbol": "BTCUSDT",
                    "side": "LONG",
                    "marginMode": "ISOLATED",
                    "quantity": 0.1,
                    "leverage": 10,
                    "orderType": "MARKET",
                },
            )
            assert r_open.json()["code"] == 0
            pos_id = r_open.json()["data"]["positionId"]

            assert (
                await client.post(
                    "/api/futures/stop-loss",
                    json={"positionId": pos_id, "stopLosses": [{"price": 95000}]},
                )
            ).json()["code"] == 0
            assert (
                await client.post(
                    "/api/futures/take-profit",
                    json={"positionId": pos_id, "takeProfits": [{"price": 110000, "quantity": 0.1}]},
                )
            ).json()["code"] == 0
            assert (
                await client.post("/api/futures/margin", json={"positionId": pos_id, "amount": 200})
            ).json()["code"] == 0
            assert (
                await client.post("/api/futures/margin/reduce", json={"positionId": pos_id, "amount": 100})
            ).json()["code"] == 0
            assert (
                await client.post("/api/futures/leverage", json={"symbol": "BTCUSDT", "leverage": 20})
            ).json()["code"] == 0

            r_ca = await client.get("/api/futures/cross-account")
            assert set(r_ca.json()["data"].keys()) == {
                "balance", "unrealizedPnl", "equity", "available",
                "usedMargin", "pendingReserved", "maintenanceMargin", "positionCount",
            }
            assert len((await client.get("/api/futures/positions")).json()["data"]) == 1
            assert (await client.get("/api/futures/orders")).json()["data"]["total"] >= 1
            # /live strips userId
            live_data = (await client.get("/api/futures/live")).json()["data"]
            assert live_data and live_data[0]["userId"] is None

            # Resting limit + cancel
            r_lim = await client.post(
                "/api/futures/open",
                json={
                    "symbol": "BTCUSDT",
                    "side": "LONG",
                    "marginMode": "ISOLATED",
                    "quantity": 0.1,
                    "leverage": 20,
                    "orderType": "LIMIT",
                    "limitPrice": 90000,
                },
            )
            lim_id = r_lim.json()["data"]["orderId"]
            assert (await client.post(f"/api/futures/cancel/{lim_id}")).json()["data"]["status"] == "CANCELLED"

            # Reverse + close + close-all + position-history
            r_rev = await client.post(f"/api/futures/reverse/{pos_id}")
            assert r_rev.json()["code"] == 0 and r_rev.json()["data"]["opened"] is not None
            new_pos_id = r_rev.json()["data"]["opened"]["positionId"]

            # Close with quantity=None (full close)
            r_close = await client.post(
                "/api/futures/close",
                json={"positionId": new_pos_id, "quantity": None, "orderType": "MARKET"},
            )
            assert r_close.json()["code"] == 0
            assert (await client.post("/api/futures/close-all")).json()["data"]["closedCount"] == 0
            assert (await client.get("/api/futures/position-history")).json()["data"]["total"] == 2

    @pytest.mark.asyncio
    async def test_all_19_internal_futures_endpoints_and_wiib_alpha_compat(self, real_redis: RedisClient) -> None:
        app, st = _build_test_app(real_redis)
        await set_price(st, "WIFUSDT", Decimal("2.5"))
        hdr = {"X-Internal-Token": "secret-token"}

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # Missing token -> HTTP 401 plain text
            unauth = await client.post("/internal/futures/watch", json=["WIFUSDT"])
            assert unauth.status_code == 401 and unauth.text == "internal api unauthorized"

            # ensure-account (idempotent)
            r_acc = await client.post(
                "/internal/futures/ensure-account",
                headers=hdr,
                params={"username": "quant-factor", "initialBalance": "10000"},
            )
            assert r_acc.json()["code"] == 0
            uid = r_acc.json()["data"]["userId"]

            # watch & brackets (dynamic USDT perp gets DEFAULT_BRACKETS; unknown omitted)
            assert (await client.post("/internal/futures/watch", headers=hdr, json=["WIFUSDT"])).json()["code"] == 0
            r_br = await client.get(
                "/internal/futures/brackets",
                headers=hdr,
                params={"symbols": ["BTCUSDT", "WIFUSDT", "INVALID"]},
            )
            br_data = r_br.json()["data"]
            assert set(br_data.keys()) == {"BTCUSDT", "WIFUSDT"}
            assert br_data["WIFUSDT"][0]["maxLeverage"] == 10

            # open dynamic WIFUSDT with clientRequestId (wiib-alpha parity) & verify replay
            open_body = {
                "symbol": "WIFUSDT",
                "side": "LONG",
                "marginMode": "CROSS",
                "leverage": 5,
                "orderType": "MARKET",
                "quantity": 100,
                "clientRequestId": "ft-20261127-WIFUSDT-3",
                "groupId": "g-alpha",
            }
            r_o1 = await client.post(f"/internal/futures/{uid}/open", headers=hdr, json=open_body)
            r_o2 = await client.post(f"/internal/futures/{uid}/open", headers=hdr, json=open_body)
            assert r_o1.json()["data"]["orderId"] == r_o2.json()["data"]["orderId"]
            pos_id = r_o1.json()["data"]["positionId"]
            order_id = r_o1.json()["data"]["orderId"]

            # balance, positions, order, group orders, leverage, sl, tp
            r_bal = await client.get(f"/internal/futures/{uid}/balance", headers=hdr)
            assert set(r_bal.json()["data"].keys()) == {"userId", "balance", "frozenBalance", "available", "equity"}
            assert len((await client.get(f"/internal/futures/{uid}/positions", headers=hdr)).json()["data"]) == 1
            assert (await client.get(f"/internal/futures/{uid}/order/{order_id}", headers=hdr)).json()["data"]["orderId"] == order_id
            assert len((await client.get(f"/internal/futures/{uid}/orders", headers=hdr, params={"groupId": "g-alpha"})).json()["data"]) == 1

            assert (
                await client.post(f"/internal/futures/{uid}/leverage", headers=hdr, json={"symbol": "WIFUSDT", "leverage": 3})
            ).json()["code"] == 0
            assert (
                await client.post(f"/internal/futures/{uid}/stop-loss", headers=hdr, json={"positionId": pos_id, "stopLosses": [{"price": 2.0}]})
            ).json()["code"] == 0
            assert (
                await client.post(
                    f"/internal/futures/{uid}/take-profit",
                    headers=hdr,
                    json={"positionId": pos_id, "takeProfits": [{"price": 3.0, "quantity": 100}]},
                )
            ).json()["code"] == 0

            # Resting limit + pending-orders + order protection + cancel
            r_lim = await client.post(
                f"/internal/futures/{uid}/open",
                headers=hdr,
                json={
                    "symbol": "WIFUSDT",
                    "side": "LONG",
                    "marginMode": "CROSS",
                    "leverage": 3,
                    "orderType": "LIMIT",
                    "limitPrice": 2.0,
                    "quantity": 50,
                },
            )
            lim_id = r_lim.json()["data"]["orderId"]
            assert len((await client.get(f"/internal/futures/{uid}/pending-orders", headers=hdr)).json()["data"]) == 1
            assert (
                await client.post(
                    f"/internal/futures/{uid}/order/{lim_id}/protection",
                    headers=hdr,
                    json={"stopLosses": [{"price": 1.8, "quantity": 50}]},
                )
            ).json()["code"] == 0
            assert (await client.post(f"/internal/futures/{uid}/cancel/{lim_id}", headers=hdr)).json()["data"]["status"] == "CANCELLED"

            # Close with quantity=None (wiib-alpha full close!), closed-positions, ledger, position-history, delete-account
            r_cl = await client.post(
                f"/internal/futures/{uid}/close",
                headers=hdr,
                json={"positionId": pos_id, "orderType": "MARKET", "quantity": None, "clientRequestId": "ft-close-1"},
            )
            assert r_cl.json()["code"] == 0
            assert len((await client.get(f"/internal/futures/{uid}/closed-positions", headers=hdr)).json()["data"]) == 1
            assert len((await client.get(f"/internal/futures/{uid}/ledger", headers=hdr)).json()["data"]) >= 1
            assert (await client.get(f"/internal/futures/{uid}/position-history", headers=hdr)).json()["data"]["total"] == 1
            assert (
                await client.post("/internal/futures/delete-account", headers=hdr, params={"username": "quant-factor"})
            ).json()["code"] == 0

    def test_unpack_ensure_account_variants(self) -> None:
        from types import SimpleNamespace

        from wiib_sim.futures.routes import _unpack_ensure_account

        assert _unpack_ensure_account({"id": 7, "balance": Decimal("10000.00")}) == (7, Decimal("10000.00"))
        assert _unpack_ensure_account({"user_id": 8, "balance": "5000"}) == (8, Decimal("5000"))
        assert _unpack_ensure_account((9, Decimal("2500"))) == (9, Decimal("2500"))
        assert _unpack_ensure_account(SimpleNamespace(id=10, balance=Decimal("1234.56"))) == (10, Decimal("1234.56"))
        assert _unpack_ensure_account(SimpleNamespace(user_id=11, balance=Decimal("99"))) == (11, Decimal("99"))


class TestBehaviorDataRoutes:
    @pytest.mark.asyncio
    async def test_all_7_behavior_endpoints_raw_json_and_missing_user(self, real_redis: RedisClient) -> None:
        app, _ = _build_test_app(real_redis)
        hdr = {"X-Internal-Token": "secret-token"}

        assert classify_leverage_usage(None) == "NONE"
        assert classify_leverage_usage(Decimal("1")) == "NONE"
        assert classify_leverage_usage(Decimal("2")) == "LOW"
        assert classify_leverage_usage(Decimal("5")) == "MEDIUM"
        assert classify_leverage_usage(Decimal("5.1")) == "HIGH"

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # 1. user-profile (found vs missing literal "用户不存在")
            r_missing = await client.get("/internal/behavior/999/user-profile", headers=hdr)
            assert r_missing.status_code == 200 and r_missing.text == "用户不存在"

            r_prof = await client.get("/internal/behavior/1/user-profile", headers=hdr)
            prof = json.loads(r_prof.text)
            assert set(prof.keys()) == {"balance", "frozenBalance", "bankruptCount", "isBankrupt", "bankruptAt", "createdAt"}
            assert prof["balance"] == 12000.0

            # 2. portfolio-summary
            r_port = await client.get("/internal/behavior/1/portfolio-summary", headers=hdr)
            port = json.loads(r_port.text)
            assert set(port.keys()) == {
                "totalAssets", "balance", "frozenBalance", "positionMarketValue",
                "marginLoanPrincipal", "marginInterestAccrued", "profit", "profitPct",
            }

            # 3. asset-snapshots
            r_snap = await client.get("/internal/behavior/1/asset-snapshots", headers=hdr)
            snaps = json.loads(r_snap.text)
            assert isinstance(snaps, list) and len(snaps) == 1 and snaps[0]["snapshotDate"] == "2026-11-20"

            # 4. crypto-stats (excludes bStock!)
            r_cs = await client.get("/internal/behavior/1/crypto-stats", headers=hdr)
            cs = json.loads(r_cs.text)
            assert cs == {
                "totalBuyAmount": 3000.0,
                "totalSellAmount": 3400.0,
                "positionCount": 1,
                "avgLeverage": 3.5,
                "leverageUsage": "MEDIUM",
            }

            # 5. bstock-stats (bStock only!)
            r_bs = await client.get("/internal/behavior/1/bstock-stats", headers=hdr)
            bs = json.loads(r_bs.text)
            assert bs == {"positionCount": 1, "totalBuyAmount": 1000.0, "totalSellAmount": 1100.0}

            # 6. futures-stats (with 3-bucket byCategory)
            r_fs = await client.get("/internal/behavior/1/futures-stats", headers=hdr)
            fs = json.loads(r_fs.text)
            assert fs["realizedPnl"] == 580.0
            assert fs["direction"] == "LONG"
            assert fs["liquidationCount"] == 1
            assert fs["byCategory"] == {
                "crypto": {"realizedPnl": 510.0, "orderCount": 4},
                "commodity": {"realizedPnl": 120.0, "orderCount": 2},
                "tradfi": {"realizedPnl": -50.0, "orderCount": 1},
            }

            # 7. prediction-stats
            r_ps = await client.get("/internal/behavior/1/prediction-stats", headers=hdr)
            ps = json.loads(r_ps.text)
            assert ps == {
                "frequency": 12,
                "netProfit": 88.5,
                "winRate": 58.33,
                "directionPreference": "UP",
            }
