"""FastAPI route tests covering all 21 non-whale quant endpoints, auth rules, and camelCase envelopes."""

from __future__ import annotations

import time
from decimal import Decimal
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from wiib_common.auth import get_current_user_id
from wiib_common.exceptions import register_exception_handlers
from wiib_common.i18n import RequestLangMiddleware
from wiib_common.market import KlineBar
from wiib_common.schemas import FuturesOrderResponse, FuturesPositionDTO
from wiib_quant.backtest import BacktestOrchestrator, BacktestTaskService
from wiib_quant.research import ResearchEvalService
from wiib_quant.routes import QuantServices, get_quant_routers
from wiib_quant.strategy import (
    BASE_INTERVAL_MILLIS,
    StrategyAccountRegistry,
    StrategyAccountService,
    StrategyRuntime,
    StrategySignalRecorder,
    TestnetAccountInfo,
    TestnetIncomeRecord,
    TestnetMonitorService,
    TestnetOrderResponse,
    TestnetPositionRisk,
    TestnetSimpleAck,
    TestnetUserTrade,
    default_live_strategies,
)


class _RouteKlineStore:
    DEFAULT_INTERVAL = "5m"
    DEFAULT_BAR_MILLIS = 300_000

    def __init__(self) -> None:
        now = (int(time.time() * 1000) // BASE_INTERVAL_MILLIS) * BASE_INTERVAL_MILLIS
        # Provide 3000 contiguous 5m bars (~10.4 days) so FIBO 201h warmup + trading range succeed
        start = now - 3000 * BASE_INTERVAL_MILLIS
        self.bars: list[KlineBar] = []
        for i in range(3000):
            ot = start + i * BASE_INTERVAL_MILLIS
            px = Decimal("50000") + Decimal(i % 20)
            self.bars.append(KlineBar(ot, ot + BASE_INTERVAL_MILLIS - 1, px, px + 5, px - 5, px + 1, Decimal("10")))
        self.backfilled_calls: list[tuple[str, int, int]] = []

    async def load(self, symbol: str, interval: str, from_ms: int, to_ms: int) -> list[KlineBar]:
        if symbol != "BTCUSDT":
            return []
        return [b for b in self.bars if from_ms <= b.open_time < to_ms]

    async def earliest_open_time(self, symbol: str, interval: str = "5m") -> int | None:
        return self.bars[0].open_time if symbol == "BTCUSDT" else None

    async def latest_open_time(self, symbol: str, interval: str = "5m") -> int | None:
        return self.bars[-1].open_time if symbol == "BTCUSDT" else None

    async def latest_close_time(self, symbol: str, interval: str = "5m") -> int | None:
        return self.bars[-1].close_time if symbol == "BTCUSDT" else None

    async def backfill(self, symbol: str, from_ms: int, to_ms: int) -> int:
        self.backfilled_calls.append((symbol, from_ms, to_ms))
        return 42

    async def backfill_missing(self, symbol: str, from_ms: int, to_ms: int) -> int:
        return 0


class _RouteSimClient:
    def __init__(self) -> None:
        self.closed_ids: list[int] = []
        self.open_pos = FuturesPositionDTO(
            id=77,
            user_id=101,
            symbol="BTCUSDT",
            side="LONG",
            leverage=5,
            quantity=Decimal("0.1"),
            entry_price=Decimal("50000"),
            margin=Decimal("1000"),
            unrealized_pnl=Decimal("25"),
            status="OPEN",
        )

    async def ensure_account(self, username: str, initial_balance: Decimal) -> int:
        return {"quant-FIBO": 101, "quant-SQZMOM": 102, "quant-TURTLE": 103}.get(username, 199)

    async def get_balance_detail(self, user_id: int) -> dict[str, Any]:
        return {"balance": "10000", "equity": "10025"}

    async def get_equity(self, user_id: int) -> Decimal:
        return Decimal("10025")

    async def get_positions(self, user_id: int, symbol: str | None = None) -> list[FuturesPositionDTO]:
        return [self.open_pos] if user_id == 101 and self.open_pos.status == "OPEN" else []

    async def get_all_positions(self, user_id: int) -> list[FuturesPositionDTO]:
        return await self.get_positions(user_id, None)

    async def get_closed_positions(self, user_id: int, limit: int = 200) -> list[FuturesPositionDTO]:
        return [
            FuturesPositionDTO(
                id=55,
                user_id=user_id,
                symbol="BTCUSDT",
                side="LONG",
                leverage=5,
                quantity=Decimal("0.1"),
                entry_price=Decimal("49000"),
                margin=Decimal("980"),
                closed_pnl=Decimal("150"),
                status="CLOSED",
            )
        ]

    async def get_pending_orders(self, user_id: int, symbol: str | None = None) -> list[FuturesOrderResponse]:
        return []

    async def get_order(self, user_id: int, order_id: int) -> FuturesOrderResponse:
        raise KeyError(order_id)

    async def open_position(self, user_id: int, req: Any) -> FuturesOrderResponse:
        raise NotImplementedError

    async def close_position(self, user_id: int, req: Any) -> FuturesOrderResponse:
        self.closed_ids.append(req.position_id)
        self.open_pos.status = "CLOSED"
        return FuturesOrderResponse(
            order_id=1,
            position_id=req.position_id,
            symbol="BTCUSDT",
            order_side="CLOSE_LONG",
            order_type="MARKET",
            quantity=req.quantity,
            leverage=5,
            status="FILLED",
        )

    async def cancel_order(self, user_id: int, order_id: int) -> FuturesOrderResponse:
        raise NotImplementedError


class _RouteTestnetClient:
    def __init__(self) -> None:
        self.symbols = ["BTCUSDT", "ETHUSDT"]
        self.placed_orders: list[Any] = []
        self.leverages: list[tuple[str, int]] = []
        self.pos_amt = Decimal("0.2")

    async def get_account(self) -> TestnetAccountInfo:
        return TestnetAccountInfo(
            total_wallet_balance=Decimal("5000"),
            total_margin_balance=Decimal("5050"),
            total_unrealized_profit=Decimal("50"),
            available_balance=Decimal("4800"),
        )

    async def get_position_risk(self, symbol: str | None = None) -> list[TestnetPositionRisk]:
        return [
            TestnetPositionRisk(
                symbol="BTCUSDT",
                position_amt=self.pos_amt,
                entry_price=Decimal("50000"),
                mark_price=Decimal("50250"),
                un_realized_profit=Decimal("50"),
                liquidation_price=Decimal("40000"),
            )
        ]

    async def get_open_orders(self, symbol: str) -> list[TestnetOrderResponse]:
        if symbol != "BTCUSDT":
            return []
        return [
            TestnetOrderResponse(
                symbol="BTCUSDT",
                order_id=11,
                client_order_id="FIBO-BTCUSDT-1",
                side="BUY",
                type="LIMIT",
                price=Decimal("49500"),
                orig_qty=Decimal("0.01"),
                status="NEW",
                time=1_700_000_000_000,
            )
        ]

    async def set_leverage(self, symbol: str, leverage: int) -> dict[str, Any]:
        self.leverages.append((symbol, leverage))
        return {"leverage": leverage}

    async def place_order(self, req: Any) -> TestnetOrderResponse:
        self.placed_orders.append(req)
        return TestnetOrderResponse(
            symbol=req.symbol,
            order_id=200 + len(self.placed_orders),
            side=req.side,
            type=req.type,
            price=req.price,
            orig_qty=req.quantity,
            status="FILLED" if req.type == "MARKET" else "NEW",
        )

    async def cancel_order(self, symbol: str, order_id: int | None = None, orig_client_order_id: str | None = None) -> TestnetOrderResponse:
        return TestnetOrderResponse(symbol=symbol, order_id=order_id, status="CANCELED")

    async def query_order(self, symbol: str, order_id: int | None = None, orig_client_order_id: str | None = None) -> TestnetOrderResponse:
        return TestnetOrderResponse(symbol=symbol, order_id=order_id, status="NEW")

    async def cancel_all_open_orders(self, symbol: str) -> TestnetSimpleAck:
        return TestnetSimpleAck(code=200, msg=f"cancelled {symbol}")

    async def get_user_trades(self, symbol: str, start_time: int | None = None, end_time: int | None = None, from_id: int | None = None, limit: int = 1000) -> list[TestnetUserTrade]:
        if symbol != "BTCUSDT":
            return []
        return [TestnetUserTrade(symbol="BTCUSDT", id=1, side="BUY", price=Decimal("50000"), qty=Decimal("0.01"), time=start_time or 1)]

    async def get_all_orders(self, symbol: str, start_time: int | None = None, end_time: int | None = None, order_id: int | None = None, limit: int = 1000) -> list[TestnetOrderResponse]:
        if symbol != "BTCUSDT":
            return []
        t0 = start_time or 1_700_000_000_000
        return [
            TestnetOrderResponse(
                symbol="BTCUSDT",
                order_id=1,
                client_order_id="FIBO-BTCUSDT-1",
                type="LIMIT",
                price=Decimal("50000"),
                avg_price=Decimal("50000"),
                status="FILLED",
                time=t0,
                update_time=t0 + 60_000,
            ),
            TestnetOrderResponse(
                symbol="BTCUSDT",
                order_id=2,
                client_order_id="FIBO-BTCUSDT-2",
                type="LIMIT",
                price=Decimal("49000"),
                status="EXPIRED",
                time=t0,
                update_time=t0 + 300_000,
            ),
        ]

    async def get_income(self, symbol: str | None = None, income_type: str | None = None, start_time: int | None = None, end_time: int | None = None, limit: int = 1000) -> list[TestnetIncomeRecord]:
        if symbol and symbol != "BTCUSDT":
            return []
        t0 = start_time or 1_704_067_200_000
        return [
            TestnetIncomeRecord(symbol="BTCUSDT", income_type="REALIZED_PNL", income=Decimal("120"), time=t0),
            TestnetIncomeRecord(symbol="BTCUSDT", income_type="COMMISSION", income=Decimal("-5"), time=t0 + 1000),
            TestnetIncomeRecord(symbol="BTCUSDT", income_type="TRANSFER", income=Decimal("5000"), time=t0 + 2000),
        ]


def _build_test_app() -> tuple[FastAPI, _RouteKlineStore, _RouteSimClient, _RouteTestnetClient]:
    app = FastAPI()
    app.add_middleware(RequestLangMiddleware)
    register_exception_handlers(app)

    store = _RouteKlineStore()
    orch = BacktestOrchestrator(store)
    task_service = BacktestTaskService(orch)
    sim_client = _RouteSimClient()
    strategies = default_live_strategies()
    registry = StrategyAccountRegistry(sim_client, strategies)
    account_service = StrategyAccountService(sim_client, registry, strategies)
    runtime = StrategyRuntime(
        strategies=strategies,
        kline_history_store=store,
        recorder=StrategySignalRecorder(None),
        force_order_service=None,
        execution_service=None,
        enabled=True,
        enabled_ids="FIBO,SQZMOM,TURTLE",
    )
    testnet_client = _RouteTestnetClient()
    testnet_monitor = TestnetMonitorService(testnet_client, execution_target="sim")
    research_eval = ResearchEvalService(store, write_artifacts=False)

    services = QuantServices(
        task_service=task_service,
        kline_history_store=store,
        orchestrator=orch,
        strategy_account_service=account_service,
        strategy_runtime=runtime,
        testnet_monitor_service=testnet_monitor,
        testnet_client=testnet_client,
        research_eval_service=research_eval,
    )
    for router in get_quant_routers(services):
        app.include_router(router)
    return app, store, sim_client, testnet_client


def test_all_21_quant_routes_mounted_and_working() -> None:
    app, store, sim_client, testnet_client = _build_test_app()

    # Verify exact 21 non-whale routes registered in OpenAPI schema
    openapi_paths = app.openapi()["paths"]
    endpoint_count = sum(len(methods) for path, methods in openapi_paths.items() if path.startswith("/api/"))
    assert endpoint_count == 21

    en_hdr = {"X-Lang": "en"}

    with TestClient(app) as client:
        # ---- 1. /api/ai/backtest/** (7 endpoints, single-user local mode) ----
        cov = client.get("/api/ai/backtest/history/coverage", headers=en_hdr)
        assert cov.status_code == 200 and cov.json()["code"] == 0
        assert cov.json()["data"][0]["symbol"] == "BTCUSDT"

        from_ms = store.bars[-100].open_time
        to_ms = store.bars[-1].close_time + 1

        hk = client.get(
            f"/api/ai/backtest/history/klines?symbol=BTCUSDT&fromMs={from_ms}&toMs={to_ms}",
            headers=en_hdr,
        )
        assert hk.status_code == 200 and hk.json()["code"] == 0
        assert hk.json()["data"]["total"] == 100

        # Validation error: unsupported symbol
        bad_sym = client.post(
            "/api/ai/backtest/run",
            headers=en_hdr,
            json={"strategyId": "FIBO", "symbol": "SOLUSDT", "fromMs": from_ms, "toMs": to_ms},
        )
        assert bad_sym.json()["code"] == 500

        # Valid submit + poll status, events, klines, result
        run_resp = client.post(
            "/api/ai/backtest/run",
            headers=en_hdr,
            json={"strategyId": "FIBO", "symbol": "BTCUSDT", "fromMs": from_ms, "toMs": to_ms, "leverage": 5},
        )
        assert run_resp.json()["code"] == 0
        task_id = run_resp.json()["data"]["taskId"]

        # Poll briefly until DONE
        st_data: dict[str, Any] = {}
        for _ in range(50):
            st_resp = client.get(f"/api/ai/backtest/tasks/{task_id}/status", headers=en_hdr)
            st_data = st_resp.json()["data"]
            if st_data["state"] in ("DONE", "FAILED"):
                break
            time.sleep(0.02)
        assert st_data["state"] == "DONE"

        ev_resp = client.get(f"/api/ai/backtest/tasks/{task_id}/events?after=-1&limit=100", headers=en_hdr)
        assert ev_resp.json()["code"] == 0
        assert ev_resp.json()["data"]["events"][0]["type"] == "TASK_START"

        kl_resp = client.get(f"/api/ai/backtest/tasks/{task_id}/klines?offset=0&limit=50", headers=en_hdr)
        assert kl_resp.json()["code"] == 0
        assert len(kl_resp.json()["data"]["rows"]) == 50

        res_resp = client.get(f"/api/ai/backtest/tasks/{task_id}/result", headers=en_hdr)
        assert res_resp.json()["code"] == 0
        assert "summary" in res_resp.json()["data"]

        # ---- 2. /api/ai/strategies/** + /api/strategy-backtest/fibo (4 endpoints) ----
        ov = client.get("/api/ai/strategies/overview", headers=en_hdr)
        assert ov.json()["code"] == 0
        assert [row["strategyId"] for row in ov.json()["data"]] == ["FIBO", "SQZMOM", "TURTLE"]

        sigs = client.get("/api/ai/strategies/signals", headers=en_hdr)
        assert sigs.json()["code"] == 0
        assert isinstance(sigs.json()["data"], list)

        cl_ok = client.post("/api/ai/strategies/FIBO/close", headers=en_hdr, json={"positionId": 77})
        assert cl_ok.json()["code"] == 0
        assert sim_client.closed_ids == [77]

        # Sync FIBO backtest
        fibo_ok = client.post("/api/strategy-backtest/fibo?symbol=BTCUSDT&days=1&leverage=5", headers=en_hdr)
        assert fibo_ok.json()["code"] == 0
        assert fibo_ok.json()["data"]["strategy"] == "FIBO"
        assert "summary" in fibo_ok.json()["data"]

        # ---- 3. /api/testnet/** monitor (5 endpoints, local admin user_id == 1) ----
        t_ov = client.get("/api/testnet/overview", headers=en_hdr).json()
        assert t_ov["code"] == 0 and t_ov["data"]["executionTarget"] == "sim"
        assert len(t_ov["data"]["positions"]) == 1

        t_tr = client.get("/api/testnet/trades?symbol=BTCUSDT&days=7", headers=en_hdr).json()
        assert t_tr["code"] == 0 and len(t_tr["data"]) >= 1

        t_dg = client.get("/api/testnet/daily-grid?symbol=BTCUSDT&days=7", headers=en_hdr).json()
        assert t_dg["code"] == 0
        # TRANSFER excluded -> 120 - 5 = 115 net pnl, 1 REALIZED_PNL trade
        assert t_dg["data"][0]["pnl"] == 115.0 and t_dg["data"][0]["tradeCount"] == 1

        t_eq = client.get("/api/testnet/equity?symbol=BTCUSDT&days=7", headers=en_hdr).json()
        assert t_eq["code"] == 0 and t_eq["data"][-1]["cumPnl"] == 115.0

        t_fs = client.get("/api/testnet/fill-stats?symbol=BTCUSDT&days=7", headers=en_hdr).json()
        assert t_fs["code"] == 0
        assert t_fs["data"]["placed"] == 2
        assert t_fs["data"]["filled"] == 1
        assert t_fs["data"]["expired"] == 1
        assert t_fs["data"]["makerConfirmed"] == 1

        # ---- 4. /api/testnet/manual/** (3 endpoints, inline userId == 1 check) ----
        # Verify inline non-admin check still returns HTTP 200 code=500 (not 401/403)
        app.dependency_overrides[get_current_user_id] = lambda: 2
        try:
            non_admin_manual = client.post(
                "/api/testnet/manual/order",
                headers=en_hdr,
                json={"symbol": "BTCUSDT", "side": "BUY", "type": "MARKET", "quantity": 0.01},
            )
            assert non_admin_manual.status_code == 200
            assert non_admin_manual.json()["code"] == 500
            assert non_admin_manual.json()["msg"] == "Administrators only"
        finally:
            app.dependency_overrides.clear()

        # Single-user default (user_id == 1) works directly without auth headers
        ord_ok = client.post(
            "/api/testnet/manual/order",
            headers=en_hdr,
            json={
                "symbol": "BTCUSDT",
                "side": "BUY",
                "type": "LIMIT",
                "quantity": 0.01,
                "price": 49500,
                "leverage": 10,
            },
        ).json()
        assert ord_ok["code"] == 0
        assert testnet_client.leverages == [("BTCUSDT", 10)]
        assert testnet_client.placed_orders[-1].time_in_force == "GTC"

        close_ok = client.post("/api/testnet/manual/close?symbol=BTCUSDT", headers=en_hdr).json()
        assert close_ok["code"] == 0
        assert testnet_client.placed_orders[-1].reduce_only is True
        assert testnet_client.placed_orders[-1].side == "SELL"

        cancel_ok = client.post("/api/testnet/manual/cancel-all?symbol=BTCUSDT", headers=en_hdr).json()
        assert cancel_ok["code"] == 0 and cancel_ok["data"]["code"] == 200

        # ---- 5. /api/research/eval/** (2 endpoints) ----
        bf_ok = client.post("/api/research/eval/backfill?symbol=BTCUSDT&fromDays=30", headers=en_hdr).json()
        assert bf_ok["code"] == 0 and bf_ok["data"] == 42

        ev_run = client.post("/api/research/eval/run?symbol=BTCUSDT&horizonHours=12&fromDays=10", headers=en_hdr).json()
        assert ev_run["code"] == 0
        assert ev_run["data"]["symbol"] == "BTCUSDT"
        assert ev_run["data"]["horizonHours"] == 12
        assert len(ev_run["data"]["strategies"]) == 2
