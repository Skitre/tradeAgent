"""End-to-end integration tests binding quant-data (#25) and quant-strategy (#28) via QuantModule and mounting all 23 quant endpoints."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from wiib_common.auth import INTERNAL_TOKEN_HEADER, get_current_user_id
from wiib_common.config import Settings
from wiib_common.exceptions import register_exception_handlers
from wiib_common.i18n import RequestLangMiddleware
from wiib_common.market import BinanceRestClient, KlineBar, KlineHistoryStore
from wiib_quant import (
    BinanceFuturesTestnetClient,
    BinanceFuturesTestnetConfig,
    CryptoIndicatorCalculator,
    ForceOrderStore,
    IndicatorAdapter,
    QuantCoreForecaster,
    QuantModule,
    QuantModuleConfig,
    SimTradeClient,
    get_all_quant_routers,
)
from wiib_quant.clients.binance_testnet import (
    HEADER_API_KEY,
    AccountInfo,
    BinanceSigner,
    IncomeRecord,
    OrderResponse,
    PlaceOrderRequest,
    PositionRisk,
    SimpleAck,
    UserTrade,
)
from wiib_quant.clients.sim_client import SimBizException as ClientSimBizException
from wiib_quant.research import AdxAtrRegimeForecaster, ForecastHorizon, ResearchFeatures
from wiib_quant.strategy import (
    BASE_INTERVAL_MILLIS,
    BinanceFuturesTestnetClientProtocol,
    CryptoIndicatorCalculatorProtocol,
    FiboParams,
    FiboRetracementStrategy,
    ForceOrderServiceProtocol,
    KlineHistoryStoreProtocol,
    LiquidationCascadeLeg,
    SimExecutionService,
    SimOrderUnknownOutcome,
    SimTradeClientProtocol,
    StrategyAccountRegistry,
    StrategySignal,
    TestnetAccountInfo,
    TestnetIncomeRecord,
    TestnetOrderResponse,
    TestnetPlaceOrderRequest,
    TestnetPositionRisk,
    TestnetSimpleAck,
    TestnetUserTrade,
    TurtleParams,
    TurtleStrategy,
    resolve_testnet_symbols,
    sim_order_retry_send,
)
from wiib_quant.strategy.protocols import SimBizException as StrategySimBizException

# ==================== Offline Stubs for DB & Redis ====================


class _FakeRedis:
    """In-memory subset of RedisClient for offline integration tests."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.acked: list[tuple[str, str, tuple[str, ...]]] = []

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None, nx: bool = False) -> bool:
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def xack(self, stream: str, group: str, *record_ids: str) -> int:
        self.acked.append((stream, group, record_ids))
        return len(record_ids)

    async def xgroup_create(self, stream: str, group: str, id: str = "$", mkstream: bool = True) -> None:
        return None


class _FakeDatabase:
    """In-memory asyncpg-compatible Database stub serving kline_history, force_order, strategy_signal, and whale_snapshot."""

    def __init__(self, klines: list[KlineBar] | None = None) -> None:
        self.klines_by_symbol: dict[str, list[KlineBar]] = {"BTCUSDT": list(klines or [])}
        self.force_orders: list[dict[str, Any]] = []
        self.recorded_signals: list[tuple[Any, ...]] = []
        self.whale_snapshots: dict[str, dict[str, Any]] = {}

    async def execute(self, sql: str, *args: Any, conn: Any = None) -> str:
        norm = " ".join(sql.split()).upper()
        if "INSERT INTO STRATEGY_SIGNAL" in norm:
            self.recorded_signals.append(args)
            return "INSERT 0 1"
        return "OK 1"

    async def executemany(self, sql: str, args_seq: list[tuple[Any, ...]]) -> None:
        return None

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        norm = " ".join(sql.split()).upper()
        if "FROM KLINE_HISTORY" in norm:
            symbol, _iv, from_ms, to_ms = args[0], args[1], int(args[2]), int(args[3])
            bars = self.klines_by_symbol.get(symbol, [])
            return [
                {
                    "open_time": b.open_time,
                    "close_time": b.close_time,
                    "open": b.open,
                    "high": b.high,
                    "low": b.low,
                    "close": b.close,
                    "volume": b.volume,
                }
                for b in bars
                if from_ms <= b.open_time < to_ms
            ]
        if "FROM FORCE_ORDER" in norm:
            symbol = args[0]
            return [row for row in self.force_orders if row["symbol"] == symbol]
        return []

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        norm = " ".join(sql.split()).upper()
        if "FROM WHALE_SNAPSHOT" in norm:
            coin = args[0]
            return self.whale_snapshots.get(coin)
        return None

    async def fetchval(self, sql: str, *args: Any) -> Any:
        norm = " ".join(sql.split()).upper()
        if "FROM KLINE_HISTORY" in norm:
            symbol = args[0]
            bars = self.klines_by_symbol.get(symbol, [])
            if not bars:
                return None
            if "ORDER BY OPEN_TIME ASC" in norm:
                return bars[0].open_time
            if "SELECT CLOSE_TIME" in norm:
                return bars[-1].close_time
            return bars[-1].open_time
        return None


def _make_5m_bars(count: int, *, start_ms: int | None = None, base_price: float = 50000.0) -> list[KlineBar]:
    if start_ms is None:
        now = (int(time.time() * 1000) // BASE_INTERVAL_MILLIS) * BASE_INTERVAL_MILLIS
        start_ms = now - count * BASE_INTERVAL_MILLIS
    bars: list[KlineBar] = []
    for i in range(count):
        ot = start_ms + i * BASE_INTERVAL_MILLIS
        px = Decimal(str(base_price + (i % 30) * 5.0 + i * 0.5))
        bars.append(
            KlineBar(
                open_time=ot,
                close_time=ot + BASE_INTERVAL_MILLIS - 1,
                open=px,
                high=px + Decimal("12"),
                low=px - Decimal("10"),
                close=px + Decimal("3"),
                volume=Decimal("25"),
            )
        )
    return bars


# ==================== Mock Transports for Concrete Clients ====================


def _make_sim_mock_client(token: str = "secret-internal-token") -> tuple[SimTradeClient, dict[str, Any]]:
    """Build a concrete SimTradeClient wired to an in-memory httpx.MockTransport."""
    state: dict[str, Any] = {
        "accounts": {"quant-FIBO": 101, "quant-SQZMOM": 102, "quant-TURTLE": 103},
        "closed_ids": [],
        "opened_requests": [],
        "cancelled_order_ids": [],
        "open_pos_status": "OPEN",
        "next_order_id": 500,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get(INTERNAL_TOKEN_HEADER) == token
        path = request.url.path
        qs = parse_qs(urlparse(str(request.url)).query)

        if path == "/internal/futures/ensure-account":
            username = qs["username"][0]
            uid = state["accounts"].setdefault(username, 199)
            return httpx.Response(200, json={"code": 0, "msg": "ok", "data": {"userId": uid}})

        if path.endswith("/balance"):
            return httpx.Response(
                200,
                json={"code": 0, "msg": "ok", "data": {"balance": "10000.00", "equity": "10050.00"}},
            )

        if path.endswith("/positions"):
            uid = int(path.split("/")[3])
            if uid == 101 and state["open_pos_status"] == "OPEN":
                pos = [
                    {
                        "id": 77,
                        "userId": 101,
                        "symbol": "BTCUSDT",
                        "side": "LONG",
                        "leverage": 5,
                        "quantity": "0.1",
                        "entryPrice": "50000",
                        "margin": "1000",
                        "unrealizedPnl": "50",
                        "status": "OPEN",
                    }
                ]
            else:
                pos = []
            return httpx.Response(200, json={"code": 0, "msg": "ok", "data": pos})

        if path.endswith("/closed-positions"):
            uid = int(path.split("/")[3])
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "msg": "ok",
                    "data": [
                        {
                            "id": 55,
                            "userId": uid,
                            "symbol": "BTCUSDT",
                            "side": "LONG",
                            "leverage": 5,
                            "quantity": "0.1",
                            "entryPrice": "49000",
                            "margin": "980",
                            "closedPnl": "150",
                            "status": "CLOSED",
                        }
                    ],
                },
            )

        if path.endswith("/pending-orders"):
            return httpx.Response(200, json={"code": 0, "msg": "ok", "data": []})

        if path.endswith("/open"):
            body = json.loads(request.content.decode("utf-8"))
            state["opened_requests"].append(body)
            state["next_order_id"] += 1
            oid = state["next_order_id"]
            is_limit = body.get("orderType") == "LIMIT"
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "msg": "ok",
                    "data": {
                        "orderId": oid,
                        "positionId": None if is_limit else oid + 1000,
                        "symbol": body["symbol"],
                        "orderSide": f"OPEN_{body['side']}",
                        "orderType": body["orderType"],
                        "quantity": body["quantity"],
                        "filledPrice": None if is_limit else "110.5",
                        "leverage": body["leverage"],
                        "status": "PENDING" if is_limit else "FILLED",
                    },
                },
            )

        if path.endswith("/close"):
            body = json.loads(request.content.decode("utf-8"))
            state["closed_ids"].append(int(body["positionId"]))
            state["open_pos_status"] = "CLOSED"
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "msg": "ok",
                    "data": {
                        "orderId": 888,
                        "positionId": body["positionId"],
                        "symbol": "BTCUSDT",
                        "orderSide": "CLOSE_LONG",
                        "orderType": "MARKET",
                        "quantity": body["quantity"],
                        "leverage": 5,
                        "status": "FILLED",
                    },
                },
            )

        if "/cancel/" in path:
            oid = int(path.rsplit("/", 1)[1])
            state["cancelled_order_ids"].append(oid)
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "msg": "ok",
                    "data": {
                        "orderId": oid,
                        "symbol": "BTCUSDT",
                        "orderSide": "OPEN_LONG",
                        "orderType": "LIMIT",
                        "quantity": "0.1",
                        "leverage": 5,
                        "status": "CANCELLED",
                    },
                },
            )

        return httpx.Response(404, json={"code": 404, "msg": f"unhandled {path}"})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sim_client = SimTradeClient(base_url="http://sim.local", token=token, http_client=http_client)
    return sim_client, state


def _make_testnet_mock_client(
    api_key: str = "test-api-key",
    secret_key: str = "test-secret-key",
) -> tuple[BinanceFuturesTestnetClient, dict[str, Any]]:
    """Build a concrete BinanceFuturesTestnetClient wired to a signature-verifying httpx.MockTransport."""
    signer = BinanceSigner(secret_key)
    state: dict[str, Any] = {
        "placed_orders": [],
        "leverages": [],
        "cancelled_all": [],
        "pos_amt": "0.250",
        "query_status": "NEW",
        "verified_signatures": 0,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get(HEADER_API_KEY) == api_key
        raw_query = urlparse(str(request.url)).query
        assert "&signature=" in raw_query
        payload, sig = raw_query.rsplit("&signature=", 1)
        assert signer.sign(payload) == sig
        state["verified_signatures"] += 1

        path = request.url.path
        qs = parse_qs(payload)

        if request.method == "GET" and path == "/fapi/v3/account":
            return httpx.Response(
                200,
                json={
                    "totalWalletBalance": "5000.00",
                    "totalMarginBalance": "5050.00",
                    "totalUnrealizedProfit": "50.00",
                    "availableBalance": "4800.00",
                },
            )

        if request.method == "GET" and path == "/fapi/v3/positionRisk":
            sym = qs.get("symbol", ["BTCUSDT"])[0]
            return httpx.Response(
                200,
                json=[
                    {
                        "symbol": sym,
                        "positionAmt": state["pos_amt"],
                        "entryPrice": "50000.0",
                        "markPrice": "50200.0",
                        "unRealizedProfit": "50.0",
                        "liquidationPrice": "40000.0",
                    }
                ],
            )

        if request.method == "GET" and path == "/fapi/v1/openOrders":
            sym = qs["symbol"][0]
            if sym != "BTCUSDT":
                return httpx.Response(200, json=[])
            return httpx.Response(
                200,
                json=[
                    {
                        "orderId": 11,
                        "clientOrderId": "FIBO-BTCUSDT-1",
                        "symbol": "BTCUSDT",
                        "side": "BUY",
                        "type": "LIMIT",
                        "price": "49500.0",
                        "origQty": "0.010",
                        "status": "NEW",
                        "time": 1_700_000_000_000,
                    }
                ],
            )

        if request.method == "POST" and path == "/fapi/v1/leverage":
            sym = qs["symbol"][0]
            lev = int(qs["leverage"][0])
            state["leverages"].append((sym, lev))
            return httpx.Response(200, json={"symbol": sym, "leverage": lev, "maxNotionalValue": "1000000"})

        if request.method == "POST" and path == "/fapi/v1/order":
            params = {k: v[0] for k, v in qs.items()}
            state["placed_orders"].append(params)
            oid = 300 + len(state["placed_orders"])
            return httpx.Response(
                200,
                json={
                    "orderId": oid,
                    "clientOrderId": params.get("newClientOrderId", f"cid-{oid}"),
                    "symbol": params["symbol"],
                    "side": params["side"],
                    "type": params["type"],
                    "price": params.get("price", "0"),
                    "avgPrice": params.get("price", "50000"),
                    "origQty": params.get("quantity", "0"),
                    "status": "FILLED" if params["type"] == "MARKET" else "NEW",
                    "timeInForce": params.get("timeInForce"),
                },
            )

        if request.method == "GET" and path == "/fapi/v1/order":
            return httpx.Response(
                200,
                json={
                    "orderId": int(qs["orderId"][0]),
                    "symbol": qs["symbol"][0],
                    "status": state["query_status"],
                    "avgPrice": "2000.00",
                    "price": "2000.00",
                },
            )

        if request.method == "DELETE" and path == "/fapi/v1/order":
            return httpx.Response(
                200,
                json={"orderId": int(qs["orderId"][0]), "symbol": qs["symbol"][0], "status": "CANCELED"},
            )

        if request.method == "DELETE" and path == "/fapi/v1/allOpenOrders":
            sym = qs["symbol"][0]
            state["cancelled_all"].append(sym)
            return httpx.Response(200, json={"code": 200, "msg": f"cancelled {sym}"})

        if request.method == "GET" and path == "/fapi/v1/userTrades":
            sym = qs["symbol"][0]
            if sym != "BTCUSDT":
                return httpx.Response(200, json=[])
            t0 = int(qs.get("startTime", ["1704067200000"])[0])
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 1,
                        "orderId": 10,
                        "symbol": "BTCUSDT",
                        "side": "BUY",
                        "price": "50000.0",
                        "qty": "0.010",
                        "realizedPnl": "0",
                        "commission": "0.1",
                        "commissionAsset": "USDT",
                        "maker": True,
                        "buyer": True,
                        "time": t0,
                    }
                ],
            )

        if request.method == "GET" and path == "/fapi/v1/allOrders":
            sym = qs["symbol"][0]
            if sym != "BTCUSDT":
                return httpx.Response(200, json=[])
            t0 = int(qs.get("startTime", ["1704067200000"])[0])
            return httpx.Response(
                200,
                json=[
                    {
                        "orderId": 1,
                        "clientOrderId": "FIBO-BTCUSDT-1",
                        "symbol": "BTCUSDT",
                        "type": "LIMIT",
                        "price": "50000.0",
                        "avgPrice": "50000.0",
                        "status": "FILLED",
                        "time": t0,
                        "updateTime": t0 + 45_000,
                    },
                    {
                        "orderId": 2,
                        "clientOrderId": "FIBO-BTCUSDT-2",
                        "symbol": "BTCUSDT",
                        "type": "LIMIT",
                        "price": "49000.0",
                        "status": "EXPIRED",
                        "time": t0,
                        "updateTime": t0 + 180_000,
                    },
                ],
            )

        if request.method == "GET" and path == "/fapi/v1/income":
            sym = qs.get("symbol", ["BTCUSDT"])[0]
            if sym != "BTCUSDT":
                return httpx.Response(200, json=[])
            t0 = int(qs.get("startTime", ["1704067200000"])[0])
            return httpx.Response(
                200,
                json=[
                    {"symbol": "BTCUSDT", "incomeType": "REALIZED_PNL", "income": "120.50", "asset": "USDT", "time": t0},
                    {"symbol": "BTCUSDT", "incomeType": "COMMISSION", "income": "-5.50", "asset": "USDT", "time": t0 + 1000},
                    {"symbol": "BTCUSDT", "incomeType": "TRANSFER", "income": "5000.00", "asset": "USDT", "time": t0 + 2000},
                ],
            )

        return httpx.Response(404, json={"code": -1, "msg": f"unhandled {request.method} {path}"})

    cfg = BinanceFuturesTestnetConfig(
        rest_base_url="https://testnet.local",
        api_key=api_key,
        secret_key=secret_key,
        symbols=("BTCUSDT", "ETHUSDT"),
    )
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = BinanceFuturesTestnetClient(cfg, http_client=http_client)
    return client, state


def _sample_whale_snapshot_row() -> dict[str, Any]:
    return {
        "observed_at": 1_704_067_200_000,
        "coin": "BTC",
        "price": Decimal("50000"),
        "hl_open_interest": Decimal("100000000"),
        "pool_size": 120,
        "long_count": 12,
        "long_notional": Decimal("25000000"),
        "long_wavg_entry": Decimal("49200"),
        "long_median_entry": Decimal("49100"),
        "long_top1_share": Decimal("0.2200"),
        "long_upnl": Decimal("400000"),
        "short_count": 8,
        "short_notional": Decimal("15000000"),
        "short_wavg_entry": Decimal("50500"),
        "short_median_entry": Decimal("50400"),
        "short_top1_share": Decimal("0.1800"),
        "short_upnl": Decimal("-120000"),
        "entry_buckets_json": '{"width":125,"buckets":[[49000,15000000,0],[50500,0,15000000]]}',
        "liq_buckets_json": '{"width":250,"buckets":[[48500,12000000,0],[51500,0,9000000]]}',
    }


# ==================== 1. Zero-Mismatch Protocol & DTO Binding Tests ====================


def test_zero_mismatch_protocol_and_dto_bindings() -> None:
    db = _FakeDatabase()
    binance_rest = BinanceRestClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[]))))
    sim_client, _ = _make_sim_mock_client()
    testnet_client, _ = _make_testnet_mock_client()
    indicator_calc = CryptoIndicatorCalculator()
    force_store = ForceOrderStore(db)  # type: ignore[arg-type]
    kline_store = KlineHistoryStore(db, binance_rest)  # type: ignore[arg-type]

    assert isinstance(sim_client, SimTradeClientProtocol)
    assert isinstance(testnet_client, BinanceFuturesTestnetClientProtocol)
    assert isinstance(indicator_calc, CryptoIndicatorCalculatorProtocol)
    assert isinstance(force_store, ForceOrderServiceProtocol)
    assert isinstance(kline_store, KlineHistoryStoreProtocol)
    assert resolve_testnet_symbols(testnet_client) == ["BTCUSDT", "ETHUSDT"]

    # Canonical DTO class identity (guarantees FastAPI response_model zero-mismatch)
    assert TestnetAccountInfo is AccountInfo
    assert TestnetPositionRisk is PositionRisk
    assert TestnetPlaceOrderRequest is PlaceOrderRequest
    assert TestnetOrderResponse is OrderResponse
    assert TestnetUserTrade is UserTrade
    assert TestnetIncomeRecord is IncomeRecord
    assert TestnetSimpleAck is SimpleAck
    assert StrategySimBizException is ClientSimBizException


# ==================== 2. QuantModule Graph Wiring & Execution Target Selection ====================


@pytest.mark.asyncio
async def test_quant_module_wires_all_components_and_execution_targets() -> None:
    db = _FakeDatabase()
    redis = _FakeRedis()
    sim_client, _ = _make_sim_mock_client()
    testnet_client, _ = _make_testnet_mock_client()

    settings_sim = Settings(
        INTERNAL_API_TOKEN="secret-internal-token",
        WIIB_EXECUTION_TARGET="sim",
    )
    mod_sim = QuantModule.create(
        settings_sim,
        db,  # type: ignore[arg-type]
        redis,  # type: ignore[arg-type]
        sim_client=sim_client,
        testnet_client=testnet_client,
    )
    try:
        assert mod_sim.execution_port is mod_sim.sim_execution_service
        assert mod_sim.testnet_monitor_service.execution_target == "sim"
        assert [s.id() for s in mod_sim.strategies] == ["FIBO", "SQZMOM", "TURTLE"]
        assert IndicatorAdapter._calculator is mod_sim.indicator_calculator
        assert mod_sim.strategy_runtime.force_order_service is mod_sim.force_order_store
        assert mod_sim.strategy_runtime.execution_service is mod_sim.execution_port
        assert mod_sim.execution_price_consumer.execution_port is mod_sim.execution_port
        assert len(mod_sim.kline_stream_consumer._listeners) == 1

        await mod_sim.start(start_streams=False, start_warmup=False, ensure_accounts=True)
        assert await mod_sim.strategy_account_registry.user_id("FIBO") == 101
    finally:
        await mod_sim.stop()

    settings_testnet = Settings(
        INTERNAL_API_TOKEN="secret-internal-token",
        WIIB_EXECUTION_TARGET="testnet",
    )
    mod_testnet = QuantModule.create(
        settings_testnet,
        db,  # type: ignore[arg-type]
        redis,  # type: ignore[arg-type]
        sim_client=sim_client,
        testnet_client=testnet_client,
    )
    try:
        assert mod_testnet.execution_port is mod_testnet.testnet_execution_service
        assert mod_testnet.testnet_monitor_service.execution_target == "testnet"
    finally:
        await mod_testnet.stop()


# ==================== 3. IndicatorAdapter <-> CryptoIndicatorCalculator Integration ====================


def test_indicator_adapter_with_concrete_crypto_indicator_calculator() -> None:
    db = _FakeDatabase()
    redis = _FakeRedis()
    sim_client, _ = _make_sim_mock_client()
    testnet_client, _ = _make_testnet_mock_client()
    mod = QuantModule.create(
        Settings(),
        db,  # type: ignore[arg-type]
        redis,  # type: ignore[arg-type]
        sim_client=sim_client,
        testnet_client=testnet_client,
    )
    IndicatorAdapter.clear_thread_cache()
    assert IndicatorAdapter._calculator is mod.indicator_calculator

    bars = _make_5m_bars(350)
    ind = IndicatorAdapter.research_indicators(bars)
    assert "atr14" in ind and isinstance(ind["atr14"], Decimal)
    assert "atr_spike_ratio" in ind and isinstance(ind["atr_spike_ratio"], Decimal)
    assert "adx" in ind and isinstance(ind["adx"], Decimal)
    assert "plus_di" in ind and "minus_di" in ind

    features = ResearchFeatures(bars_up_to_now=bars)
    verdict = AdxAtrRegimeForecaster().forecast_regime(features)
    assert verdict.regime.value in {"TRENDING_UP", "TRENDING_DOWN", "RANGING", "SHOCK"}

    multi = QuantCoreForecaster.har_rv_gk(ForecastHorizon.H12).forecast(features)
    assert multi.expected_volatility > 0.0
    assert multi.regime == verdict.regime


# ==================== 4. ForceOrderStore <-> LiquidationCascadeLeg Integration ====================


@pytest.mark.asyncio
async def test_force_order_store_feeds_liquidation_cascade_leg() -> None:
    db = _FakeDatabase()
    now_dt = datetime.now(tz=UTC)
    db.force_orders = [
        {
            "symbol": "BTCUSDT",
            "side": "SELL",
            "avg_price": Decimal("50000"),
            "quantity": Decimal("7"),
            "amount": None,
            "trade_time": now_dt,
        },
        {
            "symbol": "BTCUSDT",
            "side": "SELL",
            "avg_price": Decimal("50000"),
            "quantity": Decimal("5"),
            "amount": None,
            "trade_time": now_dt,
        },
        {
            "symbol": "BTCUSDT",
            "side": "BUY",
            "avg_price": Decimal("50000"),
            "quantity": Decimal("2"),
            "amount": None,
            "trade_time": now_dt,
        },
    ]
    store = ForceOrderStore(db)  # type: ignore[arg-type]
    recent = await store.get_recent("BTCUSDT", 30)
    assert len(recent) == 3

    # SELL total = $350k + $250k = $600k >= $500k -> LONG PASS; BUY total = $100k < $500k -> SHORT FAIL
    assert LiquidationCascadeLeg.evaluate(recent, True, Decimal("500000")) == "liq_cascade=PASS"
    assert LiquidationCascadeLeg.evaluate(recent, False, Decimal("500000")) == "liq_cascade=FAIL"
    assert LiquidationCascadeLeg.evaluate([], True, Decimal("500000")) == "liq_cascade=ABSENT"


# ==================== 5. KlineStreamConsumer -> StrategyRuntime Dispatch ====================


@pytest.mark.asyncio
async def test_kline_stream_consumer_dispatches_to_strategy_runtime_and_acks() -> None:
    db = _FakeDatabase()
    db.force_orders = [
        {
            "symbol": "BTCUSDT",
            "side": "SELL",
            "avg_price": Decimal("50000"),
            "quantity": Decimal("12"),
            "amount": None,
            "trade_time": datetime.now(tz=UTC),
        }
    ]
    redis = _FakeRedis()
    sim_client, _ = _make_sim_mock_client()
    testnet_client, _ = _make_testnet_mock_client()

    class _AlwaysSignalFibo(FiboRetracementStrategy):
        def on_bar_closed(self, symbol: str, view: Any) -> StrategySignal | None:
            return StrategySignal(
                strategy_id="FIBO",
                symbol=symbol,
                side="LONG",
                is_long=True,
                entry_ref_price=Decimal("49500"),
                stop_loss_price=Decimal("49000"),
                take_profit_price=Decimal("51000"),
                score=0.9,
                reason="integration-trigger",
                bar_close_time=view.now_ms(),
                order_type="LIMIT",
            )

    mod = QuantModule.create(
        Settings(INTERNAL_API_TOKEN="secret-internal-token"),
        db,  # type: ignore[arg-type]
        redis,  # type: ignore[arg-type]
        config=QuantModuleConfig(strategy_runtime_enabled=True, strategy_enabled_ids="FIBO"),
        sim_client=sim_client,
        testnet_client=testnet_client,
        strategies=[_AlwaysSignalFibo(FiboParams.defaults(), ["BTCUSDT"])],
    )
    try:
        ev = await mod.kline_stream_consumer.process_record(
            "1704067200000-0",
            {
                "symbol": "BTCUSDT",
                "interval": "5m",
                "openTime": "1704067200000",
                "closeTime": "1704067499999",
                "open": "50000",
                "high": "50100",
                "low": "49900",
                "close": "50050",
                "volume": "15",
            },
        )
        assert ev is not None and ev.symbol == "BTCUSDT"
        assert len(redis.acked) == 1
        assert len(db.recorded_signals) == 1
        # Verify real ForceOrderStore notional ($600k SELL) produced liq_cascade=PASS in strategy_signal row
        assert db.recorded_signals[0][9] == "liq_cascade=PASS"
    finally:
        await mod.stop()


# ==================== 6. Live Execution Services <-> Concrete Clients ====================


@pytest.mark.asyncio
async def test_concrete_sim_and_testnet_execution_services_over_mock_transports() -> None:
    db = _FakeDatabase()
    redis = _FakeRedis()
    sim_client, sim_state = _make_sim_mock_client()
    testnet_client, testnet_state = _make_testnet_mock_client()

    mod = QuantModule.create(
        Settings(INTERNAL_API_TOKEN="secret-internal-token", WIIB_EXECUTION_TARGET="sim"),
        db,  # type: ignore[arg-type]
        redis,  # type: ignore[arg-type]
        config=QuantModuleConfig(
            sim_execution_enabled=True,
            sim_execution_symbols_csv="SOLUSDT",
            testnet_execution_enabled=True,
            testnet_execution_symbols_csv="ETHUSDT",
        ),
        sim_client=sim_client,
        testnet_client=testnet_client,
    )
    try:
        # Track A: SimExecutionService virtual STOP -> futures tick -> real SimTradeClient POST /open
        turtle = TurtleStrategy(TurtleParams.defaults(), ["SOLUSDT"])
        stop_sig = StrategySignal(
            strategy_id="TURTLE",
            symbol="SOLUSDT",
            side="LONG",
            is_long=True,
            entry_ref_price=Decimal("110"),
            stop_loss_price=Decimal("100"),
            take_profit_price=None,
            score=1.0,
            reason="turtle",
            bar_close_time=BASE_INTERVAL_MILLIS - 1,
            order_type="STOP",
        )
        await mod.sim_execution_service.on_signal("SOLUSDT", stop_sig, turtle)
        assert mod.sim_execution_service.get_state_name("TURTLE", "SOLUSDT") == "ARMED"
        await mod.execution_price_consumer.handle_raw_message('{"type":"futures","symbol":"SOLUSDT","price":"110.5"}')
        assert mod.sim_execution_service.get_state_name("TURTLE", "SOLUSDT") == "POSITION"
        assert len(sim_state["opened_requests"]) == 1
        assert sim_state["opened_requests"][0]["orderType"] == "MARKET"

        # Track B: TestnetExecutionService GTX entry -> fill -> -SL/-TP -> close -> cancel_all via real BinanceFuturesTestnetClient
        fibo = FiboRetracementStrategy(FiboParams.defaults(), ["ETHUSDT"])
        limit_sig = StrategySignal(
            strategy_id="FIBO",
            symbol="ETHUSDT",
            side="LONG",
            is_long=True,
            entry_ref_price=Decimal("2000.00"),
            stop_loss_price=Decimal("1950.00"),
            take_profit_price=Decimal("2100.00"),
            score=0.9,
            reason="fibo",
            bar_close_time=1_700_000_000_000,
            order_type="LIMIT",
        )
        await mod.testnet_execution_service.on_signal("ETHUSDT", limit_sig, fibo)
        assert mod.testnet_execution_service.get_state_name("ETHUSDT") == "WORKING"
        assert testnet_state["placed_orders"][0]["timeInForce"] == "GTX"

        testnet_state["query_status"] = "FILLED"
        await mod.testnet_execution_service.tick("ETHUSDT", 1_700_000_300_000)
        assert mod.testnet_execution_service.get_state_name("ETHUSDT") == "POSITION"
        assert len(testnet_state["placed_orders"]) == 3
        assert testnet_state["placed_orders"][1]["closePosition"] == "true"
        assert testnet_state["placed_orders"][2]["closePosition"] == "true"

        testnet_state["pos_amt"] = "0"
        await mod.testnet_execution_service.tick("ETHUSDT", 1_700_000_600_000)
        assert mod.testnet_execution_service.get_state_name("ETHUSDT") == "FLAT"
        assert testnet_state["cancelled_all"] == ["ETHUSDT"]
        assert testnet_state["verified_signatures"] >= 6
    finally:
        await mod.stop()


# ==================== 7. All 23 Quant Endpoints Mounted on FastAPI ====================


def test_all_23_quant_endpoints_mounted_and_exercised_with_concrete_clients() -> None:
    bars = _make_5m_bars(3000)
    db = _FakeDatabase(klines=bars)
    db.whale_snapshots["BTC"] = _sample_whale_snapshot_row()
    redis = _FakeRedis()
    sim_client, sim_state = _make_sim_mock_client()
    testnet_client, testnet_state = _make_testnet_mock_client()

    settings = Settings(
        INTERNAL_API_TOKEN="secret-internal-token",
        WIIB_EXECUTION_TARGET="sim",
    )
    mod = QuantModule.create(
        settings,
        db,  # type: ignore[arg-type]
        redis,  # type: ignore[arg-type]
        config=QuantModuleConfig(
            strategy_runtime_enabled=True,
            strategy_enabled_ids="FIBO,SQZMOM,TURTLE",
            research_write_artifacts=False,
        ),
        sim_client=sim_client,
        testnet_client=testnet_client,
    )

    app = FastAPI()
    app.add_middleware(RequestLangMiddleware)
    register_exception_handlers(app)

    routers = get_all_quant_routers(mod)
    assert len(routers) == 5  # backtest + strategy + testnet + research + whale
    for router in routers:
        app.include_router(router)

    # Assert exact 23 quant endpoints in OpenAPI schema
    openapi_paths = app.openapi()["paths"]
    api_endpoints = [
        (method.upper(), path)
        for path, methods in openapi_paths.items()
        if path.startswith("/api/")
        for method in methods
    ]
    assert len(api_endpoints) == 23

    expected_paths = {
        "/api/ai/backtest/run",
        "/api/ai/backtest/tasks/{task_id}/status",
        "/api/ai/backtest/tasks/{task_id}/events",
        "/api/ai/backtest/tasks/{task_id}/klines",
        "/api/ai/backtest/tasks/{task_id}/result",
        "/api/ai/backtest/history/coverage",
        "/api/ai/backtest/history/klines",
        "/api/ai/strategies/overview",
        "/api/ai/strategies/signals",
        "/api/ai/strategies/{strategy_id}/close",
        "/api/strategy-backtest/fibo",
        "/api/testnet/overview",
        "/api/testnet/trades",
        "/api/testnet/daily-grid",
        "/api/testnet/equity",
        "/api/testnet/fill-stats",
        "/api/testnet/manual/order",
        "/api/testnet/manual/close",
        "/api/testnet/manual/cancel-all",
        "/api/research/eval/backfill",
        "/api/research/eval/run",
        "/api/ai/quant/whale/summary",
        "/api/ai/quant/whale/{coin}",
    }
    assert {path for _, path in api_endpoints} == expected_paths

    en_hdr = {"X-Lang": "en"}

    with TestClient(app) as client:
        # 1. Guest-readable Whale endpoints (2 endpoints, no auth header required)
        w_sum = client.get("/api/ai/quant/whale/summary").json()
        assert w_sum["code"] == 0
        assert w_sum["data"]["poolSize"] == 120
        assert len(w_sum["data"]["coins"]) == 1
        assert w_sum["data"]["coins"][0]["coin"] == "BTC"

        w_btc = client.get("/api/ai/quant/whale/BTC").json()
        assert w_btc["code"] == 0
        assert w_btc["data"]["symbol"] == "BTCUSDT"
        assert w_btc["data"]["liqAbove"]["peakPrice"] == 51500
        assert w_btc["data"]["liqBelow"]["peakPrice"] == 48500

        # 2. Live Strategy endpoints hitting concrete SimTradeClient (single-user mode)
        s_ov = client.get("/api/ai/strategies/overview", headers=en_hdr).json()
        assert s_ov["code"] == 0
        assert [r["strategyId"] for r in s_ov["data"]] == ["FIBO", "SQZMOM", "TURTLE"]
        assert s_ov["data"][0]["equity"] == 10050.0

        s_close = client.post("/api/ai/strategies/FIBO/close", headers=en_hdr, json={"positionId": 77}).json()
        assert s_close["code"] == 0
        assert sim_state["closed_ids"] == [77]

        # 3. Testnet monitor + manual endpoints hitting concrete BinanceFuturesTestnetClient
        #    (proves FastAPI response_model serializes concrete AccountInfo/OrderResponse/UserTrade/SimpleAck cleanly)
        t_ov = client.get("/api/testnet/overview", headers=en_hdr).json()
        assert t_ov["code"] == 0
        assert t_ov["data"]["executionTarget"] == "sim"
        assert t_ov["data"]["account"]["walletBalance"] == 5000.0
        assert len(t_ov["data"]["positions"]) == 1

        t_tr = client.get("/api/testnet/trades?symbol=BTCUSDT&days=7", headers=en_hdr).json()
        assert t_tr["code"] == 0 and len(t_tr["data"]) >= 1
        assert t_tr["data"][0]["symbol"] == "BTCUSDT"

        t_dg = client.get("/api/testnet/daily-grid?symbol=BTCUSDT&days=7", headers=en_hdr).json()
        assert t_dg["code"] == 0 and t_dg["data"][0]["pnl"] == 115.0

        t_eq = client.get("/api/testnet/equity?symbol=BTCUSDT&days=7", headers=en_hdr).json()
        assert t_eq["code"] == 0 and t_eq["data"][-1]["cumPnl"] == 115.0

        t_fs = client.get("/api/testnet/fill-stats?symbol=BTCUSDT&days=7", headers=en_hdr).json()
        assert t_fs["code"] == 0 and t_fs["data"]["filled"] == 1 and t_fs["data"]["makerConfirmed"] == 1

        m_ord = client.post(
            "/api/testnet/manual/order",
            headers=en_hdr,
            json={"symbol": "BTCUSDT", "side": "BUY", "type": "LIMIT", "quantity": 0.01, "price": 49500, "leverage": 10},
        ).json()
        assert m_ord["code"] == 0 and m_ord["data"]["symbol"] == "BTCUSDT"
        assert testnet_state["leverages"] == [("BTCUSDT", 10)]

        m_close = client.post("/api/testnet/manual/close?symbol=BTCUSDT", headers=en_hdr).json()
        assert m_close["code"] == 0 and m_close["data"]["side"] == "SELL"

        m_cancel = client.post("/api/testnet/manual/cancel-all?symbol=BTCUSDT", headers=en_hdr).json()
        assert m_cancel["code"] == 0 and m_cancel["data"]["code"] == 200

        # Non-admin inline check returns HTTP 200 code=500 when user_id != 1
        app.dependency_overrides[get_current_user_id] = lambda: 2
        try:
            m_forbid = client.post("/api/testnet/manual/cancel-all?symbol=BTCUSDT", headers=en_hdr)
            assert m_forbid.status_code == 200 and m_forbid.json()["code"] == 500
        finally:
            app.dependency_overrides.clear()

        # 4. Backtest coverage & Research eval hitting concrete KlineHistoryStore
        cov = client.get("/api/ai/backtest/history/coverage", headers=en_hdr).json()
        assert cov["code"] == 0 and cov["data"][0]["symbol"] == "BTCUSDT"

        ev_run = client.post("/api/research/eval/run?symbol=BTCUSDT&horizonHours=12&fromDays=10", headers=en_hdr).json()
        assert ev_run["code"] == 0 and ev_run["data"]["symbol"] == "BTCUSDT"

        assert testnet_state["verified_signatures"] >= 10


# ==================== 8. Verifier-Quant Regression Tests ====================


@pytest.mark.asyncio
async def test_sim_order_retry_send_cancel_during_sleep_raises_unknown_outcome_and_forces_reconcile() -> None:
    started_backoff = asyncio.Event()

    async def fail_transport() -> Any:
        started_backoff.set()
        raise TimeoutError("transient read timeout")

    task = asyncio.create_task(sim_order_retry_send(fail_transport, retries=2, retry_interval_sec=10.0))
    await started_backoff.wait()
    await asyncio.sleep(0)  # allow coroutine to enter retry sleep
    task.cancel()
    with pytest.raises(SimOrderUnknownOutcome):
        await task

    # Verify SimExecutionService._place forces recovered=False when cancelled during retry backoff
    retry_entered = asyncio.Event()

    def _timeout_on_open(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        qs = parse_qs(urlparse(str(request.url)).query)
        if path == "/internal/futures/ensure-account":
            return httpx.Response(200, json={"code": 0, "msg": "ok", "data": {"userId": 101}})
        if path.endswith("/pending-orders") or path.endswith("/positions"):
            return httpx.Response(200, json={"code": 0, "msg": "ok", "data": []})
        if path.endswith("/balance"):
            return httpx.Response(200, json={"code": 0, "msg": "ok", "data": {"balance": "10000", "equity": "10000"}})
        if path.endswith("/open"):
            retry_entered.set()
            raise httpx.ReadTimeout("timeout during open")
        raise AssertionError(f"unexpected {path} {qs}")

    sim_client = SimTradeClient(
        base_url="http://sim.local",
        token="tok",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_timeout_on_open)),
    )
    fibo = FiboRetracementStrategy(FiboParams.defaults(), ["BTCUSDT"])
    registry = StrategyAccountRegistry(sim_client, [fibo])
    exec_svc = SimExecutionService(
        sim_client,
        registry,
        enabled=True,
        symbols_csv="BTCUSDT",
        leverage=5,
        retry_interval_sec=10.0,
    )
    sig = StrategySignal(
        strategy_id="FIBO",
        symbol="BTCUSDT",
        side="LONG",
        is_long=True,
        entry_ref_price=Decimal("50000"),
        stop_loss_price=Decimal("49000"),
        take_profit_price=Decimal("52000"),
        score=0.9,
        reason="fibo",
        bar_close_time=1_700_000_000_000,
        order_type="LIMIT",
    )

    place_task = asyncio.create_task(exec_svc.on_signal("BTCUSDT", sig, fibo))
    await retry_entered.wait()
    await asyncio.sleep(0.01)  # enter retry backoff sleep
    place_task.cancel()
    # SimExecutionService.on_signal catches SimOrderUnknownOutcome cleanly and resets recovered=False
    await place_task
    assert exec_svc._states["FIBO:BTCUSDT"].recovered is False
    assert exec_svc.get_state_name("FIBO", "BTCUSDT") == "FLAT"


@pytest.mark.asyncio
async def test_quant_module_stop_shuts_down_backtest_workers_and_warmup_before_closing_clients() -> None:
    db = _FakeDatabase()
    redis = _FakeRedis()
    sim_client, _ = _make_sim_mock_client()
    testnet_client, _ = _make_testnet_mock_client()

    mod = QuantModule.create(
        Settings(INTERNAL_API_TOKEN="secret-internal-token"),
        db,  # type: ignore[arg-type]
        redis,  # type: ignore[arg-type]
        sim_client=sim_client,
        testnet_client=testnet_client,
    )

    events: list[str] = []

    # Track ordering: warmup & backtest shutdown MUST finish before owned closeables close
    warmup_started = asyncio.Event()

    async def _slow_backfill_missing(symbol: str, from_ms: int, to_ms: int) -> int:
        warmup_started.set()
        try:
            await asyncio.sleep(60.0)
        except asyncio.CancelledError:
            events.append("warmup_cancelled")
            raise
        return 0

    mod.kline_history_store.backfill_missing = _slow_backfill_missing  # type: ignore[method-assign]
    warmup_task = mod.kline_history_warmup.start()
    await warmup_started.wait()

    # Spin up backtest task workers
    mod.backtest_task_service._ensure_workers()
    assert len(mod.backtest_task_service._workers) == 2

    orig_shutdown = mod.backtest_task_service.shutdown

    async def _tracked_shutdown() -> None:
        await orig_shutdown()
        events.append("backtest_shutdown")

    mod.backtest_task_service.shutdown = _tracked_shutdown  # type: ignore[method-assign]

    class _SpyCloseable:
        async def close(self) -> None:
            events.append("client_closed")

    mod._owned_closeables.append(_SpyCloseable())

    await mod.stop()

    assert warmup_task.done()
    assert mod.kline_history_warmup._task is None
    assert mod.backtest_task_service._workers == []
    assert events.index("warmup_cancelled") < events.index("client_closed")
    assert events.index("backtest_shutdown") < events.index("client_closed")

