"""Thin typing Protocols and shared adapter models for sibling wiib_quant dependencies.

Allows strategy, backtest, research, and routes packages to run and test independently
of `wiib_quant.clients` and `wiib_quant.indicators` while connecting seamlessly when wired.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

from wiib_common.enums import ErrorCode
from wiib_common.market import KlineBar
from wiib_common.schemas import (
    FuturesCloseRequest,
    FuturesOpenRequest,
    FuturesOrderResponse,
    FuturesPositionDTO,
)
from wiib_quant.clients.binance_testnet import (
    DEFAULT_TESTNET_SYMBOLS,
    AccountInfo,
    IncomeRecord,
    OrderResponse,
    PlaceOrderRequest,
    PositionRisk,
    SimpleAck,
    UserTrade,
)
from wiib_quant.clients.sim_client import SimBizException, SimTradeClient


async def maybe_await[T](value: T | Awaitable[T]) -> T:
    """Await coroutines/awaitables while also accepting synchronous values from test doubles."""
    if inspect.isawaitable(value):
        return await value
    return value


# ==================== Sim Client Protocol & Retry ====================


class SimOrderUnknownOutcome(RuntimeError):
    """Raised when idempotent order submission exhausts retries with unknown server outcome."""


@runtime_checkable
class SimTradeClientProtocol(Protocol):
    """Protocol for `wiib_quant.clients.sim_client.SimTradeClient`."""

    async def ensure_account(self, username: str, initial_balance: Decimal) -> int: ...

    async def get_balance_detail(self, user_id: int) -> dict[str, Any]: ...

    async def get_equity(self, user_id: int) -> Decimal: ...

    async def get_positions(self, user_id: int, symbol: str | None = None) -> list[FuturesPositionDTO]: ...

    async def get_all_positions(self, user_id: int) -> list[FuturesPositionDTO]: ...

    async def get_closed_positions(self, user_id: int, limit: int = 200) -> list[FuturesPositionDTO]: ...

    async def get_pending_orders(self, user_id: int, symbol: str | None = None) -> list[FuturesOrderResponse]: ...

    async def get_order(self, user_id: int, order_id: int) -> FuturesOrderResponse: ...

    async def open_position(self, user_id: int, req: FuturesOpenRequest) -> FuturesOrderResponse: ...

    async def close_position(self, user_id: int, req: FuturesCloseRequest) -> FuturesOrderResponse: ...

    async def cancel_order(self, user_id: int, order_id: int) -> FuturesOrderResponse: ...


def extract_equity(balance_detail: Mapping[str, Any]) -> Decimal:
    """Extract equity from sim `/balance` payload (matches `SimTradeClient.equityOf`)."""
    raw = balance_detail.get("equity")
    if raw is None:
        raw = balance_detail.get("balance", "0")
    return Decimal(str(raw))


def is_sim_transport_failure(exc: BaseException) -> bool:
    """True for transient transport/timeout errors where server execution outcome is unknown."""
    if SimTradeClient.is_transport_failure(exc) or isinstance(exc, OSError):
        return True
    name = type(exc).__name__
    module = type(exc).__module__ or ""
    return module.startswith("httpx") and name in {
        "TransportError",
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ConnectError",
        "ReadError",
        "WriteError",
        "RemoteProtocolError",
        "NetworkError",
    }


def is_sim_order_in_flight(exc: BaseException) -> bool:
    """True ONLY for ErrorCode.ORDER_IN_FLIGHT (1106) — never 1105 ORDER_PROCESSING."""
    code = getattr(exc, "code", None)
    return code == ErrorCode.ORDER_IN_FLIGHT.code


async def sim_order_retry_send[T](
    call: Callable[[], Awaitable[T] | T],
    *,
    retries: int = 2,
    retry_interval_sec: float = 2.0,
) -> T:
    """Idempotent order retry matching Java `SimOrderRetry.send`.

    Retries up to `retries` times (total attempts = retries + 1) ONLY on transport failures
    or `code == 1106` (`ORDER_IN_FLIGHT`). Never retries `1105` or other business errors.
    Exhaustion or cancellation raises `SimOrderUnknownOutcome`.
    """
    last_exc: BaseException | None = None
    for attempt in range(retries + 1):
        try:
            return await maybe_await(call())
        except BaseException as exc:
            if isinstance(exc, asyncio.CancelledError):
                raise SimOrderUnknownOutcome("order submission cancelled with unknown outcome") from exc
            if not (is_sim_transport_failure(exc) or is_sim_order_in_flight(exc)):
                raise
            last_exc = exc
            if attempt < retries:
                try:
                    await asyncio.sleep(retry_interval_sec)
                except asyncio.CancelledError as cancel_exc:
                    raise SimOrderUnknownOutcome(
                        f"order retry sleep cancelled with unknown outcome: {last_exc}"
                    ) from cancel_exc
    raise SimOrderUnknownOutcome(f"order submission outcome unknown after {retries + 1} attempts: {last_exc}") from last_exc


# ==================== Binance Futures Testnet DTO Aliases & Protocol ====================

TestnetAccountInfo = AccountInfo
TestnetPositionRisk = PositionRisk
TestnetPlaceOrderRequest = PlaceOrderRequest
TestnetOrderResponse = OrderResponse
TestnetUserTrade = UserTrade
TestnetIncomeRecord = IncomeRecord
TestnetSimpleAck = SimpleAck


def resolve_testnet_symbols(client: Any) -> list[str]:
    """Resolve whitelisted symbols from either `client.symbols` or `client.config.symbols`."""
    direct = getattr(client, "symbols", None)
    if direct:
        return list(direct)
    cfg = getattr(client, "config", None)
    cfg_symbols = getattr(cfg, "symbols", None) if cfg is not None else None
    if cfg_symbols:
        return list(cfg_symbols)
    return list(DEFAULT_TESTNET_SYMBOLS)


@runtime_checkable
class BinanceFuturesTestnetClientProtocol(Protocol):
    """Protocol for `wiib_quant.clients.binance_testnet.BinanceFuturesTestnetClient`."""

    async def get_account(self) -> TestnetAccountInfo: ...

    async def get_position_risk(self, symbol: str | None = None) -> list[TestnetPositionRisk]: ...

    async def place_order(self, req: TestnetPlaceOrderRequest) -> TestnetOrderResponse: ...

    async def cancel_order(
        self,
        symbol: str,
        order_id: int | None = None,
        orig_client_order_id: str | None = None,
    ) -> TestnetOrderResponse: ...

    async def query_order(
        self,
        symbol: str,
        order_id: int | None = None,
        orig_client_order_id: str | None = None,
    ) -> TestnetOrderResponse: ...

    async def get_open_orders(self, symbol: str) -> list[TestnetOrderResponse]: ...

    async def cancel_all_open_orders(self, symbol: str) -> TestnetSimpleAck: ...

    async def set_leverage(self, symbol: str, leverage: int) -> Any: ...

    async def get_user_trades(
        self,
        symbol: str,
        start_time: int | None = None,
        end_time: int | None = None,
        from_id: int | None = None,
        limit: int | None = None,
    ) -> list[TestnetUserTrade]: ...

    async def get_all_orders(
        self,
        symbol: str,
        start_time: int | None = None,
        end_time: int | None = None,
        order_id: int | None = None,
        limit: int | None = None,
    ) -> list[TestnetOrderResponse]: ...

    async def get_income(
        self,
        symbol: str | None = None,
        income_type: str | None = None,
        start_time: int | None = None,
        end_time: int | None = None,
        limit: int | None = None,
    ) -> list[TestnetIncomeRecord]: ...


# ==================== Indicator / Market Store / ForceOrder Protocols ====================


@runtime_checkable
class CryptoIndicatorCalculatorProtocol(Protocol):
    """Protocol for `wiib_quant.indicators.calculator.CryptoIndicatorCalculator`."""

    def calc_research_snapshot(
        self,
        klines: Sequence[Sequence[Decimal]] | Sequence[KlineBar],
        last_closed: bool = True,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class ForceOrderRecord:
    """Minimal force_order row view consumed by `LiquidationCascadeLeg`."""

    symbol: str
    side: str
    amount: Decimal


@runtime_checkable
class ForceOrderServiceProtocol(Protocol):
    """Protocol for querying recent force_order rows."""

    async def get_recent(self, symbol: str, minutes: int) -> Sequence[Any]: ...


@runtime_checkable
class KlineHistoryStoreProtocol(Protocol):
    """Protocol matching `wiib_common.market.KlineHistoryStore`."""

    DEFAULT_INTERVAL: str
    DEFAULT_BAR_MILLIS: int

    async def load(
        self,
        symbol: str,
        interval_code: str,
        from_ms: int,
        to_ms: int,
    ) -> list[KlineBar]: ...

    async def earliest_open_time(self, symbol: str, interval_code: str = "5m") -> int | None: ...

    async def latest_open_time(self, symbol: str, interval_code: str = "5m") -> int | None: ...

    async def latest_close_time(self, symbol: str, interval_code: str = "5m") -> int | None: ...

    async def backfill(self, symbol: str, from_ms: int, to_ms: int) -> int: ...

    async def backfill_missing(self, symbol: str, from_ms: int, to_ms: int) -> int: ...


__all__ = [
    "BinanceFuturesTestnetClientProtocol",
    "CryptoIndicatorCalculatorProtocol",
    "ForceOrderRecord",
    "ForceOrderServiceProtocol",
    "KlineHistoryStoreProtocol",
    "SimBizException",
    "SimOrderUnknownOutcome",
    "SimTradeClientProtocol",
    "TestnetAccountInfo",
    "TestnetIncomeRecord",
    "TestnetOrderResponse",
    "TestnetPlaceOrderRequest",
    "TestnetPositionRisk",
    "TestnetSimpleAck",
    "TestnetUserTrade",
    "extract_equity",
    "is_sim_order_in_flight",
    "is_sim_transport_failure",
    "maybe_await",
    "resolve_testnet_symbols",
    "sim_order_retry_send",
]
