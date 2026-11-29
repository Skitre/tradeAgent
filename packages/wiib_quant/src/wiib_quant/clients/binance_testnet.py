"""Binance USDT-M Futures Testnet async client (HMAC-SHA256 signing, 11 SIGNED endpoints)."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from urllib.parse import quote_plus

import httpx

from wiib_common.config import Settings
from wiib_common.schemas import CamelModel

logger = logging.getLogger(__name__)

DEFAULT_TESTNET_BASE_URL = "https://demo-fapi.binance.com"
DEFAULT_TESTNET_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
HEADER_API_KEY = "X-MBX-APIKEY"


@dataclass(frozen=True, slots=True)
class BinanceFuturesTestnetConfig:
    """Configuration for Binance Futures Testnet trading client."""

    rest_base_url: str = DEFAULT_TESTNET_BASE_URL
    api_key: str = ""
    secret_key: str = ""
    recv_window: int = 5000
    connect_timeout: float = 5.0
    read_timeout: float = 10.0
    symbols: tuple[str, ...] = DEFAULT_TESTNET_SYMBOLS

    @classmethod
    def from_settings(cls, settings: Settings) -> BinanceFuturesTestnetConfig:
        return cls(
            rest_base_url=settings.binance_testnet_rest_base_url or DEFAULT_TESTNET_BASE_URL,
            api_key=settings.binance_testnet_api_key or "",
            secret_key=settings.binance_testnet_secret_key or "",
        )


class BinanceApiException(RuntimeError):
    """Binance business/HTTP error for 4xx/5xx responses carrying {"code": int, "msg": str}."""

    def __init__(self, http_status: int, code: int, msg: str | None) -> None:
        super().__init__(f"Binance error http={http_status} code={code} msg={msg}")
        self.http_status = http_status
        self.code = code
        self.msg = msg


class BinanceSigner:
    """HMAC-SHA256 query signer producing lowercase hex signatures."""

    def __init__(self, secret_key: str) -> None:
        if not secret_key or not secret_key.strip():
            raise ValueError("Binance secret_key must not be blank")
        self._secret_bytes = secret_key.encode("utf-8")

    def sign(self, payload: str) -> str:
        return hmac.new(self._secret_bytes, payload.encode("utf-8"), hashlib.sha256).hexdigest()


# ==================== Testnet Models (exact parity with external/binance/model/*) ====================


class AccountAsset(CamelModel):
    asset: str | None = None
    wallet_balance: Decimal | None = None
    unrealized_profit: Decimal | None = None
    margin_balance: Decimal | None = None
    maint_margin: Decimal | None = None
    initial_margin: Decimal | None = None
    position_initial_margin: Decimal | None = None
    open_order_initial_margin: Decimal | None = None
    cross_wallet_balance: Decimal | None = None
    cross_un_pnl: Decimal | None = None
    available_balance: Decimal | None = None
    max_withdraw_amount: Decimal | None = None
    update_time: int | None = None


class AccountPosition(CamelModel):
    symbol: str | None = None
    position_side: str | None = None
    position_amt: Decimal | None = None
    unrealized_profit: Decimal | None = None
    isolated_margin: Decimal | None = None
    notional: Decimal | None = None
    isolated_wallet: Decimal | None = None
    initial_margin: Decimal | None = None
    maint_margin: Decimal | None = None
    update_time: int | None = None


class AccountInfo(CamelModel):
    total_initial_margin: Decimal | None = None
    total_maint_margin: Decimal | None = None
    total_wallet_balance: Decimal | None = None
    total_unrealized_profit: Decimal | None = None
    total_margin_balance: Decimal | None = None
    total_position_initial_margin: Decimal | None = None
    total_open_order_initial_margin: Decimal | None = None
    total_cross_wallet_balance: Decimal | None = None
    total_cross_un_pnl: Decimal | None = None
    available_balance: Decimal | None = None
    max_withdraw_amount: Decimal | None = None
    assets: list[AccountAsset] | None = None
    positions: list[AccountPosition] | None = None


class PositionRisk(CamelModel):
    symbol: str | None = None
    position_side: str | None = None
    position_amt: Decimal | None = None
    entry_price: Decimal | None = None
    break_even_price: Decimal | None = None
    mark_price: Decimal | None = None
    un_realized_profit: Decimal | None = None
    liquidation_price: Decimal | None = None
    isolated_margin: Decimal | None = None
    notional: Decimal | None = None
    margin_asset: str | None = None
    isolated_wallet: Decimal | None = None
    initial_margin: Decimal | None = None
    maint_margin: Decimal | None = None
    position_initial_margin: Decimal | None = None
    open_order_initial_margin: Decimal | None = None
    adl: int | None = None
    bid_notional: Decimal | None = None
    ask_notional: Decimal | None = None
    update_time: int | None = None


class PlaceOrderRequest(CamelModel):
    symbol: str
    side: str
    type: str
    quantity: Decimal | None = None
    time_in_force: str | None = None
    price: Decimal | None = None
    position_side: str | None = None
    reduce_only: bool | None = None
    new_client_order_id: str | None = None
    new_order_resp_type: str | None = None
    stop_price: Decimal | None = None
    close_position: bool | None = None
    working_type: str | None = None
    price_protect: bool | None = None
    good_till_date: int | None = None


class OrderResponse(CamelModel):
    order_id: int | None = None
    client_order_id: str | None = None
    symbol: str | None = None
    side: str | None = None
    position_side: str | None = None
    status: str | None = None
    type: str | None = None
    orig_type: str | None = None
    time_in_force: str | None = None
    price: Decimal | None = None
    avg_price: Decimal | None = None
    orig_qty: Decimal | None = None
    executed_qty: Decimal | None = None
    cum_quote: Decimal | None = None
    cum_qty: Decimal | None = None
    stop_price: Decimal | None = None
    reduce_only: bool | None = None
    close_position: bool | None = None
    price_protect: bool | None = None
    working_type: str | None = None
    price_match: str | None = None
    self_trade_prevention_mode: str | None = None
    activate_price: Decimal | None = None
    price_rate: Decimal | None = None
    time: int | None = None
    update_time: int | None = None
    good_till_date: int | None = None


class SetLeverageResponse(CamelModel):
    symbol: str | None = None
    leverage: int | None = None
    max_notional_value: Decimal | None = None


class SimpleAck(CamelModel):
    code: int | None = None
    msg: str | None = None


class UserTrade(CamelModel):
    id: int | None = None
    order_id: int | None = None
    symbol: str | None = None
    side: str | None = None
    position_side: str | None = None
    price: Decimal | None = None
    qty: Decimal | None = None
    quote_qty: Decimal | None = None
    realized_pnl: Decimal | None = None
    commission: Decimal | None = None
    commission_asset: str | None = None
    maker: bool | None = None
    buyer: bool | None = None
    time: int | None = None


class IncomeRecord(CamelModel):
    symbol: str | None = None
    income_type: str | None = None
    income: Decimal | None = None
    asset: str | None = None
    info: str | None = None
    time: int | None = None
    tran_id: int | None = None
    trade_id: str | None = None


# ==================== Client ====================


def _stringify_param(value: Any) -> str:
    """Format Decimal without scientific notation and booleans as lowercase true/false."""
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _put_if_not_none(params: dict[str, Any], key: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, str) and not value.strip():
        return
    params[key] = value


def build_query_string(params: Mapping[str, Any]) -> str:
    """Build insertion-ordered application/x-www-form-urlencoded query string."""
    parts: list[str] = []
    for k, v in params.items():
        if v is None:
            continue
        parts.append(f"{k}={quote_plus(_stringify_param(v), encoding='utf-8')}")
    return "&".join(parts)


class BinanceFuturesTestnetClient:
    """Async Binance USDT-M Futures Testnet client supporting all 11 SIGNED endpoints."""

    def __init__(
        self,
        config: BinanceFuturesTestnetConfig | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.config = config or BinanceFuturesTestnetConfig()
        self._base_url = self.config.rest_base_url.rstrip("/")
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self.config.read_timeout, connect=self.config.connect_timeout)
        )
        has_secret = bool(self.config.secret_key and self.config.secret_key.strip())
        self._signer = BinanceSigner(self.config.secret_key) if has_secret else None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> BinanceFuturesTestnetClient:
        return cls(BinanceFuturesTestnetConfig.from_settings(settings), http_client=http_client)

    @property
    def configured(self) -> bool:
        return self._signer is not None and bool(self.config.api_key and self.config.api_key.strip())

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def ensure_symbol_allowed(self, symbol: str | None) -> None:
        if symbol is None or symbol not in self.config.symbols:
            raise ValueError(
                f"symbol not in whitelist: {symbol}, allowed symbols={list(self.config.symbols)}"
            )

    # ==================== Account Endpoints (2) ====================

    async def get_account(self) -> AccountInfo:
        """GET /fapi/v3/account."""
        raw = await self.signed_request("GET", "/fapi/v3/account", None)
        return AccountInfo.model_validate_json(raw)

    async def get_position_risk(self, symbol: str | None = None) -> list[PositionRisk]:
        """GET /fapi/v3/positionRisk."""
        params: dict[str, Any] = {}
        if symbol is not None:
            self.ensure_symbol_allowed(symbol)
            params["symbol"] = symbol
        raw = await self.signed_request("GET", "/fapi/v3/positionRisk", params)
        data = json.loads(raw)
        return [PositionRisk.model_validate(item) for item in data]

    # ==================== Order Endpoints (5) ====================

    async def place_order(self, req: PlaceOrderRequest) -> OrderResponse:
        """POST /fapi/v1/order."""
        self.ensure_symbol_allowed(req.symbol)
        params: dict[str, Any] = {
            "symbol": req.symbol,
            "side": req.side,
            "type": req.type,
        }
        _put_if_not_none(params, "quantity", req.quantity)
        _put_if_not_none(params, "timeInForce", req.time_in_force)
        _put_if_not_none(params, "price", req.price)
        _put_if_not_none(params, "positionSide", req.position_side)
        _put_if_not_none(params, "reduceOnly", req.reduce_only)
        _put_if_not_none(params, "newClientOrderId", req.new_client_order_id)
        _put_if_not_none(params, "newOrderRespType", req.new_order_resp_type)
        _put_if_not_none(params, "stopPrice", req.stop_price)
        _put_if_not_none(params, "closePosition", req.close_position)
        _put_if_not_none(params, "workingType", req.working_type)
        _put_if_not_none(params, "priceProtect", req.price_protect)
        _put_if_not_none(params, "goodTillDate", req.good_till_date)
        raw = await self.signed_request("POST", "/fapi/v1/order", params)
        return OrderResponse.model_validate_json(raw)

    async def cancel_order(
        self,
        symbol: str,
        order_id: int | None = None,
        orig_client_order_id: str | None = None,
    ) -> OrderResponse:
        """DELETE /fapi/v1/order."""
        self.ensure_symbol_allowed(symbol)
        if order_id is None and (orig_client_order_id is None or not orig_client_order_id.strip()):
            raise ValueError("order_id or orig_client_order_id is required")
        params: dict[str, Any] = {"symbol": symbol}
        _put_if_not_none(params, "orderId", order_id)
        _put_if_not_none(params, "origClientOrderId", orig_client_order_id)
        raw = await self.signed_request("DELETE", "/fapi/v1/order", params)
        return OrderResponse.model_validate_json(raw)

    async def query_order(
        self,
        symbol: str,
        order_id: int | None = None,
        orig_client_order_id: str | None = None,
    ) -> OrderResponse:
        """GET /fapi/v1/order."""
        self.ensure_symbol_allowed(symbol)
        if order_id is None and (orig_client_order_id is None or not orig_client_order_id.strip()):
            raise ValueError("order_id or orig_client_order_id is required")
        params: dict[str, Any] = {"symbol": symbol}
        _put_if_not_none(params, "orderId", order_id)
        _put_if_not_none(params, "origClientOrderId", orig_client_order_id)
        raw = await self.signed_request("GET", "/fapi/v1/order", params)
        return OrderResponse.model_validate_json(raw)

    async def get_open_orders(self, symbol: str) -> list[OrderResponse]:
        """GET /fapi/v1/openOrders (symbol required and whitelisted)."""
        self.ensure_symbol_allowed(symbol)
        raw = await self.signed_request("GET", "/fapi/v1/openOrders", {"symbol": symbol})
        return [OrderResponse.model_validate(item) for item in json.loads(raw)]

    async def cancel_all_open_orders(self, symbol: str) -> SimpleAck:
        """DELETE /fapi/v1/allOpenOrders."""
        self.ensure_symbol_allowed(symbol)
        raw = await self.signed_request("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol})
        return SimpleAck.model_validate_json(raw)

    # ==================== Settings Endpoint (1) ====================

    async def set_leverage(self, symbol: str, leverage: int) -> SetLeverageResponse:
        """POST /fapi/v1/leverage (1..125)."""
        self.ensure_symbol_allowed(symbol)
        if leverage < 1 or leverage > 125:
            raise ValueError(f"leverage must be between 1 and 125, got {leverage}")
        params = {"symbol": symbol, "leverage": leverage}
        raw = await self.signed_request("POST", "/fapi/v1/leverage", params)
        return SetLeverageResponse.model_validate_json(raw)

    # ==================== History Endpoints (3) ====================

    async def get_user_trades(
        self,
        symbol: str,
        start_time: int | None = None,
        end_time: int | None = None,
        from_id: int | None = None,
        limit: int | None = None,
    ) -> list[UserTrade]:
        """GET /fapi/v1/userTrades."""
        self.ensure_symbol_allowed(symbol)
        params: dict[str, Any] = {"symbol": symbol}
        _put_if_not_none(params, "startTime", start_time)
        _put_if_not_none(params, "endTime", end_time)
        _put_if_not_none(params, "fromId", from_id)
        _put_if_not_none(params, "limit", limit)
        raw = await self.signed_request("GET", "/fapi/v1/userTrades", params)
        return [UserTrade.model_validate(item) for item in json.loads(raw)]

    async def get_all_orders(
        self,
        symbol: str,
        start_time: int | None = None,
        end_time: int | None = None,
        order_id: int | None = None,
        limit: int | None = None,
    ) -> list[OrderResponse]:
        """GET /fapi/v1/allOrders."""
        self.ensure_symbol_allowed(symbol)
        params: dict[str, Any] = {"symbol": symbol}
        _put_if_not_none(params, "orderId", order_id)
        _put_if_not_none(params, "startTime", start_time)
        _put_if_not_none(params, "endTime", end_time)
        _put_if_not_none(params, "limit", limit)
        raw = await self.signed_request("GET", "/fapi/v1/allOrders", params)
        return [OrderResponse.model_validate(item) for item in json.loads(raw)]

    async def get_income(
        self,
        symbol: str | None = None,
        income_type: str | None = None,
        start_time: int | None = None,
        end_time: int | None = None,
        limit: int | None = None,
    ) -> list[IncomeRecord]:
        """GET /fapi/v1/income."""
        params: dict[str, Any] = {}
        if symbol is not None:
            self.ensure_symbol_allowed(symbol)
            params["symbol"] = symbol
        _put_if_not_none(params, "incomeType", income_type)
        _put_if_not_none(params, "startTime", start_time)
        _put_if_not_none(params, "endTime", end_time)
        _put_if_not_none(params, "limit", limit)
        raw = await self.signed_request("GET", "/fapi/v1/income", params)
        return [IncomeRecord.model_validate(item) for item in json.loads(raw)]

    # ==================== Signed HTTP Transport ====================

    async def signed_request(
        self,
        method: str,
        path: str,
        params: Mapping[str, Any] | None,
    ) -> str:
        """Issue HMAC-SHA256 signed request with all params in query string and empty body."""
        if self._signer is None:
            raise RuntimeError("Binance Testnet secret_key is not configured; cannot perform SIGNED request")
        all_params: dict[str, Any] = dict(params) if params is not None else {}
        all_params["recvWindow"] = self.config.recv_window
        all_params["timestamp"] = self._now_ms()

        query = build_query_string(all_params)
        signature = self._signer.sign(query)
        url = f"{self._base_url}{path}?{query}&signature={signature}"
        headers = {
            HEADER_API_KEY: self.config.api_key,
            "Content-Length": "0",
        }
        resp = await self._client.request(method, url, headers=headers, content=b"")
        if resp.status_code >= 400:
            raise self._parse_error(resp)
        return resp.text

    @staticmethod
    def _parse_error(resp: httpx.Response) -> BinanceApiException:
        body = resp.text
        code = -1
        msg: str | None = body
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                raw_code = parsed.get("code")
                if raw_code is not None:
                    code = int(raw_code)
                if "msg" in parsed:
                    msg = parsed.get("msg")
        except Exception:
            pass
        return BinanceApiException(resp.status_code, code, msg)
