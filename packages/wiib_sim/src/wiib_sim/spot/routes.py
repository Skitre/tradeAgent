"""FastAPI routers for /api/crypto/** and /api/bstock/** (raw JSON array for klines)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, Query, Response

from wiib_common.auth import get_current_user_id
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.redis_client import CacheService
from wiib_common.schemas import (
    BStockDTO,
    CryptoOrderRequest,
    CryptoOrderResponse,
    CryptoPositionDTO,
    PageResult,
    Result,
)
from wiib_sim.spot.bstock_service import BStockService
from wiib_sim.spot.kline_cache import KlineCacheService
from wiib_sim.spot.order_service import CryptoOrderService
from wiib_sim.spot.position_service import CryptoPositionService
from wiib_sim.spot.trade_filters import TradeFilterRegistry


def _raw_kline_response(raw: str | None) -> Response:
    if raw is None:
        return Response(content="null", media_type="application/json")
    return Response(content=raw, media_type="application/json")


def create_spot_routers(
    *,
    cache_service: CacheService,
    kline_cache: KlineCacheService,
    bstock_service: BStockService,
    order_service: CryptoOrderService,
    position_service: CryptoPositionService,
) -> list[APIRouter]:
    """Build /api/crypto, /api/crypto/order, /api/bstock, and /api/bstock/order routers."""
    crypto_market = APIRouter(prefix="/api/crypto", tags=["crypto-market"])
    crypto_orders = APIRouter(prefix="/api/crypto/order", tags=["crypto-order"])
    bstock_market = APIRouter(prefix="/api/bstock", tags=["bstock"])
    bstock_orders = APIRouter(prefix="/api/bstock/order", tags=["bstock-order"])

    # ---- /api/crypto ----

    @crypto_market.get("/klines")
    async def crypto_klines(
        symbol: str = Query(default="BTCUSDT"),
        interval: str = Query(default="1m"),
        limit: int = Query(default=500),
        end_time: int | None = Query(default=None, alias="endTime"),
    ) -> Response:
        raw = await kline_cache.spot_klines(symbol, interval, limit, end_time)
        return _raw_kline_response(raw)

    @crypto_market.get("/price", response_model=Result[dict[str, str]])
    async def crypto_price(
        symbol: str = Query(default="BTCUSDT"),
        _user_id: int = Depends(get_current_user_id),
    ) -> Result[dict[str, str]]:
        price = await cache_service.get_crypto_price(symbol.upper())
        if price is None:
            raise BizException(ErrorCode.CRYPTO_PRICE_UNAVAILABLE)
        return Result.ok({"price": format(price, "f")})

    # ---- /api/crypto/order ----

    @crypto_orders.post("/buy", response_model=Result[CryptoOrderResponse])
    async def crypto_buy(
        request: CryptoOrderRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[CryptoOrderResponse]:
        return Result.ok(await order_service.buy(user_id, request))

    @crypto_orders.post("/sell", response_model=Result[CryptoOrderResponse])
    async def crypto_sell(
        request: CryptoOrderRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[CryptoOrderResponse]:
        return Result.ok(await order_service.sell(user_id, request))

    @crypto_orders.post("/cancel/{order_id}", response_model=Result[CryptoOrderResponse])
    async def crypto_cancel(
        order_id: int,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[CryptoOrderResponse]:
        return Result.ok(await order_service.cancel(user_id, order_id))

    @crypto_orders.get("/list", response_model=Result[PageResult[CryptoOrderResponse]])
    async def crypto_order_list(
        symbol: str = Query(...),
        status: str | None = Query(default=None),
        page_num: int = Query(default=1, alias="pageNum"),
        page_size: int = Query(default=10, alias="pageSize"),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[PageResult[CryptoOrderResponse]]:
        return Result.ok(
            await order_service.get_user_orders(
                user_id,
                status=status,
                page_num=page_num,
                page_size=page_size,
                symbol=symbol,
            )
        )

    @crypto_orders.get("/position", response_model=Result[CryptoPositionDTO | None])
    async def crypto_position(
        symbol: str = Query(default="BTCUSDT"),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[CryptoPositionDTO | None]:
        return Result.ok(await position_service.find_by_user_and_symbol(user_id, symbol))

    @crypto_orders.get("/positions", response_model=Result[list[CryptoPositionDTO]])
    async def crypto_positions(
        user_id: int = Depends(get_current_user_id),
    ) -> Result[list[CryptoPositionDTO]]:
        return Result.ok(await position_service.get_user_positions(user_id))

    @crypto_orders.get("/live", response_model=Result[list[CryptoOrderResponse]])
    async def crypto_live() -> Result[list[CryptoOrderResponse]]:
        return Result.ok(await order_service.get_latest_orders())

    # ---- /api/bstock/order (register before /api/bstock/{symbol} wildcard!) ----

    async def _require_bstock(symbol: str) -> None:
        if not await bstock_service.is_bstock_symbol(symbol):
            raise BizException(ErrorCode.CRYPTO_SYMBOL_INVALID)

    @bstock_orders.post("/buy", response_model=Result[CryptoOrderResponse])
    async def bstock_buy(
        request: CryptoOrderRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[CryptoOrderResponse]:
        await _require_bstock(request.symbol)
        return Result.ok(await order_service.buy(user_id, request))

    @bstock_orders.post("/sell", response_model=Result[CryptoOrderResponse])
    async def bstock_sell(
        request: CryptoOrderRequest,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[CryptoOrderResponse]:
        await _require_bstock(request.symbol)
        return Result.ok(await order_service.sell(user_id, request))

    @bstock_orders.post("/cancel/{order_id}", response_model=Result[CryptoOrderResponse])
    async def bstock_cancel(
        order_id: int,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[CryptoOrderResponse]:
        return Result.ok(await order_service.cancel(user_id, order_id))

    @bstock_orders.get("/list", response_model=Result[PageResult[CryptoOrderResponse]])
    async def bstock_order_list(
        symbol: str = Query(...),
        status: str | None = Query(default=None),
        page_num: int = Query(default=1, alias="pageNum"),
        page_size: int = Query(default=10, alias="pageSize"),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[PageResult[CryptoOrderResponse]]:
        return Result.ok(
            await order_service.get_user_orders(
                user_id,
                status=status,
                page_num=page_num,
                page_size=page_size,
                symbol=symbol,
            )
        )

    @bstock_orders.get("/positions", response_model=Result[list[CryptoPositionDTO]])
    async def bstock_positions(
        user_id: int = Depends(get_current_user_id),
    ) -> Result[list[CryptoPositionDTO]]:
        all_pos = await position_service.get_user_positions(user_id)
        filtered = [p for p in all_pos if await bstock_service.is_bstock_symbol(p.symbol)]
        return Result.ok(filtered)

    # ---- /api/bstock ----

    @bstock_market.get("/list", response_model=Result[list[BStockDTO]])
    async def bstock_list() -> Result[list[BStockDTO]]:
        return Result.ok(await bstock_service.list_all())

    @bstock_market.get("/price", response_model=Result[Decimal | None])
    async def bstock_price(symbol: str = Query(...)) -> Result[Decimal | None]:
        return Result.ok(await bstock_service.price(symbol))

    @bstock_market.get("/klines")
    async def bstock_klines(
        symbol: str = Query(...),
        interval: str = Query(default="5m"),
        limit: int = Query(default=500),
        end_time: int | None = Query(default=None, alias="endTime"),
    ) -> Response:
        raw = await kline_cache.spot_klines(symbol, interval, limit, end_time)
        return _raw_kline_response(raw)

    @bstock_market.get("/{symbol}", response_model=Result[BStockDTO])
    async def bstock_detail(symbol: str) -> Result[BStockDTO]:
        return Result.ok(await bstock_service.detail(symbol))

    # Order matters: specific prefixes before /{symbol} wildcard!
    return [crypto_market, crypto_orders, bstock_orders, bstock_market]


def build_trade_filters_payload(registry: TradeFilterRegistry) -> dict[str, Any]:
    """Helper producing the exact `/api/futures/trade-filters` shape."""
    return {
        "futures": {k: v.to_camel_dict() for k, v in registry.all_futures().items()},
        "spot": {k: v.to_camel_dict() for k, v in registry.all_spot().items()},
    }
