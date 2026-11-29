"""Async HTTP client for wiib-sim internal APIs (/internal/futures/**, /internal/behavior/**, /internal/user/**) and SimOrderRetry."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, TypeVar

import httpx

from wiib_common.auth import INTERNAL_TOKEN_HEADER
from wiib_common.config import Settings
from wiib_common.enums import AgentLang, ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.schemas import (
    FuturesAdjustLeverageRequest,
    FuturesBracketDTO,
    FuturesCloseRequest,
    FuturesOpenRequest,
    FuturesOrderProtectionRequest,
    FuturesOrderResponse,
    FuturesPositionDTO,
    FuturesStopLossRequest,
    FuturesTakeProfitRequest,
    PageResult,
    PositionHistoryDTO,
    UserLedgerDTO,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")
_Q8 = Decimal("0.00000001")


class SimBizException(BizException):
    """Business failure returned by wiib-sim (HTTP 200 with Result.code != 0)."""

    def __init__(self, code: int, sim_msg: str | None) -> None:
        self.sim_msg: str | None = sim_msg
        super().__init__(code, msg=f"sim code={code}: {sim_msg}")

    def render(self, catalog: MessageCatalog, lang: AgentLang | None = None) -> str:
        target = lang or AgentLang.ZH
        ec = ErrorCode.of(self.code)
        if ec is None or self.code < 1000:
            return self.sim_msg or ""
        text = catalog.get_for_lang(target, ec.msg_key)
        if self._is_detailed(catalog, ec):
            return catalog.get_for_lang(
                target,
                "error.simDetail",
                {"text": text, "detail": self.sim_msg},
            )
        return text

    def _is_detailed(self, catalog: MessageCatalog, ec: ErrorCode) -> bool:
        if not self.sim_msg or not self.sim_msg.strip():
            return False
        return all(self.sim_msg != catalog.get_for_lang(candidate, ec.msg_key) for candidate in AgentLang)


class SimOrderRetry:
    """Idempotent order retry helper: retries 2x at 2s ONLY on transport errors or code 1106 (ORDER_IN_FLIGHT)."""

    RETRIES: int = 2
    RETRY_INTERVAL_SEC: float = 2.0

    class UnknownOutcome(RuntimeError):
        """Raised when retries are exhausted or interrupted; caller must reconcile before acting."""

        def __init__(self, cause: BaseException | None) -> None:
            super().__init__(str(cause) if cause is not None else "unknown order outcome")
            self.cause = cause

    @classmethod
    async def send(
        cls,
        call: Callable[[], Awaitable[T]],
        *,
        retries: int = RETRIES,
        retry_interval_sec: float = RETRY_INTERVAL_SEC,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> T:
        last: BaseException | None = None
        for attempt in range(retries + 1):
            if attempt > 0:
                try:
                    await sleeper(retry_interval_sec)
                except asyncio.CancelledError:
                    raise cls.UnknownOutcome(last) from None
            try:
                return await call()
            except Exception as exc:
                if not SimTradeClient.is_transport_failure(exc) and not SimTradeClient.is_processing(exc):
                    raise
                last = exc
        raise cls.UnknownOutcome(last)


class SimTradeClient:
    """Async httpx client wrapping all 19 /internal/futures/**, 7 /internal/behavior/**, and /internal/user/{id}/lang endpoints."""

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        token: str = "",
        *,
        http_client: httpx.AsyncClient | None = None,
        connect_timeout: float = 1.0,
        read_timeout: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self.base_url,
            headers={INTERNAL_TOKEN_HEADER: self.token},
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> SimTradeClient:
        return cls(
            base_url=settings.sim_internal_base_url,
            token=settings.internal_api_token,
            http_client=http_client,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {INTERNAL_TOKEN_HEADER: self.token}

    def _url(self, path: str) -> str:
        if self._owns_client:
            return path
        return f"{self.base_url}{path}"

    async def _request_result(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | list[tuple[str, Any]] | None = None,
        json_body: Any = None,
    ) -> Any:
        resp = await self._client.request(
            method,
            self._url(path),
            params=params,
            json=json_body,
            headers=self._headers(),
        )
        resp.raise_for_status()
        if not resp.text or not resp.text.strip():
            raise RuntimeError("sim internal api empty response")
        envelope = json.loads(resp.text, parse_float=Decimal)
        if not isinstance(envelope, dict) or "code" not in envelope:
            raise RuntimeError(f"sim internal api invalid envelope: {resp.text[:200]}")
        code = int(envelope["code"])
        if code != ErrorCode.SUCCESS.code:
            raise SimBizException(code, envelope.get("msg"))
        return envelope.get("data")

    # ==================== All 19 /internal/futures/** Endpoints ====================

    async def open_position(self, user_id: int, request: FuturesOpenRequest) -> FuturesOrderResponse:
        """1. POST /internal/futures/{userId}/open."""
        data = await self._request_result(
            "POST",
            f"/internal/futures/{user_id}/open",
            json_body=request.to_camel_dict(exclude_none=True),
        )
        return FuturesOrderResponse.model_validate(data)

    async def close_position(self, user_id: int, request: FuturesCloseRequest) -> FuturesOrderResponse:
        """2. POST /internal/futures/{userId}/close."""
        data = await self._request_result(
            "POST",
            f"/internal/futures/{user_id}/close",
            json_body=request.to_camel_dict(exclude_none=True),
        )
        return FuturesOrderResponse.model_validate(data)

    async def set_stop_loss(self, user_id: int, request: FuturesStopLossRequest) -> None:
        """3. POST /internal/futures/{userId}/stop-loss."""
        await self._request_result(
            "POST",
            f"/internal/futures/{user_id}/stop-loss",
            json_body=request.to_camel_dict(exclude_none=True),
        )

    async def set_take_profit(self, user_id: int, request: FuturesTakeProfitRequest) -> None:
        """4. POST /internal/futures/{userId}/take-profit."""
        await self._request_result(
            "POST",
            f"/internal/futures/{user_id}/take-profit",
            json_body=request.to_camel_dict(exclude_none=True),
        )

    async def cancel_order(self, user_id: int, order_id: int) -> FuturesOrderResponse:
        """5. POST /internal/futures/{userId}/cancel/{orderId}."""
        data = await self._request_result("POST", f"/internal/futures/{user_id}/cancel/{order_id}")
        return FuturesOrderResponse.model_validate(data)

    async def get_order(self, user_id: int, order_id: int) -> FuturesOrderResponse:
        """6. GET /internal/futures/{userId}/order/{orderId}."""
        data = await self._request_result("GET", f"/internal/futures/{user_id}/order/{order_id}")
        return FuturesOrderResponse.model_validate(data)

    async def get_pending_orders(
        self,
        user_id: int,
        symbol: str | None = None,
    ) -> list[FuturesOrderResponse]:
        """7. GET /internal/futures/{userId}/pending-orders."""
        params = {"symbol": symbol} if symbol is not None else None
        data = await self._request_result("GET", f"/internal/futures/{user_id}/pending-orders", params=params)
        return [FuturesOrderResponse.model_validate(item) for item in (data or [])]

    async def set_order_protection(
        self,
        user_id: int,
        order_id: int,
        request: FuturesOrderProtectionRequest,
    ) -> None:
        """8. POST /internal/futures/{userId}/order/{orderId}/protection."""
        await self._request_result(
            "POST",
            f"/internal/futures/{user_id}/order/{order_id}/protection",
            json_body=request.to_camel_dict(exclude_none=True),
        )

    async def get_group_orders(self, user_id: int, group_id: str) -> list[FuturesOrderResponse]:
        """9. GET /internal/futures/{userId}/orders?groupId=..."""
        data = await self._request_result(
            "GET",
            f"/internal/futures/{user_id}/orders",
            params={"groupId": group_id},
        )
        return [FuturesOrderResponse.model_validate(item) for item in (data or [])]

    async def get_positions(
        self,
        user_id: int,
        symbol: str | None = None,
    ) -> list[FuturesPositionDTO]:
        """10. GET /internal/futures/{userId}/positions."""
        params = {"symbol": symbol} if symbol is not None else None
        data = await self._request_result("GET", f"/internal/futures/{user_id}/positions", params=params)
        return [FuturesPositionDTO.model_validate(item) for item in (data or [])]

    async def get_all_positions(self, user_id: int) -> list[FuturesPositionDTO]:
        """Convenience alias for get_positions(user_id, symbol=None)."""
        return await self.get_positions(user_id, None)

    async def get_closed_positions(
        self,
        user_id: int,
        limit: int = 100,
        *,
        symbol: str | None = None,
    ) -> list[FuturesPositionDTO]:
        """11. GET /internal/futures/{userId}/closed-positions."""
        params: dict[str, Any] = {"limit": limit}
        if symbol is not None:
            params["symbol"] = symbol
        data = await self._request_result("GET", f"/internal/futures/{user_id}/closed-positions", params=params)
        return [FuturesPositionDTO.model_validate(item) for item in (data or [])]

    async def get_balance_detail(self, user_id: int) -> dict[str, Any]:
        """12. GET /internal/futures/{userId}/balance."""
        data = await self._request_result("GET", f"/internal/futures/{user_id}/balance")
        return dict(data or {})

    async def get_equity(self, user_id: int) -> Decimal:
        return self.equity_of(await self.get_balance_detail(user_id))

    @staticmethod
    def equity_of(balance_detail: dict[str, Any]) -> Decimal:
        return Decimal(str(balance_detail["equity"])).quantize(_Q8, rounding=ROUND_HALF_UP)

    async def get_ledger(
        self,
        user_id: int,
        before_id: int | None = None,
        limit: int = 30,
    ) -> list[UserLedgerDTO]:
        """13. GET /internal/futures/{userId}/ledger."""
        params: dict[str, Any] = {"limit": limit}
        if before_id is not None:
            params["beforeId"] = before_id
        data = await self._request_result("GET", f"/internal/futures/{user_id}/ledger", params=params)
        return [UserLedgerDTO.model_validate(item) for item in (data or [])]

    async def get_position_history(
        self,
        user_id: int,
        page_num: int = 1,
        page_size: int = 20,
    ) -> PageResult[PositionHistoryDTO]:
        """14. GET /internal/futures/{userId}/position-history."""
        data = await self._request_result(
            "GET",
            f"/internal/futures/{user_id}/position-history",
            params={"pageNum": page_num, "pageSize": page_size},
        )
        return PageResult[PositionHistoryDTO].model_validate(data)

    async def watch_symbols(self, symbols: Sequence[str]) -> None:
        """15. POST /internal/futures/watch."""
        await self._request_result("POST", "/internal/futures/watch", json_body=list(symbols))

    async def adjust_leverage(self, user_id: int, request: FuturesAdjustLeverageRequest) -> None:
        """16. POST /internal/futures/{userId}/leverage."""
        await self._request_result(
            "POST",
            f"/internal/futures/{user_id}/leverage",
            json_body=request.to_camel_dict(exclude_none=True),
        )

    async def get_brackets(self, symbols: Sequence[str]) -> dict[str, list[FuturesBracketDTO]]:
        """17. GET /internal/futures/brackets?symbols=A,B."""
        params = {"symbols": ",".join(symbols)}
        data = await self._request_result("GET", "/internal/futures/brackets", params=params)
        out: dict[str, list[FuturesBracketDTO]] = {}
        for sym, rows in (data or {}).items():
            out[sym] = [FuturesBracketDTO.model_validate(r) for r in rows]
        return out

    async def ensure_account(self, username: str, initial_balance: Decimal) -> int:
        """18. POST /internal/futures/ensure-account."""
        data = await self._request_result(
            "POST",
            "/internal/futures/ensure-account",
            params={"username": username, "initialBalance": format(initial_balance, "f")},
        )
        return int(data["userId"])

    async def delete_account(self, username: str) -> None:
        """19. POST /internal/futures/delete-account."""
        await self._request_result(
            "POST",
            "/internal/futures/delete-account",
            params={"username": username},
        )

    # ==================== All 7 /internal/behavior/** Endpoints ====================

    async def get_json(self, path: str) -> str:
        """Generic GET internal endpoint returning raw body, or an error JSON string on failure (never raises)."""
        try:
            resp = await self._client.get(self._url(path), headers=self._headers())
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            logger.warning("[SimInternal] request failed path=%s err=%s", path, exc)
            return json.dumps({"error": f"sim internal api 调用失败: {exc}"}, ensure_ascii=False)

    async def get_behavior_user_profile(self, user_id: int) -> str:
        """1. GET /internal/behavior/{userId}/user-profile."""
        return await self.get_json(f"/internal/behavior/{user_id}/user-profile")

    async def get_behavior_portfolio_summary(self, user_id: int) -> str:
        """2. GET /internal/behavior/{userId}/portfolio-summary."""
        return await self.get_json(f"/internal/behavior/{user_id}/portfolio-summary")

    async def get_behavior_asset_snapshots(self, user_id: int) -> str:
        """3. GET /internal/behavior/{userId}/asset-snapshots."""
        return await self.get_json(f"/internal/behavior/{user_id}/asset-snapshots")

    async def get_behavior_crypto_stats(self, user_id: int) -> str:
        """4. GET /internal/behavior/{userId}/crypto-stats."""
        return await self.get_json(f"/internal/behavior/{user_id}/crypto-stats")

    async def get_behavior_bstock_stats(self, user_id: int) -> str:
        """5. GET /internal/behavior/{userId}/bstock-stats."""
        return await self.get_json(f"/internal/behavior/{user_id}/bstock-stats")

    async def get_behavior_futures_stats(self, user_id: int) -> str:
        """6. GET /internal/behavior/{userId}/futures-stats."""
        return await self.get_json(f"/internal/behavior/{user_id}/futures-stats")

    async def get_behavior_prediction_stats(self, user_id: int) -> str:
        """7. GET /internal/behavior/{userId}/prediction-stats."""
        return await self.get_json(f"/internal/behavior/{user_id}/prediction-stats")

    # ==================== /internal/user/{id}/lang ====================

    async def get_user_lang(self, user_id: int) -> str:
        """GET /internal/user/{userId}/lang -> 'zh' | 'en' | ''."""
        try:
            resp = await self._client.get(
                self._url(f"/internal/user/{user_id}/lang"),
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.text.strip()
        except Exception as exc:
            logger.warning("[SimInternal] get_user_lang failed user_id=%d err=%s", user_id, exc)
            return ""

    # ==================== Error Classification & Localization ====================

    @staticmethod
    def is_transport_failure(exc: BaseException) -> bool:
        """True for network/timeout/transport errors where order execution outcome is unknown."""
        return isinstance(exc, (httpx.TransportError, TimeoutError, ConnectionError))

    @staticmethod
    def is_processing(exc: BaseException) -> bool:
        """True ONLY for code 1106 (ORDER_IN_FLIGHT). Explicitly False for 1105 (ORDER_PROCESSING)."""
        return isinstance(exc, BizException) and exc.code == ErrorCode.ORDER_IN_FLIGHT.code

    @staticmethod
    def describe(
        exc: BaseException,
        messages: MessageCatalog | None = None,
        lang: AgentLang = AgentLang.ZH,
    ) -> str:
        catalog = messages or get_message_catalog()
        if isinstance(exc, BizException):
            return exc.render(catalog, lang)
        msg = str(exc)
        return msg if msg else type(exc).__name__


SimInternalClient = SimTradeClient
