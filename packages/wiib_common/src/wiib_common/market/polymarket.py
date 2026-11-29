"""Polymarket 60s TWAP crypto-price REST client and Gamma event slug fetcher."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PolymarketCryptoPrice:
    """Official 60s TWAP open/close price for a 5-minute BTC prediction window."""

    open_price: Decimal | None
    close_price: Decimal | None
    completed: bool


@dataclass(frozen=True, slots=True)
class GammaEventSnapshot:
    """Gamma slug response with calibrated upstream Date timestamp and Up/Down CLOB token IDs."""

    event: dict[str, Any]
    upstream_time_ms: int | None
    local_received_time_ms: int
    up_token_id: str | None = None
    down_token_id: str | None = None


def _parse_decimal(val: Any) -> Decimal | None:
    if val is None or val == "":
        return None
    try:
        return Decimal(str(val))
    except Exception:
        return None


def _parse_json_array_field(obj: dict[str, Any], key: str) -> list[Any] | None:
    val = obj.get(key)
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else None
        except Exception:
            return None
    return None


def _extract_clob_tokens(event: dict[str, Any], slug: str) -> tuple[str | None, str | None]:
    markets = event.get("markets")
    if not isinstance(markets, list) or not markets:
        return None, None
    market: dict[str, Any] | None = None
    for m in markets:
        if isinstance(m, dict) and m.get("slug") == slug:
            market = m
            break
    if market is None:
        market = markets[0] if isinstance(markets[0], dict) else None
    if market is None:
        return None, None

    outcomes = _parse_json_array_field(market, "outcomes")
    token_ids = _parse_json_array_field(market, "clobTokenIds")
    if not token_ids or len(token_ids) < 2:
        return None, None

    up_id: str | None = None
    down_id: str | None = None
    if outcomes:
        for outcome, tok in zip(outcomes, token_ids, strict=False):
            if outcome is None or tok is None:
                continue
            low = str(outcome).strip().lower()
            if low == "up":
                up_id = str(tok)
            elif low == "down":
                down_id = str(tok)
    if up_id is None and token_ids[0] is not None:
        up_id = str(token_ids[0])
    if down_id is None and token_ids[1] is not None:
        down_id = str(token_ids[1])
    return up_id, down_id


class PolymarketPriceClient:
    """Async REST client for Polymarket 60s TWAP crypto-price API and Gamma event slug API."""

    CRYPTO_PRICE_API = "https://polymarket.com/api/crypto/crypto-price"
    GAMMA_EVENT_API = "https://gamma-api.polymarket.com/events/slug/"
    WINDOW_SECONDS = 300

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(8.0, connect=10.0),
            headers={"User-Agent": "Mozilla/5.0"},
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @classmethod
    def event_slug(cls, window_start: int) -> str:
        return f"btc-updown-5m-{window_start}"

    @classmethod
    def build_price_url(cls, window_start: int) -> str:
        start = datetime.fromtimestamp(window_start, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        end = datetime.fromtimestamp(window_start + cls.WINDOW_SECONDS, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return (
            f"{cls.CRYPTO_PRICE_API}?symbol=BTC&variant=fiveminute"
            f"&eventStartTime={start}&endDate={end}"
            "&twapEnabled=true&twapLookbackSeconds=60"
        )

    async def fetch_crypto_price(self, window_start: int) -> PolymarketCryptoPrice | None:
        """Fetch official 60s TWAP open & close price; returns None on any error."""
        url = self.build_price_url(window_start)
        try:
            resp = await self._client.get(url)
            if resp.status_code != 200:
                return None
            data = resp.json()
            if not isinstance(data, dict):
                return None
            return PolymarketCryptoPrice(
                open_price=_parse_decimal(data.get("openPrice")),
                close_price=_parse_decimal(data.get("closePrice")),
                completed=bool(data.get("completed", False)),
            )
        except Exception as exc:
            logger.warning("Polymarket crypto-price fetch failed windowStart=%d err=%s", window_start, exc)
            return None

    async def fetch_gamma_event(self, slug: str) -> GammaEventSnapshot | None:
        """Fetch Polymarket Gamma event by slug and parse HTTP Date header + Up/Down token IDs."""
        url = f"{self.GAMMA_EVENT_API}{slug}"
        try:
            sent_at = int(time.time() * 1000)
            resp = await self._client.get(url)
            received_at = int(time.time() * 1000)
            if resp.status_code != 200:
                logger.debug("Gamma slug miss slug=%s status=%d", slug, resp.status_code)
                return None
            upstream_ms: int | None = None
            date_hdr = resp.headers.get("Date")
            if date_hdr:
                try:
                    dt = parsedate_to_datetime(date_hdr)
                    upstream_ms = int(dt.timestamp() * 1000) + max(0, received_at - sent_at) // 2
                except Exception:
                    upstream_ms = None
            event = resp.json()
            if not isinstance(event, dict):
                return None
            up_id, down_id = _extract_clob_tokens(event, slug)
            return GammaEventSnapshot(
                event=event,
                upstream_time_ms=upstream_ms,
                local_received_time_ms=received_at,
                up_token_id=up_id,
                down_token_id=down_id,
            )
        except Exception as exc:
            logger.warning("Gamma event fetch failed slug=%s err=%s", slug, exc)
            return None
