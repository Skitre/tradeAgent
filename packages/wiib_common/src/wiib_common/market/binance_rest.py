"""Async Binance REST client with shared 429/418 circuit breaker, weight meter, and slim kline slicer."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from urllib.parse import quote, urlencode, urlparse

import httpx

from wiib_common.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class KlineBar:
    """Typed OHLCV bar shared by feed, sim, quant, and agent."""

    open_time: int
    close_time: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal

    @staticmethod
    def closed(bars: list[KlineBar], now_ms: int) -> list[KlineBar]:
        """Drop trailing in-progress bar if close_time >= now_ms."""
        if bars and bars[-1].close_time >= now_ms:
            return bars[:-1]
        return bars

    @staticmethod
    def low_high_after(bars: Sequence[KlineBar], since_ms: int) -> tuple[Decimal, Decimal] | None:
        """Compute (min_low, max_high) across bars with close_time > since_ms."""
        low: Decimal | None = None
        high: Decimal | None = None
        for b in bars:
            if b.close_time <= since_ms:
                continue
            if low is None or b.low < low:
                low = b.low
            if high is None or b.high > high:
                high = b.high
        if low is None or high is None:
            return None
        return low, high


def parse_raw_klines(raw_json: str | None) -> list[KlineBar]:
    """Parse Binance raw kline JSON array into KlineBar list."""
    if not raw_json or not raw_json.strip():
        return []
    arr = json.loads(raw_json)
    bars: list[KlineBar] = []
    for k in arr:
        bars.append(
            KlineBar(
                open_time=int(k[0]),
                close_time=int(k[6]),
                open=Decimal(str(k[1])),
                high=Decimal(str(k[2])),
                low=Decimal(str(k[3])),
                close=Decimal(str(k[4])),
                volume=Decimal(str(k[5])),
            )
        )
    return bars


@dataclass(frozen=True, slots=True)
class BinanceWeightReading:
    used: int
    at: int
    limit: int


class BinanceWeightMeter:
    """Tracks Binance fapi X-MBX-USED-WEIGHT-1M response header (limit 2400/min, stale after 60s)."""

    HEADER = "X-MBX-USED-WEIGHT-1M"
    LIMIT_PER_MINUTE = 2400
    FRESH_MS = 60_000
    WARN_PERCENT = 50

    def __init__(self, now_ms: Callable[[], int] | None = None) -> None:
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._used: int = 0
        self._at: int = 0
        self._warned_minute: int = -1

    def record(self, header_value: str | None) -> None:
        if header_value is None:
            return
        try:
            value = int(header_value.strip())
        except ValueError:
            return
        now = self._now_ms()
        self._used = value
        self._at = now
        minute = now // 60_000
        if value * 100 >= self.LIMIT_PER_MINUTE * self.WARN_PERCENT and minute != self._warned_minute:
            self._warned_minute = minute
            pct = value * 100 // self.LIMIT_PER_MINUTE
            logger.warning("[Binance] fapi used weight %d/%d (%d%%)", value, self.LIMIT_PER_MINUTE, pct)

    def reading(self) -> BinanceWeightReading:
        now = self._now_ms()
        used = self._used if (self._at > 0 and (now - self._at) < self.FRESH_MS) else 0
        return BinanceWeightReading(used=used, at=self._at, limit=self.LIMIT_PER_MINUTE)


class BinanceRestClient:
    """Async Binance Spot/Futures/Data REST client with 429/418 circuit breaker & weight meter."""

    COOLDOWN_MS = 120_000
    LONG_SHORT_RATIO_5M_LIMIT = 288
    FEAR_GREED_URL = "https://api.alternative.me/fng/"

    def __init__(
        self,
        *,
        rest_base_url: str = "https://api.binance.com",
        futures_rest_base_url: str = "https://fapi.binance.com",
        http_client: httpx.AsyncClient | None = None,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.rest_base_url = rest_base_url.rstrip("/")
        self.futures_rest_base_url = futures_rest_base_url.rstrip("/") if futures_rest_base_url else ""
        self._futures_host = urlparse(self.futures_rest_base_url).hostname if self.futures_rest_base_url else None
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0))
        self._blocked_until: int = 0
        self.weight = BinanceWeightMeter(now_ms=self._now_ms)

    @classmethod
    def from_settings(cls, settings: Settings) -> BinanceRestClient:
        return cls(
            rest_base_url=settings.binance_rest_base_url,
            futures_rest_base_url=settings.binance_futures_rest_base_url,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @property
    def blocked(self) -> bool:
        return self._now_ms() < self._blocked_until

    @property
    def blocked_until(self) -> int:
        return self._blocked_until

    @staticmethod
    def _retry_after_ms(response: httpx.Response) -> int:
        raw = response.headers.get("Retry-After")
        if raw is None:
            return 0
        try:
            return max(0, int(raw.strip()) * 1000)
        except ValueError:
            return 0

    async def _raw_get(self, url: str) -> httpx.Response:
        resp = await self._client.get(url)
        if self._futures_host and urlparse(url).hostname == self._futures_host:
            self.weight.record(resp.headers.get(BinanceWeightMeter.HEADER))
        return resp

    async def _get_guarded(self, url: str) -> str | None:
        now = self._now_ms()
        if now < self._blocked_until:
            logger.debug("Binance cooldown active (%dms left), skipping %s", self._blocked_until - now, url)
            return None
        try:
            resp = await self._raw_get(url)
            if resp.status_code in (429, 418):
                wait_ms = max(self.COOLDOWN_MS, self._retry_after_ms(resp))
                self._blocked_until = max(self._blocked_until, self._now_ms() + wait_ms)
                logger.error("Binance rate-limited (%d); circuit open for %dms", resp.status_code, wait_ms)
                return None
            if resp.status_code >= 400:
                logger.warning("Binance request failed %d: %s", resp.status_code, url)
                return None
            return resp.text
        except Exception as exc:
            logger.warning("Binance request exception for %s: %s", url, exc)
            return None

    @staticmethod
    def slim_klines(raw_json: str | None) -> str | None:
        """Keep columns 0..9 (drop cols 10..11) matching BinanceRestClient.getSlimKlines()."""
        if raw_json is None:
            return None
        root = json.loads(raw_json)
        slim = [row[:10] for row in root]
        return json.dumps(slim, separators=(",", ":"))

    # ==================== Spot /api/v3/* ====================

    async def get_klines(
        self,
        symbol: str,
        interval: str,
        limit: int = 500,
        end_time: int | None = None,
    ) -> str | None:
        params: dict[str, str | int] = {
            "symbol": symbol,
            "interval": interval,
            "limit": min(limit, 1000),
        }
        if end_time is not None:
            params["endTime"] = end_time
        url = f"{self.rest_base_url}/api/v3/klines?{urlencode(params)}"
        return await self._get_guarded(url)

    async def get_klines_light(
        self,
        symbol: str,
        interval: str,
        limit: int = 500,
        end_time: int | None = None,
    ) -> str | None:
        return self.slim_klines(await self.get_klines(symbol, interval, limit, end_time))

    async def get_ticker_price(self, symbol: str) -> str | None:
        url = f"{self.rest_base_url}/api/v3/ticker/price?{urlencode({'symbol': symbol})}"
        return await self._get_guarded(url)

    async def get_24h_ticker(self, symbol: str) -> str | None:
        url = f"{self.rest_base_url}/api/v3/ticker/24hr?{urlencode({'symbol': symbol})}"
        return await self._get_guarded(url)

    async def get_24h_tickers(self, symbols: Sequence[str]) -> str | None:
        if not symbols:
            return None
        arr = json.dumps(list(symbols), separators=(",", ":"))
        url = f"{self.rest_base_url}/api/v3/ticker/24hr?symbols={quote(arr, safe='')}"
        return await self._get_guarded(url)

    async def get_orderbook(self, symbol: str, limit: int = 100) -> str | None:
        params = {"symbol": symbol, "limit": min(limit, 400)}
        url = f"{self.rest_base_url}/api/v3/depth?{urlencode(params)}"
        return await self._get_guarded(url)

    async def get_spot_exchange_info(self, symbols: Sequence[str]) -> str | None:
        if not symbols:
            return None
        arr = json.dumps(list(symbols), separators=(",", ":"))
        url = f"{self.rest_base_url}/api/v3/exchangeInfo?symbols={quote(arr, safe='')}"
        return await self._get_guarded(url)

    async def spot_bars_1m(self, symbol: str, from_ms: int, to_ms: int) -> list[KlineBar]:
        return await self._bars_1m(self.rest_base_url, "/api/v3/klines", symbol, from_ms, to_ms)

    # ==================== Futures /fapi/v1/* ====================

    async def get_futures_klines(
        self,
        symbol: str,
        interval: str,
        limit: int = 500,
        end_time: int | None = None,
    ) -> str | None:
        if not self.futures_rest_base_url:
            return None
        params: dict[str, str | int] = {
            "symbol": symbol,
            "interval": interval,
            "limit": min(limit, 1500),
        }
        if end_time is not None:
            params["endTime"] = end_time
        url = f"{self.futures_rest_base_url}/fapi/v1/klines?{urlencode(params)}"
        return await self._get_guarded(url)

    async def get_futures_klines_light(
        self,
        symbol: str,
        interval: str,
        limit: int = 500,
        end_time: int | None = None,
    ) -> str | None:
        return self.slim_klines(await self.get_futures_klines(symbol, interval, limit, end_time))

    async def futures_bars_1m(self, symbol: str, from_ms: int, to_ms: int) -> list[KlineBar]:
        return await self._bars_1m(self.futures_rest_base_url, "/fapi/v1/klines", symbol, from_ms, to_ms)

    async def mark_bars_1m(self, symbol: str, from_ms: int, to_ms: int) -> list[KlineBar]:
        return await self._bars_1m(self.futures_rest_base_url, "/fapi/v1/markPriceKlines", symbol, from_ms, to_ms)

    async def _bars_1m(
        self,
        base_url: str,
        path: str,
        symbol: str,
        from_ms: int,
        to_ms: int,
    ) -> list[KlineBar]:
        if not base_url:
            return []
        start_time = (from_ms // 60_000) * 60_000
        limit = max(1, min(1500, (to_ms - start_time) // 60_000 + 1))
        params = {
            "symbol": symbol,
            "interval": "1m",
            "startTime": start_time,
            "endTime": to_ms,
            "limit": limit,
        }
        url = f"{base_url}{path}?{urlencode(params)}"
        return parse_raw_klines(await self._get_guarded(url))

    async def get_futures_exchange_info(self) -> str | None:
        if not self.futures_rest_base_url:
            return None
        return await self._get_guarded(f"{self.futures_rest_base_url}/fapi/v1/exchangeInfo")

    async def get_premium_index(self, symbol: str) -> str | None:
        if not self.futures_rest_base_url:
            return None
        url = f"{self.futures_rest_base_url}/fapi/v1/premiumIndex?{urlencode({'symbol': symbol})}"
        return await self._get_guarded(url)

    async def get_futures_24h_ticker(self, symbol: str) -> str | None:
        if not self.futures_rest_base_url:
            return None
        url = f"{self.futures_rest_base_url}/fapi/v1/ticker/24hr?{urlencode({'symbol': symbol})}"
        return await self._get_guarded(url)

    async def get_futures_orderbook(self, symbol: str, limit: int = 100) -> str | None:
        if not self.futures_rest_base_url:
            return None
        params = {"symbol": symbol, "limit": min(limit, 1000)}
        url = f"{self.futures_rest_base_url}/fapi/v1/depth?{urlencode(params)}"
        return await self._get_guarded(url)

    async def get_funding_rate_history(self, symbol: str, limit: int = 100) -> str | None:
        if not self.futures_rest_base_url:
            return None
        params = {"symbol": symbol, "limit": min(limit, 100)}
        url = f"{self.futures_rest_base_url}/fapi/v1/fundingRate?{urlencode(params)}"
        return await self._get_guarded(url)

    # ==================== Futures Data /futures/data/* ====================

    async def get_open_interest_hist(self, symbol: str, period: str, limit: int = 30) -> str | None:
        if not self.futures_rest_base_url:
            return None
        params = {"symbol": symbol, "period": period, "limit": limit}
        url = f"{self.futures_rest_base_url}/futures/data/openInterestHist?{urlencode(params)}"
        return await self._get_guarded(url)

    async def get_long_short_ratio(
        self,
        symbol: str,
        period: str = "5m",
        limit: int = LONG_SHORT_RATIO_5M_LIMIT,
    ) -> str | None:
        if not self.futures_rest_base_url:
            return None
        params = {"symbol": symbol, "period": period, "limit": limit}
        url = f"{self.futures_rest_base_url}/futures/data/globalLongShortAccountRatio?{urlencode(params)}"
        return await self._get_guarded(url)

    async def get_top_trader_position_ratio(self, symbol: str, period: str, limit: int = 30) -> str | None:
        if not self.futures_rest_base_url:
            return None
        params = {"symbol": symbol, "period": period, "limit": limit}
        url = f"{self.futures_rest_base_url}/futures/data/topLongShortPositionRatio?{urlencode(params)}"
        return await self._get_guarded(url)

    async def get_taker_long_short_ratio(self, symbol: str, period: str, limit: int = 30) -> str | None:
        if not self.futures_rest_base_url:
            return None
        params = {"symbol": symbol, "period": period, "limit": limit}
        url = f"{self.futures_rest_base_url}/futures/data/takerlongshortRatio?{urlencode(params)}"
        return await self._get_guarded(url)

    # ==================== Third-Party (Bypasses Binance Circuit Breaker) ====================

    async def get_fear_greed_index(self, limit: int = 1) -> str | None:
        """Fetch Alternative.me Fear & Greed Index without touching Binance's circuit breaker."""
        url = f"{self.FEAR_GREED_URL}?{urlencode({'limit': limit, 'format': 'json'})}"
        try:
            resp = await self._client.get(url)
            if resp.status_code >= 400:
                logger.warning("Fear & Greed API failed %d", resp.status_code)
                return None
            return resp.text
        except Exception as exc:
            logger.warning("Fear & Greed API exception: %s", exc)
            return None
