"""PostgreSQL kline_history persistence, range queries, gap detection, and Binance backfill."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from wiib_common.db import Database
from wiib_common.market.binance_rest import BinanceRestClient, KlineBar, parse_raw_klines

logger = logging.getLogger(__name__)

_INSERT_SQL = """
INSERT INTO kline_history
    (symbol, interval_code, open_time, close_time, open, high, low, close, volume)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
ON CONFLICT (symbol, interval_code, open_time) DO NOTHING
"""


class KlineHistoryStore:
    """Async PostgreSQL kline_history store matching com.mawai.wiibcommon.market.KlineHistoryStore."""

    DEFAULT_INTERVAL = "5m"
    DEFAULT_BAR_MILLIS = 5 * 60_000
    PAGE = 1500
    FLUSH = 3000

    def __init__(self, db: Database, binance_rest: BinanceRestClient | None = None) -> None:
        self.db = db
        self.binance_rest = binance_rest

    @staticmethod
    def normalize_symbol(symbol: str | None) -> str:
        if symbol is None or not symbol.strip():
            raise ValueError("kline symbol must not be empty")
        return symbol.strip().upper()

    @staticmethod
    def normalize_interval(interval_code: str | None) -> str:
        if interval_code is None or not interval_code.strip():
            raise ValueError("kline interval_code must not be empty")
        return interval_code.strip().lower()

    @staticmethod
    def align_up(ms: int, bar_ms: int) -> int:
        return ((ms + bar_ms - 1) // bar_ms) * bar_ms

    @staticmethod
    def missing_ranges(
        first_open: int,
        last_open: int,
        bar_ms: int,
        existing: set[int],
    ) -> list[tuple[int, int]]:
        """Merge missing grid open_times in [first_open..last_open] into contiguous [from, to) gaps."""
        gaps: list[tuple[int, int]] = []
        run_start: int | None = None
        t = first_open
        while t <= last_open:
            if t not in existing:
                if run_start is None:
                    run_start = t
            elif run_start is not None:
                gaps.append((run_start, t))
                run_start = None
            t += bar_ms
        if run_start is not None:
            gaps.append((run_start, last_open + bar_ms))
        return gaps

    async def upsert_bars(
        self,
        symbol: str,
        interval_code: str,
        bars: Sequence[KlineBar],
    ) -> int:
        """Idempotently insert KlineBar rows (ON CONFLICT DO NOTHING)."""
        if not bars:
            return 0
        norm_sym = self.normalize_symbol(symbol)
        norm_iv = self.normalize_interval(interval_code)
        rows = [
            (
                norm_sym,
                norm_iv,
                b.open_time,
                b.close_time,
                b.open,
                b.high,
                b.low,
                b.close,
                b.volume,
            )
            for b in bars
        ]
        await self.db.executemany(_INSERT_SQL, rows)
        return len(rows)

    async def save_closed_bar(self, symbol: str, interval_code: str, bar: KlineBar | None) -> int:
        if bar is None:
            return 0
        return await self.upsert_bars(symbol, interval_code, [bar])

    async def load(
        self,
        symbol: str,
        interval_code: str,
        from_ms: int,
        to_ms: int,
    ) -> list[KlineBar]:
        """Load bars in [from_ms, to_ms) ordered by open_time ASC."""
        norm_sym = self.normalize_symbol(symbol)
        norm_iv = self.normalize_interval(interval_code)
        records = await self.db.fetch(
            """
            SELECT open_time, close_time, open, high, low, close, volume
            FROM kline_history
            WHERE symbol = $1 AND interval_code = $2
              AND open_time >= $3 AND open_time < $4
            ORDER BY open_time ASC
            """,
            norm_sym,
            norm_iv,
            from_ms,
            to_ms,
        )
        return [
            KlineBar(
                open_time=int(r["open_time"]),
                close_time=int(r["close_time"]),
                open=r["open"],
                high=r["high"],
                low=r["low"],
                close=r["close"],
                volume=r["volume"],
            )
            for r in records
        ]

    async def earliest_open_time(self, symbol: str, interval_code: str = DEFAULT_INTERVAL) -> int | None:
        val = await self.db.fetchval(
            """
            SELECT open_time FROM kline_history
            WHERE symbol = $1 AND interval_code = $2
            ORDER BY open_time ASC LIMIT 1
            """,
            self.normalize_symbol(symbol),
            self.normalize_interval(interval_code),
        )
        return int(val) if val is not None else None

    async def latest_open_time(self, symbol: str, interval_code: str = DEFAULT_INTERVAL) -> int | None:
        val = await self.db.fetchval(
            """
            SELECT open_time FROM kline_history
            WHERE symbol = $1 AND interval_code = $2
            ORDER BY open_time DESC LIMIT 1
            """,
            self.normalize_symbol(symbol),
            self.normalize_interval(interval_code),
        )
        return int(val) if val is not None else None

    async def latest_close_time(self, symbol: str, interval_code: str = DEFAULT_INTERVAL) -> int | None:
        val = await self.db.fetchval(
            """
            SELECT close_time FROM kline_history
            WHERE symbol = $1 AND interval_code = $2
            ORDER BY open_time DESC LIMIT 1
            """,
            self.normalize_symbol(symbol),
            self.normalize_interval(interval_code),
        )
        return int(val) if val is not None else None

    async def coverage(
        self,
        symbols: Sequence[str],
        interval_code: str = DEFAULT_INTERVAL,
    ) -> list[dict[str, Any]]:
        """Return earliestMs / latestMs coverage for each symbol."""
        out: list[dict[str, Any]] = []
        for sym in symbols:
            norm = self.normalize_symbol(sym)
            earliest = await self.earliest_open_time(norm, interval_code)
            latest = await self.latest_close_time(norm, interval_code)
            out.append({"symbol": norm, "earliestMs": earliest, "latestMs": latest})
        return out

    async def backfill(self, symbol: str, from_ms: int, to_ms: int) -> int:
        """Paginate backwards over Binance Futures 5m klines across [from_ms, to_ms)."""
        if self.binance_rest is None:
            raise RuntimeError("BinanceRestClient is required for backfill()")
        norm_sym = self.normalize_symbol(symbol)
        cursor = to_ms
        total = 0
        buffer: list[KlineBar] = []

        while cursor > from_ms:
            raw = await self.binance_rest.get_futures_klines(
                norm_sym,
                self.DEFAULT_INTERVAL,
                self.PAGE,
                cursor,
            )
            bars = parse_raw_klines(raw)
            if not bars:
                break
            oldest = bars[0].open_time
            for b in bars:
                if b.open_time < from_ms or b.close_time >= to_ms:
                    continue
                buffer.append(b)
            if len(buffer) >= self.FLUSH:
                total += await self.upsert_bars(norm_sym, self.DEFAULT_INTERVAL, buffer)
                buffer.clear()
            if oldest <= from_ms:
                break
            cursor = oldest - 1

        if buffer:
            total += await self.upsert_bars(norm_sym, self.DEFAULT_INTERVAL, buffer)
        logger.info("backfill %s %s [%d, %d) rows=%d", norm_sym, self.DEFAULT_INTERVAL, from_ms, to_ms, total)
        return total

    async def backfill_missing(self, symbol: str, from_ms: int, to_ms: int) -> int:
        """Find missing 5m bars in [from_ms, to_ms) and backfill only the gaps."""
        norm_sym = self.normalize_symbol(symbol)
        first_open = self.align_up(from_ms, self.DEFAULT_BAR_MILLIS)
        last_open = (to_ms // self.DEFAULT_BAR_MILLIS) * self.DEFAULT_BAR_MILLIS - self.DEFAULT_BAR_MILLIS
        if first_open > last_open:
            return 0
        rows = await self.db.fetch(
            """
            SELECT open_time FROM kline_history
            WHERE symbol = $1 AND interval_code = $2
              AND open_time >= $3 AND open_time <= $4
            """,
            norm_sym,
            self.DEFAULT_INTERVAL,
            first_open,
            last_open,
        )
        existing = {int(r["open_time"]) for r in rows}
        gaps = self.missing_ranges(first_open, last_open, self.DEFAULT_BAR_MILLIS, existing)
        total = 0
        for g_from, g_to in gaps:
            total += await self.backfill(norm_sym, g_from, g_to)
        logger.info(
            "backfill_missing %s %s gaps=%d inserted=%d",
            norm_sym,
            self.DEFAULT_INTERVAL,
            len(gaps),
            total,
        )
        return total
