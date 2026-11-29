"""TradingView high-importance economic calendar client, repository, and 4h paced collector with 2022 backfill."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import httpx

from wiib_common.db import Database
from wiib_common.runtime import PacedJobGuard
from wiib_common.schemas import CamelModel

logger = logging.getLogger(__name__)


class EconCalendarEvent(CamelModel):
    """Single TradingView economic calendar event matching `econ_calendar_event` table."""

    source_id: str
    event_time: int
    country: str
    currency: str
    title: str
    actual: str | None = None
    forecast: str | None = None
    previous: str | None = None


def _iso_utc_sec(ms: int) -> str:
    dt = datetime.fromtimestamp(ms // 1000, tz=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_ms(raw: str) -> int:
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp() * 1000)


class TradingViewCalendarClient:
    """Async TradingView economic calendar HTTP client (requires Origin: https://www.tradingview.com)."""

    DEFAULT_URL = "https://economic-calendar.tradingview.com/events"
    ORIGIN = "https://www.tradingview.com"
    MAX_TITLE_LEN = 200

    def __init__(
        self,
        *,
        url: str = DEFAULT_URL,
        http_client: httpx.AsyncClient | None = None,
        fetch_raw_fn: Callable[[str], Awaitable[str]] | None = None,
    ) -> None:
        self.url = url
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=10.0))
        self._fetch_raw_fn = fetch_raw_fn

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def build_url(self, from_ms: int, to_ms: int, *, min_importance: int = 1) -> str:
        return f"{self.url}?from={_iso_utc_sec(from_ms)}&to={_iso_utc_sec(to_ms)}&minImportance={min_importance}"

    async def fetch_events(
        self,
        from_ms: int,
        to_ms: int,
        *,
        min_importance: int = 1,
    ) -> list[EconCalendarEvent]:
        full_url = self.build_url(from_ms, to_ms, min_importance=min_importance)
        raw = await (self._fetch_raw_fn(full_url) if self._fetch_raw_fn is not None else self._http_get(full_url))
        return self.parse(raw)

    async def _http_get(self, full_url: str) -> str:
        try:
            resp = await self._client.get(full_url, headers={"Origin": self.ORIGIN})
        except Exception as exc:
            raise RuntimeError(f"calendar fetch failed: {exc}") from exc
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        return resp.text

    @classmethod
    def parse(cls, json_text: str) -> list[EconCalendarEvent]:
        root = json.loads(json_text, parse_float=Decimal)
        arr = root.get("result")
        if not isinstance(arr, list):
            raise ValueError("calendar response missing 'result' list")
        out: list[EconCalendarEvent] = []
        for item in arr:
            if not isinstance(item, dict):
                continue
            try:
                raw_id = item.get("id")
                source_id = str(raw_id) if isinstance(raw_id, int) and not isinstance(raw_id, bool) else raw_id
                date_str = item.get("date")
                country = item.get("country")
                currency = item.get("currency")
                title = item.get("title")
                if not all(isinstance(v, str) and v for v in (source_id, date_str, country, currency, title)):
                    raise ValueError("missing required field")
                assert isinstance(source_id, str)
                assert isinstance(date_str, str)
                assert isinstance(country, str)
                assert isinstance(currency, str)
                assert isinstance(title, str)
                event_time = _parse_iso_ms(date_str)
                scale = item.get("scale")
                unit = item.get("unit")
                scale_s = str(scale) if scale is not None else None
                unit_s = str(unit) if unit is not None else None
                out.append(
                    EconCalendarEvent(
                        source_id=source_id,
                        event_time=event_time,
                        country=country,
                        currency=currency,
                        title=title[: cls.MAX_TITLE_LEN],
                        actual=cls.format_value(item.get("actual"), scale_s, unit_s),
                        forecast=cls.format_value(item.get("forecast"), scale_s, unit_s),
                        previous=cls.format_value(item.get("previous"), scale_s, unit_s),
                    )
                )
            except Exception:
                logger.warning(
                    "[EconCalendar] skipping malformed row id=%s title=%s",
                    item.get("id"),
                    item.get("title"),
                )
        return out

    @staticmethod
    def format_value(
        value: Decimal | int | float | str | None,
        scale: str | None,
        unit: str | None,
    ) -> str | None:
        """Format numeric value as display text: 0 -> '0', 1.4430 -> '1.443', plus scale (K/M/B) and '%'."""
        if value is None or isinstance(value, bool):
            return None
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
        if dec == Decimal("0"):
            base = "0"
        else:
            base = format(dec.normalize(), "f")
            if "." in base:
                base = base.rstrip("0").rstrip(".")
        suffix_scale = scale if scale is not None else ""
        suffix_unit = "%" if unit == "%" else ""
        return f"{base}{suffix_scale}{suffix_unit}"


class EconCalendarRepository:
    """PostgreSQL persistence & queries for `econ_calendar_event` (matches EconCalendarMapper.java)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def upsert(self, event: EconCalendarEvent, *, conn: Any = None) -> int:
        res = await self.db.execute(
            """
            INSERT INTO econ_calendar_event
                (source_id, event_time, country, currency, title, actual, forecast, previous)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ON CONFLICT (source_id) DO UPDATE SET
                event_time = EXCLUDED.event_time,
                country = EXCLUDED.country,
                currency = EXCLUDED.currency,
                title = EXCLUDED.title,
                actual = EXCLUDED.actual,
                forecast = EXCLUDED.forecast,
                previous = EXCLUDED.previous
            """,
            event.source_id,
            event.event_time,
            event.country,
            event.currency,
            event.title,
            event.actual,
            event.forecast,
            event.previous,
            conn=conn,
        )
        return int(res.split()[-1]) if res and res.split()[-1].isdigit() else 0

    async def delete_window_except(
        self,
        from_ms: int,
        to_ms: int,
        keep_ids: Sequence[str],
        *,
        conn: Any = None,
    ) -> int:
        if not keep_ids:
            return 0
        res = await self.db.execute(
            """
            DELETE FROM econ_calendar_event
            WHERE event_time BETWEEN $1 AND $2
              AND NOT (source_id = ANY($3::text[]))
            """,
            from_ms,
            to_ms,
            list(keep_ids),
            conn=conn,
        )
        return int(res.split()[-1]) if res and res.split()[-1].isdigit() else 0

    async def count_pending_actual(self, country: str, from_ms: int, to_ms: int) -> int:
        val = await self.db.fetchval(
            """
            SELECT COUNT(*) FROM econ_calendar_event
            WHERE country = $1
              AND event_time BETWEEN $2 AND $3
              AND actual IS NULL
              AND (forecast IS NOT NULL OR previous IS NOT NULL)
            """,
            country,
            from_ms,
            to_ms,
        )
        return int(val or 0)

    async def select_window(self, from_ms: int, to_ms: int) -> list[EconCalendarEvent]:
        rows = await self.db.fetch(
            """
            SELECT source_id, event_time, country, currency, title, actual, forecast, previous
            FROM econ_calendar_event
            WHERE event_time BETWEEN $1 AND $2
            ORDER BY event_time, source_id
            """,
            from_ms,
            to_ms,
        )
        return [self._row_to_event(r) for r in rows]

    async def select_min_event_time(self) -> int | None:
        val = await self.db.fetchval("SELECT MIN(event_time) FROM econ_calendar_event")
        return int(val) if val is not None else None

    async def select_series(self, country: str, titles: Sequence[str]) -> list[EconCalendarEvent]:
        if not titles:
            return []
        rows = await self.db.fetch(
            """
            SELECT source_id, event_time, country, currency, title, actual, forecast, previous
            FROM econ_calendar_event
            WHERE country = $1 AND title = ANY($2::text[])
            ORDER BY event_time, source_id
            """,
            country,
            list(titles),
        )
        return [self._row_to_event(r) for r in rows]

    async def select_recent_by_title(
        self,
        country: str,
        keyword: str,
        limit: int = 20,
    ) -> list[EconCalendarEvent]:
        rows = await self.db.fetch(
            """
            SELECT source_id, event_time, country, currency, title, actual, forecast, previous
            FROM econ_calendar_event
            WHERE country = $1 AND title ILIKE $2
            ORDER BY event_time DESC, source_id
            LIMIT $3
            """,
            country,
            f"%{keyword}%",
            limit,
        )
        return [self._row_to_event(r) for r in rows]

    @staticmethod
    def _row_to_event(row: Any) -> EconCalendarEvent:
        return EconCalendarEvent(
            source_id=str(row["source_id"]),
            event_time=int(row["event_time"]),
            country=str(row["country"]),
            currency=str(row["currency"]),
            title=str(row["title"]),
            actual=row["actual"],
            forecast=row["forecast"],
            previous=row["previous"],
        )


class EconCalendarCollector:
    """4h @Paced TradingView economic calendar collector + one-shot 2022-01-01 90-day chunk backfill."""

    PACED_KEY = "agent:econ-calendar"
    REDIS_LAST_KEY = "wiib:job:agent:econ-calendar:last"
    DEFAULT_INTERVAL_MS = 14_400_000  # 4 hours
    PAST_MS = 3 * 86_400_000
    FUTURE_MS = 7 * 86_400_000
    BACKFILL_FROM = int(datetime(2022, 1, 1, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
    BACKFILL_CHUNK_MS = 90 * 86_400_000
    BACKFILL_SLACK_MS = 7 * 86_400_000

    def __init__(
        self,
        repo: EconCalendarRepository,
        client: TradingViewCalendarClient | None = None,
        *,
        paced_guard: PacedJobGuard | None = None,
        enabled: bool = True,
        interval_ms: int = DEFAULT_INTERVAL_MS,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.repo = repo
        self.client = client or TradingViewCalendarClient()
        self.paced_guard = paced_guard
        self.enabled = enabled
        self.interval_ms = interval_ms
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))

    async def collect(self) -> bool:
        """Run periodic [now-3d, now+7d] sync gated by PacedJobGuard (`wiib:job:agent:econ-calendar:last`)."""
        if not self.enabled:
            return False
        if self.paced_guard is not None:
            ran, _ = await self.paced_guard.run_if_due(
                self.PACED_KEY,
                self.interval_ms,
                self._collect_once,
                now_ms=self._now_ms(),
            )
            return ran
        await self._collect_once()
        return True

    async def _collect_once(self) -> None:
        now = self._now_ms()
        from_ms = now - self.PAST_MS
        to_ms = now + self.FUTURE_MS
        try:
            events = await self.client.fetch_events(from_ms, to_ms, min_importance=1)
        except Exception as exc:
            logger.warning("[EconCalendar] fetch/parse failed, keeping existing rows: %s", exc)
            return
        if not events:
            logger.warning("[EconCalendar] empty payload for 10-day window, skipping prune")
            return
        db = getattr(self.repo, "db", None)
        if db is not None and getattr(db, "_pool", None) is not None:
            async with db.transaction() as conn:
                for event in events:
                    await self.repo.upsert(event, conn=conn)
                pruned = await self.repo.delete_window_except(
                    from_ms, to_ms, [e.source_id for e in events], conn=conn
                )
        else:
            for event in events:
                await self.repo.upsert(event)
            pruned = await self.repo.delete_window_except(from_ms, to_ms, [e.source_id for e in events])
        logger.info("[EconCalendar] synced %d events (pruned %d ghosts)", len(events), pruned)

    async def sync(self, from_ms: int, to_ms: int) -> list[EconCalendarEvent]:
        """Fetch and upsert events in [from_ms, to_ms]; propagates fetch/parse errors to caller."""
        events = await self.client.fetch_events(from_ms, to_ms, min_importance=1)
        for event in events:
            await self.repo.upsert(event)
        return events

    async def backfill(self) -> tuple[int, int]:
        """One-shot newest->oldest historical backfill back to 2022-01-01 in 90-day chunks."""
        if not self.enabled:
            return (0, 0)
        earliest = await self.repo.select_min_event_time()
        if earliest is not None and earliest < self.BACKFILL_FROM + self.BACKFILL_SLACK_MS:
            return (0, 0)
        chunks = 0
        rows = 0
        to_ms = self._now_ms()
        while to_ms > self.BACKFILL_FROM:
            from_ms = max(self.BACKFILL_FROM, to_ms - self.BACKFILL_CHUNK_MS)
            try:
                events = await self.sync(from_ms, to_ms)
                rows += len(events)
            except Exception as exc:
                logger.warning(
                    "[EconCalendar] backfill chunk %s ~ %s failed, stopping: %s",
                    _iso_utc_sec(from_ms),
                    _iso_utc_sec(to_ms),
                    exc,
                )
                return (chunks, rows)
            chunks += 1
            to_ms -= self.BACKFILL_CHUNK_MS
        logger.info("[EconCalendar] historical backfill complete: %d chunks, %d rows", chunks, rows)
        return (chunks, rows)

    # ==================== Query Helpers ====================

    async def select_window(self, from_ms: int, to_ms: int) -> list[EconCalendarEvent]:
        return await self.repo.select_window(from_ms, to_ms)

    async def count_pending_actual(self, country: str, from_ms: int, to_ms: int) -> int:
        return await self.repo.count_pending_actual(country, from_ms, to_ms)

    async def select_series(self, country: str, titles: Sequence[str]) -> list[EconCalendarEvent]:
        return await self.repo.select_series(country, titles)

    async def select_recent_by_title(
        self,
        country: str,
        keyword: str,
        limit: int = 20,
    ) -> list[EconCalendarEvent]:
        return await self.repo.select_recent_by_title(country, keyword, limit)
