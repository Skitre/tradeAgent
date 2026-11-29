"""News collector (30m paced BlockBeats ingest), batch-5 English translator, and public news/calendar routes."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Query, Request

from wiib_agent.byok.admin_runtime import AiAgentRuntimeManager, NamedModel
from wiib_agent.llm.prompts import PromptCatalog, get_prompt_catalog
from wiib_agent.llm.types import Message
from wiib_common.db import Database
from wiib_common.enums import AgentLang
from wiib_common.runtime import PacedJobGuard
from wiib_common.schemas import CamelModel, NewsEventItem, Result

logger = logging.getLogger(__name__)

SOURCE_ZONE = ZoneInfo("Asia/Singapore")
SOURCE_TIME_FMT = "%Y-%m-%d %H:%M:%S"


# ==================== Domain Models & Protocols ====================


@dataclass(frozen=True, slots=True)
class NewsFlashInput:
    """Normalized BlockBeats flash record consumed by NewsEventCollector."""

    id: int
    title: str | None
    plain_content: str | Callable[[], str]
    url: str | None
    create_time: str | None


@dataclass(frozen=True, slots=True)
class UntranslatedNewsRow:
    source_id: int
    title: str
    content: str


@dataclass(frozen=True, slots=True)
class TranslatedNews:
    title_en: str | None
    content_en: str | None
    model: str


@dataclass(frozen=True, slots=True)
class BackfillResult:
    fetched: int
    inserted: int
    failed: bool = False


class EconCalendarEventView(CamelModel):
    """Row from `econ_calendar_event` serialized in camelCase."""

    id: int | None = None
    source_id: str | None = None
    event_time: int
    country: str
    currency: str
    title: str
    actual: str | None = None
    forecast: str | None = None
    previous: str | None = None


class EconCalendarView(CamelModel):
    """Home economic calendar card response: past 6 + upcoming 6 in chronological order."""

    past: list[EconCalendarEventView]
    upcoming: list[EconCalendarEventView]


class NewsCacheProtocol(Protocol):
    async def get_flashes(self) -> list[NewsFlashInput]: ...


class BlockBeatsClientProtocol(Protocol):
    async def fetch_important(self, page: int, size: int) -> list[NewsFlashInput] | None: ...


class NewsEventRepository(Protocol):
    async def select_existing_source_ids(self, source_ids: Sequence[int]) -> set[int]: ...
    async def insert_ignore(
        self,
        source_id: int,
        title: str,
        content: str | None,
        url: str | None,
        published_at: int,
    ) -> int: ...
    async def select_untranslated(self, limit: int) -> list[UntranslatedNewsRow]: ...
    async def update_translation(
        self,
        source_id: int,
        title_en: str | None,
        content_en: str | None,
        translated_model: str,
    ) -> None: ...
    async def select_latest(self, limit: int) -> list[NewsEventItem]: ...
    async def select_in_range(self, from_ms: int, to_ms: int, limit: int) -> list[NewsEventItem]: ...
    async def search_archive(
        self,
        *,
        keyword: str | None,
        from_ms: int,
        to_ms: int,
        limit: int,
    ) -> list[NewsEventItem]: ...


class EconCalendarRepository(Protocol):
    async def select_window(self, from_ms: int, to_ms: int) -> list[EconCalendarEventView]: ...
    async def select_series(self, country: str, titles: Sequence[str]) -> list[EconCalendarEventView]: ...
    async def select_recent_by_title(
        self,
        country: str,
        keyword: str,
        limit: int,
    ) -> list[EconCalendarEventView]: ...


# ==================== PostgreSQL Repositories ====================


class PgNewsEventRepository:
    """PostgreSQL asyncpg repository for `news_event`."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _to_item(rec: Any) -> NewsEventItem:
        return NewsEventItem(
            id=int(rec["id"]),
            title=str(rec["title"]),
            content=rec["content"],
            title_en=rec["title_en"],
            content_en=rec["content_en"],
            url=rec["url"],
            published_at=int(rec["published_at"]),
        )

    async def select_existing_source_ids(self, source_ids: Sequence[int]) -> set[int]:
        if not source_ids:
            return set()
        rows = await self._db.fetch(
            "SELECT source_id FROM news_event WHERE source_id = ANY($1::bigint[])",
            list(source_ids),
        )
        return {int(r["source_id"]) for r in rows}

    async def insert_ignore(
        self,
        source_id: int,
        title: str,
        content: str | None,
        url: str | None,
        published_at: int,
    ) -> int:
        status = await self._db.execute(
            """
            INSERT INTO news_event (source_id, title, content, url, published_at)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (source_id) DO NOTHING
            """,
            source_id,
            title,
            content,
            url,
            published_at,
        )
        # asyncpg returns "INSERT 0 1" or "INSERT 0 0"
        return 1 if status.endswith(" 1") else 0

    async def select_untranslated(self, limit: int) -> list[UntranslatedNewsRow]:
        rows = await self._db.fetch(
            """
            SELECT source_id, title, COALESCE(content, '') AS content
              FROM news_event
             WHERE translated_model IS NULL
             ORDER BY published_at DESC
             LIMIT $1
            """,
            limit,
        )
        return [
            UntranslatedNewsRow(
                source_id=int(r["source_id"]),
                title=str(r["title"]),
                content=str(r["content"]),
            )
            for r in rows
        ]

    async def update_translation(
        self,
        source_id: int,
        title_en: str | None,
        content_en: str | None,
        translated_model: str,
    ) -> None:
        await self._db.execute(
            """
            UPDATE news_event
               SET title_en = $2,
                   content_en = $3,
                   translated_model = $4
             WHERE source_id = $1
            """,
            source_id,
            title_en,
            content_en,
            translated_model,
        )

    async def select_latest(self, limit: int) -> list[NewsEventItem]:
        rows = await self._db.fetch(
            """
            SELECT id, title, content, title_en, content_en, url, published_at
              FROM news_event
             ORDER BY published_at DESC
             LIMIT $1
            """,
            limit,
        )
        return [self._to_item(r) for r in rows]

    async def select_in_range(self, from_ms: int, to_ms: int, limit: int) -> list[NewsEventItem]:
        rows = await self._db.fetch(
            """
            SELECT id, title, content, title_en, content_en, url, published_at
              FROM news_event
             WHERE published_at >= $1 AND published_at < $2
             ORDER BY published_at DESC
             LIMIT $3
            """,
            from_ms,
            to_ms,
            limit,
        )
        return [self._to_item(r) for r in rows]

    async def search_archive(
        self,
        *,
        keyword: str | None,
        from_ms: int,
        to_ms: int,
        limit: int,
    ) -> list[NewsEventItem]:
        if keyword:
            pattern = f"%{keyword}%"
            rows = await self._db.fetch(
                """
                SELECT id, title, content, title_en, content_en, url, published_at
                  FROM news_event
                 WHERE published_at >= $1 AND published_at < $2
                   AND (
                       title ILIKE $3 OR COALESCE(content, '') ILIKE $3
                       OR COALESCE(title_en, '') ILIKE $3 OR COALESCE(content_en, '') ILIKE $3
                   )
                 ORDER BY published_at DESC
                 LIMIT $4
                """,
                from_ms,
                to_ms,
                pattern,
                limit,
            )
        else:
            rows = await self._db.fetch(
                """
                SELECT id, title, content, title_en, content_en, url, published_at
                  FROM news_event
                 WHERE published_at >= $1 AND published_at < $2
                 ORDER BY published_at DESC
                 LIMIT $3
                """,
                from_ms,
                to_ms,
                limit,
            )
        return [self._to_item(r) for r in rows]


class PgEconCalendarRepository:
    """PostgreSQL asyncpg repository for `econ_calendar_event`."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _to_view(rec: Any) -> EconCalendarEventView:
        return EconCalendarEventView(
            id=int(rec["id"]) if rec.get("id") is not None else None,
            source_id=rec.get("source_id"),
            event_time=int(rec["event_time"]),
            country=str(rec["country"]),
            currency=str(rec["currency"]),
            title=str(rec["title"]),
            actual=rec["actual"],
            forecast=rec["forecast"],
            previous=rec["previous"],
        )

    async def select_window(self, from_ms: int, to_ms: int) -> list[EconCalendarEventView]:
        rows = await self._db.fetch(
            """
            SELECT id, source_id, event_time, country, currency, title, actual, forecast, previous
              FROM econ_calendar_event
             WHERE event_time >= $1 AND event_time <= $2
             ORDER BY event_time ASC, id ASC
            """,
            from_ms,
            to_ms,
        )
        return [self._to_view(r) for r in rows]

    async def select_series(self, country: str, titles: Sequence[str]) -> list[EconCalendarEventView]:
        if not titles:
            return []
        rows = await self._db.fetch(
            """
            SELECT id, source_id, event_time, country, currency, title, actual, forecast, previous
              FROM econ_calendar_event
             WHERE country = $1 AND title = ANY($2::text[])
             ORDER BY event_time ASC, id ASC
            """,
            country,
            list(titles),
        )
        return [self._to_view(r) for r in rows]

    async def select_recent_by_title(
        self,
        country: str,
        keyword: str,
        limit: int,
    ) -> list[EconCalendarEventView]:
        rows = await self._db.fetch(
            """
            SELECT id, source_id, event_time, country, currency, title, actual, forecast, previous
              FROM econ_calendar_event
             WHERE country = $1 AND title ILIKE $2
             ORDER BY event_time DESC, id DESC
             LIMIT $3
            """,
            country,
            f"%{keyword}%",
            limit,
        )
        return [self._to_view(r) for r in rows]


# ==================== In-Memory Repositories (Testing) ====================


class InMemoryNewsEventRepository:
    def __init__(self) -> None:
        self._seq = 0
        self.rows: dict[int, dict[str, Any]] = {}

    async def select_existing_source_ids(self, source_ids: Sequence[int]) -> set[int]:
        return {sid for sid in source_ids if sid in self.rows}

    async def insert_ignore(
        self,
        source_id: int,
        title: str,
        content: str | None,
        url: str | None,
        published_at: int,
    ) -> int:
        if source_id in self.rows:
            return 0
        self._seq += 1
        self.rows[source_id] = {
            "id": self._seq,
            "source_id": source_id,
            "title": title,
            "content": content,
            "title_en": None,
            "content_en": None,
            "url": url,
            "published_at": published_at,
            "translated_model": None,
        }
        return 1

    async def select_untranslated(self, limit: int) -> list[UntranslatedNewsRow]:
        untranslated = [r for r in self.rows.values() if r["translated_model"] is None]
        untranslated.sort(key=lambda r: r["published_at"], reverse=True)
        return [
            UntranslatedNewsRow(source_id=r["source_id"], title=r["title"], content=r["content"] or "")
            for r in untranslated[:limit]
        ]

    async def update_translation(
        self,
        source_id: int,
        title_en: str | None,
        content_en: str | None,
        translated_model: str,
    ) -> None:
        if source_id in self.rows:
            self.rows[source_id]["title_en"] = title_en
            self.rows[source_id]["content_en"] = content_en
            self.rows[source_id]["translated_model"] = translated_model

    @staticmethod
    def _to_item(r: dict[str, Any]) -> NewsEventItem:
        return NewsEventItem(
            id=r["id"],
            title=r["title"],
            content=r["content"],
            title_en=r["title_en"],
            content_en=r["content_en"],
            url=r["url"],
            published_at=r["published_at"],
        )

    async def select_latest(self, limit: int) -> list[NewsEventItem]:
        ordered = sorted(self.rows.values(), key=lambda r: r["published_at"], reverse=True)
        return [self._to_item(r) for r in ordered[:limit]]

    async def select_in_range(self, from_ms: int, to_ms: int, limit: int) -> list[NewsEventItem]:
        matched = [r for r in self.rows.values() if from_ms <= r["published_at"] < to_ms]
        matched.sort(key=lambda r: r["published_at"], reverse=True)
        return [self._to_item(r) for r in matched[:limit]]

    async def search_archive(
        self,
        *,
        keyword: str | None,
        from_ms: int,
        to_ms: int,
        limit: int,
    ) -> list[NewsEventItem]:
        kw = keyword.lower() if keyword else None
        matched: list[dict[str, Any]] = []
        for r in self.rows.values():
            if not (from_ms <= r["published_at"] < to_ms):
                continue
            if kw is not None:
                haystack = " ".join(
                    str(r.get(k) or "") for k in ("title", "content", "title_en", "content_en")
                ).lower()
                if kw not in haystack:
                    continue
            matched.append(r)
        matched.sort(key=lambda r: r["published_at"], reverse=True)
        return [self._to_item(r) for r in matched[:limit]]


class InMemoryEconCalendarRepository:
    def __init__(self, rows: Sequence[EconCalendarEventView] = ()) -> None:
        self.rows: list[EconCalendarEventView] = list(rows)

    async def select_window(self, from_ms: int, to_ms: int) -> list[EconCalendarEventView]:
        matched = [r for r in self.rows if from_ms <= r.event_time <= to_ms]
        matched.sort(key=lambda r: r.event_time)
        return matched

    async def select_series(self, country: str, titles: Sequence[str]) -> list[EconCalendarEventView]:
        title_set = set(titles)
        matched = [r for r in self.rows if r.country == country and r.title in title_set]
        matched.sort(key=lambda r: r.event_time)
        return matched

    async def select_recent_by_title(
        self,
        country: str,
        keyword: str,
        limit: int,
    ) -> list[EconCalendarEventView]:
        kw = keyword.lower()
        matched = [r for r in self.rows if r.country == country and kw in r.title.lower()]
        matched.sort(key=lambda r: r.event_time, reverse=True)
        return matched[:limit]


# ==================== NewsTranslator ====================


class NewsTranslator:
    """Batch-5 English translator for Chinese BlockBeats flashes via platform runtime."""

    PROMPT_LANG = AgentLang.EN
    CONTENT_CLIP = 800
    CHUNK = 5

    def __init__(self, prompts: PromptCatalog | None = None) -> None:
        self.prompts = prompts or get_prompt_catalog()

    async def translate(
        self,
        models: Sequence[NamedModel],
        rows: Sequence[UntranslatedNewsRow],
    ) -> dict[int, TranslatedNews]:
        result: dict[int, TranslatedNews] = {}
        for start in range(0, len(rows), self.CHUNK):
            chunk = rows[start : start + self.CHUNK]
            translated = await self._translate_chunk(models, chunk)
            result.update(translated)
        return result

    async def _translate_chunk(
        self,
        models: Sequence[NamedModel],
        chunk: Sequence[UntranslatedNewsRow],
    ) -> dict[int, TranslatedNews]:
        lines: list[str] = []
        clipped_ids: set[int] = set()
        for row in chunk:
            content = row.content or ""
            if len(content) > self.CONTENT_CLIP:
                content = content[: self.CONTENT_CLIP]
                clipped_ids.add(row.source_id)
            lines.append(
                self.prompts.get(
                    self.PROMPT_LANG,
                    "news.flashLine",
                    {"id": row.source_id, "title": row.title, "content": content},
                )
            )
        prompt_text = self.prompts.get(self.PROMPT_LANG, "news.translate", {"flashes": "\n".join(lines)})

        for named in models:
            try:
                resp = await named.adapter.call([Message.user(prompt_text)])
                parsed = self.parse(resp.message.content, named.name)
            except Exception as exc:
                logger.warning("[NewsTranslate] %s failed chunk of %d: %s", named.name, len(chunk), exc)
                continue

            empty = TranslatedNews(title_en=None, content_en=None, model=named.name)
            out: dict[int, TranslatedNews] = {}
            for row in chunk:
                item = parsed.get(row.source_id, empty)
                if row.source_id in clipped_ids:
                    out[row.source_id] = TranslatedNews(title_en=item.title_en, content_en=None, model=item.model)
                else:
                    out[row.source_id] = item
            return out
        return {}

    @staticmethod
    def parse(output: str, model: str) -> dict[int, TranslatedNews]:
        start = output.find("[")
        end = output.rfind("]")
        if start < 0 or end <= start:
            raise ValueError(f"Translation output does not contain JSON array: {output[:200]}")
        arr = json.loads(output[start : end + 1])
        if not isinstance(arr, list):
            raise ValueError("Translation output JSON is not an array")
        out: dict[int, TranslatedNews] = {}
        for item in arr:
            if not isinstance(item, dict) or "id" not in item:
                continue
            try:
                sid = int(item["id"])
            except (TypeError, ValueError):
                continue
            out[sid] = TranslatedNews(
                title_en=NewsTranslator._clean(item.get("title_en")),
                content_en=NewsTranslator._clean(item.get("content_en")),
                model=model,
            )
        return out

    @staticmethod
    def _clean(text: Any) -> str | None:
        if not isinstance(text, str) or not text.strip():
            return None
        return text.strip()


# ==================== NewsEventCollector ====================


class NewsEventCollector:
    """30m paced BlockBeats ingest -> news_event + batch English translation + admin backfill."""

    PACED_KEY = "agent:news"
    DEFAULT_INTERVAL_MS = 1_800_000  # 30 minutes
    TRANSLATE_LIMIT = 40
    BACKFILL_PAGE_SIZE = 100

    def __init__(
        self,
        *,
        news_cache: NewsCacheProtocol,
        client: BlockBeatsClientProtocol,
        translator: NewsTranslator,
        repo: NewsEventRepository,
        runtime_manager: AiAgentRuntimeManager,
        paced_guard: PacedJobGuard | None = None,
        interval_ms: int = DEFAULT_INTERVAL_MS,
        enabled: bool = True,
    ) -> None:
        self.news_cache = news_cache
        self.client = client
        self.translator = translator
        self.repo = repo
        self.runtime_manager = runtime_manager
        self.paced_guard = paced_guard
        self.interval_ms = interval_ms
        self.enabled = enabled

    async def collect(self) -> int:
        """Run one paced collection + pending-translation cycle. Returns newly inserted count."""
        if not self.enabled:
            return 0
        if self.paced_guard is not None:
            inserted_holder = [0]

            async def _run() -> None:
                inserted_holder[0] = await self._collect_inner()

            await self.paced_guard.run_if_due(self.PACED_KEY, self.interval_ms, _run)
            return inserted_holder[0]
        return await self._collect_inner()

    async def _collect_inner(self) -> int:
        flashes = await self.news_cache.get_flashes()
        inserted = await self._store(flashes)
        if inserted > 0:
            logger.info("[NewsCollect] Stored %d new flashes", inserted)
        await self.translate_pending()
        return inserted

    async def backfill(self, count: int) -> BackfillResult:
        """Admin manual backfill of the latest `count` BlockBeats flashes (Chinese only)."""
        fetched = 0
        inserted = 0
        page = 1
        while fetched < count:
            flashes = await self.client.fetch_important(page, self.BACKFILL_PAGE_SIZE)
            if flashes is None:
                logger.warning("[NewsCollect] Backfill page %d failed (fetched=%d inserted=%d)", page, fetched, inserted)
                return BackfillResult(fetched=fetched, inserted=inserted, failed=True)
            take = flashes[: count - fetched]
            inserted += await self._store(take)
            fetched += len(take)
            if len(flashes) < self.BACKFILL_PAGE_SIZE:
                break
            page += 1
        logger.info("[NewsCollect] Backfilled latest %d items (%d inserted)", fetched, inserted)
        return BackfillResult(fetched=fetched, inserted=inserted, failed=False)

    async def translate_pending(self) -> int:
        pending = await self.repo.select_untranslated(self.TRANSLATE_LIMIT)
        if not pending:
            return 0
        try:
            runtime = await self.runtime_manager.current()
        except Exception as exc:
            logger.warning("[NewsCollect] Translation runtime unavailable (%s); %d rows pending", exc, len(pending))
            return 0
        if not runtime.news_translation:
            logger.info("[NewsCollect] No LLM assigned for news-translation; %d rows pending", len(pending))
            return 0

        translated = await self.translator.translate(runtime.news_translation, pending)
        for sid, t in translated.items():
            await self.repo.update_translation(sid, t.title_en, t.content_en, t.model)
        return len(translated)

    async def _store(self, flashes: Sequence[NewsFlashInput]) -> int:
        if not flashes:
            return 0
        existing = await self.repo.select_existing_source_ids([f.id for f in flashes])
        inserted = 0
        for flash in flashes:
            if flash.id in existing:
                continue
            raw_plain = flash.plain_content
            plain = raw_plain() if callable(raw_plain) else raw_plain
            inserted += await self.repo.insert_ignore(
                source_id=flash.id,
                title=flash.title or "",
                content=plain,
                url=flash.url,
                published_at=self.published_at_ms(flash),
            )
            existing.add(flash.id)
        return inserted

    @staticmethod
    def published_at_ms(flash: NewsFlashInput) -> int:
        try:
            dt = datetime.strptime((flash.create_time or "").strip(), SOURCE_TIME_FMT).replace(tzinfo=SOURCE_ZONE)
            return int(dt.timestamp() * 1000)
        except Exception:
            logger.warning("[NewsCollect] Failed parsing create_time id=%s raw=%s", flash.id, flash.create_time)
            return int(time.time() * 1000)


# ==================== Public Quant News & Calendar Router (/api/ai/quant/**) ====================


@dataclass(slots=True)
class PublicQuantDeps:
    news_repo: NewsEventRepository
    econ_repo: EconCalendarRepository
    now_ms: Callable[[], int] = lambda: int(time.time() * 1000)


def _default_public_quant_deps(request: Request) -> PublicQuantDeps:
    deps = getattr(request.app.state, "public_quant_deps", None)
    if deps is None:
        raise RuntimeError("app.state.public_quant_deps is not configured")
    return deps


NEWS_LIMIT = 100
NEWS_RANGE_LIMIT = 300
CALENDAR_SIDE = 6
CALENDAR_PAST_MS = 3 * 86_400_000
CALENDAR_WEEK_MS = 7 * 86_400_000


def create_public_quant_router(
    *,
    get_deps: Callable[[Request], PublicQuantDeps] | None = None,
) -> APIRouter:
    """Create public FastAPI router for /api/ai/quant/news and /api/ai/quant/econ-calendar/**."""
    router = APIRouter(prefix="/api/ai/quant", tags=["Public Quant News & Calendar"])
    resolve_deps = get_deps or _default_public_quant_deps

    @router.get("/news")
    async def get_news(
        from_ms: int | None = Query(default=None, alias="from"),
        to_ms: int | None = Query(default=None, alias="to"),
        deps: PublicQuantDeps = Depends(resolve_deps),
    ) -> Result[list[NewsEventItem]]:
        if from_ms is not None and to_ms is not None:
            items = await deps.news_repo.select_in_range(from_ms, to_ms, NEWS_RANGE_LIMIT)
        else:
            items = await deps.news_repo.select_latest(NEWS_LIMIT)
        return Result.ok(items)

    @router.get("/econ-calendar")
    async def get_econ_calendar(
        deps: PublicQuantDeps = Depends(resolve_deps),
    ) -> Result[EconCalendarView]:
        now = deps.now_ms()
        rows = await deps.econ_repo.select_window(now - CALENDAR_PAST_MS, now + CALENDAR_WEEK_MS)
        past = [r for r in rows if r.event_time <= now]
        upcoming = [r for r in rows if r.event_time > now]
        return Result.ok(
            EconCalendarView(
                past=past[-CALENDAR_SIDE:] if len(past) > CALENDAR_SIDE else past,
                upcoming=upcoming[:CALENDAR_SIDE],
            )
        )

    @router.get("/econ-calendar/events")
    async def get_econ_calendar_events(
        from_ms: int = Query(..., alias="from"),
        to_ms: int = Query(..., alias="to"),
        deps: PublicQuantDeps = Depends(resolve_deps),
    ) -> Result[list[EconCalendarEventView]]:
        return Result.ok(await deps.econ_repo.select_window(from_ms, to_ms))

    @router.get("/econ-calendar/series")
    async def get_econ_calendar_series(
        country: str = Query(...),
        titles: list[str] = Query(...),
        deps: PublicQuantDeps = Depends(resolve_deps),
    ) -> Result[list[EconCalendarEventView]]:
        return Result.ok(await deps.econ_repo.select_series(country, titles))

    return router
