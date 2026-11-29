"""PostgreSQL asyncpg pool wrapper with transaction support and DECIMAL/JSONB/TIMESTAMP codecs."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import asyncpg
from pydantic import BaseModel

from wiib_common.config import Settings


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj) if obj.is_finite() else None
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json", by_alias=True)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def encode_jsonb(value: Any) -> str:
    """Serialize Python/Pydantic/Decimal objects into JSON string for PostgreSQL JSONB."""
    if isinstance(value, str):
        return value
    return json.dumps(value, default=_json_default, ensure_ascii=False, separators=(",", ":"))


def decode_jsonb(raw: str) -> Any:
    """Deserialize PostgreSQL JSONB text using Decimal for floats to preserve financial precision."""
    return json.loads(raw, parse_float=Decimal)


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Register JSON and JSONB codecs on each new asyncpg connection.

    Note: asyncpg natively decodes PostgreSQL NUMERIC/DECIMAL to Python Decimal and
    TIMESTAMP (without time zone) to naive datetime objects.
    """
    await conn.set_type_codec(
        "jsonb",
        encoder=encode_jsonb,
        decoder=decode_jsonb,
        schema="pg_catalog",
    )
    await conn.set_type_codec(
        "json",
        encoder=encode_jsonb,
        decoder=decode_jsonb,
        schema="pg_catalog",
    )


class Database:
    """Async PostgreSQL connection pool wrapper over asyncpg."""

    def __init__(
        self,
        dsn: str,
        *,
        min_size: int = 2,
        max_size: int = 15,
        command_timeout: float = 30.0,
    ) -> None:
        self._dsn = dsn
        self._min_size = min_size
        self._max_size = max_size
        self._command_timeout = command_timeout
        self._pool: asyncpg.Pool | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> Database:
        return cls(
            dsn=settings.pg_dsn,
            min_size=settings.pg_min_pool_size,
            max_size=settings.pg_max_pool_size,
        )

    async def connect(self) -> asyncpg.Pool:
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                dsn=self._dsn,
                min_size=self._min_size,
                max_size=self._max_size,
                command_timeout=self._command_timeout,
                init=_init_connection,
            )
        return self._pool

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("Database pool is not connected; call await db.connect() first")
        return self._pool

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[asyncpg.Connection]:
        async with self.pool.acquire() as conn:
            yield conn

    @asynccontextmanager
    async def transaction(
        self,
        *,
        isolation: str | None = None,
        readonly: bool = False,
        conn: asyncpg.Connection | None = None,
    ) -> AsyncIterator[asyncpg.Connection]:
        """Run a block inside a PostgreSQL transaction (nested savepoint if conn is passed)."""
        if conn is not None:
            async with conn.transaction(isolation=isolation, readonly=readonly):
                yield conn
            return
        async with self.pool.acquire() as acquired, acquired.transaction(
            isolation=isolation,
            readonly=readonly,
        ):
            yield acquired

    async def fetchrow(
        self,
        query: str,
        *args: Any,
        conn: asyncpg.Connection | None = None,
    ) -> asyncpg.Record | None:
        if conn is not None:
            return await conn.fetchrow(query, *args)
        async with self.pool.acquire() as acquired:
            return await acquired.fetchrow(query, *args)

    async def fetch(
        self,
        query: str,
        *args: Any,
        conn: asyncpg.Connection | None = None,
    ) -> list[asyncpg.Record]:
        if conn is not None:
            return await conn.fetch(query, *args)
        async with self.pool.acquire() as acquired:
            return await acquired.fetch(query, *args)

    async def fetchval(
        self,
        query: str,
        *args: Any,
        column: int = 0,
        conn: asyncpg.Connection | None = None,
    ) -> Any:
        if conn is not None:
            return await conn.fetchval(query, *args, column=column)
        async with self.pool.acquire() as acquired:
            return await acquired.fetchval(query, *args, column=column)

    async def execute(
        self,
        query: str,
        *args: Any,
        conn: asyncpg.Connection | None = None,
    ) -> str:
        if conn is not None:
            return await conn.execute(query, *args)
        async with self.pool.acquire() as acquired:
            return await acquired.execute(query, *args)

    async def executemany(
        self,
        query: str,
        args: Iterable[Sequence[Any]],
        *,
        conn: asyncpg.Connection | None = None,
    ) -> None:
        if conn is not None:
            await conn.executemany(query, args)
            return
        async with self.pool.acquire() as acquired:
            await acquired.executemany(query, args)
