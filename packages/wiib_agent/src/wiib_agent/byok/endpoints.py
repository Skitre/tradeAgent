"""BYOK user LLM endpoint management (user_llm_endpoint + user_llm_binding) and FastAPI router."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from fastapi import APIRouter, Depends, Query, Request

from wiib_agent.byok.crypto import ApiKeyCrypto
from wiib_agent.byok.ssrf import BaseUrlGuard
from wiib_agent.llm.client import ByokModelBuilder, LlmClient, WebSearchExecutor
from wiib_agent.llm.types import LlmErrorMessages, Message, ToolDef
from wiib_common.auth import get_current_user_id
from wiib_common.db import Database
from wiib_common.enums import ApiProtocol
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.schemas import CamelModel, Result

logger = logging.getLogger(__name__)

CHAT_MAIN = "CHAT_MAIN"
CHAT_LIGHT = "CHAT_LIGHT"
VALID_PURPOSES = frozenset({CHAT_MAIN, CHAT_LIGHT})


@dataclass(slots=True)
class UserLlmEndpointRow:
    """Domain record matching PostgreSQL `user_llm_endpoint`."""

    id: int
    user_id: int
    name: str
    api_protocol: str
    base_url: str
    model: str
    reasoning_effort: str | None
    web_search: bool
    antigravity: bool
    context_window: int
    api_key_enc: str
    is_default: bool
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ChatEndpoints:
    """Resolved pair of BYOK endpoints for Chat Workbench (deep + optional distinct light)."""

    user_id: int
    deep: UserLlmEndpointRow
    light: UserLlmEndpointRow | None


@dataclass(frozen=True, slots=True)
class ListModelsResult:
    error: str | None
    models: list[str] = field(default_factory=list)


class LlmEndpointView(CamelModel):
    """Public view of a user endpoint (never includes plaintext key, only 4-char tail)."""

    id: int
    name: str
    api_protocol: str
    base_url: str
    model: str
    reasoning_effort: str | None = None
    web_search: bool = False
    antigravity: bool = False
    context_window: int = 256_000
    api_key_tail: str
    is_default: bool = False


class LlmEndpointSaveRequest(CamelModel):
    """Create / update / probe request payload."""

    name: str | None = None
    api_protocol: str | None = None
    base_url: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    api_key: str | None = None
    web_search: bool | None = None
    antigravity: bool | None = None
    context_window: int | None = None


class LlmBindRequest(CamelModel):
    purpose: str | None = None
    endpoint_id: int | None = None


class LlmEndpointRepository(Protocol):
    async def list_by_user(self, user_id: int) -> list[UserLlmEndpointRow]: ...
    async def get_by_id(self, endpoint_id: int) -> UserLlmEndpointRow | None: ...
    async def get_default(self, user_id: int) -> UserLlmEndpointRow | None: ...
    async def list_by_users(self, user_ids: Sequence[int]) -> list[UserLlmEndpointRow]: ...
    async def insert(self, row: UserLlmEndpointRow) -> UserLlmEndpointRow: ...
    async def update(self, row: UserLlmEndpointRow) -> None: ...
    async def delete(self, user_id: int, endpoint_id: int) -> None: ...
    async def set_default(self, user_id: int, endpoint_id: int) -> None: ...
    async def clear_trader_references(self, user_id: int, endpoint_id: int) -> None: ...
    async def list_bindings(self, user_id: int) -> dict[str, int]: ...
    async def get_binding(self, user_id: int, purpose: str) -> int | None: ...
    async def upsert_binding(self, user_id: int, purpose: str, endpoint_id: int) -> None: ...
    async def delete_binding(self, user_id: int, purpose: str) -> None: ...
    async def delete_bindings_for_endpoint(self, user_id: int, endpoint_id: int) -> None: ...


class PgLlmEndpointRepository:
    """PostgreSQL asyncpg repository for `user_llm_endpoint` and `user_llm_binding`."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _to_row(rec: Any) -> UserLlmEndpointRow:
        return UserLlmEndpointRow(
            id=int(rec["id"]),
            user_id=int(rec["user_id"]),
            name=str(rec["name"]),
            api_protocol=str(rec["api_protocol"]),
            base_url=str(rec["base_url"]),
            model=str(rec["model"]),
            reasoning_effort=rec["reasoning_effort"],
            web_search=bool(rec["web_search"]),
            antigravity=bool(rec["antigravity"]),
            context_window=int(rec["context_window"]),
            api_key_enc=str(rec["api_key_enc"]),
            is_default=bool(rec["is_default"]),
            created_at=rec["created_at"],
            updated_at=rec["updated_at"],
        )

    async def list_by_user(self, user_id: int) -> list[UserLlmEndpointRow]:
        rows = await self._db.fetch(
            "SELECT * FROM user_llm_endpoint WHERE user_id = $1 ORDER BY id ASC",
            user_id,
        )
        return [self._to_row(r) for r in rows]

    async def get_by_id(self, endpoint_id: int) -> UserLlmEndpointRow | None:
        rec = await self._db.fetchrow("SELECT * FROM user_llm_endpoint WHERE id = $1", endpoint_id)
        return self._to_row(rec) if rec else None

    async def get_default(self, user_id: int) -> UserLlmEndpointRow | None:
        rec = await self._db.fetchrow(
            "SELECT * FROM user_llm_endpoint WHERE user_id = $1 AND is_default = TRUE LIMIT 1",
            user_id,
        )
        return self._to_row(rec) if rec else None

    async def list_by_users(self, user_ids: Sequence[int]) -> list[UserLlmEndpointRow]:
        if not user_ids:
            return []
        rows = await self._db.fetch(
            "SELECT * FROM user_llm_endpoint WHERE user_id = ANY($1::bigint[]) ORDER BY id ASC",
            list(set(user_ids)),
        )
        return [self._to_row(r) for r in rows]

    async def insert(self, row: UserLlmEndpointRow) -> UserLlmEndpointRow:
        rec = await self._db.fetchrow(
            """
            INSERT INTO user_llm_endpoint (
                user_id, name, api_protocol, base_url, model, reasoning_effort,
                web_search, antigravity, context_window, api_key_enc, is_default
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            RETURNING *
            """,
            row.user_id,
            row.name,
            row.api_protocol,
            row.base_url,
            row.model,
            row.reasoning_effort,
            row.web_search,
            row.antigravity,
            row.context_window,
            row.api_key_enc,
            row.is_default,
        )
        assert rec is not None
        return self._to_row(rec)

    async def update(self, row: UserLlmEndpointRow) -> None:
        await self._db.execute(
            """
            UPDATE user_llm_endpoint
               SET name = $2,
                   api_protocol = $3,
                   base_url = $4,
                   model = $5,
                   reasoning_effort = $6,
                   web_search = $7,
                   antigravity = $8,
                   context_window = $9,
                   api_key_enc = $10,
                   updated_at = CURRENT_TIMESTAMP
             WHERE id = $1 AND user_id = $11
            """,
            row.id,
            row.name,
            row.api_protocol,
            row.base_url,
            row.model,
            row.reasoning_effort,
            row.web_search,
            row.antigravity,
            row.context_window,
            row.api_key_enc,
            row.user_id,
        )

    async def delete(self, user_id: int, endpoint_id: int) -> None:
        await self._db.execute(
            "DELETE FROM user_llm_endpoint WHERE id = $1 AND user_id = $2",
            endpoint_id,
            user_id,
        )

    async def set_default(self, user_id: int, endpoint_id: int) -> None:
        async with self._db.transaction() as conn:
            await self._db.execute(
                "UPDATE user_llm_endpoint SET is_default = FALSE, updated_at = CURRENT_TIMESTAMP WHERE user_id = $1",
                user_id,
                conn=conn,
            )
            await self._db.execute(
                "UPDATE user_llm_endpoint SET is_default = TRUE, updated_at = CURRENT_TIMESTAMP WHERE id = $1 AND user_id = $2",
                endpoint_id,
                user_id,
                conn=conn,
            )

    async def clear_trader_references(self, user_id: int, endpoint_id: int) -> None:
        await self._db.execute(
            """
            UPDATE ai_trader
               SET llm_endpoint_id = NULL, updated_at = CURRENT_TIMESTAMP
             WHERE user_id = $1 AND llm_endpoint_id = $2
            """,
            user_id,
            endpoint_id,
        )

    async def list_bindings(self, user_id: int) -> dict[str, int]:
        rows = await self._db.fetch(
            "SELECT purpose, endpoint_id FROM user_llm_binding WHERE user_id = $1 ORDER BY purpose ASC",
            user_id,
        )
        return {str(r["purpose"]): int(r["endpoint_id"]) for r in rows}

    async def get_binding(self, user_id: int, purpose: str) -> int | None:
        val = await self._db.fetchval(
            "SELECT endpoint_id FROM user_llm_binding WHERE user_id = $1 AND purpose = $2 LIMIT 1",
            user_id,
            purpose,
        )
        return int(val) if val is not None else None

    async def upsert_binding(self, user_id: int, purpose: str, endpoint_id: int) -> None:
        await self._db.execute(
            """
            INSERT INTO user_llm_binding (user_id, purpose, endpoint_id)
            VALUES ($1, $2, $3)
            ON CONFLICT (user_id, purpose)
            DO UPDATE SET endpoint_id = EXCLUDED.endpoint_id
            """,
            user_id,
            purpose,
            endpoint_id,
        )

    async def delete_binding(self, user_id: int, purpose: str) -> None:
        await self._db.execute(
            "DELETE FROM user_llm_binding WHERE user_id = $1 AND purpose = $2",
            user_id,
            purpose,
        )

    async def delete_bindings_for_endpoint(self, user_id: int, endpoint_id: int) -> None:
        await self._db.execute(
            "DELETE FROM user_llm_binding WHERE user_id = $1 AND endpoint_id = $2",
            user_id,
            endpoint_id,
        )


class InMemoryLlmEndpointRepository:
    """In-memory repository for fast unit/API tests without PostgreSQL."""

    def __init__(self) -> None:
        self._seq = 0
        self.endpoints: dict[int, UserLlmEndpointRow] = {}
        self.bindings: dict[tuple[int, str], int] = {}
        self.cleared_trader_endpoints: list[tuple[int, int]] = []

    async def list_by_user(self, user_id: int) -> list[UserLlmEndpointRow]:
        return sorted((e for e in self.endpoints.values() if e.user_id == user_id), key=lambda e: e.id)

    async def get_by_id(self, endpoint_id: int) -> UserLlmEndpointRow | None:
        return self.endpoints.get(endpoint_id)

    async def get_default(self, user_id: int) -> UserLlmEndpointRow | None:
        for e in await self.list_by_user(user_id):
            if e.is_default:
                return e
        return None

    async def list_by_users(self, user_ids: Sequence[int]) -> list[UserLlmEndpointRow]:
        uid_set = set(user_ids)
        return sorted((e for e in self.endpoints.values() if e.user_id in uid_set), key=lambda e: e.id)

    async def insert(self, row: UserLlmEndpointRow) -> UserLlmEndpointRow:
        self._seq += 1
        stored = UserLlmEndpointRow(
            id=self._seq,
            user_id=row.user_id,
            name=row.name,
            api_protocol=row.api_protocol,
            base_url=row.base_url,
            model=row.model,
            reasoning_effort=row.reasoning_effort,
            web_search=row.web_search,
            antigravity=row.antigravity,
            context_window=row.context_window,
            api_key_enc=row.api_key_enc,
            is_default=row.is_default,
            created_at=datetime.now(),
            updated_at=datetime.now(),
        )
        self.endpoints[stored.id] = stored
        return stored

    async def update(self, row: UserLlmEndpointRow) -> None:
        cur = self.endpoints.get(row.id)
        if cur and cur.user_id == row.user_id:
            row.is_default = cur.is_default
            row.created_at = cur.created_at
            row.updated_at = datetime.now()
            self.endpoints[row.id] = row

    async def delete(self, user_id: int, endpoint_id: int) -> None:
        cur = self.endpoints.get(endpoint_id)
        if cur and cur.user_id == user_id:
            del self.endpoints[endpoint_id]

    async def set_default(self, user_id: int, endpoint_id: int) -> None:
        for e in self.endpoints.values():
            if e.user_id == user_id:
                e.is_default = e.id == endpoint_id

    async def clear_trader_references(self, user_id: int, endpoint_id: int) -> None:
        self.cleared_trader_endpoints.append((user_id, endpoint_id))

    async def list_bindings(self, user_id: int) -> dict[str, int]:
        return {purpose: eid for (uid, purpose), eid in sorted(self.bindings.items()) if uid == user_id}

    async def get_binding(self, user_id: int, purpose: str) -> int | None:
        return self.bindings.get((user_id, purpose))

    async def upsert_binding(self, user_id: int, purpose: str, endpoint_id: int) -> None:
        self.bindings[(user_id, purpose)] = endpoint_id

    async def delete_binding(self, user_id: int, purpose: str) -> None:
        self.bindings.pop((user_id, purpose), None)

    async def delete_bindings_for_endpoint(self, user_id: int, endpoint_id: int) -> None:
        keys = [k for k, v in self.bindings.items() if k[0] == user_id and v == endpoint_id]
        for k in keys:
            del self.bindings[k]


async def _noop_handler(_args: dict[str, Any]) -> str:
    return "ok"


_NOOP_TOOL = ToolDef(
    name="noop",
    description="Does nothing. Never call it.",
    input_schema={"type": "object", "properties": {}},
    handler=_noop_handler,
)


class LlmEndpointService:
    """BYOK endpoint library service enforcing limits, encryption, SSRF guard, and search probing."""

    MAX_PER_USER = 20
    MAX_EFFORT_LEN = 16
    DEFAULT_CONTEXT_WINDOW = 256_000
    MIN_CONTEXT_WINDOW = 128_000
    MAX_CONTEXT_WINDOW = 1_000_000
    SEARCH_PROBE_QUERY = "What is the latest Bitcoin news today?"
    NOT_SEARCHED = "the search-only request came back without groundingMetadata (no search was run)"

    def __init__(
        self,
        repo: LlmEndpointRepository,
        crypto: ApiKeyCrypto,
        guard: BaseUrlGuard | None = None,
        model_builder: ByokModelBuilder | None = None,
        messages: MessageCatalog | None = None,
    ) -> None:
        self.repo = repo
        self.crypto = crypto
        self.messages = messages or get_message_catalog()
        self.guard = guard if guard is not None else BaseUrlGuard(messages=self.messages)
        self.model_builder = model_builder or ByokModelBuilder()

    # ==================== Reads ====================

    async def list(self, user_id: int) -> list[UserLlmEndpointRow]:
        return await self.repo.list_by_user(user_id)

    async def get(self, user_id: int, endpoint_id: int) -> UserLlmEndpointRow | None:
        row = await self.repo.get_by_id(endpoint_id)
        return row if row is not None and row.user_id == user_id else None

    @staticmethod
    def searches(endpoint: UserLlmEndpointRow) -> bool:
        return ApiProtocol.supports_server_search(endpoint.api_protocol) and bool(endpoint.web_search)

    async def default_of(self, user_id: int) -> UserLlmEndpointRow | None:
        default = await self.repo.get_default(user_id)
        if default is not None:
            return default
        all_rows = await self.repo.list_by_user(user_id)
        return all_rows[0] if all_rows else None

    async def bindings(self, user_id: int) -> dict[str, int]:
        return await self.repo.list_bindings(user_id)

    async def _resolve(self, user_id: int, purpose: str) -> UserLlmEndpointRow | None:
        bound_id = await self.repo.get_binding(user_id, purpose)
        if bound_id is not None:
            ep = await self.get(user_id, bound_id)
            if ep is not None:
                return ep
        return await self.default_of(user_id)

    async def chat_endpoints(self, user_id: int) -> ChatEndpoints | None:
        deep = await self._resolve(user_id, CHAT_MAIN)
        if deep is None:
            return None
        light_id = await self.repo.get_binding(user_id, CHAT_LIGHT)
        light = await self.get(user_id, light_id) if light_id is not None else None
        if light is not None and light.id == deep.id:
            light = None
        return ChatEndpoints(user_id=user_id, deep=deep, light=light)

    async def resolve_for_traders(self, traders: Sequence[Any]) -> dict[int, UserLlmEndpointRow]:
        """Batch-resolve endpoints for a collection of traders (objects with id, user_id, llm_endpoint_id)."""
        if not traders:
            return {}
        user_ids = list({int(t.user_id) for t in traders})
        rows = await self.repo.list_by_users(user_ids)
        by_id: dict[int, UserLlmEndpointRow] = {}
        defaults: dict[int, UserLlmEndpointRow] = {}
        oldest: dict[int, UserLlmEndpointRow] = {}
        for row in rows:
            by_id[row.id] = row
            if row.is_default:
                defaults[row.user_id] = row
            oldest.setdefault(row.user_id, row)
        out: dict[int, UserLlmEndpointRow] = {}
        for trader in traders:
            ep_id = getattr(trader, "llm_endpoint_id", None)
            ep = by_id.get(int(ep_id)) if ep_id is not None else None
            if ep is None:
                ep = defaults.get(int(trader.user_id)) or oldest.get(int(trader.user_id))
            if ep is not None:
                out[int(trader.id)] = ep
        return out

    def view(self, endpoint: UserLlmEndpointRow) -> LlmEndpointView:
        return LlmEndpointView(
            id=endpoint.id,
            name=endpoint.name,
            api_protocol=endpoint.api_protocol,
            base_url=endpoint.base_url,
            model=endpoint.model,
            reasoning_effort=endpoint.reasoning_effort,
            web_search=endpoint.web_search,
            antigravity=endpoint.antigravity,
            context_window=endpoint.context_window,
            api_key_tail=self.key_tail(endpoint),
            is_default=endpoint.is_default,
        )

    def key_tail(self, endpoint: UserLlmEndpointRow) -> str:
        return self.crypto.key_tail(endpoint.api_key_enc)

    def build_adapter(self, endpoint: UserLlmEndpointRow):
        """Decrypt key on demand and build ProtocolAdapter without retaining plaintext key."""
        return self.model_builder.build(
            protocol=endpoint.api_protocol,
            base_url=endpoint.base_url,
            api_key=self.crypto.decrypt(endpoint.api_key_enc),
            model=endpoint.model,
            reasoning_effort=endpoint.reasoning_effort,
            web_search=endpoint.web_search,
            antigravity=endpoint.antigravity,
        )

    # ==================== Writes ====================

    async def create(self, user_id: int, req: LlmEndpointSaveRequest) -> str | None:
        err = self._validate(req, require_key=True)
        if err is not None:
            return err
        existing = await self.repo.list_by_user(user_id)
        if len(existing) >= self.MAX_PER_USER:
            return self.messages.get("agent.endpoint.limitReached", {"max": self.MAX_PER_USER})
        row = self._to_row(user_id, req, keep_key_enc=None, is_default=len(existing) == 0)
        search_err = await self._check_search_before_save(row)
        if search_err is not None:
            return search_err
        created = await self.repo.insert(row)
        logger.info("[LlmEndpoint] Created userId=%d id=%d name=%s model=%s", user_id, created.id, created.name, created.model)
        return None

    async def update(self, user_id: int, endpoint_id: int, req: LlmEndpointSaveRequest) -> str | None:
        cur = await self.get(user_id, endpoint_id)
        if cur is None:
            return self.messages.get("agent.endpoint.notFound")
        key_changed = bool(req.api_key and req.api_key.strip())
        err = self._validate(req, require_key=False)
        if err is None:
            err = self._reuse_key_error(cur, req)
        if err is not None:
            return err
        row = self._to_row(user_id, req, keep_key_enc=None if key_changed else cur.api_key_enc, is_default=cur.is_default)
        row.id = endpoint_id
        if self._probe_inputs_changed(cur, row):
            search_err = await self._check_search_before_save(row)
            if search_err is not None:
                return search_err
        await self.repo.update(row)
        logger.info("[LlmEndpoint] Updated userId=%d id=%d name=%s model=%s", user_id, endpoint_id, row.name, row.model)
        return None

    async def delete(self, user_id: int, endpoint_id: int) -> str | None:
        cur = await self.get(user_id, endpoint_id)
        if cur is None:
            return self.messages.get("agent.endpoint.notFound")
        await self.repo.delete(user_id, endpoint_id)
        await self.repo.delete_bindings_for_endpoint(user_id, endpoint_id)
        await self.repo.clear_trader_references(user_id, endpoint_id)
        if cur.is_default:
            rest = await self.repo.list_by_user(user_id)
            if rest:
                await self.repo.set_default(user_id, rest[0].id)
        logger.info("[LlmEndpoint] Deleted userId=%d id=%d name=%s", user_id, endpoint_id, cur.name)
        return None

    async def set_default(self, user_id: int, endpoint_id: int) -> str | None:
        if await self.get(user_id, endpoint_id) is None:
            return self.messages.get("agent.endpoint.notFound")
        await self.repo.set_default(user_id, endpoint_id)
        return None

    async def bind(self, user_id: int, purpose: str | None, endpoint_id: int | None) -> str | None:
        if not purpose or purpose not in VALID_PURPOSES:
            return self.messages.get("agent.endpoint.unknownPurpose")
        if endpoint_id is None:
            await self.repo.delete_binding(user_id, purpose)
            return None
        if await self.get(user_id, endpoint_id) is None:
            return self.messages.get("agent.endpoint.notFound")
        await self.repo.upsert_binding(user_id, purpose, endpoint_id)
        return None

    # ==================== Discovery & Connectivity Probe ====================

    async def list_models(
        self,
        user_id: int,
        endpoint_id: int | None,
        req: LlmEndpointSaveRequest,
    ) -> ListModelsResult:
        if not req.base_url or not req.base_url.strip():
            return ListModelsResult(self.messages.get("agent.endpoint.baseUrlRequired"), [])
        ssrf_err = self.guard.check(req.base_url)
        if ssrf_err is not None:
            return ListModelsResult(ssrf_err, [])
        cur = await self.get(user_id, endpoint_id) if endpoint_id is not None else None
        reuse_err = self._reuse_key_error(cur, req)
        if reuse_err is not None:
            return ListModelsResult(reuse_err, [])
        key_enc = self._key_enc_for(cur, req.api_key)
        if key_enc is None:
            return ListModelsResult(self.messages.get("agent.endpoint.apiKeyRequired"), [])
        try:
            models = await self.model_builder.list_models(
                protocol=req.api_protocol,
                base_url=req.base_url.strip().rstrip("/"),
                api_key=self.crypto.decrypt(key_enc),
            )
            return ListModelsResult(None, models)
        except Exception as exc:
            return ListModelsResult(self._truncate(exc), [])

    async def test_connection(
        self,
        user_id: int,
        endpoint_id: int | None,
        req: LlmEndpointSaveRequest,
    ) -> str | None:
        err = self._validate(req, require_key=False)
        if err is not None:
            return err
        cur = await self.get(user_id, endpoint_id) if endpoint_id is not None else None
        reuse_err = self._reuse_key_error(cur, req)
        if reuse_err is not None:
            return reuse_err
        key_enc = self._key_enc_for(cur, req.api_key)
        if key_enc is None:
            return self.messages.get("agent.endpoint.apiKeyRequired")
        row = self._to_row(user_id, req, keep_key_enc=key_enc, is_default=False)
        return await self._probe(row, "agent.endpoint.connectFailed")

    async def _check_search_before_save(self, row: UserLlmEndpointRow) -> str | None:
        if not row.web_search:
            return None
        return await self._probe(row, "agent.endpoint.searchProbeUnreachable")

    async def _probe(self, row: UserLlmEndpointRow, unreachable_key: str) -> str | None:
        try:
            adapter = self.build_adapter(row)
            # Connectivity + tool-calling capability probe with synthetic noop tool
            probe_client = LlmClient(
                adapter,
                system_prompt="Reply with: pong. Do not use any tools.",
                tools=[_NOOP_TOOL],
                web_search=False,
            )
            await probe_client.call([Message.user("ping")])
        except Exception as exc:
            return self.messages.get(unreachable_key, {"reason": self._truncate(exc)})

        if not row.web_search:
            return None

        try:
            if row.antigravity:
                res = await WebSearchExecutor(adapter).search(self.SEARCH_PROBE_QUERY)
                if not res.searched:
                    return self.messages.get("agent.endpoint.searchUnsupported", {"reason": self.NOT_SEARCHED})
                return None
            search_client = LlmClient(
                adapter,
                system_prompt="Reply with: pong. Do not use any tools.",
                tools=[_NOOP_TOOL],
                web_search=True,
            )
            await search_client.call([Message.user("ping")])
            return None
        except Exception as exc:
            inconclusive = LlmErrorMessages.transient_failure(exc) or LlmErrorMessages.unauthorized(exc)
            key = "agent.endpoint.searchProbeUnreachable" if inconclusive else "agent.endpoint.searchUnsupported"
            return self.messages.get(key, {"reason": self._truncate(exc)})

    # ==================== Validation & Normalization ====================

    @staticmethod
    def _probe_inputs_changed(cur: UserLlmEndpointRow, row: UserLlmEndpointRow) -> bool:
        return (
            not cur.web_search
            or cur.api_protocol != row.api_protocol
            or cur.base_url != row.base_url
            or cur.model != row.model
            or cur.api_key_enc != row.api_key_enc
            or cur.reasoning_effort != row.reasoning_effort
            or cur.antigravity != row.antigravity
        )

    def _key_enc_for(self, cur: UserLlmEndpointRow | None, api_key: str | None) -> str | None:
        if api_key and api_key.strip():
            return self.crypto.encrypt(api_key.strip())
        return cur.api_key_enc if cur is not None else None

    def _reuse_key_error(self, cur: UserLlmEndpointRow | None, req: LlmEndpointSaveRequest) -> str | None:
        reuse = not (req.api_key and req.api_key.strip())
        if not reuse or cur is None or BaseUrlGuard.same_origin(cur.base_url, req.base_url):
            return None
        return self.messages.get("agent.endpoint.apiKeyRequiredNewHost")

    def _to_row(
        self,
        user_id: int,
        req: LlmEndpointSaveRequest,
        *,
        keep_key_enc: str | None,
        is_default: bool,
    ) -> UserLlmEndpointRow:
        protocol = ApiProtocol.normalize(req.api_protocol)
        effort = req.reasoning_effort.strip().lower() if req.reasoning_effort and req.reasoning_effort.strip() else None
        web_search = bool(req.web_search) and ApiProtocol.supports_server_search(protocol)
        antigravity = bool(req.antigravity) and web_search and protocol == ApiProtocol.GEMINI.value
        key_enc = keep_key_enc if keep_key_enc is not None else self.crypto.encrypt((req.api_key or "").strip())
        return UserLlmEndpointRow(
            id=0,
            user_id=user_id,
            name=(req.name or "").strip(),
            api_protocol=protocol,
            base_url=(req.base_url or "").strip().rstrip("/"),
            model=(req.model or "").strip(),
            reasoning_effort=effort,
            web_search=web_search,
            antigravity=antigravity,
            context_window=req.context_window if req.context_window is not None else self.DEFAULT_CONTEXT_WINDOW,
            api_key_enc=key_enc,
            is_default=is_default,
        )

    def _validate(self, req: LlmEndpointSaveRequest, *, require_key: bool) -> str | None:
        if not req.name or not req.name.strip() or len(req.name.strip()) > 32:
            return self.messages.get("agent.endpoint.nameInvalid")
        if not req.base_url or not req.base_url.strip():
            return self.messages.get("agent.endpoint.baseUrlRequired")
        ssrf = self.guard.check(req.base_url)
        if ssrf is not None:
            return ssrf
        if not req.model or not req.model.strip():
            return self.messages.get("agent.endpoint.modelRequired")
        if not req.api_protocol or not req.api_protocol.strip():
            return self.messages.get("agent.endpoint.protocolRequired")
        if not ApiProtocol.is_valid(req.api_protocol):
            return self.messages.get("agent.endpoint.protocolInvalid")
        effort = req.reasoning_effort.strip().lower() if req.reasoning_effort and req.reasoning_effort.strip() else None
        if effort is not None and len(effort) > self.MAX_EFFORT_LEN:
            return self.messages.get("agent.endpoint.effortTooLong", {"max": self.MAX_EFFORT_LEN})
        if req.context_window is not None and (
            req.context_window < self.MIN_CONTEXT_WINDOW or req.context_window > self.MAX_CONTEXT_WINDOW
        ):
            return self.messages.get(
                "agent.endpoint.contextWindowInvalid",
                {"min": self.MIN_CONTEXT_WINDOW // 1000, "max": self.MAX_CONTEXT_WINDOW // 1000},
            )
        if require_key and (not req.api_key or not req.api_key.strip()):
            return self.messages.get("agent.endpoint.apiKeyRequired")
        return None

    @staticmethod
    def _truncate(exc: Exception) -> str:
        msg = str(exc) or type(exc).__name__
        return msg[:300]


# ==================== FastAPI Router (/api/ai/llm-endpoints) ====================


def _default_endpoint_service(request: Request) -> LlmEndpointService:
    svc = getattr(request.app.state, "llm_endpoint_service", None)
    if svc is None:
        raise RuntimeError("app.state.llm_endpoint_service is not configured")
    return svc


def create_llm_endpoints_router(
    *,
    get_service: Callable[[Request], LlmEndpointService] | None = None,
) -> APIRouter:
    """Create FastAPI router mounted at /api/ai/llm-endpoints/**."""
    router = APIRouter(prefix="/api/ai/llm-endpoints", tags=["BYOK LLM Endpoints"])
    resolve_service = get_service or _default_endpoint_service

    @router.get("")
    @router.get("/")
    async def list_endpoints(
        user_id: int = Depends(get_current_user_id),
        service: LlmEndpointService = Depends(resolve_service),
    ) -> Result[list[LlmEndpointView]]:
        rows = await service.list(user_id)
        return Result.ok([service.view(r) for r in rows])

    @router.post("")
    @router.post("/")
    async def create_endpoint(
        req: LlmEndpointSaveRequest,
        user_id: int = Depends(get_current_user_id),
        service: LlmEndpointService = Depends(resolve_service),
    ) -> Result[None]:
        err = await service.create(user_id, req)
        return Result.ok(None) if err is None else Result.fail(400, err)

    @router.get("/bindings")
    async def get_bindings(
        user_id: int = Depends(get_current_user_id),
        service: LlmEndpointService = Depends(resolve_service),
    ) -> Result[dict[str, int]]:
        return Result.ok(await service.bindings(user_id))

    @router.post("/bindings")
    async def set_binding(
        req: LlmBindRequest,
        user_id: int = Depends(get_current_user_id),
        service: LlmEndpointService = Depends(resolve_service),
    ) -> Result[None]:
        err = await service.bind(user_id, req.purpose, req.endpoint_id)
        return Result.ok(None) if err is None else Result.fail(400, err)

    @router.post("/models")
    async def list_models(
        req: LlmEndpointSaveRequest,
        id: int | None = Query(default=None),
        user_id: int = Depends(get_current_user_id),
        service: LlmEndpointService = Depends(resolve_service),
    ) -> Result[list[str]]:
        res = await service.list_models(user_id, id, req)
        return Result.ok(res.models) if res.error is None else Result.fail(400, res.error)

    @router.post("/test")
    async def test_endpoint(
        req: LlmEndpointSaveRequest,
        id: int | None = Query(default=None),
        user_id: int = Depends(get_current_user_id),
        service: LlmEndpointService = Depends(resolve_service),
    ) -> Result[None]:
        err = await service.test_connection(user_id, id, req)
        return Result.ok(None) if err is None else Result.fail(400, err)

    @router.put("/{endpoint_id}")
    async def update_endpoint(
        endpoint_id: int,
        req: LlmEndpointSaveRequest,
        user_id: int = Depends(get_current_user_id),
        service: LlmEndpointService = Depends(resolve_service),
    ) -> Result[None]:
        err = await service.update(user_id, endpoint_id, req)
        return Result.ok(None) if err is None else Result.fail(400, err)

    @router.delete("/{endpoint_id}")
    async def delete_endpoint(
        endpoint_id: int,
        user_id: int = Depends(get_current_user_id),
        service: LlmEndpointService = Depends(resolve_service),
    ) -> Result[None]:
        err = await service.delete(user_id, endpoint_id)
        return Result.ok(None) if err is None else Result.fail(400, err)

    @router.post("/{endpoint_id}/default")
    async def mark_default(
        endpoint_id: int,
        user_id: int = Depends(get_current_user_id),
        service: LlmEndpointService = Depends(resolve_service),
    ) -> Result[None]:
        err = await service.set_default(user_id, endpoint_id)
        return Result.ok(None) if err is None else Result.fail(400, err)

    return router
