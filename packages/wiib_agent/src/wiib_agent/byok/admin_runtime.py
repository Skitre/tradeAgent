"""Platform-owned admin LLM config manager (AiAgentRuntimeManager) and /api/admin/ai-agent/** router."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from fastapi import APIRouter, Depends, Request

from wiib_agent.byok.crypto import ApiKeyCrypto
from wiib_agent.byok.ssrf import BaseUrlGuard
from wiib_agent.llm.client import ByokModelBuilder
from wiib_agent.llm.protocols.base import ProtocolAdapter
from wiib_agent.llm.types import Message
from wiib_common.auth import require_admin
from wiib_common.db import Database
from wiib_common.enums import AiFunctions, ApiProtocol
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.market.binance_rest import BinanceRestClient, BinanceWeightReading
from wiib_common.schemas import CamelModel, Result

logger = logging.getLogger(__name__)

MAX_EFFORT_LEN = 16
MAX_BACKFILL_COUNT = 500


@dataclass(slots=True)
class AiRuntimeConfigRow:
    """Row in PostgreSQL `ai_runtime_config`."""

    id: int
    config_name: str
    api_key: str  # Encrypted when ApiKeyCrypto is configured, else plaintext
    base_url: str
    model: str | None
    reasoning_effort: str | None = None
    api_protocol: str = "openai"
    enabled: bool = True
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(slots=True)
class AiModelAssignmentRow:
    """Row in PostgreSQL `ai_model_assignment`."""

    id: int
    function_name: str
    config_id: int
    updated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class NamedModel:
    """Model name + instantiated ProtocolAdapter for platform background jobs."""

    name: str
    adapter: ProtocolAdapter


@dataclass(frozen=True, slots=True)
class AiAgentRuntime:
    """Resolved platform LLM models for background news translation (primary + optional fallback)."""

    news_translation: tuple[NamedModel, ...] = ()


class AiKeyView(CamelModel):
    id: int
    config_name: str
    api_key_tail: str
    base_url: str
    model: str | None = None
    reasoning_effort: str | None = None
    api_protocol: str = "openai"


class AiKeyRequest(CamelModel):
    id: int | None = None
    config_name: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    api_protocol: str | None = None


class AiModelAssignmentView(CamelModel):
    id: int | None = None
    function_name: str
    config_id: int
    updated_at: datetime | None = None


class AiAssignmentRequest(CamelModel):
    function_name: str | None = None
    config_id: int | None = None


class NewsBackfillRequest(CamelModel):
    count: int | None = None


class BinanceWeightView(CamelModel):
    used: int
    at: int
    limit: int


class NewsBackfillView(CamelModel):
    fetched: int
    inserted: int
    failed: bool = False


class AdminRuntimeRepository(Protocol):
    async def list_configs(self) -> list[AiRuntimeConfigRow]: ...
    async def get_config(self, config_id: int) -> AiRuntimeConfigRow | None: ...
    async def insert_config(self, row: AiRuntimeConfigRow) -> AiRuntimeConfigRow: ...
    async def update_config(self, row: AiRuntimeConfigRow) -> None: ...
    async def delete_config(self, config_id: int) -> None: ...
    async def list_assignments(self) -> list[AiModelAssignmentRow]: ...
    async def get_assignment(self, function_name: str) -> AiModelAssignmentRow | None: ...
    async def upsert_assignment(self, function_name: str, config_id: int) -> AiModelAssignmentRow: ...
    async def delete_assignment(self, function_name: str) -> None: ...


class PgAdminRuntimeRepository:
    """PostgreSQL repository for `ai_runtime_config` and `ai_model_assignment`."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _to_config(rec: Any) -> AiRuntimeConfigRow:
        return AiRuntimeConfigRow(
            id=int(rec["id"]),
            config_name=str(rec["config_name"]),
            api_key=str(rec["api_key"]),
            base_url=str(rec["base_url"]),
            model=rec["model"],
            reasoning_effort=rec["reasoning_effort"],
            api_protocol=str(rec["api_protocol"]),
            enabled=bool(rec["enabled"]),
            created_at=rec["created_at"],
            updated_at=rec["updated_at"],
        )

    @staticmethod
    def _to_assignment(rec: Any) -> AiModelAssignmentRow:
        return AiModelAssignmentRow(
            id=int(rec["id"]),
            function_name=str(rec["function_name"]),
            config_id=int(rec["config_id"]),
            updated_at=rec["updated_at"],
        )

    async def list_configs(self) -> list[AiRuntimeConfigRow]:
        rows = await self._db.fetch("SELECT * FROM ai_runtime_config ORDER BY id ASC")
        return [self._to_config(r) for r in rows]

    async def get_config(self, config_id: int) -> AiRuntimeConfigRow | None:
        rec = await self._db.fetchrow("SELECT * FROM ai_runtime_config WHERE id = $1", config_id)
        return self._to_config(rec) if rec else None

    async def insert_config(self, row: AiRuntimeConfigRow) -> AiRuntimeConfigRow:
        rec = await self._db.fetchrow(
            """
            INSERT INTO ai_runtime_config (
                config_name, api_key, base_url, model, reasoning_effort, api_protocol, enabled
            ) VALUES ($1, $2, $3, $4, $5, $6, $7)
            RETURNING *
            """,
            row.config_name,
            row.api_key,
            row.base_url,
            row.model,
            row.reasoning_effort,
            row.api_protocol,
            row.enabled,
        )
        assert rec is not None
        return self._to_config(rec)

    async def update_config(self, row: AiRuntimeConfigRow) -> None:
        await self._db.execute(
            """
            UPDATE ai_runtime_config
               SET config_name = $2,
                   api_key = $3,
                   base_url = $4,
                   model = $5,
                   reasoning_effort = $6,
                   api_protocol = $7,
                   updated_at = CURRENT_TIMESTAMP
             WHERE id = $1
            """,
            row.id,
            row.config_name,
            row.api_key,
            row.base_url,
            row.model,
            row.reasoning_effort,
            row.api_protocol,
        )

    async def delete_config(self, config_id: int) -> None:
        await self._db.execute("DELETE FROM ai_runtime_config WHERE id = $1", config_id)

    async def list_assignments(self) -> list[AiModelAssignmentRow]:
        rows = await self._db.fetch("SELECT * FROM ai_model_assignment ORDER BY id ASC")
        return [self._to_assignment(r) for r in rows]

    async def get_assignment(self, function_name: str) -> AiModelAssignmentRow | None:
        rec = await self._db.fetchrow(
            "SELECT * FROM ai_model_assignment WHERE function_name = $1 LIMIT 1",
            function_name,
        )
        return self._to_assignment(rec) if rec else None

    async def upsert_assignment(self, function_name: str, config_id: int) -> AiModelAssignmentRow:
        rec = await self._db.fetchrow(
            """
            INSERT INTO ai_model_assignment (function_name, config_id, updated_at)
            VALUES ($1, $2, CURRENT_TIMESTAMP)
            ON CONFLICT (function_name)
            DO UPDATE SET config_id = EXCLUDED.config_id, updated_at = CURRENT_TIMESTAMP
            RETURNING *
            """,
            function_name,
            config_id,
        )
        assert rec is not None
        return self._to_assignment(rec)

    async def delete_assignment(self, function_name: str) -> None:
        await self._db.execute("DELETE FROM ai_model_assignment WHERE function_name = $1", function_name)


class InMemoryAdminRuntimeRepository:
    """In-memory repository for unit tests."""

    def __init__(self) -> None:
        self._cfg_seq = 0
        self._asg_seq = 0
        self.configs: dict[int, AiRuntimeConfigRow] = {}
        self.assignments: dict[str, AiModelAssignmentRow] = {}

    async def list_configs(self) -> list[AiRuntimeConfigRow]:
        return sorted(self.configs.values(), key=lambda c: c.id)

    async def get_config(self, config_id: int) -> AiRuntimeConfigRow | None:
        return self.configs.get(config_id)

    async def insert_config(self, row: AiRuntimeConfigRow) -> AiRuntimeConfigRow:
        self._cfg_seq += 1
        stored = AiRuntimeConfigRow(
            id=self._cfg_seq,
            config_name=row.config_name,
            api_key=row.api_key,
            base_url=row.base_url,
            model=row.model,
            reasoning_effort=row.reasoning_effort,
            api_protocol=row.api_protocol,
            enabled=row.enabled,
            created_at=datetime.now(),
            updated_at=datetime.now(),
        )
        self.configs[stored.id] = stored
        return stored

    async def update_config(self, row: AiRuntimeConfigRow) -> None:
        if row.id in self.configs:
            row.updated_at = datetime.now()
            self.configs[row.id] = row

    async def delete_config(self, config_id: int) -> None:
        self.configs.pop(config_id, None)

    async def list_assignments(self) -> list[AiModelAssignmentRow]:
        return sorted(self.assignments.values(), key=lambda a: a.id)

    async def get_assignment(self, function_name: str) -> AiModelAssignmentRow | None:
        return self.assignments.get(function_name)

    async def upsert_assignment(self, function_name: str, config_id: int) -> AiModelAssignmentRow:
        existing = self.assignments.get(function_name)
        if existing is not None:
            existing.config_id = config_id
            existing.updated_at = datetime.now()
            return existing
        self._asg_seq += 1
        row = AiModelAssignmentRow(
            id=self._asg_seq,
            function_name=function_name,
            config_id=config_id,
            updated_at=datetime.now(),
        )
        self.assignments[function_name] = row
        return row

    async def delete_assignment(self, function_name: str) -> None:
        self.assignments.pop(function_name, None)


class AiAgentRuntimeManager:
    """Platform-owned LLM runtime manager for news translation slots."""

    MANAGED_FUNCTIONS: tuple[str, ...] = (
        AiFunctions.NEWS_TRANSLATION,
        AiFunctions.NEWS_TRANSLATION_FALLBACK,
    )
    OPTIONAL_FUNCTIONS: frozenset[str] = frozenset({AiFunctions.NEWS_TRANSLATION_FALLBACK})

    def __init__(
        self,
        repo: AdminRuntimeRepository,
        *,
        model_builder: ByokModelBuilder | None = None,
        crypto: ApiKeyCrypto | None = None,
    ) -> None:
        self.repo = repo
        self.model_builder = model_builder or ByokModelBuilder()
        self.crypto = crypto
        self._models: dict[tuple[str, str, str, str, str | None], ProtocolAdapter] = {}

    @classmethod
    def is_managed_function(cls, function_name: str | None) -> bool:
        return function_name in cls.MANAGED_FUNCTIONS

    @classmethod
    def is_optional_function(cls, function_name: str | None) -> bool:
        return function_name in cls.OPTIONAL_FUNCTIONS

    def encrypt_key(self, plaintext: str) -> str:
        if self.crypto is not None and self.crypto.configured:
            return self.crypto.encrypt(plaintext)
        return plaintext

    def decrypt_key(self, stored: str) -> str:
        if self.crypto is not None and self.crypto.configured:
            try:
                return self.crypto.decrypt(stored)
            except Exception:
                # Backward compatibility with legacy plaintext rows in ai_runtime_config
                return stored
        return stored

    def key_view(self, cfg: AiRuntimeConfigRow) -> AiKeyView:
        plain = self.decrypt_key(cfg.api_key)
        return AiKeyView(
            id=cfg.id,
            config_name=cfg.config_name,
            api_key_tail=ApiKeyCrypto.tail_of_plain(plain),
            base_url=cfg.base_url,
            model=cfg.model,
            reasoning_effort=cfg.reasoning_effort,
            api_protocol=cfg.api_protocol,
        )

    async def current(self) -> AiAgentRuntime:
        used: list[AiRuntimeConfigRow] = []
        primary = await self.repo.get_assignment(AiFunctions.NEWS_TRANSLATION)
        if primary is not None:
            used.append(await self._config_of(primary))
            fallback = await self.repo.get_assignment(AiFunctions.NEWS_TRANSLATION_FALLBACK)
            if fallback is not None:
                used.append(await self._config_of(fallback))

        specs: list[tuple[str, str, str, str, str | None]] = []
        named: list[NamedModel] = []
        for cfg in used:
            plain_key = self.decrypt_key(cfg.api_key)
            assert cfg.model is not None
            spec = (cfg.api_protocol, cfg.base_url, plain_key, cfg.model, cfg.reasoning_effort)
            specs.append(spec)
            adapter = self._models.get(spec)
            if adapter is None:
                adapter = self.model_builder.build(
                    protocol=cfg.api_protocol,
                    base_url=cfg.base_url,
                    api_key=plain_key,
                    model=cfg.model,
                    reasoning_effort=cfg.reasoning_effort,
                    web_search=False,
                )
                self._models[spec] = adapter
            named.append(NamedModel(name=cfg.model, adapter=adapter))

        # Evict stale cached adapters
        active = set(specs)
        for stale in [k for k in self._models if k not in active]:
            del self._models[stale]

        return AiAgentRuntime(news_translation=tuple(named))

    async def check(self) -> bool:
        try:
            await self.current()
            return True
        except Exception as exc:
            logger.error("Failed to assemble news translation runtime: %s", exc)
            return False

    async def is_config_referenced(self, config_id: int) -> bool:
        assignments = await self.repo.list_assignments()
        return any(self.is_managed_function(a.function_name) and a.config_id == config_id for a in assignments)

    async def _config_of(self, assignment: AiModelAssignmentRow) -> AiRuntimeConfigRow:
        cfg = await self.repo.get_config(assignment.config_id)
        if cfg is None:
            raise RuntimeError(
                f"{assignment.function_name} references missing LLM config (id={assignment.config_id})"
            )
        if not cfg.model or not cfg.model.strip():
            raise RuntimeError(
                f"{assignment.function_name} selected LLM config '{cfg.config_name}' has no model name"
            )
        return cfg


# ==================== FastAPI Admin Router (/api/admin/ai-agent) ====================


@dataclass(slots=True)
class AdminAgentDeps:
    runtime_manager: AiAgentRuntimeManager
    binance_rest: BinanceRestClient | None = None
    backfill_news: Callable[[int], Awaitable[Any]] | None = None
    messages: MessageCatalog = field(default_factory=get_message_catalog)


def _default_admin_deps(request: Request) -> AdminAgentDeps:
    deps = getattr(request.app.state, "admin_agent_deps", None)
    if deps is None:
        raise RuntimeError("app.state.admin_agent_deps is not configured")
    return deps


def _effort_of(req: AiKeyRequest) -> str | None:
    if req.reasoning_effort is None or not req.reasoning_effort.strip():
        return None
    return req.reasoning_effort.strip().lower()


def _base_url_of(req: AiKeyRequest) -> str:
    return (req.base_url or "").strip().rstrip("/")


def _reason(exc: Exception) -> str:
    msg = str(exc) or type(exc).__name__
    return msg[:300]


def create_admin_ai_agent_router(
    *,
    get_deps: Callable[[Request], AdminAgentDeps] | None = None,
) -> APIRouter:
    """Create FastAPI admin router at /api/admin/ai-agent/** guarded by require_admin."""
    router = APIRouter(
        prefix="/api/admin/ai-agent",
        tags=["AI Agent Admin"],
        dependencies=[Depends(require_admin)],
    )
    resolve_deps = get_deps or _default_admin_deps

    @router.get("/binance-weight")
    async def binance_weight(
        deps: AdminAgentDeps = Depends(resolve_deps),
    ) -> Result[BinanceWeightView]:
        if deps.binance_rest is not None:
            reading: BinanceWeightReading = deps.binance_rest.weight.reading()
            return Result.ok(BinanceWeightView(used=reading.used, at=reading.at, limit=reading.limit))
        return Result.ok(BinanceWeightView(used=0, at=0, limit=2400))

    @router.get("/keys")
    async def list_keys(
        deps: AdminAgentDeps = Depends(resolve_deps),
    ) -> Result[list[AiKeyView]]:
        mgr = deps.runtime_manager
        configs = await mgr.repo.list_configs()
        return Result.ok([mgr.key_view(c) for c in configs])

    @router.post("/keys")
    async def save_key(
        req: AiKeyRequest,
        deps: AdminAgentDeps = Depends(resolve_deps),
    ) -> Result[AiKeyView]:
        msgs = deps.messages
        mgr = deps.runtime_manager
        if not req.base_url or not req.base_url.strip():
            return Result.fail(400, msgs.get("agent.admin.baseUrlRequired"))
        if not req.config_name or not req.config_name.strip():
            return Result.fail(400, msgs.get("agent.admin.nameRequired"))
        if not req.model or not req.model.strip():
            return Result.fail(400, msgs.get("agent.admin.modelRequired"))

        effort = _effort_of(req)
        if effort is not None and len(effort) > MAX_EFFORT_LEN:
            return Result.fail(400, msgs.get("agent.admin.effortTooLong", {"max": MAX_EFFORT_LEN}))

        protocol = ApiProtocol.normalize(req.api_protocol)
        if not ApiProtocol.is_valid(protocol):
            return Result.fail(400, msgs.get("agent.admin.protocolUnsupported"))

        base_url = _base_url_of(req)
        saved: AiRuntimeConfigRow | None = None
        if req.id is not None:
            saved = await mgr.repo.get_config(req.id)
            if saved is None:
                return Result.fail(400, msgs.get("agent.admin.configNotFound"))

        if req.api_key and req.api_key.strip():
            stored_key = mgr.encrypt_key(req.api_key.strip())
        elif saved is not None and BaseUrlGuard.same_origin(saved.base_url, req.base_url):
            stored_key = saved.api_key
        else:
            key = "agent.admin.apiKeyRequired" if saved is None else "agent.admin.apiKeyRequiredNewHost"
            return Result.fail(400, msgs.get(key))

        if saved is None:
            row = await mgr.repo.insert_config(
                AiRuntimeConfigRow(
                    id=0,
                    config_name=req.config_name.strip(),
                    api_key=stored_key,
                    base_url=base_url,
                    model=req.model.strip(),
                    reasoning_effort=effort,
                    api_protocol=protocol,
                    enabled=True,
                )
            )
        else:
            saved.config_name = req.config_name.strip()
            saved.api_key = stored_key
            saved.base_url = base_url
            saved.model = req.model.strip()
            saved.reasoning_effort = effort
            saved.api_protocol = protocol
            await mgr.repo.update_config(saved)
            row = saved

        if not await mgr.check():
            return Result.fail(400, msgs.get("agent.admin.savedButTranslatorBroken"))
        return Result.ok(mgr.key_view(row))

    @router.post("/keys/models")
    async def list_key_models(
        req: AiKeyRequest,
        deps: AdminAgentDeps = Depends(resolve_deps),
    ) -> Result[list[str]]:
        msgs = deps.messages
        mgr = deps.runtime_manager
        if not req.base_url or not req.base_url.strip():
            return Result.fail(400, msgs.get("agent.admin.baseUrlRequired"))
        saved = await mgr.repo.get_config(req.id) if req.id is not None else None
        if req.api_key and req.api_key.strip():
            plain_key = req.api_key.strip()
        elif saved is not None and BaseUrlGuard.same_origin(saved.base_url, req.base_url):
            plain_key = mgr.decrypt_key(saved.api_key)
        else:
            key = "agent.admin.apiKeyRequired" if saved is None else "agent.admin.apiKeyRequiredNewHost"
            return Result.fail(400, msgs.get(key))
        try:
            models = await mgr.model_builder.list_models(
                protocol=req.api_protocol,
                base_url=_base_url_of(req),
                api_key=plain_key,
            )
            return Result.ok(models)
        except Exception as exc:
            return Result.fail(400, _reason(exc))

    @router.post("/keys/test")
    async def test_key(
        req: AiKeyRequest,
        deps: AdminAgentDeps = Depends(resolve_deps),
    ) -> Result[None]:
        msgs = deps.messages
        mgr = deps.runtime_manager
        if not req.base_url or not req.base_url.strip():
            return Result.fail(400, msgs.get("agent.admin.baseUrlRequired"))
        saved = await mgr.repo.get_config(req.id) if req.id is not None else None
        if req.api_key and req.api_key.strip():
            plain_key = req.api_key.strip()
        elif saved is not None and BaseUrlGuard.same_origin(saved.base_url, req.base_url):
            plain_key = mgr.decrypt_key(saved.api_key)
        else:
            key = "agent.admin.apiKeyRequired" if saved is None else "agent.admin.apiKeyRequiredNewHost"
            return Result.fail(400, msgs.get(key))
        if not req.model or not req.model.strip():
            return Result.fail(400, msgs.get("agent.admin.modelRequired"))
        protocol = ApiProtocol.normalize(req.api_protocol)
        if not ApiProtocol.is_valid(protocol):
            return Result.fail(400, msgs.get("agent.admin.protocolUnsupported"))
        try:
            adapter = mgr.model_builder.build(
                protocol=protocol,
                base_url=_base_url_of(req),
                api_key=plain_key,
                model=req.model.strip(),
                reasoning_effort=_effort_of(req),
                web_search=False,
            )
            await adapter.call([Message.user("ping")])
            return Result.ok(None)
        except Exception as exc:
            return Result.fail(400, msgs.get("agent.admin.connectFailed", {"reason": _reason(exc)}))

    @router.delete("/keys/{config_id}")
    async def delete_key(
        config_id: int,
        deps: AdminAgentDeps = Depends(resolve_deps),
    ) -> Result[None]:
        mgr = deps.runtime_manager
        if await mgr.is_config_referenced(config_id):
            return Result.fail(400, deps.messages.get("agent.admin.configInUse"))
        await mgr.repo.delete_config(config_id)
        return Result.ok(None)

    @router.get("/assignments")
    async def list_assignments(
        deps: AdminAgentDeps = Depends(resolve_deps),
    ) -> Result[list[AiModelAssignmentView]]:
        rows = await deps.runtime_manager.repo.list_assignments()
        filtered = [
            AiModelAssignmentView(
                id=a.id,
                function_name=a.function_name,
                config_id=a.config_id,
                updated_at=a.updated_at,
            )
            for a in rows
            if AiAgentRuntimeManager.is_managed_function(a.function_name)
        ]
        return Result.ok(filtered)

    @router.post("/assignments")
    async def save_assignments(
        assignments: list[AiAssignmentRequest],
        deps: AdminAgentDeps = Depends(resolve_deps),
    ) -> Result[None]:
        msgs = deps.messages
        mgr = deps.runtime_manager
        for req in assignments:
            if not req.function_name:
                return Result.fail(400, msgs.get("agent.admin.paramsIncomplete", {"what": "functionName"}))
            if not AiAgentRuntimeManager.is_managed_function(req.function_name):
                continue
            if req.config_id is None:
                if not AiAgentRuntimeManager.is_optional_function(req.function_name):
                    return Result.fail(400, msgs.get("agent.admin.paramsIncomplete", {"what": req.function_name}))
                await mgr.repo.delete_assignment(req.function_name)
                continue
            target = await mgr.repo.get_config(req.config_id)
            if target is None:
                return Result.fail(400, msgs.get("agent.admin.llmConfigNotFound", {"id": req.config_id}))
            if not target.model or not target.model.strip():
                return Result.fail(400, msgs.get("agent.admin.llmConfigNoModel", {"name": target.config_name}))
            await mgr.repo.upsert_assignment(req.function_name, req.config_id)

        if not await mgr.check():
            return Result.fail(400, msgs.get("agent.admin.assignedButTranslatorBroken"))
        return Result.ok(None)

    @router.post("/news/backfill")
    async def backfill_news(
        req: NewsBackfillRequest,
        deps: AdminAgentDeps = Depends(resolve_deps),
    ) -> Result[NewsBackfillView]:
        msgs = deps.messages
        if req.count is None or req.count < 1 or req.count > MAX_BACKFILL_COUNT:
            return Result.fail(400, msgs.get("agent.admin.backfillCountInvalid", {"max": MAX_BACKFILL_COUNT}))
        if deps.backfill_news is None:
            return Result.fail(500, "News backfill collector is not configured")
        res = await deps.backfill_news(req.count)
        view = NewsBackfillView(fetched=res.fetched, inserted=res.inserted, failed=res.failed)
        if view.failed:
            return Result.fail(
                400,
                msgs.get("agent.admin.backfillFailed", {"fetched": view.fetched, "inserted": view.inserted}),
            )
        return Result.ok(view)

    return router
