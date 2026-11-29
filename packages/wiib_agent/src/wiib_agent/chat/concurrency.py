"""Chat Workbench concurrency gate, context store/codec, display history, compactor & turn rewinder."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from wiib_agent.devices.protocols import (
    LlmClientProtocol,
    LlmMessage,
    PromptCatalogProtocol,
    SearchSource,
    ToolResultItem,
    UsageSnapshot,
    dt_to_ms,
    dumps_json,
    estimate_messages_tokens,
    get_default_prompt_catalog,
    now_ms,
)
from wiib_common.db import Database
from wiib_common.enums import AgentLang, ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.redis_client import RedisClient
from wiib_common.schemas import CamelModel

logger = logging.getLogger(__name__)


# ==================== 1. ChatConcurrencyGate ====================


class ChatOwner(StrEnum):
    WORKBENCH = "WORKBENCH"
    PROMPT_GEN = "PROMPT_GEN"


class AcquireStatus(StrEnum):
    OK = "OK"
    USER_BUSY = "USER_BUSY"
    GLOBAL_FULL = "GLOBAL_FULL"
    CLOSED = "CLOSED"


class ChatConcurrencyGate:
    """Shared concurrency gate for Chat Workbench and PromptGen.

    - Per-user limit = 1 via Redis `agent:chat:busy:{userId}` (`SET NX EX 3600`, value `{owner}:{slot}`)
      plus local `mine` map; collision raises `2203 CHAT_ALREADY_RUNNING` (or `2211 PROMPT_GEN_RUNNING`
      when currently held by PromptGen).
    - Process-local global cap = 10 concurrent turns -> `2204 CHAT_CAPACITY_FULL`.
    - Closed intake gate -> `2212 CHAT_SERVICE_UPDATING`.
    """

    KEY_PREFIX = "agent:chat:busy:"
    USER_SLOT_TTL_SECONDS = 3600
    DEFAULT_GLOBAL_LIMIT = 10
    _DELETE_IF_SAME_LUA = (
        "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end"
    )

    def __init__(
        self,
        redis: RedisClient | None = None,
        *,
        slot: str = "a",
        global_limit: int = DEFAULT_GLOBAL_LIMIT,
    ) -> None:
        self._redis = redis
        self._slot = slot
        self._global_limit = global_limit
        self._mine: dict[int, str] = {}
        self._open = True

    @classmethod
    def key(cls, user_id: int) -> str:
        return f"{cls.KEY_PREFIX}{user_id}"

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    @property
    def active_count(self) -> int:
        return len(self._mine)

    async def clear_leftovers(self) -> int:
        """Delete stale Redis busy keys owned by previous process on the same slot."""
        if self._redis is None:
            return 0
        suffix = f":{self._slot}"
        cleared = 0
        cursor: int | str = 0
        while True:
            cursor, keys = await self._redis.raw.scan(cursor=cursor, match=f"{self.KEY_PREFIX}*", count=500)
            for k in keys:
                val = await self._redis.get(k)
                if val is not None and val.endswith(suffix):
                    await self._redis.raw.eval(self._DELETE_IF_SAME_LUA, 1, k, val)
                    cleared += 1
            if cursor == 0 or cursor == "0":
                break
        return cleared

    async def try_acquire(self, user_id: int, owner: ChatOwner | str = ChatOwner.WORKBENCH) -> AcquireStatus:
        owner_name = owner.value if isinstance(owner, ChatOwner) else str(owner).upper()
        value = f"{owner_name}:{self._slot}"
        if user_id in self._mine:
            return AcquireStatus.USER_BUSY

        if self._redis is not None:
            claimed = await self._redis.set(
                self.key(user_id), value, ex=self.USER_SLOT_TTL_SECONDS, nx=True
            )
            if not claimed:
                return AcquireStatus.USER_BUSY

        if not self._open:
            await self._free_redis(user_id, value)
            return AcquireStatus.CLOSED

        if len(self._mine) >= self._global_limit:
            await self._free_redis(user_id, value)
            return AcquireStatus.GLOBAL_FULL

        self._mine[user_id] = value
        return AcquireStatus.OK

    async def acquire_or_throw(self, user_id: int, owner: ChatOwner | str = ChatOwner.WORKBENCH) -> None:
        status = await self.try_acquire(user_id, owner)
        if status == AcquireStatus.OK:
            return
        if status == AcquireStatus.CLOSED:
            raise BizException(ErrorCode.CHAT_SERVICE_UPDATING)
        if status == AcquireStatus.GLOBAL_FULL:
            raise BizException(ErrorCode.CHAT_CAPACITY_FULL)
        holder = await self._holder(user_id)
        if holder.startswith(f"{ChatOwner.PROMPT_GEN.value}:"):
            raise BizException(ErrorCode.PROMPT_GEN_RUNNING)
        raise BizException(ErrorCode.CHAT_ALREADY_RUNNING)

    async def _holder(self, user_id: int) -> str:
        local = self._mine.get(user_id)
        if local is not None:
            return local
        if self._redis is not None:
            shared = await self._redis.get(self.key(user_id))
            return shared or ""
        return ""

    async def is_busy(self, user_id: int) -> bool:
        if user_id in self._mine:
            return True
        if self._redis is not None:
            return await self._redis.get(self.key(user_id)) is not None
        return False

    async def release(self, user_id: int) -> None:
        value = self._mine.pop(user_id, None)
        if value is not None:
            await self._free_redis(user_id, value)

    async def _free_redis(self, user_id: int, value: str) -> None:
        if self._redis is None:
            return
        try:
            await self._redis.raw.eval(self._DELETE_IF_SAME_LUA, 1, self.key(user_id), value)
        except Exception as exc:
            logger.warning("[ChatGate] failed deleting busy key userId=%s: %s", user_id, exc)


# ==================== 2. ChatContextCodec & ChatContextStore ====================


@dataclass
class ChatContextState:
    messages: list[LlmMessage] = field(default_factory=list)
    context_tokens: int | None = None
    prefix: str | None = None


class ChatContextCodec:
    """Lossless JSON serialization for `workbench_chat_context.state`."""

    @staticmethod
    def encode(state: ChatContextState) -> bytes:
        payload: dict[str, Any] = {"messages": [m.to_dict() for m in state.messages]}
        if state.context_tokens is not None:
            payload["contextTokens"] = state.context_tokens
        if state.prefix is not None:
            payload["prefix"] = state.prefix
        return dumps_json(payload).encode("utf-8")

    @staticmethod
    def decode(raw: bytes | None) -> ChatContextState:
        if not raw:
            return ChatContextState()
        obj = json.loads(raw.decode("utf-8"))
        msgs = [LlmMessage.from_dict(m) for m in obj.get("messages", [])]
        ctx_toks = obj.get("contextTokens")
        return ChatContextState(
            messages=msgs,
            context_tokens=int(ctx_toks) if ctx_toks is not None else None,
            prefix=obj.get("prefix"),
        )


class ChatContextStoreProtocol(Protocol):
    async def load(self, session_id: str) -> ChatContextState: ...
    async def save(self, session_id: str, user_id: int, state: ChatContextState) -> None: ...
    async def purge(self, session_id: str) -> None: ...


class InMemoryChatContextStore:
    def __init__(self) -> None:
        self._blobs: dict[str, bytes] = {}

    async def load(self, session_id: str) -> ChatContextState:
        return ChatContextCodec.decode(self._blobs.get(session_id))

    async def save(self, session_id: str, user_id: int, state: ChatContextState) -> None:
        self._blobs[session_id] = ChatContextCodec.encode(state)

    async def purge(self, session_id: str) -> None:
        self._blobs.pop(session_id, None)


class PgChatContextStore:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def load(self, session_id: str) -> ChatContextState:
        raw = await self._db.fetchval(
            "SELECT state FROM workbench_chat_context WHERE session_id = $1", session_id
        )
        return ChatContextCodec.decode(bytes(raw) if raw is not None else None)

    async def save(self, session_id: str, user_id: int, state: ChatContextState) -> None:
        blob = ChatContextCodec.encode(state)
        await self._db.execute(
            """
            INSERT INTO workbench_chat_context (session_id, user_id, state, updated_at)
            VALUES ($1, $2, $3, CURRENT_TIMESTAMP)
            ON CONFLICT (session_id) DO UPDATE
               SET state = EXCLUDED.state, updated_at = CURRENT_TIMESTAMP
            """,
            session_id,
            user_id,
            blob,
        )

    async def purge(self, session_id: str) -> None:
        await self._db.execute("DELETE FROM workbench_chat_context WHERE session_id = $1", session_id)


# ==================== 3. ChatHistoryService (`workbench_chat_message`) ====================


class ChatRowKind(StrEnum):
    DEFERRED = "deferred"
    HITL_RESUME = "hitlResume"


class ContextUsageView(CamelModel):
    tokens: int
    window: int
    estimated: bool = False


class TurnMetaView(CamelModel):
    model_label: str | None = None
    model_calls: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    latency_ms: int | None = None
    context: ContextUsageView | None = None

    @classmethod
    def from_usage(
        cls,
        model_label: str,
        usage: UsageSnapshot | None,
        latency_ms: int,
        context: ContextUsageView | None,
    ) -> TurnMetaView:
        return cls(
            model_label=model_label,
            model_calls=usage.model_calls if usage else None,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            total_tokens=usage.total_tokens if usage else None,
            cached_tokens=usage.cached_tokens if usage else None,
            latency_ms=latency_ms,
            context=context,
        )


class WorkbenchSessionSummary(CamelModel):
    session_id: str
    title: str
    message_count: int
    last_at: int


class WorkbenchChatMessageView(CamelModel):
    id: int
    role: str
    content: str
    created_at: int
    meta: TurnMetaView | None = None
    sources: list[dict[str, Any]] | None = None
    steps: list[dict[str, Any]] | None = None
    kind: str | None = None


class ChatHistoryServiceProtocol(Protocol):
    async def append(
        self,
        session_id: str,
        user_id: int,
        role: str,
        content: str,
        *,
        meta: TurnMetaView | None = None,
        sources: Sequence[SearchSource] | None = None,
        steps: list[dict[str, Any]] | None = None,
    ) -> int | None: ...
    async def delete_message(self, message_id: int) -> None: ...
    async def messages(self, session_id: str) -> list[WorkbenchChatMessageView]: ...
    async def sessions(self, user_id: int, limit: int = 50) -> list[WorkbenchSessionSummary]: ...
    async def session_ids(self, user_id: int) -> list[str]: ...
    async def delete_session(self, session_id: str) -> None: ...


def detect_row_kind(role: str, content: str, prompts: PromptCatalogProtocol) -> str | None:
    if role == "assistant":
        for lang in (AgentLang.ZH, AgentLang.EN):
            header = prompts.get(lang, "chat.wake.header")
            if header and content.startswith(header):
                return ChatRowKind.DEFERRED.value
    elif role == "user":
        for lang in (AgentLang.ZH, AgentLang.EN):
            resume = prompts.get(lang, "chat.hitl.resumeMessage")
            if resume and content.strip() == resume.strip():
                return ChatRowKind.HITL_RESUME.value
    return None


@dataclass
class _StoredMessage:
    id: int
    session_id: str
    user_id: int
    role: str
    content: str
    created_at: int
    meta: TurnMetaView | None = None
    sources: list[dict[str, Any]] | None = None
    steps: list[dict[str, Any]] | None = None


class InMemoryChatHistoryService:
    def __init__(self, prompts: PromptCatalogProtocol | None = None) -> None:
        self._prompts = prompts or get_default_prompt_catalog()
        self._rows: list[_StoredMessage] = []
        self._seq = 0

    async def append(
        self,
        session_id: str,
        user_id: int,
        role: str,
        content: str,
        *,
        meta: TurnMetaView | None = None,
        sources: Sequence[SearchSource] | None = None,
        steps: list[dict[str, Any]] | None = None,
    ) -> int | None:
        if not content or not content.strip():
            return None
        self._seq += 1
        src_list = [s.to_dict() for s in sources] if sources else None
        self._rows.append(
            _StoredMessage(
                id=self._seq,
                session_id=session_id,
                user_id=user_id,
                role=role,
                content=content,
                created_at=now_ms(),
                meta=meta,
                sources=src_list,
                steps=steps if steps else None,
            )
        )
        return self._seq

    async def delete_message(self, message_id: int) -> None:
        self._rows = [r for r in self._rows if r.id != message_id]

    async def messages(self, session_id: str) -> list[WorkbenchChatMessageView]:
        rows = [r for r in self._rows if r.session_id == session_id]
        rows.sort(key=lambda r: r.id)
        return [
            WorkbenchChatMessageView(
                id=r.id,
                role=r.role,
                content=r.content,
                created_at=r.created_at,
                meta=r.meta,
                sources=r.sources,
                steps=r.steps,
                kind=detect_row_kind(r.role, r.content, self._prompts),
            )
            for r in rows
        ]

    async def sessions(self, user_id: int, limit: int = 50) -> list[WorkbenchSessionSummary]:
        by_sess: dict[str, list[_StoredMessage]] = {}
        for r in self._rows:
            if r.user_id == user_id:
                by_sess.setdefault(r.session_id, []).append(r)
        out: list[WorkbenchSessionSummary] = []
        for sid, rows in by_sess.items():
            rows.sort(key=lambda r: r.id)
            first_user = next((r.content for r in rows if r.role == "user"), rows[0].content)
            out.append(
                WorkbenchSessionSummary(
                    session_id=sid,
                    title=first_user[:60],
                    message_count=len(rows),
                    last_at=rows[-1].created_at,
                )
            )
        out.sort(key=lambda s: s.last_at, reverse=True)
        return out[:limit]

    async def session_ids(self, user_id: int) -> list[str]:
        return list({r.session_id for r in self._rows if r.user_id == user_id})

    async def delete_session(self, session_id: str) -> None:
        self._rows = [r for r in self._rows if r.session_id != session_id]


class PgChatHistoryService:
    def __init__(self, db: Database, prompts: PromptCatalogProtocol | None = None) -> None:
        self._db = db
        self._prompts = prompts or get_default_prompt_catalog()

    async def append(
        self,
        session_id: str,
        user_id: int,
        role: str,
        content: str,
        *,
        meta: TurnMetaView | None = None,
        sources: Sequence[SearchSource] | None = None,
        steps: list[dict[str, Any]] | None = None,
    ) -> int | None:
        if not content or not content.strip():
            return None
        src_json = dumps_json([s.to_dict() for s in sources]) if sources else None
        steps_json = dumps_json(steps) if steps else None
        ctx = meta.context if meta else None
        new_id = await self._db.fetchval(
            """
            INSERT INTO workbench_chat_message (
                session_id, user_id, role, content, model_label, model_calls,
                prompt_tokens, completion_tokens, total_tokens, cached_tokens,
                latency_ms, sources, steps, context_tokens, context_window, context_estimated
            ) VALUES (
                $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12::jsonb,$13::jsonb,$14,$15,$16
            ) RETURNING id
            """,
            session_id,
            user_id,
            role,
            content,
            (meta.model_label[:200] if meta and meta.model_label else None),
            meta.model_calls if meta else None,
            meta.prompt_tokens if meta else None,
            meta.completion_tokens if meta else None,
            meta.total_tokens if meta else None,
            meta.cached_tokens if meta else None,
            meta.latency_ms if meta else None,
            src_json,
            steps_json,
            ctx.tokens if ctx else None,
            ctx.window if ctx else None,
            ctx.estimated if ctx else None,
        )
        return int(new_id)

    async def delete_message(self, message_id: int) -> None:
        await self._db.execute("DELETE FROM workbench_chat_message WHERE id = $1", message_id)

    async def messages(self, session_id: str) -> list[WorkbenchChatMessageView]:
        rows = await self._db.fetch(
            "SELECT * FROM workbench_chat_message WHERE session_id = $1 ORDER BY id ASC",
            session_id,
        )
        out: list[WorkbenchChatMessageView] = []
        for r in rows:
            meta: TurnMetaView | None = None
            if r["role"] == "assistant" and (r["model_label"] is not None or r["latency_ms"] is not None):
                ctx = (
                    ContextUsageView(
                        tokens=int(r["context_tokens"]),
                        window=int(r["context_window"]),
                        estimated=bool(r["context_estimated"]),
                    )
                    if r["context_tokens"] is not None and r["context_window"] is not None
                    else None
                )
                meta = TurnMetaView(
                    model_label=r["model_label"],
                    model_calls=r["model_calls"],
                    prompt_tokens=r["prompt_tokens"],
                    completion_tokens=r["completion_tokens"],
                    total_tokens=r["total_tokens"],
                    cached_tokens=r["cached_tokens"],
                    latency_ms=r["latency_ms"],
                    context=ctx,
                )
            sources = json.loads(r["sources"]) if isinstance(r["sources"], str) else r["sources"]
            steps = json.loads(r["steps"]) if isinstance(r["steps"], str) else r["steps"]
            out.append(
                WorkbenchChatMessageView(
                    id=int(r["id"]),
                    role=r["role"],
                    content=r["content"],
                    created_at=dt_to_ms(r["created_at"]),
                    meta=meta,
                    sources=sources,
                    steps=steps,
                    kind=detect_row_kind(r["role"], r["content"], self._prompts),
                )
            )
        return out

    async def sessions(self, user_id: int, limit: int = 50) -> list[WorkbenchSessionSummary]:
        rows = await self._db.fetch(
            """
            SELECT session_id,
                   COUNT(*) AS message_count,
                   MAX(created_at) AS last_at,
                   (ARRAY_AGG(content ORDER BY id ASC) FILTER (WHERE role = 'user'))[1] AS first_q,
                   (ARRAY_AGG(content ORDER BY id ASC))[1] AS first_any
              FROM workbench_chat_message
             WHERE user_id = $1
             GROUP BY session_id
             ORDER BY MAX(id) DESC
             LIMIT $2
            """,
            user_id,
            limit,
        )
        return [
            WorkbenchSessionSummary(
                session_id=r["session_id"],
                title=str(r["first_q"] or r["first_any"] or "")[:60],
                message_count=int(r["message_count"]),
                last_at=dt_to_ms(r["last_at"]),
            )
            for r in rows
        ]

    async def session_ids(self, user_id: int) -> list[str]:
        rows = await self._db.fetch(
            "SELECT DISTINCT session_id FROM workbench_chat_message WHERE user_id = $1", user_id
        )
        return [str(r["session_id"]) for r in rows]

    async def delete_session(self, session_id: str) -> None:
        await self._db.execute("DELETE FROM workbench_chat_message WHERE session_id = $1", session_id)


# ==================== 4. ContextCompactor & ChatTurnRewinder ====================


def turn_lang(message: LlmMessage, prompts: PromptCatalogProtocol) -> AgentLang | None:
    if message.role != "user":
        return None
    for lang in (AgentLang.ZH, AgentLang.EN):
        prefix = prompts.get(lang, "chat.turn.timePrefix")
        if prefix and message.content.startswith(prefix):
            return lang
    return None


class ContextCompactor:
    """Compacts long chat histories when `context_tokens >= 0.9 * context_window`."""

    SLIM_TOOL_RESULT_CHARS = 2000
    DEFAULT_TRIGGER_RATIO = 0.9

    def __init__(
        self,
        prompts: PromptCatalogProtocol | None = None,
        *,
        trigger_ratio: float = DEFAULT_TRIGGER_RATIO,
    ) -> None:
        self._prompts = prompts or get_default_prompt_catalog()
        self._trigger_ratio = trigger_ratio

    def should_compact(
        self, context_window: int, context_tokens: int | None, history: Sequence[LlmMessage]
    ) -> bool:
        tokens = context_tokens if context_tokens is not None else estimate_messages_tokens(history)
        return tokens >= context_window * self._trigger_ratio

    async def compact(
        self,
        client: LlmClientProtocol,
        lang: AgentLang,
        history: Sequence[LlmMessage],
        cancel_event: asyncio.Event | None = None,
    ) -> list[LlmMessage] | None:
        request = [*history, LlmMessage.user(self._prompts.get(lang, "chat.compact.instruction"))]
        summary: str | None = None
        try:
            summary = await self._summarize(client, request, cancel_event)
        except Exception as exc:
            logger.warning("[ContextCompactor] first attempt failed, retrying slim: %s", exc)
            if cancel_event is not None and cancel_event.is_set():
                return None
            try:
                summary = await self._summarize(client, self._slim(request), cancel_event)
            except Exception as again:
                logger.warning("[ContextCompactor] slim retry failed: %s", again)
                return None

        if not summary:
            return None
        preamble = self._prompts.get(lang, "chat.compact.preamble")
        compacted: list[LlmMessage] = [LlmMessage.user(f"{preamble}\n\n{summary}")]
        compacted.extend(self.recent_turn(history))
        return compacted

    async def _summarize(
        self,
        client: LlmClientProtocol,
        request: Sequence[LlmMessage],
        cancel_event: asyncio.Event | None,
    ) -> str | None:
        parts: list[str] = []
        had_tools = False
        async for chunk in client.stream(request, cancel_event=cancel_event):
            if cancel_event is not None and cancel_event.is_set():
                return None
            if chunk.tool_calls:
                had_tools = True
            if chunk.text:
                parts.append(chunk.text)
        if (cancel_event is not None and cancel_event.is_set()) or had_tools:
            return None
        text = "".join(parts).strip()
        return text if text else None

    def recent_turn(self, history: Sequence[LlmMessage]) -> list[LlmMessage]:
        start = len(history) - 1
        while start >= 0 and turn_lang(history[start], self._prompts) is None:
            start -= 1
        if start < 0:
            return []
        recent: list[LlmMessage] = []
        for msg in history[start:]:
            if msg.role == "user":
                recent.append(msg)
            elif msg.role == "assistant" and not msg.has_tool_calls() and msg.content.strip():
                recent.append(LlmMessage.assistant(msg.content))
        return recent

    @classmethod
    def _slim(cls, messages: Sequence[LlmMessage]) -> list[LlmMessage]:
        out: list[LlmMessage] = []
        for m in messages:
            if m.role == "assistant":
                out.append(m.without_opaque())
            elif m.role == "tool":
                clipped = [
                    ToolResultItem(
                        id=tr.id,
                        name=tr.name,
                        content=(
                            tr.content
                            if len(tr.content) <= cls.SLIM_TOOL_RESULT_CHARS
                            else tr.content[: cls.SLIM_TOOL_RESULT_CHARS] + "…"
                        ),
                    )
                    for tr in m.tool_results
                ]
                out.append(LlmMessage.tool(clipped))
            else:
                out.append(m)
        return out


@dataclass(frozen=True)
class RewindRollback:
    question: str
    answer_id: int
    before: ChatContextState


class ChatTurnRewinder:
    """Rewinds `workbench_chat_context` to before the last user question for `/regenerate` (`2206` if unrewindable)."""

    def __init__(
        self,
        history_service: ChatHistoryServiceProtocol,
        context_store: ChatContextStoreProtocol,
        prompts: PromptCatalogProtocol | None = None,
    ) -> None:
        self._history = history_service
        self._context = context_store
        self._prompts = prompts or get_default_prompt_catalog()

    async def rewind(self, session_id: str, user_id: int) -> RewindRollback | None:
        history = await self._history.messages(session_id)
        if not history or history[-1].role != "assistant" or history[-1].kind == ChatRowKind.DEFERRED.value:
            return None
        answer = history[-1]
        question: str | None = None
        for msg in reversed(history[:-1]):
            if msg.role == "user":
                question = msg.content
                break
        if question is None:
            return None

        state = await self._context.load(session_id)
        cut = self._cut_at(state.messages, question)
        if cut < 0:
            return None
        if cut == 0 and len(state.messages) > 1 and state.messages[1].role == "system":
            return None

        rewound = ChatContextState(
            messages=list(state.messages[:cut]),
            context_tokens=None,
            prefix=state.prefix,
        )
        await self._context.save(session_id, user_id, rewound)
        return RewindRollback(question=question, answer_id=answer.id, before=state)

    def _cut_at(self, messages: Sequence[LlmMessage], question: str) -> int:
        for i in range(len(messages) - 1, -1, -1):
            lang = turn_lang(messages[i], self._prompts)
            if lang is not None:
                q_prefix = self._prompts.get(lang, "chat.turn.questionPrefix")
                return i if messages[i].content.endswith(f"{q_prefix}{question}") else -1
        return -1
