"""Background child runs, HITL ApprovalGate, DeepAnalysisService, H+12h NarrativeVerification, Delegate & TraderPicker."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Protocol

from pydantic import Field

from wiib_agent.chat.concurrency import ChatContextState, ChatContextStoreProtocol
from wiib_agent.devices.protocols import (
    LlmClientFactory,
    LlmClientProtocol,
    LlmMessage,
    MarketDataProviderProtocol,
    PromptCatalogProtocol,
    ReactLoopOptions,
    ReactLoopRunner,
    SimpleReactLoopRunner,
    ToolBuilderProtocol,
    ToolCallItem,
    ToolResultItem,
    dumps_json,
    estimate_messages_tokens,
    extract_json,
    get_default_prompt_catalog,
    now_ms,
    utc_now,
)
from wiib_agent.trader.models import AiTraderRecord
from wiib_common.db import Database
from wiib_common.enums import AgentLang
from wiib_common.schemas import CamelModel

logger = logging.getLogger(__name__)


# ==================== 1. WorkbenchPrefService ====================


class WorkbenchPrefsView(CamelModel):
    sub_agents_enabled: bool = True
    sub_agent_limit: int = 3
    max_limit: int = 5


class WorkbenchPrefService:
    """Per-user workbench sub-agent preferences (`user_workbench_pref`), default 3, hard max 5."""

    DEFAULT_LIMIT = 3
    HARD_LIMIT = 5

    def __init__(self, db: Database | None = None, *, hard_limit: int = HARD_LIMIT) -> None:
        self._db = db
        self.hard_limit = hard_limit
        self._mem: dict[int, tuple[bool, int]] = {}

    async def get(self, user_id: int) -> WorkbenchPrefsView:
        if self._db is not None:
            row = await self._db.fetchrow(
                "SELECT sub_agents_enabled, sub_agent_limit FROM user_workbench_pref WHERE user_id = $1",
                user_id,
            )
            if row is not None:
                lim = max(1, min(int(row["sub_agent_limit"]), self.hard_limit))
                return WorkbenchPrefsView(
                    sub_agents_enabled=bool(row["sub_agents_enabled"]),
                    sub_agent_limit=lim,
                    max_limit=self.hard_limit,
                )
            return WorkbenchPrefsView(
                sub_agents_enabled=True,
                sub_agent_limit=min(self.DEFAULT_LIMIT, self.hard_limit),
                max_limit=self.hard_limit,
            )

        enabled, lim = self._mem.get(user_id, (True, min(self.DEFAULT_LIMIT, self.hard_limit)))
        return WorkbenchPrefsView(sub_agents_enabled=enabled, sub_agent_limit=lim, max_limit=self.hard_limit)

    async def save(self, user_id: int, sub_agents_enabled: bool, sub_agent_limit: int | None) -> WorkbenchPrefsView:
        raw_lim = self.DEFAULT_LIMIT if sub_agent_limit is None else sub_agent_limit
        clamped = max(1, min(raw_lim, self.hard_limit))
        if self._db is not None:
            await self._db.execute(
                """
                INSERT INTO user_workbench_pref (user_id, sub_agents_enabled, sub_agent_limit, updated_at)
                VALUES ($1, $2, $3, CURRENT_TIMESTAMP)
                ON CONFLICT (user_id) DO UPDATE
                   SET sub_agents_enabled = EXCLUDED.sub_agents_enabled,
                       sub_agent_limit = EXCLUDED.sub_agent_limit,
                       updated_at = CURRENT_TIMESTAMP
                """,
                user_id,
                sub_agents_enabled,
                clamped,
            )
        else:
            self._mem[user_id] = (sub_agents_enabled, clamped)
        return WorkbenchPrefsView(
            sub_agents_enabled=sub_agents_enabled,
            sub_agent_limit=clamped,
            max_limit=self.hard_limit,
        )


# ==================== 2. WorkbenchRunRegistry ====================


EventPublisher = Callable[[str, dict[str, Any]], bool]


@dataclass
class _ActiveRun:
    publish: EventPublisher
    cancel: asyncio.Event
    on_cancel: list[Callable[[], Any]] = field(default_factory=list)


class WorkbenchRunRegistry:
    """Tracks active workbench SSE turns per session for event fan-out and cancellation."""

    def __init__(self) -> None:
        self._active: dict[str, _ActiveRun] = {}

    def start(self, session_id: str, publish: EventPublisher, cancel: asyncio.Event) -> None:
        self._active[session_id] = _ActiveRun(publish=publish, cancel=cancel)

    def finish(self, session_id: str) -> None:
        self._active.pop(session_id, None)

    def is_running(self, session_id: str) -> bool:
        return session_id in self._active

    def on_cancel(self, session_id: str, cb: Callable[[], Any]) -> None:
        run = self._active.get(session_id)
        if run is None:
            return
        if run.cancel.is_set():
            cb()
        else:
            run.on_cancel.append(cb)

    def request_cancel(self, session_id: str) -> bool:
        run = self._active.get(session_id)
        if run is None:
            return False
        run.cancel.set()
        for cb in list(run.on_cancel):
            try:
                cb()
            except Exception:
                pass
        return True

    def publish(self, session_id: str, event: str, data: dict[str, Any]) -> bool:
        run = self._active.get(session_id)
        if run is None:
            return False
        return run.publish(event, data)

    def publish_progress(self, session_id: str, text: str) -> bool:
        return self.publish(session_id, "progress", {"text": text})

    def publish_tool_calls(
        self, session_id: str, calls: Sequence[ToolCallItem], *, run_id: str | None = None
    ) -> bool:
        payload: dict[str, Any] = {
            "calls": [{"id": c.id, "name": c.name, "args": c.parsed_args()} for c in calls]
        }
        if run_id is not None:
            payload["runId"] = run_id
        return self.publish(session_id, "tool_calls", payload)

    def publish_form_request(
        self, session_id: str, form: str, prefill: dict[str, Any] | None = None
    ) -> bool:
        payload: dict[str, Any] = {"form": form}
        if prefill is not None:
            payload["prefill"] = prefill
        return self.publish(session_id, "form_request", payload)

    def publish_behavior_report(self, session_id: str, report: dict[str, Any]) -> bool:
        return self.publish(session_id, "behavior_report", {"report": report})

    def publish_trader_pick(
        self,
        session_id: str,
        request_id: str,
        seconds: int,
        traders: list[dict[str, Any]],
    ) -> bool:
        return self.publish(
            session_id,
            "trader_pick",
            {"requestId": request_id, "seconds": seconds, "traders": traders},
        )


# ==================== 3. ChildRunRegistry ====================


class ChildRunKind(StrEnum):
    DELEGATE = "DELEGATE"
    DEEP_ANALYSIS = "DEEP_ANALYSIS"


class ChildRunStatus(StrEnum):
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ChildRunView(CamelModel):
    run_id: str
    kind: str
    label: str
    brief: str | None = None
    started_at: int
    ended_at: int | None = None
    status: str
    error: str | None = None
    steps: list[dict[str, Any]] = Field(default_factory=list)


class ChildRun:
    def __init__(
        self,
        run_id: str,
        session_id: str,
        user_id: int,
        kind: ChildRunKind,
        label: str,
        brief: str | None,
        lang: AgentLang,
    ) -> None:
        self.id = run_id
        self.session_id = session_id
        self.user_id = user_id
        self.kind = kind
        self.label = label
        self.brief = brief
        self.lang = lang
        self.started_at = now_ms()
        self.ended_at: int | None = None
        self.status = ChildRunStatus.RUNNING
        self.error: str | None = None
        self.cancel = asyncio.Event()
        self.steps: list[dict[str, Any]] = []

    def add_phase(self, text: str) -> None:
        for s in self.steps:
            s["active"] = False
        self.steps.append({"kind": "phase", "text": text, "active": True})

    def add_tool_calls(self, calls: Sequence[ToolCallItem]) -> None:
        for s in self.steps:
            s["active"] = False
        for c in calls:
            args = c.parsed_args()
            self.steps.append(
                {
                    "kind": "tool",
                    "id": c.id,
                    "name": c.name,
                    "args": args if isinstance(args, dict) else None,
                    "active": True,
                }
            )

    def mark_cancelled(self) -> None:
        if self.status == ChildRunStatus.RUNNING:
            self.status = ChildRunStatus.CANCELLED
            self.ended_at = now_ms()
            self.cancel.set()
            for s in self.steps:
                s["active"] = False

    def end(self, status: ChildRunStatus, error: str | None = None) -> None:
        self.status = status
        self.error = error
        self.ended_at = now_ms()
        for s in self.steps:
            s["active"] = False

    def view(self) -> ChildRunView:
        return ChildRunView(
            run_id=self.id,
            kind=self.kind.value,
            label=self.label,
            brief=self.brief,
            started_at=self.started_at,
            ended_at=self.ended_at,
            status=self.status.value,
            error=self.error,
            steps=list(self.steps),
        )


@dataclass
class ChildSpawnResult:
    run: ChildRun | None
    refusal: str | None

    @property
    def started(self) -> bool:
        return self.run is not None


@dataclass
class ChildSessionState:
    pending: bool
    runs: list[ChildRunView]

    @property
    def running_count(self) -> int:
        return sum(1 for r in self.runs if r.status == ChildRunStatus.RUNNING.value)


@dataclass
class _ChildSession:
    runs: list[ChildRun] = field(default_factory=list)
    inbox: deque[LlmMessage] | None = None
    pending: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ChildRunRegistry:
    """Manages background child runs (global cap 20, per-user pref limit max 5, 300s timeout, 4000-char clip)."""

    DEFAULT_GLOBAL_CAP = 20
    DEFAULT_TIMEOUT_SECONDS = 300.0
    DEFAULT_REPORT_MAX_CHARS = 4000

    def __init__(
        self,
        context_store: ChatContextStoreProtocol,
        run_registry: WorkbenchRunRegistry,
        prefs: WorkbenchPrefService,
        prompts: PromptCatalogProtocol | None = None,
        *,
        max_concurrent_children: int = DEFAULT_GLOBAL_CAP,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        report_max_chars: int = DEFAULT_REPORT_MAX_CHARS,
    ) -> None:
        self._context_store = context_store
        self._run_registry = run_registry
        self._prefs = prefs
        self._prompts = prompts or get_default_prompt_catalog()
        self._global_cap = max_concurrent_children
        self._active_global = 0
        self._timeout_seconds = timeout_seconds
        self._report_max_chars = report_max_chars
        self._sessions: dict[str, _ChildSession] = {}
        self._seq = 0
        self._cut = False
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def spawn(
        self,
        *,
        session_id: str,
        user_id: int,
        kind: ChildRunKind,
        label: str,
        brief: str | None,
        lang: AgentLang,
        body: Callable[[ChildRun], Awaitable[str]],
    ) -> ChildSpawnResult:
        user_prefs = await self._prefs.get(user_id)
        if kind == ChildRunKind.DELEGATE and not user_prefs.sub_agents_enabled:
            return ChildSpawnResult(None, self._prompts.get(lang, "chat.childRun.refused.disabled"))
        if self._cut:
            return ChildSpawnResult(None, self._prompts.get(lang, "chat.childRun.refused.updating"))
        if self._running_of(user_id) >= user_prefs.sub_agent_limit:
            return ChildSpawnResult(
                None,
                self._prompts.get(lang, "chat.childRun.refused.limit", {"limit": user_prefs.sub_agent_limit}),
            )
        if self._active_global >= self._global_cap:
            return ChildSpawnResult(None, self._prompts.get(lang, "chat.childRun.refused.busy"))

        self._active_global += 1
        self._seq += 1
        run = ChildRun(str(self._seq), session_id, user_id, kind, label, brief, lang)
        sess = self._sessions.setdefault(session_id, _ChildSession())
        sess.runs.append(run)

        payload: dict[str, Any] = {"runId": run.id, "kind": kind.value, "label": label}
        if brief is not None:
            payload["brief"] = brief
        self._run_registry.publish(session_id, "child_start", payload)

        task = asyncio.create_task(self._execute_child(sess, run, body))
        self._tasks[run.id] = task
        task.add_done_callback(lambda _: self._tasks.pop(run.id, None))
        return ChildSpawnResult(run, None)

    async def _execute_child(
        self,
        sess: _ChildSession,
        run: ChildRun,
        body: Callable[[ChildRun], Awaitable[str]],
    ) -> None:
        text: str | None = None
        err: BaseException | None = None
        try:
            text = await asyncio.wait_for(body(run), timeout=self._timeout_seconds)
        except BaseException as exc:
            err = exc
        finally:
            self._active_global = max(0, self._active_global - 1)

        if run.status == ChildRunStatus.CANCELLED:
            self._publish_done(run)
            return

        failed = err is not None
        if isinstance(err, TimeoutError):
            run.cancel.set()
            body_text = self._prompts.get(run.lang, "chat.childRun.timeout")
        elif failed:
            body_text = str(err) or self._prompts.get(run.lang, "llm.error.fallback")
        else:
            body_text = self._clip(text or "")

        status_word = self._prompts.get(
            run.lang, "chat.childRun.status.failed" if failed else "chat.childRun.status.done"
        )
        tag = self._prompts.get(
            run.lang,
            "chat.childRun.tag",
            {"id": run.id, "label": run.label, "status": status_word},
        )
        report = LlmMessage.user(f"{tag}\n{body_text}")

        async with sess.lock:
            if run.status == ChildRunStatus.CANCELLED:
                self._publish_done(run)
                return
            if sess.inbox is not None:
                sess.inbox.append(report)
            else:
                cur = await self._context_store.load(run.session_id)
                updated = self._append_reports(cur, [report])
                await self._context_store.save(run.session_id, run.user_id, updated)
                sess.pending = True
            run.end(ChildRunStatus.FAILED if failed else ChildRunStatus.DONE, body_text if failed else None)

        self._publish_done(run)

    def _publish_done(self, run: ChildRun) -> None:
        payload: dict[str, Any] = {"runId": run.id, "status": run.status.value}
        if run.error is not None:
            payload["error"] = run.error
        self._run_registry.publish(run.session_id, "child_done", payload)

    async def attach_turn(self, session_id: str, inbox: deque[LlmMessage]) -> None:
        sess = self._sessions.setdefault(session_id, _ChildSession())
        async with sess.lock:
            sess.inbox = inbox
            sess.pending = False

    async def settle(self, session_id: str, user_id: int, state: ChatContextState) -> bool:
        sess = self._sessions.setdefault(session_id, _ChildSession())
        async with sess.lock:
            leftover = list(sess.inbox) if sess.inbox else []
            sess.inbox = None
            await self._context_store.save(session_id, user_id, self._append_reports(state, leftover))
            sess.pending = bool(leftover)
            return sess.pending

    async def detach_turn(self, session_id: str, user_id: int) -> None:
        sess = self._sessions.setdefault(session_id, _ChildSession())
        async with sess.lock:
            leftover = list(sess.inbox) if sess.inbox else []
            sess.inbox = None
            if leftover:
                cur = await self._context_store.load(session_id)
                await self._context_store.save(session_id, user_id, self._append_reports(cur, leftover))
                sess.pending = True

    def state(self, session_id: str) -> ChildSessionState:
        sess = self._sessions.get(session_id)
        if sess is None:
            return ChildSessionState(pending=False, runs=[])
        return ChildSessionState(pending=sess.pending, runs=[r.view() for r in sess.runs])

    def phase(self, run: ChildRun, text: str) -> None:
        run.add_phase(text)
        self._run_registry.publish(run.session_id, "child_progress", {"runId": run.id, "text": text})

    def tool_calls(self, run: ChildRun, calls: Sequence[ToolCallItem]) -> None:
        run.add_tool_calls(calls)
        self._run_registry.publish_tool_calls(run.session_id, calls, run_id=run.id)

    def cancel_all(self, session_id: str) -> None:
        sess = self._sessions.get(session_id)
        if sess is None:
            return
        for r in sess.runs:
            if r.status == ChildRunStatus.RUNNING:
                r.mark_cancelled()

    def purge(self, session_id: str) -> None:
        self.cancel_all(session_id)
        self._sessions.pop(session_id, None)

    def cut(self) -> None:
        self._cut = True
        for sid in list(self._sessions):
            self.cancel_all(sid)

    def _running_of(self, user_id: int) -> int:
        return sum(
            1
            for sess in self._sessions.values()
            for r in sess.runs
            if r.user_id == user_id and r.status == ChildRunStatus.RUNNING
        )

    def _clip(self, text: str) -> str:
        if len(text) <= self._report_max_chars:
            return text
        return text[: self._report_max_chars] + "…"

    @staticmethod
    def _append_reports(state: ChatContextState, reports: Sequence[LlmMessage]) -> ChatContextState:
        if not reports:
            return state
        msgs = [*state.messages, *reports]
        tokens = (
            state.context_tokens + estimate_messages_tokens(reports)
            if state.context_tokens is not None
            else None
        )
        return ChatContextState(messages=msgs, context_tokens=tokens, prefix=state.prefix)

    @staticmethod
    def drain(inbox: deque[LlmMessage]) -> list[LlmMessage]:
        out: list[LlmMessage] = []
        while inbox:
            out.append(inbox.popleft())
        return out


# ==================== 4. ApprovalRegistry & ApprovalGate (HITL) ====================


DEEP_ANALYSIS_TOOL = "run_deep_analysis"


def approval_symbol(raw: str | None) -> str:
    """Normalize symbol for HITL approval key: `btc` / `BTCUSDT` / `BTCUSDC` -> `BTCUSDT`."""
    upper = (raw or "").strip().upper()
    if upper.endswith("USDT") or upper.endswith("USDC"):
        upper = upper[:-4]
    return "BTCUSDT" if not upper else f"{upper}USDT"


@dataclass(frozen=True)
class PendingApproval:
    request_id: str
    tool_name: str
    symbol: str
    reason: str
    seq: int


class ApprovalRegistry:
    """Session-scoped HITL approval registry keyed by `(session_id, tool_name, normalized_symbol)`."""

    APPROVAL_TTL_MS = 10 * 60_000

    def __init__(self, *, clock_ms: Callable[[], int] = now_ms) -> None:
        self._clock_ms = clock_ms
        self._pending: dict[str, PendingApproval] = {}
        self._approved_until: dict[tuple[str, str, str], int] = {}
        self._rejected: dict[str, PendingApproval] = {}
        self._seq = 0

    def current_seq(self) -> int:
        return self._seq

    def request_approval(self, session_id: str, tool_name: str, symbol: str, reason: str) -> PendingApproval:
        self._seq += 1
        req = PendingApproval(
            request_id=str(uuid.uuid4()),
            tool_name=tool_name,
            symbol=symbol,
            reason=reason,
            seq=self._seq,
        )
        self._pending[session_id] = req
        return req

    def peek_pending(self, session_id: str) -> PendingApproval | None:
        return self._pending.get(session_id)

    def approve(self, session_id: str, request_id: str) -> bool:
        req = self._take_pending(session_id, request_id)
        if req is None:
            return False
        self._rejected.pop(session_id, None)
        now = self._clock_ms()
        expired = [k for k, until in self._approved_until.items() if until < now]
        for k in expired:
            self._approved_until.pop(k, None)
        self._approved_until[(session_id, req.tool_name, req.symbol)] = now + self.APPROVAL_TTL_MS
        return True

    def reject(self, session_id: str, request_id: str) -> bool:
        req = self._take_pending(session_id, request_id)
        if req is None:
            return False
        self._rejected[session_id] = req
        return True

    def _take_pending(self, session_id: str, request_id: str) -> PendingApproval | None:
        req = self._pending.get(session_id)
        if req is None or req.request_id != request_id:
            return None
        self._pending.pop(session_id, None)
        return req

    def consume_approval(self, session_id: str, tool_name: str, symbol: str) -> bool:
        until = self._approved_until.pop((session_id, tool_name, symbol), None)
        return until is not None and until >= self._clock_ms()

    def discard_approvals(self, session_id: str) -> None:
        for k in [k for k in self._approved_until if k[0] == session_id]:
            self._approved_until.pop(k, None)

    def consume_rejected(self, session_id: str) -> PendingApproval | None:
        return self._rejected.pop(session_id, None)

    def purge_session(self, session_id: str) -> None:
        self._pending.pop(session_id, None)
        self._rejected.pop(session_id, None)
        self.discard_approvals(session_id)


class ApprovalGate:
    """ReAct tool gate protecting `run_deep_analysis` with paired ToolResponseMessage replies."""

    GUARDED_TOOLS: frozenset[str] = frozenset({DEEP_ANALYSIS_TOOL})

    def __init__(
        self,
        registry: ApprovalRegistry,
        lang: AgentLang = AgentLang.ZH,
        prompts: PromptCatalogProtocol | None = None,
    ) -> None:
        self._registry = registry
        self._lang = lang
        self._prompts = prompts or get_default_prompt_catalog()

    def intercept(self, session_id: str | None, reply: LlmMessage) -> LlmMessage | None:
        guarded = [c for c in reply.tool_calls if c.name in self.GUARDED_TOOLS]
        if not session_id or not guarded:
            return None
        label = self._prompts.get(self._lang, "chat.hitl.label")
        reason = self._prompts.get(self._lang, "chat.hitl.reason")

        if len(guarded) > 1:
            all_ids = {c.id for c in reply.tool_calls}
            msg = self._prompts.get(self._lang, "chat.hitl.oneAtATime", {"label": label})
            return self._paired_reply(reply, all_ids, msg)

        call = guarded[0]
        raw_args = call.parsed_args()
        raw_sym = raw_args.get("symbol") if isinstance(raw_args, dict) else None
        symbol = approval_symbol(str(raw_sym) if raw_sym is not None else None)

        rejected = self._registry.consume_rejected(session_id)
        if rejected is not None and rejected.tool_name == call.name and rejected.symbol == symbol:
            msg = self._prompts.get(self._lang, "chat.hitl.rejectedReply", {"label": label})
            return self._paired_reply(reply, {call.id}, msg)

        if self._registry.consume_approval(session_id, call.name, symbol):
            return None

        self._registry.discard_approvals(session_id)
        self._registry.request_approval(session_id, call.name, symbol, reason)
        body = dumps_json(
            {
                "status": "PENDING_APPROVAL",
                "message": self._prompts.get(
                    self._lang, "chat.hitl.pendingMessage", {"label": label, "reason": reason}
                ),
            }
        )
        return self._paired_reply(reply, {call.id}, body)

    def _paired_reply(self, reply: LlmMessage, target_ids: set[str], body: str) -> LlmMessage:
        not_exec = self._prompts.get(self._lang, "chat.hitl.notExecuted")
        responses = [
            ToolResultItem(id=c.id, name=c.name, content=body if c.id in target_ids else not_exec)
            for c in reply.tool_calls
        ]
        return LlmMessage.tool(responses)


# ==================== 5. DeepAnalysisService & NarrativeVerificationService ====================


@dataclass
class DeepAnalysisRecord:
    id: int = 0
    symbol: str = ""
    close_time: int = 0
    trigger_source: str = "WORKBENCH"
    narrative: str = ""
    scenarios_json: str = '{"bullPct":33,"rangePct":34,"bearPct":33}'
    no_direction: bool = False
    invalidation: str = ""
    bull_argument: str = ""
    bear_argument: str = ""
    judge_reasoning: str = ""
    news_context: str = ""
    created_at: datetime = field(default_factory=utc_now)


@dataclass
class NarrativeVerificationRecord:
    id: int = 0
    analysis_id: int = 0
    symbol: str = ""
    close_time: int = 0
    horizon: str = "H12"
    bull_pct: int | None = None
    range_pct: int | None = None
    bear_pct: int | None = None
    no_direction: bool | None = None
    range_cut_bps: int | None = None
    realized_return_bps: int | None = None
    actual_scenario: str | None = None
    predicted_scenario: str | None = None
    scenario_hit: bool | None = None
    brier: float | None = None
    status: str = "VERIFIED"
    verified_at: datetime = field(default_factory=utc_now)


class DeepAnalysisRepository(Protocol):
    async def insert_analysis(self, record: DeepAnalysisRecord) -> int: ...
    async def list_due_unverified(self, cutoff_close_time: int, limit: int = 200) -> list[DeepAnalysisRecord]: ...
    async def insert_verification_idempotent(self, row: NarrativeVerificationRecord) -> bool: ...


class InMemoryDeepAnalysisRepository:
    def __init__(self) -> None:
        self.analyses: dict[int, DeepAnalysisRecord] = {}
        self.verifications: dict[int, NarrativeVerificationRecord] = {}  # keyed by analysis_id
        self._a_seq = 0
        self._v_seq = 0

    async def insert_analysis(self, record: DeepAnalysisRecord) -> int:
        self._a_seq += 1
        record.id = self._a_seq
        self.analyses[record.id] = record
        return record.id

    async def list_due_unverified(self, cutoff_close_time: int, limit: int = 200) -> list[DeepAnalysisRecord]:
        due = [
            a
            for a in self.analyses.values()
            if a.close_time <= cutoff_close_time and a.id not in self.verifications
        ]
        due.sort(key=lambda a: a.close_time)
        return due[:limit]

    async def insert_verification_idempotent(self, row: NarrativeVerificationRecord) -> bool:
        if row.analysis_id in self.verifications:
            return False
        self._v_seq += 1
        row.id = self._v_seq
        self.verifications[row.analysis_id] = row
        return True


class PgDeepAnalysisRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def insert_analysis(self, record: DeepAnalysisRecord) -> int:
        new_id = await self._db.fetchval(
            """
            INSERT INTO quant_deep_analysis (
                symbol, close_time, trigger_source, narrative, scenarios_json,
                no_direction, invalidation, bull_argument, bear_argument, judge_reasoning, news_context
            ) VALUES ($1,$2,$3,$4,$5::jsonb,$6,$7,$8,$9,$10,$11) RETURNING id
            """,
            record.symbol,
            record.close_time,
            record.trigger_source,
            record.narrative,
            record.scenarios_json,
            record.no_direction,
            record.invalidation,
            record.bull_argument,
            record.bear_argument,
            record.judge_reasoning,
            record.news_context,
        )
        record.id = int(new_id)
        return record.id

    async def list_due_unverified(self, cutoff_close_time: int, limit: int = 200) -> list[DeepAnalysisRecord]:
        rows = await self._db.fetch(
            """
            SELECT a.* FROM quant_deep_analysis a
             WHERE a.close_time <= $1
               AND NOT EXISTS (
                   SELECT 1 FROM quant_narrative_verification v WHERE v.analysis_id = a.id
               )
             ORDER BY a.close_time ASC
             LIMIT $2
            """,
            cutoff_close_time,
            limit,
        )
        return [
            DeepAnalysisRecord(
                id=int(r["id"]),
                symbol=r["symbol"],
                close_time=int(r["close_time"]),
                trigger_source=r["trigger_source"] or "",
                narrative=r["narrative"] or "",
                scenarios_json=r["scenarios_json"]
                if isinstance(r["scenarios_json"], str)
                else dumps_json(r["scenarios_json"]),
                no_direction=bool(r["no_direction"]),
                invalidation=r["invalidation"] or "",
                bull_argument=r["bull_argument"] or "",
                bear_argument=r["bear_argument"] or "",
                judge_reasoning=r["judge_reasoning"] or "",
                news_context=r["news_context"] or "",
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def insert_verification_idempotent(self, row: NarrativeVerificationRecord) -> bool:
        status_str = await self._db.execute(
            """
            INSERT INTO quant_narrative_verification (
                analysis_id, symbol, close_time, horizon, bull_pct, range_pct, bear_pct,
                no_direction, range_cut_bps, realized_return_bps, actual_scenario,
                predicted_scenario, scenario_hit, brier, status
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
            ON CONFLICT (analysis_id) DO NOTHING
            """,
            row.analysis_id,
            row.symbol,
            row.close_time,
            row.horizon,
            row.bull_pct,
            row.range_pct,
            row.bear_pct,
            row.no_direction,
            row.range_cut_bps,
            row.realized_return_bps,
            row.actual_scenario,
            row.predicted_scenario,
            row.scenario_hit,
            row.brier,
            row.status,
        )
        try:
            return int(status_str.split()[-1]) > 0
        except Exception:
            return False


class DeepAnalysisService:
    """3-call Bull ∥ Bear -> Judge deep analysis pipeline writing `quant_deep_analysis`."""

    JUDGE_FORMAT_HINT = (
        'Return strict JSON: {"narrative": "...", "bullPct": 40, "rangePct": 30, "bearPct": 30, '
        '"noDirection": false, "invalidation": "...", "judgeReasoning": "..."}'
    )

    def __init__(
        self,
        repo: DeepAnalysisRepository,
        *,
        market_data: MarketDataProviderProtocol | None = None,
        prompts: PromptCatalogProtocol | None = None,
    ) -> None:
        self._repo = repo
        self._market = market_data
        self._prompts = prompts or get_default_prompt_catalog()

    @staticmethod
    def normalize_scenarios(bull_raw: int | None, range_raw: int | None, bear_raw: int | None) -> dict[str, int]:
        bull = max(0, int(bull_raw)) if bull_raw is not None else 33
        rng = max(0, int(range_raw)) if range_raw is not None else 34
        bear = max(0, int(bear_raw)) if bear_raw is not None else 33
        total = bull + rng + bear
        if total <= 0:
            return {"bullPct": 33, "rangePct": 34, "bearPct": 33}
        bull_pct = (bull * 100) // total
        bear_pct = (bear * 100) // total
        return {"bullPct": bull_pct, "rangePct": 100 - bull_pct - bear_pct, "bearPct": bear_pct}

    async def build_news_context(self, lang: AgentLang) -> str:
        if self._market is None:
            return self._prompts.get(lang, "chat.deepAnalysis.noNews")
        flashes = await self._market.get_news_flashes(lang)
        if not flashes:
            return self._prompts.get(lang, "chat.deepAnalysis.noNews")
        sep = "：" if lang == AgentLang.ZH else ": "
        lines: list[str] = []
        for f in flashes:
            title = str(f.get("title", "")).strip()
            plain = str(f.get("plain") or f.get("content") or "").strip()
            lines.append(f"· {title}{sep}{plain}" if plain else f"· {title}")
        return "\n".join(lines)

    async def build_data_context(self, symbol: str, news_context: str, lang: AgentLang) -> str:
        if self._market is None:
            return self._prompts.get(lang, "chat.deepAnalysis.dataUnavailable", {"news": news_context})
        asm = await self._market.get_market_assembly(symbol)
        if not asm or not asm.get("available", True):
            return self._prompts.get(lang, "chat.deepAnalysis.dataUnavailable", {"news": news_context})
        return self._prompts.get(
            lang,
            "chat.deepAnalysis.dataContext",
            {
                "symbol": symbol,
                "price": asm.get("price", "-"),
                "micro": dumps_json(asm.get("readings", {})),
                "iv": asm.get("iv") or self._prompts.get(lang, "chat.deepAnalysis.noIv"),
                "news": news_context,
            },
        )

    async def run(
        self,
        client: LlmClientProtocol,
        symbol: str,
        lang: AgentLang,
        *,
        close_time: int | None = None,
        trigger_source: str = "WORKBENCH",
        on_phase: Callable[[str], Any] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> DeepAnalysisRecord:
        norm_sym = approval_symbol(symbol)
        ts = now_ms() if close_time is None else close_time
        news_ctx = await self.build_news_context(lang)
        data_ctx = await self.build_data_context(norm_sym, news_ctx, lang)

        if on_phase is not None:
            on_phase(self._prompts.get(lang, "chat.deepAnalysis.progress.start", {"symbol": norm_sym}))

        async def _argue(bull: bool) -> str:
            side = "Bull" if bull else "Bear"
            stance_key = "chat.deepAnalysis.bullStance" if bull else "chat.deepAnalysis.bearStance"
            prompt = self._prompts.get(
                lang,
                "chat.deepAnalysis.arguePrompt",
                {"stance": self._prompts.get(lang, stance_key), "data": data_ctx},
            )
            try:
                resp = await client.call([LlmMessage.user(prompt)], no_cache=True, cancel_event=cancel_event)
                text = (resp.text or "").strip()
                return text if text else self._prompts.get(lang, "chat.deepAnalysis.argueFailed", {"side": side})
            except Exception as exc:
                logger.warning("[DeepAnalysis] %s debate failed symbol=%s: %s", side, norm_sym, exc)
                return self._prompts.get(lang, "chat.deepAnalysis.argueFailed", {"side": side})

        bull_arg, bear_arg = await asyncio.gather(_argue(True), _argue(False))

        if on_phase is not None:
            on_phase(self._prompts.get(lang, "chat.deepAnalysis.progress.judging"))

        judge_prompt = self._prompts.get(
            lang,
            "chat.deepAnalysis.judgePrompt",
            {"data": data_ctx, "bull": bull_arg, "bear": bear_arg, "format": self.JUDGE_FORMAT_HINT},
        )
        judge_resp = await client.call([LlmMessage.user(judge_prompt)], no_cache=True, cancel_event=cancel_event)
        raw_judge = (judge_resp.text or "").strip()
        if not raw_judge:
            raise RuntimeError(f"Judge empty response symbol={norm_sym}")

        parsed = json.loads(extract_json(raw_judge))
        scenarios = self.normalize_scenarios(
            parsed.get("bullPct"), parsed.get("rangePct"), parsed.get("bearPct")
        )
        record = DeepAnalysisRecord(
            symbol=norm_sym,
            close_time=ts,
            trigger_source=trigger_source,
            narrative=str(parsed.get("narrative", "")),
            scenarios_json=dumps_json(scenarios),
            no_direction=bool(parsed.get("noDirection", False)),
            invalidation=str(parsed.get("invalidation", "")),
            bull_argument=bull_arg,
            bear_argument=bear_arg,
            judge_reasoning=str(parsed.get("judgeReasoning", "")),
            news_context=news_ctx,
        )
        await self._repo.insert_analysis(record)
        return record


class NarrativeVerificationService:
    """H+12h verification using 90d lower-tercile `|H12 log return|` range cut and 3-class Brier score."""

    STATUS_VERIFIED = "VERIFIED"
    STATUS_SKIPPED = "SKIPPED"
    HORIZON_MS = 12 * 3_600_000
    BAR_MS = 5 * 60_000
    HORIZON_BARS = 12 * 12  # 144 5m bars
    KLINE_GIVE_UP_MS = 24 * 3_600_000
    RANGE_CUT_HISTORY_MS = 90 * 24 * 3_600_000
    RANGE_CUT_MIN_BARS = 30 * 24 * 12  # 8640 5m bars

    def __init__(
        self,
        repo: DeepAnalysisRepository,
        market_data: MarketDataProviderProtocol,
        *,
        range_cut_min_bars: int = RANGE_CUT_MIN_BARS,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        self._repo = repo
        self._market = market_data
        self._range_cut_min_bars = range_cut_min_bars
        self._clock_ms = clock_ms

    async def verify_due(self, limit: int = 200) -> int:
        now = self._clock_ms()
        due = await self._repo.list_due_unverified(now - self.HORIZON_MS, limit=limit)
        written = 0
        for analysis in due:
            row = await self.verify_one(analysis, now)
            if row is not None and await self._repo.insert_verification_idempotent(row):
                written += 1
        return written

    async def verify_one(
        self, analysis: DeepAnalysisRecord, now: int
    ) -> NarrativeVerificationRecord | None:
        scenarios = self._parse_scenarios(analysis.scenarios_json)
        low_cut = await self.resolve_range_cut(analysis.symbol, analysis.close_time)
        if scenarios is None or low_cut is None:
            return self._skip_row(analysis, scenarios)

        start_bar = await self._bar_at_or_before(analysis.symbol, analysis.close_time)
        end_bar = (
            await self._bar_at(analysis.symbol, start_bar.close_time + self.HORIZON_MS)
            if start_bar is not None
            else None
        )
        if start_bar is None or end_bar is None:
            if now - (analysis.close_time + self.HORIZON_MS) > self.KLINE_GIVE_UP_MS:
                return self._skip_row(analysis, scenarios)
            return None

        realized = math.log(float(end_bar.close) / float(start_bar.close))
        is_range = abs(realized) < low_cut
        actual = "RANGE" if is_range else ("BULL" if realized > 0 else "BEAR")

        bull, rng, bear = scenarios
        total = float(bull + rng + bear)
        p_bull = bull / total
        p_range = rng / total
        p_bear = bear / total

        if rng >= bull and rng >= bear:
            predicted = "RANGE"
        elif bull > bear:
            predicted = "BULL"
        elif bear > bull:
            predicted = "BEAR"
        else:
            predicted = "RANGE"

        brier = (
            (p_bull - (1.0 if actual == "BULL" else 0.0)) ** 2
            + (p_range - (1.0 if actual == "RANGE" else 0.0)) ** 2
            + (p_bear - (1.0 if actual == "BEAR" else 0.0)) ** 2
        )

        row = self._base_row(analysis, scenarios)
        row.range_cut_bps = round(low_cut * 10_000)
        row.realized_return_bps = round(realized * 10_000)
        row.actual_scenario = actual
        row.predicted_scenario = predicted
        row.scenario_hit = predicted == actual
        row.brier = brier
        row.status = self.STATUS_VERIFIED
        return row

    async def resolve_range_cut(self, symbol: str, close_time: int) -> float | None:
        bars = await self._market.load_klines(
            symbol, "5m", close_time - self.RANGE_CUT_HISTORY_MS, close_time
        )
        if len(bars) < self._range_cut_min_bars:
            return None
        abs_returns = self.absolute_horizon_returns(bars, self.HORIZON_BARS)
        if not abs_returns:
            return None
        low_cut = self.lower_tercile(abs_returns)
        return low_cut if low_cut > 0 else None

    @staticmethod
    def absolute_horizon_returns(bars: Sequence[Any], horizon_bars: int) -> list[float]:
        out: list[float] = []
        for i in range(horizon_bars, len(bars)):
            prev = float(bars[i - horizon_bars].close)
            curr = float(bars[i].close)
            if prev > 0 and curr > 0:
                out.append(abs(math.log(curr / prev)))
        return out

    @staticmethod
    def lower_tercile(values: Sequence[float]) -> float:
        ordered = sorted(values)
        n = len(ordered)
        if n == 0:
            return 0.0
        pos = (n - 1) / 3.0
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return ordered[lo]
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

    async def _bar_at_or_before(self, symbol: str, t: int) -> Any | None:
        bars = await self._market.load_klines(symbol, "5m", t - 4 * self.BAR_MS, t + self.BAR_MS)
        best = None
        for b in bars:
            if b.close_time <= t and (best is None or b.close_time > best.close_time):
                best = b
        return best

    async def _bar_at(self, symbol: str, close_time: int) -> Any | None:
        bars = await self._market.load_klines(
            symbol, "5m", close_time - 2 * self.BAR_MS, close_time + self.BAR_MS
        )
        for b in bars:
            if b.close_time == close_time:
                return b
        return None

    @staticmethod
    def _parse_scenarios(raw: str | None) -> tuple[int, int, int] | None:
        if not raw or not raw.strip():
            return None
        try:
            obj = json.loads(raw)
            b = max(0, int(obj.get("bullPct", 0)))
            r = max(0, int(obj.get("rangePct", 0)))
            s = max(0, int(obj.get("bearPct", 0)))
            return (b, r, s) if (b + r + s) > 0 else None
        except Exception:
            return None

    @classmethod
    def _base_row(
        cls, analysis: DeepAnalysisRecord, scenarios: tuple[int, int, int] | None
    ) -> NarrativeVerificationRecord:
        return NarrativeVerificationRecord(
            analysis_id=analysis.id,
            symbol=analysis.symbol,
            close_time=analysis.close_time,
            horizon="H12",
            bull_pct=scenarios[0] if scenarios else None,
            range_pct=scenarios[1] if scenarios else None,
            bear_pct=scenarios[2] if scenarios else None,
            no_direction=analysis.no_direction,
        )

    @classmethod
    def _skip_row(
        cls, analysis: DeepAnalysisRecord, scenarios: tuple[int, int, int] | None
    ) -> NarrativeVerificationRecord:
        row = cls._base_row(analysis, scenarios)
        row.status = cls.STATUS_SKIPPED
        return row


# ==================== 6. DelegateRunner (`researcher` / `analyst`, depth=1) ====================


class DelegateRunner:
    """Runs background `researcher` or `analyst` child agent on `CHAT_LIGHT` (depth=1, max 6 calls)."""

    MAX_CALLS = 6
    VALID_WORKERS: frozenset[str] = frozenset({"researcher", "analyst"})

    def __init__(
        self,
        llm_factory: LlmClientFactory,
        child_runs: ChildRunRegistry,
        *,
        react_loop: ReactLoopRunner | None = None,
        tool_builder: ToolBuilderProtocol | None = None,
        prompts: PromptCatalogProtocol | None = None,
    ) -> None:
        self._llm_factory = llm_factory
        self._child_runs = child_runs
        self._react_loop = react_loop or SimpleReactLoopRunner()
        self._tool_builder = tool_builder
        self._prompts = prompts or get_default_prompt_catalog()

    async def spawn_delegate(
        self,
        *,
        session_id: str,
        user_id: int,
        worker: str,
        brief: str,
        label: str | None,
        lang: AgentLang,
    ) -> ChildSpawnResult:
        norm = worker.strip().lower()
        if norm not in self.VALID_WORKERS:
            return ChildSpawnResult(None, f"Unsupported worker: {worker}")
        endpoint = await self._llm_factory.resolve_endpoint(user_id, purpose="CHAT_LIGHT")
        if endpoint is None:
            endpoint = await self._llm_factory.resolve_endpoint(user_id)
        if endpoint is None:
            return ChildSpawnResult(None, "No BYOK endpoint configured")

        sys_key = "chat.worker.researcher" if norm == "researcher" else "chat.worker.analyst"
        system_prompt = self._prompts.get(lang, sys_key)
        tools = (
            self._tool_builder.build_delegate_tools(norm, {"user_id": user_id, "lang": lang})
            if self._tool_builder is not None
            else []
        )
        # Depth=1 guard: strip delegate / run_deep_analysis / action tools if ever present
        forbidden = {"delegate", "run_deep_analysis", "wake_trader", "review_trader_now", "leave_note_to_trader"}
        safe_tools = [t for t in tools if t.name not in forbidden]
        use_search = norm == "researcher" and endpoint.supports_search

        async def _body(run: ChildRun) -> str:
            client = await self._llm_factory.build_client(
                user_id,
                endpoint=endpoint,
                system_prompt=system_prompt,
                tools=safe_tools,
                web_search=use_search,
            )
            opts = ReactLoopOptions(
                max_calls=self.MAX_CALLS,
                streaming=False,
                cancel_event=run.cancel,
                on_tool_calls=lambda calls: self._child_runs.tool_calls(run, calls),
            )
            res = await self._react_loop.run(client, [LlmMessage.user(brief)], opts)
            return res.final_text

        return await self._child_runs.spawn(
            session_id=session_id,
            user_id=user_id,
            kind=ChildRunKind.DELEGATE,
            label=label or norm,
            brief=brief,
            lang=lang,
            body=_body,
        )


# ==================== 7. TraderPickerGate (`trader_pick`, 30s wait) ====================


@dataclass(frozen=True)
class TraderPickCandidate:
    id: int
    name: str
    status: str
    pnl_pct: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "pnlPct": float(self.pnl_pct),
        }


@dataclass
class _PendingPick:
    request_id: str
    future: asyncio.Future[AiTraderRecord | None]


class TraderPickerGate:
    """Blocks ambiguous trader queries up to 30s waiting for user selection via `POST /pick-trader`."""

    WAIT_SECONDS = 30

    def __init__(
        self,
        run_registry: WorkbenchRunRegistry,
        *,
        wait_seconds: float = WAIT_SECONDS,
    ) -> None:
        self._run_registry = run_registry
        self._wait_seconds = wait_seconds
        self._current: dict[str, int] = {}
        self._pending: dict[str, _PendingPick] = {}

    def current(self, session_id: str) -> int | None:
        return self._current.get(session_id)

    def remember(self, session_id: str, trader_id: int) -> None:
        self._current[session_id] = trader_id

    async def pick(
        self, session_id: str, candidates: Sequence[TraderPickCandidate]
    ) -> AiTraderRecord | None:
        existing = self._pending.get(session_id)
        if existing is None:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[AiTraderRecord | None] = loop.create_future()
            card = _PendingPick(request_id=str(uuid.uuid4()), future=fut)
            self._pending[session_id] = card

            def _cancel_cb() -> None:
                if not fut.done():
                    fut.set_result(None)

            self._run_registry.on_cancel(session_id, _cancel_cb)
            sent = self._run_registry.publish_trader_pick(
                session_id,
                card.request_id,
                int(self._wait_seconds),
                [c.to_dict() for c in candidates],
            )
            if not sent and not fut.done():
                fut.set_result(None)
            existing = card

        try:
            chosen = await asyncio.wait_for(asyncio.shield(existing.future), timeout=self._wait_seconds)
        except TimeoutError:
            if not existing.future.done():
                existing.future.set_result(None)
            chosen = None
        finally:
            if self._pending.get(session_id) is existing:
                self._pending.pop(session_id, None)

        if chosen is not None:
            self._current[session_id] = chosen.id
        else:
            self._run_registry.request_cancel(session_id)
        return chosen

    def complete(self, session_id: str, request_id: str, trader: AiTraderRecord) -> bool:
        card = self._pending.get(session_id)
        if card is None or card.request_id != request_id or card.future.done():
            return False
        card.future.set_result(trader)
        return True

    def purge_session(self, session_id: str) -> None:
        self._current.pop(session_id, None)
        card = self._pending.pop(session_id, None)
        if card is not None and not card.future.done():
            card.future.set_result(None)
