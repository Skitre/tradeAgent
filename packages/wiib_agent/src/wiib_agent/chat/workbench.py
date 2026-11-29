"""Device 4: Interactive Chat Workbench Engine (`ChatTurnRunner`, `ChatTurnStreamer`, `WorkbenchService`).

Supports:
- Streaming ReAct loop (max 8 model calls, 600s timeout) on user's `CHAT_MAIN` BYOK endpoint.
- Pre-turn auto-compaction (`>= 0.9 * context_window`), context prefix fingerprint opaque stripping.
- `ApprovalGate` HITL for `run_deep_analysis`, `ChildRunRegistry` inbox draining, `intent="BEHAVIOR"`.
- Emits all 15 SSE event types (`session`, `token`, `progress`, `tool_calls`, `child_start`,
  `child_progress`, `child_done`, `hitl_request`, `form_request`, `trader_pick`,
  `behavior_report`, `search`, `context`, `done`, `error`) with 20s heartbeat.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from wiib_agent.chat.child_runs import (
    ApprovalGate,
    ApprovalRegistry,
    ChildRunRegistry,
    TraderPickerGate,
    WorkbenchPrefService,
    WorkbenchRunRegistry,
)
from wiib_agent.chat.concurrency import (
    ChatConcurrencyGate,
    ChatContextState,
    ChatContextStoreProtocol,
    ChatHistoryServiceProtocol,
    ChatOwner,
    ChatTurnRewinder,
    ContextCompactor,
    ContextUsageView,
    InMemoryChatContextStore,
    InMemoryChatHistoryService,
    RewindRollback,
    TurnMetaView,
)
from wiib_agent.devices.protocols import (
    DefaultUserLangResolver,
    EndpointConfig,
    LlmClientFactory,
    LlmClientProtocol,
    LlmMessage,
    PromptCatalogProtocol,
    ReactLoopOptions,
    ReactLoopRunner,
    SearchEventData,
    SearchSource,
    SimpleReactLoopRunner,
    SseChannel,
    ToolBuilderProtocol,
    ToolDef,
    UsageSnapshot,
    UserLangResolverProtocol,
    estimate_messages_tokens,
    format_sgt,
    get_default_prompt_catalog,
    now_ms,
)
from wiib_common.enums import AgentLang, ErrorCode
from wiib_common.exceptions import BizException

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 10_000
MAIN_MAX_CALLS = 8
TURN_TIMEOUT_SECONDS = 600.0
HEARTBEAT_SECONDS = 20.0

STEP_EVENT_NAMES: frozenset[str] = frozenset(
    {"progress", "tool_calls", "child_start", "child_progress", "child_done"}
)


class ChatIntent(StrEnum):
    BEHAVIOR = "BEHAVIOR"


@dataclass
class TurnExecutionResult:
    answer: str
    cancelled: bool
    pending: bool
    usage: UsageSnapshot
    context: ContextUsageView | None


class ChatTurnRunner:
    """Executes one streaming Chat Workbench turn (compaction, ReAct loop, inbox drain, settle)."""

    MAX_CALLS = MAIN_MAX_CALLS

    def __init__(
        self,
        context_store: ChatContextStoreProtocol,
        child_runs: ChildRunRegistry,
        run_registry: WorkbenchRunRegistry,
        approval_registry: ApprovalRegistry,
        compactor: ContextCompactor,
        *,
        react_loop: ReactLoopRunner | None = None,
        prompts: PromptCatalogProtocol | None = None,
    ) -> None:
        self._context_store = context_store
        self._child_runs = child_runs
        self._run_registry = run_registry
        self._approval_registry = approval_registry
        self._compactor = compactor
        self._react_loop = react_loop or SimpleReactLoopRunner()
        self._prompts = prompts or get_default_prompt_catalog()

    @staticmethod
    def cancelled_answer(prompts: PromptCatalogProtocol, lang: AgentLang, partial: str) -> str:
        suffix = prompts.get(lang, "chat.cancelledNote")
        if not partial.strip():
            return prompts.get(lang, "chat.cancelledEmpty")
        return f"{partial}\n\n{suffix}"

    async def restore(self, session_id: str, user_id: int, before: ChatContextState) -> None:
        await self._context_store.save(session_id, user_id, before)

    async def run(
        self,
        *,
        client: LlmClientProtocol,
        lang: AgentLang,
        user_id: int,
        session_id: str,
        enriched_message: str,
        intent: ChatIntent | None,
        on_token: Callable[[str], Any],
        on_search: Callable[[SearchEventData], Any],
        on_context: Callable[[ContextUsageView], Any],
        cancel_event: asyncio.Event,
    ) -> TurnExecutionResult:
        inbox: deque[LlmMessage] = deque()
        await self._child_runs.attach_turn(session_id, inbox)
        try:
            state = await self._context_store.load(session_id)
        except Exception:
            await self._child_runs.detach_turn(session_id, user_id)
            raise

        history = list(state.messages)
        prefix = state.prefix
        if client.fingerprint != prefix:
            history = [m.without_opaque() if m.role == "assistant" else m for m in history]
            prefix = client.fingerprint

        if history and self._compactor.should_compact(client.context_window, state.context_tokens, history):
            self._run_registry.publish_progress(session_id, self._prompts.get(lang, "chat.compact.progress"))
            compacted = await self._compactor.compact(client, lang, history, cancel_event)
            if compacted is not None:
                history = compacted

        turn_text = enriched_message
        if intent == ChatIntent.BEHAVIOR:
            pin = self._prompts.get(lang, "chat.intent.behavior")
            turn_text = f"{turn_text}\n\n{pin}"
        history.append(LlmMessage.user(turn_text))

        gate = ApprovalGate(self._approval_registry, lang=lang, prompts=self._prompts)
        latest_ctx: ContextUsageView | None = None
        live_history: list[LlmMessage] = list(history)

        def _on_message(msg: LlmMessage) -> None:
            live_history.append(msg)

        def _on_model_end(_call_no: int, msg: LlmMessage) -> None:
            nonlocal latest_ctx
            snapshot = live_history if (live_history and live_history[-1] is msg) else [*live_history, msg]
            est = estimate_messages_tokens(snapshot)
            latest_ctx = ContextUsageView(tokens=est, window=client.context_window, estimated=True)
            on_context(latest_ctx)

        opts = ReactLoopOptions(
            max_calls=self.MAX_CALLS,
            streaming=True,
            cancel_event=cancel_event,
            inbox=lambda: ChildRunRegistry.drain(inbox),
            tool_gate=lambda reply: gate.intercept(session_id, reply),
            on_token=on_token,
            on_tool_calls=lambda calls: self._run_registry.publish_tool_calls(session_id, calls),
            on_model_end=_on_model_end,
            on_message=_on_message,
            on_search=on_search,
            not_executed_text=self._prompts.get(lang, "llm.callLimit.notExecuted"),
            last_call_notice=self._prompts.get(lang, "llm.callLimit.lastCall"),
        )

        result = await self._react_loop.run(client, history, opts)

        if result.usage.last_prompt_tokens is not None:
            latest_ctx = ContextUsageView(
                tokens=result.usage.last_prompt_tokens + (result.usage.completion_tokens or 0),
                window=client.context_window,
                estimated=False,
            )
            on_context(latest_ctx)
        elif latest_ctx is None:
            latest_ctx = ContextUsageView(
                tokens=estimate_messages_tokens(result.messages),
                window=client.context_window,
                estimated=True,
            )
            on_context(latest_ctx)

        saved_messages = list(result.messages)
        if result.cancelled and saved_messages and saved_messages[-1].role == "assistant" and saved_messages[-1].has_tool_calls():
            # Strip trailing tool call without response so history stays valid
            saved_messages.pop()

        new_state = ChatContextState(
            messages=saved_messages,
            context_tokens=None if result.cancelled else latest_ctx.tokens,
            prefix=prefix,
        )
        pending = await self._child_runs.settle(session_id, user_id, new_state)
        return TurnExecutionResult(
            answer=result.final_text,
            cancelled=result.cancelled,
            pending=pending,
            usage=result.usage,
            context=None if result.cancelled else latest_ctx,
        )


class ChatTurnStreamer:
    """Streams all 15 SSE event types for a Chat Workbench turn and persists display messages."""

    HEARTBEAT_SECONDS = HEARTBEAT_SECONDS
    TIMEOUT_SECONDS = TURN_TIMEOUT_SECONDS

    def __init__(
        self,
        turn_runner: ChatTurnRunner,
        history_service: ChatHistoryServiceProtocol,
        run_registry: WorkbenchRunRegistry,
        approval_registry: ApprovalRegistry,
        prompts: PromptCatalogProtocol | None = None,
    ) -> None:
        self._turn_runner = turn_runner
        self._history = history_service
        self._run_registry = run_registry
        self._approval_registry = approval_registry
        self._prompts = prompts or get_default_prompt_catalog()

    async def stream_turn(
        self,
        *,
        channel: SseChannel,
        user_id: int,
        session_id: str,
        message: str | None,
        client: LlmClientProtocol,
        lang: AgentLang,
        rollback: RewindRollback | None = None,
        intent: ChatIntent | None = None,
        wake: bool = False,
    ) -> None:
        started_at = now_ms()
        approval_seq_at_start = self._approval_registry.current_seq()
        cancel = asyncio.Event()
        answer_parts: list[str] = []
        prefix = ""
        sources: dict[str, SearchSource] = {}
        steps: list[dict[str, Any]] = []

        def _publish(event: str, data: dict[str, Any]) -> bool:
            if event in STEP_EVENT_NAMES:
                steps.append({**data, "type": event})
            if channel.is_closed:
                return False
            return channel.send(event, data)

        self._run_registry.start(session_id, _publish, cancel)
        try:
            channel.send("session", {"sessionId": session_id})
            if rollback is None and not wake and message is not None:
                await self._history.append(session_id, user_id, "user", message)

            if wake:
                enriched = self._prompts.get(lang, "chat.wake.instruction")
                prefix = self._prompts.get(lang, "chat.wake.header") + "\n\n"
            else:
                time_mark = self._prompts.get(lang, "chat.turn.timeMark", {"time": format_sgt(now_ms())})
                q_prefix = self._prompts.get(lang, "chat.turn.questionPrefix")
                enriched = f"{time_mark}\n{q_prefix}{message or ''}"

            def _on_token(chunk: str) -> None:
                if not answer_parts and prefix and not channel.is_closed:
                    channel.send("token", {"text": prefix, "agent": "supervisor", "role": "answer"})
                answer_parts.append(chunk)
                if not channel.is_closed:
                    channel.send("token", {"text": chunk, "agent": "supervisor", "role": "answer"})

            def _on_search(ev: SearchEventData) -> None:
                for src in ev.sources:
                    if src.url and src.url not in sources:
                        sources[src.url] = src
                ev_dict = ev.to_dict()
                if ev.phase != "cited":
                    steps.append({**ev_dict, "type": "search"})
                if not channel.is_closed:
                    channel.send("search", ev_dict)

            def _on_context(ctx: ContextUsageView) -> None:
                if not channel.is_closed:
                    channel.send("context", ctx.to_camel_dict())

            result = await self._turn_runner.run(
                client=client,
                lang=lang,
                user_id=user_id,
                session_id=session_id,
                enriched_message=enriched,
                intent=intent,
                on_token=_on_token,
                on_search=_on_search,
                on_context=_on_context,
                cancel_event=cancel,
            )

            raw_answer = "".join(answer_parts) if answer_parts else result.answer
            full_answer = f"{prefix}{raw_answer}" if raw_answer else ""
            source_list = list(sources.values())
            latency_ms = now_ms() - started_at

            if result.cancelled:
                stopped = ChatTurnRunner.cancelled_answer(self._prompts, lang, full_answer)
                meta = TurnMetaView.from_usage(client.model_label, result.usage, latency_ms, None)
                saved = await self._history.append(
                    session_id,
                    user_id,
                    "assistant",
                    stopped,
                    meta=meta,
                    sources=source_list,
                    steps=steps if steps else None,
                )
                kept_old = rollback is not None and not raw_answer
                if kept_old and rollback is not None:
                    await self._turn_runner.restore(session_id, user_id, rollback.before)
                elif rollback is not None and saved is not None:
                    await self._history.delete_message(rollback.answer_id)
                if not channel.is_closed:
                    channel.send(
                        "done",
                        {
                            "sessionId": session_id,
                            "answer": stopped,
                            "cancelled": True,
                            "pending": result.pending and not kept_old,
                            "meta": meta.to_camel_dict(exclude_none=True),
                            "sources": [s.to_dict() for s in source_list],
                        },
                    )
                    channel.complete()
            else:
                pending_hitl = self._approval_registry.peek_pending(session_id)
                if pending_hitl is not None and pending_hitl.seq > approval_seq_at_start and not channel.is_closed:
                    channel.send(
                        "hitl_request",
                        {
                            "sessionId": session_id,
                            "symbol": pending_hitl.symbol,
                            "reason": pending_hitl.reason,
                            "requestId": pending_hitl.request_id,
                            "resumeMessage": self._prompts.get(lang, "chat.hitl.resumeMessage"),
                        },
                    )
                meta = TurnMetaView.from_usage(client.model_label, result.usage, latency_ms, result.context)
                saved = await self._history.append(
                    session_id,
                    user_id,
                    "assistant",
                    full_answer,
                    meta=meta,
                    sources=source_list,
                    steps=steps if steps else None,
                )
                kept_old = rollback is not None and not raw_answer
                if kept_old and rollback is not None:
                    await self._turn_runner.restore(session_id, user_id, rollback.before)
                elif rollback is not None and saved is not None:
                    await self._history.delete_message(rollback.answer_id)
                if not channel.is_closed:
                    channel.send(
                        "done",
                        {
                            "sessionId": session_id,
                            "answer": full_answer,
                            "pending": result.pending and not kept_old,
                            "meta": meta.to_camel_dict(exclude_none=True),
                            "sources": [s.to_dict() for s in source_list],
                        },
                    )
                    channel.complete()
        except Exception as exc:
            logger.error("[ChatTurnStreamer] failed sessionId=%s: %s", session_id, exc)
            if rollback is not None:
                await self._turn_runner.restore(session_id, user_id, rollback.before)
            if not channel.is_closed:
                channel.send("error", {"message": str(exc) or self._prompts.get(lang, "llm.error.fallback")})
                channel.complete()
        finally:
            self._run_registry.finish(session_id)


class WorkbenchService:
    """Facade wiring all Chat Workbench services, admission checks, and SSE launching."""

    def __init__(
        self,
        llm_factory: LlmClientFactory,
        *,
        concurrency_gate: ChatConcurrencyGate | None = None,
        context_store: ChatContextStoreProtocol | None = None,
        history_service: ChatHistoryServiceProtocol | None = None,
        pref_service: WorkbenchPrefService | None = None,
        run_registry: WorkbenchRunRegistry | None = None,
        child_runs: ChildRunRegistry | None = None,
        approval_registry: ApprovalRegistry | None = None,
        trader_picker: TraderPickerGate | None = None,
        react_loop: ReactLoopRunner | None = None,
        tool_builder: ToolBuilderProtocol | None = None,
        prompts: PromptCatalogProtocol | None = None,
        lang_resolver: UserLangResolverProtocol | None = None,
    ) -> None:
        self.llm_factory = llm_factory
        self.prompts = prompts or get_default_prompt_catalog()
        self.lang_resolver = lang_resolver or DefaultUserLangResolver()
        self.concurrency_gate = concurrency_gate or ChatConcurrencyGate()
        self.context_store = context_store or InMemoryChatContextStore()
        self.history_service = history_service or InMemoryChatHistoryService(self.prompts)
        self.pref_service = pref_service or WorkbenchPrefService()
        self.run_registry = run_registry or WorkbenchRunRegistry()
        self.child_runs = child_runs or ChildRunRegistry(
            self.context_store, self.run_registry, self.pref_service, self.prompts
        )
        self.approval_registry = approval_registry or ApprovalRegistry()
        self.trader_picker = trader_picker or TraderPickerGate(self.run_registry)
        self.compactor = ContextCompactor(self.prompts)
        self.rewinder = ChatTurnRewinder(self.history_service, self.context_store, self.prompts)
        self.turn_runner = ChatTurnRunner(
            self.context_store,
            self.child_runs,
            self.run_registry,
            self.approval_registry,
            self.compactor,
            react_loop=react_loop or SimpleReactLoopRunner(),
            prompts=self.prompts,
        )
        self.streamer = ChatTurnStreamer(
            self.turn_runner,
            self.history_service,
            self.run_registry,
            self.approval_registry,
            self.prompts,
        )
        self._tool_builder = tool_builder

    @staticmethod
    def owns_session(user_id: int, session_id: str | None) -> bool:
        return bool(session_id and session_id.startswith(f"wb-{user_id}-"))

    async def _build_main_client(
        self, user_id: int, session_id: str, lang: AgentLang
    ) -> LlmClientProtocol:
        endpoint: EndpointConfig | None = await self.llm_factory.resolve_endpoint(user_id, purpose="CHAT_MAIN")
        if endpoint is None:
            endpoint = await self.llm_factory.resolve_endpoint(user_id)
        if endpoint is None:
            raise BizException(ErrorCode.LLM_CONFIG_MISSING)
        try:
            tools: list[ToolDef] = (
                self._tool_builder.build_workbench_tools(
                    {
                        "user_id": user_id,
                        "session_id": session_id,
                        "lang": lang,
                        "run_registry": self.run_registry,
                        "child_runs": self.child_runs,
                        "trader_picker": self.trader_picker,
                    }
                )
                if self._tool_builder is not None
                else []
            )
            if endpoint.supports_search:
                news_rule = self.prompts.get(
                    lang,
                    "chat.newsRule.search",
                    {"supplementTag": "[Web]", "mergedTag": "[BlockBeats+Web]"},
                )
            else:
                news_rule = self.prompts.get(lang, "chat.newsRule.noSearch")
            system_prompt = self.prompts.get(lang, "chat.main", {"newsRule": news_rule})
            return await self.llm_factory.build_client(
                user_id,
                endpoint=endpoint,
                system_prompt=system_prompt,
                tools=tools,
                web_search=endpoint.supports_search,
            )
        except BizException:
            raise
        except Exception as exc:
            logger.warning("[Workbench] build client failed userId=%s: %s", user_id, exc)
            raise BizException(ErrorCode.LLM_CONFIG_INVALID) from exc

    async def start_chat(
        self,
        user_id: int,
        session_id: str | None,
        message: str | None,
        intent: ChatIntent | None = None,
    ) -> SseChannel:
        if message is None or not message.strip():
            raise BizException(ErrorCode.CHAT_MESSAGE_TOO_LONG, "Message must not be empty")
        if len(message) > MAX_MESSAGE_CHARS:
            raise BizException(ErrorCode.CHAT_MESSAGE_TOO_LONG)

        resolved_sid = session_id if self.owns_session(user_id, session_id) else f"wb-{user_id}-{uuid.uuid4()}"
        lang = await self.lang_resolver.of(user_id)
        client = await self._build_main_client(user_id, resolved_sid, lang)
        await self.concurrency_gate.acquire_or_throw(user_id, ChatOwner.WORKBENCH)
        return self._launch_stream(user_id, resolved_sid, message, client, lang, rollback=None, intent=intent, wake=False)

    async def start_wake(self, user_id: int, session_id: str | None) -> SseChannel:
        if not self.owns_session(user_id, session_id) or not self.child_runs.state(session_id or "").pending:
            raise BizException(ErrorCode.CHAT_NOTHING_PENDING)
        assert session_id is not None
        lang = await self.lang_resolver.of(user_id)
        client = await self._build_main_client(user_id, session_id, lang)
        await self.concurrency_gate.acquire_or_throw(user_id, ChatOwner.WORKBENCH)
        return self._launch_stream(user_id, session_id, None, client, lang, rollback=None, intent=None, wake=True)

    async def start_regenerate(self, user_id: int, session_id: str | None) -> SseChannel:
        if not self.owns_session(user_id, session_id):
            raise BizException(ErrorCode.CHAT_REGENERATE_UNAVAILABLE)
        assert session_id is not None
        lang = await self.lang_resolver.of(user_id)
        client = await self._build_main_client(user_id, session_id, lang)
        await self.concurrency_gate.acquire_or_throw(user_id, ChatOwner.WORKBENCH)
        try:
            rollback = await self.rewinder.rewind(session_id, user_id)
            if rollback is None:
                raise BizException(ErrorCode.CHAT_REGENERATE_UNAVAILABLE)
        except Exception:
            await self.concurrency_gate.release(user_id)
            raise
        self.child_runs.cancel_all(session_id)
        return self._launch_stream(
            user_id, session_id, rollback.question, client, lang, rollback=rollback, intent=None, wake=False
        )

    def _launch_stream(
        self,
        user_id: int,
        session_id: str,
        message: str | None,
        client: LlmClientProtocol,
        lang: AgentLang,
        *,
        rollback: RewindRollback | None,
        intent: ChatIntent | None,
        wake: bool,
    ) -> SseChannel:
        channel = SseChannel(
            heartbeat_seconds=HEARTBEAT_SECONDS,
            timeout_seconds=TURN_TIMEOUT_SECONDS,
        )

        async def _run() -> None:
            try:
                await self.streamer.stream_turn(
                    channel=channel,
                    user_id=user_id,
                    session_id=session_id,
                    message=message,
                    client=client,
                    lang=lang,
                    rollback=rollback,
                    intent=intent,
                    wake=wake,
                )
            finally:
                await self.concurrency_gate.release(user_id)

        asyncio.create_task(_run())
        return channel

    async def purge_session(self, session_id: str) -> None:
        self.child_runs.purge(session_id)
        await self.history_service.delete_session(session_id)
        await self.context_store.purge(session_id)
        self.approval_registry.purge_session(session_id)
        self.trader_picker.purge_session(session_id)
