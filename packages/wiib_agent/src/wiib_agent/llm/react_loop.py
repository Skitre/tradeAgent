"""Hand-written async ReactLoop execution engine with serial/parallel batching, limiter, stages, and inbox."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from wiib_agent.llm.client import LlmClient
from wiib_agent.llm.types import (
    CURRENT_TOOL_CALL_ID,
    Message,
    Role,
    ToolCall,
    ToolContext,
    ToolDef,
    ToolResult,
    UsageSnapshot,
    UsageTracker,
)

logger = logging.getLogger(__name__)

DEFAULT_NOT_EXECUTED = "Not executed: the model-call limit for this run was reached and the tool was skipped."
DEFAULT_LAST_CALL = (
    "(System notice: this round's tool-call budget is used up - "
    "give your final answer in the next reply and call no more tools.)"
)


class ModelCallLimiter:
    """Run-scoped model-call circuit breaker matching upstream ModelCallLimiter."""

    def __init__(
        self,
        run_limit: int,
        not_executed: str = DEFAULT_NOT_EXECUTED,
        last_call: str = DEFAULT_LAST_CALL,
    ) -> None:
        self.run_limit = max(1, run_limit)
        self.not_executed = not_executed
        self.last_call = last_call

    def placeholders(self, reply: Message) -> Message:
        logger.warning("[CallLimit] Model call limit %d reached; synthesizing placeholder receipts", self.run_limit)
        results = [
            ToolResult(tool_call_id=tc.id, name=tc.name, content=self.not_executed)
            for tc in reply.tool_calls
        ]
        return Message.tool(results)

    def with_last_call_notice(self, tool_msg: Message) -> Message:
        results = tool_msg.iter_tool_results()
        if not results:
            return tool_msg
        tail = results[-1]
        updated = [
            *results[:-1],
            ToolResult(
                tool_call_id=tail.tool_call_id,
                name=tail.name,
                content=f"{tail.content}\n\n{self.last_call}",
                is_error=tail.is_error,
            ),
        ]
        return Message.tool(updated)


ToolGateFn = Callable[[str | None, Message], Message | None | Awaitable[Message | None]]
StageNextFn = Callable[[bool], Message | None | Awaitable[Message | None]]
InboxFn = Callable[[], Sequence[Message]]
CallbackFn = Callable[..., Any]


@dataclass(slots=True)
class ReactOptions:
    """Configuration and callbacks for a single ReactLoop.run execution."""

    max_calls: int = 8
    streaming: bool = False
    deadline: float | None = None  # Unix timestamp seconds (time.time())
    cancelled: Callable[[], bool] | asyncio.Event | None = None
    serial_tools: frozenset[str] = field(default_factory=frozenset)
    stop_when: Callable[[], bool] | None = None
    tool_gate: ToolGateFn | None = None
    stages: StageNextFn | None = None
    inbox: InboxFn | None = None
    session_id: str | None = None
    limiter: ModelCallLimiter | None = None
    previous_fingerprint: str | None = None

    # Event callbacks (sync or async)
    on_model_start: CallbackFn | None = None  # (call_no: int)
    on_token: CallbackFn | None = None  # (text: str, call_no: int)
    on_model_end: CallbackFn | None = None  # (call_no: int, message: Message)
    on_tool_calls: CallbackFn | None = None  # (call_no: int, tool_calls: list[ToolCall])
    on_tool_result: CallbackFn | None = None  # (call_no: int, result: ToolResult)
    on_search: CallbackFn | None = None  # (event: SearchEvent)
    on_message: CallbackFn | None = None  # (message: Message)
    on_chunk: CallbackFn | None = None  # (chunk: StreamChunk)

    def is_cancelled(self) -> bool:
        if self.deadline is not None and time.time() >= self.deadline:
            return True
        if self.cancelled is None:
            return False
        if isinstance(self.cancelled, asyncio.Event):
            return self.cancelled.is_set()
        return bool(self.cancelled())


@dataclass(slots=True)
class ReactResult:
    """Outcome of a completed ReactLoop.run execution."""

    final_message: Message
    messages: list[Message]
    usage: UsageSnapshot
    model_calls: int
    stopped_reason: str = "completed"


async def _maybe_await(fn: CallbackFn | None, *args: Any) -> Any:
    if fn is None:
        return None
    res = fn(*args)
    if inspect.isawaitable(res):
        return await res
    return res


class ReactLoop:
    """Hand-written async ReAct loop: model -> tools (parallel or serial batch) -> repeat."""

    SESSION_KEY = "session_id"

    @classmethod
    async def run(
        cls,
        client: LlmClient,
        messages: Sequence[Message],
        options: ReactOptions | None = None,
    ) -> ReactResult:
        opts = options or ReactOptions()
        limiter = opts.limiter or ModelCallLimiter(opts.max_calls)
        tools_by_name: dict[str, ToolDef] = {t.name: t for t in client.tools}
        serial_names: set[str] = set(opts.serial_tools) | {t.name for t in client.tools if t.serial}

        history: list[Message] = client.prepare_messages(
            messages, previous_fingerprint=opts.previous_fingerprint
        )
        run_usage = UsageTracker()
        calls = 0
        last_assistant = Message.assistant("")
        stopped_reason = "completed"

        while True:
            if opts.is_cancelled():
                stopped_reason = "cancelled"
                break

            # Drain inbox (e.g. completed child runs) before every model call; append only at tail.
            if opts.inbox is not None:
                for arrived in opts.inbox():
                    history.append(arrived)
                    await _maybe_await(opts.on_message, arrived)

            calls += 1
            await _maybe_await(opts.on_model_start, calls)

            if opts.streaming:
                reply, call_usage, saw_any = await cls._stream_and_aggregate(client, history, opts, calls)
            else:
                resp = await client.call(history, cancelled=opts.is_cancelled)
                reply = resp.message
                call_usage = resp.usage
                saw_any = bool(reply.content or reply.has_tool_calls or reply.metadata)
                for se in resp.search_events:
                    await _maybe_await(opts.on_search, se)
            run_usage.record(call_usage)

            # Pre-first-frame / empty cancelled reply: avoid appending a blank assistant turn to history.
            if opts.is_cancelled() and not saw_any:
                await _maybe_await(opts.on_model_end, calls, reply)
                stopped_reason = "cancelled"
                break

            last_assistant = reply
            history.append(reply)
            await _maybe_await(opts.on_message, reply)
            await _maybe_await(opts.on_model_end, calls, reply)

            # Checkpoint 1: cancelled right after model reply -> skip tools and stages, report cancelled.
            if opts.is_cancelled():
                stopped_reason = "cancelled"
                break

            if not reply.has_tool_calls:
                if await cls._advance_stage(history, opts, calls, limiter):
                    continue
                stopped_reason = "completed"
                break

            # Invariant 1: record/emit tool_calls BEFORE limiter (even skipped calls are traced).
            await _maybe_await(opts.on_tool_calls, calls, list(reply.tool_calls))

            # Invariant 2: limiter BEFORE tool_gate.
            if calls >= limiter.run_limit:
                placeholder = limiter.placeholders(reply)
                history.append(placeholder)
                await _maybe_await(opts.on_message, placeholder)
                for tr in placeholder.iter_tool_results():
                    await _maybe_await(opts.on_tool_result, calls, tr)
                if await cls._advance_stage(history, opts, calls, limiter):
                    continue
                stopped_reason = "max_calls"
                break

            # Tool gate (e.g. HITL approval intercept).
            tool_response: Message | None = None
            if opts.tool_gate is not None:
                tool_response = await _maybe_await(opts.tool_gate, opts.session_id, reply)

            if tool_response is None:
                tool_response = await cls._execute_tools(reply.tool_calls, tools_by_name, serial_names, opts.session_id)

            # Invariant 3: attach last-call notice on penultimate call (including gated responses).
            if calls == limiter.run_limit - 1:
                tool_response = limiter.with_last_call_notice(tool_response)

            history.append(tool_response)
            await _maybe_await(opts.on_message, tool_response)
            for tr in tool_response.iter_tool_results():
                await _maybe_await(opts.on_tool_result, calls, tr)

            # Checkpoint 2: cancelled after tool results recorded -> do not call model again.
            if opts.is_cancelled():
                stopped_reason = "cancelled"
                break

            if opts.stop_when is not None and opts.stop_when():
                stopped_reason = "stop_when"
                break

        return ReactResult(
            final_message=last_assistant,
            messages=history,
            usage=run_usage.snapshot(),
            model_calls=calls,
            stopped_reason=stopped_reason,
        )

    @classmethod
    async def _advance_stage(
        cls,
        history: list[Message],
        opts: ReactOptions,
        calls: int,
        limiter: ModelCallLimiter,
    ) -> bool:
        if opts.stages is None or opts.is_cancelled():
            return False
        budget_exhausted = calls >= limiter.run_limit - 1
        next_msg = await _maybe_await(opts.stages, budget_exhausted)
        if next_msg is None:
            return False
        history.append(next_msg)
        await _maybe_await(opts.on_message, next_msg)
        return True

    @classmethod
    async def _stream_and_aggregate(
        cls,
        client: LlmClient,
        history: Sequence[Message],
        opts: ReactOptions,
        call_no: int,
    ) -> tuple[Message, UsageSnapshot | None, bool]:
        text_parts: list[str] = []
        tool_calls_by_id: dict[str, ToolCall] = {}
        final_metadata: dict[str, Any] = {}
        last_usage: UsageSnapshot | None = None
        saw_any = False

        async for chunk in client.stream(history, cancelled=opts.is_cancelled):
            if opts.is_cancelled():
                break
            saw_any = True
            await _maybe_await(opts.on_chunk, chunk)
            if chunk.text_delta:
                text_parts.append(chunk.text_delta)
                await _maybe_await(opts.on_token, chunk.text_delta, call_no)
            if chunk.search_event is not None:
                await _maybe_await(opts.on_search, chunk.search_event)
            for tc in chunk.tool_calls:
                if tc.id not in tool_calls_by_id:
                    tool_calls_by_id[tc.id] = tc
            if chunk.usage is not None:
                last_usage = chunk.usage
            if chunk.metadata:
                final_metadata = dict(chunk.metadata)

        if not saw_any:
            if opts.is_cancelled():
                return Message.assistant(""), None, False
            raise RuntimeError("Streaming LLM call returned zero frames")

        return (
            Message(
                role=Role.ASSISTANT,
                content="".join(text_parts),
                tool_calls=list(tool_calls_by_id.values()),
                metadata=final_metadata,
            ),
            last_usage,
            True,
        )

    @classmethod
    async def _execute_tools(
        cls,
        tool_calls: Sequence[ToolCall],
        tools_by_name: dict[str, ToolDef],
        serial_names: set[str],
        session_id: str | None,
    ) -> Message:
        run_parallel = len(tool_calls) > 1 and all(tc.name not in serial_names for tc in tool_calls)
        if run_parallel:
            results = list(
                await asyncio.gather(
                    *(cls._call_single_tool(tc, tools_by_name, session_id) for tc in tool_calls)
                )
            )
        else:
            results = [await cls._call_single_tool(tc, tools_by_name, session_id) for tc in tool_calls]
        return Message.tool(results)

    @classmethod
    async def _call_single_tool(
        cls,
        tc: ToolCall,
        tools_by_name: dict[str, ToolDef],
        session_id: str | None,
    ) -> ToolResult:
        tool_def = tools_by_name.get(tc.name)
        if tool_def is None:
            available = ", ".join(tools_by_name.keys())
            return ToolResult(
                tool_call_id=tc.id,
                name=tc.name,
                content=f'ERROR: unknown tool "{tc.name}", available tools: {available}',
                is_error=True,
            )
        token = CURRENT_TOOL_CALL_ID.set(tc.id)
        try:
            try:
                args = tc.parsed_arguments()
            except Exception as exc:
                return ToolResult(
                    tool_call_id=tc.id,
                    name=tc.name,
                    content=f'{{"available":false,"reason":"{tc.name} failed: invalid JSON arguments: {exc}"}}',
                    is_error=True,
                )
            ctx = ToolContext(session_id=session_id, tool_call_id=tc.id)
            if tool_def.needs_context:
                output = await tool_def.handler(args, ctx)
            else:
                output = await tool_def.handler(args)
            return ToolResult(tool_call_id=tc.id, name=tc.name, content=str(output))
        finally:
            CURRENT_TOOL_CALL_ID.reset(token)
