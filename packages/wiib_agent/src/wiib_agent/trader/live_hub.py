"""WakeTrace and TraderLiveHub owner-only SSE broadcaster.

Streams `run_start`, `prompt`, `stage`, `model_start`, `token`, `model_end`, `tool_result`,
`run_end` tagged with `run` ID so concurrent whole-book + single-symbol rounds demultiplex
cleanly. Replays current in-flight `WakeTrace` frames on connect, clips tool result previews
to 2000 chars except full `web_search`, 20s heartbeat, 30m TTL.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from wiib_agent.devices.protocols import SseChannel, ToolCallItem, dumps_json, now_ms

PREVIEW_CHARS = 2000
TRACE_VERSION = 1
WEB_SEARCH_TOOL = "web_search"
UNAVAILABLE_HEAD = '{"available":false'

HEARTBEAT_SECONDS = 20.0
SUBSCRIBE_TIMEOUT_SECONDS = 30 * 60.0


def infer_reply_status(text: str) -> str:
    """Infer tool result status matching upstream TradeActions.replyStatus."""
    stripped = text.strip()
    if stripped.startswith(UNAVAILABLE_HEAD):
        return "unavailable"
    upper = stripped.upper()
    if upper.startswith("REJECTED") or '"rejected"' in stripped or '"status":"rejected"' in stripped:
        return "rejected"
    if upper.startswith("PARTIAL") or '"status":"partial"' in stripped:
        return "partial"
    if upper.startswith("UNKNOWN") or '"status":"unknown"' in stripped:
        return "unknown"
    if upper.startswith("ERROR") or '"error":' in stripped:
        return "error"
    return "ok"


@dataclass(frozen=True)
class TraceFrame:
    event: str
    data: dict[str, Any]


@dataclass
class _TraceCall:
    n: int
    text_parts: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    started_at: int = field(default_factory=now_ms)
    ended_at: int | None = None

    @property
    def text(self) -> str:
        return "".join(self.text_parts)

    def empty(self) -> bool:
        return not self.text_parts and not self.tool_calls

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "text": self.text,
            "startedAt": self.started_at,
            "endedAt": self.ended_at,
            "toolCalls": list(self.tool_calls),
            "results": list(self.results),
        }


@dataclass
class _TraceStage:
    n: int
    instruction: str
    call: int

    def to_dict(self) -> dict[str, Any]:
        return {"n": self.n, "call": self.call, "instruction": self.instruction}


class WakeTrace:
    """Pure-data trace of one wake/debrief/review run; builds replay frames and `trace_json`."""

    PREVIEW_CHARS = PREVIEW_CHARS

    def __init__(
        self,
        trader_id: int,
        kind: str,
        symbol: str | None,
        wake_time: int,
        budget_seconds: int,
        equity: Decimal | None,
        positions: int,
        pending_orders: int,
    ) -> None:
        self.trader_id = trader_id
        self.kind = kind
        self.symbol = symbol
        self.wake_time = wake_time
        self.started_at = now_ms()
        self.budget_seconds = budget_seconds
        self.equity = equity
        self.positions = positions
        self.pending_orders = pending_orders
        self._prompt_system: str | None = None
        self._prompt_instruction: str | None = None
        self._calls: list[_TraceCall] = []
        self._stages: list[_TraceStage] = []
        self._end: dict[str, Any] | None = None

    def run_start(self) -> TraceFrame:
        return TraceFrame(
            "run_start",
            {
                "kind": self.kind,
                "symbol": self.symbol,
                "wakeTime": self.wake_time,
                "budgetSeconds": self.budget_seconds,
                "equity": float(self.equity) if self.equity is not None else None,
                "positions": self.positions,
                "pendingOrders": self.pending_orders,
                "startedAt": self.started_at,
            },
        )

    def prompt(self, system: str, instruction: str) -> TraceFrame:
        self._prompt_system = system
        self._prompt_instruction = instruction
        return TraceFrame("prompt", {"system": system, "instruction": instruction})

    def _pending_call(self) -> _TraceCall | None:
        if self._calls and self._calls[-1].empty() and self._calls[-1].ended_at is None:
            return self._calls[-1]
        return None

    def call_start(self) -> TraceFrame:
        call = self._pending_call()
        if call is None:
            call = _TraceCall(n=len(self._calls) + 1)
            self._calls.append(call)
        return TraceFrame("model_start", {"call": call.n})

    def stage(self, instruction: str) -> TraceFrame:
        pending = self._pending_call()
        call_no = len(self._calls) + 1 if pending is None else pending.n
        st = _TraceStage(n=len(self._stages) + 2, instruction=instruction, call=call_no)
        self._stages.append(st)
        return TraceFrame("stage", st.to_dict())

    def token(self, text: str) -> TraceFrame:
        if not self._calls:
            self.call_start()
        call = self._calls[-1]
        call.text_parts.append(text)
        return TraceFrame("token", {"call": call.n, "text": text})

    def call_end(self, text: str | None, tool_calls: Sequence[ToolCallItem]) -> TraceFrame:
        if not self._calls:
            self.call_start()
        call = self._calls[-1]
        call.text_parts.clear()
        if text:
            call.text_parts.append(text)
        call.tool_calls = [
            {"id": tc.id, "name": tc.name, "args": tc.parsed_args()}
            for tc in tool_calls
        ]
        call.ended_at = now_ms()
        return TraceFrame(
            "model_end",
            {"call": call.n, "text": call.text, "toolCalls": list(call.tool_calls)},
        )

    def tool_result(self, tool_id: str, name: str, response_data: str) -> TraceFrame:
        plain = self._plain_text(response_data)
        status = infer_reply_status(plain)
        return self._add_result(tool_id, name, plain, status)

    def tool_skipped(self, tool_id: str, name: str, response_data: str) -> TraceFrame:
        plain = self._plain_text(response_data)
        return self._add_result(tool_id, name, plain, "not_attempted")

    def _add_result(self, tool_id: str, name: str, text: str, status: str) -> TraceFrame:
        if not self._calls:
            self.call_start()
        call = self._calls[-1]
        preview = text if (name == WEB_SEARCH_TOOL or len(text) <= self.PREVIEW_CHARS) else text[: self.PREVIEW_CHARS]
        entry = {"id": tool_id, "name": name, "status": status, "preview": preview}
        call.results.append(entry)
        return TraceFrame("tool_result", {**entry, "call": call.n})

    @staticmethod
    def _plain_text(raw: str) -> str:
        if not raw.startswith('"'):
            return raw
        cut = raw.find("\n")
        try:
            if cut < 0:
                val = json.loads(raw)
                return val if isinstance(val, str) else raw
            val = json.loads(raw[:cut])
            return (val if isinstance(val, str) else raw[:cut]) + raw[cut:]
        except Exception:
            return raw

    def end(
        self,
        status: str,
        error: str | None,
        equity: Decimal | None,
        latency_ms: int | None,
        model_calls: int | None,
        total_tokens: int | None,
    ) -> TraceFrame:
        if self._calls and self._calls[-1].empty():
            last_n = self._calls[-1].n
            if not any(s.call == last_n for s in self._stages):
                self._calls.pop()
        self._end = {
            "status": status,
            "error": error,
            "equity": float(equity) if equity is not None else None,
            "latencyMs": latency_ms,
            "modelCalls": model_calls,
            "totalTokens": total_tokens,
        }
        return TraceFrame("run_end", dict(self._end))

    def replay(self) -> list[TraceFrame]:
        frames: list[TraceFrame] = [self.run_start()]
        if self._prompt_system is not None:
            frames.append(
                TraceFrame("prompt", {"system": self._prompt_system, "instruction": self._prompt_instruction or ""})
            )
        for call in self._calls:
            for st in self._stages:
                if st.call == call.n:
                    frames.append(TraceFrame("stage", st.to_dict()))
            if call.ended_at is not None:
                frames.append(
                    TraceFrame(
                        "model_end",
                        {"call": call.n, "text": call.text, "toolCalls": list(call.tool_calls)},
                    )
                )
                for res in call.results:
                    frames.append(TraceFrame("tool_result", {**res, "call": call.n}))
            else:
                frames.append(TraceFrame("model_start", {"call": call.n}))
                if call.text:
                    frames.append(TraceFrame("token", {"call": call.n, "text": call.text}))
        for st in self._stages:
            if st.call > len(self._calls):
                frames.append(TraceFrame("stage", st.to_dict()))
        return frames

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "v": TRACE_VERSION,
            "kind": self.kind,
            "symbol": self.symbol,
            "wakeTime": self.wake_time,
            "startedAt": self.started_at,
            "budgetSeconds": self.budget_seconds,
            "equity": float(self.equity) if self.equity is not None else None,
            "positions": self.positions,
            "pendingOrders": self.pending_orders,
            "calls": [c.to_dict() for c in self._calls],
        }
        if self._prompt_system is not None:
            out["prompt"] = {"system": self._prompt_system, "instruction": self._prompt_instruction or ""}
        if self._stages:
            out["stages"] = [s.to_dict() for s in self._stages]
        if self._end is not None:
            out["end"] = dict(self._end)
        return out

    def to_json(self) -> str:
        return dumps_json(self.to_dict())


LiveSink = Callable[[str, dict[str, Any]], bool]


class LiveRunHandle:
    """Live broadcasting handle for one in-flight trader wakeup round."""

    def __init__(self, hub: TraderLiveHub, trace: WakeTrace, run_id: str | None = None) -> None:
        self.id = run_id or str(uuid.uuid4())
        self._hub = hub
        self.trace = trace
        self._end_frame: TraceFrame | None = None

    def _fan_out(self, frame: TraceFrame) -> None:
        payload = {**frame.data, "run": self.id}
        self._hub._deliver(self.trace.trader_id, frame.event, payload)

    def _emit(self, frame: TraceFrame) -> None:
        if self._end_frame is not None:
            return
        self._fan_out(frame)

    def started(self) -> None:
        self._fan_out(self.trace.run_start())

    def prompt(self, system: str, instruction: str) -> None:
        self._emit(self.trace.prompt(system, instruction))

    def call_start(self) -> None:
        self._emit(self.trace.call_start())

    def stage(self, instruction: str) -> None:
        self._emit(self.trace.stage(instruction))

    def token(self, text: str) -> None:
        self._emit(self.trace.token(text))

    def call_end(self, text: str | None, tool_calls: Sequence[ToolCallItem]) -> None:
        self._emit(self.trace.call_end(text, tool_calls))

    def tool_result(self, tool_id: str, name: str, response_data: str) -> None:
        self._emit(self.trace.tool_result(tool_id, name, response_data))

    def tool_skipped(self, tool_id: str, name: str, response_data: str) -> None:
        self._emit(self.trace.tool_skipped(tool_id, name, response_data))

    def finish(
        self,
        status: str,
        error: str | None,
        equity: Decimal | None,
        latency_ms: int | None,
        model_calls: int | None,
        total_tokens: int | None,
    ) -> str:
        self._end_frame = self.trace.end(status, error, equity, latency_ms, model_calls, total_tokens)
        return self.trace.to_json()

    def end(self, decision_id: int | None) -> None:
        self._hub._remove_run(self.trace.trader_id, self)
        if self._end_frame is not None:
            data = {**self._end_frame.data, "decisionId": decision_id}
            self._fan_out(TraceFrame("run_end", data))

    def replay_to(self, sink: LiveSink) -> None:
        for frame in self.trace.replay():
            payload = {**frame.data, "run": self.id}
            if not sink(frame.event, payload):
                return


class TraderLiveHub:
    """Owner-only live SSE broadcaster supporting multiple concurrent runs per trader."""

    def __init__(
        self,
        *,
        heartbeat_seconds: float = HEARTBEAT_SECONDS,
        subscribe_timeout_seconds: float = SUBSCRIBE_TIMEOUT_SECONDS,
    ) -> None:
        self._heartbeat_seconds = heartbeat_seconds
        self._subscribe_timeout_seconds = subscribe_timeout_seconds
        self._runs: dict[int, list[LiveRunHandle]] = {}
        self._subscribers: dict[int, list[LiveSink]] = {}
        self._channels: dict[SseChannel, int] = {}
        self._open = True

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def complete_for(self, trader_id: int) -> None:
        for ch, tid in list(self._channels.items()):
            if tid == trader_id and not ch.is_closed:
                ch.complete()

    def complete_all(self) -> None:
        for ch in list(self._channels):
            if not ch.is_closed:
                ch.complete()

    def begin(
        self,
        trader_id: int,
        kind: str,
        symbol: str | None,
        wake_time: int,
        budget_seconds: int,
        equity: Decimal | None,
        positions: int,
        pending_orders: int,
        *,
        run_id: str | None = None,
    ) -> LiveRunHandle:
        trace = WakeTrace(
            trader_id=trader_id,
            kind=kind,
            symbol=symbol,
            wake_time=wake_time,
            budget_seconds=budget_seconds,
            equity=equity,
            positions=positions,
            pending_orders=pending_orders,
        )
        handle = LiveRunHandle(self, trace, run_id=run_id)
        self._runs.setdefault(trader_id, []).append(handle)
        handle.started()
        return handle

    def subscribe_sink(self, trader_id: int, sink: LiveSink) -> Callable[[], None]:
        subs = self._subscribers.setdefault(trader_id, [])
        subs.append(sink)
        for run in list(self._runs.get(trader_id, ())):
            run.replay_to(sink)

        def unsubscribe() -> None:
            bucket = self._subscribers.get(trader_id)
            if bucket and sink in bucket:
                bucket.remove(sink)

        return unsubscribe

    def subscribe_trader(self, trader_id: int) -> SseChannel:
        channel = SseChannel(
            heartbeat_seconds=self._heartbeat_seconds,
            timeout_seconds=self._subscribe_timeout_seconds,
        )
        if not self._open:
            channel.complete()
            return channel

        def sink(event: str, data: dict[str, Any]) -> bool:
            if channel.is_closed:
                return False
            return channel.send(event, data)

        self._channels[channel] = trader_id
        unsub = self.subscribe_sink(trader_id, sink)

        def cleanup() -> None:
            self._channels.pop(channel, None)
            unsub()

        channel.on_close(cleanup)
        return channel

    def forget(self, trader_id: int) -> None:
        self._runs.pop(trader_id, None)
        self._subscribers.pop(trader_id, None)

    def active_runs(self, trader_id: int) -> list[LiveRunHandle]:
        return list(self._runs.get(trader_id, ()))

    def _remove_run(self, trader_id: int, handle: LiveRunHandle) -> None:
        bucket = self._runs.get(trader_id)
        if bucket and handle in bucket:
            bucket.remove(handle)
            if not bucket:
                self._runs.pop(trader_id, None)

    def _deliver(self, trader_id: int, event: str, payload: dict[str, Any]) -> None:
        subs = self._subscribers.get(trader_id)
        if not subs:
            return
        dead: list[LiveSink] = []
        for sink in list(subs):
            try:
                ok = sink(event, dict(payload))
                if not ok:
                    dead.append(sink)
            except Exception:
                dead.append(sink)
        for sink in dead:
            if sink in subs:
                subs.remove(sink)
