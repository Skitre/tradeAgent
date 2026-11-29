"""All 12 Chat Workbench LLM tools (deep analysis, behavior, delegate, 6 trader queries, 3 form-only actions)."""

from __future__ import annotations

import copy
import inspect
import json
import logging
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any, Protocol

from wiib_agent.llm.prompts import PromptCatalog, get_prompt_catalog
from wiib_agent.llm.types import ToolContext, ToolDef
from wiib_common.enums import AgentLang

logger = logging.getLogger(__name__)

VALID_WORKERS = frozenset({"researcher", "analyst"})
MAX_LABEL_CHARS = 40

TRADER_QUERY_PARAM_DESC = "Name of the user's trader, as listed by trader_list (case-insensitive)"
TRADER_ACTION_PARAM_DESC = (
    "Name of the user's trader this is meant for, as listed by trader_list. "
    "The form highlights it; the user still picks the trader it runs on"
)


# ==================== Injectable Protocols ====================


@dataclass(frozen=True, slots=True)
class ChildRunSpawnResult:
    started: bool
    run_id: str | None = None
    refusal: str | None = None


@dataclass(frozen=True, slots=True)
class LocatedTrader:
    trader: Any | None = None
    reply: str | None = None


class DeepAnalysisSpawnerProtocol(Protocol):
    async def spawn_deep_analysis(
        self,
        *,
        session_id: str | None,
        user_id: int,
        symbol: str,
        lang: AgentLang,
    ) -> ChildRunSpawnResult: ...


class BehaviorAnalysisRunnerProtocol(Protocol):
    async def run_behavior_analysis(
        self,
        *,
        session_id: str | None,
        user_id: int,
        lang: AgentLang,
    ) -> tuple[bool, dict[str, Any] | None, str | None]:
        """Returns (ok, full_report_dict, error_message)."""
        ...


class DelegateSpawnerProtocol(Protocol):
    async def spawn_delegate(
        self,
        *,
        session_id: str | None,
        user_id: int,
        worker: str,
        brief: str,
        label: str,
        lang: AgentLang,
    ) -> ChildRunSpawnResult: ...


class WorkbenchSsePublisherProtocol(Protocol):
    def publish_behavior_report(self, session_id: str, report: dict[str, Any]) -> bool | Awaitable[bool]: ...
    def publish_form(self, session_id: str, form_type: str, prefill: dict[str, Any]) -> bool | Awaitable[bool]: ...


class TraderLocatorProtocol(Protocol):
    async def locate(self, trader_name: str | None, session_id: str | None) -> LocatedTrader: ...


class TraderQueryServiceProtocol(Protocol):
    async def list_traders(self, user_id: int, lang: AgentLang) -> str: ...
    async def overview(self, trader: Any, lang: AgentLang) -> str: ...
    async def positions(self, trader: Any, lang: AgentLang) -> str: ...
    async def decisions(self, trader: Any, limit: int | None, kind: str | None, lang: AgentLang) -> str: ...
    async def plans(self, trader: Any, lang: AgentLang) -> str: ...
    async def trades(self, trader: Any, limit: int | None, lang: AgentLang) -> str: ...


# ==================== Helper ====================


def normalize_approval_symbol(symbol: str | None) -> str:
    """Normalize symbol consistently with ApprovalGate HITL key: `btc` / `BTCUSDT` / `BTCUSDC` -> `BTCUSDT`."""
    upper = (symbol or "").strip().upper()
    if upper.endswith("USDT") or upper.endswith("USDC"):
        upper = upper[:-4]
    return "BTCUSDT" if not upper else f"{upper}USDT"


# ==================== WorkbenchTools (12 Tools) ====================


class WorkbenchTools:
    """All 12 Chat Workbench tools: deep analysis, behavior, delegate, 6 trader queries, 3 form-only actions."""

    def __init__(
        self,
        *,
        user_id: int,
        lang: AgentLang = AgentLang.EN,
        deep_analysis: DeepAnalysisSpawnerProtocol | None = None,
        behavior: BehaviorAnalysisRunnerProtocol | None = None,
        delegate_spawner: DelegateSpawnerProtocol | None = None,
        sse_publisher: WorkbenchSsePublisherProtocol | None = None,
        trader_query: TraderQueryServiceProtocol | None = None,
        trader_locator: TraderLocatorProtocol | None = None,
        prompts: PromptCatalog | None = None,
    ) -> None:
        self.user_id = user_id
        self.lang = lang
        self.deep_analysis = deep_analysis
        self.behavior = behavior
        self.delegate_spawner = delegate_spawner
        self.sse_publisher = sse_publisher
        self.trader_query = trader_query
        self.trader_locator = trader_locator
        self.prompts = prompts or get_prompt_catalog()

    # ---- 1. run_deep_analysis ----

    async def run_deep_analysis(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        symbol = normalize_approval_symbol(args.get("symbol"))
        session_id = ctx.session_id if ctx else None
        if self.deep_analysis is None:
            return json.dumps(
                {"status": "REFUSED", "message": "deep analysis service unavailable"},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        spawn = await self.deep_analysis.spawn_deep_analysis(
            session_id=session_id,
            user_id=self.user_id,
            symbol=symbol,
            lang=self.lang,
        )
        if not spawn.started:
            return json.dumps(
                {"status": "REFUSED", "message": spawn.refusal or "refused"},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        return json.dumps(
            {
                "status": "RUNNING",
                "runId": spawn.run_id,
                "message": self.prompts.get(self.lang, "chat.childRun.started"),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    # ---- 2. analyze_my_behavior ----

    @staticmethod
    def trim_behavior_report(full: dict[str, Any]) -> dict[str, Any]:
        """Strip 30d overview.trend curve before returning to LLM (full report goes to SSE card)."""
        trimmed = copy.deepcopy(full)
        if isinstance(trimmed.get("overview"), dict):
            trimmed["overview"].pop("trend", None)
        return trimmed

    async def analyze_my_behavior(self, _args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        session_id = ctx.session_id if ctx else None
        if self.behavior is None:
            return json.dumps(
                {"status": "FAILED", "message": "behavior analysis service unavailable"},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        ok, full_report, err = await self.behavior.run_behavior_analysis(
            session_id=session_id,
            user_id=self.user_id,
            lang=self.lang,
        )
        if not ok or full_report is None:
            return json.dumps(
                {"status": "FAILED", "message": err or "behavior analysis failed"},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        shown = False
        if self.sse_publisher is not None and session_id is not None:
            res = self.sse_publisher.publish_behavior_report(session_id, full_report)
            shown = bool(await res if inspect.isawaitable(res) else res)
        return json.dumps(
            {"status": "OK", "cardShown": shown, "report": self.trim_behavior_report(full_report)},
            ensure_ascii=False,
            separators=(",", ":"),
        )

    # ---- 3. delegate ----

    async def delegate(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        worker = str(args.get("worker") or "").strip().lower()
        if worker not in VALID_WORKERS:
            return json.dumps(
                {"error": self.prompts.get(self.lang, "chat.delegate.unknownWorker")},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        brief = str(args.get("brief") or "").strip()
        if not brief:
            return json.dumps(
                {"error": self.prompts.get(self.lang, "chat.delegate.emptyBrief")},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        label_raw = args.get("label")
        if label_raw and str(label_raw).strip():
            label = str(label_raw).strip()
        else:
            label = self.prompts.get(self.lang, f"chat.worker.{worker}.label")
        if len(label) > MAX_LABEL_CHARS:
            label = label[:MAX_LABEL_CHARS] + "…"

        if self.delegate_spawner is None:
            return json.dumps({"error": "delegate service unavailable"}, ensure_ascii=False, separators=(",", ":"))
        session_id = ctx.session_id if ctx else None
        spawn = await self.delegate_spawner.spawn_delegate(
            session_id=session_id,
            user_id=self.user_id,
            worker=worker,
            brief=brief,
            label=label,
            lang=self.lang,
        )
        if not spawn.started:
            return json.dumps({"error": spawn.refusal or "refused"}, ensure_ascii=False, separators=(",", ":"))
        return json.dumps(
            {
                "runId": spawn.run_id,
                "status": "running",
                "message": self.prompts.get(self.lang, "chat.childRun.started"),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    # ---- 4-9. Six Trader Query Tools ----

    async def _read_trader(self, trader_name: str | None, ctx: ToolContext | None, fn) -> str:
        if self.trader_query is None or self.trader_locator is None:
            return json.dumps({"available": False, "reason": "trader query service unavailable"}, ensure_ascii=False)
        session_id = ctx.session_id if ctx else None
        located = await self.trader_locator.locate(trader_name, session_id)
        if located.trader is None:
            return located.reply or json.dumps({"available": False, "reason": "trader not found"})
        return await fn(located.trader)

    async def trader_list(self, _args: dict[str, Any]) -> str:
        if self.trader_query is None:
            return json.dumps({"available": False, "reason": "trader query service unavailable"})
        return await self.trader_query.list_traders(self.user_id, self.lang)

    async def trader_overview(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        return await self._read_trader(
            args.get("trader"), ctx, lambda t: self.trader_query.overview(t, self.lang)  # type: ignore[union-attr]
        )

    async def trader_positions(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        return await self._read_trader(
            args.get("trader"), ctx, lambda t: self.trader_query.positions(t, self.lang)  # type: ignore[union-attr]
        )

    async def trader_decisions(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        limit = int(args["limit"]) if args.get("limit") is not None else None
        kind = args.get("kind")
        return await self._read_trader(
            args.get("trader"),
            ctx,
            lambda t: self.trader_query.decisions(t, limit, kind, self.lang),  # type: ignore[union-attr]
        )

    async def trader_plans(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        return await self._read_trader(
            args.get("trader"), ctx, lambda t: self.trader_query.plans(t, self.lang)  # type: ignore[union-attr]
        )

    async def trader_trades(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        limit = int(args["limit"]) if args.get("limit") is not None else None
        return await self._read_trader(
            args.get("trader"),
            ctx,
            lambda t: self.trader_query.trades(t, limit, self.lang),  # type: ignore[union-attr]
        )

    # ---- 10-12. Three Form-Only Action Tools (NEVER execute directly!) ----

    async def _open_form(
        self,
        session_id: str | None,
        form_type: str,
        prefill: dict[str, Any],
        label_key: str,
    ) -> str:
        sent = False
        if self.sse_publisher is not None and session_id is not None:
            pub_fn = getattr(self.sse_publisher, "publish_form", None) or getattr(
                self.sse_publisher, "publish_form_request", None
            )
            if pub_fn is not None:
                res = pub_fn(session_id, form_type, prefill)
                sent = bool(await res if inspect.isawaitable(res) else res)
        label = self.prompts.get(self.lang, label_key)
        msg_key = "chat.form.opened" if sent else "chat.form.failed"
        return json.dumps(
            {"ok": sent, "message": self.prompts.get(self.lang, msg_key, {"label": label})},
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @staticmethod
    def _with_trader(prefill: dict[str, Any], trader: Any) -> dict[str, Any]:
        if trader and str(trader).strip():
            prefill["trader"] = str(trader).strip()
        return prefill

    async def wake_trader(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        prefill = self._with_trader({}, args.get("trader"))
        return await self._open_form(ctx.session_id if ctx else None, "wake", prefill, "chat.form.wake")

    async def review_trader_now(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        prefill = self._with_trader({}, args.get("trader"))
        return await self._open_form(ctx.session_id if ctx else None, "review", prefill, "chat.form.review")

    async def leave_note_to_trader(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        prefill: dict[str, Any] = {"note": str(args.get("note") or "")}
        if args.get("rounds") is not None:
            prefill["rounds"] = int(args["rounds"])
        self._with_trader(prefill, args.get("trader"))
        return await self._open_form(ctx.session_id if ctx else None, "note", prefill, "chat.form.note")

    # ==================== ToolDef Builders ====================

    def trader_query_tool_defs(self, *, include_list: bool = True) -> list[ToolDef]:
        trader_opt = {"trader": {"type": "string", "description": TRADER_QUERY_PARAM_DESC}}
        defs: list[ToolDef] = []
        if include_list:
            defs.append(
                ToolDef(
                    name="trader_list",
                    description="List user's AI traders with status, equity, and PnL.",
                    input_schema={"type": "object", "properties": {}, "required": []},
                    handler=self.trader_list,
                )
            )
        defs.extend(
            [
                ToolDef(
                    name="trader_overview",
                    description="Get trader config, status, memory, wake state, and risk specs.",
                    input_schema={"type": "object", "properties": dict(trader_opt), "required": []},
                    handler=self.trader_overview,
                    needs_context=True,
                ),
                ToolDef(
                    name="trader_positions",
                    description="Get trader's open positions and pending orders.",
                    input_schema={"type": "object", "properties": dict(trader_opt), "required": []},
                    handler=self.trader_positions,
                    needs_context=True,
                ),
                ToolDef(
                    name="trader_decisions",
                    description="Get recent decision timeline entries.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "limit": {"type": "integer", "description": "How many decisions to return, 1-20, default 5"},
                            "kind": {
                                "type": "string",
                                "description": "Only this kind: TRADE, ALERT, MANUAL or REVIEW. Omit for all kinds",
                            },
                            **trader_opt,
                        },
                        "required": [],
                    },
                    handler=self.trader_decisions,
                    needs_context=True,
                ),
                ToolDef(
                    name="trader_plans",
                    description="Get active thesis plans and revision history.",
                    input_schema={"type": "object", "properties": dict(trader_opt), "required": []},
                    handler=self.trader_plans,
                    needs_context=True,
                ),
                ToolDef(
                    name="trader_trades",
                    description="Get closed trade records with close manner and debrief status.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "limit": {"type": "integer", "description": "How many trades to return, 1-50, default 10"},
                            **trader_opt,
                        },
                        "required": [],
                    },
                    handler=self.trader_trades,
                    needs_context=True,
                ),
            ]
        )
        return defs

    def trader_action_tool_defs(self) -> list[ToolDef]:
        trader_opt = {"trader": {"type": "string", "description": TRADER_ACTION_PARAM_DESC}}
        return [
            ToolDef(
                name="wake_trader",
                description="Open confirmation form for waking a trader (form-only, never executes).",
                input_schema={"type": "object", "properties": dict(trader_opt), "required": []},
                handler=self.wake_trader,
                needs_context=True,
            ),
            ToolDef(
                name="review_trader_now",
                description="Open confirmation form for running an immediate review (form-only, never executes).",
                input_schema={"type": "object", "properties": dict(trader_opt), "required": []},
                handler=self.review_trader_now,
                needs_context=True,
            ),
            ToolDef(
                name="leave_note_to_trader",
                description="Open prefilled confirmation form for leaving an owner note (form-only, never executes).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "note": {
                            "type": "string",
                            "description": "The note drafted in the user's own words, <=500 chars",
                        },
                        "rounds": {
                            "type": "integer",
                            "description": "How many upcoming wake-ups should carry this note, 1-24. Omit for 1",
                        },
                        **trader_opt,
                    },
                    "required": ["note"],
                },
                handler=self.leave_note_to_trader,
                needs_context=True,
            ),
        ]

    def all_tool_defs(self) -> list[ToolDef]:
        return [
            ToolDef(
                name="run_deep_analysis",
                description="Spawn a HITL-approved background Bull||Bear -> Judge deep analysis for a symbol.",
                input_schema={
                    "type": "object",
                    "properties": {"symbol": {"type": "string", "description": "Symbol, e.g. BTCUSDT"}},
                    "required": ["symbol"],
                },
                handler=self.run_deep_analysis,
                needs_context=True,
            ),
            ToolDef(
                name="analyze_my_behavior",
                description="Run trading behavior analysis for the current user and display report card.",
                input_schema={"type": "object", "properties": {}, "required": []},
                handler=self.analyze_my_behavior,
                needs_context=True,
            ),
            ToolDef(
                name="delegate",
                description="Spawn a depth-1 background researcher or analyst worker.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "worker": {
                            "type": "string",
                            "enum": ["researcher", "analyst"],
                            "description": "researcher | analyst",
                        },
                        "brief": {"type": "string", "description": "Complete, self-contained task brief for the worker"},
                        "label": {"type": "string", "description": "Short label for the process rail"},
                    },
                    "required": ["worker", "brief"],
                },
                handler=self.delegate,
                needs_context=True,
            ),
            *self.trader_query_tool_defs(include_list=True),
            *self.trader_action_tool_defs(),
        ]
