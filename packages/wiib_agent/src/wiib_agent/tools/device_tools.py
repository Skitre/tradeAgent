"""All 5 Debrief & PromptGen device LLM tools (round_detail, trade_history, trader_play_stats, ask_user, write_draft)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from wiib_agent.llm.prompts import PromptCatalog, get_prompt_catalog
from wiib_agent.llm.types import ToolDef
from wiib_common.enums import AgentLang

MAX_ASKS_BETWEEN_DRAFTS = 10
MAX_CUSTOM_PROMPT_CHARS = 4000
NOTES_MARK = "=====NOTES====="
_NOTES_LINE_RE = re.compile(rf"^[ \t]*{re.escape(NOTES_MARK)}[ \t]*$", re.MULTILINE)


# ==================== Injectable Device Service Protocols ====================


class DebriefDataServiceProtocol(Protocol):
    async def round_detail(
        self,
        *,
        decision_id: int,
        call: int | None = None,
        opening: bool | None = None,
    ) -> str: ...

    async def trade_history(self, *, position_id: int | None = None) -> str: ...


@dataclass(frozen=True, slots=True)
class DraftResult:
    no: int
    body: str
    notes: str
    final_version: bool


class PromptGenRuntimeProtocol(Protocol):
    @property
    def lang(self) -> AgentLang: ...
    @property
    def has_trader(self) -> bool: ...
    @property
    def asked_this_turn(self) -> bool: ...
    @property
    def drafted_this_turn(self) -> bool: ...

    async def play_stats_block(self) -> str | None: ...
    def missing_required_keys(self) -> list[str]: ...
    def asks_since_draft(self) -> int: ...
    def mark_asked(self, *, key: str, question: str, recommended: str, reason: str, options: Sequence[str]) -> None: ...
    async def generate_and_stage_draft(self, *, brief: str, final_version: bool) -> DraftResult | str:
        """Returns DraftResult on success or an error message string if cancelled/empty."""
        ...


def split_draft_notes(raw: str) -> tuple[str, str]:
    """Split writer output on the standalone `=====NOTES=====` divider line."""
    normalized = raw.replace("\r\n", "\n").strip()
    parts = _NOTES_LINE_RE.split(normalized, maxsplit=1)
    body = parts[0].strip()
    notes = parts[1].strip() if len(parts) > 1 else ""
    return body, notes


# ==================== DeviceTools (5 Tools) ====================


class DeviceTools:
    """All 5 device-specific tools: Debrief (round_detail, trade_history) & PromptGen (trader_play_stats, ask_user, write_draft)."""

    def __init__(
        self,
        *,
        debrief: DebriefDataServiceProtocol | None = None,
        prompt_gen: PromptGenRuntimeProtocol | None = None,
        prompts: PromptCatalog | None = None,
    ) -> None:
        self.debrief = debrief
        self.prompt_gen = prompt_gen
        self.prompts = prompts or get_prompt_catalog()

    # ---- Debrief (2) ----

    async def round_detail(self, args: dict[str, Any]) -> str:
        if self.debrief is None:
            return json.dumps({"available": False, "reason": "debrief data service unavailable"})
        decision_id = int(args["decisionId"])
        call = int(args["call"]) if args.get("call") is not None else None
        opening = bool(args["opening"]) if args.get("opening") is not None else None
        return await self.debrief.round_detail(decision_id=decision_id, call=call, opening=opening)

    async def trade_history(self, args: dict[str, Any]) -> str:
        if self.debrief is None:
            return json.dumps({"available": False, "reason": "debrief data service unavailable"})
        position_id = int(args["positionId"]) if args.get("positionId") is not None else None
        return await self.debrief.trade_history(position_id=position_id)

    # ---- PromptGen (3) ----

    async def trader_play_stats(self, _args: dict[str, Any]) -> str:
        if self.prompt_gen is None or not self.prompt_gen.has_trader:
            return json.dumps({"hasTrader": False}, ensure_ascii=False, separators=(",", ":"))
        block = await self.prompt_gen.play_stats_block()
        if block is None:
            return self.prompts.get(self.prompt_gen.lang, "promptgen.noPlayStats")
        return block

    async def ask_user(self, args: dict[str, Any]) -> str:
        if self.prompt_gen is None:
            return json.dumps({"shown": False, "message": "prompt generator runtime unavailable"})
        lang = self.prompt_gen.lang
        if self.prompt_gen.asked_this_turn:
            return json.dumps(
                {"shown": False, "message": self.prompts.get(lang, "promptgen.askOnePerTurn")},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        key = str(args.get("key") or "").strip().lower()
        missing = [k.strip().lower() for k in self.prompt_gen.missing_required_keys()]
        is_missing_required = key in missing
        if not is_missing_required and self.prompt_gen.asks_since_draft() >= MAX_ASKS_BETWEEN_DRAFTS:
            return json.dumps(
                {
                    "shown": False,
                    "message": self.prompts.get(lang, "promptgen.askLimit", {"max": MAX_ASKS_BETWEEN_DRAFTS}),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        self.prompt_gen.mark_asked(
            key=key,
            question=str(args.get("question") or ""),
            recommended=str(args.get("recommended") or ""),
            reason=str(args.get("reason") or ""),
            options=[str(o) for o in args.get("options") or []],
        )
        return json.dumps(
            {"shown": True, "message": self.prompts.get(lang, "promptgen.askShown")},
            ensure_ascii=False,
            separators=(",", ":"),
        )

    async def write_draft(self, args: dict[str, Any]) -> str:
        if self.prompt_gen is None:
            return json.dumps({"written": False, "message": "prompt generator runtime unavailable"})
        lang = self.prompt_gen.lang
        if self.prompt_gen.asked_this_turn:
            return json.dumps(
                {"written": False, "message": self.prompts.get(lang, "promptgen.draftAfterAsk")},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        missing = self.prompt_gen.missing_required_keys()
        if missing:
            return json.dumps(
                {
                    "written": False,
                    "message": self.prompts.get(lang, "promptgen.requiredMissing", {"keys": ", ".join(missing)}),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        if self.prompt_gen.drafted_this_turn:
            return json.dumps(
                {"written": False, "message": self.prompts.get(lang, "promptgen.draftOnce")},
                ensure_ascii=False,
                separators=(",", ":"),
            )

        brief = str(args.get("brief") or "")
        final_version = bool(args.get("finalVersion", False))
        result = await self.prompt_gen.generate_and_stage_draft(brief=brief, final_version=final_version)
        if isinstance(result, str):
            return json.dumps({"written": False, "message": result}, ensure_ascii=False, separators=(",", ":"))
        return json.dumps(
            {
                "no": result.no,
                "finalVersion": result.final_version,
                "body": result.body,
                "notes": result.notes,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    # ==================== ToolDef Builders ====================

    def debrief_tool_defs(self) -> list[ToolDef]:
        return [
            ToolDef(
                name="round_detail",
                description="Read overview, specific model call transcript, or opening prompt of a wake round.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "decisionId": {
                            "type": "integer",
                            "description": "Decision id of the round: the number after # in that round's title line",
                        },
                        "call": {
                            "type": "integer",
                            "description": "Model-call number inside that round for full text and tool results",
                        },
                        "opening": {
                            "type": "boolean",
                            "description": "true to get the round's whole opening message and stage openings",
                        },
                    },
                    "required": ["decisionId"],
                },
                handler=self.round_detail,
            ),
            ToolDef(
                name="trade_history",
                description="List closed trades in this round or fetch one trade's fact sheet and prior debrief.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "positionId": {
                            "type": "integer",
                            "description": "Position id of a closed trade; omit to list recent closed trades",
                        },
                    },
                    "required": [],
                },
                handler=self.trade_history,
            ),
        ]

    def prompt_gen_tool_defs(self) -> list[ToolDef]:
        return [
            ToolDef(
                name="trader_play_stats",
                description="Play-type win/PnL breakdown and counterfactual stop/target replay for target trader.",
                input_schema={"type": "object", "properties": {}, "required": []},
                handler=self.trader_play_stats,
            ),
            ToolDef(
                name="ask_user",
                description="Emit a structured interview question card and terminate this turn.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": "Short English slug; required items must use their fixed keys",
                        },
                        "question": {"type": "string", "description": "The question, in the conversation language"},
                        "recommended": {
                            "type": "string",
                            "description": "The option you recommend, phrased so it can go straight into the instruction",
                        },
                        "reason": {
                            "type": "string",
                            "description": "Why you recommend it (cite data numbers and sample size)",
                        },
                        "options": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "2-4 other mutually exclusive options",
                        },
                    },
                    "required": ["key", "question", "recommended", "reason", "options"],
                },
                handler=self.ask_user,
            ),
            ToolDef(
                name="write_draft",
                description="Stream a new customPrompt draft via tool-less writer, auto-shrink if >4000 chars, and save version.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "brief": {
                            "type": "string",
                            "description": "Data findings, interpretation of answers, and exact revision notes",
                        },
                        "finalVersion": {
                            "type": "boolean",
                            "description": "true when nothing is left to ask and this is the final version",
                        },
                    },
                    "required": ["brief", "finalVersion"],
                },
                handler=self.write_draft,
            ),
        ]

    def all_tool_defs(self) -> list[ToolDef]:
        return [*self.debrief_tool_defs(), *self.prompt_gen_tool_defs()]
