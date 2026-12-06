"""Device 7: Interactive Prompt Generator (`PromptGenFacts`, `PromptGenService`, `/api/ai/prompt-gen/**`).

Helps users author `ai_trader.custom_prompt` (<= 4000 chars) via a streaming ReAct interviewer
(`RUN_CALL_LIMIT = 12`) sharing `ChatConcurrencyGate` with Workbench:
- `PromptGenFacts`: code-computed exact stop-loss % at max leverage × max margin % and position
  share % at noise floor `0.3% * sqrt(intervalMinutes / 15)` for conservative (0.5%), balanced
  (1%), and aggressive (2%).
- Required question keys: `["goal", "style", "holding", "direction", "limits"]` (+ `"mode"` if
  target trader has a non-blank `custom_prompt` and no draft exists yet in this session).
- `ask_user`: max 1/turn & max 10 between drafts (missing required keys exempt), triggers `stop_when`.
- `write_draft`: blocked after ask / missing required / second draft in turn; tool-less streaming
  writer emitting `draft` SSE, splits `=====NOTES=====`, auto-shrinks once if `> 4000` chars (then
  hard truncates with note if still `> 4000`), saves rolling latest 3 versions in `prompt_gen_version`.
- Routes `/api/ai/prompt-gen/{session,start,reply,rollback,cancel}` with exact error codes `2209`/`2210`/`2211`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Protocol

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from wiib_agent.devices.protocols import (
    PLAY_TYPES,
    DefaultUserLangResolver,
    LlmClientFactory,
    LlmClientProtocol,
    LlmMessage,
    PromptCatalogProtocol,
    ReactLoopOptions,
    ReactLoopRunner,
    SimpleReactLoopRunner,
    SseChannel,
    ToolDef,
    UserLangResolverProtocol,
    decimal_str,
    dumps_json,
    get_default_prompt_catalog,
    utc_now,
)
from wiib_agent.trader.models import (
    MAX_CUSTOM_PROMPT,
    MAX_SYMBOLS,
    AiTraderRecord,
    TraderSpec,
    WakeIntervals,
    WakeWindow,
)
from wiib_common.auth import get_current_user_id
from wiib_common.db import Database
from wiib_common.enums import AgentLang, ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.schemas import CamelModel, Result

logger = logging.getLogger(__name__)

ASK_USER = "ask_user"
WRITE_DRAFT = "write_draft"
MAX_ASKS = 10
RUN_CALL_LIMIT = 12
KEEP_VERSIONS = 3
MAX_MESSAGE_CHARS = 10_000
NOTES_MARK = "=====NOTES====="
NOISE_STOP_PCT_15M = 0.3

_NOTES_LINE_RE = re.compile(rf"^[ \t]*{re.escape(NOTES_MARK)}[ \t]*$", re.MULTILINE)


@dataclass(frozen=True)
class RiskRow:
    style: str
    risk_pct: Decimal
    stop_at_full: Decimal
    share_at_noise: Decimal


class PromptGenFacts:
    """Deterministic platform facts and risk math shared by interviewer and writer."""

    NOTES_MARK = NOTES_MARK
    NOISE_STOP_PCT_15M = NOISE_STOP_PCT_15M
    MODE_KEY = "mode"
    BASE_REQUIRED: tuple[str, ...] = ("goal", "style", "holding", "direction", "limits")
    STYLES: tuple[tuple[str, Decimal], ...] = (
        ("conservative", Decimal("0.5")),
        ("balanced", Decimal("1")),
        ("aggressive", Decimal("2")),
    )

    def __init__(
        self,
        prompts: PromptCatalogProtocol | None = None,
        *,
        template_preview_fn: Callable[[AgentLang, str, str, TraderSpec, str | None], str] | None = None,
        default_instructions_fn: Callable[[AgentLang], str] | None = None,
        trader_max_model_calls: int = 12,
    ) -> None:
        self._prompts = prompts or get_default_prompt_catalog()
        self._template_preview_fn = template_preview_fn
        self._default_instructions_fn = default_instructions_fn
        self._trader_max_model_calls = trader_max_model_calls

    @classmethod
    def required_keys(cls, trader: AiTraderRecord | None, drafted: bool) -> list[str]:
        keys: list[str] = []
        if not drafted and trader is not None and trader.custom_prompt and trader.custom_prompt.strip():
            keys.append(cls.MODE_KEY)
        keys.extend(cls.BASE_REQUIRED)
        return keys

    @classmethod
    def noise_stop_pct(cls, interval: str) -> Decimal:
        """Noise floor stop-loss % = `0.3% * sqrt(intervalMinutes / 15)` rounded HALF_UP to 2 decimals."""
        unit_char = interval[-1].lower()
        unit = 60 if unit_char == "h" else 1440 if unit_char == "d" else 1
        minutes = int(interval[:-1]) * unit
        val = cls.NOISE_STOP_PCT_15M * math.sqrt(minutes / 15.0)
        return Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    @staticmethod
    def _solve(risk_pct: Decimal, leverage: int, known_pct: Decimal) -> Decimal:
        """Solve `risk_pct = stop_pct * leverage * share_pct / 100` for the unknown %."""
        return (risk_pct * Decimal("100") / (Decimal(leverage) * known_pct)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )

    @classmethod
    def risk_table(cls, spec: TraderSpec, noise_stop_pct: Decimal) -> list[RiskRow]:
        return [
            RiskRow(
                style=style,
                risk_pct=risk_pct,
                stop_at_full=cls._solve(risk_pct, spec.leverage_max, spec.margin_pct_max),
                share_at_noise=cls._solve(risk_pct, spec.leverage_max, noise_stop_pct),
            )
            for style, risk_pct in cls.STYLES
        ]

    def build_prompts(
        self,
        trader: AiTraderRecord | None,
        drafted: bool,
        lang: AgentLang,
        output_lang: AgentLang,
    ) -> tuple[str, str]:
        facts = self._facts_text(trader, lang)
        req_keys = self.required_keys(trader, drafted)
        agent_prompt = self._prompts.get(
            lang,
            "promptgen.agent",
            {"facts": facts, "required": ", ".join(req_keys), "maxAsks": MAX_ASKS},
        )
        writer_prompt = self._prompts.get(
            lang,
            "promptgen.writer",
            {
                "facts": facts,
                "bodyLang": self._prompts.get(lang, f"promptgen.langName.{output_lang.value}"),
                "notesLang": self._prompts.get(lang, f"promptgen.langName.{lang.value}"),
                "mark": NOTES_MARK,
                "maxChars": MAX_CUSTOM_PROMPT,
            },
        )
        return agent_prompt, writer_prompt

    def _facts_text(self, trader: AiTraderRecord | None, lang: AgentLang) -> str:
        symbols = "BTCUSDT" if trader is None else trader.symbols
        interval = WakeIntervals.DEFAULT if trader is None else trader.interval_code
        window = None if trader is None else WakeWindow.of(trader.wake_window)
        spec = TraderSpec.defaults() if trader is None else trader.spec
        existing = None if trader is None else trader.custom_prompt

        if self._template_preview_fn is not None:
            template = self._template_preview_fn(lang, interval, symbols, spec, window.text() if window else None)
        else:
            template = f"Interval: {interval} | Symbols: {symbols} | Leverage: {spec.leverage_min}-{spec.leverage_max}x"

        if self._default_instructions_fn is not None:
            default_inst = self._default_instructions_fn(lang)
        else:
            default_inst = self._prompts.get(lang, "trader.label.defaultInstructions")

        harness = self._prompts.get(
            lang,
            "promptgen.harness",
            {
                "maxSymbols": MAX_SYMBOLS,
                "maxCalls": self._trader_max_model_calls,
                "maxChars": MAX_CUSTOM_PROMPT,
                "playTypes": ", ".join(sorted(PLAY_TYPES)),
            },
        )
        risk_block = self._risk_block(spec, interval, lang)
        existing_block = (
            self._prompts.get(lang, "promptgen.noExisting")
            if not existing or not existing.strip()
            else self._prompts.get(lang, "promptgen.existing", {"text": existing})
        )
        return self._prompts.get(
            lang,
            "promptgen.facts",
            {
                "trader": self._prompts.get(lang, "promptgen.noTrader" if trader is None else "promptgen.hasTrader"),
                "template": template,
                "defaultInstructions": default_inst,
                "harness": harness,
                "risk": risk_block,
                "existing": existing_block,
            },
        )

    def _risk_block(self, spec: TraderSpec, interval: str, lang: AgentLang) -> str:
        noise = self.noise_stop_pct(interval)
        rows = "\n".join(
            self._prompts.get(
                lang,
                "promptgen.riskRow",
                {
                    "style": self._prompts.get(lang, f"promptgen.style.{row.style}"),
                    "risk": decimal_str(row.risk_pct),
                    "levMax": spec.leverage_max,
                    "marginMax": decimal_str(spec.margin_pct_max),
                    "stopAtFull": decimal_str(row.stop_at_full),
                    "noise": decimal_str(noise),
                    "shareAtNoise": decimal_str(row.share_at_noise),
                },
            )
            for row in self.risk_table(spec, noise)
        )
        return self._prompts.get(
            lang,
            "promptgen.risk",
            {
                "rows": rows,
                "interval": interval,
                "noise": decimal_str(noise),
                "marginMax": decimal_str(spec.margin_pct_max),
            },
        )


# ==================== History & Draft Parsing ====================


@dataclass
class DraftParts:
    body: str
    notes: str


def split_draft(raw: str) -> DraftParts:
    """Split writer output on standalone `=====NOTES=====` line."""
    normalized = raw.replace("\r\n", "\n").strip()
    parts = _NOTES_LINE_RE.split(normalized, maxsplit=1)
    body = parts[0].strip()
    notes = parts[1].strip() if len(parts) > 1 else ""
    return DraftParts(body=body, notes=notes)


@dataclass
class AgentTextStep:
    text: str


@dataclass
class ToolReadStep:
    name: str
    args: dict[str, Any]


@dataclass
class AskStep:
    key: str
    question: str
    recommended: str
    reason: str
    options: list[str]
    answer: str | None = None


@dataclass
class DraftedStep:
    no: int
    body: str
    notes: str
    final_version: bool


@dataclass
class UserTextStep:
    text: str


PromptGenStep = AgentTextStep | ToolReadStep | AskStep | DraftedStep | UserTextStep


class PromptGenHistory:
    """Derives questions, answers, drafts, and view items purely from `LlmMessage[]`."""

    @staticmethod
    def norm_key(raw: str | None) -> str:
        return "" if raw is None else raw.strip().lower()

    @staticmethod
    def _parse_json_obj(raw: str | None) -> dict[str, Any] | None:
        if not raw:
            return None
        try:
            first, _ = json.JSONDecoder().raw_decode(raw.lstrip())
            if isinstance(first, str):
                first, _ = json.JSONDecoder().raw_decode(first.lstrip())
            return first if isinstance(first, dict) else None
        except Exception:
            return None

    @classmethod
    def steps(cls, messages: Sequence[LlmMessage]) -> list[PromptGenStep]:
        out: list[PromptGenStep] = []
        for idx, msg in enumerate(messages):
            if msg.role == "assistant":
                if msg.content and msg.content.strip():
                    out.append(AgentTextStep(msg.content.strip()))
                results: dict[str, str] = {}
                if idx + 1 < len(messages) and messages[idx + 1].role == "tool":
                    for tr in messages[idx + 1].tool_results:
                        results[tr.id] = tr.content
                reads: list[PromptGenStep] = []
                cards: list[PromptGenStep] = []
                for tc in msg.tool_calls:
                    data = results.get(tc.id)
                    if data is None:
                        continue
                    parsed_args = cls._parse_json_obj(tc.arguments) or {}
                    parsed_res = cls._parse_json_obj(data)
                    if tc.name not in (ASK_USER, WRITE_DRAFT):
                        if parsed_res is not None:
                            reads.append(ToolReadStep(name=tc.name, args=parsed_args))
                        continue
                    if parsed_res is None:
                        continue
                    if tc.name == ASK_USER and parsed_res.get("shown") is True:
                        raw_opts = parsed_args.get("options")
                        opts = [str(o) for o in raw_opts] if isinstance(raw_opts, list) else []
                        cards.append(
                            AskStep(
                                key=cls.norm_key(str(parsed_args.get("key", ""))),
                                question=str(parsed_args.get("question", "")),
                                recommended=str(parsed_args.get("recommended", "")),
                                reason=str(parsed_args.get("reason", "")),
                                options=opts,
                                answer=None,
                            )
                        )
                    elif tc.name == WRITE_DRAFT and "no" in parsed_res:
                        cards.append(
                            DraftedStep(
                                no=int(parsed_res["no"]),
                                body=str(parsed_res.get("body", "")),
                                notes=str(parsed_res.get("notes", "")),
                                final_version=bool(parsed_res.get("finalVersion", False)),
                            )
                        )
                out.extend(reads)
                out.extend(cards)
            elif msg.role == "user" and idx > 0:
                if out and isinstance(out[-1], AskStep) and out[-1].answer is None:
                    prev = out[-1]
                    out[-1] = AskStep(
                        key=prev.key,
                        question=prev.question,
                        recommended=prev.recommended,
                        reason=prev.reason,
                        options=prev.options,
                        answer=msg.content,
                    )
                else:
                    out.append(UserTextStep(msg.content))
        return out

    @staticmethod
    def pending(steps: Sequence[PromptGenStep]) -> AskStep | None:
        if steps and isinstance(steps[-1], AskStep) and steps[-1].answer is None:
            return steps[-1]
        return None

    @staticmethod
    def asks_since_draft(steps: Sequence[PromptGenStep]) -> int:
        count = 0
        for step in reversed(steps):
            if isinstance(step, DraftedStep):
                break
            if isinstance(step, AskStep):
                count += 1
        return count

    @staticmethod
    def missing(steps: Sequence[PromptGenStep], required: Sequence[str]) -> list[str]:
        answered = {s.key for s in steps if isinstance(s, AskStep) and s.answer is not None}
        return [k for k in required if k not in answered]

    @staticmethod
    def last_draft(steps: Sequence[PromptGenStep]) -> DraftedStep | None:
        for step in reversed(steps):
            if isinstance(step, DraftedStep):
                return step
        return None

    @staticmethod
    def is_done(steps: Sequence[PromptGenStep]) -> bool:
        for step in reversed(steps):
            if isinstance(step, DraftedStep):
                return step.final_version
            if not isinstance(step, (AgentTextStep, ToolReadStep)):
                return False
        return False

    @staticmethod
    def transcript(steps: Sequence[PromptGenStep], user_label: str) -> str:
        lines: list[str] = []
        for step in steps:
            if isinstance(step, AskStep) and step.answer is not None:
                lines.append(f"- [{step.key}] {step.question} → {step.answer}")
            elif isinstance(step, UserTextStep):
                lines.append(f"- {user_label}{step.text}")
        return "\n".join(lines).strip()

    @staticmethod
    def trim_dangling(messages: Sequence[LlmMessage]) -> list[LlmMessage]:
        if messages and messages[-1].role == "assistant" and messages[-1].has_tool_calls():
            trimmed = list(messages[:-1])
            if messages[-1].content and messages[-1].content.strip():
                trimmed.append(LlmMessage.assistant(messages[-1].content))
            return trimmed
        return list(messages)


# ==================== Persistence & Views ====================


@dataclass
class PromptGenSessionRecord:
    user_id: int
    endpoint_id: int
    trader_id: int | None
    output_lang: str
    state: bytes
    updated_at: datetime


@dataclass
class PromptGenVersionRecord:
    user_id: int
    version_no: int
    body: str
    notes: str
    is_final: bool
    output_lang: str
    state: bytes
    created_at: datetime


def encode_prompt_gen_state(messages: Sequence[LlmMessage], prefix: str | None = None) -> bytes:
    payload: dict[str, Any] = {"messages": [m.to_dict() for m in messages]}
    if prefix is not None:
        payload["prefix"] = prefix
    return dumps_json(payload).encode("utf-8")


def decode_prompt_gen_state(raw: bytes) -> tuple[list[LlmMessage], str | None]:
    obj = json.loads(raw.decode("utf-8"))
    msgs = [LlmMessage.from_dict(m) for m in obj.get("messages", [])]
    return msgs, obj.get("prefix")


class PromptGenStoreProtocol(Protocol):
    async def get_session(self, user_id: int) -> PromptGenSessionRecord | None: ...
    async def open_session(
        self,
        user_id: int,
        endpoint_id: int,
        trader_id: int | None,
        output_lang: AgentLang,
        messages: Sequence[LlmMessage],
    ) -> None: ...
    async def save_state(self, user_id: int, messages: Sequence[LlmMessage], prefix: str | None) -> None: ...
    async def list_versions(self, user_id: int) -> list[PromptGenVersionRecord]: ...
    async def next_no(self, user_id: int) -> int: ...
    async def save_version(
        self,
        user_id: int,
        drafted: DraftedStep,
        output_lang: AgentLang,
        snapshot: Sequence[LlmMessage],
    ) -> None: ...
    async def restore(self, user_id: int, version_no: int) -> bool: ...


class InMemoryPromptGenStore:
    """In-memory store enforcing rolling KEEP_VERSIONS=3 retention per user."""

    def __init__(self) -> None:
        self.sessions: dict[int, PromptGenSessionRecord] = {}
        self.versions: dict[int, list[PromptGenVersionRecord]] = {}

    async def get_session(self, user_id: int) -> PromptGenSessionRecord | None:
        return self.sessions.get(user_id)

    async def open_session(
        self,
        user_id: int,
        endpoint_id: int,
        trader_id: int | None,
        output_lang: AgentLang,
        messages: Sequence[LlmMessage],
    ) -> None:
        self.sessions[user_id] = PromptGenSessionRecord(
            user_id=user_id,
            endpoint_id=endpoint_id,
            trader_id=trader_id,
            output_lang=output_lang.value,
            state=encode_prompt_gen_state(messages),
            updated_at=utc_now(),
        )

    async def save_state(self, user_id: int, messages: Sequence[LlmMessage], prefix: str | None) -> None:
        sess = self.sessions.get(user_id)
        if sess is not None:
            sess.state = encode_prompt_gen_state(messages, prefix)
            sess.updated_at = utc_now()

    async def list_versions(self, user_id: int) -> list[PromptGenVersionRecord]:
        return sorted(self.versions.get(user_id, []), key=lambda v: v.version_no, reverse=True)

    async def next_no(self, user_id: int) -> int:
        versions = await self.list_versions(user_id)
        return 1 if not versions else versions[0].version_no + 1

    async def save_version(
        self,
        user_id: int,
        drafted: DraftedStep,
        output_lang: AgentLang,
        snapshot: Sequence[LlmMessage],
    ) -> None:
        bucket = self.versions.setdefault(user_id, [])
        bucket.append(
            PromptGenVersionRecord(
                user_id=user_id,
                version_no=drafted.no,
                body=drafted.body,
                notes=drafted.notes,
                is_final=drafted.final_version,
                output_lang=output_lang.value,
                state=encode_prompt_gen_state(snapshot),
                created_at=utc_now(),
            )
        )
        bucket.sort(key=lambda v: v.version_no, reverse=True)
        if len(bucket) > KEEP_VERSIONS:
            del bucket[KEEP_VERSIONS:]

    async def restore(self, user_id: int, version_no: int) -> bool:
        sess = self.sessions.get(user_id)
        if sess is None:
            return False
        for v in self.versions.get(user_id, []):
            if v.version_no == version_no:
                sess.state = v.state
                sess.output_lang = v.output_lang
                sess.updated_at = utc_now()
                return True
        return False


class PgPromptGenStore:
    """PostgreSQL store for `prompt_gen_session` and `prompt_gen_version`."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def get_session(self, user_id: int) -> PromptGenSessionRecord | None:
        row = await self._db.fetchrow("SELECT * FROM prompt_gen_session WHERE user_id = $1", user_id)
        if row is None:
            return None
        return PromptGenSessionRecord(
            user_id=int(row["user_id"]),
            endpoint_id=int(row["endpoint_id"]),
            trader_id=int(row["trader_id"]) if row["trader_id"] is not None else None,
            output_lang=row["output_lang"],
            state=bytes(row["state"]),
            updated_at=row["updated_at"],
        )

    async def open_session(
        self,
        user_id: int,
        endpoint_id: int,
        trader_id: int | None,
        output_lang: AgentLang,
        messages: Sequence[LlmMessage],
    ) -> None:
        state_bytes = encode_prompt_gen_state(messages)
        await self._db.execute(
            """
            INSERT INTO prompt_gen_session (user_id, endpoint_id, trader_id, output_lang, state, updated_at)
            VALUES ($1, $2, $3, $4, $5, CURRENT_TIMESTAMP)
            ON CONFLICT (user_id) DO UPDATE
               SET endpoint_id = EXCLUDED.endpoint_id,
                   trader_id = EXCLUDED.trader_id,
                   output_lang = EXCLUDED.output_lang,
                   state = EXCLUDED.state,
                   updated_at = CURRENT_TIMESTAMP
            """,
            user_id,
            endpoint_id,
            trader_id,
            output_lang.value,
            state_bytes,
        )

    async def save_state(self, user_id: int, messages: Sequence[LlmMessage], prefix: str | None) -> None:
        await self._db.execute(
            "UPDATE prompt_gen_session SET state = $2, updated_at = CURRENT_TIMESTAMP WHERE user_id = $1",
            user_id,
            encode_prompt_gen_state(messages, prefix),
        )

    async def list_versions(self, user_id: int) -> list[PromptGenVersionRecord]:
        rows = await self._db.fetch(
            """
            SELECT user_id, version_no, body, notes, is_final, output_lang, state, created_at
              FROM prompt_gen_version
             WHERE user_id = $1
             ORDER BY version_no DESC
            """,
            user_id,
        )
        return [
            PromptGenVersionRecord(
                user_id=int(r["user_id"]),
                version_no=int(r["version_no"]),
                body=r["body"],
                notes=r["notes"],
                is_final=bool(r["is_final"]),
                output_lang=r["output_lang"],
                state=bytes(r["state"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def next_no(self, user_id: int) -> int:
        val = await self._db.fetchval(
            "SELECT MAX(version_no) FROM prompt_gen_version WHERE user_id = $1", user_id
        )
        return 1 if val is None else int(val) + 1

    async def save_version(
        self,
        user_id: int,
        drafted: DraftedStep,
        output_lang: AgentLang,
        snapshot: Sequence[LlmMessage],
    ) -> None:
        await self._db.execute(
            """
            INSERT INTO prompt_gen_version (user_id, version_no, body, notes, is_final, output_lang, state)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            """,
            user_id,
            drafted.no,
            drafted.body,
            drafted.notes,
            drafted.final_version,
            output_lang.value,
            encode_prompt_gen_state(snapshot),
        )
        versions = await self.list_versions(user_id)
        if len(versions) > KEEP_VERSIONS:
            cutoff = versions[KEEP_VERSIONS - 1].version_no
            await self._db.execute(
                "DELETE FROM prompt_gen_version WHERE user_id = $1 AND version_no < $2",
                user_id,
                cutoff,
            )

    async def restore(self, user_id: int, version_no: int) -> bool:
        row = await self._db.fetchrow(
            "SELECT state, output_lang FROM prompt_gen_version WHERE user_id = $1 AND version_no = $2",
            user_id,
            version_no,
        )
        if row is None:
            return False
        await self._db.execute(
            """
            UPDATE prompt_gen_session
               SET state = $2, output_lang = $3, updated_at = CURRENT_TIMESTAMP
             WHERE user_id = $1
            """,
            user_id,
            bytes(row["state"]),
            row["output_lang"],
        )
        return True


class PromptGenQuestion(CamelModel):
    key: str
    question: str
    recommended: str
    reason: str
    options: list[str]
    required: bool


class PromptGenItem(CamelModel):
    type: str  # agent | user | question | version | tool
    text: str | None = None
    question: PromptGenQuestion | None = None
    answer: str | None = None
    no: int | None = None
    args: dict[str, Any] | None = None


class PromptGenVersion(CamelModel):
    no: int
    body: str
    notes: str
    final_version: bool


class PromptGenView(CamelModel):
    active: bool
    endpoint_id: int | None = None
    trader_id: int | None = None
    trader_name: str | None = None
    output_lang: str | None = None
    items: list[PromptGenItem] = []
    question: PromptGenQuestion | None = None
    current_no: int | None = None
    done: bool = False
    running: bool = False
    failure: str | None = None
    versions: list[PromptGenVersion] = []


class PromptGenStartRequest(CamelModel):
    endpoint_id: int
    trader_id: int | None = None
    output_lang: str


class PromptGenReplyRequest(CamelModel):
    text: str | None = None
    skip: bool | None = False


class PromptGenRollbackRequest(CamelModel):
    no: int


# ==================== Concurrency & Service ====================


class ConcurrencyGateProtocol(Protocol):
    async def acquire_or_throw(self, user_id: int, owner: str) -> None: ...
    async def release(self, user_id: int) -> None: ...


class _NoopConcurrencyGate:
    """Fallback local gate when PromptGenService is instantiated standalone without Redis."""

    def __init__(self) -> None:
        self._busy: set[int] = set()

    async def acquire_or_throw(self, user_id: int, owner: str) -> None:
        if user_id in self._busy:
            raise BizException(ErrorCode.PROMPT_GEN_RUNNING)
        self._busy.add(user_id)

    async def release(self, user_id: int) -> None:
        self._busy.discard(user_id)


class TraderLookupProtocol(Protocol):
    async def owned(self, user_id: int, trader_id: int) -> AiTraderRecord | None: ...


class PromptGenService:
    """Orchestrates interactive prompt generation with interviewer ReAct loop + streaming writer."""

    RUN_CALL_LIMIT = RUN_CALL_LIMIT
    HEARTBEAT_SECONDS = 20.0
    TIMEOUT_SECONDS = 600.0

    def __init__(
        self,
        llm_factory: LlmClientFactory,
        *,
        store: PromptGenStoreProtocol | None = None,
        facts: PromptGenFacts | None = None,
        react_loop: ReactLoopRunner | None = None,
        concurrency_gate: ConcurrencyGateProtocol | None = None,
        prompts: PromptCatalogProtocol | None = None,
        lang_resolver: UserLangResolverProtocol | None = None,
        trader_lookup: TraderLookupProtocol | None = None,
        extra_tools_fn: Callable[[int, AiTraderRecord | None, AgentLang], list[ToolDef]] | None = None,
        play_stats_fn: Callable[[AiTraderRecord, AgentLang], Any] | None = None,
    ) -> None:
        self._llm_factory = llm_factory
        self._store = store or InMemoryPromptGenStore()
        self._prompts = prompts or get_default_prompt_catalog()
        self._facts = facts or PromptGenFacts(self._prompts)
        self._react_loop = react_loop or SimpleReactLoopRunner()
        self._gate = concurrency_gate or _NoopConcurrencyGate()
        self._lang_resolver = lang_resolver or DefaultUserLangResolver()
        self._trader_lookup = trader_lookup
        self._extra_tools_fn = extra_tools_fn
        self._play_stats_fn = play_stats_fn
        self._running: dict[int, asyncio.Event] = {}
        self._failures: dict[int, str] = {}

    async def _owned_trader(self, user_id: int, trader_id: int | None) -> AiTraderRecord | None:
        if trader_id is None or self._trader_lookup is None:
            return None
        return await self._trader_lookup.owned(user_id, trader_id)

    async def view(self, user_id: int) -> PromptGenView:
        busy = user_id in self._running
        failure = self._failures.get(user_id)
        versions = [
            PromptGenVersion(no=v.version_no, body=v.body, notes=v.notes, final_version=v.is_final)
            for v in await self._store.list_versions(user_id)
        ]
        sess = await self._store.get_session(user_id)
        if sess is None:
            return PromptGenView(active=False, running=busy, failure=failure, versions=versions)

        trader = await self._owned_trader(user_id, sess.trader_id)
        messages, _ = decode_prompt_gen_state(sess.state)
        steps = PromptGenHistory.steps(messages)
        drafted = PromptGenHistory.last_draft(steps) is not None
        req_keys = PromptGenFacts.required_keys(trader, drafted)
        unanswered = set(PromptGenHistory.missing(steps, req_keys))

        items: list[PromptGenItem] = []
        for s in steps:
            if isinstance(s, AgentTextStep):
                items.append(PromptGenItem(type="agent", text=s.text))
            elif isinstance(s, UserTextStep):
                items.append(PromptGenItem(type="user", text=s.text))
            elif isinstance(s, ToolReadStep):
                items.append(PromptGenItem(type="tool", text=s.name, args=s.args))
            elif isinstance(s, AskStep):
                q = PromptGenQuestion(
                    key=s.key,
                    question=s.question,
                    recommended=s.recommended,
                    reason=s.reason,
                    options=s.options,
                    required=s.key in unanswered,
                )
                items.append(PromptGenItem(type="question", question=q, answer=s.answer))
            elif isinstance(s, DraftedStep):
                items.append(PromptGenItem(type="version", no=s.no))

        pending = PromptGenHistory.pending(steps)
        pending_q = (
            PromptGenQuestion(
                key=pending.key,
                question=pending.question,
                recommended=pending.recommended,
                reason=pending.reason,
                options=pending.options,
                required=pending.key in unanswered,
            )
            if pending is not None
            else None
        )
        last = PromptGenHistory.last_draft(steps)
        resolved_trader_id = (
            trader.id if trader is not None else (sess.trader_id if self._trader_lookup is None else None)
        )
        return PromptGenView(
            active=True,
            endpoint_id=sess.endpoint_id,
            trader_id=resolved_trader_id,
            trader_name=trader.name if trader is not None else None,
            output_lang=sess.output_lang,
            items=items,
            question=pending_q,
            current_no=last.no if last is not None else None,
            done=PromptGenHistory.is_done(steps),
            running=busy,
            failure=failure,
            versions=versions,
        )

    def cancel(self, user_id: int) -> bool:
        ev = self._running.get(user_id)
        if ev is None:
            return False
        ev.set()
        return True

    async def rollback(self, user_id: int, version_no: int) -> PromptGenView:
        await self._gate.acquire_or_throw(user_id, "PROMPT_GEN")
        try:
            sess = await self._store.get_session(user_id)
            if sess is None:
                raise BizException(ErrorCode.PROMPT_GEN_NO_SESSION)
            ok = await self._store.restore(user_id, version_no)
            if not ok:
                raise BizException(ErrorCode.PROMPT_GEN_VERSION_NOT_FOUND)
            self._failures.pop(user_id, None)
            return await self.view(user_id)
        finally:
            await self._gate.release(user_id)

    async def start(
        self,
        user_id: int,
        endpoint_id: int,
        trader_id: int | None,
        output_lang_code: str,
    ) -> SseChannel:
        output_lang = AgentLang.find(output_lang_code)
        if output_lang is None:
            raise BizException(ErrorCode.PARAM_ERROR)

        endpoint = await self._llm_factory.resolve_endpoint(user_id, endpoint_id=endpoint_id)
        if endpoint is None:
            raise BizException(ErrorCode.LLM_CONFIG_MISSING)

        await self._gate.acquire_or_throw(user_id, "PROMPT_GEN")
        try:
            lang = await self._lang_resolver.of(user_id)
            trader = await self._owned_trader(user_id, trader_id)
            kickoff = self._prompts.get(lang, "promptgen.kickoff")
            history = [LlmMessage.user(kickoff)]
            agent_system, writer_system = self._facts.build_prompts(trader, False, lang, output_lang)
            try:
                writer_client = await self._llm_factory.build_client(
                    user_id,
                    endpoint=endpoint,
                    system_prompt=writer_system,
                    tools=(),
                    web_search=False,
                )
            except Exception as exc:
                raise BizException(ErrorCode.LLM_CONFIG_INVALID) from exc

            channel = SseChannel(
                heartbeat_seconds=self.HEARTBEAT_SECONDS,
                timeout_seconds=self.TIMEOUT_SECONDS,
            )

            async def _open_and_run() -> None:
                try:
                    await self._run_round(
                        channel=channel,
                        user_id=user_id,
                        endpoint=endpoint,
                        output_lang=output_lang,
                        trader=trader,
                        history=history,
                        prev_prefix=None,
                        agent_system=agent_system,
                        writer_client=writer_client,
                        open_fn=lambda: self._store.open_session(
                            user_id,
                            endpoint_id,
                            trader.id if trader is not None else (trader_id if self._trader_lookup is None else None),
                            output_lang,
                            history,
                        ),
                    )
                finally:
                    await self._gate.release(user_id)

            asyncio.create_task(_open_and_run())
            return channel
        except Exception:
            await self._gate.release(user_id)
            raise

    async def reply(self, user_id: int, text: str | None, skip: bool) -> SseChannel:
        if not skip and (text is None or not text.strip()):
            raise BizException(ErrorCode.PARAM_ERROR)
        if not skip and text is not None and len(text) > MAX_MESSAGE_CHARS:
            raise BizException(ErrorCode.CHAT_MESSAGE_TOO_LONG)

        await self._gate.acquire_or_throw(user_id, "PROMPT_GEN")
        try:
            sess = await self._store.get_session(user_id)
            if sess is None:
                raise BizException(ErrorCode.PROMPT_GEN_NO_SESSION)
            endpoint = await self._llm_factory.resolve_endpoint(user_id, endpoint_id=sess.endpoint_id)
            if endpoint is None:
                raise BizException(ErrorCode.LLM_CONFIG_MISSING)

            trader = await self._owned_trader(user_id, sess.trader_id)
            messages, prev_prefix = decode_prompt_gen_state(sess.state)
            lang = await self._lang_resolver.of(user_id)

            if skip:
                steps = PromptGenHistory.steps(messages)
                pending = PromptGenHistory.pending(steps)
                req_keys = PromptGenFacts.required_keys(trader, PromptGenHistory.last_draft(steps) is not None)
                if pending is not None and pending.key in PromptGenHistory.missing(steps, req_keys):
                    raise BizException(ErrorCode.PARAM_ERROR)
                user_text = self._prompts.get(lang, "promptgen.skipped")
            else:
                user_text = text or ""

            history = [*messages, LlmMessage.user(user_text)]
            output_lang = AgentLang.of(sess.output_lang)
            drafted_before = PromptGenHistory.last_draft(PromptGenHistory.steps(history)) is not None
            agent_system, writer_system = self._facts.build_prompts(trader, drafted_before, lang, output_lang)
            try:
                writer_client = await self._llm_factory.build_client(
                    user_id,
                    endpoint=endpoint,
                    system_prompt=writer_system,
                    tools=(),
                    web_search=False,
                )
            except Exception as exc:
                raise BizException(ErrorCode.LLM_CONFIG_INVALID) from exc

            channel = SseChannel(
                heartbeat_seconds=self.HEARTBEAT_SECONDS,
                timeout_seconds=self.TIMEOUT_SECONDS,
            )

            async def _run() -> None:
                try:
                    await self._run_round(
                        channel=channel,
                        user_id=user_id,
                        endpoint=endpoint,
                        output_lang=output_lang,
                        trader=trader,
                        history=history,
                        prev_prefix=prev_prefix,
                        agent_system=agent_system,
                        writer_client=writer_client,
                        open_fn=lambda: self._store.save_state(user_id, history, prev_prefix),
                    )
                finally:
                    await self._gate.release(user_id)

            asyncio.create_task(_run())
            return channel
        except Exception:
            await self._gate.release(user_id)
            raise

    async def _run_round(
        self,
        *,
        channel: SseChannel,
        user_id: int,
        endpoint: Any,
        output_lang: AgentLang,
        trader: AiTraderRecord | None,
        history: list[LlmMessage],
        prev_prefix: str | None,
        agent_system: str,
        writer_client: LlmClientProtocol,
        open_fn: Callable[[], Any],
    ) -> None:
        lang = await self._lang_resolver.of(user_id)
        cancel = asyncio.Event()
        self._running[user_id] = cancel
        self._failures.pop(user_id, None)
        failure: str | None = None
        live_messages: list[LlmMessage] = list(history)
        asked = False
        staged: DraftedStep | None = None
        prefix = prev_prefix

        try:
            res = open_fn()
            if asyncio.iscoroutine(res):
                await res

            async def _stream_writer(msgs: Sequence[LlmMessage]) -> str | None:
                out_parts: list[str] = []
                async for chunk in writer_client.stream(msgs, cancel_event=cancel):
                    if cancel.is_set():
                        return None
                    if chunk.text:
                        out_parts.append(chunk.text)
                        channel.send("draft", {"text": chunk.text})
                return None if cancel.is_set() else "".join(out_parts)

            async def _trader_play_stats() -> str:
                if trader is None:
                    return dumps_json({"hasTrader": False})
                if self._play_stats_fn is not None:
                    val = self._play_stats_fn(trader, lang)
                    if asyncio.iscoroutine(val):
                        val = await val
                    if val:
                        return str(val)
                return self._prompts.get(lang, "promptgen.noPlayStats")

            async def _ask_user(
                key: str = "",
                question: str = "",
                recommended: str = "",
                reason: str = "",
                options: list[str] | None = None,
            ) -> str:
                nonlocal asked
                if asked:
                    return dumps_json({"shown": False, "message": self._prompts.get(lang, "promptgen.askOnePerTurn")})
                steps = PromptGenHistory.steps(live_messages)
                req_keys = PromptGenFacts.required_keys(trader, PromptGenHistory.last_draft(steps) is not None)
                missing_req = PromptGenHistory.missing(steps, req_keys)
                norm_k = PromptGenHistory.norm_key(key)
                if norm_k not in missing_req and PromptGenHistory.asks_since_draft(steps) >= MAX_ASKS:
                    return dumps_json(
                        {
                            "shown": False,
                            "message": self._prompts.get(lang, "promptgen.askLimit", {"max": MAX_ASKS}),
                        }
                    )
                asked = True
                return dumps_json({"shown": True, "message": self._prompts.get(lang, "promptgen.askShown")})

            async def _write_draft(brief: str = "", finalVersion: bool = False) -> str:  # noqa: N803
                nonlocal staged
                if asked:
                    return dumps_json(
                        {"written": False, "message": self._prompts.get(lang, "promptgen.draftAfterAsk")}
                    )
                steps = PromptGenHistory.steps(live_messages)
                req_keys = PromptGenFacts.required_keys(trader, PromptGenHistory.last_draft(steps) is not None)
                missing = PromptGenHistory.missing(steps, req_keys)
                if missing:
                    return dumps_json(
                        {
                            "written": False,
                            "message": self._prompts.get(
                                lang, "promptgen.requiredMissing", {"keys": ", ".join(missing)}
                            ),
                        }
                    )
                if staged is not None:
                    return dumps_json({"written": False, "message": self._prompts.get(lang, "promptgen.draftOnce")})

                last = PromptGenHistory.last_draft(steps)
                qa = PromptGenHistory.transcript(steps, self._prompts.get(lang, "promptgen.userNote"))
                writer_input = LlmMessage.user(
                    self._prompts.get(
                        lang,
                        "promptgen.writerInput",
                        {
                            "qa": qa if qa else self._prompts.get(lang, "promptgen.noQa"),
                            "brief": brief or "",
                            "previous": last.body if last is not None else self._prompts.get(lang, "promptgen.noPrevious"),
                        },
                    )
                )

                channel.send("status", {"stage": "writing"})
                raw = await _stream_writer([writer_input])
                draft = None if raw is None else split_draft(raw)
                if draft is not None and len(draft.body) > MAX_CUSTOM_PROMPT:
                    channel.send("status", {"stage": "writing"})
                    shrink_msg = LlmMessage.user(
                        self._prompts.get(
                            lang,
                            "promptgen.shrink",
                            {"max": MAX_CUSTOM_PROMPT, "mark": NOTES_MARK},
                        )
                    )
                    raw = await _stream_writer([writer_input, LlmMessage.assistant(raw or ""), shrink_msg])
                    draft = None if raw is None else split_draft(raw)

                if draft is None:
                    return dumps_json(
                        {"written": False, "message": self._prompts.get(lang, "promptgen.writeCancelled")}
                    )
                if not draft.body.strip():
                    return dumps_json({"written": False, "message": self._prompts.get(lang, "promptgen.emptyDraft")})
                if len(draft.body) > MAX_CUSTOM_PROMPT:
                    truncated_note = self._prompts.get(lang, "promptgen.truncatedNote", {"max": MAX_CUSTOM_PROMPT})
                    draft = DraftParts(
                        body=draft.body[:MAX_CUSTOM_PROMPT],
                        notes=f"{draft.notes}\n{truncated_note}".strip(),
                    )

                next_version_no = await self._store.next_no(user_id)
                staged = DraftedStep(
                    no=next_version_no,
                    body=draft.body,
                    notes=draft.notes,
                    final_version=bool(finalVersion),
                )
                return dumps_json(
                    {
                        "no": staged.no,
                        "finalVersion": staged.final_version,
                        "body": staged.body,
                        "notes": staged.notes,
                    }
                )

            tools: list[ToolDef] = []
            if self._extra_tools_fn is not None:
                tools.extend(self._extra_tools_fn(user_id, trader, lang))
            tools.extend(
                [
                    ToolDef(
                        name="trader_play_stats",
                        description=self._prompts.get(lang, "tool.trader_play_stats"),
                        parameters={"type": "object", "properties": {}},
                        handler=_trader_play_stats,
                    ),
                    ToolDef(
                        name=ASK_USER,
                        description=self._prompts.get(lang, "tool.ask_user"),
                        parameters={
                            "type": "object",
                            "properties": {
                                "key": {"type": "string"},
                                "question": {"type": "string"},
                                "recommended": {"type": "string"},
                                "reason": {"type": "string"},
                                "options": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["key", "question", "recommended", "reason", "options"],
                        },
                        handler=_ask_user,
                        serial=True,
                    ),
                    ToolDef(
                        name=WRITE_DRAFT,
                        description=self._prompts.get(lang, "tool.write_draft"),
                        parameters={
                            "type": "object",
                            "properties": {
                                "brief": {"type": "string"},
                                "finalVersion": {"type": "boolean"},
                            },
                            "required": ["brief", "finalVersion"],
                        },
                        handler=_write_draft,
                        serial=True,
                    ),
                ]
            )

            agent_client: LlmClientProtocol = await self._llm_factory.build_client(
                user_id,
                endpoint=endpoint,
                system_prompt=agent_system,
                tools=tools,
                web_search=False,
            )

            if agent_client.fingerprint != prefix:
                live_messages = [m.without_opaque() if m.role == "assistant" else m for m in live_messages]
                prefix = agent_client.fingerprint

            async def _on_message(msg: LlmMessage) -> None:
                nonlocal staged
                live_messages.append(msg)
                if msg.role == "assistant":
                    reads = [tc for tc in msg.tool_calls if tc.name not in (ASK_USER, WRITE_DRAFT)]
                    if reads:
                        channel.send("status", {"stage": "reading"})
                        channel.send(
                            "tool_calls",
                            {
                                "calls": [
                                    {"name": tc.name, "args": tc.parsed_args()}
                                    for tc in reads
                                ]
                            },
                        )
                elif msg.role == "tool":
                    if staged is not None:
                        await self._store.save_version(user_id, staged, output_lang, live_messages)
                        channel.send(
                            "version",
                            {
                                "no": staged.no,
                                "body": staged.body,
                                "notes": staged.notes,
                                "finalVersion": staged.final_version,
                            },
                        )
                        staged = None
                    if not asked:
                        channel.send("status", {"stage": "thinking"})

            channel.send("status", {"stage": "thinking"})
            opts = ReactLoopOptions(
                max_calls=self.RUN_CALL_LIMIT,
                streaming=True,
                cancel_event=cancel,
                serial_tools=frozenset({ASK_USER, WRITE_DRAFT}),
                stop_when=lambda: asked,
                on_token=lambda chunk: channel.send("text", {"text": chunk}),
                on_message=_on_message,
                not_executed_text=self._prompts.get(lang, "llm.callLimit.notExecuted"),
                last_call_notice=self._prompts.get(lang, "llm.callLimit.lastCall"),
            )
            await self._react_loop.run(agent_client, list(live_messages), opts)
            await self._store.save_state(user_id, PromptGenHistory.trim_dangling(live_messages), prefix)
        except Exception as exc:
            logger.error("[PromptGen] round failed userId=%s: %s", user_id, exc)
            failure = str(exc) or self._prompts.get(lang, "llm.error.fallback")
            self._failures[user_id] = failure
            await self._store.save_state(user_id, PromptGenHistory.trim_dangling(live_messages), prefix)
        finally:
            self._running.pop(user_id, None)

        if not channel.is_closed:
            if failure is None:
                channel.send("done", {})
            else:
                channel.send("error", {"message": failure})
            channel.complete()


def create_prompt_gen_router(service: PromptGenService | None = None) -> APIRouter:
    router = APIRouter(prefix="/api/ai/prompt-gen", tags=["Prompt Generator"])

    def _resolve(request: Request) -> PromptGenService:
        if service is not None:
            return service
        svc = getattr(request.app.state, "prompt_gen_service", None)
        if svc is None:
            raise RuntimeError("app.state.prompt_gen_service is not configured")
        return svc

    @router.get("/session")
    async def session(
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[PromptGenView]:
        return Result.ok(await _resolve(request).view(user_id))

    @router.post("/start")
    async def start(
        body: PromptGenStartRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> StreamingResponse:
        channel = await _resolve(request).start(user_id, body.endpoint_id, body.trader_id, body.output_lang)
        return channel.to_streaming_response()

    @router.post("/reply")
    async def reply(
        body: PromptGenReplyRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> StreamingResponse:
        channel = await _resolve(request).reply(user_id, body.text, bool(body.skip))
        return channel.to_streaming_response()

    @router.post("/rollback")
    async def rollback(
        body: PromptGenRollbackRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[PromptGenView]:
        return Result.ok(await _resolve(request).rollback(user_id, body.no))

    @router.post("/cancel")
    async def cancel(
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[bool]:
        return Result.ok(_resolve(request).cancel(user_id))

    return router


router = create_prompt_gen_router()
