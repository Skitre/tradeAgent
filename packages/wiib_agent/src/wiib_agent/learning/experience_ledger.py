"""Deterministic Experience Ledger Engine (`ExperienceLedger`, `ExperienceOpParser`, repositories).

Books trade outcomes into `ai_trader_experience_trade` (unique per `(experience_id, position_id)`),
and deterministically computes promotion, demotion, idle retirement, capacity caps, and memory
rendering (`RULE` + `GAP` with `broken >= 2`).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any, Protocol

from wiib_agent.devices.protocols import (
    PLAY_TYPES,
    PromptCatalogProtocol,
    get_default_prompt_catalog,
    utc_now,
)
from wiib_agent.trader.models import AiTraderRecord
from wiib_agent.trader.store import TraderRepository
from wiib_common.db import Database
from wiib_common.enums import AgentLang
from wiib_common.schemas import CamelModel

logger = logging.getLogger(__name__)

KIND_GAP = "GAP"
KIND_HYPOTHESIS = "HYPOTHESIS"
KIND_RULE = "RULE"
KIND_FINDING = "FINDING"

SLOT_ENTRY = "ENTRY"
SLOT_RISK = "RISK"
SLOT_EXEC = "EXEC"
SLOT_FAIL_DEF = "FAIL_DEF"
SLOT_FAIL_HANDLE = "FAIL_HANDLE"
SLOT_PROFIT_HANDLE = "PROFIT_HANDLE"

DIR_OPPORTUNITY = "OPPORTUNITY"
DIR_RESTRICTION = "RESTRICTION"
DIR_EXECUTION = "EXECUTION"

EXP_STATUS_ACTIVE = "ACTIVE"
EXP_STATUS_RETIRED = "RETIRED"

MARK_UNDER = "UNDER"
MARK_KEPT = "KEPT"
MARK_BROKEN = "BROKEN"
MARK_MISCITED = "MISCITED"

ADD_SLOTS: frozenset[str] = frozenset({SLOT_ENTRY, SLOT_RISK, SLOT_EXEC})
PROMOTE_SLOTS: frozenset[str] = frozenset({SLOT_ENTRY, SLOT_RISK})


@dataclass
class ExperienceRecord:
    id: int = 0
    trader_id: int = 0
    round_no: int = 1
    play_type: str | None = None
    kind: str = KIND_HYPOTHESIS
    slot: str = SLOT_ENTRY
    direction: str = DIR_OPPORTUNITY
    text: str = ""
    evidence: str | None = None
    cited_open: int = 0
    cited_hold: int = 0
    status: str = EXP_STATUS_ACTIVE
    segment_no: int = 0
    idle_reviews: int = 0
    pinned: bool = False
    source_id: int | None = None
    created_review_id: int | None = None
    retired_review_id: int | None = None
    retire_reason: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)


@dataclass
class ExperienceTradeRecord:
    id: int = 0
    experience_id: int = 0
    position_id: int = 0
    review_id: int = 0
    mark: str = MARK_UNDER
    net: Decimal = Decimal("0")
    closed_day: date = field(default_factory=date.today)
    open_round_from: int | None = None
    open_round_to: int | None = None
    segment_no: int = 0
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True)
class PeriodTrade:
    net: Decimal
    closed_day: date
    open_round_from: int | None = None
    open_round_to: int | None = None


@dataclass(frozen=True)
class TradeMark:
    mark: str
    position_id: int


@dataclass(frozen=True)
class ClassifyOp:
    id: int
    marks: tuple[TradeMark, ...]


@dataclass(frozen=True)
class AddOp:
    play_type: str | None
    slot: str
    direction: str
    text: str
    evidence: str
    marks: tuple[TradeMark, ...] = ()
    source_id: int | None = None


@dataclass(frozen=True)
class FindingOp:
    text: str
    evidence: str


@dataclass(frozen=True)
class DeleteOp:
    id: int
    reason: str


LedgerOp = ClassifyOp | AddOp | FindingOp | DeleteOp


@dataclass(frozen=True)
class AppliedResult:
    applied: int
    dropped: int


class ExperienceTally(CamelModel):
    under: int = 0
    wins: int = 0
    losses: int = 0
    net: Decimal = Decimal("0")
    days: int = 0
    segment_under: int = 0
    segment_net: Decimal = Decimal("0")
    segment_days: int = 0
    kept: int = 0
    broken: int = 0
    miscited: int = 0


class ChangeKind(StrEnum):
    PROMOTED = "PROMOTED"
    DEMOTED = "DEMOTED"
    RETIRED = "RETIRED"


@dataclass(frozen=True)
class LedgerChange:
    kind: ChangeKind
    entry: ExperienceRecord
    tally: ExperienceTally


@dataclass(frozen=True)
class ReviewParsed:
    ops: list[LedgerOp]
    no_updates: bool


# ==================== ExperienceOpParser ====================


class ExperienceOpParser:
    """Parses bilingual ZH/EN review update ops (`NEW`/`ADD`, `FINDING`, `DELETE`, `#id`) and debrief classifications."""

    _SEP = re.compile(r"\s*[｜|]\s*")
    _BULLET = re.compile(r"^(?:[-*]\s+|\d+\.\s+)")
    _ID_LINE = re.compile(r"^#(\d{1,18})(?!\d)\s*(\S.*)$")
    _EXP_ID = re.compile(r"^#(\d{1,18})$")
    _POS_SEP = re.compile(r"[、,，\s]+")
    _POS = re.compile(r"^\[?(\d{1,18})\]?$")

    def __init__(self, prompts: PromptCatalogProtocol | None = None) -> None:
        self._prompts = prompts or get_default_prompt_catalog()

    def parse(self, output: str, lang: AgentLang) -> ReviewParsed:
        mark = self._prompts.get(lang, "reviewer.mark.updates")
        idx = output.rfind(mark)
        if idx < 0:
            return ReviewParsed(ops=[], no_updates=False)
        text = output[idx + len(mark) :]
        words = self._words(lang)
        return ReviewParsed(ops=self._parse_ops(text, words), no_updates=self._has_no_updates(text, words))

    def parse_ops(self, text: str, lang: AgentLang) -> list[LedgerOp]:
        return self._parse_ops(text, self._words(lang))

    def debrief_classifies(self, text: str) -> list[ClassifyOp] | None:
        for lang in (AgentLang.ZH, AgentLang.EN):
            mark = self._prompts.get(lang, "debrief.mark.classify")
            idx = text.rfind(mark)
            if idx >= 0:
                ops = self._parse_ops(text[idx + len(mark) :], self._words(lang))
                return [op for op in ops if isinstance(op, ClassifyOp)]
        return None

    def debrief_body(self, text: str) -> str:
        body = text
        for lang in (AgentLang.ZH, AgentLang.EN):
            mark = self._prompts.get(lang, "debrief.mark.classify")
            idx = body.rfind(mark)
            if idx >= 0:
                body = body[:idx]
        body = body.strip()
        for lang in (AgentLang.ZH, AgentLang.EN):
            mark = self._prompts.get(lang, "debrief.mark.body")
            if body.startswith(mark):
                body = body[len(mark) :].strip()
        return body

    def _words(self, lang: AgentLang) -> dict[str, Any]:
        p = self._prompts

        def k(s: str) -> str:
            return s.strip().lower()

        add_words = {k(p.get(lang, "reviewer.op.add"))}
        if lang == AgentLang.EN:
            add_words.add("new")
        slots = {
            k(p.get(lang, "reviewer.op.slot.entry")): SLOT_ENTRY,
            k(p.get(lang, "reviewer.op.slot.failDef")): SLOT_FAIL_DEF,
            k(p.get(lang, "reviewer.op.slot.failHandle")): SLOT_FAIL_HANDLE,
            k(p.get(lang, "reviewer.op.slot.profitHandle")): SLOT_PROFIT_HANDLE,
            k(p.get(lang, "reviewer.op.slot.risk")): SLOT_RISK,
            k(p.get(lang, "reviewer.op.slot.exec")): SLOT_EXEC,
            "exec": SLOT_EXEC,
        }
        dirs = {
            k(p.get(lang, "reviewer.op.dir.opportunity")): DIR_OPPORTUNITY,
            k(p.get(lang, "reviewer.op.dir.restriction")): DIR_RESTRICTION,
            k(p.get(lang, "reviewer.op.dir.execution")): DIR_EXECUTION,
        }
        marks = {
            k(p.get(lang, "reviewer.op.under")): MARK_UNDER,
            k(p.get(lang, "reviewer.op.kept")): MARK_KEPT,
            k(p.get(lang, "reviewer.op.broken")): MARK_BROKEN,
            k(p.get(lang, "reviewer.op.miscited")): MARK_MISCITED,
        }
        return {
            "add": add_words,
            "finding": k(p.get(lang, "reviewer.op.finding")),
            "delete": k(p.get(lang, "reviewer.op.delete")),
            "no_updates": k(p.get(lang, "reviewer.op.noUpdates")),
            "general": k(p.get(lang, "reviewer.op.general")),
            "none": k(p.get(lang, "reviewer.op.none")),
            "source": k(p.get(lang, "reviewer.op.source")),
            "marks": marks,
            "slots": slots,
            "dirs": dirs,
        }

    @classmethod
    def _clean(cls, raw: str) -> str:
        return cls._BULLET.sub("", raw.replace("\u3000", " ").strip()).strip()

    def _has_no_updates(self, text: str, w: dict[str, Any]) -> bool:
        return any(self._clean(raw).lower() == w["no_updates"] for raw in text.splitlines())

    def _parse_ops(self, text: str, w: dict[str, Any]) -> list[LedgerOp]:
        ops: list[LedgerOp] = []
        for raw in text.splitlines():
            line = self._clean(raw)
            if not line:
                continue
            parts = self._SEP.split(line)
            if not parts:
                continue
            head = parts[0].strip()
            m = self._ID_LINE.match(head)
            if m:
                c = self._parse_classify(int(m.group(1)), m.group(2), parts, w)
                if c is not None:
                    ops.append(c)
                continue
            tokens = head.split()
            if not tokens:
                continue
            first = tokens[0].lower()
            if first in w["add"]:
                a = self._parse_add(tokens, parts, w)
                if a is not None:
                    ops.append(a)
            elif first == w["finding"] and len(parts) >= 2:
                evidence = " ｜ ".join(p.strip() for p in parts[2:]) if len(parts) > 2 else ""
                ops.append(FindingOp(text=parts[1].strip(), evidence=evidence))
            elif first == w["delete"] and len(tokens) >= 2 and len(parts) >= 2:
                dm = self._EXP_ID.match(tokens[1])
                if dm:
                    ops.append(DeleteOp(id=int(dm.group(1)), reason=parts[1].strip()))
        return ops

    def _parse_classify(
        self, exp_id: int, first: str, parts: list[str], w: dict[str, Any]
    ) -> ClassifyOp | None:
        segments = [first.strip(), *(p.strip() for p in parts[1:])]
        marks: list[TradeMark] = []
        seen: set[int] = set()
        none_seen = False
        marked = False
        note_seen = False

        for seg_str in segments:
            if seg_str.lower() == w["none"]:
                if note_seen or none_seen or marks:
                    return None
                none_seen = True
                continue
            seg = self._parse_segment(seg_str, w)
            if seg is None:
                note_seen = True
                continue
            if note_seen or (none_seen and seg[1]):
                return None
            marked = True
            for pid in seg[1]:
                if pid in seen:
                    return None
                seen.add(pid)
                marks.append(TradeMark(mark=seg[0], position_id=pid))

        if not none_seen and not marked:
            return None
        return ClassifyOp(id=exp_id, marks=tuple(marks))

    def _parse_add(self, tokens: list[str], parts: list[str], w: dict[str, Any]) -> AddOp | None:
        if len(tokens) < 4 or len(parts) < 3:
            return None
        play = None if tokens[1].lower() == w["general"] else tokens[1].upper()
        slot = w["slots"].get(tokens[2].lower())
        direction = w["dirs"].get(tokens[3].lower())
        if slot is None or direction is None:
            return None

        marks: list[TradeMark] = []
        seen: set[int] = set()
        source_id: int | None = None
        for extra in parts[3:]:
            s = extra.strip()
            seg = self._parse_segment(s, w)
            src = self._parse_source(s, w)
            if seg is not None:
                for pid in seg[1]:
                    if pid in seen:
                        return None
                    seen.add(pid)
                    marks.append(TradeMark(mark=seg[0], position_id=pid))
            elif src is not None:
                source_id = src

        return AddOp(
            play_type=play,
            slot=slot,
            direction=direction,
            text=parts[1].strip(),
            evidence=parts[2].strip(),
            marks=tuple(marks),
            source_id=source_id,
        )

    def _parse_segment(self, s: str, w: dict[str, Any]) -> tuple[str, list[int]] | None:
        lower = s.lower()
        for word, mark_const in w["marks"].items():
            if lower.startswith(word):
                rest = s[len(word) :].strip()
                if rest.lower() == w["none"]:
                    return mark_const, []
                ids = self._parse_positions(rest)
                return None if ids is None else (mark_const, ids)
        return None

    def _parse_source(self, s: str, w: dict[str, Any]) -> int | None:
        src_word = w["source"]
        if not s.lower().startswith(src_word):
            return None
        m = self._EXP_ID.match(s[len(src_word) :].strip())
        return int(m.group(1)) if m else None

    @classmethod
    def _parse_positions(cls, text: str) -> list[int] | None:
        t = text.strip()
        if not t:
            return None
        ids: list[int] = []
        for tok in cls._POS_SEP.split(t):
            if not tok:
                continue
            m = cls._POS.match(tok)
            if not m:
                return None
            val = int(m.group(1))
            if val not in ids:
                ids.append(val)
        return ids if ids else None


# ==================== Repository Layer ====================


class ExperienceRepository(Protocol):
    async def list_experiences(
        self, trader_id: int, round_no: int, *, status: str | None = None, limit: int | None = None
    ) -> list[ExperienceRecord]: ...
    async def get_experience(self, exp_id: int) -> ExperienceRecord | None: ...
    async def insert_experience(self, entry: ExperienceRecord) -> int: ...
    async def update_experience_fields(self, exp_id: int, fields: dict[str, Any]) -> None: ...
    async def bump_citation(self, exp_id: int, column: str) -> None: ...
    async def delete_experience(self, exp_id: int) -> None: ...
    async def delete_experiences(self, trader_id: int, *, up_to_round: int | None = None) -> None: ...
    async def list_trades(self, experience_ids: Collection[int]) -> list[ExperienceTradeRecord]: ...
    async def insert_trade_ignore(self, row: ExperienceTradeRecord) -> bool: ...


class InMemoryExperienceRepository:
    """In-memory repository enforcing unique `(experience_id, position_id)` on trade rows."""

    def __init__(self) -> None:
        self.experiences: dict[int, ExperienceRecord] = {}
        self.trades: list[ExperienceTradeRecord] = []
        self._exp_seq = 0
        self._trade_seq = 0

    async def list_experiences(
        self, trader_id: int, round_no: int, *, status: str | None = None, limit: int | None = None
    ) -> list[ExperienceRecord]:
        items = [
            e
            for e in self.experiences.values()
            if e.trader_id == trader_id
            and e.round_no == round_no
            and (status is None or e.status == status)
        ]
        if status == EXP_STATUS_RETIRED and limit is not None:
            items.sort(key=lambda e: e.id, reverse=True)
            return items[:limit]
        items.sort(key=lambda e: e.id)
        return items[:limit] if limit is not None else items

    async def get_experience(self, exp_id: int) -> ExperienceRecord | None:
        return self.experiences.get(exp_id)

    async def insert_experience(self, entry: ExperienceRecord) -> int:
        self._exp_seq += 1
        entry.id = self._exp_seq
        self.experiences[entry.id] = entry
        return entry.id

    async def update_experience_fields(self, exp_id: int, fields: dict[str, Any]) -> None:
        e = self.experiences.get(exp_id)
        if e is None:
            return
        for k, v in fields.items():
            setattr(e, k, v)
        e.updated_at = utc_now()

    async def bump_citation(self, exp_id: int, column: str) -> None:
        e = self.experiences.get(exp_id)
        if e is None:
            return
        if column == "cited_open":
            e.cited_open += 1
        elif column == "cited_hold":
            e.cited_hold += 1
        e.updated_at = utc_now()

    async def delete_experience(self, exp_id: int) -> None:
        self.experiences.pop(exp_id, None)
        self.trades = [t for t in self.trades if t.experience_id != exp_id]

    async def delete_experiences(self, trader_id: int, *, up_to_round: int | None = None) -> None:
        to_del = {
            e.id
            for e in self.experiences.values()
            if e.trader_id == trader_id and (up_to_round is None or e.round_no <= up_to_round)
        }
        for eid in to_del:
            self.experiences.pop(eid, None)
        self.trades = [t for t in self.trades if t.experience_id not in to_del]

    async def list_trades(self, experience_ids: Collection[int]) -> list[ExperienceTradeRecord]:
        id_set = set(experience_ids)
        return [t for t in self.trades if t.experience_id in id_set]

    async def insert_trade_ignore(self, row: ExperienceTradeRecord) -> bool:
        for existing in self.trades:
            if existing.experience_id == row.experience_id and existing.position_id == row.position_id:
                return False
        self._trade_seq += 1
        row.id = self._trade_seq
        self.trades.append(row)
        return True


class PgExperienceRepository:
    """PostgreSQL repository for `ai_trader_experience` and `ai_trader_experience_trade`."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _row_to_exp(r: Any) -> ExperienceRecord:
        return ExperienceRecord(
            id=int(r["id"]),
            trader_id=int(r["trader_id"]),
            round_no=int(r["round_no"]),
            play_type=r["play_type"],
            kind=r["kind"],
            slot=r["slot"],
            direction=r["direction"],
            text=r["text"],
            evidence=r["evidence"],
            cited_open=int(r["cited_open"] or 0),
            cited_hold=int(r["cited_hold"] or 0),
            status=r["status"],
            segment_no=int(r["segment_no"] or 0),
            idle_reviews=int(r["idle_reviews"] or 0),
            pinned=bool(r["pinned"]),
            source_id=int(r["source_id"]) if r["source_id"] is not None else None,
            created_review_id=int(r["created_review_id"]) if r["created_review_id"] is not None else None,
            retired_review_id=int(r["retired_review_id"]) if r["retired_review_id"] is not None else None,
            retire_reason=r["retire_reason"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    @staticmethod
    def _row_to_trade(r: Any) -> ExperienceTradeRecord:
        return ExperienceTradeRecord(
            id=int(r["id"]),
            experience_id=int(r["experience_id"]),
            position_id=int(r["position_id"]),
            review_id=int(r["review_id"]),
            mark=r["mark"],
            net=Decimal(str(r["net"])),
            closed_day=r["closed_day"],
            open_round_from=int(r["open_round_from"]) if r["open_round_from"] is not None else None,
            open_round_to=int(r["open_round_to"]) if r["open_round_to"] is not None else None,
            segment_no=int(r["segment_no"] or 0),
            created_at=r["created_at"],
        )

    async def list_experiences(
        self, trader_id: int, round_no: int, *, status: str | None = None, limit: int | None = None
    ) -> list[ExperienceRecord]:
        conds = ["trader_id = $1", "round_no = $2"]
        args: list[Any] = [trader_id, round_no]
        if status is not None:
            conds.append("status = $3")
            args.append(status)
        order = "id DESC" if (status == EXP_STATUS_RETIRED and limit is not None) else "id ASC"
        lim_sql = f" LIMIT {int(limit)}" if limit is not None else ""
        rows = await self._db.fetch(
            f"SELECT * FROM ai_trader_experience WHERE {' AND '.join(conds)} ORDER BY {order}{lim_sql}",
            *args,
        )
        return [self._row_to_exp(r) for r in rows]

    async def get_experience(self, exp_id: int) -> ExperienceRecord | None:
        row = await self._db.fetchrow("SELECT * FROM ai_trader_experience WHERE id = $1", exp_id)
        return self._row_to_exp(row) if row is not None else None

    async def insert_experience(self, entry: ExperienceRecord) -> int:
        new_id = await self._db.fetchval(
            """
            INSERT INTO ai_trader_experience (
                trader_id, round_no, play_type, kind, slot, direction, text, evidence,
                cited_open, cited_hold, status, segment_no, idle_reviews, pinned,
                source_id, created_review_id, retired_review_id, retire_reason
            ) VALUES (
                $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18
            ) RETURNING id
            """,
            entry.trader_id,
            entry.round_no,
            entry.play_type,
            entry.kind,
            entry.slot,
            entry.direction,
            entry.text,
            entry.evidence,
            entry.cited_open,
            entry.cited_hold,
            entry.status,
            entry.segment_no,
            entry.idle_reviews,
            entry.pinned,
            entry.source_id,
            entry.created_review_id,
            entry.retired_review_id,
            entry.retire_reason,
        )
        entry.id = int(new_id)
        return entry.id

    async def update_experience_fields(self, exp_id: int, fields: dict[str, Any]) -> None:
        sets: list[str] = []
        args: list[Any] = []
        for i, (col, val) in enumerate(fields.items(), start=1):
            sets.append(f"{col} = ${i}")
            args.append(val)
        sets.append("updated_at = CURRENT_TIMESTAMP")
        args.append(exp_id)
        await self._db.execute(
            f"UPDATE ai_trader_experience SET {', '.join(sets)} WHERE id = ${len(args)}",
            *args,
        )

    async def bump_citation(self, exp_id: int, column: str) -> None:
        if column not in ("cited_open", "cited_hold"):
            return
        await self._db.execute(
            f"UPDATE ai_trader_experience SET {column} = {column} + 1, updated_at = CURRENT_TIMESTAMP WHERE id = $1",
            exp_id,
        )

    async def delete_experience(self, exp_id: int) -> None:
        await self._db.execute("DELETE FROM ai_trader_experience_trade WHERE experience_id = $1", exp_id)
        await self._db.execute("DELETE FROM ai_trader_experience WHERE id = $1", exp_id)

    async def delete_experiences(self, trader_id: int, *, up_to_round: int | None = None) -> None:
        if up_to_round is None:
            rows = await self._db.fetch("SELECT id FROM ai_trader_experience WHERE trader_id = $1", trader_id)
        else:
            rows = await self._db.fetch(
                "SELECT id FROM ai_trader_experience WHERE trader_id = $1 AND round_no <= $2",
                trader_id,
                up_to_round,
            )
        ids = [int(r["id"]) for r in rows]
        if not ids:
            return
        await self._db.execute("DELETE FROM ai_trader_experience_trade WHERE experience_id = ANY($1::bigint[])", ids)
        await self._db.execute("DELETE FROM ai_trader_experience WHERE id = ANY($1::bigint[])", ids)

    async def list_trades(self, experience_ids: Collection[int]) -> list[ExperienceTradeRecord]:
        if not experience_ids:
            return []
        rows = await self._db.fetch(
            "SELECT * FROM ai_trader_experience_trade WHERE experience_id = ANY($1::bigint[])",
            list(experience_ids),
        )
        return [self._row_to_trade(r) for r in rows]

    async def insert_trade_ignore(self, row: ExperienceTradeRecord) -> bool:
        status_str = await self._db.execute(
            """
            INSERT INTO ai_trader_experience_trade (
                experience_id, position_id, review_id, mark, net, closed_day,
                open_round_from, open_round_to, segment_no
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
            ON CONFLICT (experience_id, position_id) DO NOTHING
            """,
            row.experience_id,
            row.position_id,
            row.review_id,
            row.mark,
            row.net,
            row.closed_day,
            row.open_round_from,
            row.open_round_to,
            row.segment_no,
        )
        try:
            return int(status_str.split()[-1]) > 0
        except Exception:
            return False


# ==================== ExperienceLedger Engine ====================


class ExperienceLedger:
    """Deterministic Experience Ledger enforcing promotion, demotion, retirement, caps & memory rendering."""

    PROMOTE_TRADES = 5
    PROMOTE_DAYS = 3
    DEMOTE_TRADES = 5
    IDLE_RETIRE = 10
    GAP_SHOWN_BROKEN = 2
    RETIRED_SHOWN = 10

    MAX_ACTIVE = 10
    MAX_PER_PLAY_TYPE = 3
    MAX_RESTRICTION = 2
    MAX_FINDINGS = 5

    def __init__(
        self,
        exp_repo: ExperienceRepository,
        trader_repo: TraderRepository,
        prompts: PromptCatalogProtocol | None = None,
        *,
        max_active: int = MAX_ACTIVE,
        max_per_play_type: int = MAX_PER_PLAY_TYPE,
        max_restriction: int = MAX_RESTRICTION,
        max_findings: int = MAX_FINDINGS,
    ) -> None:
        self._exp_repo = exp_repo
        self._trader_repo = trader_repo
        self._prompts = prompts or get_default_prompt_catalog()
        self._max_active = max_active
        self._max_per_play_type = max_per_play_type
        self._max_restriction = max_restriction
        self._max_findings = max_findings

    # ---- Queries ----

    async def active(self, trader_id: int, round_no: int) -> list[ExperienceRecord]:
        return await self._exp_repo.list_experiences(trader_id, round_no, status=EXP_STATUS_ACTIVE)

    async def all(self, trader_id: int, round_no: int) -> list[ExperienceRecord]:
        return await self._exp_repo.list_experiences(trader_id, round_no)

    async def retired(self, trader_id: int, round_no: int) -> list[ExperienceRecord]:
        return await self._exp_repo.list_experiences(
            trader_id, round_no, status=EXP_STATUS_RETIRED, limit=self.RETIRED_SHOWN
        )

    async def owned(self, trader_id: int, exp_id: int) -> ExperienceRecord | None:
        e = await self._exp_repo.get_experience(exp_id)
        return e if (e is not None and e.trader_id == trader_id) else None

    async def tallies(
        self,
        entries: Sequence[ExperienceRecord],
        preloaded_rows: Sequence[ExperienceTradeRecord] | None = None,
    ) -> dict[int, ExperienceTally]:
        if not entries:
            return {}
        trader_id = entries[0].trader_id
        stale = await self._trader_repo.list_stale_position_ids(trader_id)
        rows = (
            list(preloaded_rows)
            if preloaded_rows is not None
            else await self._exp_repo.list_trades([e.id for e in entries])
        )
        by_entry: dict[int, list[ExperienceTradeRecord]] = {}
        for r in rows:
            if r.position_id not in stale:
                by_entry.setdefault(r.experience_id, []).append(r)
        return {e.id: self.compute_tally(e.segment_no, by_entry.get(e.id, [])) for e in entries}

    @classmethod
    def compute_tally(cls, segment_no: int, rows: Sequence[ExperienceTradeRecord]) -> ExperienceTally:
        under = [r for r in rows if r.mark == MARK_UNDER]
        current = [r for r in under if r.segment_no == segment_no]
        rounds = cls.gap_rounds(rows)
        broken = sum(1 for b in rounds if b)
        return ExperienceTally(
            under=len(under),
            wins=sum(1 for r in under if r.net > 0),
            losses=sum(1 for r in under if r.net < 0),
            net=sum((r.net for r in under), Decimal("0")),
            days=len({r.closed_day for r in under}),
            segment_under=len(current),
            segment_net=sum((r.net for r in current), Decimal("0")),
            segment_days=len({r.closed_day for r in current}),
            kept=len(rounds) - broken,
            broken=broken,
            miscited=sum(1 for r in rows if r.mark == MARK_MISCITED),
        )

    @staticmethod
    def gap_rounds(rows: Sequence[ExperienceTradeRecord]) -> list[bool]:
        """Group KEPT/BROKEN trades by overlapping opening round intervals; any broken in group -> True."""
        marked = [r for r in rows if r.mark in (MARK_KEPT, MARK_BROKEN)]
        rounds: list[bool] = []
        for r in marked:
            if r.open_round_from is None:
                rounds.append(r.mark == MARK_BROKEN)
        with_round = sorted(
            (r for r in marked if r.open_round_from is not None),
            key=lambda r: r.open_round_from or 0,
        )
        group_to: int | None = None
        for r in with_round:
            broken = r.mark == MARK_BROKEN
            start = r.open_round_from or 0
            end = r.open_round_to if r.open_round_to is not None else start
            if group_to is not None and start <= group_to:
                rounds[-1] = rounds[-1] or broken
                group_to = max(group_to, end)
            else:
                rounds.append(broken)
                group_to = end
        return rounds

    @classmethod
    def shown(cls, entry: ExperienceRecord, tally: ExperienceTally) -> bool:
        return entry.kind == KIND_RULE or (entry.kind == KIND_GAP and tally.broken >= cls.GAP_SHOWN_BROKEN)

    @staticmethod
    def favours(direction: str, net: Decimal) -> bool:
        if direction == DIR_RESTRICTION:
            return net < 0
        return net > 0

    @classmethod
    def promotes(cls, entry: ExperienceRecord, tally: ExperienceTally) -> bool:
        return (
            entry.kind == KIND_HYPOTHESIS
            and entry.slot in PROMOTE_SLOTS
            and tally.segment_under >= cls.PROMOTE_TRADES
            and tally.segment_days >= cls.PROMOTE_DAYS
            and cls.favours(entry.direction, tally.segment_net)
        )

    @classmethod
    def demotes(cls, entry: ExperienceRecord, tally: ExperienceTally) -> bool:
        return (
            entry.kind == KIND_RULE
            and not entry.pinned
            and tally.segment_under >= cls.DEMOTE_TRADES
            and cls.favours(entry.direction, -tally.segment_net)
        )

    @staticmethod
    def classify_marks(entry: ExperienceRecord) -> frozenset[str]:
        if entry.kind == KIND_GAP:
            return frozenset({MARK_KEPT, MARK_BROKEN})
        return frozenset({MARK_UNDER, MARK_MISCITED})

    @classmethod
    def merge_debriefs(
        cls,
        by_position: dict[int, Sequence[ClassifyOp]],
        actives: Sequence[ExperienceRecord],
    ) -> list[ClassifyOp]:
        merged: dict[int, list[TradeMark]] = {
            e.id: [] for e in actives if e.kind != KIND_FINDING
        }
        by_id = {e.id: e for e in actives}
        for position_id, lines in by_position.items():
            seen: set[int] = set()
            for c in lines:
                if c.id not in merged or c.id in seen:
                    continue
                seen.add(c.id)
                allowed = cls.classify_marks(by_id[c.id])
                if all(m.position_id == position_id and m.mark in allowed for m in c.marks):
                    merged[c.id].extend(c.marks)
        return [ClassifyOp(id=eid, marks=tuple(ms)) for eid, ms in merged.items() if ms]

    # ---- Apply Ops ----

    async def apply(
        self,
        trader_id: int,
        round_no: int,
        review_id: int,
        ops: Sequence[LedgerOp],
        lang: AgentLang,
        trades: dict[int, PeriodTrade],
    ) -> AppliedResult:
        actives = await self.active(trader_id, round_no)
        judged: set[int] = set()
        applied = 0
        dropped = 0

        for op in ops:
            ok = False
            if isinstance(op, ClassifyOp):
                if op.id not in judged:
                    judged.add(op.id)
                    ok = await self._apply_classify(trader_id, round_no, review_id, op, trades)
            elif isinstance(op, AddOp):
                ok = await self._apply_add(trader_id, round_no, review_id, op, actives, lang, trades)
            elif isinstance(op, FindingOp):
                ok = await self._apply_finding(trader_id, round_no, review_id, op, actives, lang)
            elif isinstance(op, DeleteOp):
                ok = await self._apply_delete(trader_id, round_no, review_id, op, actives)

            if ok:
                applied += 1
            else:
                dropped += 1
                logger.info("[ExperienceLedger] dropped op traderId=%s op=%s", trader_id, op)
        return AppliedResult(applied=applied, dropped=dropped)

    async def _apply_classify(
        self,
        trader_id: int,
        round_no: int,
        review_id: int,
        op: ClassifyOp,
        trades: dict[int, PeriodTrade],
    ) -> bool:
        e = await self.owned(trader_id, op.id)
        if (
            e is None
            or e.round_no != round_no
            or e.status != EXP_STATUS_ACTIVE
            or e.kind == KIND_FINDING
        ):
            return False
        allowed = self.classify_marks(e)
        if not all(m.mark in allowed and m.position_id in trades for m in op.marks):
            return False
        await self._record_marks(e, review_id, op.marks, trades)
        return True

    async def _apply_add(
        self,
        trader_id: int,
        round_no: int,
        review_id: int,
        op: AddOp,
        actives: list[ExperienceRecord],
        lang: AgentLang,
        trades: dict[int, PeriodTrade],
    ) -> bool:
        if op.slot not in ADD_SLOTS or not op.text.strip() or not op.evidence.strip():
            return False
        play = None if (op.play_type is None or not op.play_type.strip()) else op.play_type.strip().upper()
        if play is not None and play not in PLAY_TYPES:
            return False
        is_gap = op.slot == SLOT_EXEC
        allowed_marks = {MARK_KEPT, MARK_BROKEN} if is_gap else {MARK_UNDER}
        if not all(m.mark in allowed_marks and m.position_id in trades for m in op.marks):
            return False

        # Capacity caps on active non-FINDING entries
        non_findings = [e for e in actives if e.kind != KIND_FINDING and e.status == EXP_STATUS_ACTIVE]
        if len(non_findings) >= self._max_active:
            return False
        if play is not None:
            same_play = sum(1 for e in non_findings if e.play_type == play)
            if same_play >= self._max_per_play_type:
                return False
        if op.direction == DIR_RESTRICTION:
            restrictions = sum(1 for e in non_findings if e.direction == DIR_RESTRICTION)
            if restrictions >= self._max_restriction:
                return False

        text_max = 160 if lang == AgentLang.EN else 80
        ev_max = 120 if lang == AgentLang.EN else 60
        source_id: int | None = None
        if op.source_id is not None:
            src = await self.owned(trader_id, op.source_id)
            if src is not None and src.round_no == round_no:
                source_id = src.id

        entry = ExperienceRecord(
            trader_id=trader_id,
            round_no=round_no,
            play_type=play,
            kind=KIND_GAP if is_gap else KIND_HYPOTHESIS,
            slot=op.slot,
            direction=op.direction,
            text=op.text.strip()[:text_max],
            evidence=op.evidence.strip()[:ev_max],
            status=EXP_STATUS_ACTIVE,
            segment_no=0,
            idle_reviews=0,
            pinned=False,
            source_id=source_id,
            created_review_id=review_id,
        )
        await self._exp_repo.insert_experience(entry)
        actives.append(entry)
        await self._record_marks(entry, review_id, op.marks, trades)
        return True

    async def _apply_finding(
        self,
        trader_id: int,
        round_no: int,
        review_id: int,
        op: FindingOp,
        actives: list[ExperienceRecord],
        lang: AgentLang,
    ) -> bool:
        if not op.text.strip() or not op.evidence.strip():
            return False
        findings_count = sum(
            1 for e in actives if e.kind == KIND_FINDING and e.status == EXP_STATUS_ACTIVE
        )
        if findings_count >= self._max_findings:
            return False
        text_max = 160 if lang == AgentLang.EN else 80
        ev_max = 120 if lang == AgentLang.EN else 60
        entry = ExperienceRecord(
            trader_id=trader_id,
            round_no=round_no,
            kind=KIND_FINDING,
            slot=SLOT_RISK,
            direction=DIR_EXECUTION,
            text=op.text.strip()[:text_max],
            evidence=op.evidence.strip()[:ev_max],
            status=EXP_STATUS_ACTIVE,
            created_review_id=review_id,
        )
        await self._exp_repo.insert_experience(entry)
        actives.append(entry)
        return True

    async def _apply_delete(
        self,
        trader_id: int,
        round_no: int,
        review_id: int,
        op: DeleteOp,
        actives: list[ExperienceRecord],
    ) -> bool:
        e = await self.owned(trader_id, op.id)
        if (
            e is None
            or e.round_no != round_no
            or not op.reason.strip()
            or e.status != EXP_STATUS_ACTIVE
            or e.kind not in (KIND_HYPOTHESIS, KIND_GAP)
            or e.pinned
        ):
            return False
        await self._retire(e, review_id, op.reason)
        for a in actives:
            if a.id == e.id:
                a.status = EXP_STATUS_RETIRED
        return True

    async def _record_marks(
        self,
        entry: ExperienceRecord,
        review_id: int,
        marks: Sequence[TradeMark],
        trades: dict[int, PeriodTrade],
    ) -> None:
        for m in marks:
            t = trades[m.position_id]
            row = ExperienceTradeRecord(
                experience_id=entry.id,
                position_id=m.position_id,
                review_id=review_id,
                mark=m.mark,
                net=t.net,
                closed_day=t.closed_day,
                open_round_from=t.open_round_from,
                open_round_to=t.open_round_to,
                segment_no=entry.segment_no,
            )
            await self._exp_repo.insert_trade_ignore(row)

    # ---- Settle (Promotion / Demotion / Idle Retirement) ----

    async def settle(
        self,
        trader_id: int,
        round_no: int,
        review_id: int,
        has_closed: bool,
        lang: AgentLang,
    ) -> list[LedgerChange]:
        entries = [e for e in await self.active(trader_id, round_no) if e.kind != KIND_FINDING]
        if not has_closed or not entries:
            return []

        rows = await self._exp_repo.list_trades([e.id for e in entries])
        tally_map = await self.tallies(entries, rows)
        under_ids = {r.experience_id for r in rows if r.review_id == review_id and r.mark == MARK_UNDER}
        recorded_ids = {
            r.experience_id
            for r in rows
            if r.review_id == review_id and r.mark in (MARK_UNDER, MARK_KEPT, MARK_BROKEN)
        }

        changes: list[LedgerChange] = []
        for e in entries:
            t = tally_map[e.id]
            created = e.created_review_id == review_id
            if e.id in under_ids:
                if not created and self.promotes(e, t):
                    await self._move(e, KIND_RULE)
                    changes.append(LedgerChange(ChangeKind.PROMOTED, e, t))
                elif self.demotes(e, t):
                    await self._move(e, KIND_HYPOTHESIS)
                    changes.append(LedgerChange(ChangeKind.DEMOTED, e, t))

            kept_restriction = e.kind == KIND_RULE and e.direction == DIR_RESTRICTION
            if e.id in recorded_ids:
                idle = 0
            elif e.pinned or created or kept_restriction:
                continue
            else:
                idle = e.idle_reviews + 1

            if idle >= self.IDLE_RETIRE:
                reason = self._prompts.get(lang, "reviewer.retire.idle", {"n": self.IDLE_RETIRE})
                await self._retire(e, review_id, reason)
                changes.append(LedgerChange(ChangeKind.RETIRED, e, t))
            elif idle != e.idle_reviews:
                e.idle_reviews = idle
                await self._exp_repo.update_experience_fields(e.id, {"idle_reviews": idle})

        return changes

    async def _move(self, e: ExperienceRecord, kind: str) -> None:
        e.kind = kind
        e.segment_no += 1
        await self._exp_repo.update_experience_fields(e.id, {"kind": kind, "segment_no": e.segment_no})

    async def _retire(self, e: ExperienceRecord, review_id: int | None, reason: str) -> None:
        clipped = reason.strip()[:255]
        e.status = EXP_STATUS_RETIRED
        e.retired_review_id = review_id
        e.retire_reason = clipped
        await self._exp_repo.update_experience_fields(
            e.id,
            {"status": EXP_STATUS_RETIRED, "retired_review_id": review_id, "retire_reason": clipped},
        )

    # ---- Memory Rendering ----

    @staticmethod
    def format_money(value: Decimal) -> str:
        q = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        sign = "+" if q > 0 else ""
        return f"{sign}{q}"

    async def render(self, trader_id: int, round_no: int, lang: AgentLang) -> str | None:
        entries = [e for e in await self.active(trader_id, round_no) if e.kind != KIND_FINDING]
        tally_map = await self.tallies(entries)
        visible = [e for e in entries if self.shown(e, tally_map[e.id])]
        if not visible:
            return None

        lines: list[str] = [self._prompts.get(lang, "trader.label.ledgerTitle")]
        by_play: dict[str, list[ExperienceRecord]] = {}
        for e in visible:
            by_play.setdefault(e.play_type or "", []).append(e)

        for play, group in by_play.items():
            play_label = play if play else self._prompts.get(lang, "trader.label.ledgerGeneral")
            lines.append(self._prompts.get(lang, "trader.label.ledgerGroup", {"play": play_label}))
            for e in group:
                lines.append(self._render_row(e, tally_map[e.id], lang))
        return "\n".join(lines) + "\n"

    def _render_row(self, e: ExperienceRecord, t: ExperienceTally, lang: AgentLang) -> str:
        kind_label = self._prompts.get(lang, f"trader.label.ledgerKind.{e.kind.lower()}")
        if e.kind == KIND_GAP:
            return self._prompts.get(
                lang,
                "trader.label.ledgerRowGap",
                {"id": e.id, "kind": kind_label, "text": e.text, "met": t.kept + t.broken, "kept": t.kept},
            )
        row_key = (
            "trader.label.ledgerRowViolated"
            if e.direction == DIR_RESTRICTION
            else "trader.label.ledgerRowFollowed"
        )
        dir_label = "·" + self._prompts.get(lang, f"trader.label.ledgerDir.{e.direction.lower()}")
        miscited = (
            self._prompts.get(lang, "trader.label.ledgerMiscited", {"m": t.miscited})
            if t.miscited > 0
            else ""
        )
        return self._prompts.get(
            lang,
            row_key,
            {
                "id": e.id,
                "kind": kind_label,
                "dir": dir_label,
                "text": e.text,
                "n": t.under,
                "wins": t.wins,
                "losses": t.losses,
                "net": self.format_money(t.net),
                "miscited": miscited,
            },
        )

    async def write_memory(self, trader: AiTraderRecord, lang: AgentLang) -> str | None:
        rendered = await self.render(trader.id, trader.round_no, lang)
        await self._trader_repo.update_trader_fields(trader.id, {"memory": rendered})
        trader.memory = rendered
        return rendered

    async def record_citations(self, trader_id: int, round_no: int, ids: Collection[int], opened: bool) -> None:
        col = "cited_open" if opened else "cited_hold"
        for exp_id in ids:
            e = await self.owned(trader_id, exp_id)
            if (
                e is None
                or e.round_no != round_no
                or e.status != EXP_STATUS_ACTIVE
                or e.kind == KIND_FINDING
            ):
                continue
            await self._exp_repo.bump_citation(e.id, col)

    # ---- Round Lifecycle & Owner Controls ----

    async def carry_over(self, trader_id: int, from_round: int, to_round: int) -> int:
        entries = await self.all(trader_id, from_round)
        if not entries:
            return 0
        stale = await self._trader_repo.list_stale_position_ids(trader_id)
        rows = await self._exp_repo.list_trades([e.id for e in entries])
        by_exp: dict[int, list[ExperienceTradeRecord]] = {}
        for r in rows:
            if r.position_id not in stale:
                by_exp.setdefault(r.experience_id, []).append(r)

        for e in entries:
            copy = ExperienceRecord(
                trader_id=trader_id,
                round_no=to_round,
                play_type=e.play_type,
                kind=e.kind,
                slot=e.slot,
                direction=e.direction,
                text=e.text,
                evidence=e.evidence,
                cited_open=e.cited_open,
                cited_hold=e.cited_hold,
                status=e.status,
                segment_no=e.segment_no,
                idle_reviews=0,
                pinned=e.pinned,
                source_id=e.id,
                retire_reason=e.retire_reason,
            )
            new_id = await self._exp_repo.insert_experience(copy)
            for r in by_exp.get(e.id, []):
                await self._exp_repo.insert_trade_ignore(
                    ExperienceTradeRecord(
                        experience_id=new_id,
                        position_id=r.position_id,
                        review_id=r.review_id,
                        mark=r.mark,
                        net=r.net,
                        closed_day=r.closed_day,
                        open_round_from=r.open_round_from,
                        open_round_to=r.open_round_to,
                        segment_no=r.segment_no,
                    )
                )
        return len(entries)

    async def purge_rounds(self, trader_id: int, round_no_inclusive: int) -> None:
        await self._exp_repo.delete_experiences(trader_id, up_to_round=round_no_inclusive)

    async def purge_all(self, trader_id: int) -> None:
        await self._exp_repo.delete_experiences(trader_id)

    async def pin(self, trader_id: int, exp_id: int, pinned: bool) -> bool:
        e = await self.owned(trader_id, exp_id)
        if e is None:
            return False
        await self._exp_repo.update_experience_fields(exp_id, {"pinned": pinned})
        return True

    async def retire_by_owner(self, trader_id: int, exp_id: int, reason: str) -> bool:
        e = await self.owned(trader_id, exp_id)
        if e is None or e.status != EXP_STATUS_ACTIVE:
            return False
        await self._retire(e, None, reason)
        return True

    async def revive(self, trader_id: int, exp_id: int) -> bool:
        e = await self.owned(trader_id, exp_id)
        if e is None or e.status != EXP_STATUS_RETIRED:
            return False
        await self._exp_repo.update_experience_fields(
            exp_id,
            {"status": EXP_STATUS_ACTIVE, "retired_review_id": None, "retire_reason": None, "idle_reviews": 0},
        )
        return True

    async def delete(self, trader_id: int, exp_id: int) -> bool:
        e = await self.owned(trader_id, exp_id)
        if e is None:
            return False
        await self._exp_repo.delete_experience(exp_id)
        return True
