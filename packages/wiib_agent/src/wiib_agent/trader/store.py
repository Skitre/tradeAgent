"""Async persistence layer for `ai_trader`, `ai_trader_decision`, `ai_trader_plan`, `ai_trader_watch`.

Provides both a PostgreSQL implementation (`PgTraderRepository` backed by `wiib_common.db.Database`)
and a faithful `InMemoryTraderRepository` so all trader, sentinel, debrief, and review unit tests
run deterministically without needing a live Postgres server.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from decimal import Decimal
from typing import Any, Protocol

from wiib_agent.devices.protocols import dumps_json, utc_now
from wiib_agent.trader.models import (
    DECISION_STATUS_OK,
    DECISION_STATUS_SKIPPED,
    KIND_REVIEW,
    PLAN_STATUS_CLOSED,
    PLAN_STATUS_LIVE,
    WATCH_STATUS_ARMED,
    WATCH_STATUS_FIRED,
    WATCH_STATUS_REPLACED,
    AiTraderDecisionRecord,
    AiTraderPlanRecord,
    AiTraderRecord,
    AiTraderWatchRecord,
)
from wiib_common.db import Database


class TraderRepository(Protocol):
    # ---- ai_trader ----
    async def list_by_user(self, user_id: int) -> list[AiTraderRecord]: ...
    async def list_all(self) -> list[AiTraderRecord]: ...
    async def list_by_status(self, statuses: Collection[str], *, interval_code: str | None = None) -> list[AiTraderRecord]: ...
    async def list_with_equity_drop(self, status: str) -> list[AiTraderRecord]: ...
    async def list_by_sim_user(self, sim_user_id: int, status: str) -> list[AiTraderRecord]: ...
    async def get_trader(self, trader_id: int) -> AiTraderRecord | None: ...
    async def insert_trader(self, trader: AiTraderRecord) -> int: ...
    async def update_trader_fields(
        self,
        trader_id: int,
        fields: dict[str, Any],
        *,
        where: dict[str, Any] | None = None,
        not_status: str | None = None,
        require_equity_drop: bool = False,
    ) -> int: ...
    async def decrement_owner_note(self, trader_id: int, expected_note: str) -> bool: ...
    async def delete_trader(self, trader_id: int) -> None: ...

    # ---- ai_trader_decision ----
    async def insert_decision(self, decision: AiTraderDecisionRecord) -> int: ...
    async def update_decision_fields(self, decision_id: int, fields: dict[str, Any]) -> None: ...
    async def get_decision_trace(self, decision_id: int) -> AiTraderDecisionRecord | None: ...
    async def list_decisions(
        self,
        trader_id: int,
        round_no: int,
        *,
        limit: int = 50,
        before: int | None = None,
        from_ms: int | None = None,
        to_ms: int | None = None,
        kinds: Collection[str] | None = None,
    ) -> list[AiTraderDecisionRecord]: ...
    async def list_debrief_attempts(
        self, trader_id: int, round_no: int, position_ids: Collection[int]
    ) -> list[AiTraderDecisionRecord]: ...
    async def latest_equity(self, trader_id: int, round_no: int) -> Decimal | None: ...
    async def sum_tokens(
        self, trader_id: int, round_no: int, from_ms: int | None = None, to_ms: int | None = None
    ) -> int | None: ...
    async def latest_review_time(self, trader_id: int) -> int | None: ...
    async def latest_decision(
        self, trader_id: int, round_no: int, kinds: Collection[str]
    ) -> AiTraderDecisionRecord | None: ...
    async def count_today_wakes(
        self, trader_id: int, round_no: int, day_start_ms: int, kinds: Collection[str]
    ) -> dict[str, int]: ...
    async def equity_curve(self, trader_id: int, round_no: int) -> list[AiTraderDecisionRecord]: ...
    async def delete_decisions(self, trader_id: int, *, up_to_round: int | None = None) -> None: ...

    # ---- ai_trader_plan ----
    async def insert_plan(self, plan: AiTraderPlanRecord) -> int: ...
    async def get_plan(self, plan_id: int) -> AiTraderPlanRecord | None: ...
    async def list_plans(
        self, trader_id: int, round_no: int, *, status: str | None = None
    ) -> list[AiTraderPlanRecord]: ...
    async def get_live_plan(
        self, trader_id: int, round_no: int, symbol: str, side: str
    ) -> AiTraderPlanRecord | None: ...
    async def get_plan_by_position(
        self, trader_id: int, round_no: int, position_id: int
    ) -> AiTraderPlanRecord | None: ...
    async def list_stale_position_ids(self, trader_id: int) -> set[int]: ...
    async def set_plan_stale(self, plan_id: int, stale: bool) -> None: ...
    async def append_plan_revision(
        self, plan_id: int, at_ms: int, rev_type: str, change: str, reason: str
    ) -> None: ...
    async def mark_plans_reviewed(self, plan_ids: Sequence[int], review_id: int) -> None: ...
    async def link_plan_position(self, plan_id: int, position_id: int) -> None: ...
    async def close_plan(
        self, plan_id: int, closed_wake_time: int, *, position_id: int | None = None
    ) -> None: ...
    async def archive_plans(self, trader_id: int, round_no: int, closed_wake_time: int) -> None: ...
    async def delete_plans(self, trader_id: int, *, up_to_round: int | None = None) -> None: ...

    # ---- ai_trader_watch ----
    async def insert_watch(self, watch: AiTraderWatchRecord) -> int: ...
    async def get_watch(self, watch_id: int) -> AiTraderWatchRecord | None: ...
    async def list_armed_watches(self, trader_id: int | None = None, round_no: int | None = None) -> list[AiTraderWatchRecord]: ...
    async def list_fired_unreported_watches(self, trader_id: int, round_no: int) -> list[AiTraderWatchRecord]: ...
    async def list_watches_in_window(
        self, trader_id: int, round_no: int, from_ms: int, to_ms: int
    ) -> list[AiTraderWatchRecord]: ...
    async def replace_watches(
        self, trader_id: int, round_no: int, symbol: str, for_symbol: str, new_watches: list[AiTraderWatchRecord]
    ) -> list[AiTraderWatchRecord]: ...
    async def fire_watch_cas(self, watch_id: int, fired_at: int, fired_price: Decimal) -> bool: ...
    async def record_watch_action(self, watch_id: int, ok: bool, result: str) -> None: ...
    async def mark_watches_woken(self, watch_woke_at: dict[int, int]) -> None: ...
    async def woken_watch_ids(self, watch_ids: Collection[int]) -> set[int]: ...
    async def archive_watches(self, trader_id: int, round_no: int) -> None: ...
    async def delete_watches(self, trader_id: int, *, up_to_round: int | None = None) -> None: ...


class InMemoryTraderRepository:
    """In-memory implementation of `TraderRepository` for deterministic tests."""

    def __init__(self) -> None:
        self.traders: dict[int, AiTraderRecord] = {}
        self.decisions: dict[int, AiTraderDecisionRecord] = {}
        self.plans: dict[int, AiTraderPlanRecord] = {}
        self.watches: dict[int, AiTraderWatchRecord] = {}
        self._trader_seq = 0
        self._decision_seq = 0
        self._plan_seq = 0
        self._watch_seq = 0

    # ---- ai_trader ----
    async def list_by_user(self, user_id: int) -> list[AiTraderRecord]:
        return sorted((t for t in self.traders.values() if t.user_id == user_id), key=lambda t: t.id)

    async def list_all(self) -> list[AiTraderRecord]:
        return sorted(self.traders.values(), key=lambda t: t.id)

    async def list_by_status(
        self, statuses: Collection[str], *, interval_code: str | None = None
    ) -> list[AiTraderRecord]:
        return sorted(
            (
                t
                for t in self.traders.values()
                if t.status in statuses and (interval_code is None or t.interval_code == interval_code)
            ),
            key=lambda t: t.id,
        )

    async def list_with_equity_drop(self, status: str) -> list[AiTraderRecord]:
        return sorted(
            (t for t in self.traders.values() if t.status == status and t.equity_drop_pct is not None),
            key=lambda t: t.id,
        )

    async def list_by_sim_user(self, sim_user_id: int, status: str) -> list[AiTraderRecord]:
        return sorted(
            (t for t in self.traders.values() if t.sim_user_id == sim_user_id and t.status == status),
            key=lambda t: t.id,
        )

    async def get_trader(self, trader_id: int) -> AiTraderRecord | None:
        return self.traders.get(trader_id)

    async def insert_trader(self, trader: AiTraderRecord) -> int:
        self._trader_seq += 1
        trader.id = self._trader_seq
        self.traders[trader.id] = trader
        return trader.id

    async def update_trader_fields(
        self,
        trader_id: int,
        fields: dict[str, Any],
        *,
        where: dict[str, Any] | None = None,
        not_status: str | None = None,
        require_equity_drop: bool = False,
    ) -> int:
        t = self.traders.get(trader_id)
        if t is None:
            return 0
        if not_status is not None and t.status == not_status:
            return 0
        if require_equity_drop and t.equity_drop_pct is None:
            return 0
        if where:
            for k, v in where.items():
                if getattr(t, k) != v:
                    return 0
        for k, v in fields.items():
            setattr(t, k, v)
        t.updated_at = utc_now()
        return 1

    async def decrement_owner_note(self, trader_id: int, expected_note: str) -> bool:
        t = self.traders.get(trader_id)
        if t is None or t.owner_note != expected_note or t.owner_note_rounds <= 0:
            return False
        t.owner_note_rounds -= 1
        if t.owner_note_rounds <= 0:
            t.owner_note = None
            t.owner_note_rounds = 0
        t.updated_at = utc_now()
        return True

    async def delete_trader(self, trader_id: int) -> None:
        self.traders.pop(trader_id, None)

    # ---- ai_trader_decision ----
    async def insert_decision(self, decision: AiTraderDecisionRecord) -> int:
        self._decision_seq += 1
        decision.id = self._decision_seq
        decision.has_trace = decision.trace_json is not None
        self.decisions[decision.id] = decision
        return decision.id

    async def update_decision_fields(self, decision_id: int, fields: dict[str, Any]) -> None:
        d = self.decisions.get(decision_id)
        if d is None:
            return
        for k, v in fields.items():
            setattr(d, k, v)
        if "trace_json" in fields:
            d.has_trace = d.trace_json is not None

    async def get_decision_trace(self, decision_id: int) -> AiTraderDecisionRecord | None:
        d = self.decisions.get(decision_id)
        if d is None or d.trace_json is None:
            return None
        return d

    async def list_decisions(
        self,
        trader_id: int,
        round_no: int,
        *,
        limit: int = 50,
        before: int | None = None,
        from_ms: int | None = None,
        to_ms: int | None = None,
        kinds: Collection[str] | None = None,
    ) -> list[AiTraderDecisionRecord]:
        clamped = max(1, min(limit, 100))
        items = [
            d
            for d in self.decisions.values()
            if d.trader_id == trader_id
            and d.round_no == round_no
            and (kinds is None or d.kind in kinds)
            and (before is None or d.wake_time < before)
            and (from_ms is None or d.wake_time >= from_ms)
            and (to_ms is None or d.wake_time < to_ms)
        ]
        items.sort(key=lambda d: (d.wake_time, d.id), reverse=True)
        for d in items:
            d.has_trace = d.trace_json is not None
        return items[:clamped]

    async def list_debrief_attempts(
        self, trader_id: int, round_no: int, position_ids: Collection[int]
    ) -> list[AiTraderDecisionRecord]:
        pos_set = set(position_ids)
        return [
            d
            for d in self.decisions.values()
            if d.trader_id == trader_id
            and d.round_no == round_no
            and d.kind == "DEBRIEF"
            and d.position_id in pos_set
        ]

    async def latest_equity(self, trader_id: int, round_no: int) -> Decimal | None:
        items = [
            d
            for d in self.decisions.values()
            if d.trader_id == trader_id and d.round_no == round_no and d.equity is not None
        ]
        if not items:
            return None
        items.sort(key=lambda d: (d.created_at, d.id), reverse=True)
        return items[0].equity

    async def sum_tokens(
        self, trader_id: int, round_no: int, from_ms: int | None = None, to_ms: int | None = None
    ) -> int | None:
        vals = [
            d.total_tokens
            for d in self.decisions.values()
            if d.trader_id == trader_id
            and d.round_no == round_no
            and d.total_tokens is not None
            and (from_ms is None or d.wake_time >= from_ms)
            and (to_ms is None or d.wake_time < to_ms)
        ]
        return sum(vals) if vals else None

    async def latest_review_time(self, trader_id: int) -> int | None:
        items = [
            d
            for d in self.decisions.values()
            if d.trader_id == trader_id
            and d.kind == KIND_REVIEW
            and d.status == DECISION_STATUS_OK
            and d.memory_after is not None
        ]
        if not items:
            return None
        return max(d.wake_time for d in items)

    async def latest_decision(
        self, trader_id: int, round_no: int, kinds: Collection[str]
    ) -> AiTraderDecisionRecord | None:
        items = [
            d
            for d in self.decisions.values()
            if d.trader_id == trader_id and d.round_no == round_no and d.kind in kinds
        ]
        if not items:
            return None
        items.sort(key=lambda d: (d.created_at, d.id), reverse=True)
        return items[0]

    async def count_today_wakes(
        self, trader_id: int, round_no: int, day_start_ms: int, kinds: Collection[str]
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.decisions.values():
            if (
                d.trader_id == trader_id
                and d.round_no == round_no
                and d.kind in kinds
                and d.status != DECISION_STATUS_SKIPPED
                and d.wake_time >= day_start_ms
            ):
                counts[d.kind] = counts.get(d.kind, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))

    async def equity_curve(self, trader_id: int, round_no: int) -> list[AiTraderDecisionRecord]:
        items = [
            d
            for d in self.decisions.values()
            if d.trader_id == trader_id and d.round_no == round_no and d.equity is not None
        ]
        items.sort(key=lambda d: (d.created_at, d.id))
        return items

    async def delete_decisions(self, trader_id: int, *, up_to_round: int | None = None) -> None:
        to_del = [
            k
            for k, d in self.decisions.items()
            if d.trader_id == trader_id and (up_to_round is None or d.round_no <= up_to_round)
        ]
        for k in to_del:
            del self.decisions[k]

    # ---- ai_trader_plan ----
    async def insert_plan(self, plan: AiTraderPlanRecord) -> int:
        self._plan_seq += 1
        plan.id = self._plan_seq
        self.plans[plan.id] = plan
        return plan.id

    async def get_plan(self, plan_id: int) -> AiTraderPlanRecord | None:
        return self.plans.get(plan_id)

    async def list_plans(
        self, trader_id: int, round_no: int, *, status: str | None = None
    ) -> list[AiTraderPlanRecord]:
        return sorted(
            (
                p
                for p in self.plans.values()
                if p.trader_id == trader_id
                and p.round_no == round_no
                and (status is None or p.status == status)
            ),
            key=lambda p: p.id,
        )

    async def get_live_plan(
        self, trader_id: int, round_no: int, symbol: str, side: str
    ) -> AiTraderPlanRecord | None:
        for p in self.plans.values():
            if (
                p.trader_id == trader_id
                and p.round_no == round_no
                and p.symbol == symbol
                and p.side == side
                and p.status == PLAN_STATUS_LIVE
            ):
                return p
        return None

    async def get_plan_by_position(
        self, trader_id: int, round_no: int, position_id: int
    ) -> AiTraderPlanRecord | None:
        matches = [
            p
            for p in self.plans.values()
            if p.trader_id == trader_id and p.round_no == round_no and p.position_id == position_id
        ]
        matches.sort(key=lambda p: p.id)
        return matches[0] if matches else None

    async def list_stale_position_ids(self, trader_id: int) -> set[int]:
        return {
            p.position_id
            for p in self.plans.values()
            if p.trader_id == trader_id and p.stale and p.position_id is not None
        }

    async def set_plan_stale(self, plan_id: int, stale: bool) -> None:
        p = self.plans.get(plan_id)
        if p is not None:
            p.stale = stale
            p.updated_at = utc_now()

    async def append_plan_revision(
        self, plan_id: int, at_ms: int, rev_type: str, change: str, reason: str
    ) -> None:
        p = self.plans.get(plan_id)
        if p is None:
            return
        revs: list[dict[str, Any]] = []
        if p.revisions_json:
            try:
                loaded = json.loads(p.revisions_json)
                if isinstance(loaded, list):
                    revs = loaded
            except Exception:
                revs = []
        revs.append({"time": at_ms, "type": rev_type, "change": change, "reason": reason})
        p.revisions_json = dumps_json(revs)
        p.updated_at = utc_now()

    async def mark_plans_reviewed(self, plan_ids: Sequence[int], review_id: int) -> None:
        for pid in plan_ids:
            p = self.plans.get(pid)
            if p is not None:
                p.review_id = review_id

    async def link_plan_position(self, plan_id: int, position_id: int) -> None:
        p = self.plans.get(plan_id)
        if p is not None and p.position_id is None:
            p.position_id = position_id
            p.updated_at = utc_now()

    async def close_plan(
        self, plan_id: int, closed_wake_time: int, *, position_id: int | None = None
    ) -> None:
        p = self.plans.get(plan_id)
        if p is not None and p.status == PLAN_STATUS_LIVE:
            p.status = PLAN_STATUS_CLOSED
            if p.closed_wake_time is None:
                p.closed_wake_time = closed_wake_time
            if position_id is not None and p.position_id is None:
                p.position_id = position_id
            p.updated_at = utc_now()

    async def archive_plans(self, trader_id: int, round_no: int, closed_wake_time: int) -> None:
        for p in self.plans.values():
            if p.trader_id == trader_id and p.round_no == round_no and p.status == PLAN_STATUS_LIVE:
                p.status = PLAN_STATUS_CLOSED
                p.closed_wake_time = closed_wake_time
                p.updated_at = utc_now()

    async def delete_plans(self, trader_id: int, *, up_to_round: int | None = None) -> None:
        to_del = [
            k
            for k, p in self.plans.items()
            if p.trader_id == trader_id and (up_to_round is None or p.round_no <= up_to_round)
        ]
        for k in to_del:
            del self.plans[k]

    # ---- ai_trader_watch ----
    async def insert_watch(self, watch: AiTraderWatchRecord) -> int:
        self._watch_seq += 1
        watch.id = self._watch_seq
        self.watches[watch.id] = watch
        return watch.id

    async def get_watch(self, watch_id: int) -> AiTraderWatchRecord | None:
        return self.watches.get(watch_id)

    async def list_armed_watches(
        self, trader_id: int | None = None, round_no: int | None = None
    ) -> list[AiTraderWatchRecord]:
        return sorted(
            (
                w
                for w in self.watches.values()
                if w.status == WATCH_STATUS_ARMED
                and (trader_id is None or w.trader_id == trader_id)
                and (round_no is None or w.round_no == round_no)
            ),
            key=lambda w: w.id,
        )

    async def list_fired_unreported_watches(self, trader_id: int, round_no: int) -> list[AiTraderWatchRecord]:
        return sorted(
            (
                w
                for w in self.watches.values()
                if w.trader_id == trader_id
                and w.round_no == round_no
                and w.status == WATCH_STATUS_FIRED
                and w.woke_at is None
            ),
            key=lambda w: (w.fired_at or 0, w.id),
        )

    async def list_watches_in_window(
        self, trader_id: int, round_no: int, from_ms: int, to_ms: int
    ) -> list[AiTraderWatchRecord]:
        return sorted(
            (
                w
                for w in self.watches.values()
                if w.trader_id == trader_id
                and w.round_no == round_no
                and (
                    (from_ms <= w.created_wake_time <= to_ms)
                    or (w.fired_at is not None and from_ms <= w.fired_at <= to_ms)
                )
            ),
            key=lambda w: w.id,
        )

    async def replace_watches(
        self,
        trader_id: int,
        round_no: int,
        symbol: str,
        for_symbol: str,
        new_watches: list[AiTraderWatchRecord],
    ) -> list[AiTraderWatchRecord]:
        for w in self.watches.values():
            if (
                w.trader_id == trader_id
                and w.round_no == round_no
                and w.symbol == symbol
                and w.for_symbol == for_symbol
                and w.status == WATCH_STATUS_ARMED
            ):
                w.status = WATCH_STATUS_REPLACED
                w.updated_at = utc_now()
        inserted: list[AiTraderWatchRecord] = []
        for w in new_watches:
            w.trader_id = trader_id
            w.round_no = round_no
            w.symbol = symbol
            w.for_symbol = for_symbol
            w.status = WATCH_STATUS_ARMED
            await self.insert_watch(w)
            inserted.append(w)
        return inserted

    async def fire_watch_cas(self, watch_id: int, fired_at: int, fired_price: Decimal) -> bool:
        w = self.watches.get(watch_id)
        if w is None or w.status != WATCH_STATUS_ARMED:
            return False
        w.status = WATCH_STATUS_FIRED
        w.fired_at = fired_at
        w.fired_price = fired_price
        w.updated_at = utc_now()
        return True

    async def record_watch_action(self, watch_id: int, ok: bool, result: str) -> None:
        w = self.watches.get(watch_id)
        if w is not None:
            w.action_ok = ok
            w.action_result = result
            w.updated_at = utc_now()

    async def mark_watches_woken(self, watch_woke_at: dict[int, int]) -> None:
        for wid, at in watch_woke_at.items():
            w = self.watches.get(wid)
            if w is not None and w.woke_at is None:
                w.woke_at = at
                w.updated_at = utc_now()

    async def woken_watch_ids(self, watch_ids: Collection[int]) -> set[int]:
        return {wid for wid in watch_ids if wid in self.watches and self.watches[wid].woke_at is not None}

    async def archive_watches(self, trader_id: int, round_no: int) -> None:
        for w in self.watches.values():
            if w.trader_id == trader_id and w.round_no == round_no and w.status == WATCH_STATUS_ARMED:
                w.status = WATCH_STATUS_REPLACED
                w.updated_at = utc_now()

    async def delete_watches(self, trader_id: int, *, up_to_round: int | None = None) -> None:
        to_del = [
            k
            for k, w in self.watches.items()
            if w.trader_id == trader_id and (up_to_round is None or w.round_no <= up_to_round)
        ]
        for k in to_del:
            del self.watches[k]


class PgTraderRepository:
    """PostgreSQL implementation of `TraderRepository` using `wiib_common.db.Database`."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _row_to_trader(row: Any) -> AiTraderRecord:
        return AiTraderRecord(
            id=int(row["id"]),
            user_id=int(row["user_id"]),
            name=row["name"],
            status=row["status"],
            paused_reason=row["paused_reason"],
            symbols=row["symbols"],
            interval_code=row["interval_code"],
            custom_prompt=row["custom_prompt"],
            memory=row["memory"],
            owner_note=row["owner_note"],
            owner_note_rounds=int(row["owner_note_rounds"] or 0),
            unreported_events=row["unreported_events"],
            sim_user_id=int(row["sim_user_id"]) if row["sim_user_id"] is not None else None,
            round_no=int(row["round_no"]),
            consecutive_failures=int(row["consecutive_failures"] or 0),
            leverage_min=int(row["leverage_min"]),
            leverage_max=int(row["leverage_max"]),
            margin_pct_max=Decimal(str(row["margin_pct_max"])),
            allow_multi_position=bool(row["allow_multi_position"]),
            allow_hedge=bool(row["allow_hedge"]),
            review_enabled=bool(row["review_enabled"]),
            learned_restriction_hold=bool(row["learned_restriction_hold"]),
            alert_enabled=bool(row["alert_enabled"]),
            alert_threshold_mult=Decimal(str(row["alert_threshold_mult"])),
            equity_drop_pct=Decimal(str(row["equity_drop_pct"])) if row["equity_drop_pct"] is not None else None,
            equity_peak=Decimal(str(row["equity_peak"])) if row["equity_peak"] is not None else None,
            equity_peak_at=int(row["equity_peak_at"]) if row["equity_peak_at"] is not None else None,
            web_search_enabled=bool(row["web_search_enabled"]),
            wake_window=row["wake_window"],
            llm_endpoint_id=int(row["llm_endpoint_id"]) if row["llm_endpoint_id"] is not None else None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_decision(row: Any) -> AiTraderDecisionRecord:
        d = AiTraderDecisionRecord(
            id=int(row["id"]),
            trader_id=int(row["trader_id"]),
            round_no=int(row["round_no"]),
            wake_time=int(row["wake_time"]),
            interval_code=row["interval_code"],
            kind=row["kind"],
            symbol=row["symbol"],
            status=row["status"],
            equity=Decimal(str(row["equity"])) if row["equity"] is not None else None,
            reasoning=row["reasoning"],
            actions_json=row["actions_json"],
            tool_calls=int(row["tool_calls"] or 0),
            model_calls=int(row["model_calls"]) if row["model_calls"] is not None else None,
            prompt_tokens=int(row["prompt_tokens"]) if row["prompt_tokens"] is not None else None,
            completion_tokens=int(row["completion_tokens"]) if row["completion_tokens"] is not None else None,
            total_tokens=int(row["total_tokens"]) if row["total_tokens"] is not None else None,
            cached_tokens=int(row["cached_tokens"]) if row["cached_tokens"] is not None else None,
            latency_ms=int(row["latency_ms"]) if row["latency_ms"] is not None else None,
            error=row["error"],
            memory_after=row["memory_after"],
            trace_json=row.get("trace_json"),
            position_id=int(row["position_id"]) if row["position_id"] is not None else None,
            created_at=row["created_at"],
        )
        d.has_trace = bool(row["has_trace"]) if "has_trace" in row else (d.trace_json is not None)
        return d

    @staticmethod
    def _row_to_plan(row: Any) -> AiTraderPlanRecord:
        return AiTraderPlanRecord(
            id=int(row["id"]),
            trader_id=int(row["trader_id"]),
            round_no=int(row["round_no"]),
            symbol=row["symbol"],
            side=row["side"],
            play_type=row["play_type"],
            signals_used=row["signals_used"],
            invalidation_condition=row["invalidation_condition"],
            entry_price=Decimal(str(row["entry_price"])) if row["entry_price"] is not None else None,
            stop_loss_price=Decimal(str(row["stop_loss_price"])) if row["stop_loss_price"] is not None else None,
            take_profits_json=row["take_profits_json"],
            opened_wake_time=int(row["opened_wake_time"]),
            revisions_json=row["revisions_json"],
            status=row["status"],
            closed_wake_time=int(row["closed_wake_time"]) if row["closed_wake_time"] is not None else None,
            stale=bool(row["stale"]),
            position_id=int(row["position_id"]) if row["position_id"] is not None else None,
            entry_ctx_json=row["entry_ctx_json"],
            order_group=row["order_group"],
            entries_json=row["entries_json"],
            review_id=int(row["review_id"]) if row["review_id"] is not None else None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_watch(row: Any) -> AiTraderWatchRecord:
        return AiTraderWatchRecord(
            id=int(row["id"]),
            trader_id=int(row["trader_id"]),
            round_no=int(row["round_no"]),
            symbol=row["symbol"],
            for_symbol=row["for_symbol"],
            kind=row["kind"],
            level=Decimal(str(row["level"])) if row["level"] is not None else None,
            period=row["period"],
            at_time=int(row["at_time"]) if row["at_time"] is not None else None,
            note=row["note"] or "",
            status=row["status"],
            fired_at=int(row["fired_at"]) if row["fired_at"] is not None else None,
            fired_price=Decimal(str(row["fired_price"])) if row["fired_price"] is not None else None,
            woke_at=int(row["woke_at"]) if row["woke_at"] is not None else None,
            action_json=row["action_json"],
            action_result=row["action_result"],
            action_ok=row["action_ok"],
            created_wake_time=int(row["created_wake_time"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def list_by_user(self, user_id: int) -> list[AiTraderRecord]:
        rows = await self._db.fetch("SELECT * FROM ai_trader WHERE user_id = $1 ORDER BY id ASC", user_id)
        return [self._row_to_trader(r) for r in rows]

    async def list_all(self) -> list[AiTraderRecord]:
        rows = await self._db.fetch("SELECT * FROM ai_trader ORDER BY id ASC")
        return [self._row_to_trader(r) for r in rows]

    async def list_by_status(
        self, statuses: Collection[str], *, interval_code: str | None = None
    ) -> list[AiTraderRecord]:
        if interval_code is not None:
            rows = await self._db.fetch(
                "SELECT * FROM ai_trader WHERE status = ANY($1::text[]) AND interval_code = $2 ORDER BY id ASC",
                list(statuses),
                interval_code,
            )
        else:
            rows = await self._db.fetch(
                "SELECT * FROM ai_trader WHERE status = ANY($1::text[]) ORDER BY id ASC",
                list(statuses),
            )
        return [self._row_to_trader(r) for r in rows]

    async def list_with_equity_drop(self, status: str) -> list[AiTraderRecord]:
        rows = await self._db.fetch(
            "SELECT * FROM ai_trader WHERE status = $1 AND equity_drop_pct IS NOT NULL ORDER BY id ASC",
            status,
        )
        return [self._row_to_trader(r) for r in rows]

    async def list_by_sim_user(self, sim_user_id: int, status: str) -> list[AiTraderRecord]:
        rows = await self._db.fetch(
            "SELECT * FROM ai_trader WHERE sim_user_id = $1 AND status = $2 ORDER BY id ASC",
            sim_user_id,
            status,
        )
        return [self._row_to_trader(r) for r in rows]

    async def get_trader(self, trader_id: int) -> AiTraderRecord | None:
        row = await self._db.fetchrow("SELECT * FROM ai_trader WHERE id = $1", trader_id)
        return self._row_to_trader(row) if row is not None else None

    async def insert_trader(self, trader: AiTraderRecord) -> int:
        new_id = await self._db.fetchval(
            """
            INSERT INTO ai_trader (
                user_id, name, status, paused_reason, symbols, interval_code, custom_prompt,
                memory, owner_note, owner_note_rounds, unreported_events, sim_user_id, round_no,
                consecutive_failures, leverage_min, leverage_max, margin_pct_max,
                allow_multi_position, allow_hedge, review_enabled, learned_restriction_hold,
                alert_enabled, alert_threshold_mult, equity_drop_pct, equity_peak, equity_peak_at,
                web_search_enabled, wake_window, llm_endpoint_id
            ) VALUES (
                $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24,$25,$26,$27,$28,$29
            ) RETURNING id
            """,
            trader.user_id,
            trader.name,
            trader.status,
            trader.paused_reason,
            trader.symbols,
            trader.interval_code,
            trader.custom_prompt,
            trader.memory,
            trader.owner_note,
            trader.owner_note_rounds,
            trader.unreported_events,
            trader.sim_user_id,
            trader.round_no,
            trader.consecutive_failures,
            trader.leverage_min,
            trader.leverage_max,
            trader.margin_pct_max,
            trader.allow_multi_position,
            trader.allow_hedge,
            trader.review_enabled,
            trader.learned_restriction_hold,
            trader.alert_enabled,
            trader.alert_threshold_mult,
            trader.equity_drop_pct,
            trader.equity_peak,
            trader.equity_peak_at,
            trader.web_search_enabled,
            trader.wake_window,
            trader.llm_endpoint_id,
        )
        trader.id = int(new_id)
        return trader.id

    async def update_trader_fields(
        self,
        trader_id: int,
        fields: dict[str, Any],
        *,
        where: dict[str, Any] | None = None,
        not_status: str | None = None,
        require_equity_drop: bool = False,
    ) -> int:
        set_clauses: list[str] = []
        args: list[Any] = []
        idx = 1
        for col, val in fields.items():
            set_clauses.append(f"{col} = ${idx}")
            args.append(val)
            idx += 1
        set_clauses.append("updated_at = CURRENT_TIMESTAMP")

        conds = [f"id = ${idx}"]
        args.append(trader_id)
        idx += 1
        if not_status is not None:
            conds.append(f"status <> ${idx}")
            args.append(not_status)
            idx += 1
        if require_equity_drop:
            conds.append("equity_drop_pct IS NOT NULL")
        if where:
            for col, val in where.items():
                conds.append(f"{col} = ${idx}")
                args.append(val)
                idx += 1

        sql = f"UPDATE ai_trader SET {', '.join(set_clauses)} WHERE {' AND '.join(conds)}"
        status_str = await self._db.execute(sql, *args)
        try:
            return int(status_str.split()[-1])
        except Exception:
            return 0

    async def decrement_owner_note(self, trader_id: int, expected_note: str) -> bool:
        status_str = await self._db.execute(
            """
            UPDATE ai_trader
               SET owner_note_rounds = GREATEST(owner_note_rounds - 1, 0),
                   owner_note = CASE WHEN owner_note_rounds <= 1 THEN NULL ELSE owner_note END,
                   updated_at = CURRENT_TIMESTAMP
             WHERE id = $1 AND owner_note = $2 AND owner_note_rounds > 0
            """,
            trader_id,
            expected_note,
        )
        try:
            return int(status_str.split()[-1]) > 0
        except Exception:
            return False

    async def delete_trader(self, trader_id: int) -> None:
        await self._db.execute("DELETE FROM ai_trader WHERE id = $1", trader_id)

    async def insert_decision(self, decision: AiTraderDecisionRecord) -> int:
        new_id = await self._db.fetchval(
            """
            INSERT INTO ai_trader_decision (
                trader_id, round_no, wake_time, interval_code, kind, symbol, status,
                equity, reasoning, actions_json, tool_calls, model_calls, prompt_tokens,
                completion_tokens, total_tokens, cached_tokens, latency_ms, error,
                memory_after, trace_json, position_id
            ) VALUES (
                $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21
            ) RETURNING id
            """,
            decision.trader_id,
            decision.round_no,
            decision.wake_time,
            decision.interval_code,
            decision.kind,
            decision.symbol,
            decision.status,
            decision.equity,
            decision.reasoning,
            decision.actions_json,
            decision.tool_calls,
            decision.model_calls,
            decision.prompt_tokens,
            decision.completion_tokens,
            decision.total_tokens,
            decision.cached_tokens,
            decision.latency_ms,
            decision.error,
            decision.memory_after,
            decision.trace_json,
            decision.position_id,
        )
        decision.id = int(new_id)
        decision.has_trace = decision.trace_json is not None
        return decision.id

    async def update_decision_fields(self, decision_id: int, fields: dict[str, Any]) -> None:
        set_clauses: list[str] = []
        args: list[Any] = []
        for idx, (col, val) in enumerate(fields.items(), start=1):
            set_clauses.append(f"{col} = ${idx}")
            args.append(val)
        args.append(decision_id)
        await self._db.execute(
            f"UPDATE ai_trader_decision SET {', '.join(set_clauses)} WHERE id = ${len(args)}",
            *args,
        )

    async def get_decision_trace(self, decision_id: int) -> AiTraderDecisionRecord | None:
        row = await self._db.fetchrow(
            "SELECT * FROM ai_trader_decision WHERE id = $1 AND trace_json IS NOT NULL",
            decision_id,
        )
        return self._row_to_decision(row) if row is not None else None

    async def list_decisions(
        self,
        trader_id: int,
        round_no: int,
        *,
        limit: int = 50,
        before: int | None = None,
        from_ms: int | None = None,
        to_ms: int | None = None,
        kinds: Collection[str] | None = None,
    ) -> list[AiTraderDecisionRecord]:
        clamped = max(1, min(limit, 100))
        conds = ["trader_id = $1", "round_no = $2"]
        args: list[Any] = [trader_id, round_no]
        idx = 3
        if kinds is not None:
            conds.append(f"kind = ANY(${idx}::text[])")
            args.append(list(kinds))
            idx += 1
        if before is not None:
            conds.append(f"wake_time < ${idx}")
            args.append(before)
            idx += 1
        if from_ms is not None:
            conds.append(f"wake_time >= ${idx}")
            args.append(from_ms)
            idx += 1
        if to_ms is not None:
            conds.append(f"wake_time < ${idx}")
            args.append(to_ms)
            idx += 1
        args.append(clamped)
        rows = await self._db.fetch(
            f"""
            SELECT id, trader_id, round_no, wake_time, interval_code, kind, symbol, status,
                   equity, reasoning, actions_json, tool_calls, model_calls, prompt_tokens,
                   completion_tokens, total_tokens, cached_tokens, latency_ms, error,
                   memory_after, position_id, created_at, (trace_json IS NOT NULL) AS has_trace
              FROM ai_trader_decision
             WHERE {' AND '.join(conds)}
             ORDER BY wake_time DESC, id DESC
             LIMIT ${idx}
            """,
            *args,
        )
        return [self._row_to_decision(r) for r in rows]

    async def list_debrief_attempts(
        self, trader_id: int, round_no: int, position_ids: Collection[int]
    ) -> list[AiTraderDecisionRecord]:
        if not position_ids:
            return []
        rows = await self._db.fetch(
            """
            SELECT *, (trace_json IS NOT NULL) AS has_trace
              FROM ai_trader_decision
             WHERE trader_id = $1 AND round_no = $2 AND kind = 'DEBRIEF' AND position_id = ANY($3::bigint[])
            """,
            trader_id,
            round_no,
            list(position_ids),
        )
        return [self._row_to_decision(r) for r in rows]

    async def latest_equity(self, trader_id: int, round_no: int) -> Decimal | None:
        val = await self._db.fetchval(
            """
            SELECT equity FROM ai_trader_decision
             WHERE trader_id = $1 AND round_no = $2 AND equity IS NOT NULL
             ORDER BY created_at DESC, id DESC
             LIMIT 1
            """,
            trader_id,
            round_no,
        )
        return Decimal(str(val)) if val is not None else None

    async def sum_tokens(
        self, trader_id: int, round_no: int, from_ms: int | None = None, to_ms: int | None = None
    ) -> int | None:
        conds = ["trader_id = $1", "round_no = $2"]
        args: list[Any] = [trader_id, round_no]
        idx = 3
        if from_ms is not None:
            conds.append(f"wake_time >= ${idx}")
            args.append(from_ms)
            idx += 1
        if to_ms is not None:
            conds.append(f"wake_time < ${idx}")
            args.append(to_ms)
            idx += 1
        val = await self._db.fetchval(
            f"SELECT SUM(total_tokens) FROM ai_trader_decision WHERE {' AND '.join(conds)}",
            *args,
        )
        return int(val) if val is not None else None

    async def latest_review_time(self, trader_id: int) -> int | None:
        val = await self._db.fetchval(
            """
            SELECT wake_time FROM ai_trader_decision
             WHERE trader_id = $1 AND kind = 'REVIEW' AND status = 'OK' AND memory_after IS NOT NULL
             ORDER BY wake_time DESC
             LIMIT 1
            """,
            trader_id,
        )
        return int(val) if val is not None else None

    async def latest_decision(
        self, trader_id: int, round_no: int, kinds: Collection[str]
    ) -> AiTraderDecisionRecord | None:
        row = await self._db.fetchrow(
            """
            SELECT *, (trace_json IS NOT NULL) AS has_trace
              FROM ai_trader_decision
             WHERE trader_id = $1 AND round_no = $2 AND kind = ANY($3::text[])
             ORDER BY created_at DESC, id DESC
             LIMIT 1
            """,
            trader_id,
            round_no,
            list(kinds),
        )
        return self._row_to_decision(row) if row is not None else None

    async def count_today_wakes(
        self, trader_id: int, round_no: int, day_start_ms: int, kinds: Collection[str]
    ) -> dict[str, int]:
        rows = await self._db.fetch(
            """
            SELECT kind, COUNT(*) AS n
              FROM ai_trader_decision
             WHERE trader_id = $1 AND round_no = $2 AND kind = ANY($3::text[])
               AND status <> 'SKIPPED' AND wake_time >= $4
             GROUP BY kind
             ORDER BY n DESC
            """,
            trader_id,
            round_no,
            list(kinds),
            day_start_ms,
        )
        return {str(r["kind"]): int(r["n"]) for r in rows}

    async def equity_curve(self, trader_id: int, round_no: int) -> list[AiTraderDecisionRecord]:
        rows = await self._db.fetch(
            """
            SELECT *, (trace_json IS NOT NULL) AS has_trace
              FROM ai_trader_decision
             WHERE trader_id = $1 AND round_no = $2 AND equity IS NOT NULL
             ORDER BY created_at ASC, id ASC
            """,
            trader_id,
            round_no,
        )
        return [self._row_to_decision(r) for r in rows]

    async def delete_decisions(self, trader_id: int, *, up_to_round: int | None = None) -> None:
        if up_to_round is None:
            await self._db.execute("DELETE FROM ai_trader_decision WHERE trader_id = $1", trader_id)
        else:
            await self._db.execute(
                "DELETE FROM ai_trader_decision WHERE trader_id = $1 AND round_no <= $2",
                trader_id,
                up_to_round,
            )

    async def insert_plan(self, plan: AiTraderPlanRecord) -> int:
        new_id = await self._db.fetchval(
            """
            INSERT INTO ai_trader_plan (
                trader_id, round_no, symbol, side, play_type, signals_used,
                invalidation_condition, entry_price, stop_loss_price, take_profits_json,
                opened_wake_time, revisions_json, status, closed_wake_time, stale,
                position_id, entry_ctx_json, order_group, entries_json, review_id
            ) VALUES (
                $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20
            ) RETURNING id
            """,
            plan.trader_id,
            plan.round_no,
            plan.symbol,
            plan.side,
            plan.play_type,
            plan.signals_used,
            plan.invalidation_condition,
            plan.entry_price,
            plan.stop_loss_price,
            plan.take_profits_json,
            plan.opened_wake_time,
            plan.revisions_json,
            plan.status,
            plan.closed_wake_time,
            plan.stale,
            plan.position_id,
            plan.entry_ctx_json,
            plan.order_group,
            plan.entries_json,
            plan.review_id,
        )
        plan.id = int(new_id)
        return plan.id

    async def get_plan(self, plan_id: int) -> AiTraderPlanRecord | None:
        row = await self._db.fetchrow("SELECT * FROM ai_trader_plan WHERE id = $1", plan_id)
        return self._row_to_plan(row) if row is not None else None

    async def list_plans(
        self, trader_id: int, round_no: int, *, status: str | None = None
    ) -> list[AiTraderPlanRecord]:
        if status is not None:
            rows = await self._db.fetch(
                "SELECT * FROM ai_trader_plan WHERE trader_id = $1 AND round_no = $2 AND status = $3 ORDER BY id ASC",
                trader_id,
                round_no,
                status,
            )
        else:
            rows = await self._db.fetch(
                "SELECT * FROM ai_trader_plan WHERE trader_id = $1 AND round_no = $2 ORDER BY id ASC",
                trader_id,
                round_no,
            )
        return [self._row_to_plan(r) for r in rows]

    async def get_live_plan(
        self, trader_id: int, round_no: int, symbol: str, side: str
    ) -> AiTraderPlanRecord | None:
        row = await self._db.fetchrow(
            """
            SELECT * FROM ai_trader_plan
             WHERE trader_id = $1 AND round_no = $2 AND symbol = $3 AND side = $4 AND status = 'LIVE'
             LIMIT 1
            """,
            trader_id,
            round_no,
            symbol,
            side,
        )
        return self._row_to_plan(row) if row is not None else None

    async def get_plan_by_position(
        self, trader_id: int, round_no: int, position_id: int
    ) -> AiTraderPlanRecord | None:
        row = await self._db.fetchrow(
            """
            SELECT * FROM ai_trader_plan
             WHERE trader_id = $1 AND round_no = $2 AND position_id = $3
             ORDER BY id ASC LIMIT 1
            """,
            trader_id,
            round_no,
            position_id,
        )
        return self._row_to_plan(row) if row is not None else None

    async def list_stale_position_ids(self, trader_id: int) -> set[int]:
        rows = await self._db.fetch(
            "SELECT position_id FROM ai_trader_plan WHERE trader_id = $1 AND stale = TRUE AND position_id IS NOT NULL",
            trader_id,
        )
        return {int(r["position_id"]) for r in rows}

    async def set_plan_stale(self, plan_id: int, stale: bool) -> None:
        await self._db.execute(
            "UPDATE ai_trader_plan SET stale = $2, updated_at = CURRENT_TIMESTAMP WHERE id = $1",
            plan_id,
            stale,
        )

    async def append_plan_revision(
        self, plan_id: int, at_ms: int, rev_type: str, change: str, reason: str
    ) -> None:
        p = await self.get_plan(plan_id)
        if p is None:
            return
        revs: list[dict[str, Any]] = []
        if p.revisions_json:
            try:
                loaded = json.loads(p.revisions_json)
                if isinstance(loaded, list):
                    revs = loaded
            except Exception:
                revs = []
        revs.append({"time": at_ms, "type": rev_type, "change": change, "reason": reason})
        await self._db.execute(
            "UPDATE ai_trader_plan SET revisions_json = $2, updated_at = CURRENT_TIMESTAMP WHERE id = $1",
            plan_id,
            dumps_json(revs),
        )

    async def mark_plans_reviewed(self, plan_ids: Sequence[int], review_id: int) -> None:
        if not plan_ids:
            return
        await self._db.execute(
            "UPDATE ai_trader_plan SET review_id = $2, updated_at = CURRENT_TIMESTAMP WHERE id = ANY($1::bigint[])",
            list(plan_ids),
            review_id,
        )

    async def link_plan_position(self, plan_id: int, position_id: int) -> None:
        await self._db.execute(
            """
            UPDATE ai_trader_plan
               SET position_id = $2, updated_at = CURRENT_TIMESTAMP
             WHERE id = $1 AND position_id IS NULL
            """,
            plan_id,
            position_id,
        )

    async def close_plan(
        self, plan_id: int, closed_wake_time: int, *, position_id: int | None = None
    ) -> None:
        await self._db.execute(
            """
            UPDATE ai_trader_plan
               SET status = 'CLOSED',
                   closed_wake_time = COALESCE(closed_wake_time, $2),
                   position_id = COALESCE(position_id, $3),
                   updated_at = CURRENT_TIMESTAMP
             WHERE id = $1 AND status = 'LIVE'
            """,
            plan_id,
            closed_wake_time,
            position_id,
        )

    async def archive_plans(self, trader_id: int, round_no: int, closed_wake_time: int) -> None:
        await self._db.execute(
            """
            UPDATE ai_trader_plan
               SET status = 'CLOSED', closed_wake_time = $3, updated_at = CURRENT_TIMESTAMP
             WHERE trader_id = $1 AND round_no = $2 AND status = 'LIVE'
            """,
            trader_id,
            round_no,
            closed_wake_time,
        )

    async def delete_plans(self, trader_id: int, *, up_to_round: int | None = None) -> None:
        if up_to_round is None:
            await self._db.execute("DELETE FROM ai_trader_plan WHERE trader_id = $1", trader_id)
        else:
            await self._db.execute(
                "DELETE FROM ai_trader_plan WHERE trader_id = $1 AND round_no <= $2",
                trader_id,
                up_to_round,
            )

    async def insert_watch(self, watch: AiTraderWatchRecord) -> int:
        new_id = await self._db.fetchval(
            """
            INSERT INTO ai_trader_watch (
                trader_id, round_no, symbol, for_symbol, kind, level, period, at_time,
                note, status, fired_at, fired_price, woke_at, action_json, action_result,
                action_ok, created_wake_time
            ) VALUES (
                $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17
            ) RETURNING id
            """,
            watch.trader_id,
            watch.round_no,
            watch.symbol,
            watch.for_symbol,
            watch.kind,
            watch.level,
            watch.period,
            watch.at_time,
            watch.note,
            watch.status,
            watch.fired_at,
            watch.fired_price,
            watch.woke_at,
            watch.action_json,
            watch.action_result,
            watch.action_ok,
            watch.created_wake_time,
        )
        watch.id = int(new_id)
        return watch.id

    async def get_watch(self, watch_id: int) -> AiTraderWatchRecord | None:
        row = await self._db.fetchrow("SELECT * FROM ai_trader_watch WHERE id = $1", watch_id)
        return self._row_to_watch(row) if row is not None else None

    async def list_armed_watches(
        self, trader_id: int | None = None, round_no: int | None = None
    ) -> list[AiTraderWatchRecord]:
        conds = ["status = 'ARMED'"]
        args: list[Any] = []
        idx = 1
        if trader_id is not None:
            conds.append(f"trader_id = ${idx}")
            args.append(trader_id)
            idx += 1
        if round_no is not None:
            conds.append(f"round_no = ${idx}")
            args.append(round_no)
            idx += 1
        rows = await self._db.fetch(
            f"SELECT * FROM ai_trader_watch WHERE {' AND '.join(conds)} ORDER BY id ASC",
            *args,
        )
        return [self._row_to_watch(r) for r in rows]

    async def list_fired_unreported_watches(self, trader_id: int, round_no: int) -> list[AiTraderWatchRecord]:
        rows = await self._db.fetch(
            """
            SELECT * FROM ai_trader_watch
             WHERE trader_id = $1 AND round_no = $2 AND status = 'FIRED' AND woke_at IS NULL
             ORDER BY fired_at ASC, id ASC
            """,
            trader_id,
            round_no,
        )
        return [self._row_to_watch(r) for r in rows]

    async def list_watches_in_window(
        self, trader_id: int, round_no: int, from_ms: int, to_ms: int
    ) -> list[AiTraderWatchRecord]:
        rows = await self._db.fetch(
            """
            SELECT * FROM ai_trader_watch
             WHERE trader_id = $1 AND round_no = $2
               AND (
                   (created_wake_time >= $3 AND created_wake_time <= $4)
                   OR (fired_at IS NOT NULL AND fired_at >= $3 AND fired_at <= $4)
               )
             ORDER BY id ASC
            """,
            trader_id,
            round_no,
            from_ms,
            to_ms,
        )
        return [self._row_to_watch(r) for r in rows]

    async def replace_watches(
        self,
        trader_id: int,
        round_no: int,
        symbol: str,
        for_symbol: str,
        new_watches: list[AiTraderWatchRecord],
    ) -> list[AiTraderWatchRecord]:
        await self._db.execute(
            """
            UPDATE ai_trader_watch
               SET status = 'REPLACED', updated_at = CURRENT_TIMESTAMP
             WHERE trader_id = $1 AND round_no = $2 AND symbol = $3 AND for_symbol = $4 AND status = 'ARMED'
            """,
            trader_id,
            round_no,
            symbol,
            for_symbol,
        )
        inserted: list[AiTraderWatchRecord] = []
        for w in new_watches:
            w.trader_id = trader_id
            w.round_no = round_no
            w.symbol = symbol
            w.for_symbol = for_symbol
            w.status = WATCH_STATUS_ARMED
            await self.insert_watch(w)
            inserted.append(w)
        return inserted

    async def fire_watch_cas(self, watch_id: int, fired_at: int, fired_price: Decimal) -> bool:
        status_str = await self._db.execute(
            """
            UPDATE ai_trader_watch
               SET status = 'FIRED', fired_at = $2, fired_price = $3, updated_at = CURRENT_TIMESTAMP
             WHERE id = $1 AND status = 'ARMED'
            """,
            watch_id,
            fired_at,
            fired_price,
        )
        try:
            return int(status_str.split()[-1]) > 0
        except Exception:
            return False

    async def record_watch_action(self, watch_id: int, ok: bool, result: str) -> None:
        await self._db.execute(
            """
            UPDATE ai_trader_watch
               SET action_ok = $2, action_result = $3, updated_at = CURRENT_TIMESTAMP
             WHERE id = $1
            """,
            watch_id,
            ok,
            result,
        )

    async def mark_watches_woken(self, watch_woke_at: dict[int, int]) -> None:
        for wid, at in watch_woke_at.items():
            await self._db.execute(
                """
                UPDATE ai_trader_watch
                   SET woke_at = $2, updated_at = CURRENT_TIMESTAMP
                 WHERE id = $1 AND woke_at IS NULL
                """,
                wid,
                at,
            )

    async def woken_watch_ids(self, watch_ids: Collection[int]) -> set[int]:
        if not watch_ids:
            return set()
        rows = await self._db.fetch(
            "SELECT id FROM ai_trader_watch WHERE id = ANY($1::bigint[]) AND woke_at IS NOT NULL",
            list(watch_ids),
        )
        return {int(r["id"]) for r in rows}

    async def archive_watches(self, trader_id: int, round_no: int) -> None:
        await self._db.execute(
            """
            UPDATE ai_trader_watch
               SET status = 'REPLACED', updated_at = CURRENT_TIMESTAMP
             WHERE trader_id = $1 AND round_no = $2 AND status = 'ARMED'
            """,
            trader_id,
            round_no,
        )

    async def delete_watches(self, trader_id: int, *, up_to_round: int | None = None) -> None:
        if up_to_round is None:
            await self._db.execute("DELETE FROM ai_trader_watch WHERE trader_id = $1", trader_id)
        else:
            await self._db.execute(
                "DELETE FROM ai_trader_watch WHERE trader_id = $1 AND round_no <= $2",
                trader_id,
                up_to_round,
            )
