"""TraderService, TraderActionService, TradeRecordService, and TraderPromptAssembler."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Collection, Sequence
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Protocol

from wiib_agent.devices.protocols import (
    WATCH_SYMBOLS,
    DefaultUserLangResolver,
    EndpointConfig,
    LlmClientFactory,
    PromptCatalogProtocol,
    SimTradeClientProtocol,
    UserLangResolverProtocol,
    dt_to_ms,
    get_default_prompt_catalog,
    now_ms,
    sgt_day_start_ms,
)
from wiib_agent.trader.live_hub import TraderLiveHub
from wiib_agent.trader.models import (
    DECISION_STATUS_OK,
    EQUITY_DROP_PCT_MAX,
    EQUITY_DROP_PCT_MIN,
    INITIAL_BALANCE,
    KIND_DEBRIEF,
    KIND_REVIEW,
    LEVERAGE_HARD_MAX,
    MARGIN_PCT_HARD_MAX,
    MARGIN_PCT_HARD_MIN,
    MAX_CUSTOM_PROMPT,
    MAX_NOTE_CHARS,
    MAX_NOTE_ROUNDS,
    MAX_PER_USER,
    MAX_ROUNDS_KEPT,
    MAX_SYMBOLS,
    PLAN_STATUS_CLOSED,
    PLAN_STATUS_LIVE,
    STATUS_LIQUIDATED,
    STATUS_PAUSED,
    STATUS_RUNNING,
    WAKE_KINDS,
    AiTraderDecisionRecord,
    AiTraderDecisionView,
    AiTraderPlanRecord,
    AiTraderPlanView,
    AiTraderRecord,
    AiTraderWatchRecord,
    TradeDecisionRef,
    TraderActionPanel,
    TraderActionResult,
    TradeRecordView,
    TraderOwnerView,
    TraderPublicView,
    TraderSpec,
    TraderUpsertRequest,
    TraderWatchView,
    WakeIntervals,
    WakeWindow,
    infer_close_manner,
)
from wiib_agent.trader.runner import MAX_MODEL_CALLS, TraderScheduler
from wiib_agent.trader.store import TraderRepository
from wiib_common.enums import AgentLang
from wiib_common.i18n import MessageCatalog, RequestLang, get_message_catalog

logger = logging.getLogger(__name__)


class LedgerHookProtocol(Protocol):
    async def all(self, trader_id: int, round_no: int) -> list[Any]: ...
    async def tallies(self, entries: list[Any]) -> dict[int, Any]: ...
    async def render(self, trader_id: int, round_no: int, lang: AgentLang) -> str | None: ...
    async def write_memory(self, trader: AiTraderRecord, lang: AgentLang) -> str | None: ...
    async def carry_over(self, trader_id: int, from_round: int, to_round: int) -> int: ...
    async def purge_rounds(self, trader_id: int, round_no_inclusive: int) -> None: ...
    async def purge_all(self, trader_id: int) -> None: ...
    async def pin(self, trader_id: int, exp_id: int, pinned: bool) -> bool: ...
    async def retire_by_owner(self, trader_id: int, exp_id: int, reason: str) -> bool: ...
    async def revive(self, trader_id: int, exp_id: int) -> bool: ...
    async def delete(self, trader_id: int, exp_id: int) -> bool: ...


class ReviewSchedulerHookProtocol(Protocol):
    def is_busy(self, trader_id: int) -> bool: ...
    def try_occupy(self, trader_id: int) -> bool: ...
    def release(self, trader_id: int) -> None: ...


class ReviewRunnerHookProtocol(Protocol):
    async def has_material(self, trader: AiTraderRecord, now_ms_val: int) -> bool: ...
    async def review(self, trader: AiTraderRecord, boundary_ms: int) -> Any: ...


class DebriefRunnerHookProtocol(Protocol):
    async def manual_due(self, trader: AiTraderRecord, position_id: int, now_ms_val: int) -> tuple[Any | None, str | None]: ...
    async def debrief(self, trader: AiTraderRecord, due: Any) -> Any: ...
    def is_running_position(self, trader_id: int, position_id: int) -> bool: ...


def _plain_decimal(value: Decimal) -> str:
    """Format a Decimal without trailing zeros or scientific notation, like Java BigDecimal.toPlainString()."""
    if value == 0:
        return "0"
    return format(value.normalize(), "f")


def _parse_symbol_list(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    seen: list[str] = []
    for part in raw.split(","):
        sym = part.strip().upper()
        if sym and sym not in seen:
            seen.append(sym)
    return seen


class TraderPromptAssembler:
    """Assembles platform system prompt templates, previews, default instructions, and 5-layer wake prompts."""

    def __init__(self, prompts: PromptCatalogProtocol | None = None) -> None:
        self._prompts = prompts or get_default_prompt_catalog()

    def default_instructions(self, lang: AgentLang) -> str:
        return self._prompts.get(lang, "trader.label.defaultInstructions")

    def format_owner_note(self, trader: AiTraderRecord, lang: AgentLang) -> tuple[str, str | None]:
        """Render the owner note block appended to the wake-up opening, returning `(block, raw_note)`."""
        note = trader.owner_note
        if not note or not note.strip():
            return "", None
        raw = trader.owner_note_rounds
        rounds = raw if (raw is not None and raw > 0) else 1
        left = rounds - 1
        rounds_text = (
            self._prompts.get(lang, "trader.label.ownerNoteOnce")
            if left == 0
            else self._prompts.get(lang, "trader.label.ownerNoteMore", {"left": left})
        )
        block = (
            "\n"
            + self._prompts.get(lang, "trader.label.ownerNote", {"rounds": rounds_text})
            + "\n"
            + self._prompts.get(lang, "trader.label.ownerWritten")
            + "\n"
            + note
            + "\n"
            + self._prompts.get(
                lang,
                "trader.label.ownerNoteFooter",
                {"mark": self._prompts.get(lang, "trader.mark.conclusion")},
            )
        )
        return block, note

    def platform_template(
        self,
        lang: AgentLang,
        interval_code: str,
        symbols: str,
        spec: TraderSpec,
        wake_window_text: str | None,
    ) -> str:
        """Render the core platform system prompt (without closing format or owner layers)."""
        return self._prompts.get(
            lang,
            "trader.template",
            {
                "symbols": symbols,
                "rhythm": self._rhythm_text(lang, interval_code, wake_window_text),
                "maxCalls": MAX_MODEL_CALLS,
                "leverageMin": spec.leverage_min,
                "leverageMax": spec.leverage_max,
                "marginPctMax": _plain_decimal(spec.margin_pct_max),
                "positionRule": self._position_rule(lang, spec),
                "hedgeRule": self._hedge_rule(lang, spec),
                "mark": self._prompts.get(lang, "trader.mark.conclusion"),
            },
        )

    def closing_format(self, lang: AgentLang, symbols: str) -> str:
        """Render the fixed closing-format block with a full skeleton for the first symbol and headers for the rest."""
        symbol_list = _parse_symbol_list(symbols)
        skeleton_blocks: list[str] = []
        for idx, sym in enumerate(symbol_list):
            section_key = "trader.label.closingSection" if idx == 0 else "trader.label.closingSectionMore"
            skeleton_blocks.append(self._prompts.get(lang, section_key, {"symbol": sym}))
        return self._prompts.get(
            lang,
            "trader.label.closingFormat",
            {
                "mark": self._prompts.get(lang, "trader.mark.conclusion"),
                "skeleton": "\n".join(skeleton_blocks),
            },
        )

    def template_preview(
        self,
        lang: AgentLang,
        interval_code: str,
        symbols: str,
        spec: TraderSpec,
        wake_window_text: str | None,
    ) -> str:
        """Render the full platform template preview shown in Agent settings."""
        platform = self.platform_template(lang, interval_code, symbols, spec, wake_window_text)
        closing = self.closing_format(lang, symbols)
        return f"{platform}\n\n{closing}"

    def assemble(self, trader: AiTraderRecord, lang: AgentLang) -> str:
        """Assemble the full 5-layer system prompt for a live trader wake-up."""
        layers: list[str] = [
            self.platform_template(
                lang,
                trader.interval_code,
                trader.symbols,
                trader.spec,
                trader.wake_window,
            )
        ]

        if trader.memory and trader.memory.strip():
            mem_parts = [self._prompts.get(lang, "trader.label.memory")]
            if self._is_rendered_ledger(trader.memory):
                hold_key = (
                    "trader.label.ledgerHoldAllowed"
                    if trader.learned_restriction_hold
                    else "trader.label.ledgerHoldDenied"
                )
                mem_parts.append(self._prompts.get(lang, hold_key))
            mem_parts.append(trader.memory.strip())
            layers.append("\n".join(mem_parts))

        custom_header = self._prompts.get(lang, "trader.label.customPrompt")
        if trader.custom_prompt and trader.custom_prompt.strip():
            owner_written = self._prompts.get(lang, "trader.label.ownerWritten")
            layers.append(f"{custom_header}\n{owner_written}\n{trader.custom_prompt.strip()}")
        else:
            empty_note = self._prompts.get(lang, "trader.label.customPromptEmpty")
            layers.append(f"{custom_header}\n{empty_note}")

        layers.append(self.closing_format(lang, trader.symbols))
        layers.append(self._prompts.get(lang, "trader.label.outputLanguage"))
        return "\n\n".join(layers)

    def _rhythm_text(self, lang: AgentLang, interval_code: str, wake_window_text: str | None) -> str:
        window = wake_window_text.strip() if wake_window_text else ""
        if window:
            return self._prompts.get(lang, "trader.rhythm.window", {"interval": interval_code, "window": window})
        return self._prompts.get(lang, "trader.rhythm.allDay", {"interval": interval_code})

    def _position_rule(self, lang: AgentLang, spec: TraderSpec) -> str:
        key = "trader.positionRule.multi" if spec.allow_multi_position else "trader.positionRule.single"
        return self._prompts.get(lang, key)

    def _hedge_rule(self, lang: AgentLang, spec: TraderSpec) -> str:
        key = "trader.hedgeRule.allow" if spec.allow_hedge else "trader.hedgeRule.deny"
        return self._prompts.get(lang, key)

    def _is_rendered_ledger(self, memory: str) -> bool:
        trimmed = memory.lstrip()
        return any(trimmed.startswith(self._prompts.get(lang, "trader.label.ledgerTitle")) for lang in AgentLang)


class TraderService:
    """Lifecycle & CRUD management for Autonomous AI Traders."""

    INITIAL_BALANCE = INITIAL_BALANCE
    MAX_PER_USER = MAX_PER_USER
    MAX_ROUNDS_KEPT = MAX_ROUNDS_KEPT
    MAX_SYMBOLS = MAX_SYMBOLS
    MAX_CUSTOM_PROMPT = MAX_CUSTOM_PROMPT

    def __init__(
        self,
        repo: TraderRepository,
        sim_client: SimTradeClientProtocol,
        llm_factory: LlmClientFactory,
        *,
        scheduler: TraderScheduler | None = None,
        review_scheduler: ReviewSchedulerHookProtocol | None = None,
        live_hub: TraderLiveHub | None = None,
        ledger: LedgerHookProtocol | None = None,
        prompts: PromptCatalogProtocol | None = None,
        messages: MessageCatalog | None = None,
        lang_resolver: UserLangResolverProtocol | None = None,
        symbol_whitelist: Sequence[str] = WATCH_SYMBOLS,
    ) -> None:
        self._repo = repo
        self._sim = sim_client
        self._llm_factory = llm_factory
        self._scheduler = scheduler
        self._review_scheduler = review_scheduler
        self._live_hub = live_hub
        self._ledger = ledger
        self._prompts = prompts or get_default_prompt_catalog()
        self._messages = messages or get_message_catalog()
        self._lang_resolver = lang_resolver or DefaultUserLangResolver()
        self._whitelist = [s.upper() for s in symbol_whitelist]

    @staticmethod
    def account_name(trader_id: int, round_no: int) -> str:
        return f"ai_trader_t{trader_id}_r{round_no}"

    @staticmethod
    def pnl_pct(equity: Decimal) -> Decimal:
        return (
            (equity - INITIAL_BALANCE)
            / INITIAL_BALANCE
            * Decimal("100")
        ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    async def list_mine(self, user_id: int) -> list[AiTraderRecord]:
        return await self._repo.list_by_user(user_id)

    async def owned(self, user_id: int, trader_id: int) -> AiTraderRecord | None:
        t = await self._repo.get_trader(trader_id)
        return t if (t is not None and t.user_id == user_id) else None

    async def by_id(self, trader_id: int) -> AiTraderRecord | None:
        return await self._repo.get_trader(trader_id)

    async def all(self) -> list[AiTraderRecord]:
        return await self._repo.list_all()

    async def _pick_endpoint(self, user_id: int, endpoint_id: int | None) -> EndpointConfig | None:
        if endpoint_id is not None:
            return await self._llm_factory.resolve_endpoint(user_id, endpoint_id=endpoint_id)
        return await self._llm_factory.resolve_endpoint(user_id)

    async def create(self, user_id: int, req: TraderUpsertRequest) -> tuple[int | None, str | None]:
        mine = await self.list_mine(user_id)
        if len(mine) >= self.MAX_PER_USER:
            return None, self._messages.get("trader.limitReached", vars={"max": self.MAX_PER_USER})

        err = self.validate_upsert(req)
        if err is not None:
            return None, err

        if self._name_taken(mine, req.name, None):
            return None, self._messages.get("trader.config.nameTaken")

        endpoint = await self._pick_endpoint(user_id, req.llm_endpoint_id)
        if endpoint is None:
            return None, self._messages.get("trader.noEndpoint")

        conn_err = await self._llm_factory.test_connection(endpoint)
        if conn_err is not None:
            return None, self._messages.get("trader.connectFailed", vars={"reason": conn_err})

        trader = AiTraderRecord(user_id=user_id, status=STATUS_PAUSED, round_no=1, consecutive_failures=0)
        self._apply_config(trader, req, endpoint)
        trader_id = await self._repo.insert_trader(trader)
        try:
            sim_user_id = await self._sim.ensure_account(self.account_name(trader_id, 1), INITIAL_BALANCE)
            await self._repo.update_trader_fields(trader_id, {"sim_user_id": sim_user_id})
            trader.sim_user_id = sim_user_id
        except Exception:
            await self._repo.delete_trader(trader_id)
            raise
        return trader_id, None

    async def update_config(self, user_id: int, trader_id: int, req: TraderUpsertRequest) -> str | None:
        t = await self.owned(user_id, trader_id)
        if t is None:
            return self._messages.get("trader.notFound")
        err = self.validate_upsert(req)
        if err is not None:
            return err
        if self._name_taken(await self.list_mine(user_id), req.name, t.id):
            return self._messages.get("trader.config.nameTaken")

        endpoint = await self._pick_endpoint(user_id, req.llm_endpoint_id)
        if endpoint is None:
            return self._messages.get("trader.noEndpoint")

        current_ep = await self._pick_endpoint(user_id, t.llm_endpoint_id)
        if current_ep is None or current_ep.id != endpoint.id:
            conn_err = await self._llm_factory.test_connection(endpoint)
            if conn_err is not None:
                return self._messages.get("trader.connectFailed", vars={"reason": conn_err})

        probe = AiTraderRecord()
        self._apply_config(probe, req, endpoint)
        fields: dict[str, Any] = {
            "name": probe.name,
            "symbols": probe.symbols,
            "interval_code": probe.interval_code,
            "custom_prompt": probe.custom_prompt,
            "leverage_min": probe.leverage_min,
            "leverage_max": probe.leverage_max,
            "margin_pct_max": probe.margin_pct_max,
            "allow_multi_position": probe.allow_multi_position,
            "allow_hedge": probe.allow_hedge,
            "alert_enabled": probe.alert_enabled,
            "alert_threshold_mult": probe.alert_threshold_mult,
            "equity_drop_pct": probe.equity_drop_pct,
            "review_enabled": probe.review_enabled,
            "learned_restriction_hold": probe.learned_restriction_hold,
            "web_search_enabled": probe.web_search_enabled,
            "wake_window": probe.wake_window,
            "llm_endpoint_id": probe.llm_endpoint_id,
        }
        if probe.equity_drop_pct is None:
            fields["equity_peak"] = None
            fields["equity_peak_at"] = None
        await self._repo.update_trader_fields(t.id, fields)
        return None

    async def start(self, user_id: int, trader_id: int) -> str | None:
        t = await self.owned(user_id, trader_id)
        if t is None:
            return self._messages.get("trader.notFound")
        updated = await self._repo.update_trader_fields(
            t.id,
            {"status": STATUS_RUNNING, "paused_reason": None, "consecutive_failures": 0},
            not_status=STATUS_LIQUIDATED,
        )
        return self._messages.get("trader.liquidatedRound") if updated == 0 else None

    async def pause(self, user_id: int, trader_id: int) -> str | None:
        t = await self.owned(user_id, trader_id)
        if t is None:
            return self._messages.get("trader.notFound")
        lang = await self._lang_resolver.of(user_id)
        updated = await self._repo.update_trader_fields(
            t.id,
            {"status": STATUS_PAUSED, "paused_reason": self._prompts.get(lang, "trader.pause.manual")},
            not_status=STATUS_LIQUIDATED,
        )
        return self._messages.get("trader.liquidatedRound") if updated == 0 else None

    async def set_plan_stale(self, user_id: int, trader_id: int, plan_id: int, stale: bool) -> str | None:
        t = await self.owned(user_id, trader_id)
        if t is None:
            return self._messages.get("trader.notFound")
        p = await self._repo.get_plan(plan_id)
        if p is None or p.trader_id != t.id:
            return self._messages.get("trader.plan.notFound")
        if p.status != PLAN_STATUS_CLOSED:
            return self._messages.get("trader.plan.notClosed")
        await self._repo.set_plan_stale(plan_id, stale)
        if self._ledger is not None:
            await self._ledger.write_memory(t, await self._lang_resolver.of(user_id))
        return None

    def _occupy_both(self, trader_id: int) -> bool:
        if self._scheduler is not None and not self._scheduler.try_occupy(trader_id):
            return False
        if self._review_scheduler is not None and not self._review_scheduler.try_occupy(trader_id):
            if self._scheduler is not None:
                self._scheduler.release(trader_id)
            return False
        return True

    def _release_both(self, trader_id: int) -> None:
        if self._review_scheduler is not None:
            self._review_scheduler.release(trader_id)
        if self._scheduler is not None:
            self._scheduler.release(trader_id)

    async def reset(self, user_id: int, trader_id: int, carry_notes: bool = True) -> str | None:
        t = await self.owned(user_id, trader_id)
        if t is None:
            return self._messages.get("trader.notFound")
        if not self._occupy_both(t.id):
            return self._messages.get("trader.reset.busy")
        try:
            try:
                if t.sim_user_id is not None:
                    await self._close_out(t.sim_user_id)
            except Exception as exc:
                return self._messages.get("trader.reset.closeOutFailed", vars={"reason": str(exc)})

            new_round = t.round_no + 1
            sim_user_id = await self._sim.ensure_account(self.account_name(t.id, new_round), INITIAL_BALANCE)
            await self._repo.archive_plans(t.id, t.round_no, now_ms())
            await self._repo.archive_watches(t.id, t.round_no)

            fields: dict[str, Any] = {
                "round_no": new_round,
                "sim_user_id": sim_user_id,
                "status": STATUS_PAUSED,
                "paused_reason": None,
                "consecutive_failures": 0,
                "owner_note": None,
                "owner_note_rounds": 0,
                "unreported_events": None,
                "equity_peak": None,
                "equity_peak_at": None,
            }
            if not carry_notes:
                fields["memory"] = None
            elif self._ledger is not None:
                carried = await self._ledger.carry_over(t.id, t.round_no, new_round)
                if carried > 0:
                    fields["memory"] = await self._ledger.render(t.id, new_round, await self._lang_resolver.of(user_id))

            await self._repo.update_trader_fields(t.id, fields)
            await self._purge_expired_rounds(t.id, new_round)
            return None
        finally:
            self._release_both(t.id)

    async def _close_out(self, sim_user_id: int) -> None:
        pending = await self._sim.get_pending_orders(sim_user_id, None)
        for o in pending:
            oid = o.get("orderId") or o.get("id")
            if oid is not None:
                await self._sim.cancel_order(sim_user_id, int(oid))
        positions = await self._sim.get_all_positions(sim_user_id)
        for pos in positions:
            pid = pos.get("id")
            if pid is not None:
                await self._sim.close_position(
                    sim_user_id,
                    {"positionId": int(pid), "orderType": "MARKET", "clientRequestId": str(uuid.uuid4())},
                )

    async def _purge_expired_rounds(self, trader_id: int, new_round: int) -> None:
        expired = new_round - self.MAX_ROUNDS_KEPT
        if expired < 1:
            return
        await self._repo.delete_decisions(trader_id, up_to_round=expired)
        await self._repo.delete_plans(trader_id, up_to_round=expired)
        await self._repo.delete_watches(trader_id, up_to_round=expired)
        if self._ledger is not None:
            await self._ledger.purge_rounds(trader_id, expired)
        try:
            await self._sim.delete_account(self.account_name(trader_id, expired))
        except Exception as exc:
            logger.warning("[Trader] failed deleting expired sim account traderId=%s round=%s: %s", trader_id, expired, exc)

    async def delete(self, user_id: int, trader_id: int, confirm_name: str | None) -> str | None:
        t = await self.owned(user_id, trader_id)
        if t is None:
            return self._messages.get("trader.notFound")
        if t.name != confirm_name:
            return self._messages.get("trader.delete.nameMismatch")
        if not self._occupy_both(t.id):
            return self._messages.get("trader.delete.busy")
        try:
            await self._repo.delete_decisions(t.id)
            await self._repo.delete_plans(t.id)
            await self._repo.delete_watches(t.id)
            if self._ledger is not None:
                await self._ledger.purge_all(t.id)
            await self._repo.delete_trader(t.id)
            if self._scheduler is not None:
                self._scheduler.forget(t.id)
            if self._live_hub is not None:
                self._live_hub.forget(t.id)
            for rnd in range(1, t.round_no + 1):
                try:
                    await self._sim.delete_account(self.account_name(t.id, rnd))
                except Exception as exc:
                    logger.warning("[Trader] failed deleting sim account traderId=%s round=%s: %s", t.id, rnd, exc)
            return None
        finally:
            self._release_both(t.id)

    async def latest_equity(self, trader: AiTraderRecord) -> Decimal:
        eq = await self._repo.latest_equity(trader.id, trader.round_no)
        return eq if eq is not None else INITIAL_BALANCE

    async def decisions(
        self,
        trader_id: int,
        limit: int = 50,
        before: int | None = None,
        round_no: int | None = None,
        from_ms: int | None = None,
        to_ms: int | None = None,
        kinds: Collection[str] | None = None,
    ) -> list[AiTraderDecisionRecord]:
        t = await self._repo.get_trader(trader_id)
        if t is None:
            return []
        return await self._repo.list_decisions(
            trader_id,
            round_no if round_no is not None else t.round_no,
            limit=limit,
            before=before,
            from_ms=from_ms,
            to_ms=to_ms,
            kinds=kinds,
        )

    async def trace(self, decision_id: int) -> AiTraderDecisionRecord | None:
        return await self._repo.get_decision_trace(decision_id)

    async def sum_tokens(
        self, trader_id: int, round_no: int | None = None, from_ms: int | None = None, to_ms: int | None = None
    ) -> int | None:
        t = await self._repo.get_trader(trader_id)
        if t is None:
            return None
        return await self._repo.sum_tokens(
            trader_id, round_no if round_no is not None else t.round_no, from_ms=from_ms, to_ms=to_ms
        )

    async def latest_review_time(self, trader_id: int) -> int | None:
        return await self._repo.latest_review_time(trader_id)

    async def plans(
        self,
        trader: AiTraderRecord,
        *,
        open_positions: Sequence[dict[str, Any]] | None = None,
        pending_orders: Sequence[dict[str, Any]] | None = None,
    ) -> list[AiTraderPlanRecord]:
        if trader.sim_user_id is not None:
            return await reconcile_trader_plans(
                self._repo,
                self._sim,
                trader,
                open_positions=open_positions,
                pending_orders=pending_orders,
            )
        return await self._repo.list_plans(trader.id, trader.round_no, status=PLAN_STATUS_LIVE)

    async def armed_watches(self, trader: AiTraderRecord) -> list[AiTraderWatchRecord]:
        return await self._repo.list_armed_watches(trader.id, trader.round_no)

    async def equity_curve(self, trader: AiTraderRecord, round_no: int | None = None) -> list[AiTraderDecisionRecord]:
        return await self._repo.equity_curve(trader.id, round_no if round_no is not None else trader.round_no)

    async def model_name(self, trader: AiTraderRecord) -> str | None:
        ep = await self._pick_endpoint(trader.user_id, trader.llm_endpoint_id)
        return ep.model if ep is not None else None

    async def public_view(self, trader: AiTraderRecord, viewer_user_id: int | None) -> TraderPublicView:
        equity = await self.latest_equity(trader)
        model = await self.model_name(trader)
        return TraderPublicView(
            id=trader.id,
            name=trader.name,
            model=model,
            status=trader.status,
            paused_reason=trader.paused_reason,
            symbols=trader.symbols,
            interval_code=trader.interval_code,
            round_no=trader.round_no,
            equity=equity.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
            pnl_pct=self.pnl_pct(equity),
            mine=(viewer_user_id is not None and trader.user_id == viewer_user_id),
            wake_window=trader.wake_window,
        )

    async def owner_view(self, trader: AiTraderRecord, user_id: int) -> TraderOwnerView:
        pub = await self.public_view(trader, user_id)
        return TraderOwnerView(
            pub=pub,
            llm_endpoint_id=trader.llm_endpoint_id,
            custom_prompt=trader.custom_prompt,
            spec=trader.spec,
            alert_enabled=trader.alert_enabled,
            alert_threshold_mult=trader.alert_threshold_mult,
            equity_drop_pct=trader.equity_drop_pct,
            review_enabled=trader.review_enabled,
            learned_restriction_hold=trader.learned_restriction_hold,
            web_search_enabled=trader.web_search_enabled,
            wake_window=trader.wake_window,
        )

    def validate_upsert(self, req: TraderUpsertRequest) -> str | None:
        if not req.name or not req.name.strip() or len(req.name) > 32:
            return self._messages.get("trader.config.nameRequired")
        if not req.interval_code or req.interval_code not in WakeIntervals.CODES:
            return self._messages.get("trader.config.badInterval")
        try:
            window = WakeWindow.parse(req.wake_window)
        except ValueError as exc:
            return self._messages.get(str(exc))
        if window is not None:
            interval_ms = WakeIntervals.MS[req.interval_code]
            aligned = WakeIntervals.align(now_ms(), interval_ms)
            if window.next_boundary_from(aligned, interval_ms) < 0:
                return self._messages.get("trader.config.windowNeverWakes", vars={"interval": req.interval_code})

        spec = req.spec or TraderSpec.defaults()
        if spec.leverage_min < 1 or spec.leverage_max > LEVERAGE_HARD_MAX:
            return self._messages.get("trader.config.leverageRange", vars={"max": LEVERAGE_HARD_MAX})
        if spec.leverage_min > spec.leverage_max:
            return self._messages.get("trader.config.leverageInverted")
        if spec.margin_pct_max < MARGIN_PCT_HARD_MIN or spec.margin_pct_max > MARGIN_PCT_HARD_MAX:
            return self._messages.get("trader.config.marginRange")
        if not spec.allow_multi_position and spec.allow_hedge:
            return self._messages.get("trader.config.hedgeNeedsTwoSlots")
        if req.alert_threshold_mult is not None and req.alert_threshold_mult < Decimal("1"):
            return self._messages.get("trader.config.alertMultTooLow")
        if req.equity_drop_pct is not None and (
            req.equity_drop_pct < EQUITY_DROP_PCT_MIN or req.equity_drop_pct > EQUITY_DROP_PCT_MAX
        ):
            return self._messages.get(
                "trader.config.equityDropRange",
                vars={"min": str(EQUITY_DROP_PCT_MIN), "max": str(EQUITY_DROP_PCT_MAX)},
            )

        symbols = self._parse_symbols(req.symbols)
        if not symbols:
            return self._messages.get("trader.config.symbolRequired")
        if len(symbols) > self.MAX_SYMBOLS:
            return self._messages.get("trader.config.tooManySymbols", vars={"max": self.MAX_SYMBOLS})
        whitelist_set = set(self._whitelist)
        if not set(symbols).issubset(whitelist_set):
            return self._messages.get("trader.config.symbolNotAllowed", vars={"whitelist": self._whitelist})
        if req.custom_prompt is not None and len(req.custom_prompt) > self.MAX_CUSTOM_PROMPT:
            return self._messages.get("trader.config.promptTooLong")
        return None

    @staticmethod
    def _parse_symbols(raw: str | None) -> list[str]:
        return _parse_symbol_list(raw)

    @staticmethod
    def _name_taken(mine: Sequence[AiTraderRecord], name: str, self_id: int | None) -> bool:
        target = name.strip().lower()
        return any(t.id != self_id and t.name.strip().lower() == target for t in mine)

    @classmethod
    def _apply_config(cls, trader: AiTraderRecord, req: TraderUpsertRequest, endpoint: EndpointConfig) -> None:
        spec = req.spec or TraderSpec.defaults()
        trader.name = req.name.strip()
        trader.llm_endpoint_id = req.llm_endpoint_id
        trader.symbols = ",".join(cls._parse_symbols(req.symbols))
        trader.interval_code = req.interval_code
        trader.custom_prompt = req.custom_prompt
        trader.leverage_min = spec.leverage_min
        trader.leverage_max = spec.leverage_max
        trader.margin_pct_max = spec.margin_pct_max
        trader.allow_multi_position = spec.allow_multi_position
        trader.allow_hedge = spec.allow_hedge
        trader.alert_enabled = True if req.alert_enabled is None else req.alert_enabled
        trader.alert_threshold_mult = (
            Decimal("1.0") if req.alert_threshold_mult is None else req.alert_threshold_mult
        )
        trader.equity_drop_pct = req.equity_drop_pct
        trader.review_enabled = True if req.review_enabled is None else req.review_enabled
        trader.learned_restriction_hold = bool(req.learned_restriction_hold)
        trader.web_search_enabled = bool(req.web_search_enabled) and endpoint.supports_search
        win = WakeWindow.parse(req.wake_window)
        trader.wake_window = win.text() if win is not None else None


class TraderActionService:
    """Owner action panel: owner_note, manual wake, on-demand review, and manual debrief."""

    def __init__(
        self,
        trader_service: TraderService,
        repo: TraderRepository,
        *,
        scheduler: TraderScheduler | None = None,
        review_scheduler: ReviewSchedulerHookProtocol | None = None,
        review_runner: ReviewRunnerHookProtocol | None = None,
        debrief_runner: DebriefRunnerHookProtocol | None = None,
        messages: MessageCatalog | None = None,
    ) -> None:
        self._trader_service = trader_service
        self._repo = repo
        self._scheduler = scheduler
        self._review_scheduler = review_scheduler
        self._review_runner = review_runner
        self._debrief_runner = debrief_runner
        self._messages = messages or get_message_catalog()

    async def save_note(
        self, user_id: int, trader_id: int, note: str | None, rounds: int | None
    ) -> TraderActionResult:
        t = await self._trader_service.owned(user_id, trader_id)
        if t is None:
            return TraderActionResult(ok=False, message=self._messages.get("trader.notFound"))
        if not note or not note.strip():
            return TraderActionResult(ok=False, message=self._messages.get("trader.note.empty"))
        text = note.strip()
        truncated = len(text) > MAX_NOTE_CHARS
        if truncated:
            text = text[:MAX_NOTE_CHARS]
        n = 1 if rounds is None else max(1, min(rounds, MAX_NOTE_ROUNDS))
        covered = t.owner_note is not None
        await self._repo.update_trader_fields(t.id, {"owner_note": text, "owner_note_rounds": n})
        msg = self._messages.get("trader.note.saved", vars={"n": n})
        if covered:
            msg += self._messages.get("trader.note.savedCovered")
        if truncated:
            msg += self._messages.get("trader.note.savedTruncated", vars={"max": MAX_NOTE_CHARS})
        return TraderActionResult(ok=True, message=msg)

    async def clear_note(self, user_id: int, trader_id: int) -> TraderActionResult:
        t = await self._trader_service.owned(user_id, trader_id)
        if t is None:
            return TraderActionResult(ok=False, message=self._messages.get("trader.notFound"))
        if t.owner_note is None:
            return TraderActionResult(ok=True, message=self._messages.get("trader.note.none"))
        await self._repo.update_trader_fields(t.id, {"owner_note": None, "owner_note_rounds": 0})
        return TraderActionResult(ok=True, message=self._messages.get("trader.note.cleared"))

    def wake_blocked_reason(self, t: AiTraderRecord, lang: AgentLang) -> str | None:
        if t.status == STATUS_LIQUIDATED:
            return self._messages.get("trader.wake.liquidated", lang=lang)
        if t.status != STATUS_RUNNING:
            why = (
                ""
                if not t.paused_reason
                else self._messages.get("trader.wake.pausedWhy", vars={"reason": t.paused_reason}, lang=lang)
            )
            return self._messages.get("trader.wake.paused", vars={"why": why}, lang=lang)
        if self._scheduler is not None:
            return self._scheduler.manual_wake_blocked_reason(t, lang)
        return None

    async def wake(self, user_id: int, trader_id: int) -> TraderActionResult:
        t = await self._trader_service.owned(user_id, trader_id)
        if t is None:
            return TraderActionResult(ok=False, message=self._messages.get("trader.notFound"))
        lang = RequestLang.current()
        blocked = self.wake_blocked_reason(t, lang)
        if blocked is not None:
            return TraderActionResult(ok=False, message=blocked)
        if self._scheduler is None:
            return TraderActionResult(ok=False, message=self._messages.get("trader.wake.busy"))
        why = await self._scheduler.try_manual_wake(t, lang)
        if why is not None:
            return TraderActionResult(ok=False, message=why)
        return TraderActionResult(ok=True, message=self._messages.get("trader.wake.started"))

    async def review(self, user_id: int, trader_id: int) -> TraderActionResult:
        t = await self._trader_service.owned(user_id, trader_id)
        if t is None:
            return TraderActionResult(ok=False, message=self._messages.get("trader.notFound"))
        if self._review_scheduler is not None and self._review_scheduler.is_busy(t.id):
            return TraderActionResult(ok=False, message=self._messages.get("trader.review.busy"))
        at = now_ms()
        if self._review_runner is not None and not await self._review_runner.has_material(t, at):
            return TraderActionResult(ok=True, message=self._messages.get("trader.review.noMaterial"))
        if self._review_scheduler is not None and not self._review_scheduler.try_occupy(t.id):
            return TraderActionResult(ok=False, message=self._messages.get("trader.review.busy"))

        async def _run() -> None:
            try:
                fresh = await self._repo.get_trader(t.id)
                if fresh is not None and self._review_runner is not None:
                    await self._review_runner.review(fresh, at)
            finally:
                if self._review_scheduler is not None:
                    self._review_scheduler.release(t.id)

        asyncio.create_task(_run())
        return TraderActionResult(ok=True, message=self._messages.get("trader.review.started"))

    async def debrief(self, user_id: int, trader_id: int, position_id: int) -> TraderActionResult:
        t = await self._trader_service.owned(user_id, trader_id)
        if t is None:
            return TraderActionResult(ok=False, message=self._messages.get("trader.notFound"))
        if self._review_scheduler is not None and not self._review_scheduler.try_occupy(t.id):
            return TraderActionResult(ok=False, message=self._messages.get("trader.review.busy"))

        started = False
        try:
            fresh = await self._repo.get_trader(t.id)
            if fresh is None:
                return TraderActionResult(ok=False, message=self._messages.get("trader.notFound"))
            if self._debrief_runner is None:
                return TraderActionResult(ok=False, message=self._messages.get("trader.debrief.notFound"))
            due, refusal = await self._debrief_runner.manual_due(fresh, position_id, now_ms())
            if due is None:
                return TraderActionResult(ok=False, message=self._messages.get(refusal or "trader.debrief.notFound"))
            pos_symbol = str(due.position.get("symbol", ""))
            pos_closed_ms = dt_to_ms(due.position.get("updatedAt") or due.position.get("updated_at"))
            if self._scheduler is not None and self._scheduler.running_at(fresh.id, pos_symbol, pos_closed_ms):
                return TraderActionResult(ok=False, message=self._messages.get("trader.debrief.roundRunning"))

            async def _run() -> None:
                try:
                    assert self._debrief_runner is not None
                    await self._debrief_runner.debrief(fresh, due)
                finally:
                    if self._review_scheduler is not None:
                        self._review_scheduler.release(fresh.id)

            asyncio.create_task(_run())
            started = True
            return TraderActionResult(ok=True, message=self._messages.get("trader.debrief.started"))
        finally:
            if not started and self._review_scheduler is not None:
                self._review_scheduler.release(t.id)

    async def panel(self, user_id: int, trader_id: int) -> TraderActionPanel | None:
        t = await self._trader_service.owned(user_id, trader_id)
        if t is None:
            return None
        lang = RequestLang.current()
        last_wake = await self._repo.latest_decision(t.id, t.round_no, WAKE_KINDS)
        last_review = await self._repo.latest_decision(t.id, t.round_no, [KIND_REVIEW])
        today_wakes = await self._repo.count_today_wakes(
            t.id, t.round_no, sgt_day_start_ms(now_ms()), WAKE_KINDS
        )
        has_mat = (
            await self._review_runner.has_material(t, now_ms())
            if self._review_runner is not None
            else False
        )
        review_blocked = (
            self._messages.get("trader.review.busy")
            if (self._review_scheduler is not None and self._review_scheduler.is_busy(t.id))
            else None
        )
        return TraderActionPanel(
            name=t.name,
            status=t.status,
            paused_reason=t.paused_reason,
            last_wake_at=dt_to_ms(last_wake.created_at) if last_wake is not None else None,
            next_wake_at=self._scheduler.next_routine_wake_at(t) if self._scheduler is not None else None,
            wake_blocked_reason=self.wake_blocked_reason(t, lang),
            today_wakes=today_wakes,
            last_review_at=dt_to_ms(last_review.created_at) if last_review is not None else None,
            last_review_status=last_review.status if last_review is not None else None,
            has_review_material=has_mat,
            review_blocked_reason=review_blocked,
            note=t.owner_note,
            note_rounds=t.owner_note_rounds,
            note_max_rounds=MAX_NOTE_ROUNDS,
            note_max_chars=MAX_NOTE_CHARS,
        )


async def reconcile_trader_plans_with_events(
    repo: TraderRepository,
    sim_client: SimTradeClientProtocol,
    trader: AiTraderRecord,
    *,
    open_positions: Sequence[dict[str, Any]] | None = None,
    closed_positions: Sequence[dict[str, Any]] | None = None,
    pending_orders: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[AiTraderPlanRecord], list[dict[str, Any]]]:
    """Reconcile `ai_trader_plan` with `wiib-sim` and emit structured lifecycle events."""
    live_plans = await repo.list_plans(trader.id, trader.round_no, status=PLAN_STATUS_LIVE)
    if not live_plans or trader.sim_user_id is None:
        return live_plans, []

    open_list = (
        list(open_positions)
        if open_positions is not None
        else await sim_client.get_all_positions(trader.sim_user_id)
    )
    closed_list = (
        list(closed_positions)
        if closed_positions is not None
        else await sim_client.get_closed_positions(trader.sim_user_id, limit=200)
    )
    pending_list = (
        list(pending_orders)
        if pending_orders is not None
        else await sim_client.get_pending_orders(trader.sim_user_id, None)
    )

    all_plans = await repo.list_plans(trader.id, trader.round_no)
    claimed_pos_ids = {p.position_id for p in all_plans if p.position_id is not None}

    open_by_id = {int(p["id"]): p for p in open_list if p.get("id") is not None}
    closed_by_id = {int(p["id"]): p for p in closed_list if p.get("id") is not None}
    pending_keys: set[tuple[str, str]] = set()
    pending_groups: set[str] = set()
    for o in pending_list:
        sym = str(o.get("symbol", "")).upper()
        oside = str(o.get("orderSide") or o.get("order_side") or "").upper()
        if sym and oside.startswith("OPEN_"):
            pending_keys.add((sym, oside.removeprefix("OPEN_")))
        gid = o.get("groupId") or o.get("group_id")
        if gid:
            pending_groups.add(str(gid))

    remaining_live: list[AiTraderPlanRecord] = []
    events: list[dict[str, Any]] = []
    for plan in live_plans:
        sym = plan.symbol.upper()
        side = plan.side.upper()

        if plan.position_id is None:
            matched_open = next(
                (
                    p
                    for p in open_list
                    if p.get("id") is not None
                    and int(p["id"]) not in claimed_pos_ids
                    and str(p.get("symbol", "")).upper() == sym
                    and str(p.get("side", "")).upper() == side
                ),
                None,
            )
            if matched_open is not None:
                pid = int(matched_open["id"])
                await repo.link_plan_position(plan.id, pid)
                plan.position_id = pid
                claimed_pos_ids.add(pid)
                remaining_live.append(plan)
                events.append({"type": "FILLED", "plan": plan})
                continue

            closed_matches = [
                p
                for p in closed_list
                if p.get("id") is not None
                and int(p["id"]) not in claimed_pos_ids
                and str(p.get("symbol", "")).upper() == sym
                and str(p.get("side", "")).upper() == side
                and dt_to_ms(p.get("createdAt") or p.get("created_at")) >= plan.opened_wake_time - 60_000
            ]
            if closed_matches:
                closed_matches.sort(key=lambda p: int(p["id"]))
                chosen = closed_matches[0]
                pid = int(chosen["id"])
                close_ms = dt_to_ms(chosen.get("updatedAt") or chosen.get("updated_at")) or now_ms()
                await repo.close_plan(plan.id, close_ms, position_id=pid)
                plan.position_id = pid
                plan.status = PLAN_STATUS_CLOSED
                plan.closed_wake_time = close_ms
                claimed_pos_ids.add(pid)
                events.append({"type": "CLOSED", "plan": plan, "position": chosen})
                continue

            has_pending = (sym, side) in pending_keys or (
                plan.order_group is not None and plan.order_group in pending_groups
            )
            if not has_pending:
                close_ms = now_ms()
                await repo.close_plan(plan.id, close_ms)
                plan.status = PLAN_STATUS_CLOSED
                plan.closed_wake_time = close_ms
                events.append({"type": "CANCELLED", "plan": plan})
                continue

            remaining_live.append(plan)
            continue

        if plan.position_id in open_by_id:
            remaining_live.append(plan)
            continue

        closed_pos = closed_by_id.get(plan.position_id)
        if closed_pos is not None:
            close_ms = dt_to_ms(closed_pos.get("updatedAt") or closed_pos.get("updated_at")) or now_ms()
            await repo.close_plan(plan.id, close_ms, position_id=plan.position_id)
            plan.status = PLAN_STATUS_CLOSED
            plan.closed_wake_time = close_ms
            events.append({"type": "CLOSED", "plan": plan, "position": closed_pos})
            continue

        remaining_live.append(plan)

    return remaining_live, events


async def reconcile_trader_plans(
    repo: TraderRepository,
    sim_client: SimTradeClientProtocol,
    trader: AiTraderRecord,
    *,
    open_positions: Sequence[dict[str, Any]] | None = None,
    closed_positions: Sequence[dict[str, Any]] | None = None,
    pending_orders: Sequence[dict[str, Any]] | None = None,
) -> list[AiTraderPlanRecord]:
    """Keep `ai_trader_plan` LIVE/CLOSED status and `position_id` in sync with `wiib-sim` positions."""
    live, _ = await reconcile_trader_plans_with_events(
        repo,
        sim_client,
        trader,
        open_positions=open_positions,
        closed_positions=closed_positions,
        pending_orders=pending_orders,
    )
    return live


def _find_close_decision(
    decisions: Sequence[AiTraderDecisionRecord], position_id: int
) -> TradeDecisionRef | None:
    """Locate the manual/preset decision that closed `position_id` (if any)."""
    for d in decisions:
        if not d.actions_json:
            continue
        try:
            actions = json.loads(d.actions_json)
        except Exception:
            continue
        if not isinstance(actions, list):
            continue
        for act in actions:
            if not isinstance(act, dict):
                continue
            tool = str(act.get("tool", ""))
            if tool not in ("close_position", "reverse_position", "preset"):
                continue
            if act.get("status") not in ("ok", "partial"):
                continue
            args = act.get("args") if isinstance(act.get("args"), dict) else {}
            target_pid = args.get("positionId") or act.get("positionId")
            if target_pid is not None and int(target_pid) == position_id:
                reason = args.get("reason") or act.get("reason")
                return TradeDecisionRef(
                    id=d.id,
                    wake_time=d.wake_time,
                    kind=d.kind,
                    reason=str(reason) if reason else None,
                )
    return None


def to_plan_view(p: AiTraderPlanRecord) -> AiTraderPlanView:
    return AiTraderPlanView(
        id=p.id,
        trader_id=p.trader_id,
        round_no=p.round_no,
        symbol=p.symbol,
        side=p.side,
        play_type=p.play_type,
        signals_used=p.signals_used,
        invalidation_condition=p.invalidation_condition,
        entry_price=p.entry_price,
        stop_loss_price=p.stop_loss_price,
        take_profits_json=p.take_profits_json,
        entries_json=p.entries_json,
        opened_wake_time=p.opened_wake_time,
        revisions_json=p.revisions_json,
        stale=p.stale,
    )


def to_watch_view(w: AiTraderWatchRecord) -> TraderWatchView:
    return TraderWatchView(
        id=w.id,
        symbol=w.symbol,
        for_symbol=w.for_symbol,
        kind=w.kind,
        level=w.level,
        period=w.period,
        at_time=w.at_time,
        note=w.note,
        action_json=w.action_json,
        created_wake_time=w.created_wake_time,
    )


def to_decision_view(d: AiTraderDecisionRecord) -> AiTraderDecisionView:
    created = d.created_at.isoformat() if isinstance(d.created_at, datetime) else str(d.created_at)
    return AiTraderDecisionView(
        id=d.id,
        trader_id=d.trader_id,
        round_no=d.round_no,
        wake_time=d.wake_time,
        interval_code=d.interval_code,
        kind=d.kind,
        symbol=d.symbol,
        position_id=d.position_id,
        status=d.status,
        equity=d.equity,
        reasoning=d.reasoning,
        actions_json=d.actions_json,
        tool_calls=d.tool_calls,
        model_calls=d.model_calls,
        prompt_tokens=d.prompt_tokens,
        completion_tokens=d.completion_tokens,
        total_tokens=d.total_tokens,
        cached_tokens=d.cached_tokens,
        latency_ms=d.latency_ms,
        error=d.error,
        created_at=created,
        has_trace=d.has_trace,
    )


class TradeRecordService:
    """Pairs closed sim positions with `ai_trader_plan`, open/close decisions, debrief & review refs."""

    def __init__(
        self,
        repo: TraderRepository,
        sim_client: SimTradeClientProtocol,
        debrief_runner: DebriefRunnerHookProtocol | None = None,
    ) -> None:
        self._repo = repo
        self._sim = sim_client
        self._debrief_runner = debrief_runner

    async def closed_trades(self, trader: AiTraderRecord) -> list[TradeRecordView]:
        if trader.sim_user_id is None:
            return []
        closed = await self._sim.get_closed_positions(trader.sim_user_id, limit=200)
        if not closed:
            return []
        await reconcile_trader_plans(self._repo, self._sim, trader, closed_positions=closed)
        plans = await self._repo.list_plans(trader.id, trader.round_no)
        plan_by_pos: dict[int, AiTraderPlanRecord] = {
            p.position_id: p for p in plans if p.position_id is not None
        }
        pos_ids = [int(p["id"]) for p in closed if p.get("id") is not None]
        debriefs = await self._repo.list_debrief_attempts(trader.id, trader.round_no, pos_ids)
        debrief_by_pos: dict[int, list[AiTraderDecisionRecord]] = {}
        for d in debriefs:
            if d.position_id is not None:
                debrief_by_pos.setdefault(d.position_id, []).append(d)

        decisions = await self._repo.list_decisions(trader.id, trader.round_no, limit=100)
        decisions_by_id = {d.id: d for d in decisions}
        wake_by_time: dict[int, AiTraderDecisionRecord] = {}
        for d in decisions:
            if d.kind in WAKE_KINDS:
                wake_by_time.setdefault(d.wake_time, d)

        out: list[TradeRecordView] = []
        now = now_ms()
        for pos in closed:
            pid = int(pos["id"])
            plan = plan_by_pos.get(pid)
            attempts = debrief_by_pos.get(pid, [])
            ok_debrief = next((d for d in attempts if d.status == DECISION_STATUS_OK), None)
            err_debrief = next((d for d in reversed(attempts) if d.status != DECISION_STATUS_OK), None)
            review_ref: TradeDecisionRef | None = None
            if plan is not None and plan.review_id is not None and plan.review_id in decisions_by_id:
                rd = decisions_by_id[plan.review_id]
                review_ref = TradeDecisionRef(id=rd.id, wake_time=rd.wake_time, kind=rd.kind)

            opened_at = dt_to_ms(pos.get("createdAt") or pos.get("created_at"))
            closed_at = dt_to_ms(pos.get("updatedAt") or pos.get("updated_at"))
            close_manner = infer_close_manner(pos)
            open_dec_rec = wake_by_time.get(plan.opened_wake_time) if plan is not None else None
            open_decision = (
                TradeDecisionRef(id=open_dec_rec.id, wake_time=open_dec_rec.wake_time, kind=open_dec_rec.kind)
                if open_dec_rec is not None
                else None
            )
            close_decision = _find_close_decision(decisions, pid) if close_manner == "manual" else None
            debriefing = (
                self._debrief_runner.is_running_position(trader.id, pid)
                if self._debrief_runner is not None
                else False
            )
            debriefable = (
                plan is not None
                and not plan.stale
                and ok_debrief is None
                and not debriefing
                and (now - closed_at >= 600_000)
            )
            out.append(
                TradeRecordView(
                    position_id=pid,
                    symbol=str(pos.get("symbol", "")),
                    side=str(pos.get("side", "LONG")),
                    leverage=int(pos["leverage"]) if pos.get("leverage") is not None else None,
                    entry_price=Decimal(str(pos.get("entryPrice") or pos.get("entry_price") or "0")),
                    closed_price=(
                        Decimal(str(pos["closedPrice"]))
                        if pos.get("closedPrice") is not None
                        else (Decimal(str(pos["closed_price"])) if pos.get("closed_price") is not None else None)
                    ),
                    closed_pnl=(
                        Decimal(str(pos["closedPnl"]))
                        if pos.get("closedPnl") is not None
                        else (Decimal(str(pos["closed_pnl"])) if pos.get("closed_pnl") is not None else None)
                    ),
                    opened_at=opened_at,
                    closed_at=closed_at,
                    close_manner_key=close_manner,
                    plan=to_plan_view(plan) if plan is not None else None,
                    open_decision=open_decision,
                    close_decision=close_decision,
                    debrief=(
                        TradeDecisionRef(id=ok_debrief.id, wake_time=ok_debrief.wake_time, kind=KIND_DEBRIEF)
                        if ok_debrief is not None
                        else None
                    ),
                    debriefable=debriefable,
                    debriefing=debriefing,
                    debrief_error=err_debrief.error if (ok_debrief is None and err_debrief is not None) else None,
                    review=review_ref,
                    review_due_at=None,
                )
            )
        return out
