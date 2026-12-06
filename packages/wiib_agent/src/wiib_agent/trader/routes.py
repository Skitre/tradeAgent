"""All `/api/ai/trader/**` owner & public arena REST + SSE endpoints (31 endpoints total)."""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from wiib_agent.devices.protocols import DefaultUserLangResolver, UserLangResolverProtocol, dt_to_ms
from wiib_agent.trader.live_hub import TraderLiveHub
from wiib_agent.trader.models import (
    STATUS_RUNNING,
    WAKE_KINDS,
    AiTraderDecisionView,
    ExperiencePinRequest,
    ExperienceRetireRequest,
    NoteRequest,
    PlanStaleRequest,
    PromptPreviewRequest,
    ResetRequest,
    TraderActionPanel,
    TraderActionResult,
    TraderDetailView,
    TraderEquityPoint,
    TraderOwnerView,
    TraderPublicView,
    TraderSpec,
    TraderUpsertRequest,
    WakeIntervals,
    WakeWindow,
)
from wiib_agent.trader.runner import TraderScheduler
from wiib_agent.trader.service import (
    LedgerHookProtocol,
    TraderActionService,
    TradeRecordService,
    TraderPromptAssembler,
    TraderService,
    to_decision_view,
    to_plan_view,
    to_watch_view,
)
from wiib_common.auth import get_current_user_id, get_optional_user_id
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.schemas import Result

logger = logging.getLogger(__name__)


def create_trader_router(
    *,
    trader_service: TraderService | None = None,
    action_service: TraderActionService | None = None,
    trade_record_service: TradeRecordService | None = None,
    prompt_assembler: TraderPromptAssembler | None = None,
    live_hub: TraderLiveHub | None = None,
    scheduler: TraderScheduler | None = None,
    ledger: LedgerHookProtocol | None = None,
    sim_client: Any | None = None,
    lang_resolver: UserLangResolverProtocol | None = None,
    messages: MessageCatalog | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/ai/trader", tags=["AI Trader"])
    msg_cat = messages or get_message_catalog()
    default_lang = lang_resolver or DefaultUserLangResolver()
    default_assembler = prompt_assembler or TraderPromptAssembler()

    def _svc(req: Request) -> TraderService:
        s = trader_service or getattr(req.app.state, "trader_service", None)
        if s is None:
            raise RuntimeError("app.state.trader_service is not configured")
        return s

    def _actions(req: Request) -> TraderActionService:
        a = action_service or getattr(req.app.state, "trader_action_service", None)
        if a is None:
            raise RuntimeError("app.state.trader_action_service is not configured")
        return a

    def _trades(req: Request) -> TradeRecordService | None:
        return trade_record_service or getattr(req.app.state, "trade_record_service", None)

    def _hub(req: Request) -> TraderLiveHub:
        h = live_hub or getattr(req.app.state, "trader_live_hub", None)
        if h is None:
            raise RuntimeError("app.state.trader_live_hub is not configured")
        return h

    def _sched(req: Request) -> TraderScheduler | None:
        return scheduler or getattr(req.app.state, "trader_scheduler", None)

    def _ledger(req: Request) -> LedgerHookProtocol | None:
        return ledger or getattr(req.app.state, "experience_ledger", None)

    def _sim(req: Request) -> Any:
        return sim_client or getattr(req.app.state, "sim_trade_client", None)

    def _lang(req: Request) -> UserLangResolverProtocol:
        return getattr(req.app.state, "user_lang_resolver", default_lang)

    # ==================== Owner Endpoints ====================

    @router.get("/mine")
    async def mine(request: Request, user_id: int = Depends(get_current_user_id)) -> Result[list[TraderOwnerView]]:
        svc = _svc(request)
        traders = await svc.list_mine(user_id)
        views = [await svc.owner_view(t, user_id) for t in traders]
        return Result.ok(views)

    @router.post("/prompt-template")
    async def prompt_template(
        body: PromptPreviewRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[str]:
        interval = body.interval_code if (body.interval_code and body.interval_code.strip()) else WakeIntervals.DEFAULT
        symbols = body.symbols if (body.symbols and body.symbols.strip()) else "BTCUSDT"
        spec = body.spec or TraderSpec.defaults()
        win_text: str | None = None
        try:
            parsed = WakeWindow.parse(body.wake_window)
            win_text = parsed.text() if parsed is not None else None
        except ValueError:
            win_text = None
        lang = await _lang(request).of(user_id)
        return Result.ok(default_assembler.template_preview(lang, interval, symbols, spec, win_text))

    @router.get("/default-instructions")
    async def default_instructions(
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[str]:
        lang = await _lang(request).of(user_id)
        return Result.ok(default_assembler.default_instructions(lang))

    @router.post("")
    async def create_trader(
        body: TraderUpsertRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[int]:
        trader_id, err = await _svc(request).create(user_id, body)
        return Result.ok(trader_id) if err is None else Result.fail(ErrorCode.SYSTEM_ERROR.code, err)

    # ==================== Public Arena (static route BEFORE /{trader_id}) ====================

    @router.get("/arena")
    async def arena(
        request: Request,
        viewer_id: int | None = Depends(get_optional_user_id),
    ) -> Result[list[TraderPublicView]]:
        svc = _svc(request)
        all_traders = await svc.all()
        views = [await svc.public_view(t, viewer_id) for t in all_traders]
        views.sort(key=lambda v: v.pnl_pct, reverse=True)
        return Result.ok(views)

    # ==================== Owner Parameterized Endpoints ====================

    @router.put("/{trader_id}/config")
    async def update_config(
        trader_id: int,
        body: TraderUpsertRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        err = await _svc(request).update_config(user_id, trader_id, body)
        return Result.ok(None) if err is None else Result.fail(ErrorCode.SYSTEM_ERROR.code, err)

    @router.post("/{trader_id}/start")
    async def start_trader(
        trader_id: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        err = await _svc(request).start(user_id, trader_id)
        return Result.ok(None) if err is None else Result.fail(ErrorCode.SYSTEM_ERROR.code, err)

    @router.post("/{trader_id}/pause")
    async def pause_trader(
        trader_id: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        err = await _svc(request).pause(user_id, trader_id)
        return Result.ok(None) if err is None else Result.fail(ErrorCode.SYSTEM_ERROR.code, err)

    @router.post("/{trader_id}/reset")
    async def reset_trader(
        trader_id: int,
        request: Request,
        body: ResetRequest | None = None,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        carry = True if (body is None or body.carry_notes is None) else body.carry_notes
        err = await _svc(request).reset(user_id, trader_id, carry)
        return Result.ok(None) if err is None else Result.fail(ErrorCode.SYSTEM_ERROR.code, err)

    @router.delete("/{trader_id}")
    async def delete_trader(
        trader_id: int,
        request: Request,
        confirm_name: str | None = Query(default=None, alias="confirmName"),
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        err = await _svc(request).delete(user_id, trader_id, confirm_name)
        return Result.ok(None) if err is None else Result.fail(ErrorCode.SYSTEM_ERROR.code, err)

    @router.post("/{trader_id}/plan/{plan_id}/stale")
    async def set_plan_stale(
        trader_id: int,
        plan_id: int,
        body: PlanStaleRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        if body.stale is None:
            return Result.fail(ErrorCode.PARAM_ERROR.code, msg_cat.get("trader.plan.staleRequired"))
        err = await _svc(request).set_plan_stale(user_id, trader_id, plan_id, body.stale)
        return Result.ok(None) if err is None else Result.fail(ErrorCode.SYSTEM_ERROR.code, err)

    # ==================== Experience Ledger (Owner) ====================

    @router.get("/{trader_id}/experiences")
    async def list_experiences(
        trader_id: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[list[Any]]:
        t = await _svc(request).owned(user_id, trader_id)
        if t is None:
            return Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("trader.notFound"))
        ldg = _ledger(request)
        if ldg is None:
            return Result.ok([])
        entries = await ldg.all(t.id, t.round_no)
        tallies = await ldg.tallies(entries)
        views = []
        for e in entries:
            tally = tallies[e.id]
            shown = (e.status == "ACTIVE") and (
                e.kind == "RULE" or (e.kind == "GAP" and tally.broken >= 2)
            )
            views.append(
                {
                    "id": e.id,
                    "roundNo": e.round_no,
                    "playType": e.play_type,
                    "kind": e.kind,
                    "slot": e.slot,
                    "direction": e.direction,
                    "text": e.text,
                    "evidence": e.evidence,
                    "status": e.status,
                    "pinned": e.pinned,
                    "retireReason": e.retire_reason,
                    "sourceId": e.source_id,
                    "citedOpen": e.cited_open,
                    "citedHold": e.cited_hold,
                    "segmentNo": e.segment_no,
                    "idleReviews": e.idle_reviews,
                    "createdAt": e.created_at.isoformat() if hasattr(e.created_at, "isoformat") else str(e.created_at),
                    "shown": shown,
                    "tally": tally.to_camel_dict() if hasattr(tally, "to_camel_dict") else tally,
                }
            )
        return Result.ok(views)

    async def _exp_op(request: Request, user_id: int, trader_id: int, fn: Any) -> Result[None]:
        t = await _svc(request).owned(user_id, trader_id)
        if t is None:
            return Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("trader.notFound"))
        ldg = _ledger(request)
        if ldg is None or not await fn(ldg, t):
            return Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("trader.experience.notFound"))
        await ldg.write_memory(t, await _lang(request).of(user_id))
        return Result.ok(None)

    @router.post("/{trader_id}/experience/{eid}/pin")
    async def pin_experience(
        trader_id: int,
        eid: int,
        body: ExperiencePinRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        if body.pinned is None:
            return Result.fail(ErrorCode.PARAM_ERROR.code, msg_cat.get("trader.experience.pinnedRequired"))
        return await _exp_op(request, user_id, trader_id, lambda ldg, t: ldg.pin(t.id, eid, body.pinned))

    @router.post("/{trader_id}/experience/{eid}/retire")
    async def retire_experience(
        trader_id: int,
        eid: int,
        body: ExperienceRetireRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        if not body.reason or not body.reason.strip():
            return Result.fail(ErrorCode.PARAM_ERROR.code, msg_cat.get("trader.experience.reasonRequired"))
        return await _exp_op(request, user_id, trader_id, lambda ldg, t: ldg.retire_by_owner(t.id, eid, body.reason))

    @router.post("/{trader_id}/experience/{eid}/revive")
    async def revive_experience(
        trader_id: int,
        eid: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        return await _exp_op(request, user_id, trader_id, lambda ldg, t: ldg.revive(t.id, eid))

    @router.delete("/{trader_id}/experience/{eid}")
    async def delete_experience(
        trader_id: int,
        eid: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        return await _exp_op(request, user_id, trader_id, lambda ldg, t: ldg.delete(t.id, eid))

    # ==================== Action Panel (Owner) ====================

    @router.get("/{trader_id}/action-panel")
    async def action_panel(
        trader_id: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[TraderActionPanel]:
        panel = await _actions(request).panel(user_id, trader_id)
        if panel is None:
            return Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("trader.notFound"))
        return Result.ok(panel)

    @router.post("/{trader_id}/note")
    async def save_note(
        trader_id: int,
        body: NoteRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[TraderActionResult]:
        return Result.ok(await _actions(request).save_note(user_id, trader_id, body.note, body.rounds))

    @router.delete("/{trader_id}/note")
    async def clear_note(
        trader_id: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[TraderActionResult]:
        return Result.ok(await _actions(request).clear_note(user_id, trader_id))

    @router.post("/{trader_id}/wake")
    async def wake_trader(
        trader_id: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[TraderActionResult]:
        return Result.ok(await _actions(request).wake(user_id, trader_id))

    @router.post("/{trader_id}/review")
    async def review_trader(
        trader_id: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[TraderActionResult]:
        return Result.ok(await _actions(request).review(user_id, trader_id))

    @router.post("/{trader_id}/debrief/{position_id}")
    async def debrief_position(
        trader_id: int,
        position_id: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[TraderActionResult]:
        return Result.ok(await _actions(request).debrief(user_id, trader_id, position_id))

    # ==================== Live SSE & Trace (Owner-only) ====================

    @router.get("/{trader_id}/live")
    async def live_stream(
        trader_id: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> StreamingResponse:
        t = await _svc(request).by_id(trader_id)
        if t is None:
            raise BizException(ErrorCode.NOT_FOUND, msg_cat.get("trader.notFound"))
        if t.user_id != user_id:
            raise BizException(ErrorCode.FORBIDDEN, msg_cat.get("trader.notOwner"))
        channel = _hub(request).subscribe_trader(trader_id)
        return channel.to_streaming_response()

    @router.get("/{trader_id}/decisions/{decision_id}/trace")
    async def decision_trace(
        trader_id: int,
        decision_id: int,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[dict[str, Any] | None]:
        svc = _svc(request)
        t = await svc.by_id(trader_id)
        d = await svc.trace(decision_id)
        if t is None or d is None or d.trader_id != trader_id or t.user_id != user_id or not d.trace_json:
            return Result.ok(None)
        return Result.ok(json.loads(d.trace_json))

    # ==================== Public Arena Detail & Read Endpoints ====================

    @router.get("/{trader_id}")
    async def trader_detail(
        trader_id: int,
        request: Request,
        viewer_id: int | None = Depends(get_optional_user_id),
    ) -> Result[TraderDetailView]:
        svc = _svc(request)
        t = await svc.by_id(trader_id)
        if t is None:
            return Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("trader.notFound"))
        positions: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        sim = _sim(request)
        if sim is not None and t.sim_user_id is not None:
            try:
                positions = await sim.get_all_positions(t.sim_user_id)
                pending = await sim.get_pending_orders(t.sim_user_id, None)
            except Exception:
                pass
        plans = [to_plan_view(p) for p in await svc.plans(t, open_positions=positions, pending_orders=pending)]
        watches = [to_watch_view(w) for w in await svc.armed_watches(t)]
        sched = _sched(request)
        next_wake = sched.next_routine_wake_at(t) if (sched is not None and t.status == STATUS_RUNNING) else None
        return Result.ok(
            TraderDetailView(
                trader=await svc.public_view(t, viewer_id),
                positions=positions,
                pending_orders=pending,
                plans=plans,
                memory=t.memory,
                last_review_at=await svc.latest_review_time(trader_id),
                next_wake_at=next_wake,
                watches=watches,
            )
        )

    @router.get("/{trader_id}/decisions")
    async def trader_decisions(
        trader_id: int,
        request: Request,
        limit: int = Query(default=50),
        before: int | None = Query(default=None),
        round: int | None = Query(default=None),
        from_ms: int | None = Query(default=None, alias="from"),
        to_ms: int | None = Query(default=None, alias="to"),
        wake_only: bool = Query(default=False, alias="wakeOnly"),
    ) -> Result[list[AiTraderDecisionView]]:
        rows = await _svc(request).decisions(
            trader_id,
            limit=limit,
            before=before,
            round_no=round,
            from_ms=from_ms,
            to_ms=to_ms,
            kinds=WAKE_KINDS if wake_only else None,
        )
        return Result.ok([to_decision_view(d) for d in rows])

    @router.get("/{trader_id}/token-usage")
    async def token_usage(
        trader_id: int,
        request: Request,
        round: int | None = Query(default=None),
        from_ms: int | None = Query(default=None, alias="from"),
        to_ms: int | None = Query(default=None, alias="to"),
    ) -> Result[int | None]:
        return Result.ok(await _svc(request).sum_tokens(trader_id, round_no=round, from_ms=from_ms, to_ms=to_ms))

    @router.get("/{trader_id}/trades")
    async def trader_trades(trader_id: int, request: Request) -> Result[list[Any]]:
        t = await _svc(request).by_id(trader_id)
        if t is None:
            return Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("trader.notFound"))
        trs = _trades(request)
        if trs is None:
            return Result.ok([])
        try:
            return Result.ok(await trs.closed_trades(t))
        except Exception as exc:
            logger.warning("[TraderRoutes] closed_trades failed traderId=%s: %s", trader_id, exc, exc_info=True)
            return Result.ok([])

    @router.get("/{trader_id}/ledger")
    async def trader_ledger(
        trader_id: int,
        request: Request,
        before_id: int | None = Query(default=None, alias="beforeId"),
        limit: int = Query(default=50),
    ) -> Result[list[dict[str, Any]]]:
        t = await _svc(request).by_id(trader_id)
        if t is None:
            return Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("trader.notFound"))
        sim = _sim(request)
        if sim is None or t.sim_user_id is None:
            return Result.ok([])
        return Result.ok(await sim.get_ledger(t.sim_user_id, before_id=before_id, limit=min(max(limit, 1), 100)))

    @router.get("/{trader_id}/position-history")
    async def trader_position_history(
        trader_id: int,
        request: Request,
        page_num: int = Query(default=1, alias="pageNum"),
        page_size: int = Query(default=20, alias="pageSize"),
    ) -> Result[dict[str, Any]]:
        t = await _svc(request).by_id(trader_id)
        if t is None:
            return Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("trader.notFound"))
        sim = _sim(request)
        if sim is None or t.sim_user_id is None:
            return Result.ok({"records": [], "total": 0, "size": page_size, "current": page_num, "pages": 0})
        return Result.ok(
            await sim.get_position_history(t.sim_user_id, page_num=page_num, page_size=min(max(page_size, 1), 100))
        )

    @router.get("/{trader_id}/equity-curve")
    async def trader_equity_curve(
        trader_id: int,
        request: Request,
        round: int | None = Query(default=None),
    ) -> Result[list[TraderEquityPoint]]:
        svc = _svc(request)
        t = await svc.by_id(trader_id)
        if t is None:
            return Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("trader.notFound"))
        rows = await svc.equity_curve(t, round_no=round)
        points = [
            TraderEquityPoint(at=dt_to_ms(d.created_at), equity=d.equity)
            for d in rows
            if d.equity is not None
        ]
        return Result.ok(points)

    return router


router = create_trader_router()
