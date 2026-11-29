"""All 14 `/api/ai/workbench/**` REST & SSE endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import Field

from wiib_agent.chat.child_runs import ChildRunView, WorkbenchPrefsView
from wiib_agent.chat.concurrency import WorkbenchChatMessageView, WorkbenchSessionSummary
from wiib_agent.chat.workbench import ChatIntent, WorkbenchService
from wiib_common.auth import get_current_user_id
from wiib_common.enums import ErrorCode
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.schemas import CamelModel, Result


class WorkbenchChatRequest(CamelModel):
    session_id: str | None = None
    message: str | None = None
    intent: ChatIntent | None = None


class SessionIdRequest(CamelModel):
    session_id: str | None = None


class ApprovalRequest(CamelModel):
    session_id: str | None = None
    approved: bool = False
    request_id: str = ""


class PickTraderRequest(CamelModel):
    session_id: str | None = None
    request_id: str = ""
    trader_id: int = 0


class PrefsRequest(CamelModel):
    sub_agents_enabled: bool = True
    sub_agent_limit: int | None = None


class WorkbenchSessionStatusView(CamelModel):
    running: bool
    pending: bool
    children: list[ChildRunView] = Field(default_factory=list)


class DeleteAllSessionsResult(CamelModel):
    deleted: int
    skipped: int


def create_workbench_router(
    service: WorkbenchService | None = None,
    *,
    trader_service: Any | None = None,
    messages: MessageCatalog | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/ai/workbench", tags=["Chat Workbench"])
    msg_cat = messages or get_message_catalog()

    def _svc(req: Request) -> WorkbenchService:
        s = service or getattr(req.app.state, "workbench_service", None)
        if s is None:
            raise RuntimeError("app.state.workbench_service is not configured")
        return s

    def _trader_svc(req: Request) -> Any:
        return trader_service or getattr(req.app.state, "trader_service", None)

    # 1. GET /prefs
    @router.get("/prefs")
    async def get_prefs(
        request: Request, user_id: int = Depends(get_current_user_id)
    ) -> Result[WorkbenchPrefsView]:
        return Result.ok(await _svc(request).pref_service.get(user_id))

    # 2. PUT /prefs
    @router.put("/prefs")
    async def save_prefs(
        body: PrefsRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[WorkbenchPrefsView]:
        return Result.ok(
            await _svc(request).pref_service.save(user_id, body.sub_agents_enabled, body.sub_agent_limit)
        )

    # 3. POST /chat (SSE)
    @router.post("/chat")
    async def chat(
        body: WorkbenchChatRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> StreamingResponse:
        channel = await _svc(request).start_chat(user_id, body.session_id, body.message, body.intent)
        return channel.to_streaming_response()

    # 4. POST /wake (SSE)
    @router.post("/wake")
    async def wake(
        body: SessionIdRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> StreamingResponse:
        channel = await _svc(request).start_wake(user_id, body.session_id)
        return channel.to_streaming_response()

    # 5. POST /regenerate (SSE)
    @router.post("/regenerate")
    async def regenerate(
        body: SessionIdRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> StreamingResponse:
        channel = await _svc(request).start_regenerate(user_id, body.session_id)
        return channel.to_streaming_response()

    # 6. POST /cancel
    @router.post("/cancel")
    async def cancel(
        body: SessionIdRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[bool]:
        svc = _svc(request)
        sid = body.session_id
        if not svc.owns_session(user_id, sid):
            return Result.ok(False)
        assert sid is not None
        had_children = svc.child_runs.state(sid).running_count > 0
        svc.child_runs.cancel_all(sid)
        return Result.ok(svc.run_registry.request_cancel(sid) or had_children)

    # 7. POST /approve
    @router.post("/approve")
    async def approve(
        body: ApprovalRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        svc = _svc(request)
        sid = body.session_id
        if not svc.owns_session(user_id, sid):
            return Result.fail(ErrorCode.FORBIDDEN.code, msg_cat.get("agent.chat.sessionNotFound"))
        assert sid is not None
        ok = (
            svc.approval_registry.approve(sid, body.request_id)
            if body.approved
            else svc.approval_registry.reject(sid, body.request_id)
        )
        return Result.ok(None) if ok else Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("agent.chat.approvalExpired"))

    # 8. POST /pick-trader
    @router.post("/pick-trader")
    async def pick_trader(
        body: PickTraderRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        svc = _svc(request)
        sid = body.session_id
        if not svc.owns_session(user_id, sid):
            return Result.fail(ErrorCode.FORBIDDEN.code, msg_cat.get("agent.chat.sessionNotFound"))
        assert sid is not None
        tsvc = _trader_svc(request)
        trader = await tsvc.owned(user_id, body.trader_id) if tsvc is not None else None
        if trader is None:
            return Result.fail(ErrorCode.NOT_FOUND.code, msg_cat.get("trader.notFound"))
        ok = svc.trader_picker.complete(sid, body.request_id, trader)
        return Result.ok(None) if ok else Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("agent.chat.pickExpired"))

    # 9. GET /sessions
    @router.get("/sessions")
    async def sessions(
        request: Request, user_id: int = Depends(get_current_user_id)
    ) -> Result[list[WorkbenchSessionSummary]]:
        return Result.ok(await _svc(request).history_service.sessions(user_id, limit=50))

    # 10. GET /busy
    @router.get("/busy")
    async def busy(
        request: Request, user_id: int = Depends(get_current_user_id)
    ) -> Result[bool]:
        return Result.ok(await _svc(request).concurrency_gate.is_busy(user_id))

    # 11. GET /sessions/{session_id}/status
    @router.get("/sessions/{session_id}/status")
    async def session_status(
        session_id: str,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[WorkbenchSessionStatusView]:
        svc = _svc(request)
        if not svc.owns_session(user_id, session_id):
            return Result.fail(ErrorCode.FORBIDDEN.code, msg_cat.get("agent.chat.sessionNotFound"))
        st = svc.child_runs.state(session_id)
        return Result.ok(
            WorkbenchSessionStatusView(
                running=svc.run_registry.is_running(session_id),
                pending=st.pending,
                children=st.runs,
            )
        )

    # 12. GET /sessions/{session_id}/messages
    @router.get("/sessions/{session_id}/messages")
    async def session_messages(
        session_id: str,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[list[WorkbenchChatMessageView]]:
        svc = _svc(request)
        if not svc.owns_session(user_id, session_id):
            return Result.fail(ErrorCode.FORBIDDEN.code, msg_cat.get("agent.chat.sessionNotFound"))
        return Result.ok(await svc.history_service.messages(session_id))

    # 13. DELETE /sessions/{session_id}
    @router.delete("/sessions/{session_id}")
    async def delete_session(
        session_id: str,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> Result[None]:
        svc = _svc(request)
        if not svc.owns_session(user_id, session_id):
            return Result.fail(ErrorCode.FORBIDDEN.code, msg_cat.get("agent.chat.sessionNotFound"))
        if svc.run_registry.is_running(session_id):
            return Result.fail(ErrorCode.SYSTEM_ERROR.code, msg_cat.get("agent.chat.sessionRunning"))
        await svc.purge_session(session_id)
        return Result.ok(None)

    # 14. DELETE /sessions
    @router.delete("/sessions")
    async def delete_all_sessions(
        request: Request, user_id: int = Depends(get_current_user_id)
    ) -> Result[DeleteAllSessionsResult]:
        svc = _svc(request)
        deleted = 0
        skipped = 0
        for sid in await svc.history_service.session_ids(user_id):
            if svc.run_registry.is_running(sid):
                skipped += 1
                continue
            await svc.purge_session(sid)
            deleted += 1
        return Result.ok(DeleteAllSessionsResult(deleted=deleted, skipped=skipped))

    return router


router = create_workbench_router()
