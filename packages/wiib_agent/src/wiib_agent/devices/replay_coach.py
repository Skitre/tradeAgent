"""Device 6: Replay Coach Service & SSE Route (`POST /api/ai/backtest/replay/coach`).

Single streaming call with 0 tools using user's chosen endpoint (or default BYOK endpoint).
Supports HINT and REVIEW modes, preserves blind-mode relative labels, enforces 1 active
coach stream per user (`2205 REPLAY_AI_BUSY`), cancels upstream LLM on client disconnect,
5-minute timeout, and 20-second SSE heartbeat.
"""

from __future__ import annotations

import asyncio
import logging
import math
from decimal import Decimal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from wiib_agent.devices.protocols import (
    DefaultUserLangResolver,
    LlmClientFactory,
    LlmClientProtocol,
    LlmMessage,
    PromptCatalogProtocol,
    SseChannel,
    UserLangResolverProtocol,
    get_default_prompt_catalog,
)
from wiib_common.auth import get_current_user_id
from wiib_common.enums import AgentLang, ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.schemas import CamelModel

logger = logging.getLogger(__name__)


class ReplayBar(CamelModel):
    t: str
    o: float
    h: float
    l: float  # noqa: E741
    c: float
    v: float


class ReplayPosition(CamelModel):
    side: str
    qty: float
    entry_price: float
    leverage: float
    unrealized_pnl: float


class ReplayTrade(CamelModel):
    side: str
    qty: float
    leverage: float
    entry_price: float
    exit_price: float
    pnl: float
    open_at: str
    close_at: str
    reason: str
    partial: bool = False


class ReplayStats(CamelModel):
    total_trades: int
    wins: int
    losses: int
    net_profit: float
    return_pct: float
    max_drawdown_pct: float
    total_fees: float
    initial_balance: float
    final_equity: float


class ReplayCoachRequest(CamelModel):
    mode: str
    endpoint_id: int | None = None
    symbol: str
    interval_min: int
    blind: bool = False
    start_at: str | None = None
    bars: list[ReplayBar] = []
    equity: float | None = None
    positions: list[ReplayPosition] | None = None
    trades: list[ReplayTrade] | None = None
    stats: ReplayStats | None = None


MODE_HINT = "HINT"
MODE_REVIEW = "REVIEW"


class ReplayCoachPrompts:
    """Validation and compact tabular prompt rendering for Replay Coach."""

    MAX_BARS = 400
    MAX_TRADES = 300

    def __init__(self, prompts: PromptCatalogProtocol | None = None) -> None:
        self._prompts = prompts or get_default_prompt_catalog()

    def validate(self, req: ReplayCoachRequest | None, lang: AgentLang) -> str | None:
        if req is None:
            return self._prompts.get(lang, "coach.error.empty")
        if req.mode not in (MODE_HINT, MODE_REVIEW):
            return self._prompts.get(lang, "coach.error.mode")
        if not req.symbol or not req.symbol.strip() or len(req.symbol) > 20:
            return self._prompts.get(lang, "coach.error.symbol")
        if req.interval_min <= 0:
            return self._prompts.get(lang, "coach.error.interval")
        if not req.bars:
            return self._prompts.get(lang, "coach.error.barsEmpty")
        if len(req.bars) > self.MAX_BARS:
            return self._prompts.get(lang, "coach.error.barsTooMany", {"limit": self.MAX_BARS})
        if req.positions is not None and len(req.positions) > 2:
            return self._prompts.get(lang, "coach.error.positions")
        if req.trades is not None and len(req.trades) > self.MAX_TRADES:
            return self._prompts.get(lang, "coach.error.tradesTooMany", {"limit": self.MAX_TRADES})
        return None

    def system(self, req: ReplayCoachRequest, lang: AgentLang) -> str:
        key = "coach.review.system" if req.mode == MODE_REVIEW else "coach.hint.system"
        return self._prompts.get(lang, key)

    def user(self, req: ReplayCoachRequest, lang: AgentLang) -> str:
        lines: list[str] = []
        time_mode = self._prompts.get(lang, "coach.label.blind" if req.blind else "coach.label.realTime")
        lines.append(
            self._prompts.get(
                lang,
                "coach.label.header",
                {"symbol": req.symbol, "interval": req.interval_min, "timeMode": time_mode},
            )
        )
        if req.start_at and req.start_at.strip():
            lines.append(self._prompts.get(lang, "coach.label.startAt", {"start": req.start_at}))
        lines.append(self._prompts.get(lang, "coach.label.barsHeader", {"n": len(req.bars)}))
        for b in req.bars:
            lines.append(
                f"{b.t} {self.num(b.o)} {self.num(b.h)} {self.num(b.l)} {self.num(b.c)} {self.num(b.v)}"
            )

        positions = req.positions or []
        if req.mode == MODE_HINT:
            if req.equity is not None:
                rounded = round(req.equity * 100) / 100.0
                lines.append(self._prompts.get(lang, "coach.label.equity", {"value": self.num(rounded)}))
            pos_line = self._prompts.get(lang, "coach.label.positionsHeader")
            if not positions:
                pos_line += self._prompts.get(lang, "coach.label.none")
            else:
                for p in positions:
                    pos_line += self._prompts.get(
                        lang,
                        "coach.label.position",
                        {
                            "side": self._side(lang, p.side),
                            "qty": self.num(p.qty),
                            "entry": self.num(p.entry_price),
                            "lev": self._lev(p.leverage),
                            "pnl": self._signed(p.unrealized_pnl),
                        },
                    )
            lines.append(pos_line)
            lines.append(self._prompts.get(lang, "coach.label.outputLanguage"))
            return "\n".join(lines) + "\n"

        trades = req.trades or []
        lines.append(self._prompts.get(lang, "coach.label.tradesHeader", {"n": len(trades)}))
        if not trades:
            lines.append(self._prompts.get(lang, "coach.label.noTrades"))
        for idx, t in enumerate(trades, start=1):
            lines.append(
                self._prompts.get(
                    lang,
                    "coach.label.trade",
                    {
                        "i": idx,
                        "side": self._side(lang, t.side),
                        "lev": self._lev(t.leverage),
                        "openAt": t.open_at,
                        "entry": self.num(t.entry_price),
                        "reason": self._reason(lang, t.reason, t.partial),
                        "closeAt": t.close_at,
                        "exit": self.num(t.exit_price),
                        "qty": self.num(t.qty),
                        "pnl": self._signed(t.pnl),
                    },
                )
            )
        if req.stats is not None:
            s = req.stats
            lines.append(
                self._prompts.get(
                    lang,
                    "coach.label.stats",
                    {
                        "initial": self.num(s.initial_balance),
                        "finalEquity": self.num(s.final_equity),
                        "net": self._signed(s.net_profit),
                        "pct": self._pct(s.return_pct),
                        "total": s.total_trades,
                        "wins": s.wins,
                        "losses": s.losses,
                        "drawdown": self._pct(s.max_drawdown_pct),
                        "fees": self.num(s.total_fees),
                    },
                )
            )
        lines.append(self._prompts.get(lang, "coach.label.outputLanguage"))
        return "\n".join(lines) + "\n"

    @staticmethod
    def num(value: float) -> str:
        if math.isnan(value) or math.isinf(value):
            return "-"
        d = Decimal(str(value)).normalize()
        text = format(d, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"

    @classmethod
    def _signed(cls, value: float) -> str:
        rounded = round(value * 100) / 100.0
        return ("+" if value >= 0 else "") + cls.num(rounded)

    @classmethod
    def _pct(cls, ratio: float) -> str:
        rounded = round(ratio * 10000) / 100.0
        return ("+" if ratio >= 0 else "") + cls.num(rounded) + "%"

    @classmethod
    def _lev(cls, leverage: float) -> str:
        rounded = round(leverage * 10) / 10.0
        return cls.num(rounded) + "x"

    def _side(self, lang: AgentLang, side: str) -> str:
        key = "coach.label.side.short" if side == "SHORT" else "coach.label.side.long"
        return self._prompts.get(lang, key)

    def _reason(self, lang: AgentLang, reason: str, partial: bool) -> str:
        if reason == "LIQUIDATION":
            return self._prompts.get(lang, "coach.label.reason.liquidation")
        if reason == "END":
            return self._prompts.get(lang, "coach.label.reason.end")
        return self._prompts.get(lang, "coach.label.reason.partial" if partial else "coach.label.reason.close")


class ReplayCoachService:
    """Replay Coach admission, per-user concurrency guard, and streaming runner."""

    HEARTBEAT_SECONDS = 20.0
    TIMEOUT_SECONDS = 300.0

    def __init__(
        self,
        llm_factory: LlmClientFactory,
        prompts: PromptCatalogProtocol | None = None,
        lang_resolver: UserLangResolverProtocol | None = None,
        *,
        heartbeat_seconds: float = HEARTBEAT_SECONDS,
        timeout_seconds: float = TIMEOUT_SECONDS,
    ) -> None:
        self._llm_factory = llm_factory
        self._prompts = prompts or get_default_prompt_catalog()
        self._coach_prompts = ReplayCoachPrompts(self._prompts)
        self._lang_resolver = lang_resolver or DefaultUserLangResolver()
        self._heartbeat_seconds = heartbeat_seconds
        self._timeout_seconds = timeout_seconds
        self._in_flight: dict[int, asyncio.Event] = {}
        self._open = True
        self._cut = False

    def open(self) -> None:
        self._open = True
        self._cut = False

    def close(self) -> None:
        self._open = False

    def cut(self) -> None:
        self._cut = True
        for cancel in list(self._in_flight.values()):
            cancel.set()

    @property
    def active_count(self) -> int:
        return len(self._in_flight)

    def is_busy(self, user_id: int) -> bool:
        return user_id in self._in_flight

    async def start(self, user_id: int, req: ReplayCoachRequest) -> SseChannel:
        """Pre-SSE validation & BYOK build (raises BizException -> JSON Result on error)."""
        lang = await self._lang_resolver.of(user_id)
        invalid = self._coach_prompts.validate(req, lang)
        if invalid is not None:
            raise BizException(ErrorCode.PARAM_ERROR, invalid)

        client = await self._build_client(user_id, req, lang)

        if user_id in self._in_flight:
            raise BizException(ErrorCode.REPLAY_AI_BUSY)
        if not self._open:
            raise BizException(ErrorCode.CHAT_SERVICE_UPDATING)

        cancel = asyncio.Event()
        self._in_flight[user_id] = cancel

        channel = SseChannel(
            heartbeat_seconds=self._heartbeat_seconds,
            timeout_seconds=self._timeout_seconds,
        )
        channel.on_close(cancel.set)

        task = asyncio.create_task(self._run_stream(user_id, channel, cancel, client, req, lang))
        task.add_done_callback(lambda _: self._in_flight.pop(user_id, None))
        return channel

    async def _build_client(
        self, user_id: int, req: ReplayCoachRequest, lang: AgentLang
    ) -> LlmClientProtocol:
        endpoint = None
        if req.endpoint_id is not None:
            endpoint = await self._llm_factory.resolve_endpoint(user_id, endpoint_id=req.endpoint_id)
        if endpoint is None:
            endpoint = await self._llm_factory.resolve_endpoint(user_id)
        if endpoint is None:
            raise BizException(ErrorCode.LLM_CONFIG_MISSING)
        try:
            return await self._llm_factory.build_client(
                user_id,
                endpoint=endpoint,
                system_prompt=self._coach_prompts.system(req, lang),
                tools=(),
                web_search=False,
            )
        except BizException:
            raise
        except Exception as exc:
            logger.warning("[ReplayCoach] build client failed userId=%s: %s", user_id, exc)
            raise BizException(ErrorCode.LLM_CONFIG_INVALID) from exc

    async def _run_stream(
        self,
        user_id: int,
        channel: SseChannel,
        cancel: asyncio.Event,
        client: LlmClientProtocol,
        req: ReplayCoachRequest,
        lang: AgentLang,
    ) -> None:
        answer_parts: list[str] = []
        try:
            user_prompt = self._coach_prompts.user(req, lang)
            async for chunk in client.stream([LlmMessage.user(user_prompt)], cancel_event=cancel):
                if channel.is_closed or cancel.is_set():
                    break
                if chunk.text:
                    answer_parts.append(chunk.text)
                    channel.send("token", {"text": chunk.text})

            if channel.is_closed:
                return
            if self._cut:
                channel.send("error", {"message": self._prompts.get(lang, "coach.error.interrupted")})
            elif not answer_parts:
                channel.send("error", {"message": self._prompts.get(lang, "coach.error.emptyAnswer")})
            else:
                channel.send("done", {"answer": "".join(answer_parts)})
            channel.complete()
        except Exception as exc:
            logger.error("[ReplayCoach] stream failed userId=%s mode=%s: %s", user_id, req.mode, exc)
            if not channel.is_closed:
                channel.send("error", {"message": str(exc) or self._prompts.get(lang, "llm.error.fallback")})
                channel.complete()
        finally:
            self._in_flight.pop(user_id, None)


def create_replay_coach_router(service: ReplayCoachService | None = None) -> APIRouter:
    router = APIRouter(prefix="/api/ai/backtest/replay", tags=["Replay Coach"])

    def _resolve(request: Request) -> ReplayCoachService:
        if service is not None:
            return service
        svc = getattr(request.app.state, "replay_coach_service", None)
        if svc is None:
            raise RuntimeError("app.state.replay_coach_service is not configured")
        return svc

    @router.post("/coach")
    async def coach(
        body: ReplayCoachRequest,
        request: Request,
        user_id: int = Depends(get_current_user_id),
    ) -> StreamingResponse:
        svc = _resolve(request)
        channel = await svc.start(user_id, body)
        return channel.to_streaming_response()

    return router


router = create_replay_coach_router()
