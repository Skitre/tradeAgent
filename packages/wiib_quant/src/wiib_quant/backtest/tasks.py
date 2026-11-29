"""In-memory async backtest task queue (2 workers, LRU 8, max queued 4, fingerprint dedup, cursor polling)."""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC
from decimal import Decimal
from enum import StrEnum
from typing import Any

from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.market import KlineBar
from wiib_common.schemas import CamelModel
from wiib_quant.backtest.engine import (
    BacktestConfig,
    BacktestListener,
    BacktestOrchestrator,
    BacktestResult,
    BacktestSetupException,
    StrategyKlineBacktestEngine,
)
from wiib_quant.strategy.core import decimal_plain

logger = logging.getLogger(__name__)


class TaskRejectedException(RuntimeError):
    """User-facing task rejection/not-found error carrying an i18n message key + vars."""

    def __init__(self, msg_key: str, vars: Mapping[str, Any] | None = None) -> None:
        super().__init__(msg_key)
        self.msg_key = msg_key
        self.vars: dict[str, Any] = dict(vars) if vars else {}


class TaskState(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"


class BacktestEvent(CamelModel):
    seq: int
    bar_time_ms: int
    type: str
    data: dict[str, Any] = {}


class StatusView(CamelModel):
    task_id: str
    state: str
    strategy_id: str
    symbol: str
    bars_done: int
    total_bars: int
    warmup_bars: int
    error: str | None = None
    queue_pos: int = 0


class EventsPage(CamelModel):
    events: list[BacktestEvent] = []
    next_after: int
    state: str


class KlinesPage(CamelModel):
    total: int
    offset: int
    rows: list[list[int | float]] = []


class TradeView(CamelModel):
    open_bar_index: int
    close_bar_index: int
    open_time: int
    close_time: int
    side: str
    entry_price: Decimal
    exit_price: Decimal
    quantity: Decimal
    leverage: int
    pnl: Decimal
    fee: Decimal
    r_multiple: Decimal | None = None
    exit_reason: str
    max_favorable_r: Decimal | None = None
    max_adverse_r: Decimal | None = None


class ResultPayload(CamelModel):
    task_id: str
    strategy_id: str
    symbol: str
    warmup_bars: int
    summary: dict[str, Any]
    trades: list[TradeView]
    equity: list[list[int | float]]


@dataclass
class _Task:
    submit_seq: int
    fingerprint: str
    user_id: int
    strategy_id: str
    symbol: str
    from_ms: int
    to_ms: int
    initial_balance: Decimal
    leverage: int
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    state: TaskState = TaskState.QUEUED
    bars_done: int = 0
    total_bars: int = 0
    warmup_bars: int = 0
    bars: list[KlineBar] | None = None
    result: BacktestResult | None = None
    error_key: str | None = None
    error_vars: dict[str, Any] = field(default_factory=dict)
    last_touch_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    events: list[BacktestEvent] = field(default_factory=list)
    done_event: asyncio.Event = field(default_factory=asyncio.Event)

    def touch(self) -> None:
        self.last_touch_ms = int(time.time() * 1000)


class BacktestTaskService:
    """In-memory multi-user backtest task runner (no Redis/DB persistence, no SSE).

    - 2 async workers offloading CPU-bound replay via `asyncio.to_thread`
    - LRU cap = 8 (evicts terminal DONE/FAILED tasks only)
    - Max queued = 4, max 1 active (QUEUED/RUNNING) per userId
    - Parameter fingerprint dedup (non-FAILED tasks reused immediately without consuming user quota)
    - Read-time localized error rendering for `status()` and `TASK_FAILED` event
    """

    MAX_TASKS: int = 8
    MAX_QUEUED: int = 4
    NUM_WORKERS: int = 2
    EVENTS_PAGE_MAX: int = 2000
    KLINES_PAGE_MAX: int = 20_000
    EV_TASK_FAILED: str = "TASK_FAILED"

    def __init__(
        self,
        orchestrator: BacktestOrchestrator,
        messages: MessageCatalog | None = None,
        *,
        num_workers: int = NUM_WORKERS,
        max_tasks: int = MAX_TASKS,
        max_queued: int = MAX_QUEUED,
        backtest_config: BacktestConfig | None = None,
        auto_start: bool = True,
    ) -> None:
        self.orchestrator = orchestrator
        self.messages = messages or get_message_catalog()
        self.num_workers = max(1, num_workers)
        self.max_tasks = max_tasks
        self.max_queued = max_queued
        self.backtest_config = backtest_config
        self.auto_start = auto_start

        self._tasks: dict[str, _Task] = {}
        self._submit_seq: int = 0
        self._queue: asyncio.Queue[_Task] | None = None
        self._workers: list[asyncio.Task[None]] = []
        self._loop: asyncio.AbstractEventLoop | None = None

    def known_strategy(self, strategy_id: str | None) -> bool:
        return self.orchestrator.known_strategy(strategy_id)

    def _ensure_workers(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            # Reset queue/workers cleanly when tests spin up a new event loop
            self._loop = loop
            self._queue = asyncio.Queue()
            self._workers = []
        if self._queue is None:
            self._queue = asyncio.Queue()
        if self.auto_start and not self._workers:
            for idx in range(self.num_workers):
                self._workers.append(loop.create_task(self._worker_loop(), name=f"backtest-worker-{idx}"))

    async def shutdown(self) -> None:
        for w in self._workers:
            w.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    async def wait_for(self, task_id: str, timeout: float = 30.0) -> StatusView:
        """Await task completion (helper for deterministic tests)."""
        task = self._get(task_id)
        await asyncio.wait_for(task.done_event.wait(), timeout=timeout)
        return self.status(task_id)

    def submit(
        self,
        user_id: int,
        strategy_id: str,
        symbol: str,
        from_ms: int,
        to_ms: int,
        initial_balance: Decimal,
        leverage: int,
    ) -> str:
        """Submit or deduplicate a backtest task. Enforces per-user active cap, queue cap, and LRU cap."""
        fp = (
            f"{strategy_id}|{symbol}|{from_ms}|{to_ms}|"
            f"{decimal_plain(initial_balance)}|{leverage}"
        )
        for existing in self._tasks.values():
            if existing.fingerprint == fp and existing.state != TaskState.FAILED:
                existing.touch()
                return existing.id

        if any(
            t.user_id == user_id and t.state in (TaskState.QUEUED, TaskState.RUNNING)
            for t in self._tasks.values()
        ):
            raise TaskRejectedException("quant.backtest.userTaskActive")

        queued_count = sum(1 for t in self._tasks.values() if t.state == TaskState.QUEUED)
        if queued_count >= self.max_queued:
            raise TaskRejectedException("quant.backtest.queueFull")

        self._evict_if_needed()
        self._submit_seq += 1
        task = _Task(
            submit_seq=self._submit_seq,
            fingerprint=fp,
            user_id=user_id,
            strategy_id=strategy_id,
            symbol=symbol,
            from_ms=from_ms,
            to_ms=to_ms,
            initial_balance=initial_balance,
            leverage=leverage,
        )
        self._tasks[task.id] = task

        try:
            self._ensure_workers()
            assert self._queue is not None
            self._queue.put_nowait(task)
        except RuntimeError:
            # No running event loop (e.g., synchronous unit tests inspecting queue/LRU directly)
            pass

        return task.id

    def _evict_if_needed(self) -> None:
        while len(self._tasks) >= self.max_tasks:
            terminal = [t for t in self._tasks.values() if t.state in (TaskState.DONE, TaskState.FAILED)]
            if not terminal:
                return
            oldest = min(terminal, key=lambda t: t.last_touch_ms)
            self._tasks.pop(oldest.id, None)

    async def _worker_loop(self) -> None:
        assert self._queue is not None
        while True:
            task = await self._queue.get()
            try:
                await self.run_task(task)
            finally:
                self._queue.task_done()

    async def run_task(self, t: _Task) -> None:
        t.state = TaskState.RUNNING
        try:
            prepared = await self.orchestrator.prepare(t.strategy_id, t.symbol, t.from_ms, t.to_ms)
            t.bars = prepared.bars
            t.total_bars = len(prepared.bars)
            t.warmup_bars = prepared.warmup_bars
            self._add_event(
                t,
                "TASK_START",
                0,
                {
                    "strategyId": t.strategy_id,
                    "symbol": t.symbol,
                    "fromMs": t.from_ms,
                    "toMs": t.to_ms,
                    "bars": t.total_bars,
                    "warmupBars": t.warmup_bars,
                    "leverage": t.leverage,
                },
            )

            service = self

            class _TaskListener(BacktestListener):
                def on_bar(self, index: int, total: int) -> None:
                    t.bars_done = index + 1

                def on_event(self, event_type: str, bar_time_ms: int, data: dict[str, Any]) -> None:
                    service._add_event(t, event_type, bar_time_ms, data)

            engine = StrategyKlineBacktestEngine(
                prepared.strategy,
                t.symbol,
                prepared.bars,
                t.initial_balance,
                t.leverage,
                prepared.warmup_bars,
                t.from_ms,
                t.to_ms,
                config=self.backtest_config,
            )
            res = await asyncio.to_thread(engine.run, _TaskListener())
            t.result = res
            last_idx = max(0, t.bars_done - 1)
            done_time = t.bars[min(last_idx, len(t.bars) - 1)].open_time if t.bars else 0
            self._add_event(t, "TASK_DONE", done_time, {"totalTrades": res.total_trades()})
            t.state = TaskState.DONE
            logger.info(
                "[BacktestTask] completed %s %s %s bars=%d trades=%d",
                t.strategy_id,
                t.symbol,
                t.id,
                t.total_bars,
                res.total_trades(),
            )
        except Exception as exc:
            if isinstance(exc, BacktestSetupException):
                t.error_key = exc.msg_key
                t.error_vars = exc.vars
                logger.warning("[BacktestTask] setup failed %s %s: %s %s", t.strategy_id, t.symbol, t.error_key, t.error_vars)
            else:
                t.error_key = "quant.backtest.runFailed"
                t.error_vars = {"reason": self._root_message(exc)}
                logger.exception("[BacktestTask] failed %s %s", t.strategy_id, t.symbol)
            self._add_event(t, self.EV_TASK_FAILED, 0, {})
            t.state = TaskState.FAILED
        finally:
            t.done_event.set()

    @staticmethod
    def _root_message(exc: BaseException) -> str:
        cur: BaseException = exc
        while cur.__cause__ is not None and cur.__cause__ is not cur:
            cur = cur.__cause__
        msg = str(cur)
        return msg if msg else type(cur).__name__

    @staticmethod
    def _add_event(t: _Task, event_type: str, bar_time_ms: int, data: dict[str, Any]) -> None:
        t.events.append(BacktestEvent(seq=len(t.events), bar_time_ms=bar_time_ms, type=event_type, data=data))

    def _get(self, task_id: str) -> _Task:
        task = self._tasks.get(task_id)
        if task is None:
            raise TaskRejectedException("quant.backtest.taskNotFound")
        task.touch()
        return task

    def _render_error(self, t: _Task) -> str | None:
        if t.error_key is None:
            return None
        return self.messages.get(t.error_key, vars=t.error_vars)

    def status(self, task_id: str) -> StatusView:
        t = self._get(task_id)
        queue_pos = 0
        if t.state == TaskState.QUEUED:
            queue_pos = sum(
                1 for other in self._tasks.values() if other.state == TaskState.QUEUED and other.submit_seq < t.submit_seq
            ) + 1
        return StatusView(
            task_id=t.id,
            state=t.state.value,
            strategy_id=t.strategy_id,
            symbol=t.symbol,
            bars_done=t.bars_done,
            total_bars=t.total_bars,
            warmup_bars=t.warmup_bars,
            error=self._render_error(t),
            queue_pos=queue_pos,
        )

    def events(self, task_id: str, after: int = -1, limit: int = 500) -> EventsPage:
        t = self._get(task_id)
        lim = max(1, min(limit, self.EVENTS_PAGE_MAX))
        start = max(0, after + 1)
        if start >= len(t.events):
            return EventsPage(events=[], next_after=after, state=t.state.value)
        end = min(start + lim, len(t.events))
        page: list[BacktestEvent] = []
        for ev in t.events[start:end]:
            if ev.type == self.EV_TASK_FAILED:
                page.append(
                    BacktestEvent(
                        seq=ev.seq,
                        bar_time_ms=ev.bar_time_ms,
                        type=ev.type,
                        data={"message": self._render_error(t)},
                    )
                )
            else:
                page.append(ev)
        return EventsPage(events=page, next_after=end - 1, state=t.state.value)

    def klines(self, task_id: str, offset: int = 0, limit: int = 20_000) -> KlinesPage:
        t = self._get(task_id)
        bars = t.bars
        if bars is None:
            return KlinesPage(total=0, offset=offset, rows=[])
        lim = max(1, min(limit, self.KLINES_PAGE_MAX))
        start = max(0, min(offset, len(bars)))
        end = min(start + lim, len(bars))
        rows: list[list[int | float]] = [
            [b.open_time, float(b.open), float(b.high), float(b.low), float(b.close), float(b.volume)]
            for b in bars[start:end]
        ]
        return KlinesPage(total=len(bars), offset=start, rows=rows)

    def result(self, task_id: str) -> ResultPayload:
        t = self._get(task_id)
        if t.state != TaskState.DONE or t.result is None:
            raise TaskRejectedException("quant.backtest.notFinished")
        r = t.result
        trades = [
            TradeView(
                open_bar_index=x.bar_index,
                close_bar_index=x.close_bar_index,
                open_time=int(x.open_time.replace(tzinfo=UTC).timestamp() * 1000),
                close_time=int(x.close_time.replace(tzinfo=UTC).timestamp() * 1000),
                side=x.side,
                entry_price=x.entry_price,
                exit_price=x.exit_price,
                quantity=x.quantity,
                leverage=x.leverage,
                pnl=x.pnl,
                fee=x.fee,
                r_multiple=x.r_multiple,
                exit_reason=x.exit_reason,
                max_favorable_r=x.max_favorable_r,
                max_adverse_r=x.max_adverse_r,
            )
            for x in r.trades
        ]
        return ResultPayload(
            task_id=t.id,
            strategy_id=t.strategy_id,
            symbol=t.symbol,
            warmup_bars=t.warmup_bars,
            summary=r.summary_dict(),
            trades=trades,
            equity=self._equity_points(t, r),
        )

    @staticmethod
    def _equity_points(t: _Task, r: BacktestResult) -> list[list[int | float]]:
        curve = r.equity_curve
        bars = t.bars or []
        if not bars or len(curve) <= 1:
            return []
        processed = max(1, t.bars_done)
        n = len(curve) - 1
        stride = max(1, math.ceil(n / 2000.0))
        pts: list[list[int | float]] = []
        for k in range(1, n + 1):
            if k % stride != 0 and k != n:
                continue
            bar_idx = min(k - 1, processed - 1, len(bars) - 1)
            pts.append([bars[bar_idx].close_time, float(curve[k])])
        return pts
