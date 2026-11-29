"""In-process per-key fair FIFO lock registry and Redis internal order idempotency.

Exact parity with `FairLockRegistry.java` and `InternalOrderIdempotency.java`.
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager

from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.redis_client import RedisClient
from wiib_common.schemas import FuturesOrderResponse, Result

logger = logging.getLogger(__name__)


class _AsyncFairLock:
    """Strictly fair FIFO async lock supporting immediate fail-fast (`try_acquire_now`) and timed wait.

    Matches Java's `ReentrantLock(true)`:
    - `try_acquire_now()` succeeds ONLY when unlocked AND the FIFO queue is empty
      (never barges ahead of waiting system tasks).
    - `acquire(timeout)` queues in strict FIFO arrival order; on timeout or cancellation,
      removes itself cleanly from the queue (and hands off wakeup if it already received the token).
    """

    __slots__ = ("__weakref__", "_locked", "_waiters")

    def __init__(self) -> None:
        self._locked: bool = False
        self._waiters: deque[asyncio.Future[None]] = deque()

    def try_acquire_now(self) -> bool:
        """Strictly fair non-blocking acquire (equivalent to Java `tryLock(0, SECONDS)`)."""
        if self._locked or self._has_live_waiters():
            return False
        self._locked = True
        return True

    async def acquire(self, timeout: float) -> bool:
        """FIFO queued acquire up to `timeout` seconds; returns True if acquired, False on timeout."""
        if not self._locked and not self._has_live_waiters():
            self._locked = True
            return True

        if timeout <= 0:
            return False

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._waiters.append(fut)
        try:
            await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
            return True
        except TimeoutError:
            if fut.done() and not fut.cancelled():
                # Ownership was transferred right as the timeout fired: hand it off cleanly.
                self.release()
                return False
            self._remove_waiter(fut)
            return False
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self.release()
            else:
                self._remove_waiter(fut)
            raise

    def release(self) -> None:
        """Release lock and transfer ownership directly to the next live FIFO waiter if any."""
        if not self._locked:
            raise RuntimeError("Cannot release an unacquired fair lock")
        while self._waiters:
            nxt = self._waiters.popleft()
            if not nxt.done():
                # Ownership stays True and transfers atomically to `nxt` so no interloper can barge in.
                nxt.set_result(None)
                return
        self._locked = False

    def _has_live_waiters(self) -> bool:
        while self._waiters and self._waiters[0].done():
            self._waiters.popleft()
        return bool(self._waiters)

    def _remove_waiter(self, fut: asyncio.Future[None]) -> None:
        if not fut.done():
            fut.cancel()
        try:
            self._waiters.remove(fut)
        except ValueError:
            pass


class HeldLock:
    """Acquired lock lease holding a strong reference to the underlying `_AsyncFairLock` until released."""

    __slots__ = ("_lock", "_released", "key")

    def __init__(self, key: str, lock: _AsyncFairLock) -> None:
        self.key = key
        self._lock = lock
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._lock.release()

    def __enter__(self) -> HeldLock:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


class FairLockRegistry:
    """In-process per-key fair FIFO lock registry with weak-value auto-reclamation.

    Lock ordering discipline (deadlock prevention):
    - Symbol -> Position(s) asc: `futures:sym:{userId}:{symbol}` -> `futures:pos:{posId}` (id ASC)
    - Cross User -> Position(s) asc: `futures:cross:liq:{userId}` -> `futures:pos:{posId}` (id ASC)
    """

    SYSTEM_WAIT_SECONDS: float = 10.0

    def __init__(self, *, system_wait_seconds: float = SYSTEM_WAIT_SECONDS) -> None:
        self._system_wait_seconds = system_wait_seconds
        self._locks: weakref.WeakValueDictionary[str, _AsyncFairLock] = weakref.WeakValueDictionary()

    def _get_lock(self, key: str) -> _AsyncFairLock:
        lock = self._locks.get(key)
        if lock is None:
            lock = _AsyncFairLock()
            self._locks[key] = lock
        return lock

    def try_lock_as_user(self, key: str) -> HeldLock | None:
        """Non-blocking fair lock for user requests. Returns None immediately if held or queued."""
        lock = self._get_lock(key)
        if lock.try_acquire_now():
            return HeldLock(key, lock)
        return None

    async def try_lock_as_system(
        self,
        key: str,
        *,
        timeout: float | None = None,
    ) -> HeldLock | None:
        """FIFO queued lock for system tasks (liquidation, SL/TP, limit fill, funding) up to 10s."""
        lock = self._get_lock(key)
        wait = self._system_wait_seconds if timeout is None else timeout
        acquired = await lock.acquire(wait)
        return HeldLock(key, lock) if acquired else None

    @staticmethod
    def held(lock: HeldLock | None) -> HeldLock:
        """Raise `BizException(ErrorCode.ORDER_PROCESSING)` [1105] if lock is None; else return lease."""
        if lock is None:
            raise BizException(ErrorCode.ORDER_PROCESSING)
        return lock

    @asynccontextmanager
    async def user_lock(self, key: str) -> AsyncIterator[HeldLock]:
        """Acquire user lock or immediately raise `BizException(ErrorCode.ORDER_PROCESSING)` [1105]."""
        lease = self.held(self.try_lock_as_user(key))
        try:
            yield lease
        finally:
            lease.release()

    @asynccontextmanager
    async def system_lock(self, key: str, *, timeout: float | None = None) -> AsyncIterator[HeldLock]:
        """Acquire system lock (waiting up to 10s) or raise `BizException(ErrorCode.ORDER_PROCESSING)`."""
        lease = self.held(await self.try_lock_as_system(key, timeout=timeout))
        try:
            yield lease
        finally:
            lease.release()

    @asynccontextmanager
    async def lock_symbol_and_positions(
        self,
        user_id: int,
        symbol: str,
        position_ids: Iterable[int],
        *,
        as_system: bool = False,
        timeout: float | None = None,
    ) -> AsyncIterator[list[HeldLock]]:
        """Enforce strict lock ordering: `futures:sym:{userId}:{symbol}` -> `futures:pos:{id}` ASC."""
        sym_key = self.symbol_key(user_id, symbol)
        ordered_pos_ids = sorted(set(position_ids))
        acquired: list[HeldLock] = []
        try:
            sym_lease = (
                await self.try_lock_as_system(sym_key, timeout=timeout)
                if as_system
                else self.try_lock_as_user(sym_key)
            )
            acquired.append(self.held(sym_lease))
            for pid in ordered_pos_ids:
                pos_key = self.position_key(pid)
                pos_lease = (
                    await self.try_lock_as_system(pos_key, timeout=timeout)
                    if as_system
                    else self.try_lock_as_user(pos_key)
                )
                acquired.append(self.held(pos_lease))
            yield acquired
        finally:
            for lease in reversed(acquired):
                lease.release()

    @asynccontextmanager
    async def lock_cross_and_positions(
        self,
        user_id: int,
        position_ids: Iterable[int],
        *,
        timeout: float | None = None,
        already_holds_cross_lock: bool = False,
    ) -> AsyncIterator[list[HeldLock]]:
        """Enforce strict lock ordering: `futures:cross:liq:{userId}` -> `futures:pos:{id}` ASC."""
        ordered_pos_ids = sorted(set(position_ids))
        acquired: list[HeldLock] = []
        try:
            if not already_holds_cross_lock:
                cross_lease = await self.try_lock_as_system(self.cross_liq_key(user_id), timeout=timeout)
                acquired.append(self.held(cross_lease))
            for pid in ordered_pos_ids:
                pos_lease = await self.try_lock_as_system(self.position_key(pid), timeout=timeout)
                acquired.append(self.held(pos_lease))
            yield acquired
        finally:
            for lease in reversed(acquired):
                lease.release()

    @staticmethod
    def symbol_key(user_id: int, symbol: str) -> str:
        return f"futures:sym:{user_id}:{symbol}"

    @staticmethod
    def position_key(position_id: int) -> str:
        return f"futures:pos:{position_id}"

    @staticmethod
    def cross_liq_key(user_id: int) -> str:
        return f"futures:cross:liq:{user_id}"


class InternalOrderIdempotency:
    """Redis-backed idempotency guard for `/internal/futures/{userId}/{open,close}`.

    Key: `idem:futures:{userId}:{clientRequestId}`, TTL = 600s (10 minutes).
    - Missing/blank `clientRequestId` bypasses idempotency and executes directly.
    - Existing key with value `"PENDING"` (or just deleted -> `None`) returns `Result.fail(1106, ...)`
      (`ErrorCode.ORDER_IN_FLIGHT`).
    - Existing key with cached JSON deserializes and replays `Result.ok(FuturesOrderResponse)`.
    - Action exception deletes the key so the caller can retry.
    - Post-success cache write runs OUTSIDE the delete-on-error `try` block so a Redis write failure
      never deletes the key and risks double execution; it leaves `"PENDING"` until TTL expiry.
    """

    KEY_PREFIX = "idem:futures:"
    TTL_SEC = 10 * 60
    PENDING = "PENDING"
    IN_FLIGHT_MSG = "请求处理中，请稍后用同一 clientRequestId 重试"

    def __init__(self, redis: RedisClient, *, ttl_sec: int = TTL_SEC) -> None:
        self.redis = redis
        self.ttl_sec = ttl_sec

    async def execute(
        self,
        user_id: int,
        client_request_id: str | None,
        action: Callable[[], Awaitable[FuturesOrderResponse]],
    ) -> Result[FuturesOrderResponse]:
        if not client_request_id or not client_request_id.strip():
            return Result.ok(await action())

        key = f"{self.KEY_PREFIX}{user_id}:{client_request_id}"
        acquired = await self.redis.set(key, self.PENDING, ex=self.ttl_sec, nx=True)
        if not acquired:
            cached = await self.redis.get(key)
            if cached is None or cached == self.PENDING:
                return Result.fail(ErrorCode.ORDER_IN_FLIGHT.code, self.IN_FLIGHT_MSG)
            return Result.ok(FuturesOrderResponse.model_validate_json(cached))

        try:
            resp = await action()
        except Exception:
            await self.redis.delete(key)
            raise

        # Intentionally outside delete-on-error block: order is already filled.
        try:
            await self.redis.set(key, resp.to_camel_json(), ex=self.ttl_sec)
        except Exception as exc:
            logger.warning(
                "[Idempotency] Failed to persist result, leaving PENDING key=%s orderId=%s err=%s",
                key,
                resp.order_id,
                exc,
            )
        return Result.ok(resp)
