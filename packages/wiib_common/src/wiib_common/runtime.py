"""Runtime helpers: cross-restart PacedJobGuard and lightweight process metrics."""

from __future__ import annotations

import asyncio
import gc
import os
import threading
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

import psutil

from wiib_common.redis_client import RedisClient
from wiib_common.schemas import (
    GcMetricLite,
    MemoryUsageLite,
    ProcessMetricsLite,
    ThreadMetricsLite,
)

T = TypeVar("T")

_PROCESS_START_MONOTONIC = time.monotonic()
_PEAK_THREADS = threading.active_count()
_PSUTIL_PROC = psutil.Process(os.getpid())
# Prime psutil cpu_percent counter so subsequent non-blocking calls return meaningful deltas
_PSUTIL_PROC.cpu_percent(interval=None)


class PacedJobGuard:
    """Cross-restart job pacing using Redis key `wiib:job:{key}:last` (matches PacedAspect.java)."""

    def __init__(self, redis: RedisClient) -> None:
        self.redis = redis

    @staticmethod
    def redis_key(key: str) -> str:
        return f"wiib:job:{key}:last"

    async def should_run(self, key: str, interval_ms: int, *, now_ms: int | None = None) -> bool:
        last_raw = await self.redis.get(self.redis_key(key))
        if last_raw is None:
            return True
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        return (now - int(last_raw)) >= interval_ms

    async def mark_ran(self, key: str, *, now_ms: int | None = None) -> None:
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        await self.redis.set(self.redis_key(key), str(now))

    async def run_if_due(
        self,
        key: str,
        interval_ms: int,
        fn: Callable[[], Awaitable[T]],
        *,
        now_ms: int | None = None,
    ) -> tuple[bool, T | None]:
        """Run async job only if elapsed >= interval_ms; always records completion timestamp in finally."""
        if not await self.should_run(key, interval_ms, now_ms=now_ms):
            return False, None
        try:
            res = await fn()
            return True, res
        finally:
            await self.mark_ran(key, now_ms=now_ms)


def collect_process_metrics() -> ProcessMetricsLite:
    """Collect current Python process metrics in upstream JvmMetrics.collectLite() JSON shape."""
    global _PEAK_THREADS
    mem = _PSUTIL_PROC.memory_info()
    vm = psutil.virtual_memory()
    rss_mb = mem.rss // (1024 * 1024)
    vms_mb = mem.vms // (1024 * 1024)
    total_mb = vm.total // (1024 * 1024)

    threads = threading.enumerate()
    current_threads = len(threads)
    if current_threads > _PEAK_THREADS:
        _PEAK_THREADS = current_threads
    daemon_threads = sum(1 for t in threads if t.daemon)

    try:
        asyncio_tasks = len(asyncio.all_tasks())
    except RuntimeError:
        asyncio_tasks = 0

    gc_items = [
        GcMetricLite(name=f"gen{idx}", count=int(stat.get("collections", 0)), time_ms=0)
        for idx, stat in enumerate(gc.get_stats())
    ]

    cpu_raw = _PSUTIL_PROC.cpu_percent(interval=None)
    cpu_pct = round(cpu_raw) if cpu_raw >= 0 else -1
    uptime_sec = int(time.monotonic() - _PROCESS_START_MONOTONIC)

    return ProcessMetricsLite(
        heap=MemoryUsageLite(used=rss_mb, committed=rss_mb, max=total_mb),
        non_heap=MemoryUsageLite(used=vms_mb, committed=asyncio_tasks, max=-1),
        thread=ThreadMetricsLite(current=current_threads, peak=_PEAK_THREADS, daemon=daemon_threads),
        gc=gc_items,
        cpu_pct=cpu_pct,
        uptime_sec=uptime_sec,
    )
