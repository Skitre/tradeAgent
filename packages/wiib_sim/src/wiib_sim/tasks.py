"""Scheduled background tasks and consumer lifecycle manager (`SimScheduler`) for `wiib_sim`.

Coordinates:
- 13 APScheduler jobs (interval + local-TZ cron + UTC cron)
- Plus 5s `SimMonitorTask` and lifecycle management for `WsBroadcastRelay`,
  `PredictionRoundConsumer`, `MatchPriceConsumer`, and `TradeStreamConsumer`
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

logger = logging.getLogger(__name__)

UTC = ZoneInfo("UTC")

# Canonical IDs for all 13 APScheduler jobs (+ SimMonitorTask = 14 scheduled jobs)
SIM_SCHEDULED_JOB_IDS: tuple[str, ...] = (
    "sweep_cross_accounts",
    "sweep_futures_liquidation",
    "sweep_trade_triggers",
    "sweep_futures_triggered_orders",
    "refresh_trader_symbols",
    "settle_funding_fees",
    "sweep_stuck_prediction_rounds",
    "crypto_hourly_maintenance",
    "futures_hourly_maintenance",
    "daily_asset_snapshot",
    "refresh_trade_filters",
    "reset_bankrupt_users",
    "accrue_interest_and_check_bankruptcy",
)


def _resolve_tz(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except Exception:
        logger.warning("[SimScheduler] Unknown TZ %r, falling back to UTC", tz_name)
        return UTC


class SimScheduler:
    """Coordinates all 13 APScheduler jobs, 5s process monitor, and realtime consumers."""

    def __init__(
        self,
        *,
        tz_name: str = "Asia/Singapore",
        # Scheduled task targets
        cross_liquidation: Any,
        futures_liquidation: Any,
        trade_stream_consumer: Any,
        futures_settlement: Any,
        trader_symbol_service: Any,
        funding_rate_service: Any,
        prediction_service: Any,
        crypto_order_service: Any,
        position_index: Any,
        snapshot_service: Any,
        trade_filters: Any,
        bankruptcy_service: Any,
        margin_service: Any,
        # Realtime consumers & monitor managed alongside scheduler
        ws_relay: Any,
        sim_monitor: Any,
        prediction_consumer: Any,
        match_price_consumer: Any,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.tz_name = tz_name
        self.local_tz = _resolve_tz(tz_name)
        self._now_fn: Callable[[], datetime] = now_fn or (lambda: datetime.now(self.local_tz))

        self.cross_liquidation = cross_liquidation
        self.futures_liquidation = futures_liquidation
        self.trade_stream_consumer = trade_stream_consumer
        self.futures_settlement = futures_settlement
        self.trader_symbol_service = trader_symbol_service
        self.funding_rate_service = funding_rate_service
        self.prediction_service = prediction_service
        self.crypto_order_service = crypto_order_service
        self.position_index = position_index
        self.snapshot_service = snapshot_service
        self.trade_filters = trade_filters
        self.bankruptcy_service = bankruptcy_service
        self.margin_service = margin_service

        self.ws_relay = ws_relay
        self.sim_monitor = sim_monitor
        self.prediction_consumer = prediction_consumer
        self.match_price_consumer = match_price_consumer

        self._in_flight: int = 0
        self._scheduler_started: bool = False
        self._consumers_open: bool = False
        self._scheduler = AsyncIOScheduler(
            timezone=self.local_tz,
            job_defaults={
                "coalesce": True,
                "max_instances": 1,
                "misfire_grace_time": 60,
            },
        )
        self._register_jobs()

    @property
    def scheduler(self) -> AsyncIOScheduler:
        return self._scheduler

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def consumers_open(self) -> bool:
        return self._consumers_open

    def scheduled_job_ids(self) -> list[str]:
        """Return registered APScheduler job IDs."""
        return [job.id for job in self._scheduler.get_jobs()]

    def _register_jobs(self) -> None:
        # 30s interval fallback sweeps
        self._add_interval_job("sweep_cross_accounts", 30, self.run_sweep_cross_accounts)
        self._add_interval_job("sweep_futures_liquidation", 30, self.run_sweep_futures_liquidation)
        self._add_interval_job("sweep_trade_triggers", 30, self.run_sweep_trade_triggers)
        self._add_interval_job("sweep_futures_triggered_orders", 30, self.run_sweep_futures_triggered_orders)

        # 60s interval tasks
        self._add_interval_job("refresh_trader_symbols", 60, self.run_refresh_trader_symbols)
        self._add_interval_job("settle_funding_fees", 60, self.run_settle_funding_fees)

        # Cron 30 */5 * * * * (local TZ)
        self._scheduler.add_job(
            self.run_sweep_stuck_prediction_rounds,
            trigger=CronTrigger(minute="*/5", second="30", timezone=self.local_tz),
            id="sweep_stuck_prediction_rounds",
            replace_existing=True,
        )

        # Hourly 0 0 * * * * (local TZ)
        self._scheduler.add_job(
            self.run_crypto_hourly_maintenance,
            trigger=CronTrigger(minute="0", second="0", timezone=self.local_tz),
            id="crypto_hourly_maintenance",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self.run_futures_hourly_maintenance,
            trigger=CronTrigger(minute="0", second="0", timezone=self.local_tz),
            id="futures_hourly_maintenance",
            replace_existing=True,
        )

        # Daily 00:00 local TZ
        self._scheduler.add_job(
            self.run_daily_asset_snapshot,
            trigger=CronTrigger(hour="0", minute="0", second="0", timezone=self.local_tz),
            id="daily_asset_snapshot",
            replace_existing=True,
        )

        # Daily 00:30 UTC
        self._scheduler.add_job(
            self.run_refresh_trade_filters,
            trigger=CronTrigger(hour="0", minute="30", second="0", timezone=UTC),
            id="refresh_trade_filters",
            replace_existing=True,
        )

        # Daily 09:00 local TZ
        self._scheduler.add_job(
            self.run_reset_bankrupt_users,
            trigger=CronTrigger(hour="9", minute="0", second="0", timezone=self.local_tz),
            id="reset_bankrupt_users",
            replace_existing=True,
        )

        # Daily 17:00 local TZ
        self._scheduler.add_job(
            self.run_accrue_interest_and_check_bankruptcy,
            trigger=CronTrigger(hour="17", minute="0", second="0", timezone=self.local_tz),
            id="accrue_interest_and_check_bankruptcy",
            replace_existing=True,
        )

    def _add_interval_job(
        self,
        job_id: str,
        seconds: int,
        coro_fn: Callable[[], Awaitable[None]],
    ) -> None:
        self._scheduler.add_job(
            coro_fn,
            trigger=IntervalTrigger(seconds=seconds, timezone=self.local_tz),
            id=job_id,
            replace_existing=True,
        )

    async def _run_guarded(self, name: str, action: Callable[[], Awaitable[Any]]) -> None:
        self._in_flight += 1
        try:
            await action()
        except Exception as exc:
            logger.error("[SimScheduler] Job %s failed: %s", name, exc, exc_info=exc)
        finally:
            self._in_flight -= 1

    # ==================== Scheduled Job Entry Points ====================

    async def run_sweep_cross_accounts(self) -> None:
        await self._run_guarded("sweep_cross_accounts", self.cross_liquidation.sweep_all)

    async def run_sweep_futures_liquidation(self) -> None:
        await self._run_guarded("sweep_futures_liquidation", self.futures_liquidation.sweep_all)

    async def run_sweep_trade_triggers(self) -> None:
        await self._run_guarded("sweep_trade_triggers", self.trade_stream_consumer.sweep)

    async def run_sweep_futures_triggered_orders(self) -> None:
        await self._run_guarded("sweep_futures_triggered_orders", self.futures_settlement.execute_triggered_orders)

    async def run_refresh_trader_symbols(self) -> None:
        await self._run_guarded("refresh_trader_symbols", self.trader_symbol_service.refresh)

    async def run_settle_funding_fees(self) -> None:
        await self._run_guarded("settle_funding_fees", self.funding_rate_service.settle_due)

    async def run_sweep_stuck_prediction_rounds(self) -> None:
        await self._run_guarded("sweep_stuck_prediction_rounds", self.prediction_service.sweep_stuck_rounds)

    async def run_crypto_hourly_maintenance(self) -> None:
        async def _work() -> None:
            await self.crypto_order_service.execute_triggered_orders()
            await self.crypto_order_service.reconcile_limit_order_index()

        await self._run_guarded("crypto_hourly_maintenance", _work)

    async def run_futures_hourly_maintenance(self) -> None:
        async def _work() -> None:
            await self.futures_settlement.reconcile_limit_order_index()
            await self.position_index.reconcile_position_index()

        await self._run_guarded("futures_hourly_maintenance", _work)

    def _local_today(self) -> date:
        """Current calendar date in `self.local_tz` (independent of OS system timezone)."""
        now = self._now_fn()
        if now.tzinfo is None:
            return now.replace(tzinfo=self.local_tz).date()
        return now.astimezone(self.local_tz).date()

    async def run_daily_asset_snapshot(self) -> None:
        target = self._local_today() - timedelta(days=1)
        await self._run_guarded(
            "daily_asset_snapshot",
            lambda: self.snapshot_service.snapshot_all(target),
        )

    async def run_refresh_trade_filters(self) -> None:
        await self._run_guarded("refresh_trade_filters", self.trade_filters.refresh_from_binance)

    async def run_reset_bankrupt_users(self) -> None:
        today = self._local_today()
        await self._run_guarded(
            "reset_bankrupt_users",
            lambda: self.bankruptcy_service.reset_bankrupt_users(today),
        )

    async def run_accrue_interest_and_check_bankruptcy(self) -> None:
        async def _work() -> None:
            today = self._local_today()
            await self.margin_service.accrue_daily_interest(today)
            await self.bankruptcy_service.check_and_liquidate_all(today)

        await self._run_guarded("accrue_interest_and_check_bankruptcy", _work)

    # ==================== Lifecycle ====================

    async def start(self) -> None:
        """Open consumers, WS relay/monitor, and start APScheduler."""
        if not self._consumers_open:
            await self.ws_relay.start()
            self.sim_monitor.start()
            await self.prediction_consumer.start()
            await self.trade_stream_consumer.open()
            await self.match_price_consumer.open()
            self._consumers_open = True

        if not self._scheduler_started:
            self._scheduler.start()
            self._scheduler_started = True
        logger.info("[SimScheduler] Started (jobs=%d, tz=%s)", len(self._scheduler.get_jobs()), self.tz_name)

    async def shutdown(self) -> None:
        """Stop consumers and shut down APScheduler."""
        if self._scheduler_started:
            try:
                self._scheduler.shutdown(wait=False)
            except Exception as exc:
                logger.warning("[SimScheduler] Error shutting down scheduler: %s", exc)
            self._scheduler_started = False

        if self._consumers_open:
            self._consumers_open = False
            for name, fn in (
                ("match_price_consumer", self.match_price_consumer.close),
                ("trade_stream_consumer", self.trade_stream_consumer.close),
                ("prediction_consumer", self.prediction_consumer.stop),
                ("sim_monitor", self.sim_monitor.stop),
                ("ws_relay", self.ws_relay.stop),
            ):
                try:
                    await fn()
                except Exception as exc:
                    logger.warning("[SimScheduler] Error closing %s: %s", name, exc)
