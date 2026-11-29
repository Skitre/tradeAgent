"""Shared futures helper services: FuturesPrices, ClosedPositionCleanup, TradeEventPublisher, TradeNotificationService."""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from wiib_common.enums import ErrorCode, LedgerBizType, MarginMode
from wiib_common.exceptions import BizException
from wiib_common.redis_client import CacheService, RedisClient
from wiib_common.schemas import TradeEvent
from wiib_sim.futures.models import FuturesPositionRow, TxHooks, now_ms
from wiib_sim.futures.position_index import FuturesPositionIndexService
from wiib_sim.futures.protocols import (
    AtomicLedgerRepoProtocol,
    LedgerMeta,
    LimitOrderIndexProtocol,
    NotificationHookProtocol,
)

logger = logging.getLogger(__name__)

# Notification type constants matching upstream `Notification.java`
NOTIF_TYPE_LIQUIDATION = 3
NOTIF_TYPE_STOP_LOSS = 4
NOTIF_TYPE_TAKE_PROFIT = 5
NOTIF_TYPE_CROSS_LIQUIDATION = 6


class FuturesPrices:
    """Three price lookup semantics matching `FuturesPrices.java`."""

    OPEN_PRICE_MAX_AGE_MS: int = 30_000

    def __init__(self, cache: CacheService, *, now_ms_fn: Any | None = None) -> None:
        self.cache = cache
        self._now_ms = now_ms_fn or now_ms

    async def latest(self, symbol: str) -> Decimal:
        """Latest futures trade price with mark price fallback; raises 1601 if unavailable."""
        price = await self.cache.get_futures_price(symbol)
        if price is not None:
            return price
        price = await self.cache.get_mark_price(symbol)
        if price is None:
            raise BizException(ErrorCode.CRYPTO_PRICE_UNAVAILABLE)
        return price

    async def fresh(self, symbol: str) -> Decimal:
        """Freshness-gated latest price: requires feed markprice-at within 30s (else 1601)."""
        at = await self.cache.get_mark_price_at(symbol)
        if at is None or self._now_ms() - at > self.OPEN_PRICE_MAX_AGE_MS:
            raise BizException(ErrorCode.CRYPTO_PRICE_UNAVAILABLE)
        return await self.latest(symbol)

    async def mark(self, symbol: str) -> Decimal:
        """Mark price with latest futures trade price fallback; raises 1601 if unavailable."""
        mp = await self.cache.get_mark_price(symbol)
        if mp is not None:
            return mp
        price = await self.cache.get_futures_price(symbol)
        if price is None:
            raise BizException(ErrorCode.CRYPTO_PRICE_UNAVAILABLE)
        return price


class ClosedPositionCleanup:
    """Post-full-close cleanup executed inside the close/liquidation transaction after CAS succeeds.

    Matches `ClosedPositionCleanup.java`:
    1. Unregister position's LIQ/SL/TP ZSet entries.
    2. Cancel PENDING close limit orders for `position_id` and remove from `LimitOrderIndex`.
    3. Cancel PENDING/TRIGGERED grouped open orders (`group_id IS NOT NULL`, `cancel_reason='GROUP_CLOSED'`),
       unfreeze isolated `frozen_amount` (`FUTURES_LIMIT_UNFREEZE`), and remove from `LimitOrderIndex` after commit.
    """

    def __init__(
        self,
        repo: Any,
        position_index: FuturesPositionIndexService,
        ledger_repo: AtomicLedgerRepoProtocol,
        limit_index: LimitOrderIndexProtocol,
    ) -> None:
        self.repo = repo
        self.position_index = position_index
        self.ledger_repo = ledger_repo
        self.limit_index = limit_index

    async def run(self, conn: Any, position: FuturesPositionRow) -> None:
        await self.position_index.unregister_all(position)
        await self._cancel_close_orders(conn, position)
        await self._cancel_grouped_open_orders(conn, position)

    async def _cancel_close_orders(self, conn: Any, position: FuturesPositionRow) -> None:
        cancelled = await self.repo.cancel_pending_close_orders(position.id, conn=conn)
        for order in cancelled:
            await self.limit_index.remove_futures(order)

    async def _cancel_grouped_open_orders(self, conn: Any, position: FuturesPositionRow) -> None:
        cancelled = await self.repo.cancel_grouped_open_orders(
            position.user_id,
            position.symbol,
            f"OPEN_{position.side}",
            conn=conn,
        )
        for order in cancelled:
            if order.margin_mode != MarginMode.CROSS.value and order.frozen_amount and order.frozen_amount > 0:
                await self.ledger_repo.atomic_unfreeze_balance(
                    conn,
                    order.user_id,
                    order.frozen_amount,
                    LedgerMeta(
                        biz_type=LedgerBizType.FUTURES_LIMIT_UNFREEZE,
                        ref_type="FUTURES_ORDER",
                        ref_id=order.id,
                        symbol=position.symbol,
                    ),
                )
        if cancelled:
            async def _remove_all() -> None:
                for order in cancelled:
                    await self.limit_index.remove_futures(order)

            await TxHooks.run_after_commit(_remove_all)


class TradeEventPublisher:
    """Publishes `TradeEvent` JSON records to Redis Stream `stream:trade-event` (MAXLEN ~ 10000)."""

    MAXLEN: int = 10_000

    def __init__(self, redis: RedisClient) -> None:
        self.redis = redis

    async def publish_after_commit(self, event: TradeEvent) -> None:
        async def _send() -> None:
            await self.publish(event)

        await TxHooks.run_after_commit(_send)

    async def publish(self, event: TradeEvent) -> None:
        try:
            await self.redis.xadd(
                TradeEvent.STREAM,
                {"json": event.to_camel_json()},
                maxlen=self.MAXLEN,
                approximate=True,
            )
        except Exception as exc:
            logger.warning(
                "[TradeEvent] Publish failed type=%s userId=%s err=%s",
                event.type,
                event.user_id,
                exc,
            )


class TradeNotificationService:
    """Persists system trade notifications (types 3/4/5/6), pushes WS unread count, and publishes TradeEvent.

    Always invoked AFTER idempotent CAS (`cas_close_position` / `atomic_partial_close`) succeeds.
    """

    def __init__(
        self,
        event_publisher: TradeEventPublisher,
        notification_hook: NotificationHookProtocol | None = None,
        *,
        now_ms_fn: Any | None = None,
    ) -> None:
        self.event_publisher = event_publisher
        self.notification_hook = notification_hook
        self._now_ms = now_ms_fn or now_ms

    async def liquidation(
        self,
        conn: Any,
        position: FuturesPositionRow,
        price: Decimal,
        pnl: Decimal,
    ) -> None:
        await self._emit(
            conn,
            user_id=position.user_id,
            notif_type=NOTIF_TYPE_LIQUIDATION,
            event_type=TradeEvent.LIQUIDATION,
            position_id=position.id,
            symbol=position.symbol,
            side=position.side,
            quantity=position.quantity,
            price=price,
            pnl=pnl,
        )

    async def protective_close(
        self,
        conn: Any,
        position: FuturesPositionRow,
        closed_qty: Decimal,
        price: Decimal,
        pnl: Decimal,
        *,
        is_stop_loss: bool,
    ) -> None:
        await self._emit(
            conn,
            user_id=position.user_id,
            notif_type=NOTIF_TYPE_STOP_LOSS if is_stop_loss else NOTIF_TYPE_TAKE_PROFIT,
            event_type=TradeEvent.STOP_LOSS if is_stop_loss else TradeEvent.TAKE_PROFIT,
            position_id=position.id,
            symbol=position.symbol,
            side=position.side,
            quantity=closed_qty,
            price=price,
            pnl=pnl,
        )

    async def cross_liquidation(
        self,
        conn: Any,
        user_id: int,
        closed_count: int,
        settle: Decimal,
    ) -> None:
        await self._emit(
            conn,
            user_id=user_id,
            notif_type=NOTIF_TYPE_CROSS_LIQUIDATION,
            event_type=TradeEvent.CROSS_LIQUIDATION,
            position_id=None,
            symbol=None,
            side=None,
            quantity=Decimal(closed_count),
            price=None,
            pnl=settle,
        )

    async def _emit(
        self,
        conn: Any,
        *,
        user_id: int,
        notif_type: int,
        event_type: str,
        position_id: int | None,
        symbol: str | None,
        side: str | None,
        quantity: Decimal | None,
        price: Decimal | None,
        pnl: Decimal | None,
    ) -> None:
        if self.notification_hook is not None:
            await self.notification_hook.insert_notification(
                conn,
                user_id=user_id,
                notif_type=notif_type,
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                pnl=pnl,
            )

            async def _push() -> None:
                assert self.notification_hook is not None
                await self.notification_hook.push_unread_after_commit(user_id)

            await TxHooks.run_after_commit(_push)

        await self.event_publisher.publish_after_commit(
            TradeEvent(
                type=event_type,
                user_id=user_id,
                position_id=position_id,
                order_id=None,
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                pnl=pnl,
                at=self._now_ms(),
            )
        )
