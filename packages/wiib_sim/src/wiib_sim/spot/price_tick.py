"""PriceTick and TradeHit helpers shared by spot and futures trigger matching."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from wiib_common.market.binance_rest import KlineBar
from wiib_common.market.depth_cache import TradeRecord
from wiib_common.market.symbols import to_decimal


@dataclass(frozen=True, slots=True)
class PriceTick:
    """Single tick or 1m gap bar used to evaluate limit/SL/TP triggers."""

    open: Decimal
    low: Decimal
    high: Decimal
    at: int  # epoch ms

    @classmethod
    def of_trade(cls, trade: TradeRecord) -> PriceTick:
        p = to_decimal(trade.price)
        return cls(open=p, low=p, high=p, at=trade.received_at)

    @classmethod
    def of_bar(cls, bar: KlineBar) -> PriceTick:
        return cls(
            open=to_decimal(bar.open),
            low=to_decimal(bar.low),
            high=to_decimal(bar.high),
            at=bar.open_time,
        )

    @classmethod
    def of_price(cls, price: Decimal, now_ms: int) -> PriceTick:
        p = to_decimal(price)
        return cls(open=p, low=p, high=p, at=now_ms)

    @staticmethod
    def to_epoch_ms(dt: datetime | int | None) -> int:
        if dt is None:
            return 0
        if isinstance(dt, int):
            return dt
        # Naive timestamps come from PG TIMESTAMP in local server TZ (matching Java ZoneId.systemDefault())
        return int(dt.timestamp() * 1000)

    @staticmethod
    def low_high(ticks: Sequence[PriceTick]) -> tuple[Decimal, Decimal]:
        low = ticks[0].low
        high = ticks[0].high
        for t in ticks[1:]:
            if t.low < low:
                low = t.low
            if t.high > high:
                high = t.high
        return low, high

    @staticmethod
    def first_touch(
        ticks: Sequence[PriceTick],
        since: int,
        level: Decimal,
        *,
        below: bool,
        strict: bool,
    ) -> int:
        """Index of first tick at/after `since` that touches/crosses `level`, or -1."""
        lvl = to_decimal(level)
        for i, t in enumerate(ticks):
            if t.at < since:
                continue
            val = t.low if below else t.high
            if below:
                touched = val < lvl if strict else val <= lvl
            else:
                touched = val > lvl if strict else val >= lvl
            if touched:
                return i
        return -1

    def touch_price(self, level: Decimal, *, below: bool) -> Decimal:
        """Price when level is touched: open if gapped past level, otherwise level."""
        lvl = to_decimal(level)
        if below:
            return self.open if self.open <= lvl else lvl
        return self.open if self.open >= lvl else lvl


@dataclass(slots=True)
class TradeHit:
    """Deferred trigger execution item ordered by (tick, stop_loss desc)."""

    tick: int
    stop_loss: bool
    user_id: int
    action: Callable[[], Awaitable[None]]
