"""Merged futures order book combining top-20 snapshots with deeper incremental diffs.

Faithfully ports upstream Java `DepthParse.java`, `OrderBook.java`, and `OrderBooks.java`:
- Prices parsed into exact 1e8 integer units (`parse_units`)
- Tick size derived dynamically as GCD of adjacent top-20 price differences
- Incremental diffs chained via `pu == last_u` (resets deeper map on gap/reconnect)
- Levels pruned outside `KEEP_TICKS = 40_000` ticks from best bid/ask
- 4 step ladders (`tick * {1, 10, 100, 1000}`), bids floor-bucketed, asks ceil-bucketed, max 10 rows/side
- 500ms broadcaster to `ws:broadcast:depth`, skipped if `now - top_at > 2000ms`
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from wiib_common.redis_client import MarketBroadcaster

logger = logging.getLogger(__name__)

_SCALE = 8
_SCALE_POW = 10**_SCALE


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass(frozen=True, slots=True)
class Levels:
    """One side of an order book, ordered best-price-first."""

    px: tuple[int, ...]
    qty: tuple[float, ...]

    @property
    def size(self) -> int:
        return len(self.px)


EMPTY_LEVELS = Levels(px=(), qty=())


def parse_units(text: str) -> int:
    """Convert decimal price string to exact 1e8 integer units (e.g. '64599.20' -> 6459920000000)."""
    v = 0
    frac = -1
    for ch in text:
        if ch == ".":
            frac = 0
            continue
        if "0" <= ch <= "9":
            if frac >= 0:
                if frac >= _SCALE:
                    continue
                frac += 1
            v = v * 10 + (ord(ch) - 48)
    missing = _SCALE - max(frac, 0)
    if missing > 0:
        v *= 10**missing
    return v


def parse_levels(raw: str, key: str) -> Levels:
    """Parse compact Binance JSON side array following `key` (e.g. '\"b\":[' or '\"a\":[')."""
    idx = raw.find(key)
    if idx < 0:
        return EMPTY_LEVELS
    i = idx + len(key)
    n_raw = len(raw)
    px_list: list[int] = []
    qty_list: list[float] = []

    while i < n_raw and raw[i] in " \t\r\n":
        i += 1
    while i < n_raw and raw[i] == "[":
        p0 = raw.find('"', i + 1)
        if p0 < 0:
            break
        p0 += 1
        p1 = raw.find('"', p0)
        if p1 < 0:
            break
        q0 = raw.find('"', p1 + 1)
        if q0 < 0:
            break
        q0 += 1
        q1 = raw.find('"', q0)
        if q1 < 0:
            break
        px_list.append(parse_units(raw[p0:p1]))
        qty_list.append(float(raw[q0:q1]))
        end_bracket = raw.find("]", q1 + 1)
        if end_bracket < 0:
            break
        i = end_bracket + 1
        while i < n_raw and raw[i] in " \t\r\n":
            i += 1
        if i < n_raw and raw[i] == ",":
            i += 1
            while i < n_raw and raw[i] in " \t\r\n":
                i += 1
    return Levels(px=tuple(px_list), qty=tuple(qty_list))


def format_scaled_int(value: int, scale: int) -> str:
    """Exact equivalent of Java `BigDecimal.valueOf(value, scale).stripTrailingZeros().toPlainString()`."""
    if value == 0:
        return "0"
    neg = value < 0
    abs_val = -value if neg else value
    divisor = 10**scale
    int_part, frac_part = divmod(abs_val, divisor)
    if frac_part == 0:
        return f"-{int_part}" if neg else str(int_part)
    frac_str = f"{frac_part:0{scale}d}".rstrip("0")
    return f"-{int_part}.{frac_str}" if neg else f"{int_part}.{frac_str}"


def _java_round_qty_6(total: float) -> str:
    """Match Java `BigDecimal.valueOf(Math.round(sum * 1e6), 6).stripTrailingZeros().toPlainString()`."""
    rounded = math.floor(total * 1e6 + 0.5)
    return format_scaled_int(rounded, 6)


class _LadderMerger:
    """Aggregates ordered levels into price buckets, emitting at most ROWS rows."""

    __slots__ = ("_out", "_step", "_bid", "_rows", "_bucket", "_sum", "_open")

    def __init__(self, out: list[str], step: int, bid: bool) -> None:
        self._out = out
        self._step = step
        self._bid = bid
        self._rows = 0
        self._bucket = 0
        self._sum = 0.0
        self._open = False

    def add(self, px: int, qty: float) -> bool:
        step = self._step
        b = (px // step) * step if self._bid else -((-px) // step) * step
        if self._open and b != self._bucket:
            self.flush()
            if self._rows == OrderBook.ROWS:
                return False
        self._bucket = b
        self._sum += qty
        self._open = True
        return True

    def flush(self) -> None:
        if not self._open:
            return
        if self._rows > 0:
            self._out.append(",")
        self._rows += 1
        self._out.append(f"[{format_scaled_int(self._bucket, _SCALE)},{_java_round_qty_6(self._sum)}]")
        self._sum = 0.0
        self._open = False


class OrderBook:
    """Single-symbol local order book combining top-20 snapshots and deeper diff levels."""

    ROWS: int = 10
    STEP_MULTS: tuple[int, ...] = (1, 10, 100, 1000)
    KEEP_TICKS: int = STEP_MULTS[-1] * ROWS * 4  # 40_000

    def __init__(self) -> None:
        self._bids: dict[int, float] = {}
        self._asks: dict[int, float] = {}
        self._top_bids: Levels = EMPTY_LEVELS
        self._top_asks: Levels = EMPTY_LEVELS
        self._last_u: int = 0
        self._tick: int = 0

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def last_u(self) -> int:
        return self._last_u

    def on_top(self, bids: Levels, asks: Levels) -> None:
        """Replace top-20 snapshot and refine GCD tick size from adjacent price differences."""
        self._top_bids = bids
        self._top_asks = asks
        t = self._tick
        for i in range(1, bids.size):
            t = math.gcd(t, bids.px[i - 1] - bids.px[i])
        for i in range(1, asks.size):
            t = math.gcd(t, asks.px[i] - asks.px[i - 1])
        self._tick = t

    def on_diff(self, pu: int, u: int, bids: Levels, asks: Levels) -> bool:
        """Apply incremental diff update; resets deeper book if `pu != last_u`. Returns chained bool."""
        chained = self._last_u == 0 or pu == self._last_u
        if not chained:
            self._bids.clear()
            self._asks.clear()
        self._last_u = u
        self._put(self._bids, bids, is_bid=True)
        self._put(self._asks, asks, is_bid=False)
        return chained

    def reset_diff(self) -> None:
        """Reset incremental levels and sequence chain on diff stream reconnect/disconnect."""
        self._bids.clear()
        self._asks.clear()
        self._last_u = 0

    def reset_top(self) -> None:
        """Reset top-20 snapshot and tick on depth20 disconnect (suppresses output until recovered)."""
        self._top_bids = EMPTY_LEVELS
        self._top_asks = EMPTY_LEVELS
        self._tick = 0

    def snapshot(self) -> str | None:
        """Render 4-step merged JSON ladders or None if top-20/tick is not ready."""
        if self._tick == 0 or self._top_bids.size == 0 or self._top_asks.size == 0:
            return None

        bid_limit = self._keep_limit(is_bid=True)
        ask_limit = self._keep_limit(is_bid=False)
        if bid_limit is not None:
            for px in [k for k in self._bids if k < bid_limit]:
                del self._bids[px]
        if ask_limit is not None:
            for px in [k for k in self._asks if k > ask_limit]:
                del self._asks[px]

        # Pre-sort deeper levels strictly outside top-20 once per snapshot across all 4 ladders
        bid_cutoff = self._top_bids.px[-1]
        ask_cutoff = self._top_asks.px[-1]
        deeper_bids = sorted(((px, qty) for px, qty in self._bids.items() if px < bid_cutoff), reverse=True)
        deeper_asks = sorted((px, qty) for px, qty in self._asks.items() if px > ask_cutoff)

        parts: list[str] = ['{"ladders":[']
        for idx, mult in enumerate(self.STEP_MULTS):
            step = self._tick * mult
            if idx > 0:
                parts.append(",")
            parts.append(f'{{"step":"{format_scaled_int(step, _SCALE)}","b":[')
            self._build_ladder(parts, self._top_bids, deeper_bids, is_bid=True, step=step)
            parts.append('],"a":[')
            self._build_ladder(parts, self._top_asks, deeper_asks, is_bid=False, step=step)
            parts.append("]}")
        parts.append("]}")
        return "".join(parts)

    def _put(self, side: dict[int, float], levels: Levels, *, is_bid: bool) -> None:
        limit = self._keep_limit(is_bid=is_bid)
        for i in range(levels.size):
            px = levels.px[i]
            qty = levels.qty[i]
            out_of_range = limit is not None and (px < limit if is_bid else px > limit)
            if qty == 0.0 or out_of_range:
                side.pop(px, None)
            else:
                side[px] = qty

    def _keep_limit(self, *, is_bid: bool) -> int | None:
        top = self._top_bids if is_bid else self._top_asks
        if self._tick == 0 or top.size == 0:
            return None
        span = self._tick * self.KEEP_TICKS
        return top.px[0] - span if is_bid else top.px[0] + span

    @staticmethod
    def _build_ladder(
        out: list[str],
        top: Levels,
        deeper: list[tuple[int, float]],
        *,
        is_bid: bool,
        step: int,
    ) -> None:
        merger = _LadderMerger(out, step, is_bid)
        for i in range(top.size):
            if not merger.add(top.px[i], top.qty[i]):
                return
        for px, qty in deeper:
            if not merger.add(px, qty):
                return
        merger.flush()


class OrderBooks:
    """Multi-symbol futures order book coordinator with 500ms broadcast loop."""

    STALE_MS: int = 2_000
    PUBLISH_INTERVAL_SEC: float = 0.5

    def __init__(
        self,
        broadcaster: MarketBroadcaster,
        *,
        clock_ms: Callable[[], int] = _now_ms,
        publish_interval_sec: float = PUBLISH_INTERVAL_SEC,
    ) -> None:
        self._broadcaster = broadcaster
        self._clock_ms = clock_ms
        self._publish_interval_sec = publish_interval_sec
        self._books: dict[str, OrderBook] = {}
        self._top_at: int = 0
        self._task: asyncio.Task[None] | None = None

    @property
    def top_at(self) -> int:
        return self._top_at

    def get_book(self, symbol: str) -> OrderBook:
        book = self._books.get(symbol)
        if book is None:
            book = OrderBook()
            self._books[symbol] = book
        return book

    def on_top(self, symbol: str, raw: str, at_ms: int) -> None:
        self._top_at = at_ms
        self.get_book(symbol).on_top(parse_levels(raw, '"b":['), parse_levels(raw, '"a":['))

    def on_diff(self, symbol: str, pu: int, u: int, raw: str) -> None:
        chained = self.get_book(symbol).on_diff(pu, u, parse_levels(raw, '"b":['), parse_levels(raw, '"a":['))
        if not chained:
            logger.warning("[OrderBook] %s diff gap (pu=%d), resetting deeper levels", symbol, pu)

    def reset_top(self) -> None:
        for book in self._books.values():
            book.reset_top()

    def reset_diff(self) -> None:
        for book in self._books.values():
            book.reset_diff()

    async def publish(self, *, now_ms: int | None = None) -> None:
        now = self._clock_ms() if now_ms is None else now_ms
        if now - self._top_at > self.STALE_MS:
            return
        for symbol, book in list(self._books.items()):
            payload = book.snapshot()
            if payload is not None:
                await self._broadcaster.broadcast_depth(symbol, payload)

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._publish_loop(), name="order-books-publish")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _publish_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._publish_interval_sec)
                await self.publish()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("[OrderBook] publish failed: %s", exc)
