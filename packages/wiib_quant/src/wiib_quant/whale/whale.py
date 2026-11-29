"""Hyperliquid whale qualification, position aggregation, pool/poll tasks, query service, and FastAPI router."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Context, Decimal, localcontext
from typing import Any

from fastapi import APIRouter
from pydantic import Field

from wiib_common.db import Database
from wiib_common.schemas import CamelModel, Result
from wiib_quant.clients.feeds import (
    HyperliquidAccountState,
    HyperliquidAssetCtx,
    HyperliquidBucket,
    HyperliquidClient,
    HyperliquidPosition,
)

logger = logging.getLogger(__name__)

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_Q2 = Decimal("0.01")
_Q4 = Decimal("0.0001")
_Q8 = Decimal("0.00000001")
_HIGH_PREC = Context(prec=50, rounding=ROUND_HALF_UP)


def _plain_decimal(v: Decimal) -> str:
    if v == _ZERO:
        return "0"
    s = format(v.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


# ==================== Configuration ====================


@dataclass(frozen=True, slots=True)
class WhaleConfig:
    """Configuration matching upstream WhaleProperties."""

    enabled: bool = True
    coins: tuple[str, ...] = ("BTC", "ETH", "SOL", "XRP", "DOGE")
    leaderboard_url: str = HyperliquidClient.DEFAULT_LEADERBOARD_URL
    max_in_flight: int = 8
    # Pool discovery (04:30 SGT daily)
    pool_weight_per_minute: int = 800
    min_leaderboard_value: Decimal = Decimal("300000")
    min_account_value: Decimal = Decimal("1000000")
    max_positions: int = 10
    cap: int = 1000
    # Position polling (10m SGT)
    poll_weight_per_minute: int = 300
    min_position_value: Decimal = Decimal("100000")


WhaleProperties = WhaleConfig


# ==================== Qualification Rules (Pure) ====================


@dataclass(frozen=True, slots=True)
class QualificationRules:
    min_account_value: Decimal
    max_positions: int
    min_position_value: Decimal
    coins: frozenset[str]
    cap: int


@dataclass(frozen=True, slots=True)
class WhaleCandidate:
    address: str
    parent_address: str | None
    role: str | None
    state: HyperliquidAccountState

    @property
    def is_master(self) -> bool:
        return self.parent_address is None

    def with_role(self, new_role: str | None) -> WhaleCandidate:
        return WhaleCandidate(
            address=self.address,
            parent_address=self.parent_address,
            role=new_role,
            state=self.state,
        )


@dataclass(frozen=True, slots=True)
class WhaleVerdict:
    candidate: WhaleCandidate
    tracked_max_position: Decimal
    reject_reason: str | None
    in_pool: bool

    @property
    def passed(self) -> bool:
        return self.reject_reason is None

    def has_tracked_position(self, rules: QualificationRules) -> bool:
        return self.tracked_max_position >= rules.min_position_value


class WhaleQualifier:
    """Pure whale qualification gates (Gate 1 size/position count + Gate 2 vault filter & cap ranking)."""

    SMALL = "SMALL"
    TOO_MANY_POSITIONS = "TOO_MANY_POSITIONS"
    VAULT = "VAULT"
    OVER_CAP = "OVER_CAP"

    Rules = QualificationRules
    Candidate = WhaleCandidate
    Verdict = WhaleVerdict

    @classmethod
    def gate1(cls, candidate: WhaleCandidate, rules: QualificationRules) -> WhaleVerdict:
        state = candidate.state
        tracked_max = cls.tracked_max_position(state, rules.coins)
        if len(state.positions) > rules.max_positions:
            return WhaleVerdict(candidate, tracked_max, cls.TOO_MANY_POSITIONS, False)
        big_account = state.account_value >= rules.min_account_value
        big_position = tracked_max >= rules.min_position_value
        if not big_account and not big_position:
            return WhaleVerdict(candidate, tracked_max, cls.SMALL, False)
        return WhaleVerdict(candidate, tracked_max, None, False)

    @staticmethod
    def tracked_max_position(state: HyperliquidAccountState, coins: frozenset[str] | set[str]) -> Decimal:
        mx = _ZERO
        for p in state.positions:
            if p.coin in coins and p.position_value > mx:
                mx = p.position_value
        return mx

    @staticmethod
    def is_vault(role: str | None) -> bool:
        return role == "vault"

    @classmethod
    def rank(cls, passed_gate1: Sequence[WhaleVerdict], rules: QualificationRules) -> list[WhaleVerdict]:
        out: list[WhaleVerdict] = []
        eligible: list[WhaleVerdict] = []
        for v in passed_gate1:
            if cls.is_vault(v.candidate.role):
                out.append(WhaleVerdict(v.candidate, v.tracked_max_position, cls.VAULT, False))
            else:
                eligible.append(v)
        # Sort: tracked-large first, then account_value DESC
        eligible.sort(
            key=lambda v: (1 if v.has_tracked_position(rules) else 0, v.candidate.state.account_value),
            reverse=True,
        )
        for idx, v in enumerate(eligible):
            in_pool = idx < rules.cap
            out.append(
                WhaleVerdict(
                    v.candidate,
                    v.tracked_max_position,
                    None if in_pool else cls.OVER_CAP,
                    in_pool,
                )
            )
        return out


# ==================== Aggregation & Bucket Math (Pure) ====================


class WhaleSide(CamelModel):
    count: int
    notional: Decimal | None = None
    wavg_entry: Decimal | None = None
    median_entry: Decimal | None = None
    top1_share: Decimal | None = None
    upnl: Decimal | None = None


@dataclass(frozen=True, slots=True)
class CoinSnapshot:
    coin: str
    price: Decimal
    hl_open_interest: Decimal
    long_side: WhaleSide
    short_side: WhaleSide
    entry_buckets_json: str
    liq_buckets_json: str


class WhaleAggregator:
    """Pure position aggregation: >=$100k filter, 0.25% entry buckets, 0.5% liq buckets."""

    ENTRY_WIDTH_PCT = Decimal("0.0025")
    LIQ_WIDTH_PCT = Decimal("0.005")
    EMPTY_SIDE = WhaleSide(count=0, notional=_ZERO)

    Side = WhaleSide
    CoinSnapshot = CoinSnapshot

    @classmethod
    def aggregate(
        cls,
        coin: str,
        mark_px: Decimal,
        open_interest: Decimal,
        positions: Sequence[HyperliquidPosition],
        min_position_value: Decimal,
    ) -> CoinSnapshot:
        longs: list[HyperliquidPosition] = []
        shorts: list[HyperliquidPosition] = []
        for p in positions:
            if p.position_value < min_position_value:
                continue
            if p.szi > _ZERO:
                longs.append(p)
            elif p.szi < _ZERO:
                shorts.append(p)
        hl_oi = (open_interest * mark_px).quantize(_Q2, rounding=ROUND_HALF_UP)
        return CoinSnapshot(
            coin=coin,
            price=mark_px,
            hl_open_interest=hl_oi,
            long_side=cls.side(longs),
            short_side=cls.side(shorts),
            entry_buckets_json=cls.buckets(mark_px * cls.ENTRY_WIDTH_PCT, longs, shorts, lambda p: p.entry_px),
            liq_buckets_json=cls.buckets(mark_px * cls.LIQ_WIDTH_PCT, longs, shorts, lambda p: p.liquidation_px),
        )

    @classmethod
    def side(cls, positions: Sequence[HyperliquidPosition]) -> WhaleSide:
        if not positions:
            return cls.EMPTY_SIDE
        notional = _ZERO
        total_size = _ZERO
        weighted = _ZERO
        upnl = _ZERO
        max_notional = _ZERO
        entries: list[Decimal] = []
        for p in positions:
            abs_szi = abs(p.szi)
            notional += p.position_value
            total_size += abs_szi
            weighted += p.entry_px * abs_szi
            upnl += p.unrealized_pnl
            if p.position_value > max_notional:
                max_notional = p.position_value
            entries.append(p.entry_px)
        with localcontext(_HIGH_PREC):
            wavg = (weighted / total_size).quantize(_Q8, rounding=ROUND_HALF_UP)
            top1 = (max_notional / notional).quantize(_Q4, rounding=ROUND_HALF_UP)
        return WhaleSide(
            count=len(positions),
            notional=notional,
            wavg_entry=wavg,
            median_entry=cls.median(entries),
            top1_share=top1,
            upnl=upnl,
        )

    @staticmethod
    def median(values: Sequence[Decimal]) -> Decimal:
        sorted_vals = sorted(values)
        n = len(sorted_vals)
        if n % 2 == 1:
            return sorted_vals[n // 2]
        with localcontext(_HIGH_PREC):
            return ((sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / _TWO).quantize(
                _Q8, rounding=ROUND_HALF_UP
            )

    @classmethod
    def buckets(
        cls,
        width: Decimal,
        longs: Sequence[HyperliquidPosition],
        shorts: Sequence[HyperliquidPosition],
        price_of: Callable[[HyperliquidPosition], Decimal | None],
    ) -> str:
        bucket_map: dict[Decimal, list[Decimal]] = {}
        cls._fill(bucket_map, width, longs, price_of, 0)
        cls._fill(bucket_map, width, shorts, price_of, 1)
        items: list[str] = []
        for lower in sorted(bucket_map.keys()):
            long_n, short_n = bucket_map[lower]
            items.append(
                f"[{_plain_decimal(lower)},"
                f"{_plain_decimal(long_n.quantize(_Q2, rounding=ROUND_HALF_UP))},"
                f"{_plain_decimal(short_n.quantize(_Q2, rounding=ROUND_HALF_UP))}]"
            )
        return f'{{"width":{_plain_decimal(width)},"buckets":[{",".join(items)}]}}'

    @staticmethod
    def _fill(
        bucket_map: dict[Decimal, list[Decimal]],
        width: Decimal,
        positions: Sequence[HyperliquidPosition],
        price_of: Callable[[HyperliquidPosition], Decimal | None],
        slot: int,
    ) -> None:
        with localcontext(_HIGH_PREC):
            for p in positions:
                px = price_of(p)
                if px is None:
                    continue
                lower = (px / width).to_integral_value(rounding=ROUND_FLOOR) * width
                cell = bucket_map.get(lower)
                if cell is None:
                    cell = [_ZERO, _ZERO]
                    bucket_map[lower] = cell
                cell[slot] += p.position_value


# ==================== Repositories (PostgreSQL) ====================


@dataclass(frozen=True, slots=True)
class KnownWhaleAddress:
    address: str
    parent_address: str | None
    role: str | None


@dataclass(frozen=True, slots=True)
class WhaleAddressRow:
    address: str
    parent_address: str | None
    role: str | None
    in_pool: bool
    account_value: Decimal
    position_count: int
    tracked_max_position: Decimal
    reject_reason: str | None
    first_seen_at: int
    qualified_at: int | None


@dataclass(frozen=True, slots=True)
class WhaleSnapshotRow:
    observed_at: int
    coin: str
    price: Decimal
    hl_open_interest: Decimal
    pool_size: int
    long_count: int
    long_notional: Decimal
    long_wavg_entry: Decimal | None
    long_median_entry: Decimal | None
    long_top1_share: Decimal | None
    long_upnl: Decimal | None
    short_count: int
    short_notional: Decimal
    short_wavg_entry: Decimal | None
    short_median_entry: Decimal | None
    short_top1_share: Decimal | None
    short_upnl: Decimal | None
    entry_buckets_json: str
    liq_buckets_json: str


@dataclass(frozen=True, slots=True)
class WhalePositionRow:
    observed_at: int
    address: str
    coin: str
    szi: Decimal
    entry_px: Decimal | None = None
    position_value: Decimal | None = None
    leverage: int | None = None
    liquidation_px: Decimal | None = None
    unrealized_pnl: Decimal | None = None


@dataclass(frozen=True, slots=True)
class WhalePositionLatest:
    address: str
    coin: str
    szi: Decimal
    entry_px: Decimal | None


class WhaleAddressRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def select_known(self) -> list[KnownWhaleAddress]:
        rows = await self.db.fetch("SELECT address, parent_address, role FROM whale_address")
        return [
            KnownWhaleAddress(address=r["address"], parent_address=r["parent_address"], role=r["role"])
            for r in rows
        ]

    async def count(self) -> int:
        val = await self.db.fetchval("SELECT COUNT(*) FROM whale_address")
        return int(val or 0)

    async def select_pool_addresses(self) -> list[str]:
        rows = await self.db.fetch("SELECT address FROM whale_address WHERE in_pool ORDER BY account_value DESC")
        return [str(r["address"]) for r in rows]

    async def upsert(self, row: WhaleAddressRow) -> int:
        res = await self.db.execute(
            """
            INSERT INTO whale_address (
                address, parent_address, role, in_pool, account_value, position_count,
                tracked_max_position, reject_reason, first_seen_at, qualified_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            ON CONFLICT (address) DO UPDATE SET
                parent_address = COALESCE(EXCLUDED.parent_address, whale_address.parent_address),
                role = COALESCE(EXCLUDED.role, whale_address.role),
                in_pool = EXCLUDED.in_pool,
                account_value = EXCLUDED.account_value,
                position_count = EXCLUDED.position_count,
                tracked_max_position = EXCLUDED.tracked_max_position,
                reject_reason = EXCLUDED.reject_reason,
                qualified_at = COALESCE(EXCLUDED.qualified_at, whale_address.qualified_at),
                updated_at = CURRENT_TIMESTAMP
            """,
            row.address,
            row.parent_address,
            row.role,
            row.in_pool,
            row.account_value,
            row.position_count,
            row.tracked_max_position,
            row.reject_reason,
            row.first_seen_at,
            row.qualified_at,
        )
        return int(res.split()[-1]) if res and res.split()[-1].isdigit() else 0


class WhaleSnapshotRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def insert(self, row: WhaleSnapshotRow) -> int:
        res = await self.db.execute(
            """
            INSERT INTO whale_snapshot (
                observed_at, coin, price, hl_open_interest, pool_size,
                long_count, long_notional, long_wavg_entry, long_median_entry, long_top1_share, long_upnl,
                short_count, short_notional, short_wavg_entry, short_median_entry, short_top1_share, short_upnl,
                entry_buckets_json, liq_buckets_json
            )
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19)
            ON CONFLICT (observed_at, coin) DO NOTHING
            """,
            row.observed_at,
            row.coin,
            row.price,
            row.hl_open_interest,
            row.pool_size,
            row.long_count,
            row.long_notional,
            row.long_wavg_entry,
            row.long_median_entry,
            row.long_top1_share,
            row.long_upnl,
            row.short_count,
            row.short_notional,
            row.short_wavg_entry,
            row.short_median_entry,
            row.short_top1_share,
            row.short_upnl,
            row.entry_buckets_json,
            row.liq_buckets_json,
        )
        return int(res.split()[-1]) if res and res.split()[-1].isdigit() else 0

    async def select_latest(self, coin: str) -> WhaleSnapshotRow | None:
        r = await self.db.fetchrow(
            """
            SELECT observed_at, coin, price, hl_open_interest, pool_size,
                   long_count, long_notional, long_wavg_entry, long_median_entry, long_top1_share, long_upnl,
                   short_count, short_notional, short_wavg_entry, short_median_entry, short_top1_share, short_upnl,
                   entry_buckets_json, liq_buckets_json
            FROM whale_snapshot
            WHERE coin = $1
            ORDER BY observed_at DESC
            LIMIT 1
            """,
            coin,
        )
        if r is None:
            return None
        return WhaleSnapshotRow(
            observed_at=int(r["observed_at"]),
            coin=str(r["coin"]),
            price=Decimal(str(r["price"])),
            hl_open_interest=Decimal(str(r["hl_open_interest"])),
            pool_size=int(r["pool_size"]),
            long_count=int(r["long_count"]),
            long_notional=Decimal(str(r["long_notional"])),
            long_wavg_entry=r["long_wavg_entry"],
            long_median_entry=r["long_median_entry"],
            long_top1_share=r["long_top1_share"],
            long_upnl=r["long_upnl"],
            short_count=int(r["short_count"]),
            short_notional=Decimal(str(r["short_notional"])),
            short_wavg_entry=r["short_wavg_entry"],
            short_median_entry=r["short_median_entry"],
            short_top1_share=r["short_top1_share"],
            short_upnl=r["short_upnl"],
            entry_buckets_json=str(r["entry_buckets_json"]),
            liq_buckets_json=str(r["liq_buckets_json"]),
        )


class WhalePositionRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def insert(self, row: WhalePositionRow) -> int:
        res = await self.db.execute(
            """
            INSERT INTO whale_position (
                observed_at, address, coin, szi, entry_px, position_value,
                leverage, liquidation_px, unrealized_pnl
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            row.observed_at,
            row.address,
            row.coin,
            row.szi,
            row.entry_px,
            row.position_value,
            row.leverage,
            row.liquidation_px,
            row.unrealized_pnl,
        )
        return int(res.split()[-1]) if res and res.split()[-1].isdigit() else 0

    async def select_latest(self) -> list[WhalePositionLatest]:
        rows = await self.db.fetch(
            """
            SELECT DISTINCT ON (address, coin) address, coin, szi, entry_px
            FROM whale_position
            ORDER BY address, coin, observed_at DESC, id DESC
            """
        )
        return [
            WhalePositionLatest(
                address=str(r["address"]),
                coin=str(r["coin"]),
                szi=Decimal(str(r["szi"])),
                entry_px=r["entry_px"],
            )
            for r in rows
        ]


# ==================== Scheduled Tasks ====================


class WhalePoolTask:
    """Daily 04:30 SGT + cold-boot whale pool discovery & qualification task."""

    CRON_HOUR_SGT = 4
    CRON_MINUTE_SGT = 30

    def __init__(
        self,
        client: HyperliquidClient,
        address_repo: WhaleAddressRepository,
        config: WhaleConfig | None = None,
        *,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.client = client
        self.address_repo = address_repo
        self.config = config or WhaleConfig()
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._running = False
        self._stopped = False

    def open(self) -> None:
        self._stopped = False

    def close(self) -> None:
        self._stopped = True

    async def daily(self) -> None:
        if self.config.enabled:
            await self.refresh()

    async def bootstrap(self, *, cold_start: bool = True) -> None:
        if not cold_start or not self.config.enabled:
            return
        try:
            if await self.address_repo.count() > 0:
                return
        except Exception as exc:
            logger.warning("[WhalePool] bootstrap count check failed: %s", exc)
            return
        await self.refresh()

    async def refresh(self) -> None:
        if self._running:
            logger.warning("[WhalePool] previous refresh still running, skipping")
            return
        self._running = True
        try:
            await self._run()
        except Exception:
            logger.exception("[WhalePool] refresh aborted with exception")
        finally:
            self._running = False

    async def _run(self) -> None:
        rules = QualificationRules(
            min_account_value=self.config.min_account_value,
            max_positions=self.config.max_positions,
            min_position_value=self.config.min_position_value,
            coins=frozenset(self.config.coins),
            cap=self.config.cap,
        )

        known: dict[str, KnownWhaleAddress] = {}
        masters: dict[str, None] = {}
        known_subs: dict[str, None] = {}
        for k in await self.address_repo.select_known():
            known[k.address] = k
            if k.parent_address is None:
                if not WhaleQualifier.is_vault(k.role):
                    masters[k.address] = None
            else:
                known_subs[k.address] = None
                masters[k.parent_address] = None

        try:
            lb_addrs = await self.client.leaderboard(self.config.min_leaderboard_value)
            for addr in lb_addrs:
                k = known.get(addr)
                if k is None or not WhaleQualifier.is_vault(k.role):
                    masters[addr] = None
        except Exception as exc:
            logger.warning("[WhalePool] leaderboard failed, refreshing known addresses only: %s", exc)

        sem = asyncio.Semaphore(self.config.max_in_flight)
        accounts: dict[str, WhaleCandidate] = {}

        async def _expand(master: str) -> None:
            if self._stopped:
                return
            async with sem:
                if self._stopped:
                    return
                try:
                    subs = await self.client.sub_accounts(master, HyperliquidBucket.POOL)
                    for sub in subs:
                        accounts[sub.address] = WhaleCandidate(
                            address=sub.address,
                            parent_address=master,
                            role="subAccount",
                            state=sub.state,
                        )
                except Exception as exc:
                    logger.warning("[WhalePool] subAccounts failed %s: %s", master, exc)

        async def _fetch_state(address: str, parent: str | None) -> None:
            if self._stopped:
                return
            async with sem:
                if self._stopped:
                    return
                try:
                    state = await self.client.clearinghouse_state(address, HyperliquidBucket.POOL)
                    k = known.get(address)
                    role = "subAccount" if parent is not None else (k.role if k is not None else None)
                    accounts[address] = WhaleCandidate(
                        address=address,
                        parent_address=parent,
                        role=role,
                        state=state,
                    )
                except Exception as exc:
                    logger.warning("[WhalePool] clearinghouseState failed %s: %s", address, exc)

        phase1_tasks = []
        for m in masters:
            phase1_tasks.append(_expand(m))
            phase1_tasks.append(_fetch_state(m, None))
        if phase1_tasks:
            await asyncio.gather(*phase1_tasks)

        fallback_tasks = [
            _fetch_state(sub, known[sub].parent_address)
            for sub in known_subs
            if sub not in accounts
        ]
        if fallback_tasks:
            await asyncio.gather(*fallback_tasks)

        if self._stopped:
            logger.info("[WhalePool] stopped, skipping DB writes")
            return

        passed: list[WhaleVerdict] = []
        rejected: list[WhaleVerdict] = []
        for cand in accounts.values():
            verdict = WhaleQualifier.gate1(cand, rules)
            (passed if verdict.passed else rejected).append(verdict)

        roles: dict[str, str] = {}
        need_role = [v for v in passed if v.candidate.is_master and v.candidate.role is None]

        async def _fetch_role(addr: str) -> None:
            if self._stopped:
                return
            async with sem:
                if self._stopped:
                    return
                try:
                    role = await self.client.user_role(addr, HyperliquidBucket.POOL)
                    if role is not None:
                        roles[addr] = role
                except Exception as exc:
                    logger.warning("[WhalePool] userRole failed %s: %s", addr, exc)

        if need_role:
            await asyncio.gather(*(_fetch_role(v.candidate.address) for v in need_role))

        if self._stopped:
            logger.info("[WhalePool] stopped before DB writes")
            return

        with_role: list[WhaleVerdict] = []
        for v in passed:
            c = v.candidate
            if c.role is not None:
                with_role.append(v)
            elif c.address in roles:
                with_role.append(WhaleVerdict(c.with_role(roles[c.address]), v.tracked_max_position, None, False))

        ranked = WhaleQualifier.rank(with_role, rules)
        now = self._now_ms()
        for v in ranked:
            await self.address_repo.upsert(self._to_row(v, now))
        for v in rejected:
            if v.candidate.address in known:
                await self.address_repo.upsert(self._to_row(v, now))

    @staticmethod
    def _to_row(v: WhaleVerdict, now: int) -> WhaleAddressRow:
        c = v.candidate
        return WhaleAddressRow(
            address=c.address,
            parent_address=c.parent_address,
            role=c.role,
            in_pool=v.in_pool,
            account_value=c.state.account_value,
            position_count=len(c.state.positions),
            tracked_max_position=v.tracked_max_position,
            reject_reason=v.reject_reason,
            first_seen_at=now,
            qualified_at=now if v.passed else None,
        )


class WhalePositionTask:
    """10-minute SGT whale polling task: >=50% success gate, snapshot + `whale_position` diff incl. szi=0."""

    SLOT_MS = 600_000

    def __init__(
        self,
        client: HyperliquidClient,
        address_repo: WhaleAddressRepository,
        snapshot_repo: WhaleSnapshotRepository,
        position_repo: WhalePositionRepository,
        config: WhaleConfig | None = None,
        *,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self.client = client
        self.address_repo = address_repo
        self.snapshot_repo = snapshot_repo
        self.position_repo = position_repo
        self.config = config or WhaleConfig()
        self._now_ms: Callable[[], int] = now_ms or (lambda: int(time.time() * 1000))
        self._running = False
        self._stopped = False
        self._baseline: dict[tuple[str, str], tuple[Decimal, Decimal | None]] | None = None

    def open(self) -> None:
        self._stopped = False

    def close(self) -> None:
        self._stopped = True

    async def poll(self) -> None:
        if self.config.enabled:
            await self.run()

    async def run(self) -> None:
        if self._running:
            logger.warning("[WhalePosition] previous poll still running, skipping")
            return
        self._running = True
        try:
            await self._do_run()
        except Exception:
            logger.exception("[WhalePosition] poll aborted with exception")
        finally:
            self._running = False

    async def _do_run(self) -> None:
        observed_at = ((self._now_ms() + self.SLOT_MS // 2) // self.SLOT_MS) * self.SLOT_MS
        coins = set(self.config.coins)

        ctx_by_coin: dict[str, HyperliquidAssetCtx] = {}
        try:
            for item in await self.client.meta_and_asset_ctxs(HyperliquidBucket.POLL):
                if item.coin in coins:
                    ctx_by_coin[item.coin] = item
        except Exception as exc:
            logger.warning("[WhalePosition] metaAndAssetCtxs failed, aborting round: %s", exc)
            return

        addresses = await self.address_repo.select_pool_addresses()
        if not addresses:
            logger.info("[WhalePosition] empty pool, skipping round")
            return

        if self._baseline is None:
            self._baseline = await self._load_baseline()

        sem = asyncio.Semaphore(self.config.max_in_flight)
        states: dict[str, HyperliquidAccountState] = {}

        async def _poll_addr(addr: str) -> None:
            if self._stopped:
                return
            async with sem:
                if self._stopped:
                    return
                try:
                    states[addr] = await self.client.clearinghouse_state(addr, HyperliquidBucket.POLL)
                except Exception as exc:
                    logger.warning("[WhalePosition] clearinghouseState failed %s: %s", addr, exc)

        await asyncio.gather(*(_poll_addr(addr) for addr in addresses))

        if self._stopped:
            logger.info("[WhalePosition] stopped, skipping writes")
            return
        if len(states) * 2 < len(addresses):
            logger.warning(
                "[WhalePosition] success %d/%d < 50%%, skipping writes",
                len(states),
                len(addresses),
            )
            return

        by_coin: dict[str, list[HyperliquidPosition]] = {}
        for st in states.values():
            for p in st.positions:
                if p.coin in coins:
                    by_coin.setdefault(p.coin, []).append(p)

        for coin in self.config.coins:
            ctx = ctx_by_coin.get(coin)
            if ctx is None:
                logger.warning("[WhalePosition] missing asset ctx for %s", coin)
                continue
            snap = WhaleAggregator.aggregate(
                coin,
                ctx.mark_px,
                ctx.open_interest,
                by_coin.get(coin, ()),
                self.config.min_position_value,
            )
            await self.snapshot_repo.insert(self._snapshot_row(observed_at, len(states), snap))

        for addr, st in states.items():
            await self._diff(observed_at, addr, st, coins)

    async def _load_baseline(self) -> dict[tuple[str, str], tuple[Decimal, Decimal | None]]:
        out: dict[tuple[str, str], tuple[Decimal, Decimal | None]] = {}
        for latest in await self.position_repo.select_latest():
            if latest.szi != _ZERO:
                out[(latest.address, latest.coin)] = (latest.szi, latest.entry_px)
        return out

    async def _diff(
        self,
        observed_at: int,
        address: str,
        state: HyperliquidAccountState,
        coins: set[str],
    ) -> int:
        assert self._baseline is not None
        changes = 0
        open_coins: set[str] = set()
        for p in state.positions:
            if p.coin not in coins or p.szi == _ZERO:
                continue
            open_coins.add(p.coin)
            key = (address, p.coin)
            prev = self._baseline.get(key)
            if prev is not None and prev[0] == p.szi and prev[1] == p.entry_px:
                continue
            await self.position_repo.insert(
                WhalePositionRow(
                    observed_at=observed_at,
                    address=address,
                    coin=p.coin,
                    szi=p.szi,
                    entry_px=p.entry_px,
                    position_value=p.position_value,
                    leverage=p.leverage,
                    liquidation_px=p.liquidation_px,
                    unrealized_pnl=p.unrealized_pnl,
                )
            )
            self._baseline[key] = (p.szi, p.entry_px)
            changes += 1

        for coin in coins:
            key = (address, coin)
            if coin not in open_coins and key in self._baseline:
                await self.position_repo.insert(
                    WhalePositionRow(
                        observed_at=observed_at,
                        address=address,
                        coin=coin,
                        szi=_ZERO,
                    )
                )
                self._baseline.pop(key, None)
                changes += 1
        return changes

    @staticmethod
    def _snapshot_row(observed_at: int, pool_size: int, s: CoinSnapshot) -> WhaleSnapshotRow:
        long_s = s.long_side
        short_s = s.short_side
        return WhaleSnapshotRow(
            observed_at=observed_at,
            coin=s.coin,
            price=s.price,
            hl_open_interest=s.hl_open_interest,
            pool_size=pool_size,
            long_count=long_s.count,
            long_notional=long_s.notional if long_s.notional is not None else _ZERO,
            long_wavg_entry=long_s.wavg_entry,
            long_median_entry=long_s.median_entry,
            long_top1_share=long_s.top1_share,
            long_upnl=long_s.upnl,
            short_count=short_s.count,
            short_notional=short_s.notional if short_s.notional is not None else _ZERO,
            short_wavg_entry=short_s.wavg_entry,
            short_median_entry=short_s.median_entry,
            short_top1_share=short_s.top1_share,
            short_upnl=short_s.upnl,
            entry_buckets_json=s.entry_buckets_json,
            liq_buckets_json=s.liq_buckets_json,
        )


# ==================== Query Service & FastAPI Router ====================


class LiqBand(CamelModel):
    notional: Decimal
    peak_price: Decimal | None = None


class WhaleCoverage(CamelModel):
    long_side: Decimal | None = Field(default=None, alias="long")
    short_side: Decimal | None = Field(default=None, alias="short")


class WhaleCoinView(CamelModel):
    coin: str
    symbol: str
    price: Decimal
    long_side: WhaleSide = Field(alias="long")
    short_side: WhaleSide = Field(alias="short")
    liq_above: LiqBand | None = None
    liq_below: LiqBand | None = None
    hl_open_interest: Decimal
    coverage: WhaleCoverage


class WhaleSummary(CamelModel):
    observed_at: int | None = None
    pool_size: int | None = None
    coins: list[WhaleCoinView] = Field(default_factory=list)


class WhaleCoinDetail(WhaleCoinView):
    observed_at: int
    pool_size: int
    entry_buckets: dict[str, Any]
    liq_buckets: dict[str, Any]


class WhaleQueryService:
    """Reads latest whale snapshots, computing coverage and ±5% near-price liquidation bands."""

    BAND_PCT = Decimal("0.05")
    COVERAGE_SCALE = 4
    EMPTY_SIDE = WhaleSide(count=0)

    def __init__(
        self,
        snapshot_repo: WhaleSnapshotRepository,
        config: WhaleConfig | None = None,
    ) -> None:
        self.snapshot_repo = snapshot_repo
        self.config = config or WhaleConfig()

    async def summary(self) -> WhaleSummary:
        if not self.config.enabled:
            return WhaleSummary(observed_at=None, pool_size=None, coins=[])
        rows: list[WhaleSnapshotRow] = []
        for coin in self.config.coins:
            row = await self.snapshot_repo.select_latest(coin)
            if row is not None:
                rows.append(row)
        if not rows:
            return WhaleSummary(observed_at=None, pool_size=None, coins=[])
        latest = max(r.observed_at for r in rows)
        in_slot = [r for r in rows if r.observed_at == latest]
        coins = [self.build_view(r) for r in in_slot if self._has_position(r)]
        return WhaleSummary(observed_at=latest, pool_size=in_slot[0].pool_size, coins=coins)

    async def coin(self, coin: str) -> WhaleCoinDetail | None:
        if not self.config.enabled or coin not in self.config.coins:
            return None
        row = await self.snapshot_repo.select_latest(coin)
        if row is None or not self._has_position(row):
            return None
        view = self.build_view(row)
        return WhaleCoinDetail(
            coin=view.coin,
            symbol=view.symbol,
            price=view.price,
            long=view.long_side,
            short=view.short_side,
            liq_above=view.liq_above,
            liq_below=view.liq_below,
            hl_open_interest=view.hl_open_interest,
            coverage=view.coverage,
            observed_at=row.observed_at,
            pool_size=row.pool_size,
            entry_buckets=json.loads(row.entry_buckets_json),
            liq_buckets=json.loads(row.liq_buckets_json),
        )

    @staticmethod
    def _has_position(r: WhaleSnapshotRow) -> bool:
        return r.long_count > 0 or r.short_count > 0

    @classmethod
    def build_view(cls, r: WhaleSnapshotRow) -> WhaleCoinView:
        liq = json.loads(r.liq_buckets_json, parse_float=Decimal)
        return WhaleCoinView(
            coin=r.coin,
            symbol=f"{r.coin}USDT",
            price=r.price,
            long=cls._side(
                r.long_count,
                r.long_notional,
                r.long_wavg_entry,
                r.long_median_entry,
                r.long_top1_share,
                r.long_upnl,
            ),
            short=cls._side(
                r.short_count,
                r.short_notional,
                r.short_wavg_entry,
                r.short_median_entry,
                r.short_top1_share,
                r.short_upnl,
            ),
            liq_above=cls.band(liq, r.price, above=True),
            liq_below=cls.band(liq, r.price, above=False),
            hl_open_interest=r.hl_open_interest,
            coverage=WhaleCoverage(
                long=cls.coverage(r.long_notional, r.hl_open_interest),
                short=cls.coverage(r.short_notional, r.hl_open_interest),
            ),
        )

    @classmethod
    def _side(
        cls,
        count: int,
        notional: Decimal,
        wavg: Decimal | None,
        median: Decimal | None,
        top1: Decimal | None,
        upnl: Decimal | None,
    ) -> WhaleSide:
        if count == 0:
            return cls.EMPTY_SIDE
        return WhaleSide(
            count=count,
            notional=notional,
            wavg_entry=wavg,
            median_entry=median,
            top1_share=top1,
            upnl=upnl,
        )

    @classmethod
    def coverage(cls, notional: Decimal, open_interest: Decimal) -> Decimal | None:
        if open_interest == _ZERO:
            return None
        with localcontext(_HIGH_PREC):
            return (notional / open_interest).quantize(_Q4, rounding=ROUND_HALF_UP)

    @classmethod
    def band(cls, liq: dict[str, Any], price: Decimal, *, above: bool) -> LiqBand | None:
        """±5% near-price liquidation band: shorts above in (price, 1.05*price], longs below in (0.95*price, price]."""
        width = Decimal(str(liq["width"]))
        buckets = liq.get("buckets") or []
        lo = price if above else price * (_ONE - cls.BAND_PCT)
        hi = price * (_ONE + cls.BAND_PCT) if above else price
        col = 2 if above else 1
        total = _ZERO
        peak_notional = _ZERO
        peak_price: Decimal | None = None
        for b in buckets:
            lower = Decimal(str(b[0]))
            if lower > hi or lower + width <= lo:
                continue
            val = Decimal(str(b[col]))
            total += val
            if val > peak_notional:
                peak_notional = val
                peak_price = lower
        if total == _ZERO:
            return None
        return LiqBand(notional=total, peak_price=peak_price)


def create_whale_router(query_service: WhaleQueryService) -> APIRouter:
    """Create guest-readable FastAPI router for GET /api/ai/quant/whale/{summary,{coin}}."""
    router = APIRouter(prefix="/api/ai/quant/whale", tags=["quant-whale"])

    @router.get("/summary", response_model=Result[WhaleSummary])
    async def whale_summary() -> Result[WhaleSummary]:
        return Result.ok(await query_service.summary())

    @router.get("/{coin}", response_model=Result[WhaleCoinDetail | None])
    async def whale_coin(coin: str) -> Result[WhaleCoinDetail | None]:
        return Result.ok(await query_service.coin(coin))

    return router
