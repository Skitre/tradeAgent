"""Unit & async tests for wiib_quant.calendar and wiib_quant.whale (including FastAPI routes)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from wiib_quant.calendar import (
    EconCalendarCollector,
    EconCalendarEvent,
    TradingViewCalendarClient,
)
from wiib_quant.clients import (
    HyperliquidAccountState,
    HyperliquidAssetCtx,
    HyperliquidPosition,
    HyperliquidSubAccount,
)
from wiib_quant.whale import (
    KnownWhaleAddress,
    QualificationRules,
    WhaleAddressRow,
    WhaleAggregator,
    WhaleCandidate,
    WhaleConfig,
    WhalePoolTask,
    WhalePositionLatest,
    WhalePositionRow,
    WhalePositionTask,
    WhaleQualifier,
    WhaleQueryService,
    WhaleSnapshotRow,
    create_whale_router,
)


def _d(v: str | int | float) -> Decimal:
    return Decimal(str(v))


# ==================== Econ Calendar ====================


async def test_tradingview_client_headers_formatting_and_bad_rows() -> None:
    seen_headers: dict[str, str] = {}
    seen_url: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        seen_url.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "result": [
                    {
                        "id": "ev1",
                        "date": "2026-07-08T12:30:00.000Z",
                        "country": "US",
                        "currency": "USD",
                        "title": "CPI MoM",
                        "actual": 0.2,
                        "forecast": 0.30,
                        "previous": 0,
                        "scale": None,
                        "unit": "%",
                    },
                    {
                        "id": "ev2",
                        "date": "2026-07-08T14:00:00Z",
                        "country": "US",
                        "currency": "USD",
                        "title": "X" * 250,
                        "actual": 1.4430,
                        "forecast": 206,
                        "previous": None,
                        "scale": "M",
                        "unit": None,
                    },
                    {"id": "bad", "date": "not-a-date", "country": "US", "currency": "USD", "title": "Broken"},
                ]
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    tv = TradingViewCalendarClient(http_client=http_client)
    events = await tv.fetch_events(1_700_000_000_000, 1_700_864_000_000)

    assert seen_headers["origin"] == "https://www.tradingview.com"
    assert "minImportance=1" in seen_url[0]
    assert len(events) == 2
    assert events[0].actual == "0.2%"
    assert events[0].forecast == "0.3%"
    assert events[0].previous == "0%"
    assert len(events[1].title) == 200
    assert events[1].actual == "1.443M"
    assert events[1].forecast == "206M"
    assert events[1].previous is None
    await http_client.aclose()


def test_tradingview_parse_accepts_numeric_id_and_rejects_bool() -> None:
    payload = json.dumps(
        {
            "status": "ok",
            "result": [
                {
                    "id": 402825,
                    "title": "Retail Sales YoY",
                    "country": "CN",
                    "currency": "CNY",
                    "date": "2026-06-16T02:00:00.000Z",
                    "actual": -0.6,
                    "previous": 0.2,
                    "forecast": 0,
                    "unit": "%",
                    "scale": None,
                },
                {
                    "id": True,
                    "title": "Bad Bool Id",
                    "country": "US",
                    "currency": "USD",
                    "date": "2026-06-16T02:00:00.000Z",
                },
            ],
        }
    )
    events = TradingViewCalendarClient.parse(payload)
    assert len(events) == 1
    assert events[0].source_id == "402825"
    assert events[0].actual == "-0.6%"
    assert events[0].forecast == "0%"
    assert events[0].previous == "0.2%"


async def test_econ_calendar_collector_paced_sync_prune_and_backfill() -> None:
    class FakeCalendarRepo:
        db = None

        def __init__(self) -> None:
            self.rows: dict[str, EconCalendarEvent] = {}
            self.pruned_calls: list[tuple[int, int, list[str]]] = []

        async def upsert(self, event: EconCalendarEvent, *, conn: Any = None) -> int:
            self.rows[event.source_id] = event
            return 1

        async def delete_window_except(self, from_ms: int, to_ms: int, keep_ids: list[str], *, conn: Any = None) -> int:
            self.pruned_calls.append((from_ms, to_ms, list(keep_ids)))
            to_del = [
                sid
                for sid, ev in self.rows.items()
                if from_ms <= ev.event_time <= to_ms and sid not in keep_ids
            ]
            for sid in to_del:
                del self.rows[sid]
            return len(to_del)

        async def select_min_event_time(self) -> int | None:
            return min((e.event_time for e in self.rows.values()), default=None)

    class FakePacedGuard:
        def __init__(self) -> None:
            self.last: dict[str, int] = {}

        async def run_if_due(self, key: str, interval_ms: int, fn: Any, *, now_ms: int | None = None) -> tuple[bool, Any]:
            assert key == "agent:econ-calendar"
            now = now_ms or 0
            if key in self.last and now - self.last[key] < interval_ms:
                return False, None
            try:
                return True, await fn()
            finally:
                self.last[key] = now

    now_val = [int(datetime(2022, 6, 15, 0, 0, tzinfo=UTC).timestamp() * 1000)]
    payloads: list[str] = [
        json.dumps(
            {
                "result": [
                    {
                        "id": "live1",
                        "date": "2022-06-15T12:00:00Z",
                        "country": "US",
                        "currency": "USD",
                        "title": "FOMC",
                    }
                ]
            }
        )
    ]

    async def fake_fetch(_url: str) -> str:
        return payloads[0]

    repo = FakeCalendarRepo()
    # Pre-seed a ghost row inside [now-3d, now+7d]
    repo.rows["ghost"] = EconCalendarEvent(
        source_id="ghost",
        event_time=now_val[0] + 3_600_000,
        country="US",
        currency="USD",
        title="Cancelled Event",
    )
    guard = FakePacedGuard()
    client = TradingViewCalendarClient(fetch_raw_fn=fake_fetch)
    collector = EconCalendarCollector(
        repo,  # type: ignore[arg-type]
        client,
        paced_guard=guard,  # type: ignore[arg-type]
        now_ms=lambda: now_val[0],
    )

    assert await collector.collect() is True
    assert "live1" in repo.rows and "ghost" not in repo.rows
    # Second call within 4h skipped by PacedJobGuard
    assert await collector.collect() is False

    # Empty response does NOT delete existing rows
    now_val[0] += 5 * 3_600_000
    payloads[0] = json.dumps({"result": []})
    assert await collector.collect() is True
    assert "live1" in repo.rows

    # Backfill from 2022-06-15 back to 2022-01-01 = 2 chunks of 90d
    chunk_calls = 0

    async def backfill_fetch(url: str) -> str:
        nonlocal chunk_calls
        chunk_calls += 1
        return json.dumps(
            {
                "result": [
                    {
                        "id": f"bf-{chunk_calls}",
                        "date": "2022-01-02T00:00:00Z",
                        "country": "US",
                        "currency": "USD",
                        "title": "ISM",
                    }
                ]
            }
        )

    collector.client = TradingViewCalendarClient(fetch_raw_fn=backfill_fetch)
    chunks, rows = await collector.backfill()
    assert chunks == 2 and rows == 2
    # Second backfill skips because earliest < 2022-01-01 + 7d
    assert await collector.backfill() == (0, 0)


# ==================== WhaleQualifier & WhaleAggregator ====================


def _pos(
    coin: str,
    szi: str,
    entry: str,
    val: str,
    liq: str | None = None,
    upnl: str = "0",
) -> HyperliquidPosition:
    return HyperliquidPosition(
        coin=coin,
        szi=_d(szi),
        entry_px=_d(entry),
        position_value=_d(val),
        leverage=10,
        liquidation_px=_d(liq) if liq is not None else None,
        unrealized_pnl=_d(upnl),
    )


def test_whale_qualifier_gates_vault_rejection_and_ranking_cap() -> None:
    rules = QualificationRules(
        min_account_value=_d("1000000"),
        max_positions=10,
        min_position_value=_d("100000"),
        coins=frozenset(("BTC", "ETH")),
        cap=2,
    )

    # Too many positions (>10) -> rejected even with huge equity
    mm = WhaleCandidate(
        "0xmm",
        None,
        "user",
        HyperliquidAccountState(_d("5000000"), [_pos("BTC", "1", "90000", "200000") for _ in range(11)]),
    )
    assert WhaleQualifier.gate1(mm, rules).reject_reason == WhaleQualifier.TOO_MANY_POSITIONS

    # Small account AND small tracked position -> SMALL
    small = WhaleCandidate(
        "0xsmall",
        None,
        "user",
        HyperliquidAccountState(_d("500000"), [_pos("BTC", "0.5", "90000", "45000")]),
    )
    assert WhaleQualifier.gate1(small, rules).reject_reason == WhaleQualifier.SMALL

    # Small account ($200k) with >=$100k tracked position -> passes Gate 1 & ranks ahead of flat whale!
    high_lev = WhaleCandidate(
        "0xlev",
        None,
        "user",
        HyperliquidAccountState(_d("200000"), [_pos("ETH", "100", "3000", "300000")]),
    )
    flat_whale_big = WhaleCandidate("0xbig", None, "user", HyperliquidAccountState(_d("5000000"), []))
    flat_whale_mid = WhaleCandidate("0xmid", None, "user", HyperliquidAccountState(_d("2000000"), []))
    vault_acc = WhaleCandidate("0xvault", None, "vault", HyperliquidAccountState(_d("9000000"), []))

    passed = [WhaleQualifier.gate1(c, rules) for c in (high_lev, flat_whale_big, flat_whale_mid, vault_acc)]
    assert all(v.passed for v in passed)

    ranked = WhaleQualifier.rank(passed, rules)
    by_addr = {v.candidate.address: v for v in ranked}
    assert by_addr["0xvault"].reject_reason == WhaleQualifier.VAULT and not by_addr["0xvault"].in_pool
    # Top 2 (cap=2): 0xlev (tracked-large first!), then 0xbig ($5M); 0xmid is OVER_CAP
    assert by_addr["0xlev"].in_pool is True and by_addr["0xlev"].reject_reason is None
    assert by_addr["0xbig"].in_pool is True and by_addr["0xbig"].reject_reason is None
    assert by_addr["0xmid"].in_pool is False and by_addr["0xmid"].reject_reason == WhaleQualifier.OVER_CAP


def test_whale_aggregator_buckets_and_near_price_liq_bands() -> None:
    positions = [
        # Long 1: $200k, entry 99000, liq 96000 (within -5% of 100k = [95000, 100000])
        _pos("BTC", "2", "99000", "200000", liq="96000", upnl="2000"),
        # Long 2: $300k, entry 101000, liq None (excluded from liq buckets, included in side!)
        _pos("BTC", "3", "101000", "300000", liq=None, upnl="-3000"),
        # Ignored small long: $50k < $100k
        _pos("BTC", "0.5", "100000", "50000", liq="97000", upnl="500"),
        # Short 1: $400k, entry 100500, liq 103000 (within +5% of 100k = (100000, 105000])
        _pos("BTC", "-4", "100500", "400000", liq="103000", upnl="1000"),
        # Short 2: $150k, entry 100600, liq 110000 (outside +5% band!)
        _pos("BTC", "-1.5", "100600", "150000", liq="110000", upnl="500"),
    ]
    snap = WhaleAggregator.aggregate("BTC", _d("100000"), _d("50"), positions, _d("100000"))

    assert snap.hl_open_interest == _d("5000000.00")
    assert snap.long_side.count == 2
    assert snap.long_side.notional == _d("500000")
    # wavg_entry = (2*99000 + 3*101000) / 5 = 100200.00000000
    assert snap.long_side.wavg_entry == _d("100200.00000000")
    # median of [99000, 101000] = 100000.00000000
    assert snap.long_side.median_entry == _d("100000.00000000")
    assert snap.long_side.top1_share == _d("0.6000")
    assert snap.long_side.upnl == _d("-1000")

    entry_obj = json.loads(snap.entry_buckets_json)
    assert entry_obj["width"] == 250  # 100000 * 0.0025
    liq_obj = json.loads(snap.liq_buckets_json)
    assert liq_obj["width"] == 500  # 100000 * 0.005

    # ±5% liquidation bands
    above = WhaleQueryService.band(liq_obj, _d("100000"), above=True)
    below = WhaleQueryService.band(liq_obj, _d("100000"), above=False)
    assert above is not None and above.notional == _d("400000") and above.peak_price == _d("103000")
    assert below is not None and below.notional == _d("200000") and below.peak_price == _d("96000")


# ==================== WhalePoolTask, WhalePositionTask & FastAPI Routes ====================


async def test_whale_pool_and_position_tasks_and_fastapi_routes() -> None:
    # Fake repos
    class FakeAddrRepo:
        def __init__(self) -> None:
            self.rows: dict[str, WhaleAddressRow] = {}

        async def select_known(self) -> list[KnownWhaleAddress]:
            return [
                KnownWhaleAddress(r.address, r.parent_address, r.role)
                for r in self.rows.values()
            ]

        async def count(self) -> int:
            return len(self.rows)

        async def select_pool_addresses(self) -> list[str]:
            return [r.address for r in self.rows.values() if r.in_pool]

        async def upsert(self, row: WhaleAddressRow) -> int:
            self.rows[row.address] = row
            return 1

    class FakeSnapRepo:
        def __init__(self) -> None:
            self.latest: dict[str, WhaleSnapshotRow] = {}

        async def insert(self, row: WhaleSnapshotRow) -> int:
            self.latest[row.coin] = row
            return 1

        async def select_latest(self, coin: str) -> WhaleSnapshotRow | None:
            return self.latest.get(coin)

    class FakePosRepo:
        def __init__(self) -> None:
            self.history: list[WhalePositionRow] = []

        async def insert(self, row: WhalePositionRow) -> int:
            self.history.append(row)
            return 1

        async def select_latest(self) -> list[WhalePositionLatest]:
            return []

    class FakeHL:
        def __init__(self) -> None:
            self.round_no = 0
            self.fail_all_poll = False

        async def leaderboard(self, _min: Decimal) -> list[str]:
            return ["0xm1", "0xsmall"]

        async def sub_accounts(self, master: str, _bucket: Any) -> list[HyperliquidSubAccount]:
            if master == "0xm1":
                return [
                    HyperliquidSubAccount(
                        "0xsub1",
                        HyperliquidAccountState(_d("1200000"), [_pos("BTC", "2", "100000", "200000", liq="96000", upnl="1000")]),
                    )
                ]
            return []

        async def clearinghouse_state(self, addr: str, _bucket: Any) -> HyperliquidAccountState:
            if self.fail_all_poll:
                raise RuntimeError("hl down")
            if addr == "0xsmall":
                return HyperliquidAccountState(_d("100"), [])
            if addr == "0xm1":
                if self.round_no <= 1:
                    return HyperliquidAccountState(_d("2000000"), [_pos("BTC", "-3", "101000", "300000", liq="104000", upnl="500")])
                # Round 2: 0xm1 closed BTC position!
                return HyperliquidAccountState(_d("2000500"), [])
            return HyperliquidAccountState(_d("1200000"), [_pos("BTC", "2", "100000", "200000", liq="96000", upnl="1000")])

        async def user_role(self, _addr: str, _bucket: Any) -> str:
            return "user"

        async def meta_and_asset_ctxs(self, _bucket: Any) -> list[HyperliquidAssetCtx]:
            return [HyperliquidAssetCtx("BTC", _d("100000"), _d("100"))]

    cfg = WhaleConfig(coins=("BTC", "ETH"))
    hl = FakeHL()
    addr_repo = FakeAddrRepo()
    snap_repo = FakeSnapRepo()
    pos_repo = FakePosRepo()

    # 1. Pool discovery: 0xm1 + 0xsub1 enter pool; new small account 0xsmall NOT persisted
    pool_task = WhalePoolTask(hl, addr_repo, cfg, now_ms=lambda: 1_700_000_000_000)  # type: ignore[arg-type]
    await pool_task.bootstrap(cold_start=True)
    assert set(addr_repo.rows.keys()) == {"0xm1", "0xsub1"}
    assert addr_repo.rows["0xm1"].in_pool and addr_repo.rows["0xsub1"].in_pool

    # 2. Position polling: Round 1 writes BTC snapshot + 2 opened position rows
    hl.round_no = 1
    pos_task = WhalePositionTask(
        hl, addr_repo, snap_repo, pos_repo, cfg, now_ms=lambda: 1_700_000_399_000  # type: ignore[arg-type]
    )
    await pos_task.run()
    assert "BTC" in snap_repo.latest
    assert snap_repo.latest["BTC"].observed_at == 1_700_000_400_000  # rounded to nearest 10m slot
    assert len(pos_repo.history) == 2

    # Round 2: 0xm1 closes BTC -> emits szi=0 row; 0xsub1 unchanged -> no duplicate row
    hl.round_no = 2
    await pos_task.run()
    assert len(pos_repo.history) == 3
    assert pos_repo.history[-1].address == "0xm1" and pos_repo.history[-1].szi == _d("0")

    # Round 3: <50% success gate aborts without writing
    hl.fail_all_poll = True
    prev_len = len(pos_repo.history)
    await pos_task.run()
    assert len(pos_repo.history) == prev_len

    # 3. FastAPI routes: GET /api/ai/quant/whale/summary & /api/ai/quant/whale/{coin}
    hl.fail_all_poll = False
    hl.round_no = 1
    await pos_task.run()

    query_svc = WhaleQueryService(snap_repo, cfg)  # type: ignore[arg-type]
    app = FastAPI()
    app.include_router(create_whale_router(query_svc))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp_sum = await client.get("/api/ai/quant/whale/summary")
        assert resp_sum.status_code == 200
        body_sum = resp_sum.json()
        assert body_sum["code"] == 0
        assert body_sum["data"]["poolSize"] == 2
        assert len(body_sum["data"]["coins"]) == 1
        btc = body_sum["data"]["coins"][0]
        assert btc["coin"] == "BTC" and btc["symbol"] == "BTCUSDT"
        assert btc["long"]["count"] == 1 and btc["short"]["count"] == 1
        assert btc["liqAbove"]["peakPrice"] == 104000
        assert btc["liqBelow"]["peakPrice"] == 96000
        assert btc["coverage"]["long"] == pytest.approx(0.02)
        assert btc["coverage"]["short"] == pytest.approx(0.03)

        resp_btc = await client.get("/api/ai/quant/whale/BTC")
        assert resp_btc.status_code == 200
        detail = resp_btc.json()["data"]
        assert detail["coin"] == "BTC"
        assert isinstance(detail["entryBuckets"], dict) and "buckets" in detail["entryBuckets"]
        assert isinstance(detail["liqBuckets"], dict) and "width" in detail["liqBuckets"]

        # Unconfigured coin -> data: null
        resp_doge = await client.get("/api/ai/quant/whale/DOGE")
        assert resp_doge.status_code == 200
        assert resp_doge.json() == {"code": 0, "msg": None, "data": None}
