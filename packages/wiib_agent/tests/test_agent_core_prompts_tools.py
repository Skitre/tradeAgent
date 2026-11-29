"""Tests for all 20 bilingual prompt YAMLs, all 41 localized tools, TradeGuard, and SeenAccount."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from decimal import Decimal
from typing import Any

from wiib_agent.llm.prompts import PromptCatalog
from wiib_agent.llm.types import ToolContext
from wiib_agent.tools import (
    ALL_TOOL_NAMES,
    SERIAL_TOOLS,
    AccountGate,
    ArmedWatchRecord,
    DataTools,
    DeviceTools,
    DraftResult,
    EntryRung,
    OpenReq,
    PosSnap,
    TargetRung,
    ToolRegistry,
    TradeGuard,
    TraderSpec,
    TradeTools,
    WakeCtx,
    WatchAction,
    WatchSpec,
    WorkbenchTools,
    normalize_approval_symbol,
    split_draft_notes,
)
from wiib_common.enums import AgentLang
from wiib_common.schemas import (
    FuturesBracketDTO,
    FuturesCloseRequest,
    FuturesOpenRequest,
    FuturesOrderResponse,
    FuturesPositionDTO,
    SlTpItem,
)

# ==================== Fake Services for Tools ====================


class _FakeSim:
    def __init__(self) -> None:
        self.equity = Decimal("10000")
        self.positions: list[FuturesPositionDTO] = []
        self.pending: list[FuturesOrderResponse] = []
        self.brackets: dict[str, list[FuturesBracketDTO]] = {
            "BTCUSDT": [
                FuturesBracketDTO(
                    tier=1,
                    notional_floor=Decimal("0"),
                    notional_cap=Decimal("500000"),
                    max_leverage=125,
                    mmr=Decimal("0.004"),
                    maint_amount=Decimal("0"),
                )
            ]
        }
        self._order_seq = 100
        self._pos_seq = 1

    async def get_balance_detail(self, _uid: int) -> dict[str, Any]:
        return {"equity": self.equity, "available": self.equity, "balance": self.equity}

    async def get_equity(self, _uid: int) -> Decimal:
        return self.equity

    async def get_all_positions(self, _uid: int) -> list[FuturesPositionDTO]:
        return list(self.positions)

    async def get_pending_orders(self, _uid: int, symbol: str | None = None) -> list[FuturesOrderResponse]:
        return [o for o in self.pending if symbol is None or o.symbol == symbol]

    async def get_brackets(self, symbols):
        return {s: self.brackets.get(s, []) for s in symbols}

    async def open_position(self, uid: int, req: FuturesOpenRequest) -> FuturesOrderResponse:
        self._order_seq += 1
        self._pos_seq += 1
        pos = FuturesPositionDTO(
            id=self._pos_seq,
            user_id=uid,
            symbol=req.symbol,
            side=req.side,
            margin_mode="CROSS",
            leverage=req.leverage,
            quantity=req.quantity,
            entry_price=req.limit_price or Decimal("100000"),
            margin=(req.quantity * (req.limit_price or Decimal("100000")) / Decimal(req.leverage)),
            stop_losses=req.stop_losses,
            take_profits=req.take_profits,
            status="OPEN",
        )
        self.positions.append(pos)
        return FuturesOrderResponse(
            order_id=self._order_seq,
            user_id=uid,
            position_id=pos.id,
            symbol=req.symbol,
            order_side=f"OPEN_{req.side}",
            order_type=req.order_type,
            quantity=req.quantity,
            leverage=req.leverage,
            filled_price=pos.entry_price,
            status="FILLED",
        )

    async def close_position(self, uid: int, req: FuturesCloseRequest) -> FuturesOrderResponse:
        self._order_seq += 1
        pos = next(p for p in self.positions if p.id == req.position_id)
        self.positions = [p for p in self.positions if p.id != req.position_id]
        return FuturesOrderResponse(
            order_id=self._order_seq,
            user_id=uid,
            position_id=pos.id,
            symbol=pos.symbol,
            order_side=f"CLOSE_{pos.side}",
            order_type="MARKET",
            quantity=req.quantity,
            leverage=pos.leverage,
            filled_price=Decimal("101000"),
            status="FILLED",
        )

    async def set_stop_loss(self, _uid: int, req) -> None:
        pos = next(p for p in self.positions if p.id == req.position_id)
        pos.stop_losses = list(req.stop_losses)

    async def set_take_profit(self, _uid: int, req) -> None:
        pos = next(p for p in self.positions if p.id == req.position_id)
        pos.take_profits = list(req.take_profits)

    async def set_order_protection(self, _uid: int, _oid: int, _req) -> None:
        return None

    async def cancel_order(self, uid: int, order_id: int) -> FuturesOrderResponse:
        order = next(o for o in self.pending if o.order_id == order_id)
        self.pending = [o for o in self.pending if o.order_id != order_id]
        return order


class _FakePlanStore:
    def __init__(self) -> None:
        self.saved: list[dict[str, Any]] = []
        self.revisions: list[dict[str, Any]] = []

    async def get_live_order_group(self, *_args) -> str | None:
        return None

    async def has_live_plan(self, *_args) -> bool:
        return False

    async def save_plan(self, **kwargs) -> None:
        self.saved.append(kwargs)

    async def revise_plan(self, **kwargs) -> None:
        self.revisions.append(kwargs)

    async def cancel_entries(self, **kwargs) -> None:
        return None


class _FakeWatchStore:
    def __init__(self) -> None:
        self.items: list[ArmedWatchRecord] = []

    async def armed(self, _tid: int, _round_no: int) -> list[ArmedWatchRecord]:
        return list(self.items)

    async def replace(self, *, for_symbol: str, symbol: str, specs, action_jsons, **_kw) -> None:
        self.items = [w for w in self.items if not (w.for_symbol == for_symbol and w.symbol == symbol)]
        for s, aj in zip(specs, action_jsons, strict=True):
            self.items.append(
                ArmedWatchRecord(
                    symbol=symbol,
                    for_symbol=for_symbol,
                    kind=s.kind,
                    level=s.level,
                    period=s.period,
                    note=s.note,
                    action_json=aj,
                )
            )


# ==================== 1. Bilingual Prompt Catalog & 41 Tools ====================


class TestPromptsAndToolRegistry:
    def test_all_20_prompt_yamls_load_in_zh_and_en(self) -> None:
        catalog = PromptCatalog()
        zh_keys = catalog.keys(AgentLang.ZH)
        en_keys = catalog.keys(AgentLang.EN)
        assert len(zh_keys) > 100
        assert len(en_keys) > 100

        # Spot-check keys from all 10 prompt domains in both zh and en
        sample_keys = [
            "behavior.system",
            "chat.form.wake",
            "coach.hint.system",
            "debrief.system",
            "llm.error.unauthorized",
            "news.translate",
            "promptgen.askShown",
            "reviewer.system",
            "tool.open_position",
            "trader.guard.leverageRange",
        ]
        for key in sample_keys:
            assert catalog.find(AgentLang.ZH, key) is not None, f"Missing zh key {key}"
            assert catalog.find(AgentLang.EN, key) is not None, f"Missing en key {key}"

        rendered = catalog.get(AgentLang.EN, "trader.guard.leverageRange", {"min": 3, "max": 20, "given": 2})
        assert "3" in rendered and "20" in rendered

        # PromptCatalog.find supports optional template vars and returns None cleanly on missing keys
        found_rendered = catalog.find(AgentLang.EN, "trader.guard.leverageRange", {"min": 3, "max": 20, "given": 2})
        assert found_rendered == rendered
        assert catalog.find(AgentLang.EN, "trader.system", {"interval": "1h"}) is None

    def test_all_41_tools_registered_and_localized(self) -> None:
        assert len(ALL_TOOL_NAMES) == 41
        assert len(SERIAL_TOOLS) == 9

        sim = _FakeSim()
        ctx = WakeCtx(1, 1, "1h", int(time.time() * 1000), int(time.time() * 1000) + 60_000, TraderSpec())
        trade_tools = TradeTools(
            sim=sim,
            sim_user_id=10,
            symbol_whitelist={"BTCUSDT"},
            mark_price=lambda _s: _async_val(Decimal("100000")),
            plan_store=_FakePlanStore(),
            watch_store=_FakeWatchStore(),
            ctx=ctx,
            gate=AccountGate(),
        )
        data_tools = DataTools()
        workbench_tools = WorkbenchTools(user_id=1)
        device_tools = DeviceTools()
        registry = ToolRegistry()

        for lang in (AgentLang.ZH, AgentLang.EN):
            all_tools = registry.all_localized(
                lang,
                trade_tools=trade_tools,
                data_tools=data_tools,
                workbench_tools=workbench_tools,
                device_tools=device_tools,
            )
            names = [t.name for t in all_tools]
            assert len(all_tools) == 41
            assert set(names) == ALL_TOOL_NAMES
            assert names == sorted(names)  # deterministic alphabetical sort
            for tool in all_tools:
                assert tool.description.strip(), f"Empty localized description for {tool.name}"
                assert tool.serial == (tool.name in SERIAL_TOOLS)


async def _async_val(val: Any) -> Any:
    return val


# ==================== 2. TradeGuard & SeenAccount Optimistic Concurrency ====================


class TestTradeGuardAndSeenAccount:
    def test_trade_guard_enforces_spec_and_watch_rules(self) -> None:
        spec = TraderSpec(
            leverage_min=5,
            leverage_max=20,
            margin_pct_max=Decimal("20"),
            allow_multi_position=False,
            allow_hedge=False,
        )
        catalog = PromptCatalog()
        base_req = OpenReq(
            symbol="BTCUSDT",
            side="LONG",
            entries=[EntryRung(quantity=Decimal("0.1"), limit_price=None)],
            leverage=10,
            stop_loss_price=Decimal("98000"),
            take_profits=[TargetRung(price=Decimal("105000"), percent=Decimal("100"))],
            play_type="BREAKOUT",
            signals_used="EMA breakout",
            invalidation_condition="1h close below 98500",
        )
        # Valid open passes
        assert TradeGuard.validate_open(
            base_req, Decimal("10000"), Decimal("100000"), {"BTCUSDT"}, spec, [], catalog, AgentLang.EN
        ) is None

        # Leverage below min (3 < 5) rejected, never clamped
        low_lev = replace(base_req, leverage=3)
        assert TradeGuard.validate_open(
            low_lev, Decimal("10000"), Decimal("100000"), {"BTCUSDT"}, spec, [], catalog, AgentLang.EN
        ) is not None

        # Leverage above max (25 > 20) rejected
        high_lev = replace(base_req, leverage=25)
        assert TradeGuard.validate_open(
            high_lev, Decimal("10000"), Decimal("100000"), {"BTCUSDT"}, spec, [], catalog, AgentLang.EN
        ) is not None

        # Margin over max: qty=0.3 @ 100k / 10x = 3000 = 30% > 20%
        over_margin = replace(base_req, entries=[EntryRung(Decimal("0.3"), None)])
        assert TradeGuard.validate_open(
            over_margin, Decimal("10000"), Decimal("100000"), {"BTCUSDT"}, spec, [], catalog, AgentLang.EN
        ) is not None

        # Single-position mode rejects second symbol even when first is a pending order
        pending_eth = [PosSnap("ETHUSDT", "LONG", 10, filled=False, pending_margin=Decimal("500"))]
        assert TradeGuard.validate_open(
            base_req, Decimal("10000"), Decimal("100000"), {"BTCUSDT", "ETHUSDT"}, spec, pending_eth, catalog, AgentLang.EN
        ) is not None

        # Stop-loss required and must be on safe side
        bad_sl = replace(base_req, stop_loss_price=Decimal("101000"))
        assert TradeGuard.validate_open(
            bad_sl, Decimal("10000"), Decimal("100000"), {"BTCUSDT"}, spec, [], catalog, AgentLang.EN
        ) is not None

        # Watch validation: max 1 up / 1 down / 1 AT_TIME, TOUCH already met rejected
        now_ms = int(time.time() * 1000)
        assert (
            TradeGuard.validate_watch(
                [
                    WatchSpec(kind="TOUCH_ABOVE", level=Decimal("105000"), note="breakout"),
                    WatchSpec(kind="TOUCH_BELOW", level=Decimal("95000"), note="support"),
                ],
                Decimal("100000"),
                now_ms,
                catalog,
                AgentLang.EN,
            )
            is None
        )
        assert (
            TradeGuard.validate_watch(
                [WatchSpec(kind="TOUCH_ABOVE", level=Decimal("99000"), note="already above")],
                Decimal("100000"),
                now_ms,
                catalog,
                AgentLang.EN,
            )
            is not None
        )
        assert (
            TradeGuard.validate_watch(
                [
                    WatchSpec(kind="TOUCH_ABOVE", level=Decimal("105000"), note="a"),
                    WatchSpec(kind="CLOSE_ABOVE", level=Decimal("106000"), period="1h", note="b"),
                ],
                Decimal("100000"),
                now_ms,
                catalog,
                AgentLang.EN,
            )
            is not None
        )
        assert (
            TradeGuard.validate_watch(
                [WatchSpec(kind="TOUCH_BELOW", level=Decimal("95000"), note="bad action", action=WatchAction("CLOSE", position_id=1, close_percent=Decimal("150")))],
                Decimal("100000"),
                now_ms,
                catalog,
                AgentLang.EN,
            )
            is not None
        )

    async def test_seen_account_optimistic_concurrency_rejection_and_retry(self) -> None:
        sim = _FakeSim()
        plan_store = _FakePlanStore()
        watch_store = _FakeWatchStore()
        gate = AccountGate()
        ctx = WakeCtx(1, 1, "1h", int(time.time() * 1000), int(time.time() * 1000) + 60_000, TraderSpec(), AgentLang.EN)

        tools = TradeTools(
            sim=sim,
            sim_user_id=10,
            symbol_whitelist={"BTCUSDT"},
            mark_price=lambda _s: _async_val(Decimal("100000")),
            plan_store=plan_store,
            watch_store=watch_store,
            ctx=ctx,
            gate=gate,
        )
        # Round sees empty account at start
        await tools.get_account()

        # Meanwhile, a concurrent single-symbol round opens a BTCUSDT position & records on gate
        sim.positions.append(
            FuturesPositionDTO(
                id=99,
                user_id=10,
                symbol="BTCUSDT",
                side="LONG",
                leverage=10,
                quantity=Decimal("0.05"),
                entry_price=Decimal("100000"),
                margin=Decimal("500"),
                stop_losses=[SlTpItem(price=Decimal("98000"), quantity=Decimal("0.05"))],
                status="OPEN",
            )
        )
        gate.record(object(), "BTCUSDT", "single-symbol round opened BTCUSDT")

        # Now original round tries to open BTCUSDT without seeing the mutation -> REJECTED!
        open_args = {
            "symbol": "BTCUSDT",
            "side": "LONG",
            "entries": [{"quantity": 0.05}],
            "leverage": 10,
            "stopLossPrice": 98000,
            "playType": "BREAKOUT",
            "signalsUsed": "momentum",
            "invalidationCondition": "close below 98000",
        }
        first_reply = await tools.open_position(open_args)
        assert first_reply.startswith("REJECTED: ")
        assert "single-symbol round" in first_reply

        # Because the rejection updated SeenAccount for BTCUSDT, retrying now succeeds!
        second_reply = await tools.open_position(open_args)
        assert not second_reply.startswith("REJECTED:")
        assert json.loads(second_reply)["status"] == "ok"

    async def test_account_snapshot_preserves_zero_equity(self) -> None:
        class _ZeroEquitySim(_FakeSim):
            async def get_balance_detail(self, _uid: int) -> dict[str, Any]:
                return {"equity": "0", "available": "0", "balance": "1000"}

        ctx = WakeCtx(1, 1, "1h", int(time.time() * 1000), int(time.time() * 1000) + 60_000, TraderSpec(), AgentLang.EN)
        tools = TradeTools(
            sim=_ZeroEquitySim(),
            sim_user_id=10,
            symbol_whitelist={"BTCUSDT"},
            mark_price=lambda _s: _async_val(Decimal("100000")),
            plan_store=_FakePlanStore(),
            watch_store=_FakeWatchStore(),
            ctx=ctx,
            gate=AccountGate(),
        )
        snap = json.loads(await tools.account_snapshot())
        assert snap["equity"] == 0.0
        assert snap["available"] == 0.0
        assert snap["walletBalance"] == 1000.0


# ==================== 3. Workbench & Device Tool Guardrails ====================


class TestWorkbenchAndDeviceTools:
    async def test_workbench_form_only_and_behavior_trim(self) -> None:
        published_forms: list[tuple[str, str, dict[str, Any]]] = []
        published_reports: list[dict[str, Any]] = []

        class _FakeSse:
            async def publish_behavior_report(self, _sid, report):
                published_reports.append(report)
                return True

            async def publish_form(self, sid, form_type, prefill):
                published_forms.append((sid, form_type, prefill))
                return True

        class _FakeBehavior:
            async def run_behavior_analysis(self, **_kw):
                return True, {"overview": {"equity": 12000, "trend": [1, 2, 3]}, "score": 85}, None

        wb = WorkbenchTools(user_id=7, lang=AgentLang.EN, behavior=_FakeBehavior(), sse_publisher=_FakeSse())
        ctx = ToolContext(session_id="wb-7-abc")

        beh_res = json.loads(await wb.analyze_my_behavior({}, ctx))
        assert beh_res["status"] == "OK"
        assert beh_res["cardShown"] is True
        assert "trend" not in beh_res["report"]["overview"]
        assert published_reports[0]["overview"]["trend"] == [1, 2, 3]

        wake_res = json.loads(await wb.wake_trader({"trader": "Alpha"}, ctx))
        rev_res = json.loads(await wb.review_trader_now({}, ctx))
        note_res = json.loads(await wb.leave_note_to_trader({"note": "CPI tonight", "rounds": 3, "trader": "Alpha"}, ctx))
        assert wake_res["ok"] and rev_res["ok"] and note_res["ok"]
        assert [f[1] for f in published_forms] == ["wake", "review", "note"]
        assert published_forms[2][2] == {"note": "CPI tonight", "rounds": 3, "trader": "Alpha"}

        # normalize_approval_symbol parity with ApprovalGate (blank -> BTCUSDT, strips USDT/USDC)
        assert normalize_approval_symbol(None) == "BTCUSDT"
        assert normalize_approval_symbol("") == "BTCUSDT"
        assert normalize_approval_symbol("   ") == "BTCUSDT"
        assert normalize_approval_symbol("USDT") == "BTCUSDT"
        assert normalize_approval_symbol("USDC") == "BTCUSDT"
        assert normalize_approval_symbol("btc") == "BTCUSDT"
        assert normalize_approval_symbol("BTCUSDT") == "BTCUSDT"
        assert normalize_approval_symbol("BTCUSDC") == "BTCUSDT"
        assert normalize_approval_symbol("ethusdc") == "ETHUSDT"

        # Sync WorkbenchRunRegistry-shaped publisher (publish_behavior_report + publish_form_request)
        sync_events: list[tuple[str, Any]] = []

        class _SyncRunRegistry:
            def publish_behavior_report(self, sid: str, report: dict[str, Any]) -> bool:
                sync_events.append(("behavior", (sid, report)))
                return True

            def publish_form_request(self, sid: str, form: str, prefill: dict[str, Any]) -> bool:
                sync_events.append(("form", (sid, form, prefill)))
                return True

        wb_sync = WorkbenchTools(user_id=7, lang=AgentLang.EN, behavior=_FakeBehavior(), sse_publisher=_SyncRunRegistry())
        assert json.loads(await wb_sync.analyze_my_behavior({}, ctx))["cardShown"] is True
        assert json.loads(await wb_sync.wake_trader({"trader": "Beta"}, ctx))["ok"] is True
        assert [e[0] for e in sync_events] == ["behavior", "form"]
        assert sync_events[1][1] == ("wb-7-abc", "wake", {"trader": "Beta"})

    async def test_device_tools_ask_user_and_write_draft_guards(self) -> None:
        class _FakePg:
            lang = AgentLang.EN
            has_trader = True
            asked_this_turn = False
            drafted_this_turn = False
            missing = ["goal"]
            asks = 10

            async def play_stats_block(self):
                return "BREAKOUT: 5W/2L"

            def missing_required_keys(self):
                return list(self.missing)

            def asks_since_draft(self):
                return self.asks

            def mark_asked(self, **_kw):
                self.asked_this_turn = True

            async def generate_and_stage_draft(self, *, brief: str, final_version: bool):
                self.drafted_this_turn = True
                return DraftResult(no=1, body=f"Prompt for {brief}", notes="N1", final_version=final_version)

        pg = _FakePg()
        dev = DeviceTools(prompt_gen=pg)

        # Even at 10 asks, a missing required key ("goal") is allowed
        r1 = json.loads(await dev.ask_user({"key": "goal", "question": "Goal?", "recommended": "Growth", "reason": "r", "options": ["A", "B"]}))
        assert r1["shown"] is True

        # Second ask in same turn refused
        r2 = json.loads(await dev.ask_user({"key": "extra", "question": "Q?", "recommended": "X", "reason": "r", "options": ["A", "B"]}))
        assert r2["shown"] is False

        # write_draft refused after ask_user
        w1 = json.loads(await dev.write_draft({"brief": "b", "finalVersion": False}))
        assert w1["written"] is False

        # Reset turn with missing key still blocked, then clear missing key -> succeeds
        pg.asked_this_turn = False
        w2 = json.loads(await dev.write_draft({"brief": "b", "finalVersion": False}))
        assert w2["written"] is False
        pg.missing = []
        w3 = json.loads(await dev.write_draft({"brief": "trend", "finalVersion": True}))
        assert w3["no"] == 1 and w3["finalVersion"] is True

        body, notes = split_draft_notes("My Strategy\n=====NOTES=====\nChanged SL")
        assert body == "My Strategy"
        assert notes == "Changed SL"
