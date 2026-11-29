"""Live strategy execution tracks (Sim & Binance Testnet), price tick consumer, and monitoring services."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any
from zoneinfo import ZoneInfo

from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.i18n import MessageCatalog, get_message_catalog
from wiib_common.market import MarketStreamChannels, TradeFilterDefaults
from wiib_common.redis_client import RedisClient
from wiib_common.schemas import (
    CamelModel,
    FuturesCloseRequest,
    FuturesOpenRequest,
    FuturesPositionDTO,
    SlTpItem,
)
from wiib_quant.strategy.core import (
    BASE_INTERVAL_MILLIS,
    PositionSizer,
    StrategyMarketView,
    StrategyRiskPolicy,
    StrategySignal,
    TradingOperations,
    TradingStrategySpi,
    decimal_plain,
)
from wiib_quant.strategy.fibo import FiboRetracementStrategy
from wiib_quant.strategy.protocols import (
    BinanceFuturesTestnetClientProtocol,
    SimOrderUnknownOutcome,
    SimTradeClientProtocol,
    TestnetOrderResponse,
    TestnetPlaceOrderRequest,
    TestnetPositionRisk,
    TestnetUserTrade,
    extract_equity,
    maybe_await,
    resolve_testnet_symbols,
    sim_order_retry_send,
)
from wiib_quant.strategy.sqzmom import SqueezeMomentumStrategy
from wiib_quant.strategy.turtle import TurtleStrategy

logger = logging.getLogger(__name__)

_Q8 = Decimal("0.00000001")
_SGT = ZoneInfo("Asia/Singapore")
_WEEK_MS = 7 * 24 * 3600 * 1000
_PNL_INCOME_TYPES = frozenset({"REALIZED_PNL", "COMMISSION", "FUNDING_FEE"})


def default_live_strategies() -> list[TradingStrategySpi]:
    """Return the 3 active live strategy beans (FIBO, SQZMOM, TURTLE).

    Note: `FvgFillStrategy` (`SMC_FVG`) is intentionally excluded (research/test-only).
    """
    return [
        FiboRetracementStrategy(),
        SqueezeMomentumStrategy(),
        TurtleStrategy(),
    ]


# ==================== Execution Port Interface ====================


class StrategyExecutionPort(ABC):
    """Unified execution port routing to either SimExecutionService or TestnetExecutionService."""

    @abstractmethod
    async def on_signal(self, symbol: str, signal: StrategySignal, strategy: TradingStrategySpi) -> None: ...

    @abstractmethod
    async def no_signal(self, symbol: str, strategy_id: str) -> None: ...

    @abstractmethod
    async def tick(self, symbol: str, now_ms: int) -> None: ...

    async def on_position_bar_closed(
        self,
        symbol: str,
        strategy: TradingStrategySpi,
        view: StrategyMarketView,
    ) -> None:
        return None

    async def on_price_tick(self, symbol: str, price: Decimal) -> None:
        return None


# ==================== Strategy Account Registry ====================


class StrategyAccountRegistry:
    """Manages isolated per-strategy sim accounts (`quant-FIBO`, `quant-SQZMOM`, `quant-TURTLE`)."""

    def __init__(
        self,
        client: SimTradeClientProtocol,
        strategies: Sequence[TradingStrategySpi],
        *,
        initial_balance: Decimal = Decimal("10000"),
    ) -> None:
        self.client = client
        self.strategies = list(strategies)
        self.initial_balance = initial_balance
        self._account_by_strategy: dict[str, int] = {}

    async def ensure_accounts_on_startup(self) -> None:
        for strategy in self.strategies:
            sid = strategy.id()
            try:
                uid = await self.user_id(sid)
                logger.info(
                    "[StrategyAccount] account ready strategyId=%s username=quant-%s userId=%d",
                    sid,
                    sid,
                    uid,
                )
            except Exception as exc:
                logger.warning(
                    "[StrategyAccount] startup ensure failed (lazy retry on use) strategyId=%s msg=%s",
                    sid,
                    exc,
                )

    async def user_id(self, strategy_id: str) -> int:
        cached = self._account_by_strategy.get(strategy_id)
        if cached is not None:
            return cached
        uid = await maybe_await(self.client.ensure_account(f"quant-{strategy_id}", self.initial_balance))
        self._account_by_strategy[strategy_id] = int(uid)
        return int(uid)


# ==================== Track A: SimExecutionService ====================


class _SimState(StrEnum):
    FLAT = "FLAT"
    ARMED = "ARMED"
    WORKING = "WORKING"
    POSITION = "POSITION"


@dataclass(slots=True)
class _SimExecState:
    state: _SimState = _SimState.FLAT
    strategy: TradingStrategySpi | None = None
    signal: StrategySignal | None = None
    leg_key: str | None = None
    order_id: int | None = None
    placed_bar_close_time: int = 0
    position_id: int | None = None
    recovered: bool = False

    def reset(self) -> None:
        self.state = _SimState.FLAT
        self.strategy = None
        self.signal = None
        self.leg_key = None
        self.order_id = None
        self.placed_bar_close_time = 0
        self.position_id = None


class _DeferredSimHookOps(TradingOperations):
    """Sync TradingOperations adapter for `on_position_bar_closed` that queues MARKET closes."""

    def __init__(self) -> None:
        self.pending_closes: list[tuple[int, Decimal, str]] = []

    def open_position(
        self,
        side: str,
        quantity: Decimal,
        leverage: int,
        order_type: str,
        limit_price: Decimal | None,
        stop_loss_price: Decimal | None,
        take_profit_price: Decimal | None,
        memo: str | None,
    ) -> str:
        raise NotImplementedError("position hook does not support opening positions")

    def close_position(self, position_id: int, quantity: Decimal | None) -> str:
        return self.close_position_with_reason(position_id, quantity, "SIGNAL_CLOSE")

    def close_position_with_reason(self, position_id: int, quantity: Decimal | None, reason: str) -> str:
        if quantity is None:
            raise ValueError("quantity is required for close_position")
        logger.info("[SimExec] hook market close posId=%d reason=%s", position_id, reason)
        self.pending_closes.append((position_id, quantity, reason))
        return "平仓成功"

    def set_stop_loss(self, position_id: int, stop_loss_price: Decimal, quantity: Decimal | None) -> str:
        raise NotImplementedError("sim internal API has no hook SL modification")

    def set_take_profit(self, position_id: int, take_profit_price: Decimal, quantity: Decimal | None) -> str:
        raise NotImplementedError("sim internal API has no hook TP modification")


class SimExecutionService(StrategyExecutionPort):
    """Executes strategy signals into isolated `wiib-sim` accounts (`quant-{strategyId}`).

    State machine per `strategyId:symbol`:
    `FLAT -> ARMED (virtual STOP) | WORKING (sim LIMIT) | POSITION (sim open position)`.
    """

    OPEN_STATUS = "OPEN"

    def __init__(
        self,
        client: SimTradeClientProtocol,
        accounts: StrategyAccountRegistry,
        *,
        enabled: bool = False,
        symbols_csv: str = "ETHUSDT",
        leverage: int = 20,
        order_timeout_bars: int = 12,
        retry_interval_sec: float = 2.0,
    ) -> None:
        self.client = client
        self.accounts = accounts
        self.enabled = enabled
        self.symbols_csv = symbols_csv
        self.leverage = leverage
        self.order_timeout_bars = order_timeout_bars
        self.retry_interval_sec = retry_interval_sec
        self._states: dict[str, _SimExecState] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _state_and_lock(self, key: str) -> tuple[_SimExecState, asyncio.Lock]:
        st = self._states.get(key)
        if st is None:
            st = _SimExecState()
            self._states[key] = st
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return st, lock

    def _symbol_set(self) -> set[str]:
        if not self.symbols_csv or not self.symbols_csv.strip():
            return set()
        return {s.strip().upper() for s in self.symbols_csv.split(",") if s.strip()}

    def _active(self, symbol: str) -> bool:
        return self.enabled and symbol.upper() in self._symbol_set()

    def get_state_name(self, strategy_id: str, symbol: str) -> str:
        st = self._states.get(self._key(strategy_id, symbol))
        return st.state.value if st is not None else _SimState.FLAT.value

    async def on_signal(self, symbol: str, signal: StrategySignal, strategy: TradingStrategySpi) -> None:
        if not self._active(symbol) or signal is None:
            return
        st, lock = self._state_and_lock(self._key(signal.strategy_id, symbol))
        async with lock:
            try:
                await self._recover_if_needed(st, signal.strategy_id, symbol)
                if st.state == _SimState.FLAT:
                    await self._place(symbol, signal, strategy, st)
                elif st.state == _SimState.ARMED:
                    if signal.order_type == "STOP" and self._leg_key(signal) == st.leg_key:
                        st.signal = signal
                        st.strategy = strategy
                        st.placed_bar_close_time = signal.bar_close_time
                    else:
                        st.reset()
                        await self._place(symbol, signal, strategy, st)
                elif st.state == _SimState.WORKING:
                    if signal.order_type != "LIMIT":
                        return
                    if self._leg_key(signal) != st.leg_key and await self._cancel_quiet(signal.strategy_id, st):
                        st.reset()
                        await self._place(symbol, signal, strategy, st)
                elif st.state == _SimState.POSITION:
                    pass
            except Exception as exc:
                logger.warning("[SimExec] on_signal failed %s:%s msg=%s", signal.strategy_id, symbol, exc)

    async def no_signal(self, symbol: str, strategy_id: str) -> None:
        k = self._key(strategy_id, symbol)
        st = self._states.get(k)
        if st is None:
            return
        _, lock = self._state_and_lock(k)
        async with lock:
            if st.state == _SimState.ARMED or (
                st.state == _SimState.WORKING and await self._cancel_quiet(strategy_id, st)
            ):
                st.reset()

    async def on_price_tick(self, symbol: str, price: Decimal) -> None:
        norm = symbol.strip().upper()
        if not self._active(norm) or price <= 0:
            return
        suffix = f":{norm}"
        for k, st in list(self._states.items()):
            if not k.endswith(suffix) or st.state != _SimState.ARMED:
                continue
            _, lock = self._state_and_lock(k)
            async with lock:
                if st.state != _SimState.ARMED or st.signal is None or st.strategy is None:
                    continue
                sig = st.signal
                crossed = (price >= sig.entry_ref_price) if sig.is_long else (price <= sig.entry_ref_price)
                if not crossed:
                    continue
                try:
                    logger.info(
                        "[SimExec] STOP triggered %s:%s %s trigger=%s tick=%s",
                        sig.strategy_id,
                        norm,
                        sig.side,
                        format(sig.entry_ref_price, "f"),
                        format(price, "f"),
                    )
                    strategy = st.strategy
                    market_sig = StrategySignal(
                        strategy_id=sig.strategy_id,
                        symbol=sig.symbol,
                        side=sig.side,
                        is_long=sig.is_long,
                        entry_ref_price=sig.entry_ref_price,
                        stop_loss_price=sig.stop_loss_price,
                        take_profit_price=sig.take_profit_price,
                        score=sig.score,
                        reason=sig.reason,
                        bar_close_time=sig.bar_close_time,
                        order_type="MARKET",
                    )
                    st.reset()
                    await self._place(norm, market_sig, strategy, st)
                except Exception as exc:
                    logger.warning("[SimExec] STOP open failed %s:%s msg=%s", sig.strategy_id, norm, exc)

    async def tick(self, symbol: str, now_ms: int) -> None:
        if not self._active(symbol):
            return
        suffix = f":{symbol}"
        for k, st in list(self._states.items()):
            if not k.endswith(suffix):
                continue
            strategy_id = k[: -len(suffix)]
            _, lock = self._state_and_lock(k)
            async with lock:
                try:
                    if st.state == _SimState.WORKING:
                        await self._check_working(strategy_id, symbol, now_ms, st)
                    elif st.state == _SimState.POSITION:
                        await self._check_position(strategy_id, symbol, st)
                except Exception as exc:
                    logger.warning(
                        "[SimExec] tick failed %s:%s state=%s msg=%s",
                        strategy_id,
                        symbol,
                        st.state,
                        exc,
                    )

    async def on_position_bar_closed(
        self,
        symbol: str,
        strategy: TradingStrategySpi,
        view: StrategyMarketView,
    ) -> None:
        if not self._active(symbol):
            return
        st, lock = self._state_and_lock(self._key(strategy.id(), symbol))
        async with lock:
            try:
                await self._recover_if_needed(st, strategy.id(), symbol)
                if st.state != _SimState.POSITION:
                    return
                uid = await self.accounts.user_id(strategy.id())
                positions = await maybe_await(self.client.get_positions(uid, symbol))
                target = next(
                    (p for p in positions if p.id == st.position_id and p.status == self.OPEN_STATUS),
                    None,
                )
                if target is not None:
                    if target.created_at is not None:
                        created = target.created_at
                        if created.tzinfo is None:
                            local_tz = datetime.now().astimezone().tzinfo or UTC
                            created = created.replace(tzinfo=local_tz)
                        utc_naive = created.astimezone(UTC).replace(tzinfo=None)
                        target = target.model_copy(update={"created_at": utc_naive})
                    ops = _DeferredSimHookOps()
                    strategy.on_position_bar_closed(symbol, target, view, ops)
                    for pos_id, qty, _reason in ops.pending_closes:
                        req = FuturesCloseRequest(
                            position_id=pos_id,
                            quantity=qty,
                            order_type="MARKET",
                        )
                        await maybe_await(self.client.close_position(uid, req))
                await self._check_position(strategy.id(), symbol, st)
            except Exception as exc:
                logger.warning("[SimExec] on_position_bar_closed failed %s:%s msg=%s", strategy.id(), symbol, exc)

    async def _place(
        self,
        symbol: str,
        signal: StrategySignal,
        strategy: TradingStrategySpi,
        st: _SimExecState,
    ) -> None:
        if signal.order_type == "STOP":
            st.state = _SimState.ARMED
            st.strategy = strategy
            st.signal = signal
            st.leg_key = self._leg_key(signal)
            st.placed_bar_close_time = signal.bar_close_time
            logger.debug(
                "[SimExec] STOP armed %s:%s %s trigger=%s",
                signal.strategy_id,
                symbol,
                signal.side,
                format(signal.entry_ref_price, "f"),
            )
            return

        uid = await self.accounts.user_id(signal.strategy_id)
        equity = await maybe_await(self.client.get_equity(uid))
        policy = strategy.risk_policy() if strategy is not None else StrategyRiskPolicy.defaults()
        eff_lev = PositionSizer.effective_leverage(self.leverage, policy)
        qty = PositionSizer.risk_sized_qty(
            equity,
            signal.entry_ref_price,
            signal.stop_loss_price,
            policy,
            eff_lev,
            TradeFilterDefaults.futures(signal.symbol),
        )
        if qty <= 0:
            logger.warning("[SimExec] qty=0 skip %s:%s equity=%s", signal.strategy_id, symbol, equity)
            return

        stop_losses = [SlTpItem(price=signal.stop_loss_price, quantity=qty)] if signal.stop_loss_price else None
        take_profits = [SlTpItem(price=signal.take_profit_price, quantity=qty)] if signal.take_profit_price else None
        is_limit = signal.order_type == "LIMIT"

        req = FuturesOpenRequest(
            symbol=symbol,
            side=signal.side,
            margin_mode="ISOLATED",
            quantity=qty,
            leverage=eff_lev,
            order_type="LIMIT" if is_limit else "MARKET",
            limit_price=signal.entry_ref_price if is_limit else None,
            memo=signal.strategy_id,
            client_request_id=str(uuid.uuid4()),
            stop_losses=stop_losses,
            take_profits=take_profits,
        )
        try:
            resp = await sim_order_retry_send(
                lambda: self.client.open_position(uid, req),
                retry_interval_sec=self.retry_interval_sec,
            )
        except SimOrderUnknownOutcome as exc:
            logger.warning("[SimExec] open outcome unknown, forcing reconcile %s:%s msg=%s", signal.strategy_id, symbol, exc)
            st.recovered = False
            return

        if is_limit:
            st.state = _SimState.WORKING
            st.strategy = strategy
            st.signal = signal
            st.leg_key = self._leg_key(signal)
            st.order_id = resp.order_id
            st.placed_bar_close_time = signal.bar_close_time
        else:
            st.state = _SimState.POSITION
            st.strategy = strategy
            st.signal = signal
            st.position_id = resp.position_id
            fill_price = resp.filled_price if resp.filled_price is not None else signal.entry_ref_price
            self._notify_opened(symbol, st, fill_price)

    async def _check_working(self, strategy_id: str, symbol: str, now_ms: int, st: _SimExecState) -> None:
        if st.order_id is None:
            st.reset()
            return
        uid = await self.accounts.user_id(strategy_id)
        order = await maybe_await(self.client.get_order(uid, st.order_id))
        status = order.status
        if status == "FILLED":
            st.position_id = order.position_id
            st.state = _SimState.POSITION
            fill = order.filled_price if order.filled_price is not None else (
                st.signal.entry_ref_price if st.signal is not None else Decimal("0")
            )
            self._notify_opened(symbol, st, fill)
        elif status == "CANCELLED":
            st.reset()
        else:
            bars_held = (now_ms - st.placed_bar_close_time) // BASE_INTERVAL_MILLIS
            if bars_held >= self.order_timeout_bars and await self._cancel_quiet(strategy_id, st):
                logger.info("[SimExec] LIMIT timeout (%d bars) cancelled %s:%s", bars_held, strategy_id, symbol)
                st.reset()

    async def _check_position(self, strategy_id: str, symbol: str, st: _SimExecState) -> None:
        uid = await self.accounts.user_id(strategy_id)
        positions = await maybe_await(self.client.get_positions(uid, symbol))
        still_open = any(p.id == st.position_id and p.status == self.OPEN_STATUS for p in positions)
        if not still_open:
            st.reset()

    async def _recover_if_needed(self, st: _SimExecState, strategy_id: str, symbol: str) -> None:
        if st.recovered:
            return
        uid = await self.accounts.user_id(strategy_id)
        pending = await maybe_await(self.client.get_pending_orders(uid, symbol))
        for order in pending:
            await maybe_await(self.client.cancel_order(uid, order.order_id))
            logger.info("[SimExec] reconcile cancelled order %s:%s orderId=%d", strategy_id, symbol, order.order_id)
        positions = await maybe_await(self.client.get_positions(uid, symbol))
        open_pos = next((p for p in positions if p.status == self.OPEN_STATUS), None)
        if open_pos is not None:
            st.state = _SimState.POSITION
            st.position_id = open_pos.id
            logger.info("[SimExec] reconcile adopted position %s:%s posId=%d", strategy_id, symbol, open_pos.id)
        st.recovered = True

    @staticmethod
    def _notify_opened(symbol: str, st: _SimExecState, fill_price: Decimal) -> None:
        if st.strategy is None or st.signal is None:
            return
        try:
            st.strategy.on_position_opened(symbol, st.signal, st.position_id, fill_price, None, None)
        except Exception as exc:
            logger.warning("[SimExec] on_position_opened failed symbol=%s msg=%s", symbol, exc)

    async def _cancel_quiet(self, strategy_id: str, st: _SimExecState) -> bool:
        if st.order_id is None:
            return True
        try:
            uid = await self.accounts.user_id(strategy_id)
            await maybe_await(self.client.cancel_order(uid, st.order_id))
            return True
        except Exception as exc:
            logger.warning("[SimExec] cancel failed %s orderId=%s msg=%s", strategy_id, st.order_id, exc)
            return False

    @staticmethod
    def _key(strategy_id: str, symbol: str) -> str:
        return f"{strategy_id}:{symbol}"

    @staticmethod
    def _leg_key(signal: StrategySignal) -> str:
        return f"{signal.side}:{decimal_plain(signal.entry_ref_price)}"


# ==================== Track B: TestnetExecutionService ====================


@dataclass(frozen=True, slots=True)
class _TestnetSymbolSpec:
    qty_step: Decimal
    price_precision: int


class _TestnetState(StrEnum):
    FLAT = "FLAT"
    WORKING = "WORKING"
    POSITION = "POSITION"


@dataclass(slots=True)
class _TestnetExecState:
    state: _TestnetState = _TestnetState.FLAT
    strategy: TradingStrategySpi | None = None
    signal: StrategySignal | None = None
    leg_key: str | None = None
    entry_order_id: int | None = None
    placed_bar_close_time: int = 0
    filled_entry_price: Decimal | None = None

    def reset(self) -> None:
        self.state = _TestnetState.FLAT
        self.strategy = None
        self.signal = None
        self.leg_key = None
        self.entry_order_id = None
        self.placed_bar_close_time = 0
        self.filled_entry_price = None


class TestnetExecutionService(StrategyExecutionPort):
    """FIBO GTX post-only LIMIT execution track on Binance Futures Testnet."""

    SPECS: dict[str, _TestnetSymbolSpec] = {
        "ETHUSDT": _TestnetSymbolSpec(Decimal("0.001"), 2),
        "BTCUSDT": _TestnetSymbolSpec(Decimal("0.001"), 1),
    }

    def __init__(
        self,
        client: BinanceFuturesTestnetClientProtocol,
        *,
        enabled: bool = False,
        symbols_csv: str = "ETHUSDT",
        fixed_margin_usdt: float = 50.0,
        leverage: int = 20,
        order_timeout_bars: int = 12,
    ) -> None:
        self.client = client
        self.enabled = enabled
        self.symbols_csv = symbols_csv
        self.fixed_margin_usdt = fixed_margin_usdt
        self.leverage = leverage
        self.order_timeout_bars = order_timeout_bars
        self._states: dict[str, _TestnetExecState] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _state_and_lock(self, symbol: str) -> tuple[_TestnetExecState, asyncio.Lock]:
        st = self._states.get(symbol)
        if st is None:
            st = _TestnetExecState()
            self._states[symbol] = st
        lock = self._locks.get(symbol)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[symbol] = lock
        return st, lock

    def _symbol_set(self) -> set[str]:
        if not self.symbols_csv or not self.symbols_csv.strip():
            return set()
        return {s.strip().upper() for s in self.symbols_csv.split(",") if s.strip()}

    def _active(self, symbol: str) -> bool:
        return self.enabled and symbol in self.SPECS and symbol in self._symbol_set()

    def get_state_name(self, symbol: str) -> str:
        st = self._states.get(symbol)
        return st.state.value if st is not None else _TestnetState.FLAT.value

    async def on_signal(self, symbol: str, signal: StrategySignal, strategy: TradingStrategySpi) -> None:
        if not self._active(symbol) or signal is None or signal.order_type != "LIMIT":
            return
        st, lock = self._state_and_lock(symbol)
        async with lock:
            if st.state == _TestnetState.FLAT:
                await self._place_entry(symbol, signal, strategy, st)
            elif st.state == _TestnetState.WORKING and self._leg_key(signal) != st.leg_key:
                await self._cancel_entry(symbol, st)
                await self._place_entry(symbol, signal, strategy, st)

    async def no_signal(self, symbol: str, strategy_id: str = "") -> None:
        st = self._states.get(symbol)
        if st is None:
            return
        _, lock = self._state_and_lock(symbol)
        async with lock:
            if st.state == _TestnetState.WORKING:
                await self._cancel_entry(symbol, st)
                st.reset()

    async def tick(self, symbol: str, now_ms: int) -> None:
        st = self._states.get(symbol)
        if st is None or not self._active(symbol):
            return
        _, lock = self._state_and_lock(symbol)
        async with lock:
            try:
                if st.state == _TestnetState.WORKING:
                    await self._check_working(symbol, now_ms, st)
                elif st.state == _TestnetState.POSITION:
                    await self._check_position(symbol, st)
            except Exception as exc:
                logger.warning("[TestnetExec] tick failed symbol=%s state=%s msg=%s", symbol, st.state, exc)

    async def _place_entry(
        self,
        symbol: str,
        signal: StrategySignal,
        strategy: TradingStrategySpi,
        st: _TestnetExecState,
    ) -> None:
        spec = self.SPECS[symbol]
        quant = Decimal(1).scaleb(-spec.price_precision)
        price = signal.entry_ref_price.quantize(quant, rounding=ROUND_HALF_UP)
        qty = self._size_quantity(spec, price)
        if qty <= 0:
            return
        try:
            await maybe_await(self.client.set_leverage(symbol, self.leverage))
            req = TestnetPlaceOrderRequest(
                symbol=symbol,
                side="BUY" if signal.is_long else "SELL",
                type="LIMIT",
                time_in_force="GTX",
                price=price,
                quantity=qty,
                new_client_order_id=f"FIBO-{symbol}-{signal.bar_close_time}",
                new_order_resp_type="RESULT",
            )
            resp = await maybe_await(self.client.place_order(req))
            if resp.status in ("EXPIRED", "REJECTED"):
                return
            st.state = _TestnetState.WORKING
            st.strategy = strategy
            st.signal = signal
            st.leg_key = self._leg_key(signal)
            st.entry_order_id = resp.order_id
            st.placed_bar_close_time = signal.bar_close_time
        except Exception as exc:
            logger.warning("[TestnetExec] place_entry failed symbol=%s msg=%s", symbol, exc)

    async def _cancel_entry(self, symbol: str, st: _TestnetExecState) -> None:
        if st.entry_order_id is None:
            return
        try:
            await maybe_await(self.client.cancel_order(symbol, st.entry_order_id, None))
        except Exception as exc:
            logger.warning("[TestnetExec] cancel failed symbol=%s orderId=%s msg=%s", symbol, st.entry_order_id, exc)

    async def _check_working(self, symbol: str, now_ms: int, st: _TestnetExecState) -> None:
        if st.entry_order_id is None:
            st.reset()
            return
        order = await maybe_await(self.client.query_order(symbol, st.entry_order_id, None))
        if order.status == "FILLED":
            await self._on_filled(symbol, order, st)
        elif order.status in ("CANCELED", "EXPIRED", "REJECTED"):
            st.reset()
        else:
            bars_held = (now_ms - st.placed_bar_close_time) // BASE_INTERVAL_MILLIS
            if bars_held >= self.order_timeout_bars:
                await self._cancel_entry(symbol, st)
                st.reset()

    async def _on_filled(self, symbol: str, entry_order: TestnetOrderResponse, st: _TestnetExecState) -> None:
        assert st.signal is not None
        spec = self.SPECS[symbol]
        quant = Decimal(1).scaleb(-spec.price_precision)
        fill_price = (
            entry_order.avg_price
            if entry_order.avg_price is not None and entry_order.avg_price > 0
            else st.signal.entry_ref_price
        )
        st.filled_entry_price = fill_price
        exit_side = "SELL" if st.signal.is_long else "BUY"

        if st.strategy is not None:
            try:
                st.strategy.on_position_opened(symbol, st.signal, st.entry_order_id, fill_price, None, None)
            except Exception as exc:
                logger.warning("[TestnetExec] on_position_opened failed symbol=%s msg=%s", symbol, exc)

        await self._place_close_conditional(
            symbol,
            exit_side,
            "STOP_MARKET",
            st.signal.stop_loss_price.quantize(quant, rounding=ROUND_HALF_UP),
            st,
            "SL",
        )
        if st.signal.take_profit_price is not None:
            await self._place_close_conditional(
                symbol,
                exit_side,
                "TAKE_PROFIT_MARKET",
                st.signal.take_profit_price.quantize(quant, rounding=ROUND_HALF_UP),
                st,
                "TP",
            )
        st.state = _TestnetState.POSITION

    async def _place_close_conditional(
        self,
        symbol: str,
        exit_side: str,
        order_type: str,
        stop_price: Decimal,
        st: _TestnetExecState,
        tag: str,
    ) -> None:
        try:
            req = TestnetPlaceOrderRequest(
                symbol=symbol,
                side=exit_side,
                type=order_type,
                stop_price=stop_price,
                close_position=True,
                working_type="CONTRACT_PRICE",
                new_client_order_id=f"FIBO-{symbol}-{st.placed_bar_close_time}-{tag}",
            )
            await maybe_await(self.client.place_order(req))
        except Exception as exc:
            logger.warning("[TestnetExec] place %s failed symbol=%s msg=%s", tag, symbol, exc)

    async def _check_position(self, symbol: str, st: _TestnetExecState) -> None:
        risks = await maybe_await(self.client.get_position_risk(symbol))
        amt = Decimal("0")
        for r in risks or ():
            if r.symbol == symbol and r.position_amt is not None:
                amt = r.position_amt
                break
        if amt == 0:
            try:
                await maybe_await(self.client.cancel_all_open_orders(symbol))
            except Exception as exc:
                logger.warning("[TestnetExec] cancel_all_open_orders failed symbol=%s msg=%s", symbol, exc)
            st.reset()

    def _size_quantity(self, spec: _TestnetSymbolSpec, price: Decimal) -> Decimal:
        notional = Decimal(str(self.fixed_margin_usdt)) * Decimal(str(self.leverage))
        raw_qty = (notional / price).quantize(_Q8, rounding=ROUND_DOWN)
        steps = (raw_qty / spec.qty_step).to_integral_value(rounding=ROUND_DOWN)
        return steps * spec.qty_step

    @staticmethod
    def _leg_key(signal: StrategySignal) -> str:
        return f"{signal.side}:{decimal_plain(signal.entry_ref_price)}"


# ==================== ExecutionPriceConsumer ====================


class ExecutionPriceConsumer:
    """Subscribes to Redis Pub/Sub `feed:price`, filtering `type == 'futures'` to drive virtual STOP triggers."""

    def __init__(self, execution_port: StrategyExecutionPort, redis: RedisClient | None = None) -> None:
        self.execution_port = execution_port
        self.redis = redis
        self._task: asyncio.Task[None] | None = None
        self._running = False

    async def handle_raw_message(self, payload: str | bytes) -> bool:
        """Parse one `feed:price` message and forward futures ticks to `execution_port.on_price_tick`."""
        try:
            text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
            obj = json.loads(text)
            if not isinstance(obj, dict) or obj.get("type") != "futures":
                return False
            symbol = obj.get("symbol")
            price = obj.get("price")
            if not symbol or price is None:
                return False
            await self.execution_port.on_price_tick(str(symbol).strip().upper(), Decimal(str(price)))
            return True
        except Exception as exc:
            logger.debug("[ExecPrice] tick parse failed: %s", exc)
            return False

    async def start(self) -> None:
        if self.redis is None or self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="execution-price-consumer")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run_loop(self) -> None:
        assert self.redis is not None
        pubsub = self.redis.raw.pubsub()
        await pubsub.subscribe(MarketStreamChannels.PRICE)
        try:
            async for message in pubsub.listen():
                if not self._running:
                    break
                if message.get("type") != "message":
                    continue
                data = message.get("data")
                if data is not None:
                    await self.handle_raw_message(data)
        finally:
            await pubsub.unsubscribe(MarketStreamChannels.PRICE)
            await pubsub.close()


# ==================== Monitoring DTOs & Services ====================


class StrategyAccountView(CamelModel):
    strategy_id: str
    account_user_id: int | None = None
    available: bool
    balance: Decimal | None = None
    unrealized_pnl: Decimal | None = None
    equity: Decimal | None = None
    cum_pnl: Decimal | None = None
    trade_count: int = 0
    win_count: int = 0
    win_rate: float = 0.0
    positions: list[FuturesPositionDTO] = []
    closed_positions: list[FuturesPositionDTO] = []

    @classmethod
    def unavailable(cls, strategy_id: str) -> StrategyAccountView:
        return cls(strategy_id=strategy_id, available=False)


class StrategyAccountService:
    """Live overview and admin close service for isolated strategy sim accounts."""

    CLOSED_LIMIT: int = 200

    def __init__(
        self,
        client: SimTradeClientProtocol,
        accounts: StrategyAccountRegistry,
        strategies: Sequence[TradingStrategySpi],
        messages: MessageCatalog | None = None,
    ) -> None:
        self.client = client
        self.accounts = accounts
        self.strategies = list(strategies)
        self.messages = messages or get_message_catalog()

    async def overview(self) -> list[StrategyAccountView]:
        views: list[StrategyAccountView] = []
        for s in self.strategies:
            sid = s.id()
            try:
                views.append(await self._assemble(sid))
            except Exception as exc:
                logger.warning("[StrategyAccount] overview failed strategyId=%s msg=%s", sid, exc)
                views.append(StrategyAccountView.unavailable(sid))
        return views

    async def _assemble(self, strategy_id: str) -> StrategyAccountView:
        uid = await self.accounts.user_id(strategy_id)
        balance_detail = await maybe_await(self.client.get_balance_detail(uid))
        balance = Decimal(str(balance_detail.get("balance", "0")))
        equity = extract_equity(balance_detail)
        positions = await maybe_await(self.client.get_all_positions(uid))
        closed = await maybe_await(self.client.get_closed_positions(uid, self.CLOSED_LIMIT))

        unrealized = sum((p.unrealized_pnl or Decimal("0") for p in positions), Decimal("0"))
        cum_pnl = sum((p.closed_pnl or Decimal("0") for p in closed), Decimal("0"))
        wins = sum(1 for p in closed if (p.closed_pnl or Decimal("0")) > 0)
        win_rate = (wins / len(closed)) if closed else 0.0

        return StrategyAccountView(
            strategy_id=strategy_id,
            account_user_id=uid,
            available=True,
            balance=balance,
            unrealized_pnl=unrealized,
            equity=equity,
            cum_pnl=cum_pnl,
            trade_count=len(closed),
            win_count=wins,
            win_rate=win_rate,
            positions=list(positions),
            closed_positions=list(closed),
        )

    async def close_position(self, strategy_id: str, position_id: int) -> None:
        uid = await self.accounts.user_id(strategy_id)
        positions = await maybe_await(self.client.get_all_positions(uid))
        pos = next((p for p in positions if p.id == position_id and p.status == "OPEN"), None)
        if pos is None:
            raise BizException(ErrorCode.SYSTEM_ERROR, msg=self.messages.get("quant.strategy.positionNotFound"))
        req = FuturesCloseRequest(
            position_id=position_id,
            quantity=pos.quantity,
            order_type="MARKET",
        )
        await maybe_await(self.client.close_position(uid, req))
        logger.info("[StrategyAccount] manual close strategyId=%s posId=%d qty=%s", strategy_id, position_id, pos.quantity)


class AccountView(CamelModel):
    wallet_balance: Decimal | None = None
    margin_balance: Decimal | None = None
    unrealized_profit: Decimal | None = None
    available_balance: Decimal | None = None


class PositionView(CamelModel):
    symbol: str
    side: str
    position_amt: Decimal
    entry_price: Decimal | None = None
    mark_price: Decimal | None = None
    unrealized_profit: Decimal | None = None
    liquidation_price: Decimal | None = None


class OpenOrderView(CamelModel):
    symbol: str | None = None
    order_id: int | None = None
    client_order_id: str | None = None
    side: str | None = None
    type: str | None = None
    price: Decimal | None = None
    stop_price: Decimal | None = None
    orig_qty: Decimal | None = None
    status: str | None = None
    time: int | None = None


class OverviewView(CamelModel):
    account: AccountView
    positions: list[PositionView] = []
    open_orders: list[OpenOrderView] = []
    execution_target: str


class DailyCell(CamelModel):
    date: str
    pnl: Decimal
    trade_count: int


class EquityPoint(CamelModel):
    time: int
    cum_pnl: Decimal


class FillStats(CamelModel):
    placed: int
    filled: int
    expired: int
    fill_rate: float
    avg_fill_seconds: float
    maker_confirmed: int


class TestnetMonitorService:
    """Live Binance Futures Testnet dashboard aggregator (7-day chunking, SGT daily grid)."""

    def __init__(
        self,
        client: BinanceFuturesTestnetClientProtocol,
        *,
        symbols: Sequence[str] | None = None,
        execution_target: str = "testnet",
    ) -> None:
        self.client = client
        self._symbols = list(symbols) if symbols is not None else resolve_testnet_symbols(client)
        self.execution_target = execution_target

    async def overview(self) -> OverviewView:
        try:
            acc = await maybe_await(self.client.get_account())
            account = AccountView(
                wallet_balance=acc.total_wallet_balance,
                margin_balance=acc.total_margin_balance,
                unrealized_profit=acc.total_unrealized_profit,
                available_balance=acc.available_balance,
            )
            risks = await maybe_await(self.client.get_position_risk(None))
            positions = [
                self._to_position_view(p)
                for p in (risks or ())
                if p.position_amt is not None and p.position_amt != 0
            ]
            open_orders: list[OpenOrderView] = []
            for sym in self._symbols:
                orders = await maybe_await(self.client.get_open_orders(sym))
                for o in orders or ():
                    open_orders.append(
                        OpenOrderView(
                            symbol=o.symbol,
                            order_id=o.order_id,
                            client_order_id=o.client_order_id,
                            side=o.side,
                            type=o.type,
                            price=o.price,
                            stop_price=o.stop_price,
                            orig_qty=o.orig_qty,
                            status=o.status,
                            time=o.time,
                        )
                    )
            return OverviewView(
                account=account,
                positions=positions,
                open_orders=open_orders,
                execution_target=self.execution_target,
            )
        except Exception as exc:
            logger.warning("[TestnetMonitor] overview failed: %s", exc)
            return OverviewView(
                account=AccountView(),
                positions=[],
                open_orders=[],
                execution_target=self.execution_target,
            )

    @staticmethod
    def _to_position_view(p: TestnetPositionRisk) -> PositionView:
        amt = p.position_amt or Decimal("0")
        return PositionView(
            symbol=p.symbol or "",
            side="LONG" if amt > 0 else "SHORT",
            position_amt=abs(amt),
            entry_price=p.entry_price,
            mark_price=p.mark_price,
            unrealized_profit=p.un_realized_profit,
            liquidation_price=p.liquidation_price,
        )

    async def trades(self, symbol: str | None, days: int) -> list[TestnetUserTrade]:
        to_ms = int(time.time() * 1000)
        from_ms = to_ms - days * 86_400_000
        all_trades: list[TestnetUserTrade] = []
        try:
            for sym in self._targets(symbol):
                batch = await self._windowed(
                    from_ms,
                    to_ms,
                    lambda a, b, s=sym: self.client.get_user_trades(s, a, b, None, 1000),
                )
                all_trades.extend(batch)
        except Exception as exc:
            logger.warning("[TestnetMonitor] trades failed: %s", exc)
        all_trades.sort(key=lambda t: t.time or 0, reverse=True)
        return all_trades

    async def daily_grid(self, symbol: str | None, days: int) -> list[DailyCell]:
        pnl_by_day: dict[str, Decimal] = {}
        cnt_by_day: dict[str, int] = {}
        for rec in await self._pnl_income(symbol, days):
            day = self._sgt_day(rec.time or 0)
            income = rec.income if rec.income is not None else Decimal("0")
            pnl_by_day[day] = pnl_by_day.get(day, Decimal("0")) + income
            if rec.income_type == "REALIZED_PNL":
                cnt_by_day[day] = cnt_by_day.get(day, 0) + 1
        return [
            DailyCell(date=day, pnl=pnl_by_day[day], trade_count=cnt_by_day.get(day, 0))
            for day in sorted(pnl_by_day)
        ]

    async def equity(self, symbol: str | None, days: int) -> list[EquityPoint]:
        incomes = sorted(await self._pnl_income(symbol, days), key=lambda r: r.time or 0)
        pts: list[EquityPoint] = []
        cum = Decimal("0")
        for rec in incomes:
            cum += rec.income if rec.income is not None else Decimal("0")
            pts.append(EquityPoint(time=rec.time or 0, cum_pnl=cum))
        return pts

    async def fill_stats(self, symbol: str | None, days: int) -> FillStats:
        to_ms = int(time.time() * 1000)
        from_ms = to_ms - days * 86_400_000
        entries: list[TestnetOrderResponse] = []
        try:
            for sym in self._targets(symbol):
                orders = await self._windowed(
                    from_ms,
                    to_ms,
                    lambda a, b, s=sym: self.client.get_all_orders(s, a, b, None, 1000),
                )
                for o in orders:
                    if o.type == "LIMIT" and o.client_order_id and o.client_order_id.startswith("FIBO-"):
                        entries.append(o)
        except Exception as exc:
            logger.warning("[TestnetMonitor] fill_stats failed: %s", exc)

        placed = len(entries)
        filled = 0
        expired = 0
        maker_confirmed = 0
        fill_ms_sum = 0
        for o in entries:
            if o.status == "FILLED":
                filled += 1
                if o.time is not None and o.update_time is not None:
                    fill_ms_sum += o.update_time - o.time
                if o.price is not None and o.avg_price is not None and o.avg_price == o.price:
                    maker_confirmed += 1
            elif o.status in ("CANCELED", "EXPIRED"):
                expired += 1

        fill_rate = (filled / placed) if placed > 0 else 0.0
        avg_fill_sec = (fill_ms_sum / 1000.0 / filled) if filled > 0 else 0.0
        return FillStats(
            placed=placed,
            filled=filled,
            expired=expired,
            fill_rate=fill_rate,
            avg_fill_seconds=avg_fill_sec,
            maker_confirmed=maker_confirmed,
        )

    async def _pnl_income(self, symbol: str | None, days: int) -> list[Any]:
        to_ms = int(time.time() * 1000)
        from_ms = to_ms - days * 86_400_000
        all_rows: list[Any] = []
        try:
            for sym in self._targets(symbol):
                rows = await self._windowed(
                    from_ms,
                    to_ms,
                    lambda a, b, s=sym: self.client.get_income(s, None, a, b, 1000),
                )
                all_rows.extend(rows)
        except Exception as exc:
            logger.warning("[TestnetMonitor] income failed: %s", exc)
        return [r for r in all_rows if r.income_type in _PNL_INCOME_TYPES]

    async def _windowed(
        self,
        from_ms: int,
        to_ms: int,
        fetcher: Callable[[int, int], Awaitable[list[Any]] | list[Any]],
    ) -> list[Any]:
        out: list[Any] = []
        cursor = from_ms
        while cursor < to_ms:
            end = min(cursor + _WEEK_MS, to_ms)
            batch = await maybe_await(fetcher(cursor, end))
            if batch:
                out.extend(batch)
                if len(batch) >= 1000:
                    logger.warning("[TestnetMonitor] chunk hit 1000 limit [%d, %d]", cursor, end)
            cursor = end + 1
        return out

    def _targets(self, symbol: str | None) -> list[str]:
        if symbol and symbol.strip():
            return [symbol.strip().upper()]
        return list(self._symbols)

    @staticmethod
    def _sgt_day(epoch_ms: int) -> str:
        return datetime.fromtimestamp(epoch_ms / 1000.0, tz=_SGT).date().isoformat()
