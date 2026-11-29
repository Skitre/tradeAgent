"""Single-symbol and multi-symbol portfolio backtesting engines with 4-point OHLC walk & exact orchestrator."""

from __future__ import annotations

import logging
import math
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_DOWN, ROUND_HALF_UP, Decimal
from typing import Any

from wiib_common.market import KlineBar, TradeFilterDefaults
from wiib_common.schemas import FuturesPositionDTO, SlTpItem
from wiib_quant.strategy.core import (
    DEFAULT_INTERVAL,
    OpenResult,
    PositionSizer,
    StrategyRiskPolicy,
    StrategySignal,
    TradingOperations,
    TradingStrategySpi,
    WindowedMarketView,
)
from wiib_quant.strategy.fibo import FiboParams, FiboRetracementStrategy
from wiib_quant.strategy.protocols import KlineHistoryStoreProtocol, maybe_await
from wiib_quant.strategy.sqzmom import SqueezeMomentumStrategy, SqzMomParams
from wiib_quant.strategy.turtle import TurtleParams, TurtleStrategy

logger = logging.getLogger(__name__)

_Q8 = Decimal("0.00000001")
_Q6 = Decimal("0.000001")
_Q4 = Decimal("0.0001")
_WINDOW_MAX_BARS = 50_000


# ==================== Configuration & Listener ====================


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Fee, slippage, and sizing override knobs (exact parity with Java `-Dbacktest.*` flags)."""

    taker_fee_rate: Decimal = Decimal("0.0005")
    maker_fee_rate: Decimal = Decimal("0.0002")
    slippage_bps: float = 0.0
    fill_epsilon_bp: float = 0.0
    taker_entry: bool = False
    fixed_margin_usdt: float = 0.0
    margin_pct_of_equity: float = 0.0

    @classmethod
    def from_env(cls) -> BacktestConfig:
        return cls(
            taker_fee_rate=Decimal(os.getenv("BACKTEST_TAKER_FEE_RATE", "0.0005")),
            maker_fee_rate=Decimal(os.getenv("BACKTEST_MAKER_FEE_RATE", "0.0002")),
            slippage_bps=float(os.getenv("BACKTEST_SLIPPAGE_BPS", "0")),
            fill_epsilon_bp=float(os.getenv("BACKTEST_FILL_EPSILON_BP", "0")),
            taker_entry=os.getenv("BACKTEST_TAKER_ENTRY", "false").lower() == "true",
            fixed_margin_usdt=float(os.getenv("BACKTEST_FIXED_MARGIN_USDT", "0")),
            margin_pct_of_equity=float(os.getenv("BACKTEST_MARGIN_PCT_OF_EQUITY", "0")),
        )


class BacktestListener:
    """Observer hook invoked by `StrategyKlineBacktestEngine` for progress & structured replay events."""

    def on_bar(self, index: int, total: int) -> None:
        return None

    def on_event(self, event_type: str, bar_time_ms: int, data: dict[str, Any]) -> None:
        return None


# ==================== Trades & Summary Metrics ====================


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    position_id: int
    symbol: str
    open_bar_index: int
    close_bar_index: int
    open_time: datetime
    close_time: datetime
    side: str
    strategy: str
    entry_price: Decimal
    exit_price: Decimal
    quantity: Decimal
    leverage: int
    pnl: Decimal
    fee: Decimal
    r_multiple: Decimal | None
    exit_reason: str
    max_favorable_r: Decimal | None
    max_adverse_r: Decimal | None


@dataclass(frozen=True, slots=True)
class BacktestTrade:
    bar_index: int
    close_bar_index: int
    open_time: datetime
    close_time: datetime
    side: str
    strategy: str
    entry_price: Decimal
    exit_price: Decimal
    quantity: Decimal
    leverage: int
    pnl: Decimal
    fee: Decimal
    r_multiple: Decimal | None
    exit_reason: str
    max_favorable_r: Decimal | None
    max_adverse_r: Decimal | None


class BacktestResult:
    """Backtest trade records, equity curve, and all 13 summary metrics."""

    def __init__(self, initial_equity: Decimal) -> None:
        self.initial_equity = initial_equity
        self._trades: list[BacktestTrade] = []
        self._equity_curve: list[Decimal] = [initial_equity]

    def add_trade(self, trade: BacktestTrade) -> None:
        self._trades.append(trade)

    def record_equity(self, equity: Decimal) -> None:
        self._equity_curve.append(equity)

    @property
    def trades(self) -> list[BacktestTrade]:
        return list(self._trades)

    @property
    def equity_curve(self) -> list[Decimal]:
        return list(self._equity_curve)

    def total_trades(self) -> int:
        return len(self._trades)

    def wins(self) -> int:
        return sum(1 for t in self._trades if t.pnl > 0)

    def losses(self) -> int:
        return sum(1 for t in self._trades if t.pnl < 0)

    def win_rate(self) -> float:
        total = self.total_trades()
        return (self.wins() / total) if total > 0 else 0.0

    def profit_factor(self) -> float:
        total_win = sum((t.pnl for t in self._trades if t.pnl > 0), Decimal("0"))
        total_loss = abs(sum((t.pnl for t in self._trades if t.pnl < 0), Decimal("0")))
        if total_loss == 0:
            return sys.float_info.max if total_win > 0 else 0.0
        return float((total_win / total_loss).quantize(_Q4, rounding=ROUND_HALF_UP))

    def net_profit(self) -> Decimal:
        return sum((t.pnl for t in self._trades), Decimal("0"))

    def total_fees(self) -> Decimal:
        return sum((t.fee for t in self._trades), Decimal("0"))

    def avg_r(self) -> float:
        vals = [float(t.r_multiple) for t in self._trades if t.r_multiple is not None]
        return (sum(vals) / len(vals)) if vals else 0.0

    def max_drawdown_pct(self) -> float:
        peak = Decimal("0")
        max_dd = Decimal("0")
        for eq in self._equity_curve:
            if eq > peak:
                peak = eq
            if peak == 0:
                continue
            dd_pct = ((peak - eq) / peak).quantize(_Q6, rounding=ROUND_HALF_UP)
            if dd_pct > max_dd:
                max_dd = dd_pct
        return float(max_dd)

    def sharpe_ratio(self) -> float:
        if len(self._trades) < 2:
            return 0.0
        pnls = [float(t.pnl) for t in self._trades]
        mean = sum(pnls) / len(pnls)
        variance = sum((p - mean) ** 2 for p in pnls) / (len(pnls) - 1)
        std_dev = math.sqrt(variance)
        return 0.0 if std_dev == 0.0 else mean / std_dev

    def avg_hold_bars(self) -> float:
        if not self._trades:
            return 0.0
        return sum(t.close_bar_index - t.bar_index for t in self._trades) / len(self._trades)

    def final_equity(self) -> Decimal:
        return self._equity_curve[-1] if self._equity_curve else self.initial_equity

    def return_pct(self) -> float:
        if self.initial_equity == 0:
            return 0.0
        return float(((self.final_equity() - self.initial_equity) / self.initial_equity).quantize(_Q6, rounding=ROUND_HALF_UP))

    def summary_dict(self) -> dict[str, Any]:
        """Return exact 13 camelCase summary metrics expected by `/api/ai/backtest` and `/fibo`."""
        return {
            "totalTrades": self.total_trades(),
            "wins": self.wins(),
            "losses": self.losses(),
            "winRate": self.win_rate(),
            "profitFactor": self.profit_factor(),
            "netProfit": float(self.net_profit()),
            "totalFees": float(self.total_fees()),
            "sharpeRatio": self.sharpe_ratio(),
            "maxDrawdownPct": self.max_drawdown_pct(),
            "avgHoldBars": self.avg_hold_bars(),
            "avgR": self.avg_r(),
            "returnPct": self.return_pct(),
            "finalEquity": float(self.final_equity()),
        }


# ==================== In-Memory Fill Simulator (`BacktestTradingTools`) ====================


class BacktestTradingTools(TradingOperations):
    """In-memory perpetual futures simulator with 4-point OHLC intraday walk & maker/taker fees.

    - Path walk: `[O, L, H, C]` if `C >= O` else `[O, H, L, C]`
    - Entry-segment clamping for positions opened on the current bar
    - Conservative SL-before-TP within any segment
    - Maker fee (`0.0002`) on LIMIT open & TP close; Taker fee (`0.0005`) + slippage on other opens/exits
    - No funding fees and no maintenance-margin liquidation simulation (exact parity with Java)
    """

    def __init__(
        self,
        initial_balance: Decimal,
        symbol: str,
        config: BacktestConfig | None = None,
    ) -> None:
        self._cfg = config or BacktestConfig()
        self._open_fee_rate = self._cfg.taker_fee_rate
        self._close_fee_rate = self._cfg.taker_fee_rate
        self._maker_fee_rate = self._cfg.maker_fee_rate
        self._exit_slippage = Decimal(str(self._cfg.slippage_bps / 10_000.0))

        self._position_id_seq: int = 0
        self.balance: Decimal = initial_balance
        self.frozen_balance: Decimal = Decimal("0")
        self._open_positions: list[FuturesPositionDTO] = []
        self._closed_trades: list[ClosedTrade] = []
        self._initial_risk_per_unit: dict[int, Decimal | None] = {}
        self._max_favorable_r: dict[int, Decimal] = {}
        self._max_adverse_r: dict[int, Decimal] = {}
        self._open_fee_rate_by_pos: dict[int, Decimal] = {}
        self._open_bar_index_by_pos: dict[int, int] = {}

        self.current_bar_index: int = 0
        self.current_time: datetime = datetime.fromtimestamp(0, tz=UTC).replace(tzinfo=None)
        self.symbol: str = symbol
        self.current_symbol: str = symbol
        self._price_by_symbol: dict[str, Decimal] = {}

    def set_current_symbol(self, sym: str) -> None:
        self.current_symbol = sym

    def set_current_price(self, price: Decimal) -> None:
        self._price_by_symbol[self.current_symbol] = price

    def _get_current_price(self, sym: str | None = None) -> Decimal | None:
        return self._price_by_symbol.get(sym or self.current_symbol)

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
        return self.open_position_with_result(
            side, quantity, leverage, order_type, limit_price, stop_loss_price, take_profit_price, memo
        ).message

    def open_position_with_result(
        self,
        side: str,
        quantity: Decimal,
        leverage: int,
        order_type: str,
        limit_price: Decimal | None,
        stop_loss_price: Decimal | None,
        take_profit_price: Decimal | None,
        memo: str | None,
    ) -> OpenResult:
        if quantity is None or quantity <= 0:
            return OpenResult.from_message("开仓失败: 数量无效")

        is_limit = order_type == "LIMIT"
        price = limit_price if (is_limit and limit_price is not None and limit_price > 0) else self._get_current_price()
        if price is None or price <= 0:
            return OpenResult.from_message("开仓失败: 价格无效")

        open_fee_rate = self._maker_fee_rate if is_limit else self._open_fee_rate
        notional = quantity * price
        margin = (notional / Decimal(str(leverage))).quantize(_Q8, rounding=ROUND_CEILING)
        open_fee = (notional * open_fee_rate).quantize(_Q8, rounding=ROUND_HALF_UP)

        total_cost = margin + open_fee
        if total_cost > self.balance:
            return OpenResult.from_message(
                f"开仓失败: 余额不足 需要{format(total_cost, 'f')} 可用{format(self.balance, 'f')}"
            )

        self.balance -= total_cost
        self.frozen_balance += margin

        self._position_id_seq += 1
        pos_id = self._position_id_seq
        sl_list = (
            [SlTpItem(id=f"sl-{pos_id}", price=stop_loss_price, quantity=quantity)]
            if stop_loss_price is not None and stop_loss_price > 0
            else []
        )
        tp_list = (
            [SlTpItem(id=f"tp-{pos_id}", price=take_profit_price, quantity=quantity)]
            if take_profit_price is not None and take_profit_price > 0
            else []
        )

        pos = FuturesPositionDTO(
            id=pos_id,
            user_id=0,
            symbol=self.current_symbol,
            side=side,
            margin_mode="ISOLATED",
            leverage=leverage,
            quantity=quantity,
            entry_price=price,
            margin=margin,
            funding_fee_total=Decimal("0"),
            stop_losses=sl_list,
            take_profits=tp_list,
            memo=memo,
            status="OPEN",
            created_at=self.current_time,
            updated_at=self.current_time,
        )

        risk = abs(price - stop_loss_price) if (stop_loss_price is not None) else None
        self._initial_risk_per_unit[pos_id] = risk if (risk is not None and risk > 0) else None
        self._max_favorable_r[pos_id] = Decimal("0")
        self._max_adverse_r[pos_id] = Decimal("0")
        self._open_fee_rate_by_pos[pos_id] = open_fee_rate
        self._open_positions.append(pos)

        return OpenResult(True, pos_id, f"开仓成功|posId={pos_id}|price={format(price, 'f')}")

    def close_position(self, position_id: int, quantity: Decimal | None) -> str:
        return self.close_position_with_reason(position_id, quantity, "SIGNAL_CLOSE")

    def close_position_with_reason(self, position_id: int, quantity: Decimal | None, reason: str) -> str:
        pos = self._find_position(position_id)
        if pos is None:
            return f"平仓失败: 仓位不存在 id={position_id}"

        close_qty = quantity if quantity is not None else pos.quantity
        if close_qty > pos.quantity:
            close_qty = pos.quantity

        exit_price = self._get_current_price(pos.symbol)
        assert exit_price is not None
        self._do_close(pos, close_qty, exit_price, self._normalize_exit_reason(reason))
        return f"平仓成功|posId={position_id}"

    def set_stop_loss(self, position_id: int, stop_loss_price: Decimal, quantity: Decimal | None) -> str:
        pos = self._find_position(position_id)
        if pos is None:
            return "修改止损失败: 仓位不存在"
        pos.stop_losses = [SlTpItem(id=f"sl-{position_id}", price=stop_loss_price, quantity=quantity or pos.quantity)]
        return "止损修改成功"

    def set_take_profit(self, position_id: int, take_profit_price: Decimal, quantity: Decimal | None) -> str:
        pos = self._find_position(position_id)
        if pos is None:
            return "修改止盈失败: 仓位不存在"
        pos.take_profits = [SlTpItem(id=f"tp-{position_id}", price=take_profit_price, quantity=quantity or pos.quantity)]
        return "止盈修改成功"

    def mark_open_bar_index(self, bar_index: int) -> None:
        if self._open_positions:
            self._open_bar_index_by_pos[self._open_positions[-1].id] = bar_index

    def tick_bar(
        self,
        open_px: Decimal,
        high_px: Decimal,
        low_px: Decimal,
        close_px: Decimal,
        bar_index: int,
    ) -> None:
        self._price_by_symbol[self.current_symbol] = close_px
        self.current_bar_index = bar_index

        bullish = close_px >= open_px
        path = (open_px, low_px, high_px, close_px) if bullish else (open_px, high_px, low_px, close_px)

        for pos in list(self._open_positions):
            if pos.status != "OPEN" or pos.symbol != self.current_symbol:
                continue
            self._walk_bar_path(pos, path, high_px, low_px)

        for pos in self._open_positions:
            if pos.status != "OPEN" or pos.symbol != self.current_symbol:
                continue
            pos.current_price = close_px
            pos.mark_price = close_px
            pos.unrealized_pnl = self._calc_unrealized_pnl(pos, close_px)

    def _walk_bar_path(
        self,
        pos: FuturesPositionDTO,
        path: tuple[Decimal, Decimal, Decimal, Decimal],
        high: Decimal,
        low: Decimal,
    ) -> None:
        entry = pos.entry_price
        open_bar_idx = self._open_bar_index_by_pos.get(pos.id, 0)
        armed = open_bar_idx != self.current_bar_index or entry < low or entry > high

        for i in range(len(path) - 1):
            p = path[i]
            q = path[i + 1]
            seg_low = min(p, q)
            seg_high = max(p, q)
            if not armed:
                if entry < seg_low or entry > seg_high:
                    continue
                armed = True
                if q >= p:
                    seg_low = entry
                else:
                    seg_high = entry
            self._record_excursion(pos, seg_high, seg_low)
            self._check_sl_tp_trigger(pos, seg_high, seg_low)
            if pos.status != "OPEN":
                return

    def _check_sl_tp_trigger(self, pos: FuturesPositionDTO, high: Decimal, low: Decimal) -> None:
        is_long = pos.side == "LONG"

        # Conservative SL checked BEFORE TP
        if pos.stop_losses:
            sl = pos.stop_losses[0]
            sl_triggered = (low <= sl.price) if is_long else (high >= sl.price)
            if sl_triggered:
                self._do_close(pos, pos.quantity, sl.price, "SL")
                return

        if pos.take_profits:
            tp = pos.take_profits[0]
            tp_triggered = (high >= tp.price) if is_long else (low <= tp.price)
            if tp_triggered:
                self._do_close(pos, pos.quantity, tp.price, "TP")

    def _do_close(
        self,
        pos: FuturesPositionDTO,
        close_qty: Decimal,
        exit_price: Decimal,
        reason: str,
    ) -> None:
        is_long = pos.side == "LONG"
        tp_maker = reason == "TP"
        if not tp_maker:
            exit_price = self._apply_exit_slippage(exit_price, is_long)
        is_full_close = close_qty >= pos.quantity

        close_fee_rate = self._maker_fee_rate if tp_maker else self._close_fee_rate
        notional = close_qty * exit_price
        close_fee = (notional * close_fee_rate).quantize(_Q8, rounding=ROUND_HALF_UP)

        price_diff = (exit_price - pos.entry_price) if is_long else (pos.entry_price - exit_price)
        raw_pnl = price_diff * close_qty

        open_rate = self._open_fee_rate_by_pos.get(pos.id, self._open_fee_rate)
        open_notional = close_qty * pos.entry_price
        open_fee_alloc = (open_notional * open_rate).quantize(_Q8, rounding=ROUND_HALF_UP)
        total_fee = open_fee_alloc + close_fee
        cash_pnl = raw_pnl - close_fee
        net_pnl = raw_pnl - total_fee
        r_multiple = self._calc_r_multiple(pos, exit_price)

        if is_full_close:
            margin_release = pos.margin
        else:
            ratio = (close_qty / pos.quantity).quantize(_Q8, rounding=ROUND_HALF_UP)
            margin_release = (pos.margin * ratio).quantize(_Q8, rounding=ROUND_HALF_UP)

        self.frozen_balance -= margin_release
        self.balance += margin_release + cash_pnl

        self._closed_trades.append(
            ClosedTrade(
                position_id=pos.id,
                symbol=pos.symbol,
                open_bar_index=self._open_bar_index_by_pos.get(pos.id, 0),
                close_bar_index=self.current_bar_index,
                open_time=pos.created_at or self.current_time,
                close_time=self.current_time,
                side=pos.side,
                strategy=pos.memo or "UNKNOWN",
                entry_price=pos.entry_price,
                exit_price=exit_price,
                quantity=close_qty,
                leverage=pos.leverage,
                pnl=net_pnl,
                fee=total_fee,
                r_multiple=r_multiple,
                exit_reason=reason,
                max_favorable_r=self._max_favorable_r.get(pos.id),
                max_adverse_r=self._max_adverse_r.get(pos.id),
            )
        )

        if is_full_close:
            pos.status = "CLOSED"
            pos.closed_price = exit_price
            pos.closed_pnl = net_pnl
            self._open_positions.remove(pos)
            self._initial_risk_per_unit.pop(pos.id, None)
            self._max_favorable_r.pop(pos.id, None)
            self._max_adverse_r.pop(pos.id, None)
            self._open_fee_rate_by_pos.pop(pos.id, None)
            self._open_bar_index_by_pos.pop(pos.id, None)
        else:
            pos.quantity -= close_qty
            pos.margin -= margin_release

    def _apply_exit_slippage(self, price: Decimal, is_long: bool) -> Decimal:
        if self._exit_slippage == 0:
            return price
        if is_long:
            return price * (Decimal("1") - self._exit_slippage)
        return price * (Decimal("1") + self._exit_slippage)

    def _find_position(self, position_id: int | None) -> FuturesPositionDTO | None:
        if position_id is None:
            return None
        return next((p for p in self._open_positions if p.id == position_id), None)

    @staticmethod
    def _calc_unrealized_pnl(pos: FuturesPositionDTO, current_price: Decimal) -> Decimal:
        diff = (current_price - pos.entry_price) if pos.side == "LONG" else (pos.entry_price - current_price)
        return diff * pos.quantity

    def _calc_r_multiple(self, pos: FuturesPositionDTO, exit_price: Decimal) -> Decimal | None:
        risk = self._initial_risk_per_unit.get(pos.id)
        if risk is None or risk <= 0:
            return None
        diff = (exit_price - pos.entry_price) if pos.side == "LONG" else (pos.entry_price - exit_price)
        return (diff / risk).quantize(_Q8, rounding=ROUND_HALF_UP)

    def _record_excursion(self, pos: FuturesPositionDTO, high: Decimal, low: Decimal) -> None:
        risk = self._initial_risk_per_unit.get(pos.id)
        if risk is None or risk <= 0:
            return
        is_long = pos.side == "LONG"
        favorable = (high - pos.entry_price) if is_long else (pos.entry_price - low)
        adverse = (low - pos.entry_price) if is_long else (pos.entry_price - high)
        fav_r = max((favorable / risk).quantize(_Q8, rounding=ROUND_HALF_UP), Decimal("0"))
        adv_r = min((adverse / risk).quantize(_Q8, rounding=ROUND_HALF_UP), Decimal("0"))
        self._max_favorable_r[pos.id] = max(self._max_favorable_r.get(pos.id, Decimal("0")), fav_r)
        self._max_adverse_r[pos.id] = min(self._max_adverse_r.get(pos.id, Decimal("0")), adv_r)

    @staticmethod
    def _normalize_exit_reason(reason: str | None) -> str:
        if not reason or not reason.strip():
            return "SIGNAL_CLOSE"
        trimmed = reason.strip()
        space = trimmed.find(" ")
        return trimmed[:space] if space > 0 else trimmed

    def get_total_equity(self) -> Decimal:
        unrealized = sum(
            (p.unrealized_pnl or Decimal("0") for p in self._open_positions if p.status == "OPEN"),
            Decimal("0"),
        )
        return self.balance + self.frozen_balance + unrealized

    def get_open_positions(self, filter_symbol: str | None = None) -> list[FuturesPositionDTO]:
        return [
            p
            for p in self._open_positions
            if p.status == "OPEN" and (filter_symbol is None or p.symbol == filter_symbol)
        ]

    def get_closed_trades(self) -> list[ClosedTrade]:
        return list(self._closed_trades)


# ==================== Single-Symbol Engine ====================


class StrategyKlineBacktestEngine:
    """Generic single-symbol 5m kline replay backtest engine."""

    def __init__(
        self,
        strategy: TradingStrategySpi,
        symbol: str,
        base_5m: Sequence[KlineBar],
        initial_balance: Decimal = Decimal("100000"),
        leverage: int = 5,
        warmup_bars: int = 0,
        trading_start_ms: int | None = None,
        trading_end_ms: int | None = None,
        config: BacktestConfig | None = None,
    ) -> None:
        self.strategy = strategy
        self.symbol = symbol
        self.base_5m = list(base_5m)
        self.initial_balance = initial_balance
        self.leverage = leverage
        self.warmup_bars = max(0, warmup_bars)
        self.trading_start_ms = trading_start_ms
        self.trading_end_ms = trading_end_ms
        self.config = config or BacktestConfig.from_env()

        self._listener: BacktestListener | None = None
        self._last_leg_fp: str | None = None
        self._emitted_trades: int = 0
        self._fill_epsilon = Decimal(str(self.config.fill_epsilon_bp / 10_000.0))

    def run(self, listener: BacktestListener | None = None) -> BacktestResult:
        self._listener = listener
        self._last_leg_fp = None
        self._emitted_trades = 0

        tools = BacktestTradingTools(self.initial_balance, self.symbol, self.config)
        result = BacktestResult(self.initial_balance)
        view = WindowedMarketView(_WINDOW_MAX_BARS)

        pending: StrategySignal | None = None
        pending_limit: StrategySignal | None = None
        pending_stop: StrategySignal | None = None
        last_bar_open_time = 0

        total = len(self.base_5m)
        for i, bar in enumerate(self.base_5m):
            now_ms = bar.close_time
            if self.trading_end_ms is not None and now_ms >= self.trading_end_ms:
                break
            last_bar_open_time = bar.open_time

            tools.current_time = datetime.fromtimestamp(now_ms / 1000.0, tz=UTC).replace(tzinfo=None)
            tools.current_bar_index = i

            if pending is not None:
                self._open_fill(tools, pending, bar.open, "MARKET", i, view)
                pending = None

            if pending_limit is not None and not tools.get_open_positions(self.symbol) and self._limit_touched(pending_limit, bar):
                fill_type = "MARKET" if self.config.taker_entry else "LIMIT"
                self._open_fill(tools, pending_limit, pending_limit.entry_ref_price, fill_type, i, view)
                pending_limit = None

            if pending_stop is not None and not tools.get_open_positions(self.symbol) and self._stop_touched(pending_stop, bar):
                self._open_fill(tools, pending_stop, self._stop_fill_price(pending_stop, bar), "MARKET", i, view)
                pending_stop = None

            tools.tick_bar(bar.open, bar.high, bar.low, bar.close, i)
            view.append(bar)

            for pos in tools.get_open_positions(self.symbol):
                self.strategy.on_position_bar_closed(self.symbol, pos, view, tools)

            signal = self.strategy.on_bar_closed(self.symbol, view)
            held_limit = pending_limit
            held_stop = pending_stop
            can_trade = (
                self._in_trading_window(now_ms, i)
                and pending is None
                and not tools.get_open_positions(self.symbol)
            )
            if signal is not None:
                self._emit_signal(signal, bar.open_time)
                if signal.order_type == "LIMIT":
                    pending_limit = signal if can_trade else None
                    pending_stop = None
                elif signal.order_type == "STOP":
                    pending_stop = signal if can_trade else None
                    pending_limit = None
                elif can_trade:
                    pending = signal
            else:
                self._last_leg_fp = None
                pending_limit = None
                pending_stop = None

            self._emit_cancel(held_limit, pending_limit, bar.open_time)
            self._emit_cancel(held_stop, pending_stop, bar.open_time)
            self._emit_exits(tools, bar.open_time)

            result.record_equity(tools.get_total_equity())
            if self._listener is not None:
                self._listener.on_bar(i, total)

        self._force_close_all(tools)
        self._emit_exits(tools, last_bar_open_time)
        result.record_equity(tools.get_total_equity())
        self._copy_closed_trades(tools, result)
        return result

    def _emit_signal(self, signal: StrategySignal, bar_time_ms: int) -> None:
        if self._listener is None:
            return
        fp = signal.leg_fingerprint()
        if fp == self._last_leg_fp:
            return
        self._last_leg_fp = fp
        self._listener.on_event(
            "SIGNAL",
            bar_time_ms,
            self._data_map(
                orderType=signal.order_type,
                side=signal.side,
                entryRef=float(signal.entry_ref_price),
                sl=float(signal.stop_loss_price),
                tp=float(signal.take_profit_price) if signal.take_profit_price is not None else None,
                reason=signal.reason,
            ),
        )

    def _emit_cancel(self, held: StrategySignal | None, now: StrategySignal | None, bar_time_ms: int) -> None:
        if self._listener is None or held is None:
            return
        if now is not None and now.leg_fingerprint() == held.leg_fingerprint():
            return
        self._listener.on_event(
            "ORDER_CANCELLED",
            bar_time_ms,
            self._data_map(
                orderType=held.order_type,
                side=held.side,
                entryRef=float(held.entry_ref_price),
            ),
        )

    def _emit_exits(self, tools: BacktestTradingTools, bar_time_ms: int) -> None:
        if self._listener is None:
            return
        all_trades = tools.get_closed_trades()
        while self._emitted_trades < len(all_trades):
            ct = all_trades[self._emitted_trades]
            self._emitted_trades += 1
            self._listener.on_event(
                "EXIT",
                bar_time_ms,
                self._data_map(
                    reason=ct.exit_reason,
                    side=ct.side,
                    entry=float(ct.entry_price),
                    exit=float(ct.exit_price),
                    pnl=float(ct.pnl),
                    rMultiple=float(ct.r_multiple) if ct.r_multiple is not None else None,
                    holdBars=ct.close_bar_index - ct.open_bar_index,
                ),
            )

    def _emit_fill(
        self,
        signal: StrategySignal,
        price: Decimal,
        qty: Decimal,
        lev: int,
        bar_time_ms: int,
    ) -> None:
        if self._listener is None:
            return
        self._listener.on_event(
            "ENTRY_FILL",
            bar_time_ms,
            self._data_map(
                orderType=signal.order_type,
                side=signal.side,
                price=float(price),
                qty=float(qty),
                leverage=lev,
                sl=float(signal.stop_loss_price),
                tp=float(signal.take_profit_price) if signal.take_profit_price is not None else None,
            ),
        )

    def _emit_reject(
        self,
        signal: StrategySignal | None,
        price: Decimal | None,
        reason: str,
        bar_time_ms: int,
    ) -> None:
        if self._listener is None or signal is None:
            return
        self._listener.on_event(
            "ENTRY_REJECTED",
            bar_time_ms,
            self._data_map(
                reason=reason,
                orderType=signal.order_type,
                side=signal.side,
                price=float(price) if price is not None else None,
            ),
        )

    @staticmethod
    def _data_map(**kv: Any) -> dict[str, Any]:
        return {k: v for k, v in kv.items() if v is not None}

    def _in_trading_window(self, now_ms: int, bar_index: int) -> bool:
        return (
            bar_index >= self.warmup_bars
            and (self.trading_start_ms is None or now_ms >= self.trading_start_ms)
            and (self.trading_end_ms is None or now_ms < self.trading_end_ms)
        )

    def _limit_touched(self, signal: StrategySignal, bar: KlineBar) -> bool:
        limit = signal.entry_ref_price
        eps = Decimal("0") if self.config.taker_entry else self._fill_epsilon
        if signal.is_long:
            return bar.low <= limit * (Decimal("1") - eps)
        return bar.high >= limit * (Decimal("1") + eps)

    @staticmethod
    def _stop_touched(signal: StrategySignal, bar: KlineBar) -> bool:
        trigger = signal.entry_ref_price
        return (bar.high >= trigger) if signal.is_long else (bar.low <= trigger)

    @staticmethod
    def _stop_fill_price(signal: StrategySignal, bar: KlineBar) -> Decimal:
        trigger = signal.entry_ref_price
        return max(bar.open, trigger) if signal.is_long else min(bar.open, trigger)

    def _open_fill(
        self,
        tools: BacktestTradingTools,
        signal: StrategySignal,
        fill_price: Decimal,
        order_type: str,
        bar_index: int,
        view: WindowedMarketView,
    ) -> None:
        bar_time_ms = self.base_5m[bar_index].open_time
        if signal is None or fill_price is None or fill_price <= 0:
            self._emit_reject(signal, fill_price, "PRICE_INVALID", bar_time_ms)
            return
        if not self._directional_prices_still_valid(signal, fill_price):
            self._emit_reject(signal, fill_price, "DIRECTIONAL", bar_time_ms)
            return
        if self._gapped_beyond_stop(signal, fill_price):
            self._emit_reject(signal, fill_price, "GAPPED_BEYOND_STOP", bar_time_ms)
            return
        if not self._rr_still_acceptable(signal, fill_price):
            self._emit_reject(signal, fill_price, "RR_TOO_LOW", bar_time_ms)
            return

        policy = self.strategy.risk_policy() or StrategyRiskPolicy.defaults()
        custom_sizing = self.config.margin_pct_of_equity > 0 or self.config.fixed_margin_usdt > 0
        eff_lev = max(1, self.leverage) if custom_sizing else PositionSizer.effective_leverage(self.leverage, policy)
        trade_filter = TradeFilterDefaults.futures(self.symbol)

        if self.config.margin_pct_of_equity > 0:
            quantity = (
                tools.get_total_equity()
                * Decimal(str(self.config.margin_pct_of_equity))
                * Decimal(str(eff_lev))
                / fill_price
            ).quantize(_Q8, rounding=ROUND_DOWN)
        elif self.config.fixed_margin_usdt > 0:
            quantity = (
                Decimal(str(self.config.fixed_margin_usdt)) * Decimal(str(eff_lev)) / fill_price
            ).quantize(_Q8, rounding=ROUND_DOWN)
        else:
            quantity = PositionSizer.risk_sized_qty(
                tools.get_total_equity(),
                fill_price,
                signal.stop_loss_price,
                policy,
                eff_lev,
                trade_filter,
            )

        quantity = PositionSizer.apply_filter(quantity, fill_price, trade_filter)
        if quantity <= 0:
            self._emit_reject(signal, fill_price, "QTY_ZERO", bar_time_ms)
            return

        tools.set_current_price(fill_price)
        opened = tools.open_position_with_result(
            signal.side,
            quantity,
            eff_lev,
            order_type,
            fill_price,
            signal.stop_loss_price,
            signal.take_profit_price,
            signal.strategy_id,
        )
        if opened.success:
            tools.mark_open_bar_index(bar_index)
            self._emit_fill(signal, fill_price, quantity, eff_lev, bar_time_ms)
            self.strategy.on_position_opened(self.symbol, signal, opened.position_id, fill_price, view, tools)
        else:
            self._emit_reject(signal, fill_price, "BALANCE_REJECTED", bar_time_ms)

    @staticmethod
    def _directional_prices_still_valid(signal: StrategySignal, entry: Decimal) -> bool:
        if signal.stop_loss_price is None:
            return False
        stop_valid = (signal.stop_loss_price < entry) if signal.is_long else (signal.stop_loss_price > entry)
        if not stop_valid or signal.take_profit_price is None:
            return stop_valid
        return (signal.take_profit_price > entry) if signal.is_long else (signal.take_profit_price < entry)

    @staticmethod
    def _gapped_beyond_stop(signal: StrategySignal, entry: Decimal) -> bool:
        return (entry <= signal.stop_loss_price) if signal.is_long else (entry >= signal.stop_loss_price)

    def _rr_still_acceptable(self, signal: StrategySignal, entry: Decimal) -> bool:
        if signal.take_profit_price is None:
            return True
        risk = abs(entry - signal.stop_loss_price)
        if risk <= 0:
            return False
        reward = abs(signal.take_profit_price - entry)
        rr = (reward / risk).quantize(_Q4, rounding=ROUND_HALF_UP)
        policy = self.strategy.risk_policy() or StrategyRiskPolicy.defaults()
        return rr >= policy.min_risk_reward

    def _force_close_all(self, tools: BacktestTradingTools) -> None:
        for pos in list(tools.get_open_positions(self.symbol)):
            tools.close_position_with_reason(pos.id, pos.quantity, "FORCE_CLOSE")

    @staticmethod
    def _copy_closed_trades(tools: BacktestTradingTools, result: BacktestResult) -> None:
        for ct in tools.get_closed_trades():
            result.add_trade(
                BacktestTrade(
                    bar_index=ct.open_bar_index,
                    close_bar_index=ct.close_bar_index,
                    open_time=ct.open_time,
                    close_time=ct.close_time,
                    side=ct.side,
                    strategy=ct.strategy,
                    entry_price=ct.entry_price,
                    exit_price=ct.exit_price,
                    quantity=ct.quantity,
                    leverage=ct.leverage,
                    pnl=ct.pnl,
                    fee=ct.fee,
                    r_multiple=ct.r_multiple,
                    exit_reason=ct.exit_reason,
                    max_favorable_r=ct.max_favorable_r,
                    max_adverse_r=ct.max_adverse_r,
                )
            )


# ==================== Multi-Symbol Portfolio Engine (Turtle) ====================


class PortfolioBacktestEngine:
    """Multi-coin Turtle portfolio backtest engine with k-way time merge and shared equity pool."""

    def __init__(
        self,
        symbols: Sequence[str],
        bars_by_symbol: Mapping[str, Sequence[KlineBar]],
        initial_balance: Decimal = Decimal("10000"),
        leverage: int = 20,
        trading_start_ms: int = 0,
        trading_end_ms: int = 2**62,
        params: TurtleParams | None = None,
        config: BacktestConfig | None = None,
    ) -> None:
        if not symbols:
            raise ValueError("symbols must not be empty")
        self.symbols = list(symbols)
        self.bars_by_symbol = {s: list(bars_by_symbol.get(s, ())) for s in self.symbols}
        self.initial_balance = initial_balance
        self.leverage = leverage
        self.trading_start_ms = trading_start_ms
        self.trading_end_ms = trading_end_ms
        self.params = params or TurtleParams.defaults()
        self.config = config or BacktestConfig.from_env()
        self._closed_trades: list[ClosedTrade] = []

    def run(self) -> BacktestResult:
        tools = BacktestTradingTools(self.initial_balance, self.symbols[0], self.config)
        result = BacktestResult(self.initial_balance)

        views = {s: WindowedMarketView(_WINDOW_MAX_BARS) for s in self.symbols}
        strategies: dict[str, TradingStrategySpi] = {s: TurtleStrategy(self.params, [s]) for s in self.symbols}
        pending: dict[str, StrategySignal] = {}
        pending_stops: dict[str, StrategySignal] = {}
        ptr: dict[str, int] = {s: 0 for s in self.symbols}

        while True:
            min_t: int | None = None
            for s in self.symbols:
                p = ptr[s]
                bars = self.bars_by_symbol[s]
                if p < len(bars):
                    ct = bars[p].close_time
                    if min_t is None or ct < min_t:
                        min_t = ct
            if min_t is None or min_t >= self.trading_end_ms:
                break

            for s in self.symbols:
                p = ptr[s]
                bars = self.bars_by_symbol[s]
                if p < len(bars) and bars[p].close_time == min_t:
                    self._process_coin_bar(
                        tools,
                        s,
                        bars[p],
                        p,
                        views[s],
                        strategies[s],
                        pending,
                        pending_stops,
                    )
                    ptr[s] = p + 1

            result.record_equity(tools.get_total_equity())

        for s in self.symbols:
            tools.set_current_symbol(s)
            for pos in list(tools.get_open_positions(s)):
                tools.close_position_with_reason(pos.id, pos.quantity, "FORCE_CLOSE")

        result.record_equity(tools.get_total_equity())
        self._closed_trades = tools.get_closed_trades()
        StrategyKlineBacktestEngine._copy_closed_trades(tools, result)
        return result

    def closed_trades(self) -> list[ClosedTrade]:
        return list(self._closed_trades)

    def _process_coin_bar(
        self,
        tools: BacktestTradingTools,
        symbol: str,
        bar: KlineBar,
        bar_index: int,
        view: WindowedMarketView,
        strategy: TradingStrategySpi,
        pending: dict[str, StrategySignal],
        pending_stops: dict[str, StrategySignal],
    ) -> None:
        now_ms = bar.close_time
        tools.set_current_symbol(symbol)
        tools.current_time = datetime.fromtimestamp(now_ms / 1000.0, tz=UTC).replace(tzinfo=None)

        pend = pending.pop(symbol, None)
        if pend is not None:
            self._open_fill(tools, symbol, pend, bar.open, bar_index, view, strategy)

        stop = pending_stops.get(symbol)
        if stop is not None and not tools.get_open_positions(symbol) and StrategyKlineBacktestEngine._stop_touched(stop, bar):
            fill_px = StrategyKlineBacktestEngine._stop_fill_price(stop, bar)
            self._open_fill(tools, symbol, stop, fill_px, bar_index, view, strategy)
            pending_stops.pop(symbol, None)

        tools.tick_bar(bar.open, bar.high, bar.low, bar.close, bar_index)
        view.append(bar)

        for pos in tools.get_open_positions(symbol):
            strategy.on_position_bar_closed(symbol, pos, view, tools)

        signal = strategy.on_bar_closed(symbol, view)
        can_trade = self.trading_start_ms <= now_ms < self.trading_end_ms and not tools.get_open_positions(symbol)
        if signal is not None and signal.order_type == "STOP":
            if can_trade:
                pending_stops[symbol] = signal
            else:
                pending_stops.pop(symbol, None)
        elif signal is not None and signal.order_type == "MARKET" and can_trade:
            pending[symbol] = signal
        elif signal is None:
            pending_stops.pop(symbol, None)

    def _open_fill(
        self,
        tools: BacktestTradingTools,
        symbol: str,
        signal: StrategySignal,
        fill_price: Decimal,
        bar_index: int,
        view: WindowedMarketView,
        strategy: TradingStrategySpi,
    ) -> None:
        if signal is None or fill_price <= 0:
            return
        if signal.stop_loss_price is None:
            return
        stop_valid = (signal.stop_loss_price < fill_price) if signal.is_long else (signal.stop_loss_price > fill_price)
        if not stop_valid:
            return

        policy = strategy.risk_policy() or StrategyRiskPolicy.defaults()
        eff_lev = PositionSizer.effective_leverage(self.leverage, policy)
        qty = PositionSizer.risk_sized_qty(
            tools.get_total_equity(),
            fill_price,
            signal.stop_loss_price,
            policy,
            eff_lev,
            TradeFilterDefaults.futures(symbol),
        )
        if qty <= 0:
            return

        tools.set_current_price(fill_price)
        opened = tools.open_position_with_result(
            signal.side,
            qty,
            eff_lev,
            "MARKET",
            fill_price,
            signal.stop_loss_price,
            signal.take_profit_price,
            signal.strategy_id,
        )
        if opened.success:
            tools.mark_open_bar_index(bar_index)
            strategy.on_position_opened(symbol, signal, opened.position_id, fill_price, view, tools)


# ==================== Orchestrator ====================


class BacktestSetupException(RuntimeError):
    """Fail-fast parameter/data error carrying an i18n message key + interpolation vars."""

    def __init__(self, msg_key: str, vars: Mapping[str, Any] | None = None) -> None:
        super().__init__(msg_key)
        self.msg_key = msg_key
        self.vars: dict[str, Any] = dict(vars) if vars else {}


@dataclass(frozen=True, slots=True)
class PreparedBacktest:
    strategy: TradingStrategySpi
    bars: list[KlineBar]
    warmup_bars: int


class BacktestOrchestrator:
    """Strategy registry, exact warmup calculator, local DB loader, and strict zero-gap check."""

    STRATEGY_IDS: frozenset[str] = frozenset({"FIBO", "TURTLE", "SQZMOM"})

    def __init__(self, kline_history_store: KlineHistoryStoreProtocol) -> None:
        self.kline_history_store = kline_history_store

    def known_strategy(self, strategy_id: str | None) -> bool:
        return bool(strategy_id and strategy_id in self.STRATEGY_IDS)

    @staticmethod
    def warmup_ms(strategy_id: str) -> int:
        if strategy_id == "FIBO":
            p = FiboParams.defaults()
            leg_warmup = (p.swing_lookback_bars + p.atr_period + 16) * p.swing_tf_millis
            trend_warmup = 201 * 4 * p.swing_tf_millis
            return max(leg_warmup, trend_warmup)  # 723,600,000 ms (201h)
        if strategy_id == "TURTLE":
            p = TurtleParams.defaults()
            return (max(p.entry_lookback, p.atr_period) + 4) * p.decision_tf_millis  # 94 * 4h
        if strategy_id == "SQZMOM":
            p = SqzMomParams.defaults()
            return (2 * p.length + p.squeeze_min_bars + 40) * p.decision_tf_millis  # 86 * 4h
        raise BacktestSetupException("quant.backtest.unknownStrategy", {"id": str(strategy_id)})

    async def prepare(
        self,
        strategy_id: str,
        symbol: str,
        trading_start_ms: int,
        trading_end_ms: int,
    ) -> PreparedBacktest:
        warmup = self.warmup_ms(strategy_id)
        bars = await maybe_await(
            self.kline_history_store.load(symbol, DEFAULT_INTERVAL, trading_start_ms - warmup, trading_end_ms)
        )
        if not any(trading_start_ms <= b.close_time < trading_end_ms for b in bars):
            raise BacktestSetupException("quant.backtest.noKlineInRange", {"symbol": symbol})

        gap = WindowedMarketView.first_base_gap_description(bars)
        if gap is not None:
            raise BacktestSetupException("quant.backtest.klineGap", {"symbol": symbol, "gap": gap})

        warmup_bars = sum(1 for b in bars if b.close_time < trading_start_ms)

        if strategy_id == "FIBO":
            strategy: TradingStrategySpi = FiboRetracementStrategy(FiboParams.defaults(), [symbol])
        elif strategy_id == "TURTLE":
            strategy = TurtleStrategy(TurtleParams.defaults(), [symbol])
        elif strategy_id == "SQZMOM":
            strategy = SqueezeMomentumStrategy(SqzMomParams.defaults(), [symbol])
        else:
            raise BacktestSetupException("quant.backtest.unknownStrategy", {"id": str(strategy_id)})

        return PreparedBacktest(strategy=strategy, bars=bars, warmup_bars=warmup_bars)
