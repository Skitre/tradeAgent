"""Shared Pydantic v2 camelCase schemas, Result/PageResult envelopes, and domain DTOs."""

from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal
from typing import Any, ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    computed_field,
    field_serializer,
)
from pydantic.alias_generators import to_camel

from wiib_common.enums import LedgerBizType, LedgerWallet, StreamStatus


def _decimal_to_json_number(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value) if value.is_finite() else None
    if isinstance(value, list):
        return [_decimal_to_json_number(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_decimal_to_json_number(item) for item in value)
    if isinstance(value, dict):
        return {k: _decimal_to_json_number(v) for k, v in value.items()}
    return value


class CamelModel(BaseModel):
    """Base Pydantic v2 model with camelCase JSON aliases and Spring-compatible Decimal/datetime serialization."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        from_attributes=True,
        serialize_by_alias=True,
    )

    @field_serializer("*", mode="wrap", check_fields=False)
    def _serialize_decimals_for_json(
        self,
        value: Any,
        handler: SerializerFunctionWrapHandler,
        info: SerializationInfo,
    ) -> Any:
        if info.mode == "json":
            if isinstance(value, Decimal):
                return float(value) if value.is_finite() else None
            if isinstance(value, list) and any(isinstance(v, Decimal) for v in value):
                return [_decimal_to_json_number(v) for v in value]
            if isinstance(value, dict) and any(isinstance(v, Decimal) for v in value.values()):
                return {k: _decimal_to_json_number(v) for k, v in value.items()}
        return handler(value)

    def to_camel_dict(self, *, exclude_none: bool = False) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True, exclude_none=exclude_none)

    def to_camel_json(self, *, exclude_none: bool = False) -> str:
        return self.model_dump_json(by_alias=True, exclude_none=exclude_none)


class Result[T](CamelModel):
    """Standard REST envelope matching com.mawai.wiibcommon.util.Result<T>."""

    code: int = 0
    msg: str | None = None
    data: T | None = None

    @classmethod
    def ok(cls, data: T | None = None) -> Result[T]:
        return cls(code=0, msg=None, data=data)

    @classmethod
    def fail(cls, code: int, msg: str) -> Result[Any]:
        return cls(code=int(code), msg=msg, data=None)


class PageResult[T](CamelModel):
    """MyBatis-Plus IPage<T> compatible pagination envelope."""

    records: list[T] = Field(default_factory=list)
    total: int = 0
    size: int = 20
    current: int = 1
    pages: int = 0

    @classmethod
    def of(cls, records: list[T], total: int, current: int, size: int) -> PageResult[T]:
        pages = math.ceil(total / size) if size > 0 and total > 0 else 0
        return cls(records=records, total=total, size=size, current=current, pages=pages)


# ==================== User, Wallet, Asset, Ranking, Social ====================


class UserDTO(CamelModel):
    id: int
    username: str
    avatar: str | None = None
    balance: Decimal = Decimal("0")
    frozen_balance: Decimal = Decimal("0")
    game_balance: Decimal = Decimal("0")
    position_market_value: Decimal = Decimal("0")
    margin_loan_principal: Decimal = Decimal("0")
    margin_interest_accrued: Decimal = Decimal("0")
    bankrupt: bool = False
    bankrupt_count: int = 0
    bankrupt_reset_date: date | None = None
    total_assets: Decimal = Decimal("0")
    profit: Decimal = Decimal("0")
    profit_pct: Decimal = Decimal("0")


class BStockDTO(CamelModel):
    id: int | None = None
    symbol: str
    ticker: str
    name: str
    name_en: str | None = None
    industry: str | None = None
    description: str | None = None
    ceo: str | None = None
    homepage: str | None = None
    market_cap: Decimal | None = None
    pe_ratio: Decimal | None = None
    dividend_yield: Decimal | None = None
    multiplier: Decimal | None = None
    week52_high: Decimal | None = None
    week52_low: Decimal | None = None
    # Live quote fields
    price: Decimal | None = None
    change_pct: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None
    volume: Decimal | None = None


class AssetSnapshotDTO(CamelModel):
    date: date
    total_assets: Decimal = Decimal("0")
    profit: Decimal = Decimal("0")
    profit_pct: Decimal = Decimal("0")
    bstock_profit: Decimal = Decimal("0")
    crypto_profit: Decimal = Decimal("0")
    commodity_profit: Decimal = Decimal("0")
    prediction_profit: Decimal = Decimal("0")
    daily_profit: Decimal | None = None
    daily_profit_pct: Decimal | None = None
    daily_bstock_profit: Decimal | None = None
    daily_crypto_profit: Decimal | None = None
    daily_commodity_profit: Decimal | None = None
    daily_prediction_profit: Decimal | None = None


class CategoryAveragesDTO(CamelModel):
    bstock_profit: Decimal = Decimal("0")
    crypto_profit: Decimal = Decimal("0")
    commodity_profit: Decimal = Decimal("0")
    prediction_profit: Decimal = Decimal("0")


class RankingDTO(CamelModel):
    rank: int | None = None
    user_id: int
    username: str
    avatar: str | None = None
    total_assets: Decimal = Decimal("0")
    profit_pct: Decimal = Decimal("0")
    trading_profit: Decimal = Decimal("0")
    balance_wallet: Decimal = Decimal("0")
    game_wallet: Decimal = Decimal("0")


class NotificationDTO(CamelModel):
    id: int
    type: int
    comment_id: int | None = None
    actor_id: int | None = None
    actor_name: str | None = None
    symbol: str | None = None
    side: str | None = None
    quantity: Decimal | None = None
    price: Decimal | None = None
    pnl: Decimal | None = None
    is_read: bool = False
    created_at: datetime | None = None


class NewsEventItem(CamelModel):
    id: int
    title: str
    content: str | None = None
    title_en: str | None = None
    content_en: str | None = None
    url: str | None = None
    published_at: int


class WalletTransferRequest(CamelModel):
    TO_GAME: ClassVar[str] = "TO_GAME"
    TO_BALANCE: ClassVar[str] = "TO_BALANCE"

    direction: str
    amount: Decimal


class WorkbenchSessionRow(CamelModel):
    session_id: str
    title: str | None = None
    message_count: int = 0
    last_at: datetime | None = None


# ==================== Spot & bStock Orders / Positions ====================


class CryptoOrderRequest(CamelModel):
    symbol: str
    quantity: Decimal
    order_type: str
    limit_price: Decimal | None = None
    leverage_multiple: int | None = None


class CryptoOrderResponse(CamelModel):
    order_id: int
    symbol: str
    order_side: str
    order_type: str
    quantity: Decimal
    leverage: int = 1
    limit_price: Decimal | None = None
    filled_price: Decimal | None = None
    filled_amount: Decimal | None = None
    commission: Decimal | None = None
    trigger_price: Decimal | None = None
    triggered_at: datetime | None = None
    status: str
    created_at: datetime | None = None


class CryptoPositionDTO(CamelModel):
    id: int
    user_id: int | None = None
    symbol: str
    quantity: Decimal = Decimal("0")
    frozen_quantity: Decimal = Decimal("0")
    avg_cost: Decimal = Decimal("0")
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @computed_field(alias="totalQuantity")
    @property
    def total_quantity(self) -> Decimal:
        return self.quantity + self.frozen_quantity


# ==================== Perpetual Futures ====================


class SlTpItem(CamelModel):
    """SL/TP level entry stored in JSONB on futures_position and futures_order."""

    id: str | None = None
    price: Decimal
    quantity: Decimal | None = None
    created_at: int | None = None


class FuturesOpenRequest(CamelModel):
    symbol: str
    side: str
    margin_mode: str | None = None
    quantity: Decimal
    leverage: int
    order_type: str
    limit_price: Decimal | None = None
    memo: str | None = None
    client_request_id: str | None = None
    group_id: str | None = None
    stop_losses: list[SlTpItem] | None = None
    take_profits: list[SlTpItem] | None = None


class FuturesCloseRequest(CamelModel):
    position_id: int
    quantity: Decimal
    order_type: str
    limit_price: Decimal | None = None
    client_request_id: str | None = None


class FuturesAddMarginRequest(CamelModel):
    position_id: int
    amount: Decimal


class FuturesReduceMarginRequest(CamelModel):
    position_id: int
    amount: Decimal


class FuturesAdjustLeverageRequest(CamelModel):
    symbol: str
    leverage: int


class FuturesStopLossRequest(CamelModel):
    position_id: int
    stop_losses: list[SlTpItem]


class FuturesTakeProfitRequest(CamelModel):
    position_id: int
    take_profits: list[SlTpItem]


class FuturesOrderProtectionRequest(CamelModel):
    stop_losses: list[SlTpItem] | None = None
    take_profits: list[SlTpItem] | None = None


class FuturesOrderResponse(CamelModel):
    order_id: int
    user_id: int | None = None
    position_id: int | None = None
    symbol: str
    order_side: str
    order_type: str
    margin_mode: str | None = None
    quantity: Decimal
    leverage: int
    limit_price: Decimal | None = None
    frozen_amount: Decimal | None = None
    filled_price: Decimal | None = None
    filled_amount: Decimal | None = None
    margin_amount: Decimal | None = None
    commission: Decimal | None = None
    liquidation_fee: Decimal | None = None
    realized_pnl: Decimal | None = None
    status: str
    created_at: datetime | None = None
    updated_at: datetime | None = None
    group_id: str | None = None
    cancel_reason: str | None = None
    stop_losses: list[SlTpItem] | None = None
    take_profits: list[SlTpItem] | None = None
    is_ai_trader: bool | None = None


class FuturesPositionDTO(CamelModel):
    id: int
    user_id: int
    symbol: str
    side: str
    margin_mode: str = "ISOLATED"
    leverage: int
    quantity: Decimal
    opened_quantity: Decimal | None = None
    entry_price: Decimal
    margin: Decimal
    funding_fee_total: Decimal = Decimal("0")
    stop_losses: list[SlTpItem] | None = None
    take_profits: list[SlTpItem] | None = None
    memo: str | None = None
    status: str
    closed_price: Decimal | None = None
    closed_pnl: Decimal | None = None
    closed_by: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # Computed live metrics
    realized_pnl: Decimal | None = None
    current_price: Decimal | None = None
    mark_price: Decimal | None = None
    position_value: Decimal | None = None
    unrealized_pnl: Decimal | None = None
    unrealized_pnl_pct: Decimal | None = None
    effective_margin: Decimal | None = None
    maintenance_margin: Decimal | None = None
    liquidation_price: Decimal | None = None
    funding_fee_per_cycle: Decimal | None = None


class FuturesBracketDTO(CamelModel):
    tier: int
    notional_floor: Decimal
    notional_cap: Decimal
    max_leverage: int
    mmr: Decimal
    maint_amount: Decimal


class PositionFillDTO(CamelModel):
    position_id: int
    order_id: int
    order_side: str
    order_type: str
    status: str
    quantity: Decimal
    price: Decimal
    amount: Decimal
    commission: Decimal
    liquidation_fee: Decimal | None = None
    realized_pnl: Decimal | None = None
    filled_at: datetime | None = None


class PositionHistoryDTO(CamelModel):
    id: int
    symbol: str
    side: str
    margin_mode: str
    leverage: int
    status: str
    memo: str | None = None
    entry_price: Decimal
    closed_qty: Decimal
    close_amount: Decimal
    close_avg_price: Decimal | None = None
    invested_margin: Decimal
    commission: Decimal
    liquidation_fee: Decimal = Decimal("0")
    funding_fee_total: Decimal = Decimal("0")
    realized_pnl: Decimal
    roi_pct: Decimal | None = None
    opened_at: datetime | None = None
    closed_at: datetime | None = None
    fills: list[PositionFillDTO] = Field(default_factory=list)


# ==================== Prediction Market ====================


class PredictionBuyRequest(CamelModel):
    side: str
    amount: Decimal


class PredictionRoundResponse(CamelModel):
    id: int | None = None
    window_start: int
    start_price: Decimal | None = None
    end_price: Decimal | None = None
    outcome: str | None = None
    status: str
    remaining_seconds: int = 0
    server_time_ms: int | None = None
    official_now_time_ms: int | None = None
    official_start_time_ms: int | None = None
    official_end_time_ms: int | None = None


class PredictionBetDTO(CamelModel):
    id: int
    round_id: int
    window_start: int | None = None
    side: str
    contracts: Decimal
    cost: Decimal
    avg_price: Decimal
    payout: Decimal | None = None
    current_value: Decimal | None = None
    status: str
    created_at: datetime | None = None


PredictionBetResponse = PredictionBetDTO


class PredictionPnlResponse(CamelModel):
    total_bets: int = 0
    active_bets: int = 0
    won_bets: int = 0
    lost_bets: int = 0
    total_cost: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    active_cost: Decimal = Decimal("0")
    active_value: Decimal = Decimal("0")
    total_pnl: Decimal = Decimal("0")
    win_rate: Decimal = Decimal("0")


class PredictionBetLiveResponse(CamelModel):
    username: str
    avatar: str | None = None
    side: str
    amount: Decimal
    created_at: datetime | None = None


# ==================== Ledger & Events ====================


class UserLedgerDTO(CamelModel):
    id: int
    user_id: int
    wallet: LedgerWallet
    biz_type: LedgerBizType
    delta: Decimal
    balance_after: Decimal
    fee: Decimal | None = None
    ref_type: str | None = None
    ref_id: int | None = None
    symbol: str | None = None
    remark: str | None = None
    created_at: datetime | None = None

    @computed_field(alias="bizTypeLabel")
    @property
    def biz_type_label(self) -> str:
        return self.biz_type.label


class TradeEvent(CamelModel):
    """sim -> agent position lifecycle event written to Redis Stream 'stream:trade-event'."""

    STREAM: ClassVar[str] = "stream:trade-event"
    STOP_LOSS: ClassVar[str] = "STOP_LOSS"
    TAKE_PROFIT: ClassVar[str] = "TAKE_PROFIT"
    LIQUIDATION: ClassVar[str] = "LIQUIDATION"
    CROSS_LIQUIDATION: ClassVar[str] = "CROSS_LIQUIDATION"
    LIMIT_FILLED: ClassVar[str] = "LIMIT_FILLED"

    type: str
    user_id: int
    position_id: int | None = None
    order_id: int | None = None
    symbol: str | None = None
    side: str | None = None
    quantity: Decimal | None = None
    price: Decimal | None = None
    pnl: Decimal | None = None
    at: int


# ==================== Stream Health & Process Metrics ====================


class StreamHealthItem(CamelModel):
    name: str
    status: StreamStatus
    last_message_at: int = 0
    reconnect_attempt: int = 0


class StreamHealthSnapshot(CamelModel):
    version: int
    streams: list[StreamHealthItem] = Field(default_factory=list)


class MemoryUsageLite(CamelModel):
    used: int
    committed: int
    max: int


class ThreadMetricsLite(CamelModel):
    current: int
    peak: int
    daemon: int


class GcMetricLite(CamelModel):
    name: str
    count: int
    time_ms: int = 0


class ProcessMetricsLite(CamelModel):
    """Matches upstream JvmMetrics.collectLite() shape: {heap, nonHeap, thread, gc, cpuPct, uptimeSec}."""

    heap: MemoryUsageLite
    non_heap: MemoryUsageLite
    thread: ThreadMetricsLite
    gc: list[GcMetricLite] = Field(default_factory=list)
    cpu_pct: int = 0
    uptime_sec: int = 0
