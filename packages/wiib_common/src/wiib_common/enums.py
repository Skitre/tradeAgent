"""Exact port of all domain enums and constants from upstream wiib-common."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class ErrorCode(IntEnum):
    """Business error codes with exact integer values and i18n message keys."""

    msg_key: str

    def __new__(cls, code: int, msg_key: str) -> ErrorCode:
        obj = int.__new__(cls, code)
        obj._value_ = code
        obj.msg_key = msg_key
        return obj

    @property
    def code(self) -> int:
        return int(self.value)

    # General
    SUCCESS = (0, "error.success")
    PARAM_ERROR = (400, "error.paramError")
    UNAUTHORIZED = (401, "error.unauthorized")
    FORBIDDEN = (403, "error.forbidden")
    NOT_FOUND = (404, "error.notFound")
    SYSTEM_ERROR = (500, "error.systemError")

    # Business 1000+
    USER_NOT_FOUND = (1001, "error.userNotFound")
    STOCK_NOT_FOUND = (1002, "error.stockNotFound")
    BALANCE_NOT_ENOUGH = (1003, "error.balanceNotEnough")
    POSITION_NOT_ENOUGH = (1004, "error.positionNotEnough")
    TRADE_QUANTITY_INVALID = (1005, "error.tradeQuantityInvalid")
    MARKET_CLOSED = (1006, "error.marketClosed")
    ORDER_NOT_FOUND = (1007, "error.orderNotFound")
    ORDER_CANNOT_CANCEL = (1008, "error.orderCannotCancel")
    DUPLICATE_REQUEST = (1009, "error.duplicateRequest")
    ORDER_NOT_PENDING = (1010, "error.orderNotPending")
    LIMIT_PRICE_INVALID = (1011, "error.limitPriceInvalid")

    # Concurrency 1100+
    CONCURRENT_UPDATE_FAILED = (1101, "error.concurrentUpdateFailed")
    FROZEN_BALANCE_NOT_ENOUGH = (1102, "error.frozenBalanceNotEnough")
    FROZEN_POSITION_NOT_ENOUGH = (1103, "error.frozenPositionNotEnough")
    ACQUIRE_LOCK_FAILED = (1104, "error.acquireLockFailed")
    ORDER_PROCESSING = (1105, "error.orderProcessing")
    ORDER_IN_FLIGHT = (1106, "error.orderInFlight")

    # Trading limits 1200+
    SLIPPAGE_EXCEEDED = (1202, "error.slippageExceeded")
    RATE_LIMIT_EXCEEDED = (1203, "error.rateLimitExceeded")
    USER_BANKRUPT = (1204, "error.userBankrupt")
    LEVERAGE_ONLY_FOR_MARKET_BUY = (1205, "error.leverageOnlyForMarketBuy")
    LEVERAGE_MULTIPLE_INVALID = (1206, "error.leverageMultipleInvalid")

    # WebSocket 1300+
    WEBSOCKET_CONNECTION_LIMIT = (1301, "error.websocketConnectionLimit")
    WEBSOCKET_AUTH_REQUIRED = (1302, "error.websocketAuthRequired")

    # Crypto 1600+
    CRYPTO_PRICE_UNAVAILABLE = (1601, "error.cryptoPriceUnavailable")
    CRYPTO_SYMBOL_INVALID = (1602, "error.cryptoSymbolInvalid")
    TRADE_STEP_INVALID = (1603, "error.tradeStepInvalid")
    TRADE_MIN_NOTIONAL = (1604, "error.tradeMinNotional")

    # Futures 1750+
    FUTURES_POSITION_NOT_FOUND = (1750, "error.futuresPositionNotFound")
    FUTURES_INSUFFICIENT_BALANCE = (1751, "error.futuresInsufficientBalance")
    FUTURES_INVALID_LEVERAGE = (1752, "error.futuresInvalidLeverage")
    FUTURES_INVALID_QUANTITY = (1753, "error.futuresInvalidQuantity")
    FUTURES_INVALID_STOP_LOSS = (1754, "error.futuresInvalidStopLoss")
    FUTURES_POSITION_CLOSED = (1755, "error.futuresPositionClosed")
    FUTURES_LIQUIDATED = (1756, "error.futuresLiquidated")
    FUTURES_INVALID_TAKE_PROFIT = (1757, "error.futuresInvalidTakeProfit")
    FUTURES_SPLIT_LIMIT = (1758, "error.futuresSplitLimit")
    FUTURES_SYMBOL_NOT_CONFIGURED = (1759, "error.futuresSymbolNotConfigured")
    FUTURES_MARGIN_TOO_LOW = (1760, "error.futuresMarginTooLow")
    FUTURES_CROSS_MARGIN_ADJUST = (1761, "error.futuresCrossMarginAdjust")
    FUTURES_CROSS_AVAILABLE_NOT_ENOUGH = (1762, "error.futuresCrossAvailableNotEnough")
    FUTURES_LEVERAGE_ONLY_UP = (1763, "error.futuresLeverageOnlyUp")
    FUTURES_LEVERAGE_MISMATCH = (1764, "error.futuresLeverageMismatch")
    FUTURES_MARGIN_MODE_CONFLICT = (1765, "error.futuresMarginModeConflict")
    FUTURES_LIQUIDATING = (1766, "error.futuresLiquidating")

    # Prediction 1900+
    PREDICTION_ROUND_LOCKED = (1900, "error.predictionRoundLocked")
    PREDICTION_ROUND_NOT_FOUND = (1901, "error.predictionRoundNotFound")
    PREDICTION_BET_NOT_FOUND = (1902, "error.predictionBetNotFound")
    PREDICTION_PRICE_UNAVAILABLE = (1903, "error.predictionPriceUnavailable")
    PREDICTION_AMOUNT_INVALID = (1904, "error.predictionAmountInvalid")

    # Wallet 1950+
    GAME_BALANCE_NOT_ENOUGH = (1950, "error.gameBalanceNotEnough")
    WALLET_TRANSFER_INVALID = (1951, "error.walletTransferInvalid")

    # Account reset 2000+
    RESET_TOO_FREQUENT = (2001, "error.resetTooFrequent")
    RESET_NOT_ALLOWED = (2002, "error.resetNotAllowed")

    # Comments 2100+
    COMMENT_MUTED = (2101, "error.commentMuted")
    COMMENT_CONTENT_INVALID = (2102, "error.commentContentInvalid")
    COMMENT_TOO_FREQUENT = (2103, "error.commentTooFrequent")
    COMMENT_NOT_FOUND = (2104, "error.commentNotFound")
    COMMENT_ALREADY_VOTED = (2105, "error.commentAlreadyVoted")

    # Workbench / AI 2200+
    LLM_CONFIG_MISSING = (2201, "error.llmConfigMissing")
    LLM_CONFIG_INVALID = (2202, "error.llmConfigInvalid")
    CHAT_ALREADY_RUNNING = (2203, "error.chatAlreadyRunning")
    CHAT_CAPACITY_FULL = (2204, "error.chatCapacityFull")
    REPLAY_AI_BUSY = (2205, "error.replayAiBusy")
    CHAT_REGENERATE_UNAVAILABLE = (2206, "error.chatRegenerateUnavailable")
    CHAT_MESSAGE_TOO_LONG = (2207, "error.chatMessageTooLong")
    CHAT_NOTHING_PENDING = (2208, "error.chatNothingPending")
    PROMPT_GEN_NO_SESSION = (2209, "error.promptGenNoSession")
    PROMPT_GEN_VERSION_NOT_FOUND = (2210, "error.promptGenVersionNotFound")
    PROMPT_GEN_RUNNING = (2211, "error.promptGenRunning")
    CHAT_SERVICE_UPDATING = (2212, "error.chatServiceUpdating")

    @classmethod
    def of(cls, code: int) -> ErrorCode | None:
        """Reverse-lookup ErrorCode by integer code; returns None if unknown."""
        try:
            return cls(code)
        except ValueError:
            return None


class LedgerWallet(StrEnum):
    """All 6 ledger wallet dimensions matching user_ledger.wallet."""

    BALANCE = "BALANCE"
    FROZEN = "FROZEN"
    GAME = "GAME"
    LOAN_PRINCIPAL = "LOAN_PRINCIPAL"
    LOAN_INTEREST = "LOAN_INTEREST"
    POSITION_MARGIN = "POSITION_MARGIN"


class LedgerBizType(StrEnum):
    """All 45 ledger business types matching user_ledger.biz_type."""

    label: str

    def __new__(cls, value: str, label: str) -> LedgerBizType:
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj.label = label
        return obj

    # Futures (17)
    FUTURES_OPEN_MARGIN = ("FUTURES_OPEN_MARGIN", "合约开仓保证金")
    FUTURES_OPEN_FEE = ("FUTURES_OPEN_FEE", "合约开仓手续费")
    FUTURES_CLOSE_SETTLE = ("FUTURES_CLOSE_SETTLE", "合约平仓结算")
    FUTURES_CLOSE_FEE = ("FUTURES_CLOSE_FEE", "合约平仓手续费")
    FUTURES_LIMIT_FREEZE = ("FUTURES_LIMIT_FREEZE", "合约限价单冻结")
    FUTURES_LIMIT_UNFREEZE = ("FUTURES_LIMIT_UNFREEZE", "合约撤单解冻")
    FUTURES_LIMIT_DEDUCT = ("FUTURES_LIMIT_DEDUCT", "合约限价单成交")
    FUTURES_LIMIT_REFUND = ("FUTURES_LIMIT_REFUND", "合约限价单退差额")
    FUTURES_ADD_MARGIN = ("FUTURES_ADD_MARGIN", "合约追加保证金")
    FUTURES_REDUCE_MARGIN = ("FUTURES_REDUCE_MARGIN", "合约减少保证金")
    FUTURES_LEVERAGE_RELEASE = ("FUTURES_LEVERAGE_RELEASE", "合约调杠杆释放")
    FUTURES_LIQUIDATION_RETURN = ("FUTURES_LIQUIDATION_RETURN", "合约强平返还")
    FUNDING_FEE_PAY = ("FUNDING_FEE_PAY", "资金费支出")
    FUNDING_FEE_RECV = ("FUNDING_FEE_RECV", "资金费收入")
    FUNDING_FEE_FROM_MARGIN = ("FUNDING_FEE_FROM_MARGIN", "资金费扣保证金")
    CROSS_SETTLE = ("CROSS_SETTLE", "全仓结算")
    CROSS_LIQUIDATION = ("CROSS_LIQUIDATION", "全仓强平结算")

    # Spot / bStock (8)
    SPOT_BUY = ("SPOT_BUY", "现货买入")
    SPOT_BUY_LEVERAGE = ("SPOT_BUY_LEVERAGE", "现货杠杆买入")
    SPOT_LIMIT_FREEZE = ("SPOT_LIMIT_FREEZE", "现货限价单冻结")
    SPOT_LIMIT_UNFREEZE = ("SPOT_LIMIT_UNFREEZE", "现货撤单解冻")
    SPOT_LIMIT_DEDUCT = ("SPOT_LIMIT_DEDUCT", "现货限价单成交")
    SPOT_LIMIT_REFUND = ("SPOT_LIMIT_REFUND", "现货限价单退差额")
    SPOT_SETTLE = ("SPOT_SETTLE", "现货卖出到账")
    BSTOCK_SETTLE = ("BSTOCK_SETTLE", "B股结算到账")

    # Games (9)
    MINES_BET = ("MINES_BET", "扫雷下注")
    MINES_CASHOUT = ("MINES_CASHOUT", "扫雷兑现")
    POKER_BET = ("POKER_BET", "视频扑克下注")
    POKER_PAYOUT = ("POKER_PAYOUT", "视频扑克派彩")
    PREDICTION_BUY = ("PREDICTION_BUY", "预测市场买入")
    PREDICTION_SELL = ("PREDICTION_SELL", "预测市场卖出")
    PREDICTION_SETTLE = ("PREDICTION_SETTLE", "预测市场结算")
    PREDICTION_REFUND = ("PREDICTION_REFUND", "预测市场退款")
    BLACKJACK_CONVERT = ("BLACKJACK_CONVERT", "21点积分转出")

    # Wallet Transfer (2)
    WALLET_TRANSFER_OUT = ("WALLET_TRANSFER_OUT", "划转转出")
    WALLET_TRANSFER_IN = ("WALLET_TRANSFER_IN", "划转转入")

    # Margin (5)
    MARGIN_LOAN = ("MARGIN_LOAN", "杠杆借款")
    MARGIN_INTEREST_ACCRUE = ("MARGIN_INTEREST_ACCRUE", "杠杆计息")
    MARGIN_REPAY_INTEREST = ("MARGIN_REPAY_INTEREST", "杠杆还息")
    MARGIN_REPAY_PRINCIPAL = ("MARGIN_REPAY_PRINCIPAL", "杠杆还本")
    CASH_INFLOW_CREDIT = ("CASH_INFLOW_CREDIT", "结算入余额")

    # Other (4)
    INITIAL_GRANT = ("INITIAL_GRANT", "初始资金")
    BANKRUPT_CLEAR = ("BANKRUPT_CLEAR", "爆仓清零")
    BANKRUPT_RESET = ("BANKRUPT_RESET", "破产恢复")
    UNKNOWN = ("UNKNOWN", "未分类")

    @property
    def group(self) -> str:
        """UI dropdown filter category matching LedgerBizType.getGroup()."""
        n = self.value
        if n.startswith(("FUTURES_", "FUNDING_", "CROSS_")):
            return "合约"
        if n.startswith(("SPOT_", "BSTOCK_")):
            return "现货"
        if n.startswith(("MINES_", "POKER_", "PREDICTION_", "BLACKJACK_")):
            return "游戏"
        if n.startswith("WALLET_TRANSFER_"):
            return "划转"
        if n.startswith(("MARGIN_", "CASH_")):
            return "杠杆"
        return "其它"

    def to_option(self) -> dict[str, str]:
        return {"name": self.value, "label": self.label, "group": self.group}


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class FuturesOrderSide(StrEnum):
    OPEN_LONG = "OPEN_LONG"
    OPEN_SHORT = "OPEN_SHORT"
    CLOSE_LONG = "CLOSE_LONG"
    CLOSE_SHORT = "CLOSE_SHORT"
    INCREASE_LONG = "INCREASE_LONG"
    INCREASE_SHORT = "INCREASE_SHORT"


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class OrderStatus(StrEnum):
    PENDING = "PENDING"
    TRIGGERED = "TRIGGERED"
    PROCESSING = "PROCESSING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    LIQUIDATED = "LIQUIDATED"
    STOP_LOSS = "STOP_LOSS"
    TAKE_PROFIT = "TAKE_PROFIT"
    EXPIRED = "EXPIRED"


class MarginMode(StrEnum):
    ISOLATED = "ISOLATED"
    CROSS = "CROSS"


class PositionSide(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"


class PositionStatus(StrEnum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    LIQUIDATED = "LIQUIDATED"


class PredictionOutcome(StrEnum):
    UP = "UP"
    DOWN = "DOWN"
    VOID = "VOID"
    DRAW = "DRAW"


class PredictionBetStatus(StrEnum):
    ACTIVE = "ACTIVE"
    WON = "WON"
    LOST = "LOST"
    DRAW = "DRAW"
    SOLD = "SOLD"
    CANCELLED = "CANCELLED"


class AgentLang(StrEnum):
    ZH = "zh"
    EN = "en"

    @classmethod
    def find(cls, code: str | None) -> AgentLang | None:
        if code is None:
            return None
        normalized = code.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        return None

    @classmethod
    def of(cls, code: str | None) -> AgentLang:
        return cls.find(code) or cls.ZH


class ApiProtocol(StrEnum):
    OPENAI = "openai"
    RESPONSES = "responses"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"

    @classmethod
    def normalize(cls, protocol: str | None) -> str:
        if protocol is None or not protocol.strip():
            return cls.OPENAI.value
        return protocol.strip().lower()

    @classmethod
    def is_valid(cls, protocol: str | None) -> bool:
        return cls.normalize(protocol) in {m.value for m in cls}

    @classmethod
    def supports_server_search(cls, protocol: str | None) -> bool:
        return cls.normalize(protocol) in {cls.RESPONSES.value, cls.ANTHROPIC.value, cls.GEMINI.value}


class KlineInterval(StrEnum):
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"


class StreamStatus(StrEnum):
    CONNECTED = "CONNECTED"
    CONNECTING = "CONNECTING"
    RECONNECTING = "RECONNECTING"
    DISCONNECTED = "DISCONNECTED"
    IDLE = "IDLE"


class AiFunctions:
    """Platform-owned LLM function assignment keys (ai_model_assignment.function_name)."""

    NEWS_TRANSLATION = "news-translation"
    NEWS_TRANSLATION_FALLBACK = "news-translation-fallback"
