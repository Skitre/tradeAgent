"""Shared trading symbols, trade filters, fee calculators, stream constants, and Decimal rounding."""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_DOWN, ROUND_HALF_UP, Decimal

from wiib_common.schemas import CamelModel

# ==================== Symbol Sets (exact parity with BinanceProperties & QuantConstants) ====================

CRYPTO_SPOT_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "DOGEUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "ZECUSDT",
)

BSTOCK_SYMBOLS: tuple[str, ...] = (
    "NVDABUSDT",
    "TSLABUSDT",
    "MUBUSDT",
    "SNDKBUSDT",
    "CRCLBUSDT",
    "MSTRBUSDT",
    "AMDBUSDT",
    "SPCXBUSDT",
    "QQQBUSDT",
    "SOXLBUSDT",
)

COMMODITY_SYMBOLS: tuple[str, ...] = (
    "XAUUSDT",
    "CLUSDT",
)

TRADFI_SYMBOLS: tuple[str, ...] = (
    "SNDKUSDT",
    "SOXLUSDT",
    "SKHYNIXUSDT",
    "MUUSDT",
    "KORUUSDT",
    "SPCXUSDT",
)

CRYPTO_FUTURES_ONLY_SYMBOLS: tuple[str, ...] = ("HYPEUSDT",)

NON_CRYPTO_FUTURES_SYMBOLS: tuple[str, ...] = COMMODITY_SYMBOLS + TRADFI_SYMBOLS
FUTURES_ONLY_SYMBOLS: tuple[str, ...] = NON_CRYPTO_FUTURES_SYMBOLS + CRYPTO_FUTURES_ONLY_SYMBOLS
ALL_SPOT_SYMBOLS: tuple[str, ...] = CRYPTO_SPOT_SYMBOLS + BSTOCK_SYMBOLS
ALL_FUTURES_SYMBOLS: tuple[str, ...] = CRYPTO_SPOT_SYMBOLS + FUTURES_ONLY_SYMBOLS
ALL_CRYPTO_SYMBOLS: tuple[str, ...] = CRYPTO_SPOT_SYMBOLS + CRYPTO_FUTURES_ONLY_SYMBOLS

# QuantConstants.WATCH_SYMBOLS (FIBO basket & narrative verification)
WATCH_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
QUANT_ALLOWED_SYMBOLS: frozenset[str] = frozenset(("BTCUSDT", "ETHUSDT", "DOGEUSDT"))

CRYPTO_SPOT_SET: frozenset[str] = frozenset(CRYPTO_SPOT_SYMBOLS)
BSTOCK_SET: frozenset[str] = frozenset(BSTOCK_SYMBOLS)
COMMODITY_SET: frozenset[str] = frozenset(COMMODITY_SYMBOLS)
TRADFI_SET: frozenset[str] = frozenset(TRADFI_SYMBOLS)
ALL_SPOT_SET: frozenset[str] = frozenset(ALL_SPOT_SYMBOLS)
ALL_FUTURES_SET: frozenset[str] = frozenset(ALL_FUTURES_SYMBOLS)
ALL_CRYPTO_SET: frozenset[str] = frozenset(ALL_CRYPTO_SYMBOLS)


def normalize_symbol(symbol: str | None) -> str:
    """Strict symbol normalizer for QuantConstants.ALLOWED_SYMBOLS (BTC/ETH/DOGE)."""
    if symbol is None or not symbol.strip():
        return "BTCUSDT"
    s = symbol.strip().upper()
    if s.endswith(("USDT", "USDC")):
        s = s[:-4]
    if not s:
        return "BTCUSDT"
    normalized = f"{s}USDT"
    if normalized not in QUANT_ALLOWED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {symbol}; only BTC, ETH, DOGE allowed")
    return normalized


def normalize_symbol_lenient(symbol: str | None) -> str:
    """Lenient normalizer: strip + uppercase, defaulting empty to BTCUSDT."""
    if symbol is None or not symbol.strip():
        return "BTCUSDT"
    return symbol.strip().upper()


# ==================== Redis Stream & Channel Contracts ====================


class MarketStreamChannels:
    """Inter-process Redis Pub/Sub & Stream channel contract (feed -> sim / quant / agent)."""

    PRICE = "feed:price"
    FUTURES_TRADES_PREFIX = "market:orderflow:"
    SPOT_TRADES_PREFIX = "market:spot-trade:"
    TRADE_TS = "ts"
    TRADE_PRICE = "p"
    TRADE_QTY = "q"
    TRADE_BUYER_MAKER = "bm"
    TRADE_RECEIVED_AT = "rt"
    KLINE_CLOSED_STREAM = "stream:kline:closed"


class PredictionStreamChannels:
    """Prediction round FIFO Stream contract (feed -> sim)."""

    ROUND_STREAM = "stream:prediction:round"
    GROUP = "sim"


# ==================== Decimal Rounding Helpers ====================

_Q2 = Decimal("0.01")
_Q4 = Decimal("0.0001")
_Q8 = Decimal("0.00000001")


def to_decimal(value: Decimal | int | float | str) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def round2(value: Decimal | int | float | str) -> Decimal:
    return to_decimal(value).quantize(_Q2, rounding=ROUND_HALF_UP)


def round4(value: Decimal | int | float | str) -> Decimal:
    return to_decimal(value).quantize(_Q4, rounding=ROUND_HALF_UP)


def round8(value: Decimal | int | float | str) -> Decimal:
    return to_decimal(value).quantize(_Q8, rounding=ROUND_HALF_UP)


def round2_ceil(value: Decimal | int | float | str) -> Decimal:
    return to_decimal(value).quantize(_Q2, rounding=ROUND_CEILING)


def round4_down(value: Decimal | int | float | str) -> Decimal:
    return to_decimal(value).quantize(_Q4, rounding=ROUND_DOWN)


# ==================== Trade Filters & Fee Rates ====================


class TradeFilter(CamelModel):
    """Per-symbol quantity step, minimum quantity, and minimum notional (USDT)."""

    step_size: Decimal
    min_qty: Decimal
    min_notional: Decimal


def _f(step: str, min_notional: str) -> TradeFilter:
    s = Decimal(step)
    return TradeFilter(step_size=s, min_qty=s, min_notional=Decimal(min_notional))


class TradeFilterDefaults:
    """Binance LOT_SIZE & MIN_NOTIONAL fallback filters + liquidation fee table."""

    FUTURES: dict[str, TradeFilter] = {
        "BTCUSDT": _f("0.001", "50"),
        "ETHUSDT": _f("0.001", "20"),
        "DOGEUSDT": _f("1", "5"),
        "SOLUSDT": _f("0.01", "5"),
        "XRPUSDT": _f("0.1", "5"),
        "BNBUSDT": _f("0.01", "5"),
        "ZECUSDT": _f("0.001", "5"),
        "HYPEUSDT": _f("0.01", "5"),
        "XAUUSDT": _f("0.001", "5"),
        "CLUSDT": _f("0.01", "5"),
        "SNDKUSDT": _f("0.01", "5"),
        "SOXLUSDT": _f("0.01", "5"),
        "SKHYNIXUSDT": _f("0.01", "5"),
        "MUUSDT": _f("0.01", "5"),
        "KORUUSDT": _f("0.01", "5"),
        "SPCXUSDT": _f("0.01", "5"),
    }

    SPOT: dict[str, TradeFilter] = {
        "BTCUSDT": _f("0.00001", "5"),
        "ETHUSDT": _f("0.0001", "5"),
        "DOGEUSDT": _f("1", "1"),
        "SOLUSDT": _f("0.001", "5"),
        "XRPUSDT": _f("0.1", "5"),
        "BNBUSDT": _f("0.001", "5"),
        "ZECUSDT": _f("0.001", "5"),
        "NVDABUSDT": _f("0.001", "5"),
        "TSLABUSDT": _f("0.001", "5"),
        "MUBUSDT": _f("0.001", "5"),
        "SNDKBUSDT": _f("0.0001", "5"),
        "CRCLBUSDT": _f("0.01", "5"),
        "MSTRBUSDT": _f("0.001", "5"),
        "AMDBUSDT": _f("0.001", "5"),
        "SPCXBUSDT": _f("0.001", "5"),
        "QQQBUSDT": _f("0.001", "5"),
        "SOXLBUSDT": _f("0.001", "5"),
    }

    LIQUIDATION_FEE: dict[str, Decimal] = {
        "BTCUSDT": Decimal("0.0125"),
        "ETHUSDT": Decimal("0.0125"),
        "XRPUSDT": Decimal("0.0125"),
        "BNBUSDT": Decimal("0.0125"),
        "DOGEUSDT": Decimal("0.015"),
        "SOLUSDT": Decimal("0.015"),
        "ZECUSDT": Decimal("0.015"),
        "HYPEUSDT": Decimal("0.02"),
        "XAUUSDT": Decimal("0.015"),
        "CLUSDT": Decimal("0.015"),
        "SNDKUSDT": Decimal("0.015"),
        "SOXLUSDT": Decimal("0.015"),
        "SKHYNIXUSDT": Decimal("0.015"),
        "MUUSDT": Decimal("0.015"),
        "KORUUSDT": Decimal("0.015"),
        "SPCXUSDT": Decimal("0.015"),
    }

    DEFAULT_LIQUIDATION_FEE: Decimal = Decimal("0.015")

    @classmethod
    def futures(cls, symbol: str) -> TradeFilter | None:
        return cls.FUTURES.get(symbol.upper())

    @classmethod
    def spot(cls, symbol: str) -> TradeFilter | None:
        return cls.SPOT.get(symbol.upper())

    @staticmethod
    def floor_to_step(qty: Decimal | None, step: Decimal | None) -> Decimal | None:
        """Align quantity downward to an exact multiple of step."""
        if qty is None or step is None or step <= 0:
            return qty
        units = (qty / step).to_integral_value(rounding=ROUND_DOWN)
        return units * step


class FuturesFeeRates:
    """Perpetual futures fee rates: maker=0.02%, taker=0.04%, per-symbol liquidation fee."""

    MAKER: Decimal = Decimal("0.0002")
    TAKER: Decimal = Decimal("0.0004")

    @staticmethod
    def liq_fee_rate(symbol: str) -> Decimal:
        return TradeFilterDefaults.LIQUIDATION_FEE.get(
            symbol.upper(),
            TradeFilterDefaults.DEFAULT_LIQUIDATION_FEE,
        )


class PredictionFee:
    """Polymarket 5-minute dynamic taker fee: round4(contracts * 0.07 * p * (1 - p))."""

    RATE: Decimal = Decimal("0.07")

    @classmethod
    def per_share(cls, price: Decimal) -> Decimal:
        p = to_decimal(price)
        return cls.RATE * p * (Decimal("1") - p)

    @classmethod
    def commission(cls, contracts: Decimal, price: Decimal) -> Decimal:
        return round4(to_decimal(contracts) * cls.per_share(price))
