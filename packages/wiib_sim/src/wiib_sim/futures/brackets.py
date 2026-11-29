"""Binance USD-M perpetual futures notional leverage & MMR bracket registry.

Exact parity with `com.mawai.wiibsim.config.FuturesLeverageBracketRegistry`.
Bracket lookup uses half-open interval `[notional_floor, notional_cap)`;
notional above the highest cap returns the highest bracket.
Maintenance margin formula: `MM(symbol, notional) = notional * mmr - maint_amount`.
"""

from __future__ import annotations

from decimal import Decimal

from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import TradeFilterDefaults
from wiib_common.schemas import FuturesBracketDTO


def _b(
    tier: int,
    floor: str,
    cap: str,
    max_lev: int,
    mmr: str,
    maint: str,
) -> FuturesBracketDTO:
    return FuturesBracketDTO(
        tier=tier,
        notional_floor=Decimal(floor),
        notional_cap=Decimal(cap),
        max_leverage=max_lev,
        mmr=Decimal(mmr),
        maint_amount=Decimal(maint),
    )


BTC_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "300000", 150, "0.0040", "0"),
    _b(2, "300000", "800000", 100, "0.0050", "300"),
    _b(3, "800000", "3000000", 75, "0.0065", "1500"),
    _b(4, "3000000", "12000000", 50, "0.0100", "12000"),
    _b(5, "12000000", "70000000", 25, "0.0200", "132000"),
    _b(6, "70000000", "100000000", 20, "0.0250", "482000"),
    _b(7, "100000000", "230000000", 10, "0.0500", "2982000"),
    _b(8, "230000000", "480000000", 5, "0.1000", "14482000"),
    _b(9, "480000000", "600000000", 4, "0.1250", "26482000"),
    _b(10, "600000000", "800000000", 3, "0.1500", "41482000"),
    _b(11, "800000000", "1200000000", 2, "0.2500", "121482000"),
    _b(12, "1200000000", "1800000000", 1, "0.5000", "421482000"),
)

ETH_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "300000", 150, "0.0040", "0"),
    _b(2, "300000", "800000", 100, "0.0050", "300"),
    _b(3, "800000", "3000000", 75, "0.0065", "1500"),
    _b(4, "3000000", "12000000", 50, "0.0100", "12000"),
    _b(5, "12000000", "50000000", 25, "0.0200", "132000"),
    _b(6, "50000000", "65000000", 20, "0.0250", "382000"),
    _b(7, "65000000", "150000000", 10, "0.0500", "2007000"),
    _b(8, "150000000", "320000000", 5, "0.1000", "9507000"),
    _b(9, "320000000", "400000000", 4, "0.1250", "17507000"),
    _b(10, "400000000", "530000000", 3, "0.1500", "27507000"),
    _b(11, "530000000", "800000000", 2, "0.2500", "80507000"),
    _b(12, "800000000", "1200000000", 1, "0.5000", "280507000"),
)

DOGE_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "80000", 75, "0.0065", "0"),
    _b(2, "80000", "150000", 50, "0.0100", "280"),
    _b(3, "150000", "750000", 40, "0.0125", "655"),
    _b(4, "750000", "2000000", 25, "0.0200", "6280"),
    _b(5, "2000000", "4000000", 20, "0.0250", "16280"),
    _b(6, "4000000", "20000000", 10, "0.0500", "116280"),
    _b(7, "20000000", "40000000", 5, "0.1000", "1116280"),
    _b(8, "40000000", "50000000", 4, "0.1250", "2116280"),
    _b(9, "50000000", "100000000", 2, "0.2500", "8366280"),
    _b(10, "100000000", "200000000", 1, "0.5000", "33366280"),
)

SOL_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "50000", 100, "0.0050", "0"),
    _b(2, "50000", "400000", 75, "0.0065", "75"),
    _b(3, "400000", "1000000", 50, "0.0100", "1475"),
    _b(4, "1000000", "4000000", 25, "0.0200", "11475"),
    _b(5, "4000000", "8000000", 20, "0.0250", "31475"),
    _b(6, "8000000", "40000000", 10, "0.0500", "231475"),
    _b(7, "40000000", "80000000", 5, "0.1000", "2231475"),
    _b(8, "80000000", "100000000", 4, "0.1250", "4231475"),
    _b(9, "100000000", "200000000", 2, "0.2500", "16731475"),
    _b(10, "200000000", "400000000", 1, "0.5000", "66731475"),
)

XRP_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "40000", 100, "0.0050", "0"),
    _b(2, "40000", "80000", 75, "0.0060", "40"),
    _b(3, "80000", "150000", 50, "0.0100", "360"),
    _b(4, "150000", "400000", 40, "0.0125", "735"),
    _b(5, "400000", "1000000", 25, "0.0200", "3735"),
    _b(6, "1000000", "2000000", 20, "0.0250", "8735"),
    _b(7, "2000000", "10000000", 10, "0.0500", "58735"),
    _b(8, "10000000", "20000000", 5, "0.1000", "558735"),
    _b(9, "20000000", "25000000", 4, "0.1250", "1058735"),
    _b(10, "25000000", "50000000", 2, "0.2500", "4183735"),
    _b(11, "50000000", "100000000", 1, "0.5000", "16683735"),
)

BNB_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "10000", 75, "0.0050", "0"),
    _b(2, "10000", "200000", 50, "0.0060", "10"),
    _b(3, "200000", "400000", 40, "0.0100", "810"),
    _b(4, "400000", "1500000", 25, "0.0200", "4810"),
    _b(5, "1500000", "3000000", 20, "0.0250", "12310"),
    _b(6, "3000000", "15000000", 10, "0.0500", "87310"),
    _b(7, "15000000", "30000000", 5, "0.1000", "837310"),
    _b(8, "30000000", "37500000", 4, "0.1250", "1587310"),
    _b(9, "37500000", "75000000", 2, "0.2500", "6274810"),
    _b(10, "75000000", "150000000", 1, "0.5000", "25024810"),
)

COMMODITY_BRACKETS: tuple[FuturesBracketDTO, ...] = SOL_BRACKETS

US_STOCK_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "50000", 50, "0.0100", "0"),
    _b(2, "50000", "200000", 40, "0.0125", "125"),
    _b(3, "200000", "500000", 25, "0.0200", "1625"),
    _b(4, "500000", "1000000", 20, "0.0250", "4125"),
    _b(5, "1000000", "2000000", 15, "0.0333", "12425"),
    _b(6, "2000000", "5000000", 10, "0.0500", "45825"),
    _b(7, "5000000", "8000000", 5, "0.1000", "295825"),
    _b(8, "8000000", "20000000", 4, "0.1250", "495825"),
    _b(9, "20000000", "50000000", 3, "0.1667", "1329825"),
    _b(10, "50000000", "100000000", 2, "0.2500", "5494825"),
    _b(11, "100000000", "200000000", 1, "0.5000", "30494825"),
)

KORU_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "250000", 25, "0.0200", "0"),
    _b(2, "250000", "1000000", 20, "0.0250", "1250"),
    _b(3, "1000000", "2000000", 15, "0.0333", "9550"),
    _b(4, "2000000", "5000000", 10, "0.0500", "42950"),
    _b(5, "5000000", "8000000", 5, "0.1000", "292950"),
    _b(6, "8000000", "15000000", 4, "0.1250", "492950"),
    _b(7, "15000000", "25000000", 3, "0.1667", "1118450"),
    _b(8, "25000000", "50000000", 2, "0.2500", "3200950"),
    _b(9, "50000000", "200000000", 1, "0.5000", "15700950"),
)

SPCX_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "50000", 75, "0.0065", "0"),
    _b(2, "50000", "250000", 50, "0.0100", "175"),
    _b(3, "250000", "500000", 25, "0.0200", "2675"),
    _b(4, "500000", "1500000", 20, "0.0250", "5175"),
    _b(5, "1500000", "5000000", 15, "0.0333", "17625"),
    _b(6, "5000000", "10000000", 10, "0.0500", "101125"),
    _b(7, "10000000", "25000000", 5, "0.1000", "601125"),
    _b(8, "25000000", "50000000", 4, "0.1250", "1226125"),
    _b(9, "50000000", "100000000", 3, "0.1667", "3311125"),
    _b(10, "100000000", "200000000", 2, "0.2500", "11641125"),
    _b(11, "200000000", "400000000", 1, "0.5000", "61641125"),
)

ZEC_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "20000", 75, "0.0100", "0"),
    _b(2, "20000", "200000", 50, "0.0150", "100"),
    _b(3, "200000", "1000000", 25, "0.0200", "1100"),
    _b(4, "1000000", "2000000", 20, "0.0250", "6100"),
    _b(5, "2000000", "5000000", 10, "0.0500", "56100"),
    _b(6, "5000000", "7500000", 5, "0.1000", "306100"),
    _b(7, "7500000", "10000000", 4, "0.1250", "493600"),
    _b(8, "10000000", "20000000", 2, "0.2500", "1743600"),
    _b(9, "20000000", "40000000", 1, "0.5000", "6743600"),
)

HYPE_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "20000", 75, "0.0100", "0"),
    _b(2, "20000", "200000", 50, "0.0150", "100"),
    _b(3, "200000", "1000000", 25, "0.0200", "1100"),
    _b(4, "1000000", "2000000", 20, "0.0250", "6100"),
    _b(5, "2000000", "5000000", 10, "0.0500", "56100"),
    _b(6, "5000000", "7500000", 5, "0.1000", "306100"),
    _b(7, "7500000", "10000000", 4, "0.1250", "493600"),
    _b(8, "10000000", "12500000", 2, "0.2500", "1743600"),
    _b(9, "12500000", "15000000", 1, "0.5000", "4868600"),
)

DEFAULT_BRACKETS: tuple[FuturesBracketDTO, ...] = (
    _b(1, "0", "1000000000", 10, "0.0250", "0"),
)

BRACKETS: dict[str, tuple[FuturesBracketDTO, ...]] = {
    "BTCUSDT": BTC_BRACKETS,
    "ETHUSDT": ETH_BRACKETS,
    "DOGEUSDT": DOGE_BRACKETS,
    "SOLUSDT": SOL_BRACKETS,
    "XRPUSDT": XRP_BRACKETS,
    "BNBUSDT": BNB_BRACKETS,
    "ZECUSDT": ZEC_BRACKETS,
    "HYPEUSDT": HYPE_BRACKETS,
    "XAUUSDT": COMMODITY_BRACKETS,
    "CLUSDT": COMMODITY_BRACKETS,
    "SNDKUSDT": US_STOCK_BRACKETS,
    "SOXLUSDT": US_STOCK_BRACKETS,
    "SKHYNIXUSDT": US_STOCK_BRACKETS,
    "MUUSDT": US_STOCK_BRACKETS,
    "KORUUSDT": KORU_BRACKETS,
    "SPCXUSDT": SPCX_BRACKETS,
}


class FuturesLeverageBracketRegistry:
    """Lookup notional leverage caps, maintenance margins, and liquidation fee rates."""

    @staticmethod
    def is_usdt_perpetual(symbol: str | None) -> bool:
        """USDT perpetual: ends with 'USDT' and does not contain '_' (excludes delivery contracts)."""
        return symbol is not None and symbol.endswith("USDT") and "_" not in symbol

    def get_brackets(self, symbol: str | None) -> list[FuturesBracketDTO] | None:
        """Return configured bracket tiers, DEFAULT_BRACKETS for unconfigured USDT perps, or None."""
        if symbol is None:
            return None
        configured = BRACKETS.get(symbol)
        if configured is not None:
            return list(configured)
        return list(DEFAULT_BRACKETS) if self.is_usdt_perpetual(symbol) else None

    def get_all_brackets(self) -> dict[str, list[FuturesBracketDTO]]:
        """Return all 16 explicitly configured symbol bracket tables (for `/api/futures/brackets`)."""
        return {sym: list(tiers) for sym, tiers in BRACKETS.items()}

    def find_bracket(self, symbol: str | None, notional: Decimal) -> FuturesBracketDTO | None:
        """Select half-open `[notional_floor, notional_cap)` bracket; returns highest tier if above max cap."""
        tiers = self.get_brackets(symbol)
        if not tiers:
            return None
        for b in tiers:
            if b.notional_floor <= notional < b.notional_cap:
                return b
        return tiers[-1]

    def get_effective_max_leverage(self, symbol: str, notional: Decimal) -> int:
        """Return max leverage allowed at `notional`; raises 1759 if symbol is unconfigured."""
        b = self.find_bracket(symbol, notional)
        if b is None:
            raise BizException(ErrorCode.FUTURES_SYMBOL_NOT_CONFIGURED)
        return b.max_leverage

    def calc_maintenance_margin(self, symbol: str, notional: Decimal) -> Decimal:
        """Return `MM = notional * mmr - maint_amount`; raises 1759 if symbol is unconfigured."""
        b = self.find_bracket(symbol, notional)
        if b is None:
            raise BizException(ErrorCode.FUTURES_SYMBOL_NOT_CONFIGURED)
        return notional * b.mmr - b.maint_amount

    def calc_mm(self, symbol: str, notional: Decimal) -> Decimal:
        """Alias for `calc_maintenance_margin`."""
        return self.calc_maintenance_margin(symbol, notional)

    @staticmethod
    def liq_fee_rate(symbol: str) -> Decimal:
        """Return default liquidation fee rate for `symbol`."""
        return TradeFilterDefaults.LIQUIDATION_FEE.get(
            symbol.upper(),
            TradeFilterDefaults.DEFAULT_LIQUIDATION_FEE,
        )


DEFAULT_BRACKET_REGISTRY = FuturesLeverageBracketRegistry()


def calc_mm(symbol: str, notional: Decimal) -> Decimal:
    """Module-level convenience for `MM(symbol, notional) = notional * mmr - maint_amount`."""
    return DEFAULT_BRACKET_REGISTRY.calc_maintenance_margin(symbol, notional)


def max_leverage(symbol: str, notional: Decimal) -> int:
    """Module-level convenience for effective max leverage at `notional`."""
    return DEFAULT_BRACKET_REGISTRY.get_effective_max_leverage(symbol, notional)


def liq_fee_rate(symbol: str) -> Decimal:
    """Module-level convenience for liquidation fee rate."""
    return DEFAULT_BRACKET_REGISTRY.liq_fee_rate(symbol)
