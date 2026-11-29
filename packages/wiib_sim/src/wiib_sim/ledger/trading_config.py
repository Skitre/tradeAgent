"""Trading configuration: spot/futures commissions, spot margin leverage & daily rate, limit band."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

from wiib_common.config import Settings
from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.market.symbols import FuturesFeeRates, round2, to_decimal

_LIMIT_RATIO_MIN = Decimal("0.5")
_LIMIT_RATIO_MAX = Decimal("1.5")
_Q4 = Decimal("0.0001")


@dataclass
class MarginConfig:
    """Spot leverage / margin loan parameters (daily_interest_rate mutable at runtime by admin)."""

    enabled: bool = True
    max_leverage: int = 50
    daily_interest_rate: Decimal = Decimal("0.0005")


@dataclass
class FuturesConfig:
    """Perpetual futures display & guard parameters."""

    funding_rate: Decimal = Decimal("0.0001")
    max_leverage: int = 150
    balance_tolerance: Decimal = Decimal("0.05")


@dataclass
class TradingConfig:
    """Unified trading configuration matching upstream TradingConfig.java."""

    initial_balance: Decimal = Decimal("10000.00")
    crypto_commission_rate: Decimal = Decimal("0.001")
    futures_open_commission_rate: Decimal = FuturesFeeRates.MAKER
    futures_close_commission_rate: Decimal = FuturesFeeRates.MAKER
    futures_taker_commission_rate: Decimal = FuturesFeeRates.TAKER
    margin: MarginConfig = field(default_factory=MarginConfig)
    futures: FuturesConfig = field(default_factory=FuturesConfig)

    @classmethod
    def from_settings(cls, settings: Settings) -> TradingConfig:
        return cls(
            initial_balance=to_decimal(settings.initial_balance),
            margin=MarginConfig(max_leverage=settings.margin_max_leverage),
        )

    def calculate_crypto_commission(self, amount: Decimal) -> Decimal:
        return round2(to_decimal(amount) * self.crypto_commission_rate)

    def calculate_futures_commission(
        self,
        amount: Decimal,
        *,
        is_close: bool = False,
        is_taker: bool = True,
    ) -> Decimal:
        if is_taker:
            rate = self.futures_taker_commission_rate
        elif is_close:
            rate = self.futures_close_commission_rate
        else:
            rate = self.futures_open_commission_rate
        return round2(to_decimal(amount) * rate)

    def validate_limit_price(self, limit_price: Decimal | None, market_price: Decimal) -> None:
        """Enforce limit_price > 0 and 0.5 <= round4(limit_price / market_price) <= 1.5."""
        if limit_price is None or limit_price <= 0:
            raise BizException(ErrorCode.LIMIT_PRICE_INVALID)
        if market_price is None or market_price <= 0:
            raise BizException(ErrorCode.CRYPTO_PRICE_UNAVAILABLE)
        ratio = (to_decimal(limit_price) / to_decimal(market_price)).quantize(_Q4, rounding=ROUND_HALF_UP)
        if ratio < _LIMIT_RATIO_MIN or ratio > _LIMIT_RATIO_MAX:
            raise BizException(ErrorCode.LIMIT_PRICE_INVALID)
