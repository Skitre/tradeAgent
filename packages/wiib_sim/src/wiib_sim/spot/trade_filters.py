"""Spot & futures trade filter registry refreshed from Binance exchangeInfo with static fallback."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from decimal import Decimal
from typing import Any

from wiib_common.enums import ErrorCode
from wiib_common.exceptions import BizException
from wiib_common.market.binance_rest import BinanceRestClient
from wiib_common.market.symbols import TradeFilter, TradeFilterDefaults, round2, to_decimal

logger = logging.getLogger(__name__)


def is_usdt_perpetual(symbol: str | None) -> bool:
    """True for Binance USDT-M perpetual symbols (e.g. BTCUSDT, excluding dated contracts like BTCUSDT_240927)."""
    return bool(symbol and symbol.endswith("USDT") and "_" not in symbol)


def _strip_decimal(value: Decimal) -> Decimal:
    # Normalize trailing zeros without producing scientific notation in plain string formatting
    norm = value.normalize()
    return Decimal("0") if norm == 0 else norm


def _plain(value: Decimal) -> str:
    return format(_strip_decimal(value), "f")


class TradeFilterRegistry:
    """Port of TradeFilterRegistry.java shared by spot and perpetual futures engines."""

    def __init__(self, rest_client: BinanceRestClient | None = None) -> None:
        self.rest_client = rest_client
        self._futures_filters: dict[str, TradeFilter] = dict(TradeFilterDefaults.FUTURES)
        self._spot_filters: dict[str, TradeFilter] = dict(TradeFilterDefaults.SPOT)
        self._liquidation_fees: dict[str, Decimal] = dict(TradeFilterDefaults.LIQUIDATION_FEE)

    async def refresh_from_binance(self) -> None:
        """Refresh futures & spot filters and liquidation fees from Binance exchangeInfo."""
        if self.rest_client is None:
            return

        fut_symbols = self._parse_symbols(await self.rest_client.get_futures_exchange_info())
        fut_filters = self._parse_filters(
            fut_symbols,
            TradeFilterDefaults.FUTURES,
            is_usdt_perpetual,
            notional_filter_type="MIN_NOTIONAL",
            notional_field="notional",
        )
        if fut_filters is not None:
            self._futures_filters = fut_filters
            self._liquidation_fees = self._parse_liquidation_fees(fut_symbols or [])
            logger.info("Refreshed futures trade filters & liquidation fees from Binance: %d symbols", len(fut_filters))
        else:
            logger.warning("Failed to refresh futures exchangeInfo; keeping existing filters")

        spot_keys = list(TradeFilterDefaults.SPOT.keys())
        spot_symbols = self._parse_symbols(await self.rest_client.get_spot_exchange_info(spot_keys))
        spot_filters = self._parse_filters(
            spot_symbols,
            TradeFilterDefaults.SPOT,
            lambda s: s in TradeFilterDefaults.SPOT,
            notional_filter_type="NOTIONAL",
            notional_field="minNotional",
        )
        if spot_filters is not None:
            self._spot_filters = spot_filters
            logger.info("Refreshed spot trade filters from Binance: %d symbols", len(spot_filters))
        else:
            logger.warning("Failed to refresh spot exchangeInfo; keeping existing filters")

    @staticmethod
    def _parse_symbols(raw_json: str | None) -> list[dict[str, Any]] | None:
        if not raw_json:
            return None
        try:
            root = json.loads(raw_json)
            symbols = root.get("symbols") if isinstance(root, dict) else None
            return symbols if isinstance(symbols, list) else None
        except Exception as exc:
            logger.warning("Failed to parse exchangeInfo JSON: %s", exc)
            return None

    @staticmethod
    def _parse_filters(
        symbols: list[dict[str, Any]] | None,
        defaults: dict[str, TradeFilter],
        wanted: Callable[[str], bool],
        *,
        notional_filter_type: str,
        notional_field: str,
    ) -> dict[str, TradeFilter] | None:
        if symbols is None:
            return None
        result = dict(defaults)
        for item in symbols:
            if not isinstance(item, dict):
                continue
            sym = item.get("symbol")
            if not isinstance(sym, str) or not wanted(sym):
                continue
            step: Decimal | None = None
            min_qty: Decimal | None = None
            min_notional: Decimal | None = None
            for flt in item.get("filters") or []:
                if not isinstance(flt, dict):
                    continue
                ftype = flt.get("filterType")
                if ftype == "LOT_SIZE":
                    if flt.get("stepSize") is not None:
                        step = to_decimal(flt["stepSize"])
                    if flt.get("minQty") is not None:
                        min_qty = to_decimal(flt["minQty"])
                elif ftype == notional_filter_type and flt.get(notional_field) is not None:
                    min_notional = to_decimal(flt[notional_field])
            if step is not None and min_qty is not None and min_notional is not None:
                result[sym] = TradeFilter(
                    step_size=_strip_decimal(step),
                    min_qty=_strip_decimal(min_qty),
                    min_notional=_strip_decimal(min_notional),
                )
        return result

    @staticmethod
    def _parse_liquidation_fees(symbols: list[dict[str, Any]]) -> dict[str, Decimal]:
        result = dict(TradeFilterDefaults.LIQUIDATION_FEE)
        for item in symbols:
            if not isinstance(item, dict):
                continue
            sym = item.get("symbol")
            if not isinstance(sym, str) or not is_usdt_perpetual(sym):
                continue
            raw_fee = item.get("liquidationFee")
            if raw_fee is not None and raw_fee != "":
                try:
                    result[sym] = _strip_decimal(to_decimal(raw_fee))
                except Exception:
                    pass
        return result

    def liquidation_fee_rate(self, symbol: str) -> Decimal:
        return self._liquidation_fees.get(symbol.upper(), TradeFilterDefaults.DEFAULT_LIQUIDATION_FEE)

    def liquidation_fee(self, symbol: str, close_value: Decimal) -> Decimal:
        return round2(self.liquidation_fee_rate(symbol) * to_decimal(close_value))

    def all_futures(self) -> dict[str, TradeFilter]:
        return dict(self._futures_filters)

    def all_spot(self) -> dict[str, TradeFilter]:
        return dict(self._spot_filters)

    def get_futures_filter(self, symbol: str) -> TradeFilter | None:
        return self._futures_filters.get(symbol.upper())

    def get_spot_filter(self, symbol: str) -> TradeFilter | None:
        return self._spot_filters.get(symbol.upper())

    def validate_futures_order(self, symbol: str, qty: Decimal, price: Decimal | None) -> None:
        """Validate futures open/merge order quantity stepSize, minQty, and minNotional."""
        sym = symbol.upper()
        self._validate_order(self._futures_filters.get(sym), sym, to_decimal(qty), price)

    def validate_spot_buy(self, symbol: str, qty: Decimal, price: Decimal | None) -> None:
        """Validate spot/bStock buy order; unknown symbol raises CRYPTO_SYMBOL_INVALID (1602)."""
        sym = symbol.upper()
        flt = self._spot_filters.get(sym)
        if flt is None:
            raise BizException(ErrorCode.CRYPTO_SYMBOL_INVALID)
        self._validate_order(flt, sym, to_decimal(qty), price)

    def validate_futures_close(self, symbol: str, close_qty: Decimal, position_qty: Decimal | None) -> None:
        """Reduce-only futures close: exempts minNotional; full close also exempts stepSize."""
        sym = symbol.upper()
        self._validate_reduce(
            self._futures_filters.get(sym),
            sym,
            to_decimal(close_qty),
            to_decimal(position_qty) if position_qty is not None else None,
        )

    def validate_spot_sell(self, symbol: str, qty: Decimal, holding_qty: Decimal | None) -> None:
        """Reduce-only spot sell: exempts minNotional; full sell also exempts stepSize."""
        sym = symbol.upper()
        self._validate_reduce(
            self._spot_filters.get(sym),
            sym,
            to_decimal(qty),
            to_decimal(holding_qty) if holding_qty is not None else None,
        )

    @staticmethod
    def _validate_order(flt: TradeFilter | None, symbol: str, qty: Decimal, price: Decimal | None) -> None:
        if flt is None:
            return
        if qty < flt.min_qty:
            raise BizException(
                ErrorCode.TRADE_STEP_INVALID.code,
                f"{symbol} 最小下单数量 {_plain(flt.min_qty)}",
            )
        if (qty % flt.step_size) != 0:
            raise BizException(
                ErrorCode.TRADE_STEP_INVALID.code,
                f"{symbol} 数量需为 {_plain(flt.step_size)} 的整数倍",
            )
        if price is not None and (to_decimal(price) * qty) < flt.min_notional:
            raise BizException(
                ErrorCode.TRADE_MIN_NOTIONAL.code,
                f"{symbol} 最小下单金额 {_plain(flt.min_notional)} USDT",
            )

    @staticmethod
    def _validate_reduce(
        flt: TradeFilter | None,
        symbol: str,
        qty: Decimal,
        total_qty: Decimal | None,
    ) -> None:
        if flt is None:
            return
        if total_qty is not None and qty == total_qty:
            return
        if (qty % flt.step_size) != 0:
            raise BizException(
                ErrorCode.TRADE_STEP_INVALID.code,
                f"{symbol} 数量需为 {_plain(flt.step_size)} 的整数倍（全部平出不受限）",
            )
