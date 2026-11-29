"""Ledger, margin account, trading config, and bankruptcy domain exports."""

from wiib_sim.ledger.atomic_repo import (
    AtomicLedgerRepo,
    BalanceFrozen,
    BalanceGame,
    CashInflow,
    LedgerMeta,
    WalletSnapshot,
)
from wiib_sim.ledger.bankruptcy_service import BankruptcyService, is_trader_sub_account
from wiib_sim.ledger.margin_service import MarginAccountService, MarginRepayResult
from wiib_sim.ledger.trading_config import FuturesConfig, MarginConfig, TradingConfig


def get_core_routers(services: object) -> list:
    """Convenience proxy to `wiib_sim.admin.get_core_routers(services)`."""
    from wiib_sim.admin.registry import get_core_routers as _get_core_routers

    return _get_core_routers(services)  # type: ignore[arg-type]


__all__ = [
    "AtomicLedgerRepo",
    "BalanceFrozen",
    "BalanceGame",
    "BankruptcyService",
    "CashInflow",
    "FuturesConfig",
    "LedgerMeta",
    "MarginAccountService",
    "MarginConfig",
    "MarginRepayResult",
    "TradingConfig",
    "WalletSnapshot",
    "get_core_routers",
    "is_trader_sub_account",
]
