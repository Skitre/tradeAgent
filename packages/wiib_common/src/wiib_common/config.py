"""Application settings loaded from environment variables and .env / .env.local files."""

from __future__ import annotations

import base64
import hashlib
import logging
from decimal import Decimal
from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

DEFAULT_DEV_INTERNAL_API_TOKEN = "wiib-local-internal-token"
DEFAULT_DEV_TRADER_KEY_SECRET = base64.b64encode(
    hashlib.sha256(b"wiib-local-dev-trader-key-secret").digest()
).decode("ascii")


def default_dev_trader_key_secret() -> str:
    """Return deterministic 32-byte Base64 AES-256-GCM key for local-first BYOK usage."""
    return DEFAULT_DEV_TRADER_KEY_SECRET


class Settings(BaseSettings):
    """Unified settings shared across wiib_feed, wiib_sim, wiib_quant, and wiib_agent."""

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # PostgreSQL
    pg_host: str = Field(default="localhost", alias="PG_HOST")
    pg_port: int = Field(default=5432, alias="PG_PORT")
    pg_db: str = Field(default="wiib", alias="PG_DB")
    pg_user: str = Field(default="wiib", alias="PG_USER")
    pg_password: str = Field(default="", alias="PG_PASSWORD")
    pg_min_pool_size: int = Field(default=2, alias="PG_MIN_POOL_SIZE")
    pg_max_pool_size: int = Field(default=15, alias="PG_MAX_POOL_SIZE")

    # Redis (standalone)
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")
    redis_db: int = Field(default=0, alias="REDIS_DB")
    redis_password: str = Field(default="", alias="REDIS_PASSWORD")

    # Inter-service auth & URLs
    internal_api_token: str = Field(default="", alias="INTERNAL_API_TOKEN")
    feed_internal_base_url: str = Field(default="http://localhost:8081", alias="FEED_INTERNAL_BASE_URL")
    sim_internal_base_url: str = Field(default="http://localhost:8080", alias="SIM_INTERNAL_BASE_URL")

    # Trading
    initial_balance: Decimal = Field(default=Decimal("10000.00"), alias="TRADING_INITIAL_BALANCE")
    margin_max_leverage: int = Field(default=50, alias="TRADING_MARGIN_MAX_LEVERAGE")

    # Binance mainnet & testnet
    binance_ws_url: str = Field(default="wss://stream.binance.com:9443/ws", alias="BINANCE_WS_URL")
    binance_futures_ws_url: str = Field(default="wss://fstream.binance.com/ws", alias="BINANCE_FUTURES_WS_URL")
    binance_rest_base_url: str = Field(default="https://api.binance.com", alias="BINANCE_REST_BASE_URL")
    binance_futures_rest_base_url: str = Field(
        default="https://fapi.binance.com",
        alias="BINANCE_FUTURES_REST_BASE_URL",
    )
    binance_testnet_rest_base_url: str = Field(
        default="https://demo-fapi.binance.com",
        alias="BINANCE_TESTNET_REST_BASE_URL",
    )
    binance_testnet_api_key: str = Field(default="", alias="BINANCE_TESTNET_API_KEY")
    binance_testnet_secret_key: str = Field(default="", alias="BINANCE_TESTNET_SECRET_KEY")

    # External feeds
    blockbeats_api_key: str = Field(default="", alias="BLOCKBEATS_API_KEY")
    blockbeats_base_url: str = Field(
        default="https://api-pro.theblockbeats.info",
        alias="BLOCKBEATS_BASE_URL",
    )

    # AI Trader BYOK & quant execution
    wiib_trader_key_secret: str = Field(default="", alias="WIIB_TRADER_KEY_SECRET")
    wiib_trader_baseurl_allowlist: str = Field(default="", alias="WIIB_TRADER_BASEURL_ALLOWLIST")
    wiib_trader_ssrf_block_private: bool = Field(default=False, alias="WIIB_TRADER_SSRF_BLOCK_PRIVATE")
    wiib_execution_target: str = Field(default="sim", alias="WIIB_EXECUTION_TARGET")

    # Timezone
    tz: str = Field(default="Asia/Singapore", alias="TZ")

    @model_validator(mode="after")
    def _apply_local_dev_fallbacks(self) -> Settings:
        if not self.internal_api_token.strip():
            logger.warning(
                "INTERNAL_API_TOKEN is unset; using local dev default (%s). "
                "Set INTERNAL_API_TOKEN in .env/.env.local for non-local deployments.",
                DEFAULT_DEV_INTERNAL_API_TOKEN,
            )
            self.internal_api_token = DEFAULT_DEV_INTERNAL_API_TOKEN
        if not self.wiib_trader_key_secret.strip():
            logger.warning(
                "WIIB_TRADER_KEY_SECRET is unset; using deterministic local dev AES-256-GCM key. "
                "Set WIIB_TRADER_KEY_SECRET (32-byte Base64) to protect stored BYOK API keys."
            )
            self.wiib_trader_key_secret = DEFAULT_DEV_TRADER_KEY_SECRET
        return self

    @property
    def pg_dsn(self) -> str:
        """Build an asyncpg-compatible PostgreSQL DSN."""
        from urllib.parse import quote_plus

        user = quote_plus(self.pg_user)
        pwd = quote_plus(self.pg_password)
        auth = f"{user}:{pwd}@" if self.pg_password else f"{user}@"
        return f"postgresql://{auth}{self.pg_host}:{self.pg_port}/{self.pg_db}"

    @property
    def trader_baseurl_allowlist_items(self) -> list[str]:
        """Parse comma-separated SSRF allowlist hosts/CIDRs."""
        return [item.strip() for item in self.wiib_trader_baseurl_allowlist.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached global Settings instance."""
    return Settings()


def reload_settings() -> Settings:
    """Clear settings cache and reload from environment (for tests)."""
    get_settings.cache_clear()
    return get_settings()
