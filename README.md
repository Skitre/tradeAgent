<div align="center">

<img src="wiib-web/public/logo.png" width="220" alt="WhatIfIBought" />

# wiibpy — WhatIfIBought (Local-First Single-User Python / FastAPI Edition)

> Python 3.13 + FastAPI port of [mamawai/wtfibought](https://github.com/mamawai/wtfibought), streamlined for single-user / local-first use.
>
> Live simulated trading platform, quantitative strategy/backtest suite, and transparent BYOK LLM trading arena in a unified `uv` Python monorepo — zero login friction, zero cluster bloat, full trading & AI capabilities intact.

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-7-DC382D?style=flat-square&logo=redis&logoColor=white)
![uv](https://img.shields.io/badge/uv-workspace-DE5FE9?style=flat-square)
![React 19](https://img.shields.io/badge/React-19.2-61DAFB?style=flat-square&logo=react&logoColor=black)

</div>

---

## Overview / 项目简介

**wiibpy** runs the complete WhatIfIBought trading, quantitative research, and BYOK AI agent stack locally for a single user (`DEFAULT_USER_ID = 1`, `ADMIN_USER_ID = 1`) with no OAuth, password login, invite codes, Redis Sentinel, blue-green handover, or local rate-limiting boilerplate:

- **37-table PostgreSQL schema** (`sql/init.sql` 36 tables + `sql/bstock.sql` 1 table) preserving all trading, ledger, prediction, quant, news, calendar, whale, and AI Trader/Workbench tables
- **Single-user auto-auth**: every request operates directly as local user `id = 1` (with `internal:*` sub-accounts automatically managed for quant strategies and AI Traders)
- **Local-first BYOK defaults**: `INTERNAL_API_TOKEN` and `WIIB_TRADER_KEY_SECRET` fall back safely to local dev defaults (with a clear warning log), and `WIIB_TRADER_SSRF_BLOCK_PRIVATE=false` allows local Ollama, vLLM, and reverse proxies out-of-the-box
- **Full React 19 + Vite frontend** (`wiib-web/`) speaking native WebSocket JSON pub/sub to `/ws/quotes`
- **Standalone factor-mining service** (`wiib-alpha/`, Python + LangGraph)

---

## Architecture & Module Map

```text
Browser (wiib-web :3000)
   ├── /api/alpha/*, /alpha/* ───────────────────────────► wiib-alpha (:8084, Python/LangGraph factor miner)
   ├── /api/ai/*, /api/testnet/*, /api/admin/ai-agent/*,
   │   /api/research/*, /api/strategy-backtest/* ────────► wiib_agent (:8082, mounts wiib_quant)
   └── /api/*, /ws/quotes ───────────────────────────────► wiib_sim   (:8080, REST + native WS gateway)
                                                              ▲
                                           Standalone Redis (Pub/Sub & Streams) + PostgreSQL (37 tables)
                                                              ▲
                                                           wiib_feed  (:8081, internal market ingestion)
```

| `wiibpy` Module | Path | Default Port | Role |
|---|---|---:|---|
| `wiib-common` | `packages/wiib_common/` | lib | Shared `Settings` (with local dev fallbacks), `asyncpg` pool & JSONB codecs, standalone `RedisClient` (`zrange_by_score_and_remove`, distributed lock, Pub/Sub, Streams), `CacheService`, `MarketBroadcaster`, single-user auth (`DEFAULT_USER_ID = 1`) & `InternalApiMiddleware`, `runtime.py` (`PacedJobGuard`, `collect_process_metrics`), `i18n` (`messages/{zh,en}/*.yml`), `ErrorCode` (77), `LedgerBizType` (45), `BinanceRestClient` (with upstream 429/418 circuit breaker), `KlineHistoryStore`, `DepthStreamCache`, `OrderFlowAggregator`, `PolymarketPriceClient`. |
| `wiib-feed` | `packages/wiib_feed/` | `8081` | Resilient Binance Spot/Futures WS ingestion (17 handlers honoring the `/market` vs `/public` split), merged 4-step `OrderBook` ladders, Polymarket LiveData RTDS + CLOB WS + 5m rollover/clock calibration, `/internal/streams`. |
| `wiib-sim` | `packages/wiib_sim/` | `8080` | Unified Spot/bStock + Perpetual Futures (cross/isolated, hedge mode, 16-symbol Binance MMR brackets, funding, auto-liquidation) + BTC 5m Prediction Market, atomic `UPDATE ... RETURNING` ledger engine, asset valuation & snapshots, trade notifications, native `/ws/quotes` gateway + Redis broadcast relay, `/internal/{futures,behavior,user}`. |
| `wiib-quant` | `packages/wiib_quant/` | lib | External market/macro/Deribit/Hyperliquid/TradingView/BlockBeats/Testnet/Sim clients, scale-8 technical indicators & neutral `kline_structure`, live strategies (`FIBO`, `SQZMOM`, `TURTLE` + research `SMC_FVG`), single & portfolio backtest engine + async task queue, HAR-RV / EWMA / walk-forward research eval, Hyperliquid whale tracking, and 23 quant routes (mounted by `wiib_agent`). |
| `wiib-agent` | `packages/wiib_agent/` | `8082` | Custom `ReactLoop` over 4 native BYOK LLM wire protocols, AES-256-GCM key vault & opt-in SSRF `BaseUrlGuard`, 41 localized tools & 20 bilingual prompt YAMLs, 7 AI devices (Autonomous Trader Arena, Single-Trade Debrief, Daily Review & deterministic `ExperienceLedger`, Streaming Chat Workbench with HITL/delegation/deep analysis, Behavior Analysis, Blind-Mode Replay Coach, Prompt Generator), and BlockBeats news translator. |
| `wiib-alpha` | `wiib-alpha/` | `8084` | Standalone Python 3.13 + FastAPI + LangGraph factor miner & daily trader (local single-user pass-through). |
| `wiib-web` | `wiib-web/` | `3000` | React 19 + TS 5.9 + Vite 7 SPA with native WebSocket JSON pub/sub and direct local single-user session. |
| `sql/` | `sql/` | — | PostgreSQL schema (`init.sql`, `bstock.sql`, `migrations/0001_schema_migration.sql`). |

---

## Key Design Decisions

- **Exact Financial Precision**: All balances, prices, quantities, margins, commissions, funding fees, and PnL calculations use Python `decimal.Decimal` (`ROUND_HALF_UP`, `ROUND_CEILING`, `ROUND_DOWN`) — never binary `float`. `CamelModel` preserves `Decimal` internally while serializing camelCase JSON numbers compatible with `wiib-web`.
- **HTTP 200 `Result<T>` Envelope**: Business, validation (`400`), and unhandled (`500`) errors return HTTP `200` with `{"code": <ErrorCode>, "msg": "<localized>", "data": null}` localized by the `X-Lang` header (`zh` / `en`). Protocol-level HTTP `401` is preserved on `/internal/**` via `InternalApiMiddleware` (`X-Internal-Token`).
- **Single-User Local Mode**: `get_current_user_id`, `get_optional_user_id`, and `require_admin` all resolve directly to `userId = 1` (`DEFAULT_USER_ID = ADMIN_USER_ID = 1`), with zero Redis session tokens or login screens.
- **Native WebSocket JSON Protocol (`/ws/quotes`)**:
  - URL: `ws(s)://<host>/ws/quotes`
  - Client → Server: `{"op": "sub" | "unsub", "dest": "<destination>"}`, `{"op": "ping"}` (15s)
  - Server → Client: `{"dest": "<destination>", "body": "<json-string>"}`, `{"op": "pong"}`
- **100% BYOK Multi-Protocol LLM Stack**: Native `httpx` clients for `openai` (`/v1/chat/completions`), `responses` (`/v1/responses`), `anthropic` (`/v1/messages` with explicit cache breakpoints), and `gemini` (`/v1beta/models/{model}:streamGenerateContent` + Antigravity search mode). Private/loopback endpoints (Ollama, vLLM, local proxies) are allowed by default (`WIIB_TRADER_SSRF_BLOCK_PRIVATE=false`).
- **Single-Worker Sim Process**: Run `wiib_sim` with `--workers 1` (`asyncio` concurrency) so in-process `FairLockRegistry` and `CrossBandRegistry` state stays consistent.

---

## Quick Start / 快速启动

### Option A: Docker Compose

1. Optionally create `.env` from `.env.example` (or start directly using local defaults):

   ```bash
   cp .env.example .env
   ```

2. Start the full stack (PostgreSQL with auto-applied `sql/init.sql` + `sql/bstock.sql`, Redis, `wiib-feed`, `wiib-sim`, `wiib-agent`, `wiib-alpha`, `wiib-web`):

   ```bash
   docker compose up -d
   ```

3. Open `http://localhost:3000` — you enter directly as the local user (`id = 1`) with no login required.

### Option B: Local Development (`uv` + Local PG/Redis)

**Prerequisites**: Python 3.13, [`uv`](https://docs.astral.sh/uv/), PostgreSQL 14+, Redis 6+, Node.js 20+.

1. Initialize the PostgreSQL database:

   ```bash
   psql -U postgres -c "CREATE DATABASE wiib;"
   psql -U postgres -d wiib -f sql/init.sql
   psql -U postgres -d wiib -f sql/bstock.sql
   ```

2. Configure local environment variables (optional — safe local defaults are used if omitted):

   ```bash
   cp .env.example .env.local
   ```

3. Start the backend services (and optionally `wiib-web` with `--with-web`). Ports are configurable via `FEED_PORT` (`8081`), `SIM_PORT` (`8080`), `AGENT_PORT` (`8082`), and `WEB_PORT` (`3000`):

   ```bash
   ./start-local.sh --with-web
   # Or override ports:
   # FEED_PORT=18081 SIM_PORT=18080 AGENT_PORT=18082 WEB_PORT=3001 ./start-local.sh --with-web
   ```

---

## Testing & Linting / 测试与代码检查

```bash
# Run the full Python workspace test suite (spawns ephemeral local redis-server for Redis tests)
uv run pytest

# Lint all Python packages with Ruff
uv run ruff check packages

# Typecheck and production-build the frontend
cd wiib-web && npx tsc --noEmit && npm run build
```

---

## License

Inherits the upstream [AGPL-3.0](https://github.com/mamawai/wtfibought/blob/main/LICENSE) license. All trading balances and executions on the simulator are virtual and for research/educational purposes only.
