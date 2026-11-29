#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

WITH_WEB=false
for arg in "$@"; do
  case "$arg" in
    --with-web)
      WITH_WEB=true
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./start-local.sh [--with-web]

Starts wiib-feed, wiib-sim, and wiib-agent locally in readiness-gated order.
Automatically loads .env and .env.local (if present).

Options:
  --with-web    Also start the wiib-web Vite dev server alongside backend services.

Configurable port environment variables:
  FEED_PORT     (default: 8081)
  SIM_PORT      (default: 8080)
  AGENT_PORT    (default: 8082)
  WEB_PORT      (default: 3000)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help for usage)" >&2
      exit 1
      ;;
  esac
done

# Preserve caller-supplied port overrides before sourcing env files
_CALLER_FEED_PORT="${FEED_PORT-}"
_CALLER_SIM_PORT="${SIM_PORT-}"
_CALLER_AGENT_PORT="${AGENT_PORT-}"
_CALLER_WEB_PORT="${WEB_PORT-}"

LOADED_ENV=false
if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
  LOADED_ENV=true
fi
if [ -f "$ROOT/.env.local" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env.local"
  set +a
  LOADED_ENV=true
fi

if [ "$LOADED_ENV" = false ]; then
  echo "INFO: No .env or .env.local found; using local defaults (copy .env.example to .env.local to customize)."
fi

export FEED_PORT="${_CALLER_FEED_PORT:-${FEED_PORT:-8081}}"
export SIM_PORT="${_CALLER_SIM_PORT:-${SIM_PORT:-8080}}"
export AGENT_PORT="${_CALLER_AGENT_PORT:-${AGENT_PORT:-8082}}"
export WEB_PORT="${_CALLER_WEB_PORT:-${WEB_PORT:-3000}}"

if [ -n "$_CALLER_FEED_PORT" ] || [ -z "${FEED_INTERNAL_BASE_URL:-}" ]; then
  export FEED_INTERNAL_BASE_URL="http://127.0.0.1:${FEED_PORT}"
fi
if [ -n "$_CALLER_SIM_PORT" ] || [ -z "${SIM_INTERNAL_BASE_URL:-}" ]; then
  export SIM_INTERNAL_BASE_URL="http://127.0.0.1:${SIM_PORT}"
fi

PIDS=()
cleanup() {
  echo ""
  echo "Stopping wiibpy services..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

wait_ready() {
  local name="$1"
  local port="$2"
  local timeout="${3:-60}"
  printf "Waiting for %s (127.0.0.1:%s) " "$name" "$port"
  local elapsed=0
  while [ "$elapsed" -lt "$timeout" ]; do
    if nc -z 127.0.0.1 "$port" 2>/dev/null; then
      echo "OK"
      return 0
    fi
    printf "."
    sleep 1
    elapsed=$((elapsed + 1))
  done
  echo " TIMEOUT (continuing)"
  return 0
}

echo "Syncing uv workspace..."
uv sync

echo "Starting wiib-feed on :${FEED_PORT}..."
uv run uvicorn wiib_feed.app:app --host 127.0.0.1 --port "${FEED_PORT}" --workers 1 &
PIDS+=($!)
wait_ready "wiib-feed" "${FEED_PORT}" 60

echo "Starting wiib-sim on :${SIM_PORT}..."
uv run uvicorn wiib_sim.app:app --host 127.0.0.1 --port "${SIM_PORT}" --workers 1 &
PIDS+=($!)
wait_ready "wiib-sim" "${SIM_PORT}" 60

echo "Starting wiib-agent on :${AGENT_PORT}..."
uv run uvicorn wiib_agent.app:app --host 127.0.0.1 --port "${AGENT_PORT}" --workers 1 &
PIDS+=($!)
wait_ready "wiib-agent" "${AGENT_PORT}" 60

if [ "$WITH_WEB" = true ]; then
  if [ ! -d "$ROOT/wiib-web/node_modules" ]; then
    echo "Installing wiib-web dependencies..."
    (cd "$ROOT/wiib-web" && npm install)
  fi
  echo "Starting wiib-web on :${WEB_PORT}..."
  (
    cd "$ROOT/wiib-web"
    VITE_SIM_TARGET="http://127.0.0.1:${SIM_PORT}" \
    VITE_AGENT_TARGET="http://127.0.0.1:${AGENT_PORT}" \
    npm run dev -- --host 127.0.0.1 --port "${WEB_PORT}"
  ) &
  PIDS+=($!)
  wait_ready "wiib-web" "${WEB_PORT}" 60
fi

echo ""
if [ "$WITH_WEB" = true ]; then
  echo "All services started: feed:${FEED_PORT} | sim:${SIM_PORT} | agent:${AGENT_PORT} | web:${WEB_PORT}"
  echo "Open http://127.0.0.1:${WEB_PORT}"
else
  echo "All backend services started: feed:${FEED_PORT} | sim:${SIM_PORT} | agent:${AGENT_PORT}"
  echo "Start frontend with './start-local.sh --with-web' or: cd wiib-web && npm run dev"
fi
echo "Press Ctrl-C to stop all services."
wait
