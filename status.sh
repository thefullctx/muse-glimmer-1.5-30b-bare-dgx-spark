#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

BARE_BIN="${BARE_BIN:-bare}"
BARE_PORT="${BARE_PORT:-8080}"
BARE_SSD_CACHE_DIR="${BARE_SSD_CACHE_DIR:-$HOME/.cache/bare/muse-ssd}"
PID_FILE="$ROOT_DIR/bare.pid"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Process : RUNNING (PID $(cat "$PID_FILE"))"
else
  echo "Process : STOPPED"
fi

AUTH_HEADER=()
if [[ -n "${BARE_API_KEY:-}" ]]; then
  AUTH_HEADER=(-H "Authorization: Bearer ${BARE_API_KEY}")
fi

if curl -fsS "http://127.0.0.1:${BARE_PORT}/health" >/dev/null 2>&1; then
  echo "Health  : 200 OK (http://127.0.0.1:${BARE_PORT})"
  echo "--- Metrics Snapshot ---"
  curl -fsS "${AUTH_HEADER[@]}" "http://127.0.0.1:${BARE_PORT}/metrics" | grep -E "^bare_(requests|completion_tokens|last_decode_tok_s|last_ttft_ms|ssd_|prefix_cached|mem_available|vmm_)" || true
fi

if [[ -d "$BARE_SSD_CACHE_DIR" ]] && command -v "$BARE_BIN" >/dev/null 2>&1; then
  echo "--- NVMe SSD Prefix Cache ---"
  "$BARE_BIN" cache status --dir "$BARE_SSD_CACHE_DIR" || true
fi
