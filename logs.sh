#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="$ROOT_DIR/logs/bare.log"

mkdir -p "$ROOT_DIR/logs"
touch "$LOG_FILE"
exec tail -n 80 -f "$LOG_FILE"
