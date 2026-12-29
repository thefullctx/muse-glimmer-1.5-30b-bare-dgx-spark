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
BARE_MODEL="${BARE_MODEL:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
BARE_DRAFTER_REPO="${BARE_DRAFTER_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
BARE_HOST="${BARE_HOST:-127.0.0.1}"
BARE_PORT="${BARE_PORT:-8080}"
BARE_MODE="${BARE_MODE:-fast}"
BARE_DEFAULT_TEMPERATURE="${BARE_DEFAULT_TEMPERATURE-0.2}"
BARE_DEFAULT_TOP_P="${BARE_DEFAULT_TOP_P-0.8}"
BARE_DEFAULT_TOP_K="${BARE_DEFAULT_TOP_K-8}"
BARE_DEFAULT_PRESENCE_PENALTY="${BARE_DEFAULT_PRESENCE_PENALTY-0.0}"
BARE_DEFAULT_REPETITION_PENALTY="${BARE_DEFAULT_REPETITION_PENALTY-1.0}"
BARE_SPEC="${BARE_SPEC:-1}"
BARE_DRAFT_STEPS="${BARE_DRAFT_STEPS:-auto}"
BARE_SHORTLIST_LEN="${BARE_SHORTLIST_LEN:-}"
BARE_NO_SHORTLIST="${BARE_NO_SHORTLIST:-0}"
BARE_BATCH_LANES="${BARE_BATCH_LANES:-2}"
BARE_NVFP4_KV="${BARE_NVFP4_KV:-0}"
BARE_VMM_SHRINK="${BARE_VMM_SHRINK:-0}"
BARE_DISABLE_VMM="${BARE_DISABLE_VMM:-0}"
BARE_MAX_SEQ_LEN="${BARE_MAX_SEQ_LEN:-65536}"
BARE_PREFIX_SLOTS="${BARE_PREFIX_SLOTS:-2}"
BARE_SSD_CACHE_DIR="${BARE_SSD_CACHE_DIR:-$HOME/.cache/bare/muse-ssd}"
BARE_SSD_CACHE_GB="${BARE_SSD_CACHE_GB:-32}"

if [[ -n "${BARE_API_KEY:-}" ]]; then
  export BARE_API_KEY
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN
fi

PID_FILE="$ROOT_DIR/bare.pid"
mkdir -p "$ROOT_DIR/logs" "$BARE_SSD_CACHE_DIR"
LOG_FILE="$ROOT_DIR/logs/bare.log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "BARE is already running (PID $(cat "$PID_FILE")). Use ./status.sh or ./stop.sh."
  exit 0
fi

is_truthy() {
  local v="${1:-}"
  v="${v#"${v%%[![:space:]]*}"}"
  v="${v%"${v##*[![:space:]]}"}"
  v="${v,,}"
  case "$v" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

is_assistant_dir() {
  local dir="$1"
  [[ -f "$dir/config.json" ]] \
    && { [[ -f "$dir/model.safetensors" ]] || [[ -f "$dir/model.safetensors.index.json" ]]; } \
    && grep -q "dflash_config" "$dir/config.json"
}

ensure_dflash2_dir() {
  local model_spec="$1"
  if [[ -n "${BARE_DRAFTER:-}" ]]; then
    echo "$BARE_DRAFTER"
    return 0
  fi
  local var val
  for var in BARE_MUSE_GLIMMER_ASSISTANT MUSE_GLIMMER_ASSISTANT; do
    val="${!var:-}"
    if [[ -n "$val" ]] && is_assistant_dir "$val"; then
      echo "$val"
      return 0
    fi
  done

  local parent base candidate
  parent="$(dirname "$model_spec")"
  base="$(basename "$model_spec")"
  for candidate in \
    "${model_spec}-assistant" \
    "${parent}/${base}-assistant" \
    "${parent}/Muse-Glimmer-1.5-30B-NVFP4-assistant"; do
    if is_assistant_dir "$candidate"; then
      echo "$candidate"
      return 0
    fi
  done

  local slug hf_hub repo_dir snap
  slug="${BARE_DRAFTER_REPO//\//--}"
  hf_hub="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
  repo_dir="${hf_hub}/models--${slug}/snapshots"
  if [[ -d "$repo_dir" ]]; then
    for snap in "$repo_dir"/*; do
      if is_assistant_dir "$snap"; then
        echo "$snap"
        return 0
      fi
    done
  fi

  local ddir="$HOME/.cache/bare/models/${slug}"
  mkdir -p "$ddir"
  local auth=()
  if [[ -n "${HF_TOKEN:-}" ]]; then
    auth=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi
  local f
  for f in config.json hf_quant_config.json model.safetensors model.safetensors.index.json; do
    if [[ ! -f "$ddir/$f" ]]; then
      echo "Downloading ${BARE_DRAFTER_REPO}/${f} -> ${ddir}/${f}" >&2
      curl -fL --progress-bar -C - "${auth[@]}" \
        -o "$ddir/${f}.part" \
        "https://huggingface.co/${BARE_DRAFTER_REPO}/resolve/main/${f}"
      mv "$ddir/${f}.part" "$ddir/$f"
    fi
  done
  echo "$ddir"
}

ARGS=(
  serve "$BARE_MODEL"
  --host "$BARE_HOST"
  --port "$BARE_PORT"
  --mode "$BARE_MODE"
  --max-seq-len "$BARE_MAX_SEQ_LEN"
  --prefix-slots "$BARE_PREFIX_SLOTS"
)

if [[ "$BARE_SPEC" == "1" ]]; then
  RESOLVED_DRAFTER="$(ensure_dflash2_dir "$BARE_MODEL")"
  ARGS+=(--drafter "$RESOLVED_DRAFTER" --draft-steps "$BARE_DRAFT_STEPS")
  if [[ "$BARE_NO_SHORTLIST" == "1" ]]; then
    ARGS+=(--no-shortlist)
  elif [[ -n "$BARE_SHORTLIST_LEN" ]]; then
    ARGS+=(--shortlist-len "$BARE_SHORTLIST_LEN")
  fi
fi

if [[ -n "$BARE_BATCH_LANES" ]]; then
  ARGS+=(--batch-lanes "$BARE_BATCH_LANES")
fi
if [[ "$BARE_NVFP4_KV" == "1" ]]; then
  ARGS+=(--nvfp4-kv)
fi
if is_truthy "$BARE_DISABLE_VMM"; then
  ARGS+=(--no-vmm-kv)
fi
if is_truthy "$BARE_VMM_SHRINK"; then
  ARGS+=(--vmm-shrink)
fi
if [[ -n "${BARE_ADAPTER:-}" ]]; then
  ARGS+=(--adapter "$BARE_ADAPTER")
fi
if [[ -n "${BARE_MAX_MEM_GB:-}" ]]; then
  ARGS+=(--max-mem-gb "$BARE_MAX_MEM_GB")
fi
if [[ -n "$BARE_DEFAULT_TEMPERATURE" ]]; then
  ARGS+=(--default-temperature "$BARE_DEFAULT_TEMPERATURE")
fi
if [[ -n "$BARE_DEFAULT_TOP_P" ]]; then
  ARGS+=(--default-top-p "$BARE_DEFAULT_TOP_P")
fi
if [[ -n "$BARE_DEFAULT_TOP_K" ]]; then
  ARGS+=(--default-top-k "$BARE_DEFAULT_TOP_K")
fi
if [[ -n "$BARE_DEFAULT_PRESENCE_PENALTY" ]]; then
  ARGS+=(--default-presence-penalty "$BARE_DEFAULT_PRESENCE_PENALTY")
fi
if [[ -n "$BARE_DEFAULT_REPETITION_PENALTY" ]]; then
  ARGS+=(--default-repetition-penalty "$BARE_DEFAULT_REPETITION_PENALTY")
fi
if [[ -n "$BARE_SSD_CACHE_DIR" ]]; then
  ARGS+=(--ssd-cache-dir "$BARE_SSD_CACHE_DIR" --ssd-cache-gb "$BARE_SSD_CACHE_GB")
fi
if [[ -n "${BARE_CORS_ORIGIN:-}" ]]; then
  ARGS+=(--cors-origin "$BARE_CORS_ORIGIN")
fi

echo "Starting Muse Glimmer 1.5 30B on BARE ($BARE_HOST:$BARE_PORT, mode=$BARE_MODE)..."
nohup "$BARE_BIN" "${ARGS[@]}" >>"$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"

for _ in {1..240}; do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "BARE exited unexpectedly. Last log lines:" >&2
    tail -n 30 "$LOG_FILE" >&2
    rm -f "$PID_FILE"
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${BARE_PORT}/health" >/dev/null 2>&1; then
    echo "Ready on http://127.0.0.1:${BARE_PORT} (PID $PID)"
    exit 0
  fi
  sleep 0.5
done

echo "Timed out waiting for health check; inspect ./logs.sh" >&2
exit 1
