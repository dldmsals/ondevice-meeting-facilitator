#!/usr/bin/env bash
# Wraps the EXISTING Qwen setup (binary, model and args are not modified):
#   ~/dev/llm/llama.cpp/build/bin/llama-server -m ~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf -ngl 99 -c 4096
# Usage: run_qwen_benchmark.sh <realistic|stress> <duration_s> <exp_id> <out_dir> [start_at_epoch] [warmup_s]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:-realistic}"; DUR="${2:-300}"; EXP="${3:-adhoc}"; OUT="${4:-$ROOT/logs/baseline/$EXP}"
START_AT="${5:-0}"; WARM="${6:-0}"; PORT="${QWEN_PORT:-8090}"
LLAMA_BIN="$HOME/dev/llm/llama.cpp/build/bin/llama-server"
QWEN_MODEL="$HOME/qwen/qwen2.5-1.5b-instruct-q4_0.gguf"
mkdir -p "$OUT"
SRV=""
cleanup() { if [ -n "$SRV" ]; then kill "$SRV" 2>/dev/null; sleep 1; kill -9 "$SRV" 2>/dev/null; fi; true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
"$LLAMA_BIN" -m "$QWEN_MODEL" --port "$PORT" --host 127.0.0.1 -ngl 99 -c 4096 > "$OUT/qwen_server.log" 2>&1 &
SRV=$!
echo "$SRV" > "$OUT/qwen_server.pid"
for i in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 "$SRV" 2>/dev/null || { echo "llama-server died during load" >&2; exit 1; }
  sleep 1
done
grep -aE 'using device|offloaded|buffer size' "$OUT/qwen_server.log" > "$OUT/qwen_backend.txt"
timeout $(( ${DUR%.*} + ${WARM%.*} + 300 )) python3 "$ROOT/src/qwen_benchmark.py" --mode "$MODE" --duration "$DUR" \
  --warmup "$WARM" --start-at "$START_AT" --exp-id "$EXP" --out "$OUT/qwen.csv" \
  --url "http://127.0.0.1:$PORT" --server-pid "$SRV" --prompts "$ROOT/data/text/qwen_prompts.json"
