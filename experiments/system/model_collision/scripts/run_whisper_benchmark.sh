#!/usr/bin/env bash
# Usage: run_whisper_benchmark.sh <realistic|stress> <duration_s> <exp_id> <out_dir> [start_at] [warmup_s] [model: base|small]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:-realistic}"; DUR="${2:-300}"; EXP="${3:-adhoc}"; OUT="${4:-$ROOT/logs/baseline/$EXP}"
START_AT="${5:-0}"; WARM="${6:-0}"; M="${7:-base}"
mkdir -p "$OUT"
trap 'kill 0 2>/dev/null' INT TERM
# Optional CPU affinity (only for the affinity follow-up experiments), e.g. WHISPER_TASKSET=4-7 (Cortex-A78 cores)
PIN=(); [ -n "${WHISPER_TASKSET:-}" ] && PIN=(taskset -c "$WHISPER_TASKSET")
exec "${PIN[@]}" timeout $(( ${DUR%.*} + ${WARM%.*} + 300 )) python3 "$ROOT/src/whisper_benchmark.py" --mode "$MODE" --duration "$DUR" \
  --warmup "$WARM" --start-at "$START_AT" --exp-id "$EXP" --out "$OUT/whisper_${M}.csv" \
  --model "$ROOT/models/whisper_models/ggml-${M}-q5_1.bin" --threads "${WHISPER_THREADS:-4}"
