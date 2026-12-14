#!/usr/bin/env bash
# Follow-up affinity experiments (core layout from `lscpu -e`: cpu0-3 Cortex-A55, cpu4-6 Cortex-A78, cpu7 Cortex-A78 prime).
#   A1-Whisper-A78 : Whisper alone pinned to cpu4-7
#   A2-Whisper-A55 : Whisper alone pinned to cpu0-3
#   E8-FullRealistic-WhisperA78 : E5 load, only Whisper pinned to cpu4-7
# Usage: run_affinity_experiments.sh [single_measure_s=180] [e8_measure_s=600]
set -uo pipefail
source "$(dirname "$0")/lib_experiment.sh"
S1="${1:-180}"; S8="${2:-600}"; COOL="${COOL:-120}"
for spec in "A1-Whisper-A78 4-7" "A2-Whisper-A55 0-3"; do
  set -- $spec
  sleep "$COOL"; BARRIER_S=10
  export WHISPER_TASKSET="$2"
  exp_begin "$1" baseline "$S1" 0; exp_model whisper realistic; exp_run
done
sleep "$COOL"; BARRIER_S=30; export WHISPER_TASKSET=4-7
exp_begin E8-FullRealistic-WhisperA78 concurrent "$S8" 120
for m in qwen whisper fd fl ke tts; do exp_model "$m" realistic; done
exp_run
unset WHISPER_TASKSET
echo "[$(date +%T)] AFFINITY_DONE"
