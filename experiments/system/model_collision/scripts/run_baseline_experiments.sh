#!/usr/bin/env bash
# E0 idle baseline + E1 single-model baselines (realistic load), with a cool-down between runs.
# Usage: run_baseline_experiments.sh [measure_s=300] [cooldown_s=120] [models="qwen whisper fd fl ke tts"] [idle_s=300]
set -uo pipefail
source "$(dirname "$0")/lib_experiment.sh"
MEAS_S="${1:-300}"; COOL="${2:-120}"; LIST="${3:-qwen whisper fd fl ke tts}"; IDLE="${4:-300}"

if [ "$IDLE" -gt 0 ]; then
  exp_begin E0-Idle baseline "$IDLE" 0
  exp_run_idle() {  # monitor only
    setsid "$ROOT/scripts/monitor_system.sh" "$OUT/system" "$EXP_ID" "$IDLE" > "$OUT/monitor.log" 2>&1
    echo "abort_reason=none" >> "$OUT/env_snapshot.txt"; echo "[$(date +%T)] E0-Idle finished"
  }
  exp_run_idle
fi
declare -A NAME=([qwen]=Qwen [whisper]=Whisper [whisper_small]=WhisperSmall [fd]=FaceDetection [fl]=FaceLandmark [ke]=KoELECTRA [tts]=TTS)
for m in $LIST; do
  echo "[$(date +%T)] cool-down ${COOL}s"; sleep "$COOL"
  [ "$m" = qwen ] && BARRIER_S=30 || BARRIER_S=10
  exp_begin "E1-${NAME[$m]}" baseline "$MEAS_S" 0
  exp_model "$m" realistic
  exp_run
done
