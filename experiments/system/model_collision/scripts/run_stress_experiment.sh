#!/usr/bin/env bash
# E6 full stress: every model back-to-back. Aborts on temperature >= ABORT_TEMP_C (default 100 C),
# kernel OOM messages, or any benchmark process exiting with an error.
# Usage: run_stress_experiment.sh [measure_s=600] [warmup_s=0]
set -uo pipefail
source "$(dirname "$0")/lib_experiment.sh"
MEAS_S="${1:-600}"; WARM_S="${2:-0}"
BARRIER_S=30; STOP_ON_CRASH=1
exp_begin E6-Stress stress "$MEAS_S" "$WARM_S"
for m in qwen whisper fd fl tts; do exp_model "$m" stress; done
exp_model ke stress2
exp_run
