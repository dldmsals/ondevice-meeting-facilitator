#!/usr/bin/env bash
# E5 full realistic load (all models), or E7 soak with the same load.
# Usage: run_full_realistic_experiment.sh [measure_s=1800] [warmup_s=120] [exp_id=E5-FullRealistic]
#        run_full_realistic_experiment.sh 3600 120 E7-Soak
set -uo pipefail
source "$(dirname "$0")/lib_experiment.sh"
MEAS_S="${1:-1800}"; WARM_S="${2:-120}"; ID="${3:-E5-FullRealistic}"
BARRIER_S=30
exp_begin "$ID" concurrent "$MEAS_S" "$WARM_S"
for m in qwen whisper fd fl ke tts; do exp_model "$m" realistic; done
exp_run
