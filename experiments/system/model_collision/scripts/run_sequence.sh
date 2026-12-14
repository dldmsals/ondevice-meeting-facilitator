#!/usr/bin/env bash
# Run a sequence of experiments unattended with cool-downs, writing progress to logs/run_sequence.log.
# Usage: run_sequence.sh "<step> <step> ..."   steps: baseline E2 E3 E4 E5 E6 E7 P1..P6
#   nohup setsid scripts/run_sequence.sh "baseline E2 E3 E4 E5" > logs/run_sequence.log 2>&1 &
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
COOL="${COOL:-120}"
for s in $1; do
  echo "[$(date +%T)] === step $s"
  case "$s" in
    baseline) "$D/run_baseline_experiments.sh" 300 "$COOL" "qwen whisper whisper_small fd fl ke tts" 300 ;;
    E2|E3|E4|P1|P2|P3|P4|P5|P6) sleep "$COOL"; "$D/run_core_concurrent_experiment.sh" "$s" "${MEAS_OVERRIDE:-600}" 120 ;;
    E5) sleep "$COOL"; "$D/run_full_realistic_experiment.sh" 1800 120 E5-FullRealistic ;;
    E6) sleep "$COOL"; "$D/run_stress_experiment.sh" 600 0 ;;
    E7) sleep "$COOL"; "$D/run_full_realistic_experiment.sh" 3600 120 E7-Soak ;;
    *) echo "unknown step $s" ;;
  esac
done
echo "[$(date +%T)] SEQUENCE_DONE"
