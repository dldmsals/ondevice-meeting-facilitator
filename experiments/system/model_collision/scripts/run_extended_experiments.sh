#!/usr/bin/env bash
# Second round after installing libmecab-dev / ODAS build deps: MeloTTS Korean and ODAS added.
#   E1-MeloTTS, E1-ODAS                    single-model baselines (5 min)
#   P6-Whisper+ODAS                        pairwise (5 min + 2 min warmup)
#   E4b-CPU-Melo-ODAS                      Whisper + MeloTTS + ODAS (10 min + 2 min warmup)
#   E5b-FullRealistic-Melo-ODAS            Qwen + Whisper + FaceDet + Landmark + KoELECTRA + MeloTTS + ODAS (30 min)
#   E6b-Stress-All                         everything back-to-back (10 min, watchdog)
#   E7b-Soak-Melo-ODAS                     E5b load for 60 min, only if E5b finished without abort / crash
# Usage: run_extended_experiments.sh ["steps"]
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
source "$D/lib_experiment.sh"
COOL="${COOL:-120}"
STEPS="${1:-E1melo E1odas P6 E4b E5b E6b E7b}"
FULL="qwen whisper fd fl ke melo odas"

ok_run() {  # previous experiment finished without abort and all processes rc=0
  grep -q "abort_reason=none" "$1/env_snapshot.txt" && ! awk -F, 'NR>1 && $4!="0"' "$1/status.csv" | grep -q .
}

for s in $STEPS; do
  echo "[$(date +%T)] === step $s"; sleep "$COOL"
  case "$s" in
    E1melo) BARRIER_S=180; exp_begin E1-MeloTTS baseline 300 0; exp_model melo realistic; exp_run ;;
    E1odas) BARRIER_S=10;  exp_begin E1-ODAS baseline 300 0; exp_model odas realistic; exp_run ;;
    P6|E4b) "$D/run_core_concurrent_experiment.sh" "$s" "$([ "$s" = P6 ] && echo 300 || echo 600)" 120 ;;
    E5b) BARRIER_S=180; exp_begin E5b-FullRealistic-Melo-ODAS concurrent 1800 120
         for m in $FULL; do exp_model "$m" realistic; done; exp_run ;;
    E6b) BARRIER_S=180; STOP_ON_CRASH=1; exp_begin E6b-Stress-All stress 600 0
         for m in qwen whisper fd fl melo odas; do exp_model "$m" stress; done; exp_model ke stress2; exp_run
         STOP_ON_CRASH=0 ;;
    E7b) if ok_run "$ROOT/logs/concurrent/E5b-FullRealistic-Melo-ODAS"; then
           BARRIER_S=180; exp_begin E7b-Soak-Melo-ODAS concurrent 3600 120
           for m in $FULL; do exp_model "$m" realistic; done; exp_run
         else echo "E7b skipped: E5b did not pass the stability check"; fi ;;
    *) echo "unknown step $s" ;;
  esac
done
echo "[$(date +%T)] EXTENDED_DONE"
