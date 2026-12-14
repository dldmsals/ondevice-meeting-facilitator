#!/usr/bin/env bash
# Concurrent (realistic load) experiments.
#   E2  core:        Qwen GPU + Whisper CPU + FaceDetection + FaceLandmark
#   E3  HTP:         FaceDetection + FaceLandmark + KoELECTRA
#   E4  CPU:         Whisper + TTS            (ODAS optional, not built)
#   P1..P6 pairwise: Qwen+Whisper, Qwen+Vision, Whisper+Vision, FaceLandmark+KoELECTRA, Whisper+TTS, Whisper+ODAS
# Usage: run_core_concurrent_experiment.sh <E2|E3|E4|P1..P6> [measure_s=600] [warmup_s=120]
set -uo pipefail
source "$(dirname "$0")/lib_experiment.sh"
WHICH="${1:-E2}"; MEAS_S="${2:-600}"; WARM_S="${3:-120}"
case "$WHICH" in
  E2) ID=E2-Core;           SET="qwen whisper fd fl" ;;
  E3) ID=E3-HTP;            SET="fd fl ke" ;;
  E4) ID=E4-CPU;            SET="whisper tts" ;;
  P1) ID=P1-Qwen+Whisper;   SET="qwen whisper" ;;
  P2) ID=P2-Qwen+Vision;    SET="qwen fd fl" ;;
  P3) ID=P3-Whisper+Vision; SET="whisper fd fl" ;;
  P4) ID=P4-Landmark+KoELECTRA; SET="fl ke" ;;
  P5) ID=P5-Whisper+TTS;    SET="whisper tts" ;;
  P6) ID=P6-Whisper+ODAS;      SET="whisper odas" ;;
  E4b) ID=E4b-CPU-Melo-ODAS;   SET="whisper melo odas" ;;
  *) echo "unknown experiment $WHICH"; exit 2 ;;
esac
case " $SET " in *" melo "*) BARRIER_S=180 ;; *" qwen "*) BARRIER_S=30 ;; *) BARRIER_S=10 ;; esac   # MeloTTS needs ~2 min to load + first synth
exp_begin "$ID" concurrent "$MEAS_S" "$WARM_S"
for m in $SET; do exp_model "$m" realistic; done
exp_run
