#!/usr/bin/env bash
# Sequential follow-up experiments. Usage: run_followup_seq.sh "<step> ..." ; progress -> logs/followup_seq.log
set -uo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"; X="$R/.venv/bin/python $R/scripts/run_exp.py"; B="$R/configs/base.json"
for s in $1; do
  echo "[$(date +%T)] === $s"
  case "$s" in
    WA) $X WA-whisper-fullctx audio "$B" 0 '{"scale_audio_ctx": false}' ;;
    WB) $X WB-whisper-scaledctx audio "$B" 0 '{"scale_audio_ctx": true}' ;;
    X1) $X X1-VAD-Whisper audio "$B" 0 "{\"loops\": 2, \"scale_audio_ctx\": ${SCALE_CTX:-true}}" ;;
    X2) for t in 1 2 3; do $X X2-ODAS-Whisper audio "$B" $t '{"duration_s": 600, "loops": 2, "enable": {"odas": true}}'; done ;;
    C0) for t in 1 2 3; do $X C0-noaffinity affinity "$B" $t '{"duration_s": 300, "enable": {"odas": true, "tts": true}, "tts": {"period_s": 30}}'; done ;;
    C1) for t in 1 2 3; do $X C1-whisperA78 affinity "$B" $t '{"duration_s": 300, "enable": {"odas": true, "tts": true}, "tts": {"period_s": 30}, "affinity": {"whisper": "4-7", "odas": "0-3", "vad": "0-3", "tts": "0-3", "producer": "0-3", "decision": "0-3"}}'; done ;;
    C2) for t in 1 2 3; do $X C2-split affinity "$B" $t "{\"duration_s\": 300, \"enable\": {\"odas\": true, \"tts\": true}, \"tts\": {\"period_s\": 30}, \"affinity\": ${C2_AFF}}"; done ;;
    # ASR worker v4 (abort partial when a final is pending, partial every 3 s) with the chosen affinity, same load as C0-C2
    W4) for t in 1 2 3; do $X W4-worker-v4 affinity "$B" $t "{\"duration_s\": 300, \"whisper_bin\": \"whisper_worker_v4\", \"partial_step_s\": 3.0, \"enable\": {\"odas\": true, \"tts\": true}, \"tts\": {\"period_s\": 30}, \"affinity\": ${AFF}}"; done ;;
    # Qwen prompt sizes (standalone server, 10 measured requests each)
    QP) $R/.venv/bin/python $R/src/qwen_prompt_bench.py "$R/logs/qwen/QP-prompt-sizes" 10 8092 > "$R/logs/qwen_QP.stdout.log" 2>&1; echo "QP rc=$?" ;;
    QP3) $R/.venv/bin/python $R/src/qwen_prompt_bench.py "$R/logs/qwen/QP3-prompt-sizes-grammar-max24" 10 8092 24 > "$R/logs/qwen_QP3.stdout.log" 2>&1; echo "QP3 rc=$?" ;;
    GENB) $R/.venv/bin/python $R/src/gen_scenario.py scenario_B 1800 > "$R/logs/gen_scenario_B.log" 2>&1; echo "GENB rc=$?"; tail -1 "$R/logs/gen_scenario_B.log" | cut -c1-300 ;;
    # event-driven Qwen with the realistic background pipeline (15 min each); AFF = chosen affinity JSON
    QEN) $X QE-normal-120s qwen "$B" 0 "{\"duration_s\": 900, \"loops\": 3, \"enable\": {\"odas\": true, \"vision\": true, \"ke\": true, \"qwen\": true, \"tts\": true}, \"vision\": {\"detector\": \"${DET:-float_cpu}\"}, \"qwen\": {\"event_period_s\": 120, \"event_prompt\": \"${QPROMPT:-short}\"}, \"affinity\": ${AFF:-{\}}}" ;;
    QEB) $X QE-busy-30s qwen "$B" 0 "{\"duration_s\": 900, \"loops\": 3, \"enable\": {\"odas\": true, \"vision\": true, \"ke\": true, \"qwen\": true, \"tts\": true}, \"vision\": {\"detector\": \"${DET:-float_cpu}\"}, \"qwen\": {\"event_period_s\": 30, \"event_prompt\": \"${QPROMPT:-short}\"}, \"affinity\": ${AFF:-{\}}}" ;;
    # Qwen cancellation: a Qwen request starts 2-5 s before every single utterance
    QC) $X QC-cancel qwen "$B" ${QCT:-0} "{\"loops\": 2, \"enable\": {\"qwen\": true}, \"qwen\": {\"cancel_trials\": true, \"cancel_all_singles\": true, \"trial_prompt\": \"existing\", \"probe_after_cancel\": true}, \"affinity\": ${AFF:-{\}}}" ;;
    # TTS barge-in: cached TTS playback starts 0.5-2 s before every single utterance (software gating simulation)
    BI) $X BI-bargein tts "$B" ${BIT:-0} "{\"loops\": ${BIL:-2}, \"enable\": {\"tts\": true}, \"tts\": {\"bargein_trials\": true, \"bargein_all_singles\": true}, \"affinity\": ${AFF:-{\}}}" ;;
    DET) $R/.venv/bin/python $R/src/detector_eval.py "$R/logs/vision/DET-detector-eval" 300 > "$R/logs/vision_DET.stdout.log" 2>&1; echo "DET rc=$?" ;;
    # final 30-minute integration on scenario_B (1800 s)
    I30) $X I30-integration integration "$B" ${I30T:-0} "{\"scenario_wav\": \"$R/data/scenario_B_4ch.wav\", \"scenario_json\": \"$R/data/scenario_B.json\", \"loops\": 1, \"duration_s\": 1800, \"enable\": {\"odas\": true, \"vision\": true, \"ke\": true, \"qwen\": true, \"tts\": true}, \"vision\": {\"detector\": \"${DET:-float_cpu}\", \"candidate_fps\": 15, \"other_fps\": 3}, \"qwen\": {\"event_period_s\": 120, \"event_prompt\": \"${QPROMPT:-short}\", \"cancel_trials\": true, \"cancel_all_singles\": false, \"trial_prompt\": \"existing\"}, \"tts\": {\"bargein_trials\": true, \"bargein_all_singles\": false, \"qwen_result_mode\": \"cached\"}, \"affinity\": ${AFF:-{\}}}" ;;
    *) echo "unknown step $s" ;;
  esac
done
echo "[$(date +%T)] SEQ_DONE"
