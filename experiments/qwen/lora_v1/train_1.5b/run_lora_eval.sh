#!/usr/bin/env bash
# Board-side evaluation of a LoRA GGUF with the Q final config (FINAL_TOK120, same prompt/grammar/window), test run ONCE.
# usage: run_lora_eval.sh <gguf path under ~/qwen/lora/> <tag>     e.g. run_lora_eval.sh ~/qwen/lora/qwen2.5-1.5b-instruct-lora-v1-q4_0.gguf lora_v1
# Existing model ~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf and llama-server are not touched; the model is passed via QWEN_MODEL.
set -u
G=$1; T=$2; B=~/rubik-model-collision-followup; Q=$B/qwen_format; O=$Q/results_v2; PY=$B/.venv/bin/python; LOG=$O/run_$T.log
say() { echo "[$(date +%T)] $*" | tee -a $LOG; }
[ -f "$G" ] || { say "model not found: $G"; exit 1; }
export QWEN_MODEL=$G
say "MODEL $G md5 $(md5sum $G | cut -c1-12)"
say "START dev (sanity, M06 only unseen)"; $PY $Q/code/qwen_format_exp2.py q5 --data dev --conds $Q/code/final_best.json --cache 1 --tag $T --resume 1 >> $O/stdout_$T.log 2>&1; say "END rc=$?"
say "START test (once)"; $PY $Q/code/qwen_format_exp2.py final --data test --conds $Q/code/final_best.json --cache 1 --tag $T --resume 1 >> $O/stdout_$T.log 2>&1; say "END rc=$?"
say "START replay";      $PY $Q/code/q6_replay.py --conds $Q/code/final_best.json --tag q6_$T >> $O/stdout_$T.log 2>&1; say "END rc=$?"
say "ALL_DONE"
