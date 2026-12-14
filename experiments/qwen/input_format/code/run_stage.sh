#!/usr/bin/env bash
# usage: run_stage.sh <stage> <data> <partname> [<partname> ...]   conds from code/<stage>_<part>.json
Q=~/rubik-model-collision-followup/qwen_format; PY=~/rubik-model-collision-followup/.venv/bin/python; ST=$1; DATA=$2; shift 2
LOG=$Q/results_v2/run_$ST.log; say() { echo "[$(date +%T)] $*" | tee -a $LOG; }
for p in "$@"; do
  say "START $ST $p"; $PY $Q/code/qwen_format_exp2.py $ST --data $DATA --conds $Q/code/${ST}_$p.json --tag $p >> $Q/results_v2/stdout_$ST.log 2>&1; say "END $ST $p rc=$?"
done
say "ALL_DONE"
