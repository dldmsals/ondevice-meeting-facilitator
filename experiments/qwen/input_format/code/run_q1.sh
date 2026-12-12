#!/usr/bin/env bash
# Q1 on dev, split into two runs (<3 h each). Progress -> results_v2/run_q1.log
Q=~/rubik-model-collision-followup/qwen_format; PY=~/rubik-model-collision-followup/.venv/bin/python; LOG=$Q/results_v2/run_q1.log
mkdir -p $Q/results_v2; say() { echo "[$(date +%T)] $*" | tee -a $LOG; }
for p in A B; do
  say "START q1 part$p"; $PY $Q/code/qwen_format_exp2.py q1 --data dev --conds $Q/code/q1_part$p.json --tag part$p >> $Q/results_v2/stdout_q1.log 2>&1; say "END q1 part$p rc=$?"
done
say "ALL_DONE"
