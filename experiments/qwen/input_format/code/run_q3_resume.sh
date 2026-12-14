#!/usr/bin/env bash
# resume Q3 part B after reboot, then part C. Progress -> results_v2/run_q3.log
Q=~/rubik-model-collision-followup/qwen_format; PY=~/rubik-model-collision-followup/.venv/bin/python; LOG=$Q/results_v2/run_q3.log
say() { echo "[$(date +%T)] $*" | tee -a $LOG; }
say "RESUME q3 partB (board rebooted, IP 192.168.35.223)"; $PY $Q/code/qwen_format_exp2.py q3 --data dev --conds $Q/code/q3_partB.json --tag partB --resume 1 >> $Q/results_v2/stdout_q3.log 2>&1; say "END q3 partB rc=$?"
say "START q3 partC"; $PY $Q/code/qwen_format_exp2.py q3 --data dev --conds $Q/code/q3_partC.json --tag partC --resume 1 >> $Q/results_v2/stdout_q3.log 2>&1; say "END q3 partC rc=$?"
say "ALL_DONE"
