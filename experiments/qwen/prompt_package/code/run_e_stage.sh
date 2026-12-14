#!/usr/bin/env bash
# usage: run_e_stage.sh <stage_name> "<cmd args 1>" ["<cmd args 2>" ...]   each arg string is passed to e_runner.py
E=~/rubik-model-collision-followup/qwen_eseries; PY=~/rubik-model-collision-followup/.venv/bin/python; ST=$1; shift
LOG=$E/results/run_$ST.log; say() { echo "[$(date +%T)] $*" | tee -a $LOG; }
for args in "$@"; do say "START $args"; $PY $E/code/e_runner.py $args >> $E/results/stdout_$ST.log 2>&1; say "END rc=$?"; done
say "ALL_DONE"
