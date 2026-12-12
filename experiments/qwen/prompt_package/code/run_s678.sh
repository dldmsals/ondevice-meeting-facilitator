#!/usr/bin/env bash
E=~/rubik-model-collision-followup/qwen_eseries; PY=~/rubik-model-collision-followup/.venv/bin/python; C=$E/code; LOG=$E/results/run_s678.log
say() { echo "[$(date +%T)] $*" | tee -a $LOG; }
run() { say "START $*"; $PY $C/e_runner.py "$@" >> $E/results/stdout_s678.log 2>&1; say "END rc=$?"; }
run cases --data dev --configs $C/cfg_e6.json --tag e6_dev
run cases --data dev --ids $C/ids/pilot12.txt --configs $C/cfg_e6b.json --elapsed-values 0,119,120,121,never --tag e6_boundary
run cases --data dev --ids $C/ids/e7_48.txt --configs $C/cfg_e7.json --tag e7_dev
run replay --meetings M01,M02 --configs $C/cfg_e8.json --tag e8_replay_dev
say "START stateful"; $PY $C/e_stateful.py >> $E/results/stdout_s678.log 2>&1; say "END rc=$?"
say "ALL_DONE"
