#!/usr/bin/env bash
Q=~/rubik-model-collision-followup/qwen_format; LOG=$Q/results_v2/run_p1.log
echo "[$(date +%T)] START p1 dev" >> $LOG
~/rubik-model-collision-followup/.venv/bin/python $Q/code/p1_reform.py --data dev --tag p1_dev >> $Q/results_v2/stdout_p1.log 2>&1
echo "[$(date +%T)] END rc=$?" >> $LOG; echo "[$(date +%T)] ALL_DONE" >> $LOG
