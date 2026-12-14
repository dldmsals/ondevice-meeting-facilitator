#!/usr/bin/env bash
# Few-shot v2 system prompt (user request 2026-10-24): dev 160 -> test 80 -> replay M01,M02,M07,M08. Config fixed by user, not tuned on dev.
B=~/rubik-model-collision-followup; Q=$B/qwen_format; O=$Q/results_v2; PY=$B/.venv/bin/python; LOG=$O/run_fewshot.log
say() { echo "[$(date +%T)] $*" | tee -a $LOG; }
E="$PY $Q/code/qwen_format_exp2.py"
say "START dev";    $E q5 --data dev  --conds $Q/code/fewshot_v2.json --cache 1 --tag fewshot_v2 --resume 1 >> $O/stdout_fewshot.log 2>&1; say "END rc=$?"
say "START test";   $E final --data test --conds $Q/code/fewshot_v2.json --cache 1 --tag fewshot_v2 --resume 1 >> $O/stdout_fewshot.log 2>&1; say "END rc=$?"
say "START replay"; $PY $Q/code/q6_replay.py --conds $Q/code/fewshot_v2.json --tag q6_fewshot_v2 >> $O/stdout_fewshot.log 2>&1; say "END rc=$?"
say "ALL_DONE"
