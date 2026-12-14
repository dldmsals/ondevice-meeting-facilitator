#!/usr/bin/env bash
# Q1-Q3 grid, then Q5 cache runs (alone / with Whisper + KoELECTRA background load). Progress -> results/run_q.log
set -uo pipefail
B=~/rubik-model-collision-followup; Q=$B/qwen_format; O=$Q/results; PY=$B/.venv/bin/python; P=~/rubik-model-collision
LOG=$O/run_q.log; say() { echo "[$(date +%T)] $*" | tee -a $LOG; }
say "START grid"; $PY $Q/code/qwen_format_exp.py grid >> $O/stdout_grid.log 2>&1; say "END grid rc=$?"
say "START cache alone"; $PY $Q/code/qwen_format_exp.py cache --tag alone >> $O/stdout_cache.log 2>&1; say "END cache alone rc=$?"
# background load identical to unlabeled E6-4 D3: resident Whisper pipeline (cpu4-7) + KoELECTRA HTP 1 req/s
CFG=$O/bg_whisper.json
python3 - <<PY
import json; c=json.load(open("$B/configs/base.json"))
c.update(exp_id="qf_whisper_bg", out="$O/bg_whisper", loops=2, duration_s=900, affinity={"whisper":"4-7","vad":"0-3","producer":"0-3","decision":"0-3"})
json.dump(c, open("$CFG","w"))
PY
rm -rf $O/bg_whisper
setsid $PY $B/src/pipeline.py $CFG > $O/bg_whisper.log 2>&1 & WP=$!; sleep 25
setsid $P/.venv/bin/python $P/src/koelectra_benchmark.py --mode stress --duration 900 --out $O/bg_koelectra.csv > $O/bg_koelectra.stdout.log 2> $O/bg_koelectra.stderr.log & KP=$!; sleep 10
say "START cache load"; $PY $Q/code/qwen_format_exp.py cache --tag load >> $O/stdout_cache.log 2>&1; say "END cache load rc=$?"
kill -TERM -- -$KP 2>/dev/null; kill -TERM $WP 2>/dev/null; sleep 20; kill -KILL -- -$WP 2>/dev/null; true
say "ALL_DONE"
