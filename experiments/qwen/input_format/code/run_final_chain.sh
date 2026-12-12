#!/usr/bin/env bash
# Q5 latency (dev), final test (both locked configs), Q6 replay (both), Q5 under load. Progress -> results_v2/run_final.log
B=~/rubik-model-collision-followup; P=~/rubik-model-collision; Q=$B/qwen_format; O=$Q/results_v2; PY=$B/.venv/bin/python; LOG=$O/run_final.log
say() { echo "[$(date +%T)] $*" | tee -a $LOG; }
E="$PY $Q/code/qwen_format_exp2.py"
say "START q5 nocache";  $E q5 --data dev --conds $Q/code/final_best.json --cache 0 --tag nocache --resume 1 >> $O/stdout_final.log 2>&1; say "END rc=$?"
say "START q5 cache";    $E q5 --data dev --conds $Q/code/final_best.json --cache 1 --tag cache   --resume 1 >> $O/stdout_final.log 2>&1; say "END rc=$?"
say "START final test";  $E final --data test --conds $Q/code/final_both.json --cache 1 --tag locked --resume 1 >> $O/stdout_final.log 2>&1; say "END rc=$?"
say "START q6 replay";   $PY $Q/code/q6_replay.py --conds $Q/code/final_both.json --tag q6_replay >> $O/stdout_final.log 2>&1; say "END rc=$?"
CFG=$O/bg_whisper.json
python3 - <<PY
import json; c=json.load(open("$B/configs/base.json"))
c.update(exp_id="qf_whisper_bg", out="$O/bg_whisper", loops=3, duration_s=1500, affinity={"whisper":"4-7","vad":"0-3","producer":"0-3","decision":"0-3"})
json.dump(c, open("$CFG","w"))
PY
rm -rf $O/bg_whisper
setsid $PY $B/src/pipeline.py $CFG > $O/bg_whisper.log 2>&1 & WP=$!; sleep 25
setsid $P/.venv/bin/python $P/src/koelectra_benchmark.py --mode stress --duration 1500 --out $O/bg_koelectra.csv > $O/bg_koelectra.stdout.log 2> $O/bg_koelectra.stderr.log & KP=$!; sleep 10
say "START q5 load (whisper+koelectra bg)"; $E q5 --data dev --conds $Q/code/final_best.json --cache 1 --tag load --resume 1 >> $O/stdout_final.log 2>&1; say "END rc=$?"
kill -TERM -- -$KP 2>/dev/null; kill -TERM $WP 2>/dev/null; sleep 20; kill -KILL -- -$WP 2>/dev/null; true
say "ALL_DONE"
