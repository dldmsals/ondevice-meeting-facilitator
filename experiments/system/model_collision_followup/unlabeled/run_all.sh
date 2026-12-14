#!/usr/bin/env bash
# Run all unlabeled experiments sequentially. Progress -> results/unlabeled_experiments/run_all.log
# Usage: nohup setsid unlabeled/run_all.sh "e1 e2 e4 e3 e5 e6cold e6len e6conc ke" > /dev/null 2>&1 &
set -uo pipefail
B=~/rubik-model-collision-followup; P=~/rubik-model-collision
U=$B/unlabeled; O=$B/results/unlabeled_experiments; PY=$B/.venv/bin/python
mkdir -p $O; LOG=$O/run_all.log
say() { echo "[$(date +%T)] $*" | tee -a $LOG; }
run() { say "START $*"; $PY $U/unlabeled_exp.py "$@" >> $O/stdout_$1.log 2>&1; say "END $* rc=$?"; }
for s in $1; do
  case $s in
    e1) run e1 --reps 3 ;;
    e2) run e2 --reps 3 ;;
    e4) run e4 --reps 3 ;;
    e3) run e3 --window 8 ;;
    e5) run e5 --reps 10 ;;
    e6cold) run e6cold --cycles 3 --warm 5 ;;
    e6len) run e6len --reps 10 ;;
    e6conc)
      rm -f $O/E6_4_concurrency_rows.jsonl
      run e6conc --cond D1_qwen_only --reps 15
      # D2: + resident Whisper pipeline (VAD + whisper_worker_v4, Whisper on cpu4-7 as in the follow-up C1 setup)
      CFG=$O/e6_whisper_bg.json
      python3 - <<PY
import json; c=json.load(open("$B/configs/base.json"))
c.update(exp_id="e6_whisper_bg", out="$O/bg_whisper", loops=2, duration_s=900, affinity={"whisper":"4-7","vad":"0-3","producer":"0-3","decision":"0-3"})
json.dump(c, open("$CFG","w"))
PY
      rm -rf $O/bg_whisper
      setsid $PY $B/src/pipeline.py $CFG > $O/bg_whisper.log 2>&1 & WP=$!; sleep 25
      run e6conc --cond D2_qwen+whisper --reps 15
      # D3: + KoELECTRA int8 on HTP (parent benchmark, 1 request/s)
      setsid $P/.venv/bin/python $P/src/koelectra_benchmark.py --mode stress --duration 600 --out $O/bg_koelectra.csv > $O/bg_koelectra.stdout.log 2> $O/bg_koelectra.stderr.log & KP=$!; sleep 10
      run e6conc --cond D3_qwen+whisper+koelectra --reps 15
      kill -TERM -- -$KP 2>/dev/null; kill -TERM $WP 2>/dev/null; sleep 20; kill -KILL -- -$WP 2>/dev/null; true ;;
    ke)
      for n in 256 512; do
        f=$B/models/koelectra_seq$n/koelectra_small_seq${n}_int8.tflite
        [ -f $f ] || { say "convert seq$n"; $P/.venv-convert/bin/python $U/convert_koelectra_seq.py $n >> $O/ke_convert.log 2>&1; say "convert seq$n rc=$?"; }
      done
      : > $O/E6_3_koelectra_bench.log
      for n in 128 256 512; do
        f=$B/models/koelectra_seq$n/koelectra_small_seq${n}_int8.tflite; [ $n = 128 ] && f=$P/models/koelectra/koelectra_small_seq128_int8.tflite
        for be in htp cpu; do
          echo "### seq=$n backend=$be file=$f" >> $O/E6_3_koelectra_bench.log
          if [ $be = htp ]; then
            timeout 600 benchmark_model --graph=$f --num_runs=50 --warmup_runs=5 --external_delegate_path=/usr/lib/libQnnTFLiteDelegate.so --external_delegate_options='backend_type:htp' --report_peak_memory_footprint=true >> $O/E6_3_koelectra_bench.log 2>&1
          else
            timeout 900 benchmark_model --graph=$f --num_runs=20 --warmup_runs=2 --num_threads=4 --report_peak_memory_footprint=true >> $O/E6_3_koelectra_bench.log 2>&1
          fi
          echo "### rc=$?" >> $O/E6_3_koelectra_bench.log
        done
      done
      say "ke done" ;;
  esac
done
say "ALL_DONE"
