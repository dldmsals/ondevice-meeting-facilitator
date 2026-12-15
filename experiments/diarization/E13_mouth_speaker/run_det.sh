#!/bin/sh
# E13 2번: 360° 두 띠 화면에서 BlazeFace(팀 공용 pipeline 검출기) — 화면 전체 / 타일. 4프레임마다(600프레임)
cd ~/meeting_ai/E13
run() { n=$1; shift; echo "== $n $(date -u +%T)"; taskset -c 0-3 .venv/bin/python detector_compare.py --replay replay --every 4 --out 결과/det_$n "$@" > 결과/det_$n.log 2>&1; grep -E "^\{" 결과/det_$n.log; }
run blaze_full_t05 --mode full --thr 0.5
run blaze_full_t03 --mode full --thr 0.3
run blaze_tiles_t05 --mode tiles --thr 0.5
echo DET_DONE
