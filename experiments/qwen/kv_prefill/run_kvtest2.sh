#!/usr/bin/env bash
# 지원 KV test stage 2 (2026-12-01): after stage 1 (run.log ALL_DONE), variants E then C on the same 130 points.
set -u
D=~/stt_live/kvtest; cd "$D"
say() { echo "[$(TZ=Asia/Seoul date "+%F %T KST")] $*"; }
until grep -q -E "ALL_DONE|failed|mismatch" run.log; do sleep 20; done
grep -q ALL_DONE run.log || { say "stage 1 did not finish"; exit 1; }
exec 9>/tmp/stt_board.lock; say "lock wait"; flock 9; say "lock got"
for V in E C; do say "VARIANT $V"; python3 kv_variant_test.py --inputs dev_ext_in.jsonl --out var_$V.jsonl --variant $V; say "VARIANT $V rc=$?"; done
say "ALL_DONE2"
