#!/usr/bin/env bash
# 지원 C + short answer test (2026-12-01): lock, md5, smoke 3, then 130.
set -u
D=~/stt_live/kvtest; cd "$D"
say() { echo "[$(TZ=Asia/Seoul date "+%F %T KST")] $*"; }
exec 9>/tmp/stt_board.lock; say "lock wait"; flock 9; say "lock got"
GOT=$(md5sum ~/qwen/lora/qwen2.5-1.5b-eunmin-lora-v02-q4_0.gguf | cut -d' ' -f1)
[ "$GOT" = 575310d2c2f17a16866b760cc7dae224 ] || { say "md5 mismatch $GOT"; exit 1; }
say "SMOKE"; rm -f short_smoke.jsonl
python3 kv_short_test.py --inputs dev_ext_in.jsonl --out short_smoke.jsonl --limit 3; say "SMOKE rc=$?"
[ "$(wc -l < short_smoke.jsonl 2>/dev/null || echo 0)" = 3 ] || { say "smoke failed"; exit 1; }
say "FULL"; python3 kv_short_test.py --inputs dev_ext_in.jsonl --out short_C.jsonl; say "FULL rc=$?"
say "ALL_DONE3"
