#!/usr/bin/env bash
# 지원 KV prefill-ahead test (2026-12-01). Waits for the board lock, checks the model md5, runs smoke (3) then full (130).
# Separate llama-server 8098 is started/stopped inside the python script. Existing 8080 and model files untouched.
set -u
D=~/stt_live/kvtest; cd "$D"
say() { echo "[$(TZ=Asia/Seoul date "+%F %T KST")] $*"; }
exec 9>/tmp/stt_board.lock; say "lock wait"; flock 9; say "lock got"
WANT=575310d2c2f17a16866b760cc7dae224
GOT=$(md5sum ~/qwen/lora/qwen2.5-1.5b-eunmin-lora-v02-q4_0.gguf | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { say "md5 mismatch $GOT"; exit 1; }
cp ~/eunmin_작업/실험/E15_qwen_v01/dev_ext_in.jsonl "$D/dev_ext_in.jsonl"
say "SMOKE"; rm -f smoke.jsonl
python3 kv_prefill_test.py --inputs dev_ext_in.jsonl --out smoke.jsonl --limit 3; say "SMOKE rc=$?"
[ "$(wc -l < smoke.jsonl)" = 3 ] || { say "smoke failed"; exit 1; }
say "FULL"
python3 kv_prefill_test.py --inputs dev_ext_in.jsonl --out full.jsonl; say "FULL rc=$?"
say "ALL_DONE"
