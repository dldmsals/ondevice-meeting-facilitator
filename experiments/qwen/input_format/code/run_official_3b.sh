#!/usr/bin/env bash
# Download official Qwen2.5-3B-Instruct Q4_0 (user approved 2026-11-18) and run the same board eval as 1.5B (tag official_3b).
set -u
D=~/qwen/3b; F=$D/qwen2.5-3b-instruct-q4_0.gguf; LOG=$D/run_official_3b.log
SHA=670d82d0fbee6289b661eb323612c65bd2e97ec8c65cdbd9131aa44d30e9816a; SIZE=1997879712
say() { echo "[$(date "+%F %T")] $*" | tee -a $LOG; }
exec 9>/tmp/stt_board.lock; say "waiting lock"; flock 9; say "lock ok"
say "DOWNLOAD start"
wget -c -q -O $F https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_0.gguf; say "wget rc=$?"
[ "$(stat -c %s $F)" = "$SIZE" ] || { say "SIZE MISMATCH $(stat -c %s $F)"; exit 1; }
[ "$(sha256sum $F | cut -d" " -f1)" = "$SHA" ] || { say "SHA MISMATCH"; exit 1; }
say "DOWNLOAD ok size+sha256 match, md5 $(md5sum $F | cut -c1-12)"
bash ~/rubik-model-collision-followup/qwen_format/code/run_lora_eval.sh $F official_3b; say "eval rc=$?"
say "OFFICIAL3B_DONE"
