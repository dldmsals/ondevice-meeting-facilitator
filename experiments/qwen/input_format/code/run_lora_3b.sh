#!/usr/bin/env bash
# 3B LoRA + 3B selfquant eval, then 1.5B LoRA re-run (new tag, same day latency). Same eval script as before.
set -u
D=~/qwen/3b; LOG=$D/run_lora_3b.log; E=~/rubik-model-collision-followup/qwen_format/code/run_lora_eval.sh
say() { echo "[$(TZ=Asia/Seoul date "+%F %T KST")] $*" | tee -a $LOG; }
exec 9>/tmp/stt_board.lock; say "waiting lock"; flock 9; say "lock ok"
chk() { [ "$(md5sum $1 | cut -d" " -f1)" = "$2" ] || { say "MD5 MISMATCH $1"; exit 1; }; say "md5 ok $1"; }
chk $D/qwen2.5-3b-instruct-lora-v1-q4_0.gguf 37a735180fe63f2034f5866a6409a83c
chk $D/qwen2.5-3b-instruct-selfquant-q4_0.gguf af0bd6a8fdbd09b3d494c5c98f23d8ac
say "START lora_3b_v1";  bash $E $D/qwen2.5-3b-instruct-lora-v1-q4_0.gguf lora_3b_v1;  say "END rc=$?"
say "START selfquant_3b"; bash $E $D/qwen2.5-3b-instruct-selfquant-q4_0.gguf selfquant_3b; say "END rc=$?"
say "START lora_v1_rerun1118"; bash $E ~/qwen/lora/qwen2.5-1.5b-instruct-lora-v1-q4_0.gguf lora_v1_rerun1118; say "END rc=$?"
say "LORA3B_DONE"
