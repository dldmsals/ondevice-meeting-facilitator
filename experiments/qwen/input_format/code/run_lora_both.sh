#!/usr/bin/env bash
C=~/rubik-model-collision-followup/qwen_format/code; L=~/rubik-model-collision-followup/qwen_format/results_v2/run_lora_both.log
$C/run_lora_eval.sh ~/qwen/lora/qwen2.5-1.5b-instruct-lora-v1-q4_0.gguf lora_v1; echo "[$(date +%T)] lora_v1 rc=$?" >> $L
$C/run_lora_eval.sh ~/qwen/lora/qwen2.5-1.5b-instruct-selfquant-q4_0.gguf selfquant; echo "[$(date +%T)] selfquant rc=$?" >> $L
echo "[$(date +%T)] ALL_DONE" >> $L
