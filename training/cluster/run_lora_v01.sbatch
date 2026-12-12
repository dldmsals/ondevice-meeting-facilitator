#!/bin/bash
#SBATCH -J qwen_lora
#SBATCH -o logs/%x.%j.out
#SBATCH -t 04:00:00
#SBATCH -p base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
# Qwen2.5-1.5B LoRA v0.1 (D-105) — 학습 → 병합 → GGUF f16 → Q4_0 (보드와 같은 llama.cpp f6da8cb86).
#   sbatch code/run_lora_v01.sbatch <이름> <train.jsonl> <val.jsonl> [추가 인자]
#   예) 스모크: sbatch code/run_lora_v01.sbatch smoke data/qwen_v01/lora/smoke_train.jsonl data/qwen_v01/lora/smoke_val.jsonl --epochs 1
# 연세 AI 데이터센터 규칙: 자원은 Slurm으로만 · CUDA_VISIBLE_DEVICES 직접 설정 금지 · 데이터·캐시는 /scratch · 계산 노드에서는 내려받지 않는다
set -euo pipefail
NAME=$1; TR=$2; VA=$3; shift 3
PROJ=/scratch/$USER/sw_meeting; L=/scratch/$USER/tools/llama.cpp
# 받은 원본 (로그인 노드에서 setup_qwenlora.sh로 받음, revision 989aa79) — 계산 노드에서는 내려받지 않으려고 경로를 직접 준다
BASE=/scratch2/$USER/.cache/huggingface/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set +u; source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate qwenlora; set -u
cd "$PROJ"; O=out/qwen_lora_$NAME; mkdir -p "$O" logs
echo "[작업] $NAME job $SLURM_JOB_ID"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u code/train_lora_v01.py --base "$BASE" --train "$TR" --val "$VA" --out "$O" "$@"
python -u code/merge_lora_v01.py --base "$BASE" --adapter "$O/adapter" --out "$O/merged"
python -u "$L/convert_hf_to_gguf.py" "$O/merged" --outtype f16 --outfile "$O/lora-f16.gguf"
"$L/build/bin/llama-quantize" "$O/lora-f16.gguf" "$O/qwen2.5-1.5b-instruct-lora-$NAME-q4_0.gguf" Q4_0
rm -f "$O/lora-f16.gguf"
ls -la "$O"; md5sum "$O"/*.gguf
echo "[끝] $NAME"
