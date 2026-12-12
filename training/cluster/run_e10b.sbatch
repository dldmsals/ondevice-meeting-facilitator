#!/bin/bash
#SBATCH -J e10b_ce
#SBATCH -o logs/%x.%A_%a.out
#SBATCH -t 03:00:00
#SBATCH -p base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-5

# E10 2차 — 생성 회의 LLM 라벨로 학습, dev 입력(라벨 없음)에 예측만 쓴다. 채점은 맥에서.
# 연세 AI 데이터센터 규칙: 자원은 Slurm으로만 · CUDA_VISIBLE_DEVICES 직접 설정 금지 · 데이터·캐시는 /scratch
set -euo pipefail

CFGS=(W4 W6 W8 W10 W12 W8_disjoint)
C=${CFGS[$SLURM_ARRAY_TASK_ID]}

PROJ=/scratch/$USER/sw_meeting
export HF_HOME=/scratch/$USER/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export TORCH_HOME=/scratch/$USER/.cache/torch
mkdir -p logs "$PROJ/out/e10b"

set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate swmeet
set -u

echo "[작업] $C  (array $SLURM_ARRAY_TASK_ID / job $SLURM_JOB_ID)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -u "$PROJ/code/train_e10b.py" \
  --data "$PROJ/data/e10b/$C" \
  --out  "$PROJ/out/e10b/$C" \
  --model klue/roberta-base \
  --max-len 512 --batch 32 --epochs 3 --lr 2e-5
