#!/bin/bash
#SBATCH -J e10b_fold
#SBATCH -o logs/%x.%A_%a.out
#SBATCH -t 01:00:00
#SBATCH -p base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4

# E10 2차 교차 예측 — 묶음 k를 빼고 학습(D-103과 같은 W4·2에폭), 묶음 k 회의의 턴별 관련 확률을 쓴다.
# 연세 AI 데이터센터 규칙: 자원은 Slurm으로만 · CUDA_VISIBLE_DEVICES 직접 설정 금지 · 데이터·캐시는 /scratch
set -euo pipefail
K=$SLURM_ARRAY_TASK_ID
PROJ=/scratch/$USER/sw_meeting
export HF_HOME=/scratch/$USER/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export TORCH_HOME=/scratch/$USER/.cache/torch
mkdir -p logs "$PROJ/out/e10b_folds"
set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate swmeet
set -u
echo "[작업] F$K (job $SLURM_JOB_ID)"
python -u "$PROJ/code/train_e10b.py" \
  --data "$PROJ/data/e10b_folds/F$K" \
  --out  "$PROJ/out/e10b_folds/F$K" \
  --model klue/roberta-base \
  --max-len 512 --batch 32 --epochs 2 --lr 2e-5
# 예측만 필요하다 — 체크포인트는 지운다
rm -rf "$PROJ/out/e10b_folds/F$K/ep1" "$PROJ/out/e10b_folds/F$K/ep2"
