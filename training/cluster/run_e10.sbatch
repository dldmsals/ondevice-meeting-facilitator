#!/bin/bash
#SBATCH -J e10_ce
#SBATCH -o logs/%x.%A_%a.out
#SBATCH -t 03:00:00
#SBATCH -p base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4

# 연세 AI 데이터센터 규칙
#  - 자원은 Slurm으로만 (sbatch)
#  - CUDA_VISIBLE_DEVICES 를 직접 설정하지 않는다
#  - 큰 데이터·캐시는 /home 이 아니라 NAS(/scratch)에
set -euo pipefail

TURNS=(4 6 8 10 12)
N=${TURNS[$SLURM_ARRAY_TASK_ID]}

PROJ=/scratch/$USER/sw_meeting
export HF_HOME=/scratch/$USER/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export TORCH_HOME=/scratch/$USER/.cache/torch
mkdir -p logs "$PROJ/out"

# .bashrc 에 conda init 이 없으므로 conda.sh 를 직접 읽는다.
# conda 활성화 스크립트가 미정의 변수(MKL_INTERFACE_LAYER)를 참조하므로 그 구간만 set -u 를 끈다.
set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate swmeet
set -u

echo "[작업] turn$N  (array $SLURM_ARRAY_TASK_ID / job $SLURM_JOB_ID)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -u "$PROJ/code/train_ce.py" \
  --data "$PROJ/data/turn$N" \
  --out  "$PROJ/out/turn$N" \
  --model klue/roberta-base \
  --max-len 512 --batch 32 --epochs 3 --lr 2e-5
