#!/bin/bash
#SBATCH -J e10b_smoke
#SBATCH -o logs/%x.%j.out
#SBATCH -t 00:20:00
#SBATCH -p base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
set -euo pipefail
PROJ=/scratch/$USER/sw_meeting
export HF_HOME=/scratch/$USER/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export TORCH_HOME=/scratch/$USER/.cache/torch
mkdir -p logs "$PROJ/out/e10b"
set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate swmeet
set -u
# 본 학습 전 짧은 확인: 2,000쌍 1에폭
python -u "$PROJ/code/train_e10b.py" \
  --data "$PROJ/data/e10b/W8" \
  --out  "$PROJ/out/e10b/_smoke" \
  --epochs 1 --limit 2000
