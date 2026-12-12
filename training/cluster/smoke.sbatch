#!/bin/bash
#SBATCH -J e10_smoke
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
mkdir -p logs "$PROJ/out"

# .bashrc 에 conda init 이 없으므로 conda.sh 를 직접 읽는다.
# conda 활성화 스크립트가 미정의 변수(MKL_INTERFACE_LAYER)를 참조하므로 그 구간만 set -u 를 끈다.
set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate swmeet
set -u

# 본 학습 전 짧은 확인: 쌍 2,000개로 1에폭만
python -u "$PROJ/code/train_ce.py" \
  --data "$PROJ/data/turn6" \
  --out  "$PROJ/out/_smoke" \
  --epochs 1 --limit 2000
