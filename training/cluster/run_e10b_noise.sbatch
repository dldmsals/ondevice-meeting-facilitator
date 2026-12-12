#!/bin/bash
#SBATCH -J e10b_noise
#SBATCH -o logs/%x.%j.out
#SBATCH -t 01:30:00
#SBATCH -p base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
# 11-24 분류기 잡음 학습 (D-109): E10 2차 W4와 같은 설정에 학습·valid 창의 절반을 STT 잡음 10%(stt_noise.py, 실제 단어 섞음)로.
# 에폭마다 깨끗한 dev(학습 스크립트가 씀)와 잡음 dev(predict_e10b) 예측을 남긴다 — 라벨 없음, 채점은 맥에서.
#   sbatch --exclude=node05 code/run_e10b_noise.sbatch
set -euo pipefail
PROJ=/scratch/$USER/sw_meeting
export HF_HOME=/scratch/$USER/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export TORCH_HOME=/scratch/$USER/.cache/torch
C=W4_noise10
set +u; source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate swmeet; set -u
cd "$PROJ"; mkdir -p logs out/e10b
echo "[작업] $C job $SLURM_JOB_ID $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u code/train_e10b.py --data data/e10b/$C --out out/e10b/$C --model klue/roberta-base --max-len 512 --batch 32 --epochs 3 --lr 2e-5
for k in 1 2 3; do
  python -u code/predict_e10b.py --ckpt out/e10b/$C/ep$k --inputs data/e10b/$C/dev_in_noisy10.jsonl --out out/e10b/$C/pred_dev_noisy10rw_ep$k.jsonl
done
echo "[끝]"
