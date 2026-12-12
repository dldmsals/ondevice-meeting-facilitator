#!/bin/bash
# E39 M2 — 체크포인트마다 개발 세트 글자 오류율 (원본 포함). rec3는 안 씀.
#SBATCH -J e39cer
#SBATCH -p suma_rtx4090
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/%u/e39/logs/cer_%j.log
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh; conda activate /scratch/$USER/envs/e39
E=/scratch/$USER/e39
OUT=${OUT:-$E/exp/sv_ft1}
cd $E/code/SenseVoice
python $E/code/e39_ckpt_cer.py --model-dir $E/models/SenseVoiceSmall --exp "$OUT" --dev $E/data/sv/dev.jsonl --out "$OUT/dev_cer.json"
echo CER_DONE
