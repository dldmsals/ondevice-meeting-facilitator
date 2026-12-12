#!/bin/bash
# E39 M2 — 고른 체크포인트(개발 세트 오류율 가장 낮음)와 원본을 같은 경로로 sherpa-onnx int8로 바꾼다 (CPU).
#   CKPT=model.pt.ep2 sbatch code/e39_export.sbatch
#SBATCH -J e39exp
#SBATCH -p giga_cpu
#SBATCH --qos=cpu_qos
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/%u/e39/logs/export_%j.log
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh; conda activate /scratch/$USER/envs/e39
E=/scratch/$USER/e39
CKPT=${CKPT:-model.pt.ep2}
cd $E/code/SenseVoice
python $E/code/e39_export.py --model-dir $E/models/SenseVoiceSmall --out $E/exp/onnx_orig
python $E/code/e39_export.py --model-dir $E/models/SenseVoiceSmall --ckpt $E/exp/sv_ft1/$CKPT --out $E/exp/sv_ft1/onnx_${CKPT#model.pt.}
md5sum $E/exp/onnx_orig/* $E/exp/sv_ft1/onnx_${CKPT#model.pt.}/*
echo EXPORT_DONE
