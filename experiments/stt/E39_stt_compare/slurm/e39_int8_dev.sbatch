#!/bin/bash
# E39 M2 원인 가르기 — int8 ONNX(원본·ep2)를 AI Hub 토론 개발 세트에 (CPU). rec3 안 씀.
#SBATCH -J e39i8
#SBATCH -p giga_cpu
#SBATCH --qos=cpu_qos
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/%u/e39/logs/int8dev_%j.log
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh; conda activate /scratch/$USER/envs/e39
E=/scratch/$USER/e39
python $E/code/e39_int8_dev.py --dev $E/data/sv/dev.jsonl --model-dir $E/exp/onnx_orig $E/exp/sv_ft1/onnx_ep2 --out $E/exp/int8_dev.json
echo I8_DONE
