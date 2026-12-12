#!/bin/bash
# E49 학습 짝 — 뽑은 22,000발언을 서비스와 같은 sherpa-onnx SenseVoice int8로 받아쓰기 (CPU, 배열 작업 16조각).
#   sbatch --array=0-15 code/e49_asr.sbatch
#SBATCH -J e49asr
#SBATCH -p giga_cpu
#SBATCH --qos=cpu_qos
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/%u/sw_meeting/logs/e49asr_%A_%a.log
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh; conda activate e49stt
cd /scratch/$USER/sw_meeting
python -u code/e49_pairs.py asr --part "$SLURM_ARRAY_TASK_ID" --nparts 16
