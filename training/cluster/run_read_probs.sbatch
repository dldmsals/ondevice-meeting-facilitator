#!/bin/bash
#SBATCH -J read_probs
#SBATCH -o logs/%x.%j.out
#SBATCH -t 00:40:00
#SBATCH -p base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
# 11-25 확신 기준 ①: v0.2·v0.3이 read 6갈래를 고를 확률 (dev 입력은 정답 없음, val은 LLM 라벨). 채점·기준 고르기는 맥에서.
#   sbatch --exclude=node05 code/run_read_probs.sbatch
set -euo pipefail
PROJ=/scratch/$USER/sw_meeting
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set +u; source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate qwenlora; set -u
cd "$PROJ"
echo "[노드] $(hostname) job $SLURM_JOB_ID"
B=data/qwen_v01/board; O=out/qwen_lora_v02
python -u code/qwen_read_probs.py --model $O/merged \
  --inputs $B/dev_ext_in.jsonl $B/dev_ext_noisy10_in.jsonl data/qwen_v01/lora/val_v02.jsonl \
  --out $O/probs_dev_ext.jsonl $O/probs_dev_ext_noisy10rw.jsonl $O/probs_val_v02.jsonl
B=data/qwen_v03/board; O=out/qwen_lora_v03
python -u code/qwen_read_probs.py --model $O/merged \
  --inputs $B/dev_ext_full_in.jsonl $B/dev_ext_full_noisy10_in.jsonl $B/dev_ext_title_in.jsonl data/qwen_v03/lora/val.jsonl \
  --out $O/probs_dev_ext_full.jsonl $O/probs_dev_ext_full_noisy10.jsonl $O/probs_dev_ext_title.jsonl $O/probs_val_v03.jsonl
echo "[끝]"
