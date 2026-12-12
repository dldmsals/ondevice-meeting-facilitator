#!/bin/bash
#SBATCH -J v02_title
#SBATCH -o logs/%x.%j.out
#SBATCH -t 00:30:00
#SBATCH -p base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
# 11-25: v0.2(제목+키워드로만 학습)에 안건 제목만 준 dev 입력(정답 없음) — 깨끗/잡음 10%. greedy 출력 + read 확률. 채점은 맥에서.
set -euo pipefail
PROJ=/scratch/$USER/sw_meeting
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set +u; source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate qwenlora; set -u
cd "$PROJ"; O=out/qwen_lora_v02; B=data/qwen_v01/board
for V in title title_noisy10; do
  python -u code/qwen_infer_hf.py --model $O/merged --inputs $B/dev_ext_${V}_in.jsonl --out $O/pred_dev_ext_${V}_hf.jsonl --tag lora_v02_bf16
done
python -u code/qwen_read_probs.py --model $O/merged --inputs $B/dev_ext_title_in.jsonl $B/dev_ext_title_noisy10_in.jsonl --out $O/probs_dev_ext_title.jsonl $O/probs_dev_ext_title_noisy10.jsonl
echo "[끝]"
