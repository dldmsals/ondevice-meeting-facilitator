#!/bin/bash
#SBATCH -J qwen_dev
#SBATCH -o logs/%x.%j.out
#SBATCH -t 00:30:00
#SBATCH -p base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
# v0.1 LoRA(병합본)와 학습 안 한 원본을 사람 dev 입력(정답 없음)에 돌린다. 채점은 맥에서.
#   sbatch [--exclude=node05] code/run_qwen_dev_hf.sbatch [dev|dev_ext] [v01|v02]  (원본 결과가 이미 있으면 원본은 건너뜀)
set -euo pipefail
N=${1:-dev}; LV=${2:-v01}
PROJ=/scratch/$USER/sw_meeting
BASE=/scratch2/$USER/.cache/huggingface/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set +u; source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate qwenlora; set -u
cd "$PROJ"; O=out/qwen_lora_$LV
echo "[노드] $(hostname) job $SLURM_JOB_ID"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u code/qwen_infer_hf.py --model "$O/merged" --inputs data/qwen_v01/board/${N}_in.jsonl --out "$O/pred_${N}_hf_lora.jsonl" --tag lora_${LV}_bf16
[ -f out/qwen_lora_v01/pred_${N}_hf_base.jsonl ] || python -u code/qwen_infer_hf.py --model "$BASE" --inputs data/qwen_v01/board/${N}_in.jsonl --out out/qwen_lora_v01/pred_${N}_hf_base.jsonl --tag base_bf16
echo "[끝]"
