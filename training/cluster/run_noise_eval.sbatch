#!/bin/bash
#SBATCH -J noise_eval
#SBATCH -o logs/%x.%j.out
#SBATCH -t 00:40:00
#SBATCH -p base_suma_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
# 11-24 STT 잡음 dev 평가: 지금 분류기(W4 ep2)와 Qwen v0.2(병합본 bf16)가 오타 섞인 입력(정답 없음)에서 얼마나 흔들리나. 채점은 맥에서.
#   sbatch --exclude=node05 code/run_noise_eval.sbatch [태그]
set -euo pipefail
PROJ=/scratch/$USER/sw_meeting
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set +u; source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate qwenlora; set -u
cd "$PROJ"
echo "[노드] $(hostname) job $SLURM_JOB_ID"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
TAG=${1:-rw}   # 11-24 2차: 실제 단어 바꾸기를 섞은 잡음 10% (1차 자모 위주 결과는 덮지 않는다)
python -u code/predict_e10b.py --ckpt out/e10b/W4/ep2 \
  --inputs data/e10b/W4/dev_in_noisy10.jsonl --out out/e10b/W4/pred_dev_noisy10${TAG}_ep2.jsonl
O=out/qwen_lora_v02
python -u code/qwen_infer_hf.py --model "$O/merged" --inputs data/qwen_v01/board/dev_ext_noisy10_in.jsonl --out "$O/pred_dev_ext_noisy10${TAG}_hf_lora.jsonl" --tag lora_v02_bf16
echo "[끝]"
