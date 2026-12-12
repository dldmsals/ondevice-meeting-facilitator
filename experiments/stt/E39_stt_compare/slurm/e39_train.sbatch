#!/bin/bash
# E39 M2 — SenseVoiceSmall 미세 학습 (GPU 1장, 3시간 안). FunASR finetune.sh 기본값에서:
#   학습률 2e-4 → 2e-5(모델 config.yaml 값, 잊어버림 줄이기) · warmup 25000 → 1000(3시간에 수만 걸음뿐이라)
#   · 2000걸음마다 검증·저장 · GPU 번호는 Slurm에 맡김(CUDA_VISIBLE_DEVICES 안 씀).
#SBATCH -J e39sv
#SBATCH -p suma_rtx4090
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o /scratch/%u/e39/logs/train_%j.log
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh; conda activate /scratch/$USER/envs/e39
E=/scratch/$USER/e39
OUT=${OUT:-$E/exp/sv_ft1}
MAXEP=${MAXEP:-3}
TRAIN=${TRAIN:-$E/data/sv/train.jsonl}
DEV=${DEV:-$E/data/sv/dev.jsonl}
VI=${VI:-2000}
mkdir -p "$OUT"
cd $E/code/SenseVoice            # finetune.sh처럼 저장소 model.py가 있는 곳에서
TOOL=$(python -c "import importlib.util as u,os;print(os.path.join(os.path.dirname(u.find_spec('funasr').origin),'bin','train_ds.py'))")   # import하면 안내문이 섞여 나옴
[ -f "$TOOL" ] || { echo "train_ds.py 없음: $TOOL"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
torchrun --nnodes 1 --nproc_per_node 1 --master_port $((20000 + SLURM_JOB_ID % 20000)) "$TOOL" \
  ++model=$E/models/SenseVoiceSmall ++trust_remote_code=true \
  ++train_data_set_list="$TRAIN" ++valid_data_set_list="$DEV" \
  ++dataset_conf.data_split_num=1 ++dataset_conf.batch_sampler=BatchSampler ++dataset_conf.batch_size=6000 \
  ++dataset_conf.sort_size=1024 ++dataset_conf.batch_type=token ++dataset_conf.num_workers=4 \
  ++train_conf.max_epoch=$MAXEP ++train_conf.log_interval=50 ++train_conf.resume=true \
  ++train_conf.validate_interval=$VI ++train_conf.save_checkpoint_interval=$VI \
  ++train_conf.keep_nbest_models=20 ++train_conf.avg_nbest_model=10 ++train_conf.use_deepspeed=false \
  ++optim_conf.lr=0.00002 ++scheduler_conf.warmup_steps=1000 \
  ++output_dir="$OUT"
echo TRAIN_DONE
