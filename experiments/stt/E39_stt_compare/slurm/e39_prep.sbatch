#!/bin/bash
# E39 M2 — 학습·개발 jsonl 만들기 (CPU 노드). 학습 = 71481 인터뷰 여러 분야(앞부분에서 건진 wav + TL 라벨),
# 개발 = 71314 토론 TS 앞부분 + TL_토론(학습과 다른 출처), 2시간. 소리와 라벨은 파일 이름으로 짝지음(라벨만 있고 소리 없는 건 빠짐).
#SBATCH -J e39prep
#SBATCH -p giga_cpu
#SBATCH --qos=cpu_qos
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o /scratch/%u/e39/logs/prep_%j.log
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh; conda activate /scratch/$USER/envs/e39
cd /scratch/$USER/e39
python code/prep_sv_finetune.py --labels data/labels/TL_토론.zip --wav-root data/71314_TS_토론 \
  --out-dir data/sv --name dev --max-hours 2 --seed 1
mapfile -t LAB < <(find data/labels data/labels71481 -name "TL_*.zip" ! -name "TL_토론*" | sort)
mapfile -t WAV < <(ls -d data/71481_TS_*)
echo "라벨 ${#LAB[@]}개 · 소리 폴더 ${#WAV[@]}개"
python code/prep_sv_finetune.py --labels "${LAB[@]}" --wav-root "${WAV[@]}" --out-dir data/sv --name train --seed 1
echo PREP_DONE
