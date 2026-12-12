#!/bin/bash
# E39 M2 — 끊긴 내려받기 tar 앞부분에서 온전한 wav만 꺼내기 (CPU 노드). 인자: 데이터 폴더 이름들.
#SBATCH -J e39salv
#SBATCH -p giga_cpu
#SBATCH --qos=cpu_qos
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/%u/e39/logs/salvage_%j.log
set -uo pipefail
cd /scratch/$USER/e39/data
for d in "$@"; do
  for t in "$d"/best.tar "$d"/download.tar; do
    [ -f "$t" ] || continue
    echo "== $(date +%T) $t $(stat -c %s "$t")"
    /usr/bin/python3 -I /scratch/$USER/e39/code/zip_prefix_extract.py "$t" "$d/ex"
  done
  echo "$d wav $(ls "$d/ex" 2>/dev/null | grep -c '\.wav$')개"
done
echo SALVAGE_DONE
