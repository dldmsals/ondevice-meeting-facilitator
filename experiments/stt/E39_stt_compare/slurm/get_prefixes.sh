#!/bin/bash
# E39 M2 — 71481 인터뷰 여러 분야의 '앞부분'만 받기 (로그인 서버). 연결이 10~20분이면 끊기므로 한 번씩만 받고,
# 남은 download.tar에서 온전한 wav를 e39_salvage.sbatch(CPU 노드)로 꺼낸다. 라벨(TL, 수 MB)은 먼저 다 받는다.
cd /scratch/$USER/e39
G=/scratch/$USER/e39/code/aihub_get.sh
# 분야: 01 역사고고학 02 언어문학 04 사회인류복지여성 06 자연과학 08 환경 09 정보통신 11 예방의학 13 문화예술체육
LAB="465528 465529 465531 465533 465535 465536 465538 465540"
for f in $LAB; do $G 71481 $f data/labels71481/$f > logs/lab_$f.log 2>&1 && echo "라벨 $f 끝" || echo "라벨 $f 실패"; done
printf "%s\n" "465513 71481_TS_01" "465514 71481_TS_02" "465516 71481_TS_04" "465518 71481_TS_06" \
              "465520 71481_TS_08" "465521 71481_TS_09" "465523 71481_TS_11" "465525 71481_TS_13" |
  xargs -P 3 -L 1 bash -c 'nice -n 10 '"$G"' 71481 "$0" "data/$1" > "logs/pre_$1.log" 2>&1; echo "$(date +%T) 끝 $1 (코드 $?) $(stat -c %s data/$1/download.tar 2>/dev/null)"'
echo PREFIX_ALL_DONE
