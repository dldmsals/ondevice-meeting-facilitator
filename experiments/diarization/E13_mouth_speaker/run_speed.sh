#!/bin/sh
# E13 Q5: 작은 코어(0~3)에서 cam_mouth.py 처리 시간·메모리·온도 (trial01 재생본 400프레임, 설정 3가지)
cd ~/meeting_ai/E13
temp() { for c in 0 1 2 3; do cat /sys/class/thermal/thermal_zone*/type | grep -n "^cpu$c-thermal" >/dev/null; done; for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type); case $t in cpu0-thermal|cpu3-thermal|cpu4-thermal) printf "%s=%s " $t $(cat $z/temp);; esac; done; echo; }
for v in "base" "det8 --det-every 8" "det8nob --det-every 8 --no-blend"; do
  set -- $v; n=$1; shift
  echo "== $n $(date -u +%T) 시작 온도: $(temp)"
  /usr/bin/time -v taskset -c 0-3 .venv/bin/python cam_mouth.py --replay replay --out 결과/speed_$n --max-frames 400 "$@" > 결과/speed_$n.log 2>&1
  grep -E "Maximum resident|Elapsed" 결과/speed_$n.log
  echo "   끝 온도: $(temp)"
done
echo SPEED_DONE
