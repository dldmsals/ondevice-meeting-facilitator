#!/usr/bin/env bash
# 녹화·시연 전 보드 점검 (11-30, 사용자 "1~6번 진행" — 회의마다 시작 전에 확인).
#   맥에서:  ssh -o ControlPath=~/.ssh/cm-rubik ubuntu@<보드> 'bash ~/eunmin_작업/데모/check_board.sh'
# 확인: NPU 분류기 실제 실행 · 저장 공간 · 마이크·카메라·사운드바 · 남은 우리 프로세스 · 시계 · 잠금
ok=1
# NPU: CmaFree 숫자만 보면 안 된다 — 파일 캐시가 CMA를 잠깐 쓰다가 NPU가 필요하면 비켜 준다(11-30 확인: CmaFree 45MB에서도 정상).
# 11-26처럼 실제로 샌 경우는 프로세스 없이 '사용' 메모리가 수 GB였다 → 실제로 분류기를 NPU에 올려 한 번 돌려 본다(약 5초).
used=$(free -m | awk '/^Mem:/{print $3}')
npu=$(cd ~/eunmin_작업/분류기 && timeout 90 ~/eunmin_작업/venv/bin/python -c "
import os
from cls_npu import RelevanceNPU
try:
    R = RelevanceNPU('tflite/cls_seq192_int8_mask-15.tflite', 'htp', tok_dir='ckpt'); R.p_rel('시험', '시험'); print('NPU_OK', flush=True)
except Exception as e:
    print('NPU_FAIL', e, flush=True)
os._exit(0)" 2>/dev/null | grep -E 'NPU_OK|NPU_FAIL')
if [ "$npu" = "NPU_OK" ]; then echo "✓ NPU 분류기 정상 (사용 메모리 ${used}MB)"; else echo "✗ NPU 분류기 실패 ($npu, 사용 메모리 ${used}MB) → 보드 재부팅 (진행 보조는 CPU 분류기로 넘어가 계속 돌기는 함)"; ok=0; fi
free_g=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
if [ "$free_g" -ge 5 ]; then echo "✓ 저장 공간 ${free_g}GB (회의 하나 영상 포함 약 1.5GB)"; else echo "✗ 저장 공간 ${free_g}GB — 5GB 아래"; ok=0; fi
lsusb | grep -q 'XVF3800' && echo "✓ 마이크 reSpeaker XVF3800" || { echo "✗ 마이크 없음 — 다시 꽂기"; ok=0; }
lsusb | grep -qi 'webcam\|j5create' && echo "✓ 360 카메라" || { echo "✗ 카메라 없음 — 다시 꽂기"; ok=0; }
sink=$(pactl get-default-sink 2>/dev/null)
echo "$sink" | grep -qi 'soundbar\|SB522A' && echo "✓ 스피커 $sink" || echo "△ 기본 출력이 사운드바가 아님: $sink (목소리 끄고 녹화면 상관없음)"
left=$(ps -eo pid,args | grep -E 'python[^ ]* (-u )?[^ ]*(board_live|facilitator|personal_minutes|meeting_pipeline)\.py|llama-server .*--port 8097|ffmpeg .*video\.mkv' | grep -v grep | cut -c1-100)
if [ -z "$left" ]; then echo "✓ 남은 프로세스 없음"; else echo "✗ 남은 프로세스:"; echo "$left"; ok=0; fi
timedatectl 2>/dev/null | grep -q 'synchronized: yes' && echo "✓ 시계 맞음 $(TZ=Asia/Seoul date '+%F %T KST')" || { echo "✗ 시계가 아직 안 맞음 — 녹화 전 기다리기"; ok=0; }
if flock -n /tmp/stt_board.lock true 2>/dev/null; then echo "✓ 보드 잠금 비어 있음"; else echo "△ 다른 작업이 보드 잠금을 쓰는 중"; fi
[ $ok = 1 ] && echo "== 녹화해도 됩니다" || echo "== 위 ✗를 먼저 해결하세요"
