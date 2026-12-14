#!/bin/bash
# 2026-11-18 2차: NPU Whisper 수정판 시험, read01(직접 녹음)로 SenseVoice·NPU 검증, NPU 평가 세트 측정. 한 번에 하나씩.
exec 9>/tmp/stt_board.lock
echo "$(date '+%F %T') 잠금 대기"; flock 9; echo "$(date '+%F %T') 잠금 획득"
step() { echo "=== $(date '+%F %T') $*"; }
FU=~/rubik-model-collision-followup/.venv/bin/python; NV=~/npu_venv/bin/python
S=~/stt_live/sessions/read01; D=~/stt_eval/E12/data
cd ~/stt_eval
step "0. npu_venv에 webrtcvad"
$NV -c "import webrtcvad" 2>/dev/null || $NV -m pip install -q webrtcvad-wheels 2>&1 | tail -2
$NV -c "import webrtcvad; print('webrtcvad OK')"
step "1. NPU 3문장 재시험"
timeout 600 $NV npu_whisper.py $D/z008.wav $D/z105.wav $D/z318.wav 2>/dev/null | grep -E '^(load|z[0-9])'
for e in sensevoice npu; do
  step "2. read01 $e"
  rm -f $S/stt_$e.jsonl $S/stt_${e}_transcript.txt
  if [ $e = npu ]; then PY=$NV; else PY="taskset -c 4-7 $FU"; fi
  timeout 1800 $PY ~/stt_live/stt_session.py $S --engine $e --out stt_$e 2>/dev/null | tail -2 || echo "FAIL read01 $e"
done
step "3. 평가 세트 NPU (clean 100 + room 72)"
timeout 7200 $NV run_stt.py --tag npu_small --resume --engine npu --model npu 2>/dev/null | tail -3 || echo "FAIL npu_small"
echo "PLAN_B_DONE $(date '+%F %T')"
