#!/bin/sh
# E13: 입 랜드마크만 팀 공용 AI Hub MediaPipe 모델로 바꿔 trial01 전체 (얼굴 상자는 맥 YuNet 결과)
cd ~/meeting_ai/E13
M=~/rubik-model-collision/models/vision
for v in "w8a8_htp w8a8 htp" "float_htp float htp" "float_cpu float cpu"; do
  set -- $v
  echo "== $1 $(date -u +%T)"
  /usr/bin/time -v taskset -c 0-3 .venv/bin/python npu_landmark.py --replay replay --cam 결과/trial01_mac_cam.jsonl \
     --model $M/$2/mediapipe_face-tflite-$2/face_landmark_detector.tflite --backend $3 --out 결과/npu_$1 > 결과/npu_$1.log 2>&1
  grep -E "^\{|Maximum resident|Elapsed|Replacing" 결과/npu_$1.log | cut -c1-220
done
echo NPU_DONE
