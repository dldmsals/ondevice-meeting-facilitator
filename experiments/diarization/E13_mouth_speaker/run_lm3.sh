#!/bin/sh
# E13: 478점 모델(float)을 QNN GPU backend로 trial01 전체 (변환 없이). Qwen 등 다른 GPU 사용 없음을 기록
cd ~/meeting_ai/E13
T478=models/face_landmarks_detector_478.tflite
echo "== t478_gpu $(date -u +%T)"; ps -eo args | grep -E "llama|qwen|whisper" | grep -v grep || echo "다른 GPU·모델 프로세스 없음"
/usr/bin/time -v taskset -c 0-3 .venv/bin/python npu_landmark.py --replay replay --cam 결과/trial01_mac_cam_kp.jsonl --out 결과/lm3_t478_gpu --model $T478 --backend gpu --threads 2 > 결과/lm3_t478_gpu.log 2>&1
grep -E "^\{|Maximum res|Elapsed|User time|System time|Percent of CPU|Replacing" 결과/lm3_t478_gpu.log | cut -c1-260
echo LM3_DONE
