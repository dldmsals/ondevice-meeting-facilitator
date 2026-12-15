#!/bin/sh
# E13 1번: 7%p 차이가 기울기 맞춤 때문인지 478점 모델 때문인지 (얼굴 상자·눈 위치는 맥 YuNet 결과 trial01_mac_cam_kp.jsonl)
cd ~/meeting_ai/E13
AH=~/rubik-model-collision/models/vision/w8a8/mediapipe_face-tflite-w8a8/face_landmark_detector.tflite
T478=models/face_landmarks_detector_478.tflite
run() { n=$1; shift; echo "== $n $(date -u +%T)"; /usr/bin/time -v taskset -c 0-3 .venv/bin/python npu_landmark.py --replay replay --cam 결과/trial01_mac_cam_kp.jsonl --out 결과/lm2_$n "$@" > 결과/lm2_$n.log 2>&1; grep -E "^\{|Maximum res|Elapsed|Replacing" 결과/lm2_$n.log | cut -c1-200; }
run aihub_w8a8_htp_rot --model $AH --backend htp --rotate
run t478_cpu_norot --model $T478 --backend cpu --threads 2
run t478_cpu_rot --model $T478 --backend cpu --threads 2 --rotate
echo LM2_DONE
