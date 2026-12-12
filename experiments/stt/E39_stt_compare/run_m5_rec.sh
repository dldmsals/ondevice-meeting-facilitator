#!/bin/bash
# E39 M5 재생 녹음 본 (12-07, 사용자 "0.8로 올려서 틀어"): 사운드바 음량 0.40 → 0.8, 끝나면(멈춰도) 원래 값으로 되돌림
cd ~/eunmin_작업/실험/E39_받아쓰기
wpctl inspect @DEFAULT_AUDIO_SINK@ | grep -q "DELL_Slim_Soundbar" || { echo "기본 출력이 사운드바가 아님 — 안 틀음"; exit 1; }
OLD=$(wpctl get-volume @DEFAULT_AUDIO_SINK@ | awk '{print $2}')
trap 'wpctl set-volume @DEFAULT_AUDIO_SINK@ $OLD; echo "음량 되돌림 → $(wpctl get-volume @DEFAULT_AUDIO_SINK@)"' EXIT
wpctl set-volume @DEFAULT_AUDIO_SINK@ 0.8; echo "음량 $OLD → $(wpctl get-volume @DEFAULT_AUDIO_SINK@)"
~/eunmin_작업/venv/bin/python e39_play_rec.py --set ~/stt_eval/set --out 재생녹음/본 --minutes 8.5
echo M5REC_DONE
