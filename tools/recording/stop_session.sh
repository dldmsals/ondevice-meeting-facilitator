#!/usr/bin/env bash
# 뒤에서 도는 녹화를 멈추고 결과를 보여 준다.
#   stop_session.sh 세션ID
set -u
OUT=~/meeting_ai/녹화/${1:?사용법: stop_session.sh 세션ID}
[ -f "$OUT/pid" ] || { echo "[없음] $1 녹화가 돌고 있지 않다"; exit 1; }
PID=$(cat "$OUT/pid")
# SIGINT가 아니라 SIGTERM을 보낸다. start_session.sh가 뒤에서(&) 띄운 프로세스는 SIGINT를 무시한다
# (bash 규칙. test05에서 /proc/PID/status의 SigIgn=0x7로 확인 — HUP·INT·QUIT 무시).
kill -TERM "$PID"
while kill -0 "$PID" 2>/dev/null; do sleep 0.5; done   # ffmpeg가 파일을 닫을 때까지 기다린다
echo "[끝] $1"; ls -la "$OUT"; cat "$OUT/doa.log"
