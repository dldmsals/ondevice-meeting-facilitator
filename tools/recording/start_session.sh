#!/usr/bin/env bash
# 녹화를 뒤에서 띄운다. SSH가 끊기거나 맥이 잠들어도 보드에서 계속 돈다.
#   start_session.sh 세션ID [초]
set -u
[ $# -ge 1 ] || { echo '사용법: start_session.sh 세션ID [초]'; exit 1; }
ROOT=~/meeting_ai
mkdir -p "$ROOT/녹화"
# 같은 이름이 이미 있으면 띄우지 않는다. 예전에는 record_session.sh가 멈춰도 앞 녹화의 pid 파일을 보고
# "[시작]"이라고 잘못 알렸다 (11-19 rec3_1119a: 도는 중인 녹화에 같은 시작 명령을 한 번 더 실행. 녹화는 무사)
if [ -e "$ROOT/녹화/$1" ]; then
  echo "[중단] $1 이(가) 이미 있다 — 다른 세션ID를 쓰세요"
  if [ -f "$ROOT/녹화/$1/pid" ] && kill -0 "$(cat "$ROOT/녹화/$1/pid")" 2>/dev/null; then
    echo "  지금 녹화 중이다. 멈추기: stop_session.sh $1"
  fi
  exit 1
fi
nohup setsid "$ROOT/record_session.sh" "$@" > "$ROOT/녹화/$1.out" 2>&1 < /dev/null &
sleep 4                                   # record_session.sh가 3초 뒤 ffmpeg가 살아 있는지 본 다음에 확인한다
if [ -f "$ROOT/녹화/$1/pid" ] && kill -0 "$(cat "$ROOT/녹화/$1/pid")" 2>/dev/null; then
  echo "[시작] $1 — 지금 손뼉을 한 번 크게 치세요. 멈추기: stop_session.sh $1"
else
  echo "[실패] 시작하지 못했다:"; cat "$ROOT/녹화/$1.out"
fi
