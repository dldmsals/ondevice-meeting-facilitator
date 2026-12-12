#!/usr/bin/env bash
# 같은 와이파이에서 보드 주소 찾기 (11-30, 사용자 "다른 노트북 없이 내 노트북으로 보드 접속").
# 맥이 붙은 네트워크(/24)의 기기마다 SSH 호스트 키를 받아, 우리 보드의 키(SHA256:NpVz…)와 같은 주소를 찾는다. 보드 설정은 건드리지 않는다.
#   bash app/deploy/find_board.sh            → 192.168.0.41 처럼 주소 한 줄
KEY='SHA256:NpVzpnVQASom9fCv/8BA8eShW+jUwF8q2Q94kHLClCk'
IF=$(route -n get default 2>/dev/null | awk '/interface:/{print $2}')
MY=$(ipconfig getifaddr "${IF:-en0}")
[ -z "$MY" ] && { echo "맥이 네트워크에 연결돼 있지 않습니다" >&2; exit 1; }
NET=${MY%.*}
echo "맥 $MY ($IF) — $NET.1~254에서 보드를 찾는 중…" >&2
for i in $(seq 1 254); do echo "$NET.$i"; done | xargs -P 64 -I{} sh -c \
  'ssh-keyscan -T 2 -t ed25519 {} 2>/dev/null | ssh-keygen -lf - 2>/dev/null | grep -q "'"$KEY"'" && echo {}' | head -1 | grep . \
  || { echo "이 네트워크에서 보드를 못 찾았습니다 — 보드가 다른 와이파이에 붙었을 수 있습니다 (시리얼 콘솔로 확인)" >&2; exit 1; }
