#!/usr/bin/env bash
# 보드 전원을 다시 켠 뒤 맥 노트북에서 한 번에 (11-30, 사용자 "전원 뺄 때마다 새로 연결 — 다른 노트북 없이 나 혼자"):
#   주소 찾기(find_board.sh) → 호스트 키가 우리 보드인지 확인 → SSH 연결(비밀번호 한 번) → 보드 점검(check_board.sh)
#   bash app/deploy/connect_board.sh
# 찾은 주소는 app/deploy/.board_host에 적어 두고, scenario_cmd.py가 기본 주소로 쓴다.
DIR=$(cd "$(dirname "$0")" && pwd)
KEY='SHA256:NpVzpnVQASom9fCv/8BA8eShW+jUwF8q2Q94kHLClCk'
CP=~/.ssh/cm-rubik
IP=$(bash "$DIR/find_board.sh") || exit 1
echo "보드 주소: $IP"
echo "$IP" > "$DIR/.board_host"
# 보드가 재부팅되면 맥 쪽 연결은 '살아 있음'으로 남아도 실제로는 끊겨 있다 → 명령이 실제로 통하는지로 본다 (11-30)
if ssh -o ControlPath=$CP -o BatchMode=yes -o ConnectTimeout=5 "ubuntu@$IP" true 2>/dev/null; then
    echo "이미 연결돼 있습니다"
else
    ssh -o ControlPath=$CP -O exit x 2>/dev/null                      # 끊긴 연결·예전 주소의 연결 정리
    rm -f $CP
    if ! ssh-keygen -F "$IP" >/dev/null 2>&1; then                    # 처음 보는 주소: 키가 우리 보드 것일 때만 등록
        K=$(ssh-keyscan -T 3 -t ed25519 "$IP" 2>/dev/null)
        echo "$K" | ssh-keygen -lf - 2>/dev/null | grep -q "$KEY" && echo "$K" >> ~/.ssh/known_hosts \
            || { echo "이 주소의 호스트 키가 우리 보드와 다릅니다 — 연결하지 않습니다" >&2; exit 1; }
    fi
    echo "보드 비밀번호를 입력하세요 (화면에 안 보이는 게 정상)"
    ssh -fN -o ControlMaster=yes -o ControlPath=$CP -o ControlPersist=4h "ubuntu@$IP" || exit 1
fi
ssh -o ControlPath=$CP "ubuntu@$IP" 'bash ~/eunmin_작업/데모/check_board.sh'
echo "viewer·명령에는 --host $IP"
