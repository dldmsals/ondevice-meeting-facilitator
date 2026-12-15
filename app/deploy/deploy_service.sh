#!/usr/bin/env bash
# 회의 비서 서비스(D-121)를 보드에 올리고 띄운다 (12-02). 맥에서(저장소 맨 위에서): bash app/deploy/deploy_service.sh
#   올리는 것: meet_server.py · web/index.html · board_live.py · facilitator.py · mic_led.py (.new로 보내 py_compile 뒤 바꿈, 이전 판은 .bak_<한국 날짜_시각> — 12-07: 보드 시계가 UTC고 날짜만 써서 같은 날 두 번째 올릴 때 백업이 안 됐다)
#             + records/mid_summary.py · decision_rules.py · decision_cards.py · detection/agenda_cue.py → ~/meeting_ai/파이프라인/ (결정 후보 카드 D-131, 12-06 · 전환 말 12-07)
#             + tts_typecast.py (민상 목소리 D-132, 12-07)
#   띄우기: 보드에서 setsid nohup (맥 연결이 끊겨도 계속). 이미 떠 있으면 다시 띄운다(회의 중이면 멈춘다).
#   12-07: 부팅 자동 실행을 systemd 사용자 서비스(~/.config/systemd/user/meet.service, linger 켬)로 등록 → 그게 켜져 있으면 systemctl --user restart meet 로 다시 띄운다.
set -e
DIR=$(cd "$(dirname "$0")" && pwd)          # app/deploy
APP=$(cd "$DIR/.." && pwd)                     # app/ — 저장소 폴더 배치 → 보드 예전 배치(데모 · 파이프라인)로 옮겨 올린다
H=$(cat "$DIR/.board_host")
S="ssh -o ControlPath=$HOME/.ssh/cm-rubik -o BatchMode=yes ubuntu@$H"
C="scp -q -o ControlPath=$HOME/.ssh/cm-rubik -o BatchMode=yes"
# 12-08: 연결이 끊겼으면 먼저 멈춘다 — 끊긴 채로 아래 pgrep 확인을 하면 실패가 "회의 없음"으로 읽힌다
$S true 2>/dev/null || { echo "보드 연결이 끊겼습니다. 먼저: ssh -fN -o ControlMaster=yes -o ControlPath=~/.ssh/cm-rubik -o ControlPersist=4h ubuntu@$H"; exit 1; }
# 12-08: 회의 중이면 아예 올리지 않는다 — 화면(index.html)은 디스크에서 바로 읽혀 회의 중 새로고침하면 새 화면 + 옛 서버가 섞인다
if $S 'pgrep -f "[b]oard_live.py --save meet_" >/dev/null'; then echo "회의가 진행 중이라 올리지 않습니다. 회의가 끝난 뒤 다시 실행해 주세요."; exit 1; fi
$S 'mkdir -p ~/meeting_ai/데모/web'
for f in server/meet_server.py input/board_live.py intervention/facilitator.py input/mic_led.py intervention/tts_typecast.py; do $C "$APP/$f" "ubuntu@$H:meeting_ai/데모/$(basename $f).new"; done
$C "$APP/server/web/index.html" "ubuntu@$H:meeting_ai/데모/web/index.html"
for f in records/mid_summary records/decision_rules records/decision_cards detection/agenda_cue; do $C "$APP/$f.py" "ubuntu@$H:meeting_ai/파이프라인/$(basename $f).py.new"; done
$S 'cd ~/meeting_ai/파이프라인 && D=$(TZ=Asia/Seoul date +%m%d_%H%M) && for f in mid_summary decision_rules decision_cards agenda_cue; do
      ~/meeting_ai/venv/bin/python -m py_compile $f.py.new || exit 1
      [ -f $f.py ] && [ ! -f $f.py.bak_$D ] && cp -p $f.py $f.py.bak_$D; mv $f.py.new $f.py; done'
$S 'cd ~/meeting_ai/데모 && D=$(TZ=Asia/Seoul date +%m%d_%H%M) && for f in meet_server board_live facilitator mic_led tts_typecast; do
      ~/meeting_ai/venv/bin/python -m py_compile $f.py.new || exit 1
      [ -f $f.py ] && [ ! -f $f.py.bak_$D ] && cp -p $f.py $f.py.bak_$D; mv $f.py.new $f.py; done; echo 올림'
# 12-08: 회의 중인지는 회의가 띄운 board_live.py(--save meet_…)가 떠 있는지로 본다. 예전엔 PIN 없이 /api/state를 물어
#        늘 403 → '회의 없음'으로 읽혀 회의 중에도 다시 띄울 수 있었다. [b]는 이 ssh 명령 자신이 잡히지 않게.
$S 'if pgrep -f "[b]oard_live.py --save meet_" >/dev/null; then echo "회의가 진행 중이라 다시 띄우지 않습니다 (파일은 올렸고, 회의가 끝난 뒤 다시 실행)"; exit 0; fi
    if curl -s -m 2 -o /dev/null http://127.0.0.1:8800/; then
      systemctl --user is-enabled meet.service >/dev/null 2>&1 || { [ -f ~/meeting_ai/데모/서비스.pid ] && kill $(cat ~/meeting_ai/데모/서비스.pid) 2>/dev/null; sleep 1; }; fi   # PID로만 끈다(이름으로 찾으면 이 ssh 명령 자신이 잡힌다)
    if systemctl --user is-enabled meet.service >/dev/null 2>&1; then systemctl --user restart meet.service
    else cd ~/meeting_ai/데모 && { setsid nohup ~/meeting_ai/venv/bin/python meet_server.py --port 8800 > 서비스.log 2>&1 < /dev/null & echo $! > 서비스.pid; }; fi
    sleep 2; head -2 ~/meeting_ai/데모/서비스.log | sed "s/PIN [0-9]*/PIN (설정 파일)/"; cat ~/meeting_ai/데모/서비스/settings.json 2>/dev/null | python3 -c "import json,sys; print(\"PIN 파일: ~/meeting_ai/데모/서비스/settings.json\")"'
echo "휴대폰·노트북(같은 와이파이)에서: http://$H:8800"
