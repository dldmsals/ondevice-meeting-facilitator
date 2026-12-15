#!/usr/bin/env bash
# 화자 분리 동기 녹화 (문서/14 §5). 보드에서 실행한다.
#
#   record_session.sh [세션ID] [초]
#
# 초를 주면 그 시간 뒤에 저절로 멈춘다. 초를 주지 않으면 멈출 때까지 녹화한다.
# 멈추기: 앞에서 돌리고 있으면 Ctrl-C, 뒤에서 돌리고 있으면 stop_session.sh 세션ID (SIGTERM).
# 길게 녹화할 때는 SSH가 끊겨도 계속 돌도록 start_session.sh로 뒤에서 띄운다.
set -u
ROOT=~/meeting_ai
SID=${1:-$(date -u +%Y%m%dT%H%M%SZ)}
DUR=${2:-0}
OUT=$ROOT/녹화/$SID
CAM=/dev/v4l/by-id/usb-Magic_Control_Technology_Corp._j5create_360_Meeting_Webcam_V1.00.31-video-index0
MIC=hw:CARD=Array,DEV=0

# 카메라·마이크를 이미 쓰는 프로세스가 있으면 시작하지 않는다 (보드 안내서 4절)
if pgrep -a 'ffmpeg|arecord|gst-launch' >/dev/null; then
  echo '[중단] 카메라나 마이크를 쓰는 프로세스가 있다:'; pgrep -a 'ffmpeg|arecord|gst-launch'; exit 1
fi
[ -e "$OUT" ] && { echo "[중단] $OUT 이 이미 있다"; exit 1; }
mkdir -p "$OUT"
echo $$ > "$OUT/pid"                      # stop_session.sh가 이 번호로 멈춘다

START=$(date +%s%3N)

"$ROOT/venv/bin/python" "$ROOT/doa_logger.py" "$OUT/doa_raw.jsonl" --duration "$DUR" 2> "$OUT/doa.log" &
DOA=$!

# 영상은 다시 압축하지 않는다(-c:v copy). 두 입력 모두 벽시계 시각을 그대로 남긴다(-copyts).
ffmpeg -hide_banner -loglevel warning -nostdin \
  -f v4l2 -input_format mjpeg -video_size 1920x1080 -framerate 15 -timestamps mono2abs -thread_queue_size 512 -i "$CAM" \
  -f alsa -ac 2 -ar 16000 -use_wallclock_as_timestamps 1 -thread_queue_size 1024 -i "$MIC" \
  -map 0:v -map 1:a -c:v copy -c:a flac -copyts "$OUT/av.mkv" 2> "$OUT/ffmpeg.log" &
FF=$!

# 길이는 ffmpeg의 -t로 자르지 않는다. -copyts로 타임스탬프가 벽시계 절대값이라
# -t가 시작하자마자 "이미 지났다"고 보고 멈춘다(test01에서 1.5초 만에 끝남). 시간이 되면 직접 멈춘다.
# 멈출 때는 방향 기록기를 먼저 끄고 ffmpeg를 닫는다. ffmpeg가 마이크를 닫는 순간
# 들어간 칩 제어 요청이 USB 오류를 받는다(test03).
stop_all() { kill -TERM $DOA 2>/dev/null; sleep 0.2; kill -INT $FF 2>/dev/null; }
trap stop_all INT TERM

# ffmpeg가 장치를 못 열면 조용히 끝나 버린다(test06: 직전 녹화가 마이크를 놓기 전에 시작해 busy).
sleep 3
if ! kill -0 $FF 2>/dev/null; then
  kill -TERM $DOA 2>/dev/null; wait $DOA 2>/dev/null
  echo "[실패] ffmpeg가 시작하지 못했다. 몇 초 뒤 다시 해 보세요:"; grep -v OpenCL "$OUT/ffmpeg.log"
  rm -f "$OUT/pid"; exit 1
fi
[ "$DUR" != 0 ] && ( sleep $(( DUR > 3 ? DUR - 3 : 0 )); stop_all ) &
wait $FF; FF_RC=$?
while kill -0 $FF 2>/dev/null; do wait $FF; FF_RC=$?; done   # 신호로 깨어났으면 ffmpeg가 파일을 닫을 때까지 기다린다
kill -TERM $DOA 2>/dev/null; wait $DOA
END=$(date +%s%3N)

cat > "$OUT/session.json" <<JSON
{"session": "$SID", "start_ms": $START, "end_ms": $END, "host": "$(hostname)",
 "camera": "j5create 360 Meeting Webcam V1.00.31, MJPEG 1920x1080 15fps",
 "mic": "reSpeaker XVF3800, 2ch 16kHz S16_LE, DOA from chip",
 "ffmpeg": "$(ffmpeg -version | head -1)", "ffmpeg_rc": $FF_RC}
JSON
rm -f "$OUT/pid"
echo "[끝] $OUT"; ls -la "$OUT"; cat "$OUT/doa.log"
