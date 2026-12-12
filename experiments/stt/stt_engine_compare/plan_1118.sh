#!/bin/bash
# 2026-11-18 STT 대안 비교. 보드에서 한 번에 하나씩만 실행한다 (flock으로 이 스크립트도 하나만 뜬다).
#   1) 다운로드 (실험 전에 모두 끝냄)  2) whisper small 새 설정  3) read01 두 사람 녹음  4) sherpa 모델들
# 실행: nohup setsid bash ~/stt_eval/plan_1118.sh > ~/stt_eval/plan_1118.log 2>&1 < /dev/null &
# 진행: tail ~/stt_eval/plan_1118.log    완료: 마지막 줄 "PLAN_DONE"
exec 9>/tmp/stt_board.lock
flock -n 9 || { echo "다른 실험이 돌고 있음 (lock). 종료"; exit 1; }
PY=~/rubik-model-collision-followup/.venv/bin/python
M=~/stt_eval/models; mkdir -p $M
cd ~/stt_eval
step() { echo "=== $(date '+%F %T') $*"; }
busy() { pgrep -x whisper-cli >/dev/null || pgrep -f llama-server >/dev/null; }

step "1. 다운로드"
for f in sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17 sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09 \
         sherpa-onnx-zipformer-korean-2024-06-24 sherpa-onnx-streaming-zipformer-korean-2024-06-16; do
  if [ -d $M/$f ]; then echo "있음 $f"; continue; fi
  for k in 1 2 3; do
    curl -sL --retry 5 -C - -o $M/$f.tar.bz2.part https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$f.tar.bz2 \
      && mv $M/$f.tar.bz2.part $M/$f.tar.bz2 && tar xjf $M/$f.tar.bz2 -C $M && rm $M/$f.tar.bz2 && echo "OK $f" && break
    echo "다운로드 실패 $f (시도 $k)"; sleep 10
  done
done
ls -la $M

run() {  # tag, args... : 실패해도 다음으로. 결과가 이미 다 있으면 건너뜀(--resume)
  local tag=$1; shift
  while busy; do echo "다른 whisper/llama 실행 중, 대기"; sleep 30; done
  step "run_stt $tag"
  $PY run_stt.py --tag $tag --resume "$@" 2>&1 | tail -3 || echo "FAIL $tag"
}

step "2. whisper small 새 설정 (clean 100 + room 72)"
run w_small_g_ac --engine whisper --model ggml-small-q5_1.bin --greedy --ac --pin
run w_small_b5_ac --engine whisper --model ggml-small-q5_1.bin --ac --pin

step "3. read01 (두 사람 번갈아 읽기) small+ac+greedy"
S=~/stt_live/sessions/read01
if [ ! -s $S/stt_small_g_ac.jsonl ]; then
  rm -f $S/stt_small_g_ac.jsonl $S/stt_small_g_ac_transcript.txt
  $PY ~/stt_live/stt_session.py $S --model small --out stt_small_g_ac 2>&1 | tail -2 || echo "FAIL read01"
fi

step "4. sherpa-onnx (CPU 큰 코어 4-7, 4스레드)"
for d in sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17:sv0717 sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09:sv0909 \
         sherpa-onnx-zipformer-korean-2024-06-24:zf_off; do
  dir=${d%%:*}; tag=${d##*:}
  [ -d $M/$dir ] || { echo "모델 없음 $dir"; continue; }
  step "run_stt $tag"
  taskset -c 4-7 $PY run_stt.py --tag $tag --resume --engine sherpa --model $M/$dir 2>&1 | tail -3 || echo "FAIL $tag"
done
if [ -d $M/sherpa-onnx-streaming-zipformer-korean-2024-06-16 ]; then
  step "run_stt zf_stream"
  taskset -c 4-7 $PY run_stt.py --tag zf_stream --resume --engine sherpa-online --model $M/sherpa-onnx-streaming-zipformer-korean-2024-06-16 2>&1 | tail -3 || echo "FAIL zf_stream"
fi

step "요약"
$PY summarize.py 2>&1 | tail -20
echo "PLAN_DONE $(date '+%F %T')"
