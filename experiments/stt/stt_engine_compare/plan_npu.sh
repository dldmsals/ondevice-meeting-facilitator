#!/bin/bash
# NPU Whisper-Small 준비와 측정. plan_1118.sh와 같은 잠금(/tmp/stt_board.lock)을 기다렸다가 실행한다 -> 절대 동시에 안 돎.
# 실행: nohup setsid bash ~/stt_eval/plan_npu.sh > ~/stt_eval/plan_npu.log 2>&1 < /dev/null &
exec 9>/tmp/stt_board.lock
echo "$(date '+%F %T') 잠금 대기"; flock 9; echo "$(date '+%F %T') 잠금 획득"
M=~/stt_eval/models/whisper_small_npu; mkdir -p $M; cd ~/stt_eval
step() { echo "=== $(date '+%F %T') $*"; }
get() { [ -s "$2" ] || { curl -sL --retry 5 -o "$2.part" "$1" && mv "$2.part" "$2"; }; ls -la "$2"; }

step "1. 다운로드"
get https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/whisper_small_quantized/releases/v0.66.0/whisper_small_quantized-qnn_context_binary-w8a16-qualcomm_qcs6490.zip /tmp/wsq.zip
[ -s $M/decoder.bin ] || { python3 -c "
import zipfile,os,shutil;z=zipfile.ZipFile('/tmp/wsq.zip')
for n in z.namelist():
    b=os.path.basename(n)
    if b: open('$M/'+b,'wb').write(z.read(n))
" && rm /tmp/wsq.zip; }
get https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/mel_filters.npz $M/mel_filters.npz
get https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/multilingual.tiktoken $M/multilingual.tiktoken
W=qai_appbuilder-2.51.40-cp312-cp312-manylinux_2_39_aarch64.whl
get https://github.com/qualcomm/qai-appbuilder/releases/download/v2.51.40/$W /tmp/$W
if [ ! -x ~/npu_venv/bin/python ]; then
  python3 -m venv ~/npu_venv && ~/npu_venv/bin/pip install -q /tmp/$W numpy && echo "venv OK"
fi
ls -la $M; ~/npu_venv/bin/python -c "import qai_appbuilder,numpy;print('qai_appbuilder', qai_appbuilder.__file__)"

step "2. 시험 (z008 외 2개)"
D=~/stt_eval/E12/data
timeout 600 ~/npu_venv/bin/python npu_whisper.py $D/z008.wav $D/z105.wav $D/z318.wav 2>&1 | tail -15
echo "NPU_DONE $(date '+%F %T')"
