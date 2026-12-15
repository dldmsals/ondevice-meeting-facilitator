#!/bin/bash
# E39 M4 (12-07, README §2-1): 개발 세트 γ 6개 × (관련+방해 · 방해만) → 규칙대로 γ 고름 → rec3 한 번 (보드, 잠금 안에서)
cd ~/meeting_ai/실험/E39_받아쓰기
M=~/stt_eval/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
P=~/meeting_ai/venv/bin/python
$P e39_hot_dev.py --model-dir $M --set ~/stt_eval/set --lm mix4.pkl --alpha 0.2 --beta 0.5 --beam 8 --out dev_hot.json || exit 1
G=$($P -c "import json; print(json.load(open('dev_hot.json'))['pick_gamma'])")
echo "고른 γ $G"
/usr/bin/time -v $P e39_run.py --session ~/stt_live/sessions/rec3_1119a --model-dir $M --method hot --lm mix4.pkl --alpha 0.2 --beta 0.5 --beam 8 \
  --gamma $G --hot-titles '부스 메뉴와 가격 정하기|당일 역할 분담|홍보 방법' --out 결과/m4_hot_g${G}.jsonl 2>&1 | grep -E "힌트|hot:|Maximum resident"
echo M4_DONE
