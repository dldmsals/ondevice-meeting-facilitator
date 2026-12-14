#!/bin/bash
# Resume after the 14:38 shutdown. Pinned to the little cores (0-3) and niced, so live STT on cores 4-7 is not slowed.
cd ~/stt_eval
PY=~/rubik-model-collision/.venv/bin/python
R="nice -n 10 taskset -c 0-3"
$R $PY run_stt.py --tag w_small_greedy --model ggml-small-q5_1.bin --resume
$R $PY run_stt.py --tag w_small_beam5  --model ggml-small-q5_1.bin --beam 5 --resume
$PY summarize.py
echo ALL_DONE
