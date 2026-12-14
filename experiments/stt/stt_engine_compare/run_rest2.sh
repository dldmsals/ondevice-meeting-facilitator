#!/bin/bash
# Waits for the running small-greedy resume (pid 4832), then beam 5 on 60 utterances (first 30 clean + first 30 room)
# on the little cores, niced, so live STT on cores 4-7 is not slowed and the run stays well under 3 hours.
cd ~/stt_eval
PY=~/rubik-model-collision/.venv/bin/python
R="nice -n 10 taskset -c 0-3"
while kill -0 4832 2>/dev/null; do sleep 10; done
$R $PY run_stt.py --tag w_small_beam5 --model ggml-small-q5_1.bin --beam 5 --sets clean --limit 30
$R $PY run_stt.py --tag w_small_beam5 --model ggml-small-q5_1.bin --beam 5 --sets room --limit 30 --resume
$PY summarize.py
echo ALL_DONE
