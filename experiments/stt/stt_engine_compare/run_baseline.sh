#!/bin/bash
# Baseline: existing whisper.cpp models, no downloads.
cd ~/stt_eval
PY=~/rubik-model-collision/.venv/bin/python
$PY run_stt.py --tag w_base_greedy  --model ggml-base-q5_1.bin
$PY run_stt.py --tag w_small_greedy --model ggml-small-q5_1.bin
$PY run_stt.py --tag w_small_beam5  --model ggml-small-q5_1.bin --beam 5
echo ALL_DONE
