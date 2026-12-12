#!/bin/bash
# 연세 서버 로그인 노드 — Qwen v0.1 LoRA 준비 (11-19 확인). 다운로드는 로그인 노드에서 (서버 규칙).
set -u
LOG=/scratch/$USER/sw_meeting/logs/setup_qwenlora.log
say() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
set +u; source ~/miniconda3/etc/profile.d/conda.sh
export HF_HOME=/scratch/$USER/.cache/huggingface
mkdir -p /scratch/$USER/tools
say "1 환경 qwenlora (swmeet 복사)"
conda env list | grep -q '^qwenlora ' || conda create -y -q -n qwenlora --clone swmeet >> $LOG 2>&1
conda activate qwenlora; set -u
pip install -q "peft==0.17.1" accelerate >> $LOG 2>&1; say "pip rc=$?"
python -c "import torch,transformers,peft,accelerate;print('버전',torch.__version__,transformers.__version__,peft.__version__,accelerate.__version__)" 2>&1 | tee -a $LOG
say "2 Qwen/Qwen2.5-1.5B-Instruct 받기"
python - >> $LOG 2>&1 <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', allow_patterns=['*.json', '*.safetensors', '*.txt', 'merges.txt', 'vocab.json', 'tokenizer*'])
print('받음', p)
PY
say "hf rc=$?"; du -sh $HF_HOME/hub/models--Qwen--Qwen2.5-1.5B-Instruct 2>/dev/null | tee -a $LOG
say "3 llama.cpp f6da8cb86 (보드와 같은 b6362)"
cd /scratch/$USER/tools
[ -d llama.cpp ] || git clone -q https://github.com/ggml-org/llama.cpp >> $LOG 2>&1
cd llama.cpp && git fetch -q origin >> $LOG 2>&1; git checkout -q f6da8cb86 >> $LOG 2>&1; say "checkout $(git rev-parse --short HEAD)"
pip install -q ./gguf-py sentencepiece protobuf cmake "mistral-common>=1.8.3" >> $LOG 2>&1; say "변환 패키지 rc=$?"
which gcc g++ | tee -a $LOG
cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF >> $LOG 2>&1 && cmake --build build --target llama-quantize -j 4 >> $LOG 2>&1; say "빌드 rc=$?"
ls -la build/bin/llama-quantize 2>&1 | tee -a $LOG
say "SETUP_DONE"
