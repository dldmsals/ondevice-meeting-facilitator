#!/usr/bin/env python3
"""LoRA adapter를 base에 병합해 fp16 HF 모델로 저장 (GGUF 변환용). 팀 공용 `merge_lora.py`의 복사본 — --base 옵션만 더했다.
usage: python merge_lora_v01.py --adapter out/qwen_lora_v01/adapter --out out/qwen_lora_v01/merged"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument("--adapter", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
a = ap.parse_args()
base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16)
model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
model.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
print("merged model saved to", a.out)
