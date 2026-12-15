#!/usr/bin/env python3
"""Merge the LoRA adapter into Qwen2.5-1.5B-Instruct and save a full HF model (fp16) for GGUF conversion.
usage: python merge_lora.py --adapter out/lora_v1/adapter --out out/merged_v1"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument("--adapter", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.float16)
model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
model.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct").save_pretrained(a.out)
print("merged model saved to", a.out)
