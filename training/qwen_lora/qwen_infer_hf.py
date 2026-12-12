#!/usr/bin/env python3
"""서버 GPU에서 HF 모델로 Qwen v0.1 입력(정답 없음)을 돌려 출력만 쓴다. 채점은 맥에서 (`training/qwen_lora/score_qwen.py score`).

  python qwen_infer_hf.py --model out/qwen_lora_v01/merged --inputs data/qwen_v01/board/dev_in.jsonl --out out/qwen_lora_v01/pred_dev_hf.jsonl

보드와 다른 점: GGUF Q4_0가 아니라 bf16, GBNF 문법 강제 없음(학습한 형식을 그대로 낸다). 정확도를 먼저 보려는 것이고,
보드 지연과 4비트 영향은 보드에서 따로 잰다. greedy, max_new_tokens 96 (train_lora_v01.py 평가와 같다).
"""
import argparse, json, os, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--inputs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    assert torch.cuda.is_available(), 'CUDA GPU not found'
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to('cuda').eval()
    rows = [json.loads(l) for l in open(a.inputs, encoding='utf-8')]
    name = a.tag or os.path.basename(os.path.normpath(a.model))
    with open(a.out, 'w', encoding='utf-8') as f, torch.no_grad():
        for r in rows:
            msgs = [{'role': 'system', 'content': r['system']}, {'role': 'user', 'content': r['user']}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok(prompt, return_tensors='pt', add_special_tokens=False).to('cuda')
            t0 = time.time()
            out = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            text = tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()
            f.write(json.dumps({'id': r['id'], 'model': name, 'raw': text, 'total_ms': round((time.time() - t0) * 1000),
                                'prompt_n': int(enc['input_ids'].shape[1]), 'predicted_n': int(out.shape[1] - enc['input_ids'].shape[1])},
                               ensure_ascii=False) + '\n')
            print(r['id'], text[:80], flush=True)


if __name__ == '__main__':
    main()
