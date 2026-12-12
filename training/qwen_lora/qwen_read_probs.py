#!/usr/bin/env python3
"""Qwen이 read 6갈래를 고를 확률 (11-25, 확신 기준 ①) — 서버 GPU, HF bf16. 정답은 쓰지 않는다(채점·기준 고르기는 맥에서).

  python qwen_read_probs.py --model out/qwen_lora_v03/merged --inputs data/qwen_v03/board/dev_ext_full_in.jsonl --out out/qwen_lora_v03/probs_dev_ext_full.jsonl
  입력: 보드 형식 {id, system, user} 또는 SFT 형식 {id, messages}(마지막 assistant는 버린다 — val용)

갈래 c마다 답의 앞부분 '{"read":"c"' 의 로그 확률을 더하고(학습 때처럼 답을 프롬프트와 따로 토큰화), 6갈래끼리 softmax.
"""
import argparse, json, math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

READS = ['agenda', 'other', 'task', 'social', 'offtopic', 'proc']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--out', nargs='+', required=True)
    a = ap.parse_args()
    assert torch.cuda.is_available(), 'CUDA GPU not found'
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to('cuda').eval()
    conts = [tok('{"read":"' + c + '"', add_special_tokens=False)['input_ids'] for c in READS]
    for src, dst in zip(a.inputs, a.out):
        rows = [json.loads(l) for l in open(src, encoding='utf-8')]
        with open(dst, 'w', encoding='utf-8') as f, torch.no_grad():
            for r in rows:
                msgs = r['messages'][:-1] if 'messages' in r else [{'role': 'system', 'content': r['system']}, {'role': 'user', 'content': r['user']}]
                p_ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False)['input_ids']
                L = max(len(c) for c in conts)
                ids = torch.full((len(READS), len(p_ids) + L), tok.pad_token_id or tok.eos_token_id)
                att = torch.zeros_like(ids)
                for k, c in enumerate(conts):                              # 오른쪽 채움 — 앞부분(프롬프트) 위치는 모두 같다
                    seq = p_ids + c
                    ids[k, :len(seq)] = torch.tensor(seq); att[k, :len(seq)] = 1
                logp = torch.log_softmax(model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float(), -1)
                score = []
                for k, c in enumerate(conts):
                    s = 0.0
                    for j, t in enumerate(c):
                        s += logp[k, len(p_ids) + j - 1, t].item()
                    score.append(s)
                m = max(score); z = sum(math.exp(s - m) for s in score)
                probs = {c: round(math.exp(s - m) / z, 5) for c, s in zip(READS, score)}
                f.write(json.dumps({'id': r['id'], 'probs': probs}, ensure_ascii=False) + '\n')
        print(f'{src} {len(rows)}개 → {dst}', flush=True)


if __name__ == '__main__':
    main()
