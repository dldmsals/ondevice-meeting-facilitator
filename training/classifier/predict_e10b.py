# -*- coding: utf-8 -*-
"""E10 2차 분류기(저장된 체크포인트)로 새 입력(라벨 없음)의 관련 확률만 낸다 — 11-24 STT 잡음 dev 평가용. 채점은 맥에서.

  python code/predict_e10b.py --ckpt out/e10b/W4/ep2 --inputs data/e10b/W4/dev_in_noisy10.jsonl --out out/e10b/W4/pred_dev_noisy10_ep2.jsonl
"""
import argparse, json, os, sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_e10b import Pairs, collate, load, predict   # 학습 때와 같은 입력 묶기·예측


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--out', nargs='+', required=True)
    ap.add_argument('--max-len', type=int, default=512)
    ap.add_argument('--batch', type=int, default=64)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print('[중단] GPU 없음 — CPU로 돌리지 않는다', flush=True); raise SystemExit(2)
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(a.ckpt).to('cuda').eval()
    c = collate(tok, a.max_len)
    for src, dst in zip(a.inputs, a.out):
        rows = load(src)
        p, _ = predict(model, DataLoader(Pairs(rows), batch_size=a.batch, shuffle=False, collate_fn=c, num_workers=2), 'cuda')
        with open(dst, 'w', encoding='utf-8') as f:
            for r, pr in zip(rows, p):
                f.write(json.dumps({'id': r['id'], 'p_rel': round(float(pr), 5)}) + '\n')
        print(f'{src} {len(rows)}개 → {dst}', flush=True)


if __name__ == '__main__':
    main()
