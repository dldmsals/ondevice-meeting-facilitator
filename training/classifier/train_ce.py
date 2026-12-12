# -*- coding: utf-8 -*-
"""안건 ↔ 발언창 cross-encoder 학습.  GPU 지정은 Slurm에 맡긴다 (CUDA_VISIBLE_DEVICES 건드리지 않음)."""
import argparse, json, os, random, time
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='turn{N} 폴더 (train.jsonl, valid.jsonl)')
    p.add_argument('--out', required=True)
    p.add_argument('--model', default='klue/roberta-base')
    p.add_argument('--max-len', type=int, default=512)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0, help='스모크 테스트용 상한')
    return p.parse_args()

class Pairs(Dataset):
    def __init__(self, path, limit=0):
        self.rows = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                self.rows.append(json.loads(line))
                if limit and len(self.rows) >= limit: break
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        return r['agenda'], r['window'], r['label'], len({s for s in r['window'].split() if s.startswith('화자')})

def collate(tok, max_len):
    def f(batch):
        a, b, y, nsp = zip(*batch)
        enc = tok(list(a), list(b), truncation='only_second', max_length=max_len,
                  padding=True, return_tensors='pt')
        enc['labels'] = torch.tensor(y)
        return enc, torch.tensor(nsp)
    return f

def macro_f1(y, p):
    out = []
    for c in (0, 1):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        out.append(2 * pr * rc / max(pr + rc, 1e-9))
    return float(np.mean(out))

@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); Y = []; P = []; S = []
    for enc, nsp in loader:
        labels = enc.pop('labels')
        enc = {k: v.to(dev) for k, v in enc.items()}
        logits = model(**enc).logits
        P.append(logits.argmax(-1).cpu().numpy()); Y.append(labels.numpy()); S.append(nsp.numpy())
    Y = np.concatenate(Y); P = np.concatenate(P); S = np.concatenate(S)
    res = {'macro_f1': macro_f1(Y, P), 'acc': float((Y == P).mean()), 'n': int(len(Y))}
    m = S >= 3
    if m.sum() > 50:
        res['macro_f1_3인이상'] = macro_f1(Y[m], P[m]); res['n_3인이상'] = int(m.sum())
    return res

def main():
    a = parse()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    print(f'[설정] {vars(a)}', flush=True)
    # GPU를 못 잡으면 조용히 CPU로 떨어지지 않고 즉시 멈춘다.
    # (CPU 폴백은 10배 느려 시간 제한에 걸려 죽는다 — 2026-10-18 E10 1차에서 3건 손실)
    if not torch.cuda.is_available():
        import subprocess
        print('[중단] torch가 GPU를 잡지 못했다. CPU로 돌리지 않고 멈춘다.', flush=True)
        print(f'  torch {torch.__version__} / cuda {torch.version.cuda} / device_count {torch.cuda.device_count()}', flush=True)
        print(f"  SLURM_JOB_GPUS={os.environ.get('SLURM_JOB_GPUS')} NODE={os.environ.get('SLURMD_NODENAME')}", flush=True)
        try:
            print(subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=20).stdout[:600], flush=True)
        except Exception as e:
            print('  nvidia-smi 실패:', e, flush=True)
        raise SystemExit(2)
    dev = 'cuda'
    print(f'[장치] {dev} / {torch.cuda.get_device_name(0)} — Slurm이 배정', flush=True)
    torch.zeros(8, device=dev)          # 실제로 연산이 되는지 먼저 확인

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(dev)
    tr = Pairs(f'{a.data}/train.jsonl', a.limit)
    va = Pairs(f'{a.data}/valid.jsonl', a.limit)
    print(f'[데이터] train {len(tr):,} / valid {len(va):,}', flush=True)
    c = collate(tok, a.max_len)
    trl = DataLoader(tr, batch_size=a.batch, shuffle=True, collate_fn=c, num_workers=2, drop_last=True)
    val = DataLoader(va, batch_size=a.batch * 2, shuffle=False, collate_fn=c, num_workers=2)

    steps = len(trl) * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(steps * 0.06), steps)
    use_amp = (dev == 'cuda')
    try:                      # torch 2.4+ 권장 API
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        autocast = lambda: torch.amp.autocast('cuda', enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast = lambda: torch.cuda.amp.autocast(enabled=use_amp)

    best = {'macro_f1': -1}; hist = []
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for i, (enc, _) in enumerate(trl, 1):
            enc = {k: v.to(dev) for k, v in enc.items()}
            with autocast():
                loss = model(**enc).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            run += loss.item()
            if i % 200 == 0:
                print(f'  ep{ep} {i}/{len(trl)} loss {run/200:.4f} ({time.time()-t0:.0f}s)', flush=True)
                run = 0.0
        r = evaluate(model, val, dev); r['epoch'] = ep
        hist.append(r)
        print(f'[에폭 {ep}] {json.dumps(r, ensure_ascii=False)}', flush=True)
        if r['macro_f1'] > best['macro_f1']:
            best = r
            model.save_pretrained(f'{a.out}/best'); tok.save_pretrained(f'{a.out}/best')
    json.dump({'args': vars(a), 'history': hist, 'best': best},
              open(f'{a.out}/result.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'[최종] best {json.dumps(best, ensure_ascii=False)}', flush=True)

if __name__ == '__main__':
    main()
