# -*- coding: utf-8 -*-
"""E10 2차 — 「현재 안건 × 최근 W턴 → 관련/무관」 cross-encoder 학습 (생성 회의 LLM 라벨).

train_ce.py(1차, 말뭉치)를 바탕으로 바꾼 것:
  · 입력 형식 {id, agenda, window, label} (build_e10b.py)
  · 에폭마다 dev 입력(라벨 없음)의 관련 확률을 pred_dev_ep{k}.jsonl로 쓴다 — 채점은 맥에서 사람 정답으로
    (사람 라벨은 서버로 보내지 않는다)
  · 에폭마다 체크포인트 ep{k}/ — dev 채점 뒤 고른 에폭만 남기고 지운다
  · 서버 확인용 valid는 LLM 라벨(학습 회의의 5%)이다. 진짜 평가가 아니다
  · --allow-cpu: 맥에서 작은 모델로 코드만 확인할 때. 서버에서는 쓰지 않는다 (GPU를 못 잡으면 멈춘다)

GPU 지정은 Slurm에 맡긴다 (CUDA_VISIBLE_DEVICES 건드리지 않음).
"""
import argparse, json, os, random, time
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='데이터/e10b/<설정> (train.jsonl, valid.jsonl, dev_in.jsonl)')
    p.add_argument('--out', required=True)
    p.add_argument('--model', default='klue/roberta-base')
    p.add_argument('--max-len', type=int, default=512)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0, help='스모크 테스트용 상한 (train·valid·dev 각각)')
    p.add_argument('--allow-cpu', action='store_true', help='맥 코드 확인용. 서버에서는 쓰지 않는다')
    return p.parse_args()


def load(path, limit=0):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


class Pairs(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        nsp = len({l.split(':', 1)[0] for l in r['window'].split('\n') if ':' in l})
        return r['agenda'], r['window'], r.get('label', -1), nsp


class collate:
    """DataLoader 작업자로 넘기려면 피클이 되어야 한다 (맥의 spawn 방식에서 닫힌 함수는 안 됨)."""
    def __init__(self, tok, max_len): self.tok, self.max_len = tok, max_len
    def __call__(self, batch):
        a, b, y, nsp = zip(*batch)
        enc = self.tok(list(a), list(b), truncation='only_second', max_length=self.max_len, padding=True, return_tensors='pt')
        return enc, torch.tensor(y), torch.tensor(nsp)


def macro_f1(y, p):
    out = []
    for c in (0, 1):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        out.append(2 * pr * rc / max(pr + rc, 1e-9))
    return float(np.mean(out))


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); P = []; Y = []
    for enc, y, _ in loader:
        enc = {k: v.to(dev) for k, v in enc.items()}
        P.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def main():
    a = parse()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    print(f'[설정] {vars(a)}', flush=True)
    if torch.cuda.is_available():
        dev = 'cuda'
        print(f'[장치] cuda / {torch.cuda.get_device_name(0)} — Slurm이 배정', flush=True)
    elif a.allow_cpu:
        dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
        print(f'[장치] {dev} (--allow-cpu, 코드 확인용)', flush=True)
    else:
        # GPU를 못 잡으면 조용히 CPU로 떨어지지 않고 즉시 멈춘다 (2026-10-18 E10 1차에서 3건 손실)
        print('[중단] torch가 GPU를 잡지 못했다. CPU로 돌리지 않고 멈춘다.', flush=True)
        print(f"  torch {torch.__version__} / cuda {torch.version.cuda} / SLURM_JOB_GPUS={os.environ.get('SLURM_JOB_GPUS')}", flush=True)
        raise SystemExit(2)
    torch.zeros(8, device=dev)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(dev)
    tr, va, dv = (load(f'{a.data}/{n}.jsonl', a.limit) for n in ('train', 'valid', 'dev_in'))
    print(f'[데이터] train {len(tr):,} (무관 {sum(r["label"] == 0 for r in tr) / len(tr):.1%}) / valid {len(va):,} / dev 입력 {len(dv):,}', flush=True)
    c = collate(tok, a.max_len)
    trl = DataLoader(Pairs(tr), batch_size=a.batch, shuffle=True, collate_fn=c, num_workers=2, drop_last=True)
    val = DataLoader(Pairs(va), batch_size=a.batch * 2, shuffle=False, collate_fn=c, num_workers=2)
    dvl = DataLoader(Pairs(dv), batch_size=a.batch * 2, shuffle=False, collate_fn=c, num_workers=2)

    steps = len(trl) * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(steps * 0.06), steps)
    use_amp = (dev == 'cuda')
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        autocast = lambda: torch.amp.autocast('cuda', enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast = lambda: torch.cuda.amp.autocast(enabled=use_amp)

    hist = []
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for i, (enc, y, _) in enumerate(trl, 1):
            enc = {k: v.to(dev) for k, v in enc.items()}
            with autocast():
                loss = model(**enc, labels=y.to(dev)).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            run += loss.item()
            if i % 200 == 0:
                print(f'  ep{ep} {i}/{len(trl)} loss {run / 200:.4f} ({time.time() - t0:.0f}s)', flush=True)
                run = 0.0
        p, y = predict(model, val, dev)
        r = {'epoch': ep, 'valid_llm_macro_f1': macro_f1(y, (p > 0.5).astype(int)), 'valid_n': int(len(y)),
             'train_sec': round(time.time() - t0)}
        pd, _ = predict(model, dvl, dev)
        with open(f'{a.out}/pred_dev_ep{ep}.jsonl', 'w', encoding='utf-8') as f:
            for row, pr in zip(dv, pd):
                f.write(json.dumps({'id': row['id'], 'p_rel': round(float(pr), 5)}) + '\n')
        model.save_pretrained(f'{a.out}/ep{ep}'); tok.save_pretrained(f'{a.out}/ep{ep}')
        hist.append(r)
        print(f'[에폭 {ep}] {json.dumps(r, ensure_ascii=False)}', flush=True)
    json.dump({'args': vars(a), 'history': hist}, open(f'{a.out}/result.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('[끝] dev 예측: ' + ', '.join(f'pred_dev_ep{h["epoch"]}.jsonl' for h in hist), flush=True)


if __name__ == '__main__':
    main()
