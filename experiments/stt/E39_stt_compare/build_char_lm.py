# -*- coding: utf-8 -*-
"""E39 M1 — 한국어 글자(음절)+띄어쓰기 n-gram 언어 모델 만들기 (interpolated Kneser-Ney, 12-06).

글: NIKL 일상 대화 요약 말뭉치(SDSC 2023)의 발언(form). 한글과 띄어쓰기만 남긴다(띄어쓰기 = '_', 발언 시작 = '^' × (n-1)).
문서 1%는 떼어 두고 글자당 평균 log 확률(=숫자·영문 등 언어 모델 밖 글자에 줄 값의 참고)과 혼잡도를 잰다.
결과는 맥 전용 ~/받아쓰기_E39/lm/ 에 pickle — {'order', 'prob': {ngram: ln p}, 'bow': {ctx: ln γ}, 'unk'}.

  python3 experiments/stt/E39_stt_compare/build_char_lm.py --order 4 --min-count 2 --out ~/받아쓰기_E39/lm/nikl4.pkl
  --extra 파일:비율 ...  한 줄 = 발언 하나인 글을 더한다(비율 0.5 = 줄의 절반만 무작위로). 떼어 둔 글은 늘 NIKL 1%.
  (M1b, 12-06: 로컬 AI Hub 71314 방송 대화체 · 71481 심층인터뷰 학습(TL) 라벨의 받아 적은 글 — 맥 전용 ~/받아쓰기_E39/corpus/)
"""
import argparse, collections, glob, json, math, os, pickle, random, re, time

NIKL = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'NIKL_SDSC_2023_v1.0')
KEEP = re.compile(r'[^가-힣\s]')


def norm(t):
    t = KEEP.sub(' ', t)
    return '_'.join(t.split())


def load_texts(hold=0.01, seed=1):
    files = sorted(glob.glob(os.path.join(NIKL, 'SDSC*.json')))
    random.Random(seed).shuffle(files)
    nh = max(1, int(len(files) * hold))
    tr, he = [], []
    for i, f in enumerate(files):
        d = json.load(open(f, encoding='utf-8'))
        for doc in d['document']:
            for u in doc['utterance']:
                s = norm(u['form'])
                if s:
                    (he if i < nh else tr).append(s)
    return tr, he


def build(texts, N, D=0.75, min_count=2):
    pad = '^' * (N - 1)
    t0 = time.time()
    top = collections.Counter()
    for s in texts:
        x = pad + s
        for i in range(N - 1, len(x)):
            top[x[i - N + 1:i + 1]] += 1
    print(f'  {N}-gram 세기 {len(top):,}개 ({time.time() - t0:.0f}초)', flush=True)
    counts = {N: top}
    for k in range(N - 1, 0, -1):                       # 낮은 차수 = 이어짐 수(서로 다른 왼쪽 글자 수)
        c = collections.Counter()
        for g in counts[k + 1]:
            c[g[1:]] += 1
        counts[k] = c
        print(f'  {k}-gram 이어짐 {len(c):,}개', flush=True)
    vocab = [g for g in counts[1] if g != '^']
    V = len(vocab)
    prob, bow = {}, {}
    # 1-gram: KN 이어짐 수 + 균등 분포로 보간
    tot = sum(v for g, v in counts[1].items() if g != '^')
    n1 = len(vocab)
    lam = D * n1 / tot
    p1 = {g: (max(counts[1][g] - D, 0) / tot) + lam / V for g in vocab}
    for g, p in p1.items():
        prob[g] = math.log(p)
    lower = p1
    for k in range(2, N + 1):
        c = counts[k]
        den, nctx = collections.Counter(), collections.Counter()
        for g, v in c.items():
            den[g[:-1]] += v
            nctx[g[:-1]] += 1
        cur = {}
        for g, v in c.items():
            h, w = g[:-1], g[-1]
            if w == '^':
                continue
            gam = D * nctx[h] / den[h]
            pl = lower.get(g[1:])
            if pl is None:                               # 낮은 차수에서 잘린 것: 되물림 값으로 근사
                pl = math.exp(_backoff(prob, bow, g[1:-1], w))
            p = max(v - D, 0) / den[h] + gam * pl
            cur[g] = p
        for h in den:
            bow[h] = math.log(D * nctx[h] / den[h])
        kept = 0
        for g, p in cur.items():
            if k >= 3 and c[g] < min_count:
                continue
            prob[g] = math.log(p)
            kept += 1
        print(f'  {k}-gram 남김 {kept:,} / {len(cur):,}', flush=True)
        lower = cur
        del counts[k - 1]
    # 쓰이지 않는 문맥의 bow 정리(그 문맥으로 끝나는 확률이 하나도 안 남았으면 굳이 둘 필요는 없지만 되물림엔 필요 → 남김)
    return {'order': N, 'prob': prob, 'bow': bow, 'unk': math.log(1.0 / (V * 10)), 'vocab': V}


def _backoff(prob, bow, h, w):
    b = 0.0
    while True:
        p = prob.get(h + w)
        if p is not None:
            return b + p
        if not h:
            return b + math.log(1e-6)
        b += bow.get(h, 0.0)
        h = h[1:]


def evaluate(model, texts):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ctc_lm import NGram
    lm = NGram(model)
    N = model['order']
    tot, n = 0.0, 0
    for s in texts:
        ctx = '^' * (N - 1)
        for ch in s:
            tot += lm.logp(ctx, ch)
            ctx = (ctx + ch)[-(N - 1):]
            n += 1
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--order', type=int, default=5)
    ap.add_argument('--min-count', type=int, default=2)
    ap.add_argument('--out', required=True)
    ap.add_argument('--extra', nargs='*', default=[])
    a = ap.parse_args()
    t0 = time.time()
    tr, he = load_texts()
    rng = random.Random(2)
    for spec in a.extra:
        path, frac = (spec.rsplit(':', 1) + ['1'])[:2] if ':' in spec else (spec, '1')
        frac = float(frac)
        k = 0
        for line in open(os.path.expanduser(path), encoding='utf-8'):
            if frac < 1 and rng.random() >= frac:
                continue
            s = norm(line)
            if s:
                tr.append(s); k += 1
        print(f'  더함 {os.path.basename(path)} × {frac}: 발언 {k:,}', flush=True)
    print(f'발언 학습 {len(tr):,} · 떼어 둔 {len(he):,} · 글자 {sum(map(len, tr)):,}', flush=True)
    m = build(tr, a.order, min_count=a.min_count)
    avg = evaluate(m, he)
    m['avg_logp'] = avg
    print(f'떼어 둔 글 글자당 평균 ln p {avg:.3f} (혼잡도 {math.exp(-avg):.1f}) · 항목 {len(m["prob"]):,} + 문맥 {len(m["bow"]):,} · {time.time() - t0:.0f}초')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'wb') as f:
        pickle.dump(m, f, protocol=5)
    print('저장', a.out, f'{os.path.getsize(a.out) / 1e6:.0f}MB')


if __name__ == '__main__':
    main()
