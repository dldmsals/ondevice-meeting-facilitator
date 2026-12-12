# -*- coding: utf-8 -*-
"""E10 2차 채점 — 서버에서 받아 온 dev 예측(라벨 없음)을 맥에 있는 사람 정답으로 채점한다.

  python3 training/classifier/score_e10b.py --baseline                  베이스라인 (다수 · 단어 겹침 · LLM 라벨러)
  python3 training/classifier/score_e10b.py 결과/e10b                    <폴더>/<설정>/pred_dev_ep{k}.jsonl 전부

지표: Macro F1(관련·무관), 무관 정밀·재현, κ — 임계값 0.5. 회의 단위 부트스트랩 95% 구간(주 지표만).
"""
import argparse, glob, io, json, math, os, random, re, sys, collections

GOLD = '데이터/e10b/_dev_gold.jsonl'


def gold():
    return {r['id']: r for r in (json.loads(l) for l in io.open(GOLD, encoding='utf-8'))}


def metrics(pairs):
    """pairs = [(정답, 예측)] 1 관련 0 무관."""
    n = len(pairs)
    def f1(c):
        tp = sum(h == c and p == c for h, p in pairs); fp = sum(h != c and p == c for h, p in pairs); fn = sum(h == c and p != c for h, p in pairs)
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    p0, r0, f0 = f1(0); _, _, f1_ = f1(1)
    po = sum(h == p for h, p in pairs) / n
    ph, pp = sum(h for h, _ in pairs) / n, sum(p for _, p in pairs) / n
    pe = ph * pp + (1 - ph) * (1 - pp)
    return {'macro_f1': (f0 + f1_) / 2, 'unrel_p': p0, 'unrel_r': r0, 'unrel_f1': f0, 'acc': po,
            'kappa': (po - pe) / (1 - pe) if pe < 1 else float('nan'), 'n': n}


def boot(rows, pred, B=2000, seed=0):
    """회의 단위로 다시 뽑아 Macro F1의 95% 구간."""
    by = collections.defaultdict(list)
    for i, r in rows.items():
        if i in pred:
            by[r['conv']].append((r['label'], pred[i]))
    convs = sorted(by); rnd = random.Random(seed); vals = []
    for _ in range(B):
        ps = [p for c in (rnd.choice(convs) for _ in convs) for p in by[c]]
        vals.append(metrics(ps)['macro_f1'])
    vals.sort()
    return vals[int(B * 0.025)], vals[int(B * 0.975)]


def line(name, m, ci=None):
    s = (f"{name:28s} MacroF1 {m['macro_f1']:.3f}" + (f" ({ci[0]:.3f}~{ci[1]:.3f})" if ci else ' ' * 14) +
         f" · 무관 정밀 {m['unrel_p']:.1%} 재현 {m['unrel_r']:.1%} · κ {m['kappa']:.3f} · n {m['n']}")
    print(s)


def baselines(G):
    print(f"dev 창 {len(G)} · 회의 {len({r['conv'] for r in G.values()})} · 무관 {sum(r['label'] == 0 for r in G.values()) / len(G):.1%}\n")
    line('다수(모두 관련)', metrics([(r['label'], 1) for r in G.values()]))
    rows = {json.loads(l)['id']: json.loads(l) for l in io.open('데이터/e10b/W8/dev_in.jsonl', encoding='utf-8')}
    toks = lambda s: set(re.findall(r'[가-힣]{2,}', s))
    ov = {i: len(toks(r['agenda']) & toks(r['window'])) / max(1, len(toks(r['agenda']))) for i, r in rows.items()}
    best = max(((metrics([(G[i]['label'], int(ov[i] > t)) for i in G]), t) for t in sorted(set(ov.values()))),
               key=lambda x: x[0]['macro_f1'])
    line(f'단어 겹침 W8 (임계 {best[1]:.2f}, dev로 고름)', best[0])
    # LLM 라벨러(Sonnet, E14) — 학습 라벨을 만든 쪽이 사람과 얼마나 맞나 = 분류기가 따라갈 수 있는 위쪽 참고선
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data_pipeline', 'labeling'))
    import llm_label as L
    pred = {}
    for c in {r['conv'] for r in G.values()}:
        f = f'{L.SETDIR["dev"]}/sonnet/{c}.out.txt'
        if not os.path.exists(f):
            continue
        t, a, u, _ = L.pack_meeting(c)
        segs, errs, _ = L.parse_answer(io.open(f, encoding='utf-8').read(), len(u), len(a))
        for end, (_, _, g) in enumerate(L.turn_view({'conv': c, 'n_turns': len(u), 'n_agenda': len(a), 'turns': u}, segs), 1):
            if g is not None:
                pred[f'{c}:{end}'] = g
    sub = {i: r for i, r in G.items() if i in pred}
    line(f'LLM 라벨러 Sonnet ({len({r["conv"] for r in sub.values()})}회의)', metrics([(r['label'], pred[i]) for i, r in sub.items()]), boot(sub, pred))


def models(G, root):
    files = sorted(glob.glob(f'{root}/*/pred_dev_ep*.jsonl'))
    if not files:
        raise SystemExit(f'{root}/<설정>/pred_dev_ep*.jsonl 이 없다')
    res = []
    for f in files:
        cfg, ep = f.split('/')[-2], int(re.search(r'ep(\d+)', f)[1])
        pred = {}
        for l in io.open(f, encoding='utf-8'):
            r = json.loads(l); pred[r['id']] = int(r['p_rel'] > 0.5)
        miss = len(set(G) - set(pred))
        m = metrics([(G[i]['label'], pred[i]) for i in G if i in pred])
        res.append((cfg, ep, m, boot(G, pred), miss))
    for cfg, ep, m, ci, miss in res:
        line(f'{cfg} ep{ep}', m, ci) if not miss else print(f'{cfg} ep{ep}: dev 창 {miss}개 예측 없음')
    best = max(res, key=lambda x: x[2]['macro_f1'])
    print(f'\n최고: {best[0]} ep{best[1]} MacroF1 {best[2]["macro_f1"]:.3f}')
    json.dump([{'config': c, 'epoch': e, **m, 'ci': ci} for c, e, m, ci, _ in res],
              io.open(f'{root}/_점수.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', nargs='?')
    ap.add_argument('--baseline', action='store_true')
    a = ap.parse_args()
    G = gold()
    if a.baseline or not a.root:
        baselines(G)
    if a.root:
        models(G, a.root)


if __name__ == '__main__':
    main()
