# -*- coding: utf-8 -*-
"""E39 M4 γ 고르기 — 개발 세트(팀 받아쓰기 평가 세트 172문장, 읽기만)에서 안건 낱말 힌트 점수 γ를 고른다 (12-07, README §2-1).

두 조건(seed 7):
  관련+방해: 문장마다 정답 글에서 hot_words로 뽑은 낱말 중 가장 긴 2개 + 다른 문장 낱말 8개 = 10개
  방해만   : 다른 문장 낱말 10개 (그 문장 정답에 들어 있는 낱말은 방해로 안 씀)
γ ∈ {0, 0.5, 1, 1.5, 2, 3}. 규칙: "방해만" 오류율이 γ=0보다 0.2%p 넘게 나빠지지 않는 γ 중 "관련+방해"가 가장 낮은 것.
rec3는 쓰지 않는다. 글자는 화면·파일에 안 쓴다 — 숫자만.

  python e39_hot_dev.py --model-dir models/sensevoice --set ~/stt_eval/set --lm mix4.pkl --out dev_hot.json
"""
import argparse, json, os, random, re, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_decode as D  # noqa: E402
import ctc_lm, ctc_hot  # noqa: E402
from e39_dev import ed, STRIP  # noqa: E402


def lists(refs, seed=7):
    rnd = random.Random(seed)
    own = [ctc_hot.hot_words([r['text']]) for r in refs]
    pool = sorted({w for ws in own for w in ws})
    rel, dis = [], []
    for r, ws in zip(refs, own):
        flat = STRIP.sub('', r['text'])
        others = [w for w in pool if w not in flat]
        top = sorted(ws, key=lambda w: (-len(w), ws.index(w)))[:2]
        rel.append(top + rnd.sample(others, 8))
        dis.append(rnd.sample(others, 10))
    return rel, dis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--model-file', default='model.int8.onnx')
    ap.add_argument('--set', required=True)
    ap.add_argument('--lm', required=True)
    ap.add_argument('--alpha', type=float, default=0.2)
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--beam', type=int, default=8)
    ap.add_argument('--gammas', default='0,0.5,1,1.5,2,3')
    ap.add_argument('--out', default='dev_hot.json')
    a = ap.parse_args()
    sv = D.SenseVoice(a.model_dir, model_file=a.model_file)
    lm = ctc_lm.NGram.load(a.lm)
    refs = [json.loads(l) for l in open(os.path.join(a.set, 'refs.jsonl'), encoding='utf-8') if l.strip()]
    rel, dis = lists(refs)
    t0 = time.time()
    items = [(r['set'], STRIP.sub('', r['text']), sv.logits(D.read_wav(os.path.join(a.set, r['wav'])))) for r in refs]
    print(f'logits {len(items)}개 {time.time() - t0:.0f}초 · 관련 낱말 {sum(len(x) - 8 for x in rel)}개', flush=True)

    def run(make, hl=None):
        e = {'clean': [0, 0], 'room': [0, 0]}
        tm, hit, want, fa = [], 0, 0, 0
        for n, (s, ref, lp) in enumerate(items):
            dec = make(hl[n] if hl else None)
            t = time.time(); hyp = STRIP.sub('', dec(lp)); tm.append(time.time() - t)
            e[s][0] += ed(ref, hyp); e[s][1] += len(ref)
            if hl:
                for w in hl[n]:
                    if w in ref:
                        want += 1; hit += w in hyp
                    elif w in hyp:
                        fa += 1
        r = {'clean': round(e['clean'][0] / e['clean'][1], 4), 'room': round(e['room'][0] / e['room'][1], 4),
             'all': round((e['clean'][0] + e['room'][0]) / (e['clean'][1] + e['room'][1]), 4),
             'sec_med': round(float(np.median(tm)), 3), 'sec_max': round(max(tm), 3)}
        if hl:
            r |= {'hot_in_ref': want, 'hot_hit': hit, 'false_hot': fa}
        return r

    res = {'B1_greedy': run(lambda _: sv.greedy)}
    print('B1', res['B1_greedy'], flush=True)
    for g in [float(x) for x in a.gammas.split(',')]:
        for name, hl in (('rel', rel), ('dis', dis)):
            mk = lambda w, g=g: ctc_hot.HotDecoder(sv, lm, w, gamma=g, alpha=a.alpha, beta=a.beta, beam=a.beam).decode
            res[f'{name}_g{g}'] = run(mk, hl)
            print(f'γ {g} {name}', res[f'{name}_g{g}'], flush=True)
    gs = [float(x) for x in a.gammas.split(',')]
    base = res['dis_g0.0']['all']
    ok = [g for g in gs if res[f'dis_g{g}']['all'] <= base + 0.002 + 1e-9]
    pick = min(ok, key=lambda g: (res[f'rel_g{g}']['all'], g))
    print(f'고른 γ = {pick} (방해만 허용 {ok})', flush=True)
    json.dump({'lm': os.path.basename(a.lm), 'alpha': a.alpha, 'beta': a.beta, 'beam': a.beam, 'n': len(items),
               'n_rel_words': sum(len(x) - 8 for x in rel), 'res': res, 'allowed': ok, 'pick_gamma': pick},
              open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
