# -*- coding: utf-8 -*-
"""E39 M1 조율 — 개발 세트(팀 받아쓰기 평가 세트: 낭독 100 + 보드 마이크 방 72, 읽기만)에서 α·β 칸을 다 돌려 글자 오류율 (12-06).

logits는 한 번만 계산해 두고 고르는 법만 바꾼다. rec3는 쓰지 않는다(시험 세트).
글자는 화면·파일에 안 쓴다 — 숫자만 (결과는 보드 E39 폴더 dev_grid.json).

  python e39_dev.py --model-dir <SenseVoice> --set ~/stt_eval/set --lm nikl4.pkl [--alphas 0.2,0.3,0.5,0.7,1.0 --betas 0,0.5,1,2]
"""
import argparse, json, os, re, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_decode as D  # noqa: E402
import ctc_lm  # noqa: E402

STRIP = re.compile(r'[^가-힣A-Za-z0-9]')


def ed(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[:], i
        for j, cb in enumerate(b, 1):
            d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (ca != cb))
    return d[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--model-file', default='model.int8.onnx')
    ap.add_argument('--set', required=True)
    ap.add_argument('--lm', required=True)
    ap.add_argument('--alphas', default='0.2,0.3,0.5,0.7,1.0')
    ap.add_argument('--betas', default='0,0.5,1,2')
    ap.add_argument('--beam', type=int, default=8)
    ap.add_argument('--out', default='dev_grid.json')
    a = ap.parse_args()
    sv = D.SenseVoice(a.model_dir, model_file=a.model_file)
    lm = ctc_lm.NGram.load(a.lm)
    refs = [json.loads(l) for l in open(os.path.join(a.set, 'refs.jsonl'), encoding='utf-8') if l.strip()]
    t0 = time.time()
    items = []
    for r in refs:
        lp = sv.logits(D.read_wav(os.path.join(a.set, r['wav'])))
        items.append((r['set'], STRIP.sub('', r['text']), lp))
    print(f'logits {len(items)}개 {time.time() - t0:.0f}초', flush=True)

    def run(fn):
        e = {'clean': [0, 0], 'room': [0, 0]}
        tm = []
        for s, ref, lp in items:
            t = time.time(); hyp = STRIP.sub('', fn(lp)); tm.append(time.time() - t)
            e[s][0] += ed(ref, hyp); e[s][1] += len(ref)
        allc = (e['clean'][0] + e['room'][0]) / (e['clean'][1] + e['room'][1])
        return {'clean': round(e['clean'][0] / e['clean'][1], 4), 'room': round(e['room'][0] / e['room'][1], 4),
                'all': round(allc, 4), 'sec_med': round(float(np.median(tm)), 3), 'sec_max': round(max(tm), 3)}

    res = {'greedy': run(sv.greedy)}
    print('greedy', res['greedy'], flush=True)
    for al in [float(x) for x in a.alphas.split(',')]:
        for be in [float(x) for x in a.betas.split(',')]:
            dec = ctc_lm.Decoder(sv, lm, alpha=al, beta=be, beam=a.beam)
            r = run(dec.decode)
            res[f'a{al}_b{be}'] = r
            print(f'α {al} β {be}', r, flush=True)
    json.dump({'lm': os.path.basename(a.lm), 'beam': a.beam, 'n': len(items), 'res': res}, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
