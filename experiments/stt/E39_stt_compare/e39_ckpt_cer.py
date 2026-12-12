# -*- coding: utf-8 -*-
"""E39 M2 — 미세 학습 체크포인트마다 AI Hub 개발 세트 글자 오류율 (데이터센터 GPU, 12-06).

README 고정 사항: "체크포인트는 학습 자료 개발 부분 오류율로 고름" — rec3는 여기서 쓰지 않는다.
개발 세트 = prep_sv_finetune.py가 만든 dev.jsonl(71314 VL_토론 라벨 + VS_토론 소리, 학습에 안 쓴 출처).
원래 가중치(model.pt)도 같은 줄에 넣어 '학습 전' 기준을 같이 잰다. 글자는 안 찍고 숫자만.

  python e39_ckpt_cer.py --model-dir <SenseVoiceSmall> --exp <학습 폴더> --dev data/sv/dev.jsonl --out <json> [--limit 0]
"""
import argparse, glob, json, os, re, time

STRIP = re.compile(r'[^가-힣A-Za-z0-9]')
TAG = re.compile(r'<\|[^|]*\|>')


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
    ap.add_argument('--exp', required=True)
    ap.add_argument('--dev', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch', type=int, default=16)
    a = ap.parse_args()
    from funasr import AutoModel
    rows = [json.loads(l) for l in open(a.dev, encoding='utf-8') if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    wavs = [r['source'] for r in rows]
    refs = [STRIP.sub('', r['target']) for r in rows]
    cks = [('원본', None)] + [(os.path.basename(p), p) for p in
                             sorted(glob.glob(os.path.join(a.exp, 'model.pt.ep*')), key=os.path.getmtime)]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name, ck in cks:
        if name in res:
            continue
        t = time.time()
        kw = dict(model=a.model_dir, device='cuda:0', disable_update=True)
        if ck:
            kw['init_param'] = ck
        m = AutoModel(**kw)
        hyp = []
        for i in range(0, len(wavs), a.batch):
            out = m.generate(input=wavs[i:i + a.batch], language='ko', use_itn=True, batch_size=len(wavs[i:i + a.batch]))
            hyp += [STRIP.sub('', TAG.sub('', o['text'])) for o in out]
        e = sum(ed(r, h) for r, h in zip(refs, hyp))
        n = sum(map(len, refs))
        res[name] = {'cer': round(e / n, 4), 'n_utt': len(refs), 'n_char': n, 'sec': round(time.time() - t)}
        print(name, res[name], flush=True)
        json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
        del m
    best = min((k for k in res if k != '원본'), key=lambda k: res[k]['cer'], default=None)
    print('원본', res.get('원본'), '| 가장 낮은 체크포인트', best, res.get(best))


if __name__ == '__main__':
    main()
