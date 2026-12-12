# -*- coding: utf-8 -*-
"""E39 M2 원인 가르기 (12-07, 사용자 "원인부터 가르기") — 보드용 int8 ONNX를 AI Hub 토론 개발 세트(1,030발언)에 돌려
데이터센터 PyTorch 오류율(원본 11.41% · ep2 7.27%, e39_ckpt_cer.py)과 견준다. rec3는 쓰지 않는다.

  int8 ep2 ≈ 7.3%  → 바꾸기(양자화)는 문제없음 — rec3에서 나빠진 건 학습(받아 적는 규칙·영역) 탓
  int8 ep2 ≫ 7.3% → 양자화가 미세 학습 모델을 망가뜨림

디코딩은 sv_decode.py 직접 1등(B1과 같은 특징·같은 방식, 한국어·ITN 켬). 글자는 안 찍고 숫자만.
  python e39_int8_dev.py --dev data/sv/dev.jsonl --model-dir exp/onnx_orig exp/sv_ft1/onnx_ep2 --out exp/int8_dev.json
"""
import argparse, json, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_decode as D  # noqa: E402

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
    ap.add_argument('--dev', required=True)
    ap.add_argument('--model-dir', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.dev, encoding='utf-8') if l.strip()]
    refs = [STRIP.sub('', r['target']) for r in rows]
    res = {}
    for md in a.model_dir:
        t = time.time()
        sv = D.SenseVoice(md, threads=a.threads)
        E = S = I = 0
        e = 0
        for r, ref in zip(rows, refs):
            hyp = STRIP.sub('', sv.greedy(sv.logits(D.read_wav(r['source']))))
            e += ed(ref, hyp)
        n = sum(map(len, refs))
        res[md] = {'cer_int8_greedy': round(e / n, 4), 'n_utt': len(rows), 'n_char': n, 'sec': round(time.time() - t)}
        print(md, res[md], flush=True)
    json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
