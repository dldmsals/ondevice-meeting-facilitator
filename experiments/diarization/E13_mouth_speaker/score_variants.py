#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""입 점수 정의 몇 가지를 trial01 은 라벨로 비교한다 (E13 Q2가 70~85%일 때 "한 번만 다듬기", 개발용).

  experiments/diarization/E13_mouth_speaker/.venv/bin/python experiments/diarization/E13_mouth_speaker/score_variants.py --signals ... --cam .../cam.jsonl --seats "..." --out .../variants.json

cam.jsonl의 open·jaw 값으로 점수를 다시 계산할 뿐 영상은 다시 보지 않는다. 지표는 compare_mic.py와 같다.
"""
import argparse, collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_mic import run_stage1, load_cam, silver, auc


def window_stat(t, v, win, fn, centered=False, min_n=3):
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        if np.isnan(v[i]):
            continue
        lo, hi = (t[i] - win / 2, t[i] + win / 2) if centered else (t[i] - win + 1e-6, t[i])
        m = (t >= lo) & (t <= hi) & ~np.isnan(v)
        if m.sum() >= min_n:
            out[i] = fn(t[m], v[m])
    return out


def person_norm(t, s, hist=60.0):
    """그 사람의 지난 hist초 점수 중앙값으로 나눈다 (지난 것만). 표정이 큰 사람·작은 사람 차이를 줄이려는 것."""
    out = np.full(len(s), np.nan)
    for i in range(len(s)):
        m = (t > t[i] - hist) & (t <= t[i]) & ~np.isnan(s)
        if m.sum() >= 20 and not np.isnan(s[i]):
            med = np.median(s[m])
            out[i] = s[i] / med if med > 1e-6 else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--signals', required=True)
    ap.add_argument('--cam', required=True)
    ap.add_argument('--seats', required=True)
    ap.add_argument('--lag-ms', type=float, default=50.0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    seats = []
    for s in a.seats.split(','):
        name, chip, cam = s.rsplit(':', 2)
        seats.append({'name': name, 'chip': float(chip), 'cam': float(cam)})
    K = len(seats)
    T, DB, FL, RAW, CUR, margin = run_stage1(a.signals, seats, 12.0)
    tv, A, box = load_cam(a.cam, seats)
    ta = tv - a.lag_ms / 1000
    ok = (ta >= T[0]) & (ta <= T[-1])
    tick = np.clip(np.searchsorted(T, ta), 0, len(T) - 1)
    LAB = silver(T, DB, FL, RAW, CUR, margin)
    flab = [LAB[tick[i]] if ok[i] else None for i in range(len(tv))]
    O, J = A['open'], A['jaw']
    std = lambda tt, vv: float(np.std(vv))
    dif = lambda tt, vv: float(np.mean(np.abs(np.diff(vv)))) if len(vv) > 1 else np.nan
    V = collections.OrderedDict()
    col = lambda f: np.stack([f(k) for k in range(K)], 1)
    V['a. open 표준편차 0.6초 (미리 정한 것)'] = col(lambda k: window_stat(tv, O[:, k], 0.6, std))
    V['b. open 표준편차 1.0초'] = col(lambda k: window_stat(tv, O[:, k], 1.0, std, min_n=4))
    V['c. open 프레임 간 변화 평균 0.6초'] = col(lambda k: window_stat(tv, O[:, k], 0.6, dif))
    V['d. a를 사람별 지난 60초 중앙값으로 나눔'] = col(lambda k: person_norm(tv, V['a. open 표준편차 0.6초 (미리 정한 것)'][:, k]))
    V['e. b를 사람별 지난 60초 중앙값으로 나눔'] = col(lambda k: person_norm(tv, V['b. open 표준편차 1.0초'][:, k]))
    V['f. jawOpen 표준편차 0.6초'] = col(lambda k: window_stat(tv, J[:, k], 0.6, std))
    V['(참고) open 표준편차 0.6초 가운데 창 — 0.3초 앞을 봐야 해서 실시간 아님'] = col(lambda k: window_stat(tv, O[:, k], 0.6, std, centered=True))
    sp = [i for i in range(len(tv)) if flab[i] is not None and flab[i] >= 0]
    sil = [i for i in range(len(tv)) if flab[i] == -2]
    res = collections.OrderedDict()
    for name, S in V.items():
        w = collections.defaultdict(list)
        for i in sp:
            k = flab[i]
            for j in range(K):
                if j != k and not np.isnan(S[i, k]) and not np.isnan(S[i, j]):
                    w[k].append(1.0 if S[i, k] > S[i, j] else 0.5 if S[i, k] == S[i, j] else 0.0)
        allw = [x for v in w.values() for x in v]
        r = {'짝비교_%': round(100 * np.mean(allw), 1), 'n': len(allw)}
        for k in range(K):
            r[f'seat{k + 1}_%'] = round(100 * np.mean(w[k]), 1)
            pos = [S[i, k] for i in sp if flab[i] == k and not np.isnan(S[i, k])]
            neg = [S[i, k] for i in sp + sil if flab[i] != k and not np.isnan(S[i, k])]
            r[f'AUC_seat{k + 1}'] = round(auc(pos, neg), 3)
        res[name] = r
        print(f'{name:60s} {r}')
    json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
