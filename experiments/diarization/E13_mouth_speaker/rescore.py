#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cam.jsonl의 open 값으로 mouth를 다시 계산한다 — 랜드마크 점수(lm_score)가 기준보다 낮은 얼굴은 입이 안 보인 것으로 친다 (E13, NPU 랜드마크용).

  python3 experiments/diarization/E13_mouth_speaker/rescore.py 입력/cam.jsonl 출력/cam.jsonl --score-min 0.9
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'app', 'input'))   # cam_mouth.py는 저장소 app/input/
from cam_mouth import Tracker

ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--score-min', type=float, default=0.9)
a = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
trk, drop = Tracker(), 0
with open(a.dst, 'w') as fo:
    for line in open(a.src):
        r = json.loads(line)
        faces = []
        for f in r['faces']:
            g = {k: v for k, v in f.items() if k not in ('id', 'mouth')}
            if g.get('lm_score') is not None and g['lm_score'] < a.score_min:
                g['open'] = None; drop += 1
            faces.append(g)
        trk.assign(r['t_ms'] / 1000, faces)
        fo.write(json.dumps({'t_ms': r['t_ms'], 'faces': faces}) + '\n')
print(f'[rescore] 점수 {a.score_min} 미만 {drop}개를 입 안 보임으로')
