#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""데모 진단: 20초 동안 소리 크기와 칩 방향을 재서, 말소리 방향이 어디에 모이는지 보여 준다.

  python3 tools/replay/diag.py --host <보드 IPv6> [--sec 20]

창은 뜨지 않는다. 실행하고 한 사람씩 번갈아 5초씩 말한다.
"""
import argparse, collections, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from viewer import LiveSource

ap = argparse.ArgumentParser(); ap.add_argument('--host', required=True); ap.add_argument('--sec', type=float, default=20)
a = ap.parse_args()
src = LiveSource(a.host)
print(f'{a.sec:.0f}초 동안 잽니다. 지금부터 한 사람씩 5초씩 번갈아 말해 주세요.\n', flush=True)
rows, t0, last = [], time.monotonic(), 0
try:
    while time.monotonic() - t0 < a.sec:
        rows += src.signals()
        el = time.monotonic() - t0
        if el - last >= 1 and rows:
            last = el
            recent = rows[-50:]
            db = np.array([r[1] for r in recent]); doa = [r[2] for r in recent if r[2] is not None]
            print(f'  {el:4.0f}초  소리 최대 {db.max():6.1f}dB  중간 {np.median(db):6.1f}dB  칩 방향 {doa[-1] if doa else "-"}°', flush=True)
        time.sleep(0.05)
finally:
    src.stop()
if not rows:
    sys.exit('신호가 하나도 안 왔습니다: ' + ' / '.join(src.err))
db = np.array([r[1] for r in rows]); floor = np.percentile(db, 10)
loud = [r[2] for r in rows if r[1] >= floor + 12 and r[2] is not None]
print(f'\n소리 바닥 {floor:.1f}dB · 말소리 기준(바닥+12) {floor + 12:.1f}dB · 그보다 큰 칸 {len(loud)}/{len(rows)}개 ({len(loud) / len(rows) * 100:.0f}%)')
h = collections.Counter(int(d) // 15 * 15 for d in loud)
print('말소리 방향 분포 (15° 칸):')
for k, v in sorted(h.items(), key=lambda kv: -kv[1])[:6]:
    print(f'  {k:3d}~{k + 15:3d}°  {v:4d}칸  {"█" * int(v / max(h.values()) * 30)}')
for e in src.err:
    print('[보드]', e)
