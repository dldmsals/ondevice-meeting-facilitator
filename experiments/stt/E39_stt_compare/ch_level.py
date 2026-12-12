# 채널별 음량만 숫자로 (12-07, E39 ②). 글자 안 봄.
import json, os, sys, glob
import numpy as np
def db(x): return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) / 32768 + 1e-12)
for s in sys.argv[1:]:
    p = os.path.join(s, 'audio.pcm')
    if not os.path.exists(p): continue
    t0 = json.load(open(os.path.join(s, 'audio.json')))['start_ms']
    a = np.fromfile(p, np.int16).reshape(-1, 2)
    cut = os.path.join(s, 'stt_sv_cut.jsonl')
    sp = np.zeros(len(a), bool)
    if os.path.exists(cut):
        for l in open(cut, encoding='utf-8', errors='ignore'):
            if l.strip():
                u = json.loads(l); i, j = max(0, (u['start_ms'] - t0) * 16), min(len(a), (u['end_ms'] - t0) * 16); sp[i:j] = True
    r = {}
    for c in (0, 1):
        x = a[:, c]
        r[c] = (round(db(x[sp]), 1) if sp.any() else None, round(db(x[~sp]), 1) if (~sp).any() else None,
                round(100 * np.mean(np.abs(x[sp] if sp.any() else x) >= 32000), 3))
    cor = np.corrcoef(a[:160000 * 3:, 0].astype(float), a[:160000 * 3:, 1].astype(float))[0, 1]
    print(f"{os.path.basename(s)[:28]:28s} {len(a)/16000/60:5.1f}분 말 {sp.mean()*100:4.0f}% | ch0 말 {r[0][0]} · 쉼 {r[0][1]} dBFS · 잘림 {r[0][2]}% | ch1 말 {r[1][0]} · 쉼 {r[1][1]} dBFS · 잘림 {r[1][2]}% | 상관 {cor:.2f}")
