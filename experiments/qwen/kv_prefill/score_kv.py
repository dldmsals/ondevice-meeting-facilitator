# -*- coding: utf-8 -*-
"""Score KV prefill-ahead test: latency A vs B, decision agreement, sanity vs teammate v02c."""
import json, statistics as st, sys

rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
ref = {}
if len(sys.argv) > 2:
    ref = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[2], encoding='utf-8')}


def parse(x):
    try:
        return json.loads(x.get('text') or '')
    except ValueError:
        return {}


def dec(x):
    o = parse(x); p = (x.get('P') or {}).get('offtopic', 0)
    if o.get('act') == 'return':
        return 'speak' if p >= 0.9 else 'hold'
    if o.get('act') == 'switch':
        return f"switch{o.get('agenda')}"
    return 'leave'


def q(v):
    v = sorted(v); n = len(v)
    return f"median {st.median(v):.0f}, p90 {v[int(0.9 * (n - 1))]:.0f}, max {v[-1]:.0f}"


ok = [r for r in rows if not r['A'].get('err') and not r['B'].get('err')]
print(f"rows {len(rows)}, both ok {len(ok)}")
for k in 'AB':
    print(f"{k} total ms: {q([r[k]['total_ms'] for r in ok])} | prompt tokens {q([r[k]['prompt_n'] for r in ok])} "
          f"| prompt ms {q([r[k]['prompt_ms'] for r in ok])} | gen ms {q([r[k]['pred_ms'] for r in ok])} (tokens {q([r[k]['pred_n'] for r in ok])})")
steps = [s for r in ok for s in r['B_steps']]
print(f"B read-ahead per turn: {q([s['total_ms'] for s in steps])} ms, new tokens {q([s['prompt_n'] for s in steps])}")
print(f"saved per call (A-B): {q([r['A']['total_ms'] - r['B']['total_ms'] for r in ok])} ms")
print(f"GPU C at A / B: {q([r['gpu_c'][0] for r in ok if r['gpu_c'][0]])} / {q([r['gpu_c'][1] for r in ok if r['gpu_c'][1]])}")
same_read = sum(parse(r['A']).get('read') == parse(r['B']).get('read') for r in ok)
same_raw = sum(r['A'].get('text') == r['B'].get('text') for r in ok)
same_dec = sum(dec(r['A']) == dec(r['B']) for r in ok)
print(f"agreement A vs B: raw {same_raw}/{len(ok)}, read {same_read}/{len(ok)}, decision {same_dec}/{len(ok)}")
dp = [abs((r['A'].get('P') or {}).get('offtopic', 0) - (r['B'].get('P') or {}).get('offtopic', 0)) for r in ok]
print(f"|P_off A - P_off B|: median {st.median(dp):.3f}, max {max(dp):.3f}, >0.1: {sum(d > 0.1 for d in dp)}")
from collections import Counter
print("decisions A:", dict(Counter(dec(r['A']) for r in ok)), " B:", dict(Counter(dec(r['B']) for r in ok)))
for r in ok:
    if dec(r['A']) != dec(r['B']) or parse(r['A']).get('read') != parse(r['B']).get('read'):
        print(f"  diff {r['id']}: A {r['A'].get('text')} P{(r['A'].get('P') or {}).get('offtopic')} -> {dec(r['A'])} | "
              f"B {r['B'].get('text')} P{(r['B'].get('P') or {}).get('offtopic')} -> {dec(r['B'])}")
if ref:
    m = [r for r in ok if r['id'] in ref]
    print(f"sanity A vs teammate v02c raw: {sum(r['A'].get('text') == ref[r['id']]['raw'] for r in m)}/{len(m)}")
