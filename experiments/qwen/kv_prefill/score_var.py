# -*- coding: utf-8 -*-
"""Compare variants (B from full.jsonl, E, C from var_*.jsonl) against A (full.jsonl)."""
import json, statistics as st, sys
from collections import Counter

full = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[1], encoding='utf-8')}
var = {'B': {k: {'B': v['B'], 'B_steps': v['B_steps']} for k, v in full.items()}}
for name, path in zip(sys.argv[2::2], sys.argv[3::2]):
    var[name] = {json.loads(l)['id']: json.loads(l) for l in open(path, encoding='utf-8')}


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
        return 'switch'
    return 'leave'


A = {k: v['A'] for k, v in full.items()}
print(f"A: n {len(A)}, call ms median {st.median(x['total_ms'] for x in A.values()):.0f}, decisions {dict(Counter(dec(x) for x in A.values()))}")
for name, d in var.items():
    ids = [k for k in d if k in A]
    X = {k: d[k]['B'] for k in ids}
    steps = [s['total_ms'] for k in ids for s in d[k]['B_steps']]
    sp = [k for k in ids if dec(A[k]) == 'speak']
    print(f"{name}: n {len(ids)}, call ms median {st.median(x['total_ms'] for x in X.values()):.0f} (A same ids {st.median(A[k]['total_ms'] for k in ids):.0f}), "
          f"prompt tokens median {st.median(x['prompt_n'] for x in X.values()):.0f}, read-ahead/turn median {st.median(steps):.0f} max {max(steps)}")
    print(f"   decisions {dict(Counter(dec(x) for x in X.values()))} | same decision as A {sum(dec(X[k]) == dec(A[k]) for k in ids)}/{len(ids)} "
          f"| same read {sum(parse(X[k]).get('read') == parse(A[k]).get('read') for k in ids)}/{len(ids)} "
          f"| A-speak kept {sum(dec(X[k]) == 'speak' for k in sp)}/{len(sp)} | new speak where A did not {sum(dec(X[k]) == 'speak' and dec(A[k]) != 'speak' for k in ids)}")
