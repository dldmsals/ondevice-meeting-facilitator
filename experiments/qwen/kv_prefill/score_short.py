# -*- coding: utf-8 -*-
"""C + short answer vs A (full.jsonl) and C (var_C.jsonl): time, read agreement, decisions under two rules."""
import json, statistics as st, sys
from collections import Counter

A = {json.loads(l)['id']: json.loads(l)['A'] for l in open(sys.argv[1], encoding='utf-8')}
C = {json.loads(l)['id']: json.loads(l)['B'] for l in open(sys.argv[2], encoding='utf-8')}
S = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[3], encoding='utf-8')}
ids = [k for k in S if k in A]


def rd(x):
    try:
        return json.loads(x['text'])
    except Exception:
        return {}


def old_rule(read, p_off):          # current pipeline: offtopic (act return) and P >= 0.9
    return read == 'offtopic' and p_off >= 0.9


def user_rule(read):                # user's test rule: Qwen says offtopic or social over the 8-turn window -> intervene
    return read in ('offtopic', 'social')


def q(v):
    v = sorted(v); return f"median {st.median(v):.0f}, p90 {v[int(0.9 * (len(v) - 1))]:.0f}, max {v[-1]:.0f}"


print(f"n {len(ids)}")
print(f"call ms  A: {q([A[k]['total_ms'] for k in ids])} | C: {q([C[k]['total_ms'] for k in ids])} | C+short: {q([S[k]['call_ms'] for k in ids])}")
print(f"C+short new tokens {q([S[k]['C_short']['prompt_n'] for k in ids])}, gen ms {q([S[k]['C_short']['pred_ms'] for k in ids])}, "
      f"read-ahead per turn {q([s['total_ms'] for k in ids for s in S[k]['steps']])}")
oth = [k for k in ids if S[k]['read'] == 'other']
print(f"'other' needing agenda call: {len(oth)}, agenda same as A {sum(str(rd(A[k]).get('agenda')) == S[k]['agenda'] for k in oth if rd(A[k]).get('read') == 'other')}/"
      f"{sum(rd(A[k]).get('read') == 'other' for k in oth)}")
same_read = sum(rd(A[k]).get('read') == S[k]['read'] for k in ids)
dp = [abs((A[k].get('P') or {}).get('offtopic', 0) - (S[k]['P'] or {}).get('offtopic', 0)) for k in ids]
print(f"read same as A: {same_read}/{len(ids)} | |P_off diff| median {st.median(dp):.4f} max {max(dp):.4f}")
for name, fa, fs in [('old rule (offtopic & P>=0.9)', lambda k: old_rule(rd(A[k]).get('read'), (A[k].get('P') or {}).get('offtopic', 0)),
                      lambda k: old_rule(S[k]['read'], (S[k]['P'] or {}).get('offtopic', 0))),
                     ('user rule (offtopic or social)', lambda k: user_rule(rd(A[k]).get('read')), lambda k: user_rule(S[k]['read']))]:
    a = {k: fa(k) for k in ids}; s = {k: fs(k) for k in ids}
    print(f"{name}: intervene A {sum(a.values())}, C+short {sum(s.values())}, same {sum(a[k] == s[k] for k in ids)}/{len(ids)}")
print("read counts A:", dict(Counter(rd(A[k]).get('read') for k in ids)), " C+short:", dict(Counter(S[k]['read'] for k in ids)))
for k in ids:
    if rd(A[k]).get('read') != S[k]['read']:
        print("  diff", k, "A", rd(A[k]), (A[k].get('P') or {}), "| short", S[k]['read'], S[k]['P'])
