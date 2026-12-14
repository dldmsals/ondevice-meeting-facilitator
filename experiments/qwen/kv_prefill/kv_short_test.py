# -*- coding: utf-8 -*-
"""C + short answer test (지원, 2026-12-01). Teammate files only read (dev_ext_in.jsonl, LoRA v0.2).

C = original v0.2 prompt order, [후보] "N초째" frozen to 20초, turns 1..7 read ahead into the KV cache.
Short answer = the fixed start of the answer '{"read":"' is put into the prompt (assistant prefill) and only ONE token is
generated; its top-10 probabilities give P(read) (same calculation as facilitator read_p). act is decided by code.
If the top label is 'other', one more token is generated after '{"read":"other","agenda":' to get the agenda number.
Uses /completion with the Qwen2.5 chat template written out (checked once against the server's /apply-template).
Separate llama-server 127.0.0.1:8098 (-ngl 99 -c 4096), stopped at the end.
usage: python3 kv_short_test.py --inputs dev_ext_in.jsonl --out short_C.jsonl [--limit N]"""
import argparse, http.client, json, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv_prefill_test import start, gpu_temp, split, READS, PORT  # noqa: E402

mono = time.monotonic
PRE = '{"read":"'


def tpl_open(system):
    return f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n'


def tpl_close():
    return '<|im_end|>\n<|im_start|>assistant\n'


def post(path, body):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=300)
    t0 = mono()
    c.request('POST', path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    r = c.getresponse(); raw = r.read()
    ms = round((mono() - t0) * 1000)
    if r.status != 200:
        return None, ms, f'HTTP {r.status} {raw[:200]!r}'
    return json.loads(raw), ms, None


def complete(prompt, n_predict, n_probs=0):
    body = {'prompt': prompt, 'n_predict': n_predict, 'temperature': 0.0, 'seed': 42, 'cache_prompt': True}
    if n_probs:
        body['n_probs'] = n_probs
    j, ms, err = post('/completion', body)
    if err:
        return {'err': err, 'total_ms': ms}
    tm = j.get('timings') or {}
    tops = []
    cp = j.get('completion_probabilities') or []
    if cp:
        e = cp[0]
        if 'top_logprobs' in e:
            tops = [[x.get('token'), x.get('logprob')] for x in e['top_logprobs']]
        elif 'probs' in e:                      # older format
            import math
            tops = [[x.get('tok_str'), math.log(max(x.get('prob', 0), 1e-30))] for x in e['probs']]
    return {'text': j.get('content'), 'total_ms': ms, 'prompt_n': tm.get('prompt_n'), 'prompt_ms': tm.get('prompt_ms'),
            'pred_n': tm.get('predicted_n'), 'pred_ms': tm.get('predicted_ms'), 'cache_n': j.get('tokens_cached'), 'tops': tops}


def p_read(tops):
    acc = {c: 0.0 for c in READS}
    for t, lp in tops:
        t = (t or '').strip(); hit = [c for c in READS if t and c.startswith(t)]
        for c in hit:
            acc[c] += 2.718281828 ** (lp if lp is not None else -99) / len(hit)
    z = sum(acc.values())
    return {c: round(v / z, 4) for c, v in acc.items()} if z else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', required=True); ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inputs, encoding='utf-8')]
    rows = rows[:a.limit] if a.limit else rows
    done = {json.loads(l)['id'] for l in open(a.out, encoding='utf-8')} if os.path.exists(a.out) else set()
    p, load_s = start(a.out + '.server.log')
    print(f'[server] up {load_s}s, rows {len(rows)}, done {len(done)}', flush=True)
    try:
        # template check: my written-out template must equal the server's own chat template output
        r0 = rows[0]
        j, _, err = post('/apply-template', {'messages': [{'role': 'system', 'content': r0['system']}, {'role': 'user', 'content': r0['user']}]})
        mine = tpl_open(r0['system']) + r0['user'] + tpl_close()
        same = (j or {}).get('prompt') == mine
        print(f'[template] same as server: {same} {err or ""}', flush=True)
        if not same:
            print('[template] server:', repr(((j or {}).get('prompt') or '')[-200:]), flush=True)
            print('[template] mine  :', repr(mine[-200:]), flush=True)
            raise SystemExit('template mismatch')
        last = None
        with open(a.out, 'a', encoding='utf-8') as f:
            for i, r in enumerate(rows, 1):
                if r['id'] in done:
                    continue
                sysm = r['system']; head, cur, cand, turns = split(r['user'])
                cz = re.sub(r'\d+초째', '20초째', cand)
                base = tpl_open(sysm) + head + '\n' + cur + '\n' + cz + '\n[최근 대화]\n'
                conv = r['id'].rsplit(':', 1)[0]
                if conv != last:
                    complete(tpl_open(sysm) + head, 0)
                last = conv
                steps = []
                for k in range(1, len(turns)):
                    s = complete(base + '\n'.join(turns[:k]), 0)
                    steps.append({x: s.get(x) for x in ('total_ms', 'prompt_n', 'prompt_ms', 'err')})
                t = gpu_temp()
                full = base + '\n'.join(turns) + tpl_close() + PRE
                X = complete(full, 1, 10)
                P = p_read(X.get('tops') or [])
                read = max(P, key=P.get) if P else None
                ag = None; total = X.get('total_ms') or 0
                if read == 'other':
                    Y = complete(full + 'other","agenda":', 1, 10)
                    ag = (Y.get('text') or '').strip(); total += Y.get('total_ms') or 0
                    X['agenda_call'] = {x: Y.get(x) for x in ('total_ms', 'prompt_n', 'pred_ms', 'text', 'err')}
                X.pop('tops', None)
                rec = {'id': r['id'], 'C_short': X, 'P': P, 'read': read, 'agenda': ag, 'call_ms': total, 'steps': steps, 'gpu_c': t}
                f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
                print(f"  {i}/{len(rows)} {total}ms ({X.get('prompt_n')}t new, gen {X.get('pred_ms')}) read {read} "
                      f"P_off {P and P.get('offtopic')} ag {ag} | steps {sum(s['total_ms'] or 0 for s in steps)}ms | gpu {t}", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(10)
        except Exception:
            p.kill()
    print('[end]', flush=True)


if __name__ == '__main__':
    main()
