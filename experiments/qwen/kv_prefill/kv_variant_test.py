# -*- coding: utf-8 -*-
"""KV prefill-ahead test (지원, 2026-12-01). Teammate files are only read (dev_ext_in.jsonl, LoRA v0.2 gguf); nothing of theirs is changed.

Question: if the recent turns are read into Qwen's KV cache as they arrive (before the call), how much faster is the call,
and does the needed prompt reorder change Qwen v0.2's decisions?

Per decision point (dev_ext 130, same inputs as teammate v02c), interleaved on one server:
  A  original order  : [모임][안건] + [현재 안건] + [후보] + [최근 대화] 8 turns  (fixed part warmed at meeting change, like v02c --warm)
  B  reordered       : [모임][안건] + [최근 대화] 8 turns + [현재 안건] + [후보]
     turns 1..7 are read ahead one by one (each step timed = cost while the meeting goes on), then the call is timed.
Separate llama-server on 127.0.0.1:8098 (-ngl 99 -c 4096, same binary); stopped at the end. Existing 8080 untouched.
usage: python3 kv_prefill_test.py --inputs dev_ext_in.jsonl --out out.jsonl [--limit N]"""
import argparse, glob, http.client, json, os, re, subprocess, time

HOME = os.path.expanduser('~')
LLAMA = f'{HOME}/dev/llm/llama.cpp/build/bin/llama-server'
MODEL = f'{HOME}/qwen/lora/qwen2.5-1.5b-eunmin-lora-v02-q4_0.gguf'
PORT = 8098
mono = time.monotonic
GRAMMAR = r'''root ::= leave | other | speak
leave ::= "{\"read\":\"" lr "\",\"act\":\"leave\"}"
lr ::= "agenda" | "task" | "social" | "offtopic" | "proc"
other ::= "{\"read\":\"other\",\"agenda\":" [1-9] ",\"act\":\"" ("switch" | "leave") "\"}"
speak ::= "{\"read\":\"" sr "\",\"act\":\"" sa "\"}"
sr ::= "offtopic" | "task"
sa ::= "return" | "new_agenda"
'''
READS = ['agenda', 'other', 'task', 'social', 'offtopic', 'proc']


def gpu_temp():
    for z in glob.glob('/sys/class/thermal/thermal_zone*'):
        try:
            if open(z + '/type').read().strip() == 'gpuss0-thermal':
                return int(open(z + '/temp').read()) / 1000
        except OSError:
            pass
    return None


def start(log):
    p = subprocess.Popen([LLAMA, '-m', MODEL, '--port', str(PORT), '--host', '127.0.0.1', '-ngl', '99', '-c', '4096'],
                         stdout=open(log, 'a'), stderr=subprocess.STDOUT)
    t0 = mono()
    while True:
        try:
            c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=1); c.request('GET', '/health')
            if c.getresponse().status == 200:
                return p, round(mono() - t0, 1)
        except OSError:
            pass
        if p.poll() is not None:
            raise RuntimeError('llama-server stopped while loading: ' + log)
        time.sleep(0.2)


def chat(system, user, max_tokens, grammar=None, probs=0):
    body = {'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
            'max_tokens': max_tokens, 'temperature': 0.0, 'seed': 42, 'cache_prompt': True}
    if grammar:
        body['grammar'] = grammar
    if probs:
        body['logprobs'] = True; body['top_logprobs'] = probs
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=300)
    t0 = mono()
    c.request('POST', '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    r = c.getresponse(); raw = r.read()
    ms = round((mono() - t0) * 1000)
    if r.status != 200:
        return {'err': f'HTTP {r.status} {raw[:200]!r}', 'total_ms': ms}
    j = json.loads(raw); ch = j['choices'][0]; tm = j.get('timings') or {}
    toks = [[e.get('token'), [[x.get('token'), x.get('logprob')] for x in e.get('top_logprobs', [])]]
            for e in ((ch.get('logprobs') or {}).get('content') or [])][:10]
    return {'text': ch['message']['content'], 'total_ms': ms, 'prompt_n': tm.get('prompt_n'), 'prompt_ms': tm.get('prompt_ms'),
            'pred_n': tm.get('predicted_n'), 'pred_ms': tm.get('predicted_ms'), 'cache_n': tm.get('cache_n'), 'toks': toks}


def read_p(toks):
    text = ''
    for tok, tops in toks or []:
        if text.endswith('"read":"'):
            acc = {c: 0.0 for c in READS}
            for t, lp in tops:
                t = (t or '').strip(); hit = [c for c in READS if t and c.startswith(t)]
                for c in hit:
                    acc[c] += 2.718281828 ** (lp if lp is not None else -99) / len(hit)
            z = sum(acc.values())
            return {c: round(v / z, 4) for c, v in acc.items()} if z else None
        text += tok or ''
    return None


def split(user):
    head, rest = user.split('\n[현재 안건]', 1)
    cur, rest = rest.split('\n[후보]', 1)
    cand, conv = rest.split('\n[최근 대화]\n', 1)
    return head, '[현재 안건]' + cur, '[후보]' + cand, conv.split('\n')


def build(v, head, cur, cand, turns, j=None):
    t = turns if j is None else turns[:j]
    conv = '\n[최근 대화]\n' + '\n'.join(t)
    if v == 'E':                       # 현재 안건 stays in front, only [후보] moves after the turns
        return head + '\n' + cur + conv + ('' if j is not None else '\n' + cand)
    if v == 'C':                       # original order, [후보] frozen when read-ahead starts (seconds set to 20)
        cz = re.sub(r'\d+초째', '20초째', cand)
        return head + '\n' + cur + '\n' + cz + conv
    raise ValueError(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--variant', required=True, choices=['E', 'C']); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inputs, encoding='utf-8')]
    rows = rows[:a.limit] if a.limit else rows
    done = {json.loads(l)['id'] for l in open(a.out, encoding='utf-8')} if os.path.exists(a.out) else set()
    p, load_s = start(a.out + '.server.log')
    print(f'[server] up {load_s}s, variant {a.variant}, rows {len(rows)}, done {len(done)}', flush=True)
    last = None
    try:
        with open(a.out, 'a', encoding='utf-8') as f:
            for i, r in enumerate(rows, 1):
                if r['id'] in done:
                    continue
                sysm = r['system']; head, cur, cand, turns = split(r['user'])
                conv = r['id'].rsplit(':', 1)[0]
                if conv != last:
                    chat(sysm, head, 1)
                last = conv
                steps = []
                for j in range(1, len(turns)):
                    s = chat(sysm, build(a.variant, head, cur, cand, turns, j), 1)
                    steps.append({k: s.get(k) for k in ('total_ms', 'prompt_n', 'prompt_ms', 'cache_n', 'err')})
                t = gpu_temp()
                X = chat(sysm, build(a.variant, head, cur, cand, turns), 32, GRAMMAR, 10)
                X['P'] = read_p(X.get('toks')); X.pop('toks', None)
                f.write(json.dumps({'id': r['id'], 'variant': a.variant, 'B': X, 'B_steps': steps, 'gpu_c': t}, ensure_ascii=False) + '\n'); f.flush()
                print(f"  {i}/{len(rows)} {a.variant} {X.get('total_ms')}ms({X.get('prompt_n')}t) {X.get('text')} | steps {sum(s['total_ms'] or 0 for s in steps)}ms | gpu {t}", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
    print('[end]', flush=True)


if __name__ == '__main__':
    main()
