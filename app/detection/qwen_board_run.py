# -*- coding: utf-8 -*-
"""보드에서 Qwen v0.1 입력(정답 없음)을 돌려 출력·시간만 기록한다. 채점은 맥에서 (`score_qwen.py`).

  python3 qwen_board_run.py --model ~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf --inputs dev_in.jsonl --out pred_15b.jsonl
  11-24 지연 실험: --no-say (act까지만 생성, say는 say_template.py 틀) · --warm (회의가 바뀔 때 고정 앞부분을 먼저 읽혀 둠)
  기록: ttft_ms(첫 토큰) · act_ms(act 값까지 나온 시각 = 말할지 아는 때) · total_ms · warm_ms(미리 읽기, 개입 지연 밖)

Q 형식 실험(`qwen_format_exp2.py`)과 같은 방식:
  · 기존 llama-server(8080)와 모델 파일은 건드리지 않는다. 같은 llama.cpp 바이너리로 **따로** 서버를 띄운다(포트 8097, -ngl 99 -c 4096).
  · /v1/chat/completions, temperature 0, seed 42, stream, cache_prompt, GBNF 문법으로 출력 형식 강제.
  · 보드 잠금(/tmp/stt_board.lock)은 감싸는 셸(run_qwen_v01.sh)이 잡는다.
표준 라이브러리만 쓴다.
"""
import argparse, http.client, json, os, re, subprocess, time

HOME = os.path.expanduser('~')
LLAMA = f'{HOME}/dev/llm/llama.cpp/build/bin/llama-server'
PORT = 8097
mono = time.monotonic

# 문서/16 §3 — 세 모양 중 하나. say는 큰따옴표·역슬래시·줄바꿈 없는 글자 (길이는 max_tokens와 맥 검사로)
GRAMMAR = r'''root ::= leave | other | speak
leave ::= "{\"read\":\"" lr "\",\"act\":\"leave\"}"
lr ::= "agenda" | "task" | "social" | "offtopic" | "proc"
other ::= "{\"read\":\"other\",\"agenda\":" [1-9] ",\"act\":\"" ("switch" | "leave") "\"}"
speak ::= "{\"read\":\"" sr "\",\"act\":\"" sa "\",\"say\":\"" say "\"}"
sr ::= "offtopic" | "task"
sa ::= "return" | "new_agenda"
say ::= [^"\\\n]+
'''
# --no-say (11-24 지연 실험): act까지만 낸다. greedy라 read·act는 GRAMMAR와 같은 토큰이 나온다. say는 실행 코드가 틀로 채운다(say_template.py).
GRAMMAR_NOSAY = GRAMMAR.replace('"\\",\\"say\\":\\"" say "\\"}"', '"\\"}"').replace('say ::= [^"\\\\\\n]+\n', '')


def start(model, log):
    t0 = mono()
    p = subprocess.Popen([LLAMA, '-m', model, '--port', str(PORT), '--host', '127.0.0.1', '-ngl', '99', '-c', '4096'],
                         stdout=open(log, 'a'), stderr=subprocess.STDOUT)
    while True:
        try:
            c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=1); c.request('GET', '/health')
            if c.getresponse().status == 200:
                return p, round(mono() - t0, 1)
        except OSError:
            pass
        if p.poll() is not None:
            raise RuntimeError('llama-server가 올라오다 멈췄다 — 로그: ' + log)
        time.sleep(0.1)


ACT = re.compile(r'"act":"(leave|return|switch|new_agenda)"')


def chat(system, user, max_tokens, grammar=GRAMMAR, probs=0):
    body = {'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
            'max_tokens': max_tokens, 'temperature': 0.0, 'seed': 42, 'stream': True, 'cache_prompt': True}
    if grammar:
        body['grammar'] = grammar
    if probs:                          # 11-25 확신 기준(D-112): 토큰마다 상위 후보 확률 (문법 적용 전 원래 확률)
        body['logprobs'] = True; body['top_logprobs'] = probs
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=300)
    t0 = mono(); ttft = None; text = ''; tm = None; err = None
    global ACT_MS, TOKS
    ACT_MS = None                      # act 값이 다 나온 시각 — 그때부터 말할지 말지 안다
    TOKS = []                          # [(토큰, [(후보, logprob), ...]), ...] 앞 10토큰
    try:
        c.request('POST', '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        r = c.getresponse()
        if r.status != 200:
            err = f'HTTP {r.status}: {r.read()[:300].decode(errors="replace")}'
        else:
            for raw in r:
                line = raw.decode(errors='replace').strip()
                if not line.startswith('data:'):
                    continue
                d = line[5:].strip()
                if d == '[DONE]':
                    break
                j = json.loads(d)
                tm = j.get('timings') or tm
                for ch in j.get('choices', []):
                    for e in ((ch.get('logprobs') or {}).get('content') or []):
                        if len(TOKS) < 10:
                            TOKS.append([e.get('token'), [[x.get('token'), round(x.get('logprob', -99), 4)] for x in e.get('top_logprobs', [])]])
                    cc = (ch.get('delta') or {}).get('content')
                    if cc:
                        ttft = ttft if ttft is not None else mono() - t0
                        text += cc
                        if ACT_MS is None and ACT.search(text):
                            ACT_MS = round((mono() - t0) * 1000)
    except Exception as e:
        err = repr(e)[:300]
    return text, round((ttft or 0) * 1000), round((mono() - t0) * 1000), tm, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-tokens', type=int, default=96)
    ap.add_argument('--no-say', action='store_true', help='act까지만 생성 (say는 틀로) — 11-24 지연 실험')
    ap.add_argument('--warm', action='store_true', help='회의가 바뀔 때 시스템 프롬프트+[모임][안건]을 먼저 읽혀 둔다(시간은 따로 기록)')
    ap.add_argument('--probs', type=int, default=0, help='토큰마다 상위 N개 확률 기록 (확신 기준, 11-25)')
    a = ap.parse_args()
    grammar = GRAMMAR_NOSAY if a.no_say else GRAMMAR
    rows = [json.loads(l) for l in open(a.inputs, encoding='utf-8')]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['id'] for l in open(a.out, encoding='utf-8')}
    p, load_s = start(a.model, a.out + '.server.log')
    print(f'[서버] {os.path.basename(a.model)} 올림 {load_s}초 · 입력 {len(rows)} (이미 한 것 {len(done)}) · no_say {a.no_say} · warm {a.warm}', flush=True)
    last_conv = None
    try:
        with open(a.out, 'a', encoding='utf-8') as f:
            for i, r in enumerate(rows, 1):
                if r['id'] in done:
                    continue
                conv = r['id'].rsplit(':', 1)[0]
                warm_ms = None
                if a.warm and conv != last_conv:      # 실제로는 회의 시작(안건 입력) 때 한 번 — 개입 지연에 들어가지 않는다
                    fixed = r['user'].split('\n[현재 안건]', 1)[0]
                    _, _, warm_ms, _, werr = chat(r['system'], fixed, 1, None)
                    print(f'  [미리 읽기] {conv} {warm_ms} ms {werr or ""}', flush=True)
                last_conv = conv
                text, ttft, total, tm, err = chat(r['system'], r['user'], a.max_tokens, grammar, a.probs)
                rec = {'id': r['id'], 'model': os.path.basename(a.model), 'raw': text, 'err': err, 'ttft_ms': ttft, 'total_ms': total,
                       'act_ms': ACT_MS, 'warm_ms': warm_ms, 'no_say': a.no_say, 'toks': TOKS if a.probs else None,
                       'prompt_n': (tm or {}).get('prompt_n'), 'predicted_n': (tm or {}).get('predicted_n'),
                       'cache_n': (tm or {}).get('cache_n')}
                f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
                print(f'  {i}/{len(rows)} {total} ms  {text[:70]}', flush=True)
    finally:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
    print('[끝]', flush=True)


if __name__ == '__main__':
    main()
