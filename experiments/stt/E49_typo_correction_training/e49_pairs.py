# -*- coding: utf-8 -*-
"""E49 학습 짝 만들기 (12-08, 실험/E49_오타교정_학습 §3). 데이터센터에서 — AI Hub 소리 · 전사는 데이터센터에만.

  python e49_pairs.py split  [--seed 49]                 E39 학습 목록 → 녹음 단위로 train/val/aux 나눠 20발언 덩어리로 뽑기 → data/e49/list.jsonl
  python e49_pairs.py asr --part K --nparts N            서비스와 같은 sherpa-onnx SenseVoice int8(language=ko, use_itn=True)로 받아쓰기 → data/e49/hyp/K.jsonl
  python e49_pairs.py build [--seed 49]                  짝 → 학습 목표(바뀜 자리만 정답 글자로) → data/e49/{train,val}.jsonl · aux_in.jsonl · aux_ref.jsonl · 요약.json
글자는 화면에 찍지 않는다(숫자만). 망가뜨림 150문장(E46 B)과 정답 글이 같은 발언은 학습에서 뺀다 — 글 대신 md5(data/e49/excl_md5.txt)로 맞춘다.
SYS · 입력 꼴 · 답 꼴은 E46(e46_run.SYS · e46_build.user_text) 그대로.
"""
import argparse, collections, glob, hashlib, json, os, random, re, sys, time

ROOT = '/scratch/' + os.environ.get('USER', '')
SRC = f'{ROOT}/e39/data/sv/train.jsonl'
OUT = f'{ROOT}/sw_meeting/data/e49'
SV = f'{ROOT}/e49/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17'
STRIP = re.compile(r'[^가-힣A-Za-z0-9]')
N_SET = {'train': 20000, 'val': 1000, 'aux': 1000}
N_REC = {'aux': 10, 'val': 10}
BLOCK = 20
CTX_P = 0.30

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def norm(t):
    return STRIP.sub('', t or '')


def rec_idx(key):
    m = re.match(r'^(.*)\.(\d+)$', key)
    return (m.group(1), int(m.group(2))) if m else (key, 0)


def split(seed):
    rows = [json.loads(l) for l in open(SRC, encoding='utf-8')]
    excl = set(open(f'{OUT}/excl_md5.txt').read().split()) if os.path.exists(f'{OUT}/excl_md5.txt') else set()
    by = collections.defaultdict(list); n_excl = 0
    for r in rows:
        if hashlib.md5(norm(r['target']).encode()).hexdigest() in excl:
            n_excl += 1; continue
        rec, i = rec_idx(r['key'])
        by[rec].append({'key': r['key'], 'source': r['source'], 'target': r['target'], 'rec': rec, 'idx': i})
    rnd = random.Random(seed)
    recs = sorted(by); rnd.shuffle(recs)
    sets = {'aux': recs[:N_REC['aux']], 'val': recs[N_REC['aux']:N_REC['aux'] + N_REC['val']], 'train': recs[N_REC['aux'] + N_REC['val']:]}
    out = []
    for s, rs in sets.items():
        blocks = []
        for rec in rs:
            u = sorted(by[rec], key=lambda x: x['idx'])
            blocks += [u[i:i + BLOCK] for i in range(0, len(u), BLOCK)]
        rnd.shuffle(blocks); got = []
        for b in blocks:
            if len(got) >= N_SET[s]:
                break
            got += b[:N_SET[s] - len(got)]
        for x in got:
            x['set'] = s
        out += got
    os.makedirs(OUT, exist_ok=True)
    with open(f'{OUT}/list.jsonl', 'w', encoding='utf-8') as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
    print(json.dumps({'전체 발언': len(rows), '망가뜨림 문장과 같아 뺌': n_excl, '녹음': {s: len(r) for s, r in sets.items()},
                      '뽑은 발언': dict(collections.Counter(x['set'] for x in out))}, ensure_ascii=False))


def asr(part, nparts):
    import numpy as np, soundfile as sf, sherpa_onnx
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(model=f'{SV}/model.int8.onnx', tokens=f'{SV}/tokens.txt',
                                                         num_threads=1, language='ko', use_itn=True)
    rows = [json.loads(l) for l in open(f'{OUT}/list.jsonl', encoding='utf-8')][part::nparts]
    os.makedirs(f'{OUT}/hyp', exist_ok=True)
    t0 = time.time(); dur = 0.0
    with open(f'{OUT}/hyp/{part}.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            a, sr = sf.read(r['source'], dtype='float32')
            if a.ndim > 1:
                a = a[:, 0]
            dur += len(a) / sr
            s = rec.create_stream(); s.accept_waveform(sr, a); rec.decode_stream(s)
            f.write(json.dumps({'key': r['key'], 'hyp': s.result.text}, ensure_ascii=False) + '\n')
    print(f'[part {part}] {len(rows)}발언 · 소리 {dur / 3600:.2f}시간 · {time.time() - t0:.0f}초', flush=True)


def align(h, r):
    """정렬 → [(op, i_h, j_r)] (op: M 같음 · S 바뀜 · D 빠짐(정답에만) · I 끼어듦(받아쓰기에만))."""
    n, m = len(h), len(r)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        hi = h[i - 1]; di = d[i]; dp = d[i - 1]
        for j in range(1, m + 1):
            di[j] = min(dp[j - 1] + (hi != r[j - 1]), dp[j] + 1, di[j - 1] + 1)
    ops = []; i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (h[i - 1] != r[j - 1]):
            ops.append(('M' if h[i - 1] == r[j - 1] else 'S', i - 1, j - 1)); i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(('I', i - 1, None)); i -= 1
        else:
            ops.append(('D', None, j - 1)); j -= 1
    return ops[::-1]


def sub_only(hyp, ref):
    """받아쓰기 글에서 바뀜 자리만 정답 글자로 바꾼다(빠짐 · 끼어듦 · 띄어쓰기는 받아쓰기 그대로)."""
    pos = [k for k, c in enumerate(hyp) if STRIP.sub('', c)]
    h = ''.join(hyp[k] for k in pos); r = norm(ref)
    ops = align(h, r)
    out = list(hyp); c = collections.Counter(o for o, _, _ in ops)
    for o, i, j in ops:
        if o == 'S':
            out[pos[i]] = r[j]
    return ''.join(out), c, len(r)


def build(seed):
    sys.path.insert(0, f'{ROOT}/sw_meeting/code')
    from e46_run import SYS  # noqa: E402
    from e46_build import user_text  # noqa: E402
    L = [json.loads(l) for l in open(f'{OUT}/list.jsonl', encoding='utf-8')]
    H = {}
    for p in glob.glob(f'{OUT}/hyp/*.jsonl'):
        for l in open(p, encoding='utf-8'):
            x = json.loads(l); H[x['key']] = x['hyp']
    rnd = random.Random(seed)
    stat = {s: collections.Counter() for s in N_SET}
    prev = collections.defaultdict(list)
    out = {s: [] for s in N_SET}; aux_in, aux_ref = [], []
    for x in sorted(L, key=lambda x: (x['set'], x['rec'], x['idx'])):
        s = x['set']; hyp = (H.get(x['key']) or '').strip(); st = stat[s]
        if x['key'] not in H:
            st['받아쓰기 없음'] += 1; continue
        tgt, c, nr = sub_only(hyp, x['target'])
        err = c['S'] + c['D'] + c['I']
        st['정답 글자'] += nr; st['바뀜'] += c['S']; st['빠짐'] += c['D']; st['끼어듦'] += c['I']
        pv = [p for p in prev[x['rec']] if x['idx'] - p[0] <= 3][-2:]
        prev[x['rec']].append((x['idx'], hyp))
        if s == 'aux':
            iid = f"aux-{len(aux_in):04d}"
            aux_in.append({'id': iid, 'user': user_text(None, [p[1] for p in pv], hyp), 'n_in': len(hyp)})
            aux_ref.append({'id': iid, 'key': x['key'], 'hyp': hyp, 'ref': x['target']})
            st['예'] += 1; continue
        if not hyp or not nr or err / nr > 0.5:
            st['정렬 오류 50% 넘음 · 빈 글로 뺌'] += 1; continue
        if re.search(r'["\\\n]', tgt) or not (1 <= len(tgt) <= 240):
            st['답 꼴에 안 맞아 뺌'] += 1; continue
        ctx = [p[1] for p in pv] if (pv and rnd.random() < CTX_P) else None
        st['앞 발언 붙임'] += bool(ctx); st['바뀜 있는 예'] += tgt != hyp; st['예'] += 1
        out[s].append({'id': x['key'], 'messages': [{'role': 'system', 'content': SYS},
                                                    {'role': 'user', 'content': user_text(None, ctx, hyp)},
                                                    {'role': 'assistant', 'content': '{"교정": "%s"}' % tgt}]})
    summ = {}
    for s in ('train', 'val'):
        rnd.shuffle(out[s])
        p = f'{OUT}/{s}.jsonl'
        with open(p, 'w', encoding='utf-8') as f:
            for r in out[s]:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        summ[s] = {**stat[s], 'md5': hashlib.md5(open(p, 'rb').read()).hexdigest()}
    for name, rows in (('aux_in', aux_in), ('aux_ref', aux_ref)):
        with open(f'{OUT}/{name}.jsonl', 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    summ['aux'] = dict(stat['aux'])
    for s, v in summ.items():
        n = v.get('정답 글자', 0)
        if n:
            v['B0 오류율'] = round((v['바뀜'] + v['빠짐'] + v['끼어듦']) / n, 4)
    json.dump(summ, open(f'{OUT}/요약.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['split', 'asr', 'build'])
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--seed', type=int, default=49)
    a = ap.parse_args()
    {'split': lambda: split(a.seed), 'asr': lambda: asr(a.part, a.nparts), 'build': lambda: build(a.seed)}[a.cmd]()


if __name__ == '__main__':
    main()
