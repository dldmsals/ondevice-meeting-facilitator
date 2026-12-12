# -*- coding: utf-8 -*-
"""Qwen 호출 시점 묶음 (문서/16 v0.1, D-102·D-103·D-104) — 분류기를 매 턴 돌린 결과에서 "후보"가 되는 시점을 뽑고,
그 시점의 Qwen 입력과 정답(read·act)을 만든다.

  python3 training/qwen_lora/build_qwen_points.py dev      사람 dev 16건 — D-103 분류기 예측(2차_예측/W4/pred_dev_ep2)
  python3 training/qwen_lora/build_qwen_points.py train    학습 회의 486건 — 교차 예측(2차_교차예측/F*/pred_dev_ep2)
  옵션: --tau 0.30 --cand-s 30 --turns 8

후보 규칙 (문서/05 §4 "관련도가 낮은 상태 30초"를 턴으로 옮김)
  · 턴 t의 무관 확률 = 1 − p_rel. 무관 확률 > τ_lo(0.30)인 턴이 이어지는 동안을 한 덩어리로 본다.
  · 덩어리의 추정 길이가 cand_s(30초)를 넘는 첫 턴에서 Qwen을 한 번 부른다 — 덩어리 하나에 한 번.
  · 생성 회의엔 시각이 없어 턴 길이를 글자 수로 어림한다: 글자/6.5 + 0.6초 (한국어 대화 초당 약 6~7음절 + 턴 사이 틈).
정답 (문서/16 §3 표): 그 턴의 구간 라벨과 그 직전까지의 현재 안건으로
  안건=현재 → agenda/leave · 안건≠현재 → other+번호/switch · 딴일 → task/leave · 사교 → social/leave · 이탈 → offtopic/return · 진행 → proc/leave
  학습은 LLM 라벨(D-100), dev는 사람 라벨. `?`는 뺀다. `say` 정답은 다음 단계(return만)에서 붙인다.
출력: 데이터/qwen_v01/{dev,train}.jsonl, _요약_{dev,train}.json
"""
import argparse, collections, glob, io, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data_pipeline', 'labeling'))
import collect_segments as cs

PACK = '데이터/라벨링_구간'
LLM_DIR = '데이터/라벨링_LLM/train/sonnet'
PRED_DEV = '실험/E10_창크기_비교/2차_예측/W4/pred_dev_ep2.jsonl'
PRED_TRAIN = '실험/E10_창크기_비교/2차_교차예측'
OUT = '데이터/qwen_v01'
READ = {'딴일': ('task', 'leave'), '사교': ('social', 'leave'), '이탈': ('offtopic', 'return'), '진행': ('proc', 'leave')}


def turn_sec(u):
    text = u.split(':', 1)[1] if ':' in u else u
    return len(text.strip()) / 6.5 + 0.6


def kinds():
    m = {}
    for f in ('데이터/생성회의/본생성/_지표.jsonl', '데이터/생성회의/사교보충/_지표.jsonl'):
        for l in io.open(f, encoding='utf-8'):
            r = json.loads(l); m[r['conv']] = r['kind']
    return m


def agenda_items(path):
    """'1. 제목 (키1, 키2, 키3): 설명' → (번호, 제목, 키워드)"""
    t = io.open(path, encoding='utf-8').read()
    out = []
    for l in t.split('\n## 회의', 1)[0].split('\n'):
        m = re.match(r'^(\d+)\.\s*(.+?)\s*\(([^)]*)\)\s*:', l)
        if m:
            out.append((int(m[1]), m[2].strip(), [k.strip() for k in m[3].split(',')][:3]))
        elif re.match(r'^\d+\. ', l):
            n, rest = l.split('.', 1)
            out.append((int(n), rest.split(':', 1)[0].strip(), []))
    return out


def gold_of(raw, cur):
    if raw is None or raw == '?':
        return None
    if raw.isdigit():
        n = int(raw)
        return {'read': 'agenda', 'act': 'leave'} if n == cur else {'read': 'other', 'agenda': n, 'act': 'switch'}
    r, a = READ[raw]
    return {'read': r, 'act': a}


def render(kind, agenda, cur, p_unrel, dur, since, turns):
    ag = ' / '.join(f'{n} {t}' + (f' ({", ".join(k)})' if k else '') for n, t, k in agenda)
    cur_t = next(t for n, t, k in agenda if n == cur)
    fixed = f'[모임] {kind} 회의\n[안건] {ag}'
    var = (f'[현재 안건] {cur} {cur_t}\n[후보] 이탈 확률 {p_unrel:.2f} · {dur:.0f}초째 · 직전 개입 '
           + ('없음' if since is None else f'후 {since / 60:.0f}분') + '\n[최근 대화]\n' + '\n'.join(turns))
    return fixed, var


def points(conv, path, pred, kind, a):
    info, segs, errs, _ = cs.read(path)
    if errs or not segs:
        return [], None
    raw, pos, ln, agenda_at = cs.per_turn(info, segs)
    agenda = agenda_items(path)
    turns = info['turns']
    secs = [turn_sec(u) for u in turns]
    t_end = [sum(secs[:i + 1]) for i in range(len(secs))]
    out, run_s, fired, last_int = [], 0.0, False, None
    for t in range(1, len(turns) + 1):
        pr = pred.get(f'{conv}:{t}')
        if pr is None:
            return [], f'{conv}:{t} 예측 없음'
        pu = 1 - pr
        if pu > a.tau:
            run_s += secs[t - 1]
            if not fired and run_s >= a.cand_s:
                fired = True
                cur = agenda_at[t - 1]
                g = gold_of(raw[t], cur)
                if g is not None:
                    since = None if last_int is None else t_end[t - 1] - last_int
                    fixed, var = render(kind, agenda, cur, pu, run_s, since, turns[max(0, t - a.turns):t])
                    out.append({'id': f'{conv}:{t}', 'conv': conv, 'turn': t, 'p_unrel': round(pu, 4), 'dur_s': round(run_s, 1),
                                'since_s': None if since is None else round(since), 'cur_agenda': cur,
                                'fixed': fixed, 'var': var, 'gold': g, 'raw': raw[t], 'seg_pos': pos[t]})
                    if g['act'] == 'return':           # 그 시점에 개입했다고 보고 다음 '직전 개입 후'를 센다
                        last_int = t_end[t - 1]
        else:
            run_s, fired = 0.0, False
    # 놓친 이탈: 이탈 구간 중 그 안(또는 끝난 뒤 2턴 안)에 후보가 하나도 없는 것
    cand_turns = {p['turn'] for p in out}
    off = [s for s in segs if s['raw'] == '이탈']
    hit = sum(any(s['start'] <= c <= s['end'] + 2 for c in cand_turns) for s in off)
    return out, (len(off), hit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=['dev', 'train'])
    ap.add_argument('--tau', type=float, default=0.30)
    ap.add_argument('--cand-s', type=float, default=30.0)
    ap.add_argument('--turns', type=int, default=8, help='Qwen에 줄 최근 턴 수')
    ap.add_argument('--name', help='출력 파일 이름 (기본 = dev/train)')
    a = ap.parse_args()
    K = kinds()
    if a.which == 'dev':
        files = glob.glob(PRED_DEV)
        man = json.load(io.open(f'{PACK}/_표본.json', encoding='utf-8'))['meetings']
        convs = [(m['conv'], f'{PACK}/{m["conv"]}.md') for m in man if m['split'] == 'dev']
    else:
        files = glob.glob(f'{PRED_TRAIN}/F*/pred_dev_ep2.jsonl')
        folds = json.load(io.open('데이터/e10b_folds/_folds.json', encoding='utf-8'))['fold']
        convs = [(c, f'{LLM_DIR}/{c}.md') for c in sorted(folds)]
    pred = {}
    for f in files:
        for l in io.open(f, encoding='utf-8'):
            r = json.loads(l); pred[r['id']] = r['p_rel']
    rows, offs, skipped = [], [0, 0], []
    for conv, path in convs:
        if not any(k.startswith(conv + ':') for k in (f'{conv}:1',) if k in pred):
            skipped.append(conv); continue
        pts, st = points(conv, path, pred, K.get(conv, '회의'), a)
        if isinstance(st, str):
            skipped.append(st); continue
        rows += pts
        if st:
            offs[0] += st[0]; offs[1] += st[1]
    os.makedirs(OUT, exist_ok=True)
    for r in rows:
        r['split'] = a.which
    name = a.name or a.which
    with io.open(f'{OUT}/{name}.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    dist = collections.Counter(r['gold']['read'] for r in rows)
    n_m = len({r['conv'] for r in rows}) or 1
    summ = {'which': a.which, 'tau': a.tau, 'cand_s': a.cand_s, 'turns': a.turns, 'points': len(rows),
            'meetings': len(convs) - len(skipped), 'per_meeting': round(len(rows) / max(1, len(convs) - len(skipped)), 2),
            'read': dict(dist), 'false_call': round(1 - dist['offtopic'] / max(1, len(rows)), 3),
            'offtopic_segments': offs[0], 'offtopic_hit': offs[1], 'skipped': skipped}
    json.dump(summ, io.open(f'{OUT}/_요약_{name}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f"[{a.which}] τ_lo {a.tau} · 후보 {a.cand_s:.0f}초 · 회의 {summ['meetings']} · 호출 {len(rows)} (회의당 {summ['per_meeting']})")
    print('  정답 read: ' + ' · '.join(f'{k} {v} ({v / max(1, len(rows)):.0%})' for k, v in dist.most_common()))
    print(f"  이탈이 아닌 호출 {summ['false_call']:.0%} — Qwen이 leave/switch로 걸러야 할 몫")
    print(f"  이탈 구간 {offs[0]}개 중 후보가 걸린 것 {offs[1]} ({offs[1] / max(1, offs[0]):.0%})")
    if skipped:
        print(f'  빠진 회의 {len(skipped)}: {skipped[:5]}')


if __name__ == '__main__':
    main()
