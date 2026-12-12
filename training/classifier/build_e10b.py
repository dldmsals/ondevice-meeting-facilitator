# -*- coding: utf-8 -*-
"""E10 2차 데이터 — 생성 회의 LLM 라벨(학습) + 사람 라벨(dev)로 「현재 안건 × 최근 W턴 → 관련/무관」 쌍을 만든다.

  python3 training/classifier/build_e10b.py

입력
  데이터/라벨링_LLM/train/sonnet/*.md   LLM 구간 라벨(D-100) — 학습
  데이터/라벨링_구간/*.md + _표본.json    사람 구간 라벨 — dev (test는 읽지 않는다)
출력  데이터/e10b/
  <설정>/train.jsonl   {id, agenda, window, label}           학습 (LLM 라벨)
  <설정>/valid.jsonl   같은 형식, 학습 회의의 5% (LLM 라벨) — 서버에서 에폭마다 확인용
  <설정>/dev_in.jsonl  {id, agenda, window}                  사람 dev — **라벨 없이** 서버로 보낸다
  _dev_gold.jsonl      {id, conv, end, label, cat, raw}       사람 정답 — 맥에만 둔다 (채점은 맥에서)
  _정보.json           건수, 뺀 회의

설정  W4 · W6 · W8 · W10 · W12   test 갈래와 겹치는 학습 회의를 뺀 486건
      W8_disjoint              dev 갈래와 겹치는 회의까지 뺀 432건 — 주제 암기 효과를 재려고

라벨  창 마지막 턴의 ce_gold (안건 안·진행 = 1 관련, 다른 안건·사교·이탈 = 0 무관). 안건 = 그 턴 바로 앞까지 효력 있던 안건(cur_agenda)의 줄.
"""
import io, json, os, random, re, sys, collections

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data_pipeline', 'labeling'))
import collect_segments as cs

LLM_DIR = '데이터/라벨링_LLM/train/sonnet'
PACK = '데이터/라벨링_구간'
OUT = '데이터/e10b'
WINS = [4, 6, 8, 10, 12]
SEED = 20261119
VALID_FRAC = 0.05


def area_map():
    m = {}
    for f in ('데이터/생성회의/본생성/_지표.jsonl', '데이터/생성회의/사교보충/_지표.jsonl'):
        for l in io.open(f, encoding='utf-8'):
            r = json.loads(l); m[r['conv']] = r['area']
    return m


def agenda_lines(path):
    t = io.open(path, encoding='utf-8').read()
    return [re.sub(r'^\d+\.\s*', '', l).strip() for l in t.split('\n## 회의', 1)[0].split('\n') if re.match(r'^\d+\. ', l)]


def rows_of(path, win, split):
    info, segs, errs, _ = cs.read(path)
    if errs or not segs:
        return []
    ag = agenda_lines(path)
    out = []
    for w in cs.windows(info, segs, win, split):
        if w['ce_gold'] is None:
            continue
        out.append({'id': f"{w['conv']}:{w['end']}", 'conv': w['conv'], 'end': w['end'],
                    'agenda': ag[w['cur_agenda'] - 1], 'window': '\n'.join(w['utts']),
                    'label': w['ce_gold'], 'cat': w['label'], 'raw': w['raw']})
    return out


def dump(path, rows, keys):
    with io.open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in keys}, ensure_ascii=False) + '\n')


def main():
    area = area_map()
    man = json.load(io.open(f'{PACK}/_표본.json', encoding='utf-8'))['meetings']
    dev = [m['conv'] for m in man if m['split'] == 'dev']
    dev_areas = {area.get(c) for c in dev}
    test_areas = {area.get(m['conv']) for m in man if m['split'] == 'test'}
    train_all = sorted(f[:-3] for f in os.listdir(LLM_DIR) if f.startswith('SDSC') and f.endswith('.md'))
    main_tr = [c for c in train_all if area[c] not in test_areas]
    disj_tr = [c for c in main_tr if area[c] not in dev_areas]
    rnd = random.Random(SEED)
    valid = set(rnd.sample(main_tr, round(len(main_tr) * VALID_FRAC)))
    dev_lab = [c for c in dev if cs.read(f'{PACK}/{c}.md')[1]]

    os.makedirs(OUT, exist_ok=True)
    info = {'seed': SEED, 'train_all': len(train_all), 'main': len(main_tr), 'disjoint': len(disj_tr),
            'valid_meetings': sorted(valid), 'dropped_test_area': sorted(set(train_all) - set(main_tr)),
            'dropped_dev_area': sorted(set(main_tr) - set(disj_tr)), 'dev_meetings': dev_lab,
            'dev_unlabeled': sorted(set(dev) - set(dev_lab)), 'configs': {}}
    gold_done = False
    for name, convs, win in [(f'W{w}', main_tr, w) for w in WINS] + [('W8_disjoint', disj_tr, 8)]:
        d = f'{OUT}/{name}'
        os.makedirs(d, exist_ok=True)
        tr = [r for c in convs if c not in valid for r in rows_of(f'{LLM_DIR}/{c}.md', win, 'train')]
        va = [r for c in convs if c in valid for r in rows_of(f'{LLM_DIR}/{c}.md', win, 'train')]
        dv = [r for c in dev_lab for r in rows_of(f'{PACK}/{c}.md', win, 'dev')]
        dump(f'{d}/train.jsonl', tr, ['id', 'agenda', 'window', 'label'])
        dump(f'{d}/valid.jsonl', va, ['id', 'agenda', 'window', 'label'])
        dump(f'{d}/dev_in.jsonl', dv, ['id', 'agenda', 'window'])
        if not gold_done:          # 정답은 창 크기와 상관없이 끝 턴으로 정해진다
            dump(f'{OUT}/_dev_gold.jsonl', dv, ['id', 'conv', 'end', 'label', 'cat', 'raw'])
            gold_done = True
        g = lambda rows: (len(rows), sum(r['label'] == 0 for r in rows))
        info['configs'][name] = {'train': g(tr), 'valid': g(va), 'dev': len(dv),
                                 'window_chars_median': sorted(len(r['window']) for r in tr)[len(tr) // 2]}
        print(f'{name:12s} 학습 {g(tr)[0]:6,} (무관 {g(tr)[1] / g(tr)[0]:.1%}) · 확인 {g(va)[0]:5,} · dev {len(dv):5,} · 창 글자 중위 {info["configs"][name]["window_chars_median"]}')
    json.dump(info, io.open(f'{OUT}/_정보.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    gold = [json.loads(l) for l in io.open(f'{OUT}/_dev_gold.jsonl', encoding='utf-8')]
    print(f'\n학습 회의 {len(train_all)} → test 갈래 겹침 {len(info["dropped_test_area"])}건 뺌 → {len(main_tr)} (그중 확인용 {len(valid)})'
          f' · disjoint {len(disj_tr)}')
    print(f'dev 회의 {len(dev_lab)}건 (라벨 없음 {", ".join(c[-4:] for c in info["dev_unlabeled"])}) · dev 창 {len(gold)} · 무관 {sum(r["label"] == 0 for r in gold) / len(gold):.1%}')
    print(f'dev 5갈래 {dict(collections.Counter(r["cat"] for r in gold))}')


if __name__ == '__main__':
    main()
