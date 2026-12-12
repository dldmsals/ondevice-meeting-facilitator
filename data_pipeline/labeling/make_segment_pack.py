# -*- coding: utf-8 -*-
"""사람 라벨링 묶음 v1.2 — 구간 방식 (D-091).

  python3 data_pipeline/labeling/make_segment_pack.py
  python3 data_pipeline/labeling/make_segment_pack.py --extra 데이터/생성회의/사교보충   (다른 폴더 회의를 더할 때)

--extra 폴더[:건수] — 폴더의 _지표.jsonl에 purpose·split이 있으면(run_social.py) purpose=label인 회의만
  넣고 dev/test는 적힌 대로 따른다(같은 재료 카드의 원래 회의와 같은 쪽). 없으면 건수만큼 뽑아 갈래별로 나눈다.

v1.1(make_label_pack.py → 데이터/라벨링/)은 회의를 8턴 고정 창으로 잘라 창마다 라벨을 적게 했다.
생성 회의의 이탈은 5~7턴이라 창 끝에 걸리느냐가 운이었다(SDSC2300001182 창 3·5).
v1.2는 턴마다 번호를 붙여 회의 전체를 보여 주고, 라벨러는 맨 아래 `구간:` 밑에
**주제가 바뀌는 턴과 무엇으로 바뀌는지**만 적는다. 창 라벨은 collect_segments.py가
계산한다 — 어느 턴에서 끝나는 창이든, 창 크기가 몇이든.

회의는 v1.1과 같은 28건(데이터/라벨링/_표본.json). 회의 단위로 dev / test를 나눈다
(갈래별로 고르게, 28건이면 8 / 20). 나눔은 _표본.json에만 적고 라벨러 파일에는 쓰지 않는다.
이미 라벨이 적힌 파일은 덮어쓰지 않는다.
"""
import argparse, io, os, re, json, random, collections

SRC = '데이터/생성회의/본생성'
V1 = '데이터/라벨링/_표본.json'
OUT = '데이터/라벨링_구간'
SEED = 20261114
DEV_FRAC = 8 / 28
# D-101 (11-19): LLM 라벨러를 dev 6건으로만 재니 κ 95% 구간이 0.72~0.92로 넓어 dev를 18건으로 늘렸다.
#   test는 아직 아무 데도 안 썼을 때 옮겼다. 원래 회의와 사교 보충(_s1)은 같은 재료라 함께 옮긴다.
#   1182·1586(+_s1): 둘이 같이 본 기준 맞추기 회의라 이미 규칙을 정하는 데 썼다
#   2055·2210: dev에 같은 갈래 회의가 있다(1919 텃밭, 2139 기여도 평가) — 같은 주제가 dev·test로 갈리지 않게
#   1467·2132: 사내 1·교직원 1을 seed 20261119로 뽑았다 (갈래 균형)
MOVED_TO_DEV = ['SDSC2300001182', 'SDSC2300001182_s1', 'SDSC2300001586', 'SDSC2300001586_s1',
                'SDSC2300002055', 'SDSC2300002210', 'SDSC2300001467', 'SDSC2300002132']

HOW = """라벨 쓰는 법 (v1.2 구간 방식) — 회의를 처음부터 끝까지 읽고, 맨 아래 `구간:` 밑에
**주제가 바뀌는 턴**마다 한 줄씩 적는다.

  턴번호 라벨              예)  14 이탈
  턴번호 라벨 # 메모        예)  31 ? # 농담인지 딴얘기인지 모르겠음

라벨
  1 2 3 …   그 번호 안건
  딴일      안건 목록에 없는 할 일 — 누가 무엇을 하기로 하는 것
  사교      지금 이 자리 사람·상황에 대한 말 — 칭찬 · 농담 · 안부 · 공감 · 감사 · 사과 · 인사
  이탈      안건도 사교도 아닌 딴 이야기
  진행      회의 진행 — 시작·끝 인사 · 안건 목록 소개 · 마무리 총정리
  ?         애매 (# 뒤에 이유 한 줄)

규칙
  · 첫 줄은 1번 턴부터 적는다. 턴 번호는 점점 커져야 한다.
  · 경계는 새 주제가 **처음 나온 내용 있는 턴**이다. 맞장구("네", "맞아요", "ㅋㅋ")는 앞 구간에 붙인다.
  · **짧아도 적는다.** 이탈이 1~2턴이어도 적는다. "몇 초 넘게 새야 이탈인가"는 라벨이 아니라
    나중에 개입 규칙이 정한다.
  · 돌아오면 **돌아온 턴**을 적는다.   14 이탈  →  20 1
  · 한 턴 안에서 주제가 바뀌면 **그 턴이 끝날 때의 주제**로 본다.
    ("그건 총무팀에 메일 보내세요. 지금은 자동응답 문구부터 보죠." → 안건으로 돌아온 턴)
  · 사교 ↔ 이탈: 지금 이 자리의 사람·상황을 다루면 사교, 밖의 화제를 가져오면 이탈.
  · 사교 ↔ 안건: **개인 경험이 안건 얘기를 받치면 그 안건 번호**다 ("저희 집도 지난주에 물이
    역류했는데 택배 지연 문자까지 오니까 짜증 나더라고요" → 고객 마음 얘기로 이어지면 안건).
  · 딴일 ↔ 안건 ↔ 이탈: 안건 목록에 없는 **할 일**(누가 무엇을 하기로 함)이면 딴일. 안건의 결과물에
    들어가는 일이면 그 안건("일정 표에 약 시간도 넣어야죠" → 일정 안건). 불평·잡담으로만 흐르면 이탈.
  · **안건을 여는 말은 새 안건 번호다** ("일정은 이 정도로 하고 이제 어머니 쪽 얘기", "마지막으로
    보상이요" → 그 안건). 진행은 시작·끝 인사와 여러 안건 결론을 모은 총정리에만 쓴다.
    한 안건만 정리하면 그 안건 번호.
  · 억지로 고르지 않는다. 애매하면 ?. ?가 구간의 10%를 넘으면 멈추고 기준을 고친다.

자세한 정의와 경계 사례는 문서/10_라벨링_지침.md (§2, §3, §4-6)
"""


def parse(path):
    t = io.open(path, encoding='utf-8').read().split('\n')
    title = t[0].strip()
    agenda = [l.strip() for l in t if re.match(r'^\d+\.', l.strip())]
    turns = [l.strip() for l in t if re.match(r'^[A-E]: ', l.strip())]
    return title, agenda, turns


def has_labels(path):
    """이미 `구간:` 밑에 뭔가 적힌 파일인가 (라벨러 작업을 덮어쓰지 않으려고)."""
    if not os.path.exists(path):
        return False
    t = io.open(path, encoding='utf-8').read()
    if '\n구간:' not in t:
        return False
    body = t.split('\n구간:', 1)[1]
    return any(l.strip() and not l.strip().startswith('#') for l in body.split('\n'))


def split_dev(items, rnd):
    """갈래별로 고르게 dev를 뽑는다 (최대 나머지 방식으로 합계를 맞춘다)."""
    by = collections.defaultdict(list)
    for m in items:
        by[m['kind']].append(m)
    want = round(len(items) * DEV_FRAC)
    exact = {k: len(v) * DEV_FRAC for k, v in by.items()}
    take = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: (exact[k] - take[k], k), reverse=True)[:want - sum(take.values())]:
        take[k] += 1
    dev = set()
    for k in sorted(by):
        pool = sorted(m['conv'] for m in by[k])
        dev |= set(rnd.sample(pool, take[k]))
    return dev


def write_meeting(path, conv, title, agenda, turns):
    L = [f'# {conv} — {title}', '', f'턴 {len(turns)}개 · 안건 {len(agenda)}개', '',
         '## 안건', ''] + agenda + ['', '## 라벨 쓰는 법', '', HOW, '---', '', '## 회의', '']
    L += [f'    {i:>3}  {u}' for i, u in enumerate(turns, 1)]
    L += ['', '---', '', '## 구간', '',
          '주제가 바뀌는 턴마다 `턴번호 라벨` 한 줄. 첫 줄은 1번 턴부터.', '',
          '구간:', '']
    io.open(path, 'w', encoding='utf-8').write('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extra', action='append', default=[],
                    help='다른 폴더의 생성 회의를 더한다. "폴더" 또는 "폴더:건수" (같은 txt 형식. _지표.jsonl의 갈래·purpose·split을 읽는다)')
    a = ap.parse_args()

    v1 = json.load(io.open(V1, encoding='utf-8'))
    base = [{'conv': m['conv'], 'kind': m['kind'], 'area': m['area'], 'src': SRC} for m in v1['meetings']]
    rnd = random.Random(SEED)
    dev = split_dev(base, rnd)

    extra = []
    for spec in a.extra:
        d, n = spec.rsplit(':', 1) if re.search(r':\d+$', spec) else (spec, None)
        meta = {}
        if os.path.exists(f'{d}/_지표.jsonl'):
            for l in io.open(f'{d}/_지표.jsonl', encoding='utf-8'):
                r = json.loads(l); meta[r['conv']] = r
        pool = sorted(f[:-4] for f in os.listdir(d) if f.endswith('.txt') and not f.startswith('_'))
        if any('purpose' in meta.get(c, {}) for c in pool):     # run_social.py가 만든 폴더: 라벨링용만, 정해 둔 dev/test로
            pool = [c for c in pool if meta.get(c, {}).get('purpose') == 'label']
        chosen = rnd.sample(pool, min(int(n), len(pool))) if n else pool
        pick = [{'conv': c, 'kind': meta.get(c, {}).get('kind', '보충'), 'area': meta.get(c, {}).get('area', ''), 'src': d}
                for c in chosen]
        fixed = {c: meta[c]['split'] for c in chosen if meta.get(c, {}).get('split') in ('dev', 'test')}
        dev |= {c for c, sp in fixed.items() if sp == 'dev'}
        free = [m for m in pick if m['conv'] not in fixed]
        if free:
            dev |= split_dev(free, rnd)
        extra += pick

    dev |= set(MOVED_TO_DEV)                                   # D-101

    os.makedirs(OUT, exist_ok=True)
    io.open(f'{OUT}/_라벨쓰는법.md', 'w', encoding='utf-8').write(HOW)
    man, kept, nturn = [], [], 0
    for m in base + extra:
        title, agenda, turns = parse(f"{m['src']}/{m['conv']}.txt")
        path = f"{OUT}/{m['conv']}.md"
        if has_labels(path):
            kept.append(m['conv'])
        else:
            write_meeting(path, m['conv'], title, agenda, turns)
        nturn += len(turns)
        man.append({**m, 'title': title, 'turns': len(turns), 'agenda': len(agenda),
                    'split': 'dev' if m['conv'] in dev else 'test'})
    json.dump({'version': '1.2', 'seed': SEED, 'dev_frac': DEV_FRAC, 'moved_to_dev': MOVED_TO_DEV, 'meetings': man},
              io.open(f'{OUT}/_표본.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    sp = collections.Counter(m['split'] for m in man)
    print(f'회의 {len(man)}건 · 턴 {nturn}개  → {OUT}/')
    print(f"  dev {sp['dev']} / test {sp['test']}   갈래 {dict(collections.Counter(m['kind'] for m in man))}")
    print('  dev 갈래 ' + str(dict(collections.Counter(m['kind'] for m in man if m['split'] == 'dev'))))
    if kept:
        print(f'  이미 라벨이 적힌 {len(kept)}건은 덮어쓰지 않았다: {", ".join(kept)}')


if __name__ == '__main__':
    main()
