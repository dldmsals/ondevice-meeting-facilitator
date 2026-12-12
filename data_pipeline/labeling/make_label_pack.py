# -*- coding: utf-8 -*-
"""사람 라벨링용 묶음을 만든다.

  python3 data_pipeline/labeling/make_label_pack.py [회의수]

생성회의에서 표본을 뽑아 창(8턴)으로 자르고, 사람이 라벨만 적으면 되는
파일을 회의마다 하나씩 쓴다. 되돌려 읽는 것은 collect_labels.py.
"""
import io, os, re, sys, json, random, collections

SRC  = '데이터/생성회의/본생성'
OUT  = '데이터/라벨링'
WIN  = 8          # 턴. 턴 하나가 약 7초라서 약 54초 (지침 §0의 "30초~1분")
N    = int(sys.argv[1]) if len(sys.argv) > 1 else 28
SEED = 20261103

# 561건이 수렴할 비율 (영역 블록 크기 41:26:21:41)
TARGET = {'사내': 41, '학생': 26, '교직원': 21, '가정': 41}

HOW = """라벨 쓰는 법 — 창마다 `라벨:` 뒤에 아래 중 하나만 적는다.

  1 2 3 …   그 번호 안건을 다루는 중
  딴일      안건 목록에 없지만 다 같이 다뤄야 할 다른 일
  사교      칭찬 · 농담 · 안부 · 공감 · 감사 · 사과 · 인사
  이탈      안건도 사교도 아닌 딴 이야기
  ?         애매 (메모에 이유를 한 줄 적는다)


**판정하는 범위와 읽는 범위는 다르다.**

  · 판정은 **창의 마지막 2~3턴**으로 한다. 분류기가 실시간으로 답해야 하는 질문이
    "지금 벗어나 있나"이기 때문이다. 40초 전에 안건 얘기를 했는지는 상관없다.
  · 그렇다고 마지막 2턴만 읽어서는 **판정할 수 없다.** 그 2턴이 어느 안건에 속하는지는
    앞부분을 읽어야 알 수 있다. 앞 턴들과 직전 창은 **무엇에 대한 말인지 알아내는 데**
    쓰고, **어느 시점을 적을지는 마지막 2~3턴**으로 정한다.
  · 창 안에서 주제가 바뀌면 **바뀐 뒤**를 적는다. 앞 6턴이 안건 1이고 마지막 2턴이
    안건 2면 `2`다.

**전환은 판정하지 않는다.** "여기가 전환인가"를 고민할 필요가 없다. 그 창이 무엇을
다루는지만 적으면, 안건 전환은 **창과 창 사이에서 번호가 바뀌는 것으로 저절로 나온다.**

  · 창 안에서 주제가 바뀐 경우에만, 메모에 **새 주제가 시작된 턴 번호**를 적어 주면
    좋다 — `메모: 전환 5` 처럼. 개입 타이밍을 재는 데 쓴다. 생략해도 된다.

**그 밖에**

  · 맞장구("아 진짜?", "맞아요", "그러게")만 있으면 내용이 있는 마지막 발화까지
    거슬러 올라가서 판정한다.
  · 마지막 2~3턴 안에서도 **순서를 가릴 수 없게** 두 개가 섞여 있을 때만
    **더 멀어진 쪽**을 고른다 (안건 < 사교 < 딴일 < 이탈 순으로 멀다).
    순서를 가릴 수 있으면 **나중 것**을 적는다.
  · 억지로 고르지 않는다. 애매하면 `?`. 단 `?`가 10%를 넘으면 지침이 잘못된 것이므로
    멈추고 규칙을 고친다.

자세한 정의와 경계 사례는 문서/10_라벨링_지침.md
"""

def parse(path):
    t = io.open(path, encoding='utf-8').read().split('\n')
    title = t[0].strip()
    agenda = [l.strip() for l in t if re.match(r'^\d+\.', l.strip())]
    turns  = [l.strip() for l in t if re.match(r'^[A-E]: ', l.strip())]
    return title, agenda, turns

def main():
    rows = [json.loads(l) for l in io.open(f'{SRC}/_지표.jsonl', encoding='utf-8')]
    rows = [r for r in rows if os.path.exists(f"{SRC}/{r['conv']}.txt")]
    by = collections.defaultdict(list)
    for r in rows: by[r['kind']].append(r)

    # 갈래별 목표 개수 (최대 잉여는 가장 큰 갈래에 준다)
    tot = sum(TARGET.values())
    quota = {k: round(N * v / tot) for k, v in TARGET.items()}
    while sum(quota.values()) != N:
        k = max(quota, key=lambda k: TARGET[k])
        quota[k] += 1 if sum(quota.values()) < N else -1

    prev = f'{OUT}/_표본.json'
    if os.path.exists(prev):
        want = [m['conv'] for m in
                json.load(io.open(prev, encoding='utf-8'))['meetings']]
        idx = {r['conv']: r for r in rows}
        missing = [c for c in want if c not in idx]
        if missing: raise SystemExit(f'표본에 있는 회의가 없다: {missing}')
        pick = [idx[c] for c in want]
        print(f'  기존 표본 {len(pick)}건을 그대로 쓴다 ({prev})')
        return finish(pick)

    rnd = random.Random(SEED)
    pick = []
    for k, q in quota.items():
        pool = sorted(by[k], key=lambda r: r['conv'])
        if len(pool) < q:
            print(f'  [주의] {k}는 {len(pool)}건뿐이라 {q}건을 못 채운다')
        pick += rnd.sample(pool, min(q, len(pool)))
    pick.sort(key=lambda r: r['conv'])
    return finish(pick)

def finish(pick):
    os.makedirs(OUT, exist_ok=True)
    io.open(f'{OUT}/_라벨쓰는법.md', 'w', encoding='utf-8').write(HOW)
    nwin = 0
    man = []
    for r in pick:
        title, agenda, turns = parse(f"{SRC}/{r['conv']}.txt")
        L = [f"# {r['conv']} — {title}", '',
             f"영역: {r['area']}  ·  갈래: {r['kind']}  ·  턴 {len(turns)}개", '',
             '## 안건', ''] + agenda + ['', '## 라벨', '', HOW, '', '---', '']
        wins = [turns[i:i + WIN] for i in range(0, len(turns), WIN)]
        for n, w in enumerate(wins, 1):
            a, b = (n - 1) * WIN + 1, (n - 1) * WIN + len(w)
            L += [f'### 창 {n:02d}   (턴 {a}-{b})', '']
            L += [f'    {u}' for u in w]
            L += ['', '라벨: ', '메모: ', '']
        io.open(f"{OUT}/{r['conv']}.md", 'w', encoding='utf-8').write('\n'.join(L))
        nwin += len(wins)
        man.append({'conv': r['conv'], 'kind': r['kind'], 'area': r['area'],
                    'turns': len(turns), 'agenda': len(agenda), 'windows': len(wins)})
    json.dump({'seed': SEED, 'win': WIN, 'meetings': man},
              io.open(f'{OUT}/_표본.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    print(f'표본 {len(pick)}회의 / 창 {nwin}개  → {OUT}/')
    print(f'  갈래 {dict(collections.Counter(r["kind"] for r in pick))}')
    print(f'  창/회의 평균 {nwin/len(pick):.1f}  ·  두 명이 나누면 1인당 {nwin//2}창')

main()
