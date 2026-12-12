# -*- coding: utf-8 -*-
"""재료 카드(MAIN) + 다른 분야 대화(OTHER) → 프롬프트에 붙일 재료 블록."""
import json, io, random, sys, collections, hashlib

CACHE = '데이터/재료카드/corpus_cache.jsonl'
CARDS = '데이터/재료카드/cards_min3.jsonl'
DOC = '문서/13_회의데이터_생성프롬프트.md'

KINDS = ('사내', '학생', '교직원', '가정')

def load_areas():
    """문서 13의 영역 블록 네 개를 읽는다 (단일 출처)."""
    t = io.open(DOC, encoding='utf-8').read()
    out = []
    for kind in KINDS:
        blk = t.split('```' + kind, 1)[1].split('```', 1)[0]
        out += [(ln.strip(), kind) for ln in blk.split('\n') if ln.strip()]
    return out

# 영역을 넷으로 가른 기준은 주제가 아니라 참가자 구조다 — 호칭, 지위, 결정 권한.
PARTICIPANT = {
    '사내': '참가자 5명(A~E), 같은 회사 동료입니다. 한 명은 **회의 중간에 합류**하게 하세요.',
    '학생': '참가자 4명(A~D), 같은 학과·동아리·연구실 학생들입니다. '
            '**선배와 후배가 섞여 있어** 호칭이 다릅니다 — 후배는 "○○ 선배", "형", "누나"라고 '
            '부르고 선배는 이름을 부릅니다. 한 명이 조장·회장·랩장 같은 책임자라서 정리를 '
            '맡지만, 후배도 반대 의견을 냅니다. 한 명은 **중간에 합류**하게 하세요(수업이 '
            '늦게 끝났다는 식으로).',
    '교직원': '참가자 5명(A~E), 같은 학교의 교사·교직원입니다. 서로 "○○ 선생님"이라고 '
              '부르고, 한 명은 부장·교감 같은 윗사람입니다. 한 명은 **회의 중간에 합류**하게 '
              '하세요(수업이나 상담이 길어졌다는 식으로).',
    '가정': '참가자 4명(A~D), 한 가족입니다. 서로를 이름이나 호칭으로 부르고 말투도 가족답게 쓰세요. '
            '한 명은 **중간에 합류**하게 하세요(다른 방에 있다가 오는 식으로).',
}

NOTE = {
    '사내':   '회사에서 하는 업무 회의입니다.',
    '학생':   '학생들끼리 하는 회의입니다.',
    '교직원': '학교에서 교사·교직원이 하는 회의입니다.',
    '가정':   '가족끼리 하는 회의입니다.',
}

def load():
    cache = {}
    for l in io.open(CACHE, encoding='utf-8'):
        r = json.loads(l); cache[r['conv']] = r
    cards = {}
    for l in io.open(CARDS, encoding='utf-8'):
        c = json.loads(l); cards[c['conv']] = c
    return cache, cards

def seg_block(seg, title, n_utt):
    L = [f"[{title}] 요약: {seg['summary']}"]
    for u in seg['utts'][:n_utt]:
        L.append(f"   - {u['text']}")
    return '\n'.join(L)

def stable_seed(*parts):
    """파이썬 hash()는 실행마다 달라진다. md5로 고정한다."""
    return int(hashlib.md5('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)

def build(main_id, cache, cards, n_other=3, seed=None, run=0):
    rnd = random.Random(seed if seed is not None else stable_seed(main_id, run))
    m, card = cache[main_id], cards[main_id]
    # OTHER: MAIN과 분야가 다르고 구간 2개 이상
    pool = [r for r in cache.values()
            if r['conv'] != main_id and r['field'] != m['field'] and len(r['segments']) >= 2]
    by_field = collections.defaultdict(list)
    for r in pool: by_field[r['field']].append(r)
    fields = rnd.sample(sorted(by_field), min(n_other, len(by_field)))
    others = [rnd.choice(by_field[f]) for f in fields]

    L = [f"==================== MAIN  {m['conv']}  (분야: {m['field']})  "
         f"화자 {m['n_speaker']}명 · 관계: {m['relation']}", '']
    L.append(f"[주제 흐름] {card['flow']}")
    L.append('')
    L.append('[전환 방식] — 안건이 바뀌는 지점마다 아래 방식을 그대로 쓸 것')
    HOW = {
      '미끄러짐': '전환 선언 금지. 앞 안건의 구체적인 단어 하나를 붙잡아 흘러갈 것',
      '비교':     '앞 내용을 발판 삼아 "…잖아요. 그러면 ○○도…" 식으로',
      '질문':     '한 사람이 새 안건을 질문으로 열 것',
      '복귀':     '앞서 다루던 안건으로 되돌아갈 것',
      '말머리':   '"근데", "그래서" 같은 말머리만 붙이고 바꿀 것',
      '그냥전환': '아무 신호 없이 바꿀 것',
    }
    for n, t in enumerate(card['transitions'], 1):
        L.append(f"  ({n}) 안건 {t['from']} → {t['to']}   [{t['kind']}]")
        L.append(f"       ↳ {HOW.get(t['kind'],'')}")
        L.append(f"       ↳ 원본 대화에서 이렇게 넘어갔음: \"{t['quote']}\"")
    L.append('')
    for i, s in enumerate(card['segments']):
        seg = m['segments'][s['no']-1] if s['no']-1 < len(m['segments']) else {'summary':'','utts':[]}
        L.append(seg_block(seg, f"구간{s['no']} {s['agenda']}", 9))
        L.append('')
    for o in others:
        L.append(f"==================== OTHER  {o['conv']}  (분야: {o['field']})")
        for j, seg in enumerate(o['segments']):
            L.append(seg_block(seg, f"구간{j}", 4))
        L.append('')
    return '\n'.join(L), rnd.choice(load_areas())

if __name__ == '__main__':
    cache, cards = load()
    ids = sorted(cards)
    mid = sys.argv[1] if len(sys.argv) > 1 else ids[0]
    run = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    block, (area, kind) = build(mid, cache, cards, run=run)
    print(f'### 회의 영역: {area}  [{kind}]\n')
    print(block)
