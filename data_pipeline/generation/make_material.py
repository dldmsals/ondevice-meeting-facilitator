# -*- coding: utf-8 -*-
"""SDSC 대화 1건 → 회의 생성용 '재료 카드'.
   내용은 버리고 주제가 오가는 방식만 뽑는다."""
import json, io, os, re, sys, glob, collections

NIKL = 'NIKL_SDSC_2023_v1.0'
AGF  = ['데이터/sdsc_turn/turn4/train.jsonl', '데이터/sdsc_turn/turn4/valid.jsonl']

def load_agendas():
    """이미 추출해 둔 안건을 대화별·구간별로 되살린다."""
    m = collections.defaultdict(dict)          # conv -> {seg_index: agenda}
    for p in AGF:
        if not os.path.exists(p): continue
        with io.open(p, encoding='utf-8') as f:
            for l in f:
                r = json.loads(l)
                if r['label'] == 1:
                    m[r['conv']][r['seg']] = r['agenda']
    return m

# ── 전환 방식 분류 ────────────────────────────────────────
# 전환 '첫마디'는 NIKL 발화가 호흡 단위라 한 줄로는 부족하다. 앞뒤를 몇 줄씩 본다.
OPEN_Q  = re.compile(r'(궁금한|물어보|물어볼|어때\?|어땠|어떻게 생각|뭐야\?|뭐예요\?|않아\?|있어\?|니\?|나요\?|까요\?)')
COMPARE = re.compile(r'(잖아|처럼|반면|비하면|비해|달리|그에 비)')
MARK    = re.compile(r'^\s*(아+이?\s*)?(근데|그런데|그래서|그리고|아무튼|하여튼|참)\b')
STOP    = set((
    '그래서 그리고 근데 그런데 진짜 완전 약간 뭔가 이제 그냥 아니 우리 저기 사람 생각 얘기 '
    '나는 너는 저는 우리는 걔는 나도 너도 저도 나랑 너랑 만약 만약에 그러면 그럼 하여튼 아무튼 '
    '이렇게 저렇게 그렇게 이런 저런 그런 되게 많이 조금 좀더 항상 가끔 자주 보통 역시 그때 지금 '
    '때문 경우 정도 때문에 하고 해서 하는 하면 했는데 있는 있어 있잖아 같은 같아 거기 여기 '
    'name1 name2 name3 name4 name5 name6 name7 name8 name9').split())

def tokens(s):
    return {w for w in re.findall(r'[가-힣A-Za-z0-9]{2,}', s) if w not in STOP}

def classify(prev_txt, next_txt, revisit):
    """prev_txt: 앞 구간 끝 몇 줄, next_txt: 새 구간 첫 몇 줄, revisit: 이미 다뤘던 구간인가"""
    head = ' '.join(next_txt[:2])
    nxt  = ' '.join(next_txt)
    prv  = ' '.join(prev_txt)
    ov   = tokens(head) & tokens(prv)
    if ov:
        return '미끄러짐', f'앞 주제의 말({", ".join(sorted(ov)[:2])})을 타고 흘러감'
    if revisit:
        return '복귀', '앞서 다루던 주제로 되돌아감'
    if OPEN_Q.search(head):                      # 첫 두 줄에서만 본다
        return '질문', '한 사람이 새 주제를 질문으로 엶'
    if COMPARE.search(head):
        return '비교', '앞 내용을 발판 삼아 옆 주제로 넘어감'
    if MARK.match(head):
        return '말머리', '"근데/그래서" 같은 말머리만 붙이고 주제가 바뀜'
    return '그냥전환', '뚜렷한 신호 없이 주제가 바뀜'

# ── 카드 만들기 ──────────────────────────────────────────
def card(cid, agendas):
    f = f'{NIKL}/{cid}.json'
    if not os.path.exists(f): return None
    d = json.load(io.open(f, encoding='utf-8'))
    doc = d['document'][0]; U = doc['utterance']
    pos = {u['id']: i for i, u in enumerate(U)}
    ss2u = {int(s['sentence_set_id']): s['utterance_id'] for s in doc['discourse']['sentence_set']}

    lab = [None]*len(U); size = collections.Counter()
    for ti, t in enumerate(doc['SC'].get('topic') or []):
        for g in t['utterance_group']:
            sid = g.get('sentence_set_id')
            if not str(sid).isdigit(): continue
            for x in ss2u.get(int(sid), []):
                if x in pos: lab[pos[x]] = ti; size[ti] += 1
    if not size: return None

    runs = []; cur = lab[0]; st = 0
    for i in range(1, len(lab)):
        if lab[i] != cur: runs.append((cur, st, i-1)); cur = lab[i]; st = i
    runs.append((cur, st, len(lab)-1))

    trans = []
    seen = set()
    for k in range(len(runs)-1):
        a, b = runs[k], runs[k+1]
        if a[0] is not None: seen.add(a[0])
        if a[0] is None or b[0] is None: continue
        prev_txt = [U[i]['form'].strip() for i in range(max(0, a[2]-5), a[2]+1) if U[i]['form'].strip()]
        next_txt = [U[i]['form'].strip() for i in range(b[1], min(len(U), b[1]+5)) if U[i]['form'].strip()]
        if not next_txt: continue
        kind, why = classify(prev_txt, next_txt, b[0] in seen)
        trans.append({'from': a[0]+1, 'to': b[0]+1, 'kind': kind, 'why': why,
                      'quote': ' / '.join(next_txt[:3])[:100]})

    flow = ' → '.join(str(r[0]+1) if r[0] is not None else '딴얘기' for r in runs)
    return {
        'conv': cid,
        'speakers': len(doc['metadata']['speaker']),
        'relation': (doc['metadata'].get('setting') or {}).get('relation', ''),
        'n_segment': len(size),
        'segments': [{'no': i+1, 'agenda': agendas.get(i, ''), 'n_utt': size[i]}
                     for i in sorted(size)],
        'flow': flow,
        'transitions': trans,
    }

def render(c):
    L = [f"대화 ID      : {c['conv']}",
         f"화자         : {c['speakers']}명 / 관계: {c['relation']}",
         f"주제 구간     : {c['n_segment']}개"]
    for s in c['segments']:
        L.append(f"  구간{s['no']}  주제어「{s['agenda']}」  발화 {s['n_utt']}개")
    L.append(f"주제 흐름     : {c['flow']}")
    L.append("전환 방식     :")
    for t in c['transitions']:
        L.append(f"  [{t['kind']}] \"{t['quote']}\"")
        L.append(f"             → {t['why']}")
    return '\n'.join(L)

if __name__ == '__main__':
    AG = load_agendas()
    MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    out = []
    for cid, segs in AG.items():
        if len(segs) < MIN: continue
        c = card(cid, segs)
        if c and c['transitions']: out.append(c)
    os.makedirs('데이터/재료카드', exist_ok=True)
    with io.open(f'데이터/재료카드/cards_min{MIN}.jsonl', 'w', encoding='utf-8') as f:
        for c in out: f.write(json.dumps(c, ensure_ascii=False) + '\n')
    kinds = collections.Counter(t['kind'] for c in out for t in c['transitions'])
    print(f'재료 카드 {len(out):,}건 (안건 {MIN}개 이상)')
    print(f'전환 {sum(kinds.values()):,}개 — ', dict(kinds.most_common()))
    print()
    print('━━ 예시 ' + '━'*50)
    print(render(out[0]))
