# -*- coding: utf-8 -*-
"""E38 결정 감지 — 규칙(LLM 없이)으로 "이 안건에서 뭘 정했나"를 잡는다 (12-06, 사용자 "A부터 해봐, 근데 결정을 규칙 기반으로 잡을 수 있을까").

규칙
  v1: mid_summary.py 단서(정리하면 · 확정/하기로 · ~로 하죠/할게요…) + E23 단서(자기 약속 ~할게요/볼게요/올릴게요, 부탁 ~주세요)
  v2: v1 + 제안 말투(~로 할까 · ~하는 걸로 · ~어때 · ~하자 · ~좋을 것 같아요) 뒤 2발언 안에 다른 사람의 동의 → 동의 발언에 카드
      + 개발 녹음(2-01)을 보고 더함: 결론 말투 "~걸로 하고/네/해"(conclude), 제안에 "~게 나을 것 같" · 청유 "~ㅂ시다"
채점(실험/E38_결정감지/README.md §2·§3): 안건 구간(정답 경계)마다 결과 있음/없음 → 헛알림 · 놓친 알림, 카드 정밀도(근거 발언 ±1).
정답 초안은 맥 전용 ~/결정라벨_1206/ (받아쓰기 글자가 들어 있음). 결과 파일엔 숫자만 쓴다.

  python3 app/records/decision_rules.py --split dev --rule v1 [--text]   개발 녹음(1126b · 2-01)
  python3 app/records/decision_rules.py --split test --rule v2           시험 녹음(2-02 · rec3 · 1126a) — 마지막 규칙으로 한 번만
  --text: 잡은 발언·놓친 근거를 화면에만 찍는다(파일에는 안 씀)
  --gold 확인: 사용자 확인본(~/결정라벨_1206/확인_v1/, 12-07)으로 채점 — 결과 키에 _확인이 붙는다. 규칙은 그대로.
"""
import argparse, datetime, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mid_summary import SUM_CUE, DEC_CUE, sp  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOLD = os.path.expanduser('~/결정라벨_1206')
OUT = os.path.join(ROOT, '실험', 'E38_결정감지', '결과.json')
SPLITS = {'dev': ['1126b', '2-01'], 'test': ['2-02', 'rec3', '1126a']}

alt = lambda ws: '|'.join(sp(w) for w in ws)
COMMIT = re.compile(alt(['할게요', '볼게요', '올릴게요']))                       # E23 자기 약속
REQUEST = re.compile(sp('주세요'))                                               # E23 부탁
PROPOSE = re.compile(r'(?:으)?로\s*' + sp('할까') + '|' + alt(['하는걸로', '어때', '하자']) + '|' + sp('좋을') + r'\s*' + sp('것같') +
                     '|' + alt(['나을것같', '게낫']))                                # ↑ README에 미리 적은 목록, ↓ 개발 녹음 보고 더함(2-01 47 "올리는 게 나을 것 같")
CONCLUDE = re.compile(sp('걸로') + r'\s*(?:' + alt(['하고', '해', '네', '하자', '합시다']) + r'|[.!~]*\s*$)')   # 2-01 "그렇게 하는 걸로 하고 / 걸로 네"
HORT = re.compile(r'([가-힣])\s*시\s*다')                                       # 청유 ~ㅂ시다(2-01 93 "갔다 옵시다") — 제안으로만, 동의가 따라야 카드


def proposal(text):
    if PROPOSE.search(text):
        return True
    return any((ord(m.group(1)) - 0xAC00) % 28 == 17 for m in HORT.finditer(text))   # 받침 ㅂ
LEAD = r'^[\s,.!?]*(?:(?:아|어|네|응|음|오|에)[\s,.!?]+)*'                     # 앞 군말
AGREE = re.compile(LEAD + r'(?:' + alt(['좋아', '좋죠', '그러자', '그렇게해', '오케이', '알겠어', '괜찮아']) +
                   r'|콜(?![가-힣])|그래(?!서|도|야|가지고|갖고))')


def rule_v1(text):
    """발언 하나 → 걸린 단서 종류(없으면 None). 우선: 정리 > 결정 > 약속 > 부탁."""
    if SUM_CUE.search(text):
        return 'summary'
    if DEC_CUE.search(text):
        return 'decision'
    if COMMIT.search(text):
        return 'commit'
    if REQUEST.search(text):
        return 'request'
    return None


def flags_of(utts, rule):
    """[(발언 번호, 종류)] — v2는 제안 뒤 2발언 안 다른 사람 동의를 'pair'로 더한다."""
    out = {}
    for k, u in enumerate(utts):
        c = rule_v1(u['text'])
        if c:
            out[k] = c
    if rule == 'v2':
        for k, u in enumerate(utts):
            if CONCLUDE.search(u['text']):
                out.setdefault(k, 'conclude')
        for k, u in enumerate(utts):
            if not proposal(u['text']):
                continue
            for j in range(k + 1, min(k + 3, len(utts))):
                if utts[j].get('spk') != u.get('spk') and AGREE.search(utts[j]['text']):
                    out.setdefault(j, 'pair')
                    break
    return sorted(out.items())


def load(rec):
    g = json.load(open(os.path.join(GOLD, rec + '.json'), encoding='utf-8'))
    src = g['src'] if g['src'].startswith('~') else os.path.join(ROOT, g['src'])
    utts = [json.loads(l) for l in open(os.path.expanduser(src)) if l.startswith('{')]
    utts = [x for x in utts if 'start_ms' in x]
    assert len(utts) == g['n'], (rec, len(utts), g['n'])
    return g, utts


def near(k, idx):
    return any(abs(k - e) <= 1 for e in idx)


def score(rec, rule, text=False):
    g, utts = load(rec)
    fl = flags_of(utts, rule)
    ev = sorted({e for s in g['segments'] for o in s['outcomes'] for e in o['evidence']} | set(g.get('closing_evidence') or []))
    off = g.get('off', [])
    m0, m1 = g['meeting']
    r = {'rec': rec, 'rule': rule, 'segments': [], 'cards': {}}
    # 안건별 알림
    fa = ma = 0
    for s in g['segments']:
        a, b = s['span']
        hit = [k for k, _ in fl if a <= k <= b]
        yes = bool(hit)
        fa += s['outcome'] and not yes
        ma += (not s['outcome']) and yes
        cov = sum(1 for o in s['outcomes'] if any(near(k, o['evidence']) for k in hit))
        r['segments'].append({'name': s['name'], 'gold': s['outcome'], 'rule': yes, 'n_flags': len(hit),
                              'outcomes': len(s['outcomes']), 'outcomes_caught': cov})
    r['false_alert'] = fa
    r['missed_alert'] = ma
    # 카드 정밀도
    for scope, lo, hi in (('meeting', m0, m1), ('all', 0, len(utts) - 1)):
        fs = [(k, c) for k, c in fl if lo <= k <= hi]
        strict = sum(1 for k, _ in fs if near(k, ev))
        loose = sum(1 for k, _ in fs if near(k, ev) or near(k, off))
        by = {}
        for k, c in fs:
            d = by.setdefault(c, [0, 0])
            d[0] += 1
            d[1] += near(k, ev)
        exact = sum(1 for k, _ in fs if k in ev)                                  # ±1 허용 없이(참고)
        r['cards'][scope] = {'n': len(fs), 'strict_ok': strict, 'loose_ok': loose, 'exact_ok': exact, 'by_kind': by}
    if text:
        print(f'\n=== {rec} {rule} (화면 전용) ===')
        seg_of = lambda k: next((s['name'] for s in g['segments'] if s['span'][0] <= k <= s['span'][1]), '밖')
        for k, c in fl:
            tag = 'O' if near(k, ev) else ('o(안건밖)' if near(k, off) else 'X')
            mark = '' if m0 <= k <= m1 else ' [회의밖]'
            print(f'  {tag:8s} {k:02d} {seg_of(k)} {c:8s} s{utts[k].get("spk")} {utts[k]["text"]}{mark}')
        fk = [k for k, _ in fl]
        for s in g['segments']:
            for o in s['outcomes']:
                if not any(near(k, o['evidence']) for k in fk):
                    print(f'  놓침 {s["name"]} {o["type"]}: 근거 {o["evidence"]}')
                    for e in o['evidence']:
                        print(f'        {e:02d} s{utts[e].get("spk")} {utts[e]["text"]}')
    return r


def summarize(rs):
    seg = sum(len(r['segments']) for r in rs)
    fa = sum(r['false_alert'] for r in rs)
    ma = sum(r['missed_alert'] for r in rs)
    out = {'segments': seg, 'false_alert': fa, 'missed_alert': ma,
           'outcomes': sum(s['outcomes'] for r in rs for s in r['segments']),
           'outcomes_caught': sum(s['outcomes_caught'] for r in rs for s in r['segments'])}
    for scope in ('meeting', 'all'):
        n = sum(r['cards'][scope]['n'] for r in rs)
        st = sum(r['cards'][scope]['strict_ok'] for r in rs)
        lo = sum(r['cards'][scope]['loose_ok'] for r in rs)
        ex = sum(r['cards'][scope]['exact_ok'] for r in rs)
        out[scope] = {'n': n, 'strict': round(st / n, 3) if n else None, 'loose': round(lo / n, 3) if n else None,
                      'exact': round(ex / n, 3) if n else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['dev', 'test'], default='dev')
    ap.add_argument('--rule', choices=['v1', 'v2'], default='v1')
    ap.add_argument('--text', action='store_true')
    ap.add_argument('--gold', choices=['초안', '확인'], default='초안')
    a = ap.parse_args()
    global GOLD
    if a.gold == '확인':
        GOLD = os.path.join(GOLD, '확인_v1')
    rs = [score(rec, a.rule, a.text) for rec in SPLITS[a.split]]
    tot = summarize(rs)
    print(f'\n[{a.split} · {a.rule} · 정답 {a.gold}]')
    for r in rs:
        c = r['cards']['meeting']
        segs = ' '.join(f"{s['name']}:{'O' if s['rule'] else '-'}{s['n_flags']}({s['outcomes_caught']}/{s['outcomes']})" for s in r['segments'])
        print(f"  {r['rec']:6s} 헛알림 {r['false_alert']} · 놓친알림 {r['missed_alert']} | 카드(회의) {c['strict_ok']}/{c['n']} 엄격(정확히 {c['exact_ok']}), "
              f"{c['loose_ok']}/{c['n']} 느슨 | 녹음전체 {r['cards']['all']['strict_ok']}/{r['cards']['all']['n']} | {segs}")
        print(f"         종류별(회의, 맞음/전체): " + ', '.join(f'{k} {v[1]}/{v[0]}' for k, v in sorted(r['cards']['meeting']['by_kind'].items())))
    print(f"  합계: 안건 {tot['segments']} · 헛알림 {tot['false_alert']} · 놓친알림 {tot['missed_alert']} · 결과 {tot['outcomes_caught']}/{tot['outcomes']} 잡음 | "
          f"카드 정밀도(회의) 엄격 {tot['meeting']['strict']} · 느슨 {tot['meeting']['loose']} · 정확히 {tot['meeting']['exact']} (n={tot['meeting']['n']}) | "
          f"녹음전체 엄격 {tot['all']['strict']} (n={tot['all']['n']})")
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    key = f'{a.split}_{a.rule}' + ('_확인' if a.gold == '확인' else '')
    if a.split == 'test' and key in res:
        print(f'  ※ {key}는 이미 돌린 적 있음({res[key]["at"]}) — 덮어쓰지 않는다.')
        return
    strip = lambda r: {k: v for k, v in r.items()}
    res[key] = {'at': datetime.datetime.now().isoformat(timespec='seconds'), 'total': tot, 'per_rec': [strip(r) for r in rs]}
    json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
