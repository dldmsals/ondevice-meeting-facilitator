# -*- coding: utf-8 -*-
"""중간 정리 1단계 (11-30 E27, 사용자 "1단계 다음 안건 키로 만들어줘") — Qwen 없이 규칙만.

진행자가 '다음 안건' 키를 누르면 진행 보조가 말한다:
  「지금까지 {현재 안건} 얘기를 했어요.」 (+ 규칙으로 찾은 결정이 깨끗하면 「{결정}, 이렇게 정했어요.」) 「다음은 {다음 안건} 차례예요.」
화면에는 몇 분 했는지·남은 안건까지. 목소리 문장 중 안건 이름만 들어가는 두 문장은 회의 시작 때 미리 합성할 수 있다.
결정 찾기(E23·E27): "정리하면/정리할게요" 뒤의 말 > "확정/하기로" 앞의 말 > "~로 하죠/할게요" 앞의 말. 받아쓰기가 많이 깨졌으면(한 글자 낱말이
많으면) 쓰지 않는다 — E27에서 Qwen이 받아쓰기 오류를 그대로 옮기거나 지어냈기 때문에 글자를 만들지 않고 발언을 잘라 쓴다.

  python3 app/records/mid_summary.py <utts.jsonl>      발언마다 찾은 결정을 찍어 본다
"""
import re

sp = lambda w: r'\s*'.join(map(re.escape, w))                       # 받아쓰기 띄어쓰기가 제멋대로라 글자 사이 공백 허용
SUM_CUE = re.compile('|'.join(sp(w) for w in ('정리하면', '정리하자면', '정리할게요', '정리해보면', '정리하겠습니다')))
DEC_CUE = re.compile(sp('확정') + '|' + sp('하기로') + '|(?:으)?로\\s*(?:' + '|'.join(sp(w) for w in (
    '하죠', '하자', '할게요', '합시다', '정해요', '정하죠', '정할게요', '잡을게요', '갈게요', '가죠')) + ')')
VERB_TAIL = re.compile(r'\s*(?:' + '|'.join(sp(w) for w in ('하죠', '하자', '할게요', '합시다', '정해요', '정하죠', '정할게요',
                                                            '잡을게요', '갈게요', '가죠')) + r')\s*$')
FILLER = re.compile(r'^(?:(?:그럼|그러면|좋아요|좋습니다|아|어|음|근데|네|그래서|자|오케이|일단|맞아요|맞네요)[\s,.]*)+')
ENDING = re.compile(r'\s*(?:이죠|이에요|예요|이요|요|죠|입니다)?\s*[.?!~]*\s*$')
MAX_LEN = 40


def tidy(c):
    c = FILLER.sub('', c.strip())
    c = VERB_TAIL.sub('', c)
    c = ENDING.sub('', c)
    return re.sub(r'\s+', ' ', c).strip(' ,')


COMMON1 = set('둘셋다또더잘안못꼭좀각몇한두세네주날그이저것수때곳번개명원장분시일월년차뭐왜')


def clean_enough(c):
    """받아쓰기가 크게 깨진 구는 버린다 — 겹쳐 적은 조사("복기로로"), 한 글자 낱말이 셋 넘게 이어짐("하 죠", "얘 기로"),
    흔한 한 글자 말(둘·다·주…)이 아닌 한 글자 낱말이 둘 이상. (받아쓰기 오류 낱말 자체 — "해비", "도별퀴즈" — 는 못 잡는다)"""
    toks = c.split()
    if len(re.sub(r'\s', '', c)) < 4 or not toks:
        return False
    if re.search(r'([로를을이가은는의에도])\1', c):
        return False
    run = 0
    for t in toks:
        run = run + 1 if len(t) == 1 else 0
        if run >= 3:
            return False
    return sum(1 for t in toks if len(t) == 1 and not t.isdigit() and t not in COMMON1) <= 1


def shorten(c):
    if len(c) <= MAX_LEN:
        return c
    cut = c[:MAX_LEN]
    return cut[:cut.rfind(' ')] if ' ' in cut else cut


def decision_of(text):
    """발언 하나 → (우선순위, 결정 구) 또는 None. 우선순위 3 = 정리 발언, 2 = 확정·하기로, 1 = ~로 하죠."""
    m = SUM_CUE.search(text)
    if m:
        c = tidy(text[m.end():])
        if clean_enough(c):
            return 3, shorten(c)
    m = None
    for mm in DEC_CUE.finditer(text):
        m = mm
    if not m:
        return None
    start = 0
    for b in re.finditer(r'[.?!]\s*|(?:요|죠|니다)\s+', text[:m.start()]):        # "둘 다 하는"의 '다'에서 자르지 않게 '다'는 뺀다
        start = b.end()
    c = tidy(text[start:m.end()])
    if not clean_enough(c):
        return None
    return (2 if re.search(sp('확정') + '|' + sp('하기로'), text[m.start():m.end()]) else 1), shorten(c)


def find_decision(texts):
    """그 안건 동안의 발언들 → (우선순위, 결정 구) 가장 우선순위가 높고 가장 나중의 것 (없으면 None)."""
    best = None
    for t in texts:
        d = decision_of(t)
        if d and (best is None or d[0] >= best[0]):
            best = d
    return best


def say_current(title):
    return f'지금까지 {title} 얘기를 했어요.'


def say_next(title):
    return f'다음은 {title} 차례예요.' if title else '이걸로 안건을 다 봤어요. 마무리해 볼까요?'


def compose(cur_title, minutes, decision, next_title, remaining):
    """decision = find_decision() 결과(우선순위, 구) 또는 None → (목소리 문장들, 화면 글 여러 줄)."""
    # 목소리로는 '확정·하기로' 결정만(우선순위 2) — 정리 발언은 사람이 방금 말했고, '~로 하죠'는 제안일 때가 많다. 화면에는 다 보인다.
    spoken = decision[1] if decision and decision[0] == 2 else None
    voice = [say_current(cur_title)] + ([f'{spoken}, 이렇게 정했어요.'] if spoken else []) + [say_next(next_title)]
    decision = decision[1] if decision else None
    screen = [f'지금까지 「{cur_title}」 {minutes:.0f}분' + (f' · 정한 것: {decision}' if decision else ''),
              (f'다음: 「{next_title}」' if next_title else '안건을 다 봤어요 — 마무리') + (f' · 남은 안건: {", ".join(remaining)}' if remaining else '')]
    return voice, '\n'.join(screen)


if __name__ == '__main__':
    import json, sys
    U = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.startswith('{')]
    for u in U:
        if u.get('ev') == 'utt':
            d = decision_of(u['text'])
            if d:
                print(f'[{d[0]}] {d[1]:40s} ← {u["text"][:60]}')
