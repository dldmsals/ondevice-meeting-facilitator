# -*- coding: utf-8 -*-
"""안건 전환 말을 바로 알아듣기 (11-26, E22 2차 — live_1126b에서 2→3 전환을 끝까지 못 잡아 개입이 지난 안건 이름을 말했다).

분류기 전환(D-114)은 이 회의들처럼 안건이 서로 가까우면(같은 엠티·축제 준비) 모든 안건이 높게 나와 늦거나 놓친다.
사람은 안건을 바꿀 때 거의 늘 말로 알린다 — 세 회의 기록의 전환 5번이 모두 이 꼴이었다:
  "다음은 예산이랑 회비" · "프로그램 얘기로 넘어갈게요" · "역할 분담으로 돌아갈게요" · "홍보 방법부터 먼저 할게요"
규칙: 띄어쓰기를 지운 발언에서 (안건 제목 낱말 + 방향 말 + 넘어가/돌아가) · (제목 낱말 + 부터 + 하다/정하다/보다)
      · (다음은/다음 안건은 + 제목 낱말)이 **현재 안건이 아닌 안건 하나에만** 맞으면 그 안건으로 바로 바꾼다.
  - 제목 낱말: 안건 제목을 띄어 나누고 조사(와/과/랑/이랑)를 뗀 2글자 이상 낱말 중 **다른 안건 제목에는 없는 것**
    ("정하기"처럼 여러 제목에 있는 말은 뺀다)
  - "다음 주"·"다음 달"은 다음 뒤에 조사(은/는/으로…)가 있어야 해서 안 걸린다. "~넘어가기 전에"는 뺀다.
  - 마무리 정리("정리하면", "마무리할게요")와 회의 끝 말(speak_gate.CLOSING)이 든 발언에서는 바꾸지 않는다.
받아쓰기(SenseVoice)가 띄어쓰기를 아무 데나 넣어서("얘 기로 넘어 갈게요") 띄어쓰기를 다 지우고 맞춘다.

  from agenda_cue import Cue;  c = Cue(['날짜와 장소 정하기', '예산과 회비', '프로그램 정하기'])
  c.target(text, cur)  → 바꿀 안건 번호(1부터) 또는 None
  c.summary(text)      → 마무리 정리·회의 끝 말이면 True (분류기 전환도 막는 데 쓴다)

12-07 데모(D-135 전 · 진행기록 12-07): 안건 이름을 그대로 읽어야만 넘어갔다 — "이제 다음으로 한번 넘어가 볼까요"(이름 없음),
"광고 예은 넘어가 볼까요"(받아쓰기가 '예산'을 깨뜨림). 서비스(facilitator)만 켜는 두 가지를 더했다. 기본은 꺼짐이라 E22 결과는 그대로다.
  c.next_cue(text)     → 이름 없는 전환 말("다음으로 넘어가", "다음 안건으로 갈게요")이면 True — 어느 안건으로 갈지는 facilitator가 정한다(다음 차례)
  Cue(..., loose=True) → 이 안건만의 낱말 뒤 4글자 안에 "넘어갈게요·넘어가 볼까요·넘어가죠" 같은 말이 오면 그 안건으로 ("광고 예은 넘어가 볼까요" → 광고 예산)
"""
import re

try:
    from speak_gate import CLOSING
except Exception:                                                     # 단독 시험용
    CLOSING = re.compile(r'오늘(은| 회의는)? ?(여기까지|이만)|수고(하셨|했어|하셨어|많으셨)|회의 ?(마치|끝내|마무리하)겠|(다들|모두) ?(고생|수고)')

SUMMARY = re.compile(r'정리하면|정리하자면|정리해 ?보면|마무리 ?할게|마무리 ?하죠|마무리 ?하겠')
JOIN = r'(?:와|과|랑|이랑|하고|및|,)?'
GENERIC = ('정하기', '정하는', '방법', '결정', '논의', '관련', '문제', '계획', '여부', '기준')         # 제목에 흔한 말 — 낱말로 안 쓰고 사이에 끼는 말로만
FILL = r'(?:정하기|정하는거|정하는것|방법|결정|논의|관련|문제|계획|얘기|이야기|부분|쪽|건)?'
ADV = r'(?:다시|먼저|좀|이제|마저|바로|일단)?'
STEM = ('은', '는', '이', '가', '와', '과', '랑', '이랑', '을', '를', '도', '의', '에', '로', '으로')


def words(title):
    out = []
    for w in re.split(r'[\s/·,()\[\]:;—–\-]+', title.strip()):          # 11-30: 키워드 괄호·설명 기호도 자른다 ("(전기요금" → "전기요금")
        for s in sorted(STEM, key=len, reverse=True):
            if w.endswith(s) and len(w) - len(s) >= 2:
                w = w[:-len(s)]; break
        if len(w) >= 2 and w not in GENERIC:
            out.append(w)
    return out


NEXT = re.compile(r'다음(?:안건|한건|순서|차례|주제)?(?:으로|로)?(?:은|는)?(?:한번|좀|이제|바로|그럼|빨리|마저)*'
                  r'(?:넘어(?:가|갈|갑)|갈게|갈까|가죠|가볼|가봅|갑시|가자|갔|진행)(?!기전)')   # 띄어쓰기 지운 글. "다음 주에"·"다음 한 건을 넘어가는 게"는 안 걸린다


class Cue:
    def __init__(self, agendas, loose=False):
        W = [words(t) for t in agendas]
        self.words = [[w for w in ws if not any(w in W[j] for j in range(len(W)) if j != i)] for i, ws in enumerate(W)]
        allw = sorted({w for ws in W for w in ws} | set(GENERIC), key=len, reverse=True)       # 11-30: 뒤에 붙는 다른 제목 낱말("나쁜 회의 얘기로")
        tail = '(?:' + '|'.join(map(re.escape, allw)) + ')' if allw else None
        self.pat = []
        for ws in self.words:
            if not ws:
                self.pat.append(None); continue
            a = '(?:' + '|'.join(map(re.escape, sorted(ws, key=len, reverse=True))) + ')'
            seq = f'{a}(?:{JOIN}(?:{a}|{tail}))*' if tail else f'{a}(?:{JOIN}{a})*'   # "날짜와장소", "나쁜회의" — 첫 낱말은 이 안건만의 낱말
            move = f'{seq}{FILL}(?:은|는|이|가)?(?:얘기|이야기)?(?:으로|로){ADV}(?:넘어|돌아)(?:가|갈|갑|와|오)(?!기전)'
            start = f'{seq}{FILL}(?:얘기|이야기)?부터{ADV}(?:할|하|해|정해|정하|얘기|이야기|볼|봐|보|시작)'
            nxt = f'다음(?:안건|순서|차례)?(?:은|는|으로는|으로|엔|에는|이)(?:바로|이제)?{seq}'
            near = f'|{a}.{{0,4}}?넘어(?:갈게|갈까|갈래|가죠|가볼|가봅|가자|갑시|가겠|가요)' if loose else ''   # 12-07: 받아쓰기가 제목 뒤를 깨뜨려도. '예산 넘어가면'(초과)은 안 걸리게 하자는 말투만
            self.pat.append(re.compile(f'{move}|{start}|{nxt}{near}'))

    def summary(self, text):
        return bool(SUMMARY.search(text) or CLOSING.search(text))

    def next_cue(self, text):
        return not self.summary(text) and bool(NEXT.search(re.sub(r'\s+', '', text)))

    def target(self, text, cur):
        s = re.sub(r'\s+', '', text)
        if self.summary(text):
            return None
        hit = [i + 1 for i, p in enumerate(self.pat) if p is not None and p.search(s)]
        hit = [i for i in hit if i != cur]
        return hit[0] if len(hit) == 1 else None


if __name__ == '__main__':                                            # 짧은 시험
    c = Cue(['날짜와 장소 정하기', '예산과 회비', '프로그램 정하기'])
    for t, cur, want in [('다음은 예산이랑 회비.', 1, 2), ('그러면 프로그램 얘 기로 넘어 갈게요.', 2, 3), ('맞네요 그럼 프로그램 얘기로 넘어가죠.', 1, 3),
                         ('제 진짜 마무리 할게요 정리하면 다음주 금요일 가평 회비 4만원', 3, None), ('교수님이 다음 주 금요일까지 내라고 하셨죠?', 1, None),
                         ('재밌요 근데 일단 장 얘기기로로 다시 돌아갈게요.', 1, None), ('날짜와 장소 얘기로 돌아갈게요', 2, 1),
                         ('예산 얘기로 넘어가기 전에 날짜 마저 정하죠', 1, None), ('하하 그래도 돌아가 기만 하면 다행이 죠.', 1, None),
                         ('안건은 세 개입니다 날짜랑 장소 예산이랑 해피 그리고 프로그램이에요 먼저 날짜부터 구성해볼까요?', 1, None)]:
        got = c.target(t, cur); print('OK ' if got == want else 'XX ', cur, '→', got, '|', t)
    c = Cue(['날씨로 늘어난 주거 비용 전기요금 배수구 수리비 방수 보험', '계절별 고정 지출 난방비 과일값 가을 옷', '가족 여행비 한도 가을 여행 숙소 교통비'])
    print(c.words)                                                    # 11-30: 제목+키워드 (문서/17 형식)
    for t, cur, want in [('다음은 난방비요', 1, 2), ('그럼 여행비 얘기로 넘어가죠', 2, 3), ('가을 얘기로 넘어가죠', 1, None), ('수리비부터 정해 볼까요', 3, 1)]:
        got = c.target(t, cur); print('OK ' if got == want else 'XX ', cur, '→', got, '|', t)
    c = Cue(['좋은 회의의 조건 목적 시간 관리 참여 결론', '나쁜 회의의 신호 딴소리 독점 말 끊기 흐지부지', '우리 진행 보조에 반영 개입 회의록 참여 균형'])
    for t, cur, want in [('그럼 나쁜 회의 얘기로 넘어가죠', 1, 2), ('다음은 진행 보조에 반영할 거요', 2, 3), ('다음 주에 다시 회의하죠', 1, None), ('좋은 회의 조건으로 돌아가 볼까요', 3, 1)]:
        got = c.target(t, cur); print('OK ' if got == want else 'XX ', cur, '→', got, '|', t)
    c = Cue(['홍보 채널 인스타그램 유튜브 쇼츠 블로그', '게시 일정 출시 전 티저 출시일 후기 이벤트', '광고 예산 유료 광고비 인플루언서 비용 경품', '성과 기준 조회수 팔로워 증가 구매 전환'], loose=True)   # 12-07 데모
    for t, cur, want in [('광고 예은 넘어가 볼까요.', 2, 3), ('다음 달 예산 넘어가면 안 돼요', 3, None), ('광고 예산 얘기로 넘어가죠', 2, 3)]:
        got = c.target(t, cur); print('OK ' if got == want else 'XX ', cur, '→', got, '|', t)
    for t, want in [('이제 다음 으로 한번 넘어가 볼까요 계실죠.', True), ('그러면 음 자 다음 한건으로갔다다 할게요', True), ('다음 주에 다시 회의하죠', False),
                    ('다음 안건에서 얘기하죠', False), ('다음 걸로 하죠', False), ('지금 다음 한 건 을 넘어가 는 게 내가 클릭 을 해야 넘어가 거든', False),
                    ('다음으로 넘어가기 전에 하나만', False), ('정리하면 다음으로 넘어가죠', False)]:
        got = c.next_cue(t); print('OK ' if got == want else 'XX ', 'next_cue', got, '|', t)
    c = Cue(['부스 메뉴와 가격 정하기', '당일 역할 분담', '홍보 방법'])
    print(c.words)
    for t, cur, want in [('그렇네요 그럼 홍보 방법부터 먼저 할게요 포스타.', 1, 3), ('자 그 얘기는따하 따로 하고 아까던 역할 분담으로 돌아갈게요.', 3, 2),
                         ('근데 역할 정하기 전에 홍보를 먼저 얘기하면 안 될까요?', 1, None), ('좋아요 메뉴는 닭꼬치랑캔 음료녀로 정리하겠습니다. 당일에는 당일 역할 분담인데요.', 1, None)]:
        got = c.target(t, cur); print('OK ' if got == want else 'XX ', cur, '→', got, '|', t)
