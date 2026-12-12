# -*- coding: utf-8 -*-
"""결정 후보 카드 (D-131, 12-06) — 회의 중 발언이 올 때마다 E38 v2 규칙으로 결정·할 일 후보를 잡아 카드로 만든다.

사용자 "결정 후보로 흐리게 띄우고 사람이 눌러서 확정" + "STT 오타가 결정사항에 뜨면?" → 규칙만으로 되는 네 가지:
  ① 카드 제목은 사람이 입력한 안건 이름 + 누가·언제. 받아쓰기는 "들린 말"로 따로(그대로 믿을 글이 아님)
  ② 누를 때 고쳐서 확정 / "안건만 확정"(내용은 회의 끝에) — 화면(web/index.html)과 서버(meet_server.py) 몫
  ③ 금액·날짜·개수는 표시(숫자 칸) — 같은 대본에서 장보기 금액이 15만원·75만원으로 다르게 받아써졌다
  ④ "그렇게 하는 걸로 하고"처럼 내용 없는 결론이면 앞 4발언 안의 제안 발언에서 글자를 가져온다.
     같은 제안을 가리키는 카드가 이미 있으면 새로 만들지 않고 그 카드에 합친다(한 결정 = 카드 하나).
판단은 decision_rules.py(E38에서 고정한 v2)와 똑같다 — 아래 _flag()는 flags_of(..., 'v2')를 발언 하나씩 하는 판.
LLM·바깥 서비스 없음. 받아쓰기 글자는 보드 안(회의 기록)에만 남는다.

  python3 app/records/decision_cards.py      E38 녹음 5개에서 flags_of(v2)와 같은 발언을 잡는지 + 카드 모양 확인(화면 전용)
"""
import os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mid_summary as MS  # noqa: E402
from decision_rules import rule_v1, CONCLUDE, AGREE, PROPOSE, proposal, COMMIT, REQUEST  # noqa: E402

LOOKBACK = 4            # 내용 없는 결론 → 이만큼 앞까지 제안 발언을 찾는다 (2-01: 제안 → 동의 → 덧붙임 2개 → "그렇게 하는 걸로")
CLIP = 70               # 들린 말은 이 글자 수 안팎으로 자른다(단서 근처)
KIND_TXT = {'summary': '정리', 'decision': '결정', 'commit': '할 일', 'request': '부탁', 'conclude': '결론', 'pair': '제안·동의'}

# ③ 숫자: 아라비아 숫자(+단위) · 한자어 수(십·백·천·만이 들어간 것)+단위 · 고유어 수+단위 · 요일 · 몇째 주
UNIT = r'(?:원|개|명|장|문제|시간|시|분|월|일|주|번|박|팀|%|퍼센트|살|층|곳|군데|차|권|병|잔|대|달)'
NUM = re.compile(
    r'\d[\d,.]*(?:\s*(?:만|천|백))?(?:\s*' + UNIT + r')?'
    r'|[일이삼사오육칠팔구]?(?:십|백|천|만)[일이삼사오육칠팔구십백천만]*\s*' + UNIT +
    r'|(?<![가-힣])(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*(?:개|명|장|팀|시|군데|곳|문제|시간|달|주|박)'   # '번'은 뺌(한번·세 번째)
    r'|[월화수목금토일]요일|(?:첫|둘|셋|넷)째\s*주|(?:다음|이번)\s*주')

# ④ 내용 없는 결론에서 빼고 셀 낱말
FILL = set('''그렇게 이렇게 저렇게 그러면 그러면은 그럼 하는 하는는 걸로 하고 해요 해 네 냈네 그래 그래요 그러자 좋아요 좋아 좋죠 좋네요
알겠어요 알겠어 알 겠어요 오케이 오케이오케이 자 뭐 아 어 음 응 그 저 합시다 하자 됐네요 됐어요 됐네 딱 이렇게까지 그걸로 그거로
일단 그냥 하 는 할게요 가요 그렇죠 맞아요 맞아 정리하고 일정하고'''.split())


def numbers(text):
    return [[m.start(), m.end()] for m in NUM.finditer(text) if m.group().strip()]


def contentful(text):
    toks = [re.sub(r'[^가-힣A-Za-z0-9]', '', t) for t in text.split()]
    return sum(len(t) for t in toks if t and t not in FILL) >= 5      # 2-02 "방학 동안 그렇게 하는 걸로"(4)는 내용 없음으로


def clip(text, kind):
    """긴 발언(받아쓰기가 여러 문장을 이어 붙임)은 단서 근처만."""
    t = text.strip()
    if len(t) <= CLIP:
        return t
    if kind == 'summary':
        m = MS.SUM_CUE.search(t)
        a = m.start() if m else 0
        return t[a:a + CLIP].rstrip() + '…'
    pat = {'decision': MS.DEC_CUE, 'commit': COMMIT, 'request': REQUEST, 'conclude': CONCLUDE}.get(kind, PROPOSE)
    ms = list(pat.finditer(t))
    e = min(len(t), (ms[-1].end() if ms else CLIP) + 6)
    a = max(0, e - CLIP)
    if a > 0:
        sp = t.find(' ', a)
        a = sp + 1 if 0 <= sp < a + 12 else a
    return ('…' if a > 0 else '') + t[a:e].strip() + ('…' if e < len(t) else '')


class Cards:
    """발언을 하나씩 넣으면 카드를 만든다. add()는 ('new'|'merge', card) 또는 None."""

    def __init__(self):
        self.utts, self.cards, self.used = [], [], set()      # used = 이미 동의를 받은 제안 발언(같은 제안에 카드 두 번 안 띄움)
        self.src_card = {}                                    # 원문 발언 번호 → 카드
        self.utt_card = {}                                    # 카드를 띄우거나 합친 발언 번호 → 카드

    def _flag(self, j):
        u = self.utts[j]
        pk = []
        if AGREE.search(u['text']):
            for k in range(max(0, j - 2), j):                  # 제안 뒤 2발언 안, 다른 사람 — 동의를 한 번 받은 제안은 다시 안 쓴다
                if k not in self.used and self.utts[k].get('spk') != u.get('spk') and proposal(self.utts[k]['text']):
                    pk.append(k)
            self.used.update(pk)
        c = rule_v1(u['text'])                                 # 우선: v1 단서 > 결론 말투 > 제안·동의 (flags_of와 같다)
        if c:
            return c, None, pk
        if CONCLUDE.search(u['text']):
            return 'conclude', None, pk
        if pk:
            return 'pair', pk[0], pk
        return None, None, pk

    def add(self, text, spk, agenda, el, title=''):
        j = len(self.utts)
        self.utts.append({'text': text or '', 'spk': spk})
        kind, src, pk = self._flag(j)
        if not kind:
            return None
        hit = None
        if src is None:
            src = j
            if kind == 'conclude' and not contentful(text):     # ④ 내용 없는 결론 → 같은 제안에 동의한 것이면 그 제안, 아니면 앞 4발언 안에서
                if pk:
                    src = pk[0]
                else:
                    for k in range(j - 1, max(-1, j - 1 - LOOKBACK), -1):
                        if k in self.utt_card:                  # 앞 결론·동의가 이미 카드 → 그 카드에 합친다
                            hit = self.utt_card[k]
                            break
                        if proposal(self.utts[k]['text']) and contentful(self.utts[k]['text']):
                            src = k
                            break
        hit = hit or self.src_card.get(src)
        if hit:                                                 # 같은 결정 → 카드 하나
            hit['seen'] += 1
            hit['last_el'] = round(el, 1)
            self.utt_card[j] = hit
            return 'merge', hit
        s = self.utts[src]
        heard = clip(s['text'], kind if src == j else 'pair')
        c = {'id': len(self.cards) + 1, 'i': j, 'src': src, 'kind': kind, 'kind_txt': KIND_TXT[kind],
             'agenda': agenda, 'title': title, 'spk': s.get('spk'), 'by': spk, 'el': round(el, 1), 'last_el': round(el, 1),
             'heard': heard, 'nums': numbers(heard), 'broken': not MS.clean_enough(heard),
             'state': 'cand', 'text': None, 'seen': 1}
        self.cards.append(c)
        self.src_card[src] = c
        self.utt_card[j] = c
        return 'new', c

    def act(self, cid, act, text=None):
        """화면에서 온 손질: ok(고친 글자로 확정) · agenda(안건만 확정) · drop(지우기) · undo(후보로 되돌리기)."""
        c = next((x for x in self.cards if x['id'] == cid), None)
        if not c or act not in ('ok', 'agenda', 'drop', 'undo'):
            return None
        if act == 'ok':
            t = re.sub(r'\s+', ' ', str(text or '')).strip()[:120]
            c['state'], c['text'] = ('ok', t) if t else ('agenda', None)
        elif act == 'agenda':
            c['state'], c['text'] = 'agenda', None
        elif act == 'drop':
            c['state'] = 'drop'
        else:
            c['state'], c['text'] = 'cand', None
        return c


def _selftest():
    """E38 녹음 5개: 잡는 발언이 decision_rules.flags_of(v2)와 같은가 + 카드 수·합친 수 (글자는 화면에만)."""
    import decision_rules as D
    show = '--show' in sys.argv
    for rec in ['1126b', '2-01', '2-02', 'rec3', '1126a']:
        g, utts = D.load(rec)
        want = {k for k, _ in D.flags_of(utts, 'v2')}
        C, got, merged = Cards(), set(), 0
        for j, u in enumerate(utts):
            r = C.add(u['text'], u.get('spk'), 1, j)
            if r:
                got.add(j); merged += r[0] == 'merge'
                if show:
                    c = r[1]
                    print(f"  {rec} {j:02d} {r[0]:5s} #{c['id']} {c['kind_txt']} src {c['src']:02d} 숫자 {len(c['nums'])} {'깨짐' if c['broken'] else ''} | {c['heard']}")
        print(f"{rec:6s} 같은 발언 {'예' if got == want else '아니오 ' + str(sorted(got ^ want))} · 잡은 발언 {len(got)} · 카드 {len(C.cards)} · 합침 {merged}")
    for t in ['회비는 4만원 장보기는 15만 원 정도', '한 개에 삼천 원, 두 개 사면 오천 원', '12월 둘째 주 목요일까지', '천오백 원에', '세 번째부터는', '한번 해 보자']:
        print('  숫자:', t, '→', [t[a:b] for a, b in numbers(t)])


if __name__ == '__main__':
    _selftest()
