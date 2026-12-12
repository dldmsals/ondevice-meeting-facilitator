# -*- coding: utf-8 -*-
"""`say` 틀 (11-24 지연 실험) — Qwen은 read·act까지만 내고, 말할 문장은 실행 코드가 안건 정보로 채운다.

  python3 app/intervention/say_template.py fill <pred.jsonl> <inputs.jsonl> <out.jsonl>   보드 출력(no-say)에 틀 문장을 붙인다

입력에서 실행 때 알 수 있는 것만 쓴다(정답 파일 안 봄): [안건] 줄의 제목·키워드, [현재 안건] 번호.
문서/16 §4 규칙: 40자 이내 · 현재 안건 핵심어 포함 · 이름·호칭 없음 · 탓하지 않음.
틀 문장은 받침과 상관없는 조사만 쓴다("~ 얘기로", "~부터"). 같은 회의 안에서 차례로 돌려 쓴다.
11-26(사용자): 핵심어는 **안건 제목 전체**(15자에서 자르던 것 없앰 — 실제 회의는 제목만 들어와 키워드로 대신할 수 없다).
  틀을 7개로 늘렸다. 차례인 틀이 40자를 넘으면 다음 틀, 모두 넘으면 짧은 틀, 그래도 넘으면 제목을 낱말 경계에서 줄인다.
"""
import io, json, re, sys

RETURN = ['잠깐 얘기가 샜네요. {k} 얘기로 돌아가 볼까요?',
          '그 얘기는 나중에 하고, {k}부터 마저 볼까요?',
          '이제 다시 {k} 얘기로 돌아가 볼까요?',
          '얘기가 조금 길어졌네요. {k} 얘기를 이어 갈까요?',
          '다른 얘기는 잠시 접어 두고, {k}부터 정리해 볼까요?',
          '잠깐 쉬어 갔으니, {k} 얘기로 돌아가 볼까요?',
          '이야기가 옆으로 샜네요. {k}부터 다시 볼까요?']
SHORT = ['{k} 얘기로 돌아갈까요?', '{k}부터 다시 볼까요?']
NEW_AGENDA = ['이 얘기는 새 안건으로 적어 둘까요? {k}부터 마저 봐요.', '새 안건으로 적어 둘까요? {k}부터 마저 봐요.']
MAX_LEN = 40


def agenda_info(user):
    """입력 user 문자열 → (현재 안건 제목, 키워드 목록)."""
    cur = int(re.search(r'\[현재 안건\] (\d+)', user)[1])
    block = re.split(r'\[안건\][ \n]', user, 1)[1].split('[현재 안건]', 1)[0]     # v0.1 한 줄(' / ') · v0.3 한 줄에 하나
    for item in re.split(r'\n| / ', block):
        m = re.match(r'^(\d+) (.+?)(?: \(([^)]*)\))?(?:: .*)?$', item.strip())
        if m and int(m[1]) == cur:
            return m[2], [k.strip() for k in (m[3] or '').split(',') if k.strip()]
    return '', []


def fit(cands, k):
    """후보 틀을 차례로 넣어 40자 안인 첫 문장. 모두 넘으면 마지막 틀에 맞게 제목을 낱말 경계에서 줄인다."""
    for t in cands:
        s = t.format(k=k)
        if len(s) <= MAX_LEN:
            return s
    t = cands[-1]; room = MAX_LEN - len(t.format(k=''))
    words, kk = k.split(), ''
    for w in words:
        if len((kk + ' ' + w).strip()) > room:
            break
        kk = (kk + ' ' + w).strip()
    return t.format(k=kk or k[:room])


def make_say(user, act, n=0):
    title, kws = agenda_info(user)
    k = title or (kws[0] if kws else '안건')
    if act == 'new_agenda':
        return fit(NEW_AGENDA + SHORT, k)
    i = n % len(RETURN)
    return fit(RETURN[i:] + RETURN[:i] + SHORT, k)


def cmd_fill(pred, inputs, out):
    users = {json.loads(l)['id']: json.loads(l)['user'] for l in io.open(inputs, encoding='utf-8')}
    used = {}
    with io.open(out, 'w', encoding='utf-8') as f:
        for l in io.open(pred, encoding='utf-8'):
            r = json.loads(l)
            o = json.loads(r['raw'])
            if o.get('act') in ('return', 'new_agenda'):
                conv = r['id'].rsplit(':', 1)[0]
                o['say'] = make_say(users[r['id']], o['act'], used.get(conv, 0))
                used[conv] = used.get(conv, 0) + 1
                r['raw'] = json.dumps(o, ensure_ascii=False, separators=(',', ':'))
                r['say_from'] = 'template'
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'→ {out}')


if __name__ == '__main__':
    if sys.argv[1] == 'fill':
        cmd_fill(*sys.argv[2:5])
