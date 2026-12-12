# -*- coding: utf-8 -*-
"""Qwen `say` 정답 만들기와 학습 형식 묶기 (문서/16 §4·§6, D-104).

  python3 training/qwen_lora/say_data.py batches dev train [--missing]   return 시점만 묶음 파일로 (--missing: say가 아직 없는 것만)
  python3 training/qwen_lora/say_data.py ingest <journal.jsonl>  워크플로 기록(구조화 출력)에서 {id, say}를 모은다 → _say/says.jsonl
  python3 training/qwen_lora/say_data.py check [세트…]           §4 규칙 검사 → 떨어진 것 목록 (기본 train dev)
  python3 training/qwen_lora/say_data.py sft [세트…]             Qwen 학습 형식 → sft_<세트>.jsonl

검사 (문서/16 §4): 40자 이내 · 현재 안건 핵심어(제목 낱말 또는 키워드) 포함 · 회의 속 호칭(이름+님/씨/아/야/선배…) 없음 ·
  최근 잡담 낱말을 옮기지 않음(안건에 없는 2글자 이상 낱말이 최근 4턴과 겹치면 걸림, 일반어 제외) · 탓하는 표현 없음
"""
import io, json, os, re, sys, collections

D = '데이터/qwen_v01'
SAYD = f'{D}/_say'
SYSTEM = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'app', 'detection', 'qwen_system_v01.txt')   # 서비스와 같은 프롬프트
BATCH = 40
GENERIC = set('얘기 이야기 잠깐 잠시 다시 우리 오늘 지금 이제 그럼 그건 이건 저희 회의 안건 정리 결정 마저 먼저 계속 주제 시간 돌아가 돌아가요 돌아갈까요 볼까요 해볼까요 이어서 이어 가요 넘어가 한번 조금 살짝 옆으로 샜네요 샜어요 흘렀네요 벗어났네요 다들 같이 여러분 해요 이따 각자 따로 다른 이번 나중 다음 마무리 재미있는 흥미로운 즐거운 좋은 다른얘기 딴얘기 그얘기 얘기는 하고 하기로 기로 접어 두고 듣기로 끝내 정해 정할까요 이어가 이어갈까요 마칠까요'.split())
BLAME = re.compile(r'집중하세요|집중 좀|딴소리|떠들|그만하|왜 자꾸|정신 차|산만')
JOSA = ('으로', '에서', '부터', '까지', '처럼', '이랑', '하고', '은', '는', '이', '가', '을', '를', '도', '로', '에', '와', '과', '만', '요')


def stem(w):
    for j in JOSA:
        if w.endswith(j) and len(w) - len(j) >= 2:
            return w[:-len(j)]
    return w


CALL = re.compile(r'([가-힣]{2,3})(?:님|씨|선배|형|누나|언니|오빠|선생님|아|야)(?=[\s,.!?]|$)')


def load(path):
    return [json.loads(l) for l in io.open(path, encoding='utf-8')] if os.path.exists(path) else []


def agenda_of(r):
    """fixed의 [안건] 줄에서 현재 안건의 제목과 키워드."""
    line = r['fixed'].split('[안건] ', 1)[1]
    for item in line.split(' / '):
        m = re.match(r'^(\d+) (.+?)(?: \(([^)]*)\))?$', item.strip())
        if m and int(m[1]) == r['cur_agenda']:
            return m[2], [k.strip() for k in (m[3] or '').split(',') if k.strip()]
    return '', []


def cmd_batches(which, missing_only=False):
    have = {r['id'] for r in load(f'{SAYD}/says.jsonl')} if missing_only else set()
    seen = set()
    rows = []
    for w in which:
        for r in load(f'{D}/{w}.jsonl'):
            if r['gold']['act'] == 'return' and r['id'] not in have and r['id'] not in seen:
                rows.append(r); seen.add(r['id'])
    os.makedirs(SAYD, exist_ok=True)
    for f in os.listdir(SAYD):
        if f.startswith('batch_'):
            os.remove(f'{SAYD}/{f}')
    items = []
    for r in rows:
        title, kw = agenda_of(r)
        talk = r['var'].split('[최근 대화]\n', 1)[1]
        items.append({'id': r['id'], '현재안건': title, '키워드': kw, '최근대화': talk})
    n = 0
    for i in range(0, len(items), BATCH):
        with io.open(f'{SAYD}/batch_{n:02d}.jsonl', 'w', encoding='utf-8') as f:
            for it in items[i:i + BATCH]:
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
        n += 1
    print(f'return 시점 {len(items)}개 → 묶음 {n}개 ({BATCH}개씩) {SAYD}/batch_NN.jsonl')


def cmd_ingest(journal):
    got = {}
    for l in io.open(journal, encoding='utf-8'):
        r = json.loads(l)
        if r.get('type') != 'result':
            continue
        v = r.get('result')
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except Exception:
                continue
        for it in (v or {}).get('items', []) if isinstance(v, dict) else []:
            if it.get('id') and it.get('say'):
                got[it['id']] = it['say'].strip()
    old = {r['id']: r['say'] for r in load(f'{SAYD}/says.jsonl')}
    old.update(got)
    with io.open(f'{SAYD}/says.jsonl', 'w', encoding='utf-8') as f:
        for k, v in sorted(old.items()):
            f.write(json.dumps({'id': k, 'say': v}, ensure_ascii=False) + '\n')
    print(f'이번 기록에서 {len(got)}개 · 모두 {len(old)}개 → {SAYD}/says.jsonl')


def problems(r, say):
    title, kw = agenda_of(r)
    p = []
    if len(say) > 40:
        p.append(f'{len(say)}자')
    cores = [w for w in re.findall(r'[가-힣A-Za-z0-9]{2,}', title)] + kw
    if not any(c[:2] in say for c in cores if len(c) >= 2):
        p.append('안건 핵심어 없음')
    talk = r['var'].split('[최근 대화]\n', 1)[1]
    names = {m for m in CALL.findall(talk)} - GENERIC
    if any(n in say for n in names):
        p.append('호칭/이름')
    agenda_words = {stem(w) for w in re.findall(r'[가-힣]{2,}', title + ' ' + ' '.join(kw))}
    lines = talk.split('\n')
    drift = {stem(w) for w in re.findall(r'[가-힣]{2,}', '\n'.join(lines[-4:]))}
    before = {stem(w) for w in re.findall(r'[가-힣]{2,}', '\n'.join(lines[:-4]))}     # 이탈 전 안건 대화에 나온 말은 괜찮다
    leak = [w for w in (stem(x) for x in re.findall(r'[가-힣]{2,}', say))
            if len(w) >= 2 and w in drift and w not in before and w not in agenda_words and w not in GENERIC
            and not any(w[:2] == a[:2] for a in agenda_words)]
    if leak:                       # 경고만 — 화제 이름("점심 얘기는 이따")은 §4가 허용하고, 휴리스틱이 거칠다
        p.append('경고 잡담 낱말: ' + ','.join(leak[:3]))
    if BLAME.search(say):
        p.append('탓하는 표현')
    return p


def cmd_check(verbose=True, names=('train', 'dev')):
    rows = {r['id']: r for w in names for r in load(f'{D}/{w}.jsonl') if r['gold']['act'] == 'return'}
    says = {r['id']: r['say'] for r in load(f'{SAYD}/says.jsonl')}
    bad, warn, miss = {}, {}, [i for i in rows if i not in says]
    for i, s in says.items():
        if i in rows:
            pr = problems(rows[i], s)
            hard = [x for x in pr if not x.startswith('경고')]
            if hard:
                bad[i] = hard
            elif pr:
                warn[i] = pr
    c = collections.Counter(x.split(':')[0] for v in bad.values() for x in v)
    print(f'return 시점 {len(rows)} · say {len(says)} · 없음 {len(miss)} · 검사 통과 {len(says) - len(bad)} ({(len(says) - len(bad)) / max(1, len(says)):.1%}) · 경고만 {len(warn)}')
    print('  걸린 이유: ' + ', '.join(f'{k} {v}' for k, v in c.most_common()))
    if verbose:
        for i, v in list(bad.items())[:12]:
            print(f'   {i}  「{says[i]}」  {v}')
    json.dump({'bad': bad, 'warn': warn, 'missing': miss}, io.open(f'{SAYD}/_검사.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return bad, miss


def cmd_sft(names=('train', 'dev')):
    system = io.open(SYSTEM, encoding='utf-8').read().strip()
    says = {r['id']: r['say'] for r in load(f'{SAYD}/says.jsonl')}
    bad, _ = cmd_check(verbose=False, names=names)
    for w in names:
        n, drop = 0, 0
        with io.open(f'{D}/sft_{w}.jsonl', 'w', encoding='utf-8') as f:
            for r in load(f'{D}/{w}.jsonl'):
                g = dict(r['gold'])
                out = {'read': g['read']}
                if 'agenda' in g:
                    out['agenda'] = g['agenda']
                out['act'] = g['act']
                if g['act'] == 'return':
                    if r['id'] not in says or r['id'] in bad:
                        drop += 1; continue
                    out['say'] = says[r['id']]
                msg = [{'role': 'system', 'content': system},
                       {'role': 'user', 'content': r['fixed'] + '\n' + r['var']},
                       {'role': 'assistant', 'content': json.dumps(out, ensure_ascii=False, separators=(',', ':'))}]
                f.write(json.dumps({'id': r['id'], 'messages': msg}, ensure_ascii=False) + '\n')
                n += 1
        print(f'sft_{w}.jsonl: {n}개 (say 없거나 검사 탈락으로 뺀 return {drop}개)')


def main():
    c = sys.argv[1]
    args = [x for x in sys.argv[2:] if not x.startswith('--')]
    if c == 'batches':
        cmd_batches(args or ['dev', 'train'], missing_only='--missing' in sys.argv)
    elif c == 'ingest':
        cmd_ingest(args[0])
    elif c == 'check':
        cmd_check(names=tuple(args) or ('train', 'dev'))
    elif c == 'sft':
        cmd_sft(names=tuple(args) or ('train', 'dev'))


if __name__ == '__main__':
    main()
