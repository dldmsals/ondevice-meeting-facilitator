# -*- coding: utf-8 -*-
"""재료 N개로 파일럿 생성 + 품질 점검."""
import io, os, re, sys, json, time, collections, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_prompt_input import load, build, PARTICIPANT, NOTE
from generate import prompt_template, call

N   = int(sys.argv[1]) if len(sys.argv) > 1 else 10
RUN = int(os.environ.get('RUN', '0'))
OUT = '데이터/생성회의/파일럿'
os.makedirs(OUT, exist_ok=True)

BAN = ['다음 건','다음 안건','그 외에 또','그다음은','넘어가죠','다음으로','얘기 좀 해도','얘기를 하죠']
cache, cards = load()
ids = sorted(cards)[:N]
rows = []
for i, mid in enumerate(ids, 1):
    block, (area, kind) = build(mid, cache, cards, run=RUN)
    note = NOTE[kind]
    full = (prompt_template().replace('{회의 성격}', note)
            .replace('{참가자 설정}', PARTICIPANT[kind])
            .replace('(여기에 재료 블록을 붙여 넣는다)', block)
            + f'\n\n회의 영역: {area}')
    try:
        text, usage, _ = call(full)
    except Exception as e:
        print(f'  [{i}/{N}] {mid} 실패: {str(e)[:90]}'); continue
    io.open(f'{OUT}/{mid}.txt', 'w', encoding='utf-8').write(text)
    turns = [l for l in text.split('\n') if re.match(r'^[A-E]:', l)]
    body  = [l.split(': ',1)[1] for l in turns if ': ' in l]
    ag    = len(re.findall(r'^\d+\.', text, re.M))
    rows.append({
        'conv': mid, 'area': area, 'kind': kind, 'turns': len(turns), 'agenda': ag,
        'spk': len({l[0] for l in turns}),
        'dup': len(body) - len(set(body)),
        'ban': sum(1 for l in body for b in BAN if b in l),
        'paren': sum(1 for l in body if re.search(r'[(（][^)）]{1,12}[)）]', l)),
        'med_len': statistics.median([len(x) for x in body]) if body else 0,
        'in': usage.get('input_tokens', 0), 'out': usage.get('output_tokens', 0)})
    print(f"  [{i}/{N}] {mid} {kind} 「{area}」 턴{len(turns)} 안건{ag} "
          f"중복{rows[-1]['dup']} 금지{rows[-1]['ban']} 괄호{rows[-1]['paren']}")
    time.sleep(1)

json.dump(rows, io.open(f'{OUT}/_요약.json','w',encoding='utf-8'), ensure_ascii=False, indent=1)
print('\n══ 파일럿 요약 ══')
t=[r['turns'] for r in rows]; a=[r['agenda'] for r in rows]
print(f"  생성 성공 {len(rows)}/{N}")
print(f"  턴    중위 {statistics.median(t):.0f} · 범위 {min(t)}~{max(t)}")
print(f"  안건  중위 {statistics.median(a):.0f} · 범위 {min(a)}~{max(a)}")
print(f"  화자  {dict(collections.Counter(r['spk'] for r in rows))}")
print(f"  발화 길이 중위 {statistics.median([r['med_len'] for r in rows]):.0f}자")
print(f"  문장 중복 {sum(r['dup'] for r in rows)}건 · 금지 표현 {sum(r['ban'] for r in rows)}건 "
      f"· 괄호 지시문 {sum(r['paren'] for r in rows)}건")
ti=sum(r['in'] for r in rows); to=sum(r['out'] for r in rows)
print(f"  토큰  입력 {ti:,} · 출력 {to:,}  → 건당 입력 {ti//len(rows):,} 출력 {to//len(rows):,}")
print(f"  비용  약 ${ti/1e6*2 + to/1e6*10:.2f} (일반)  /  ${ti/1e6*1 + to/1e6*5:.2f} (Batch)")
print(f"  영역  {collections.Counter(r['kind'] for r in rows)}")
