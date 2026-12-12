# -*- coding: utf-8 -*-
"""561건 본생성. 중단되면 다시 돌려도 이미 만든 건 건너뛴다.

  python3 data_pipeline/generation/run_all.py            # 전량
  python3 data_pipeline/generation/run_all.py --limit 50  # 이번에 50건만 추가로
"""
import io, os, re, sys, json, time, random, threading, collections, statistics
import concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_prompt_input import load, build, PARTICIPANT, NOTE
from generate import prompt_template, call

OUT    = '데이터/생성회의/본생성'
LOG    = f'{OUT}/_지표.jsonl'
WORKERS = int(os.environ.get('WORKERS', '8'))
RUN     = int(os.environ.get('RUN', '0'))
LIMIT   = None
if '--limit' in sys.argv: LIMIT = int(sys.argv[sys.argv.index('--limit') + 1])

# 프롬프트는 이 표현을 '미끄러짐' 전환에서만 금지한다. 안건 안의 순서 얘기
# ("그다음은 납품 받고 나서요")나 다른 안건을 가리키는 말("그게 다음 안건이에요")은
# 위반이 아니다. 전량 생성에서는 일단 전부 세어 두고 사람이 맥락을 보고 판정한다.
BAN = ['다음 건','다음 안건','그 외에 또','그다음은','넘어가죠','다음으로',
       '얘기 좀 해도 될까요']
lock = threading.Lock()
done = 0

def metrics(mid, area, kind, text, usage, tr):
    turns = [l for l in text.split('\n') if re.match(r'^[A-E]: ', l)]
    body  = [l.split(': ', 1)[1] for l in turns]
    # 파일럿에서 배운 것: "네." 같은 한 단어 응답은 중복이 아니다
    long_body = [s for s in body if len(s) > 6]
    # 금지 표현은 전환 지점에서만 문제다. 전량에서는 일단 전부 세고 나중에 본다
    return {
        'conv': mid, 'area': area, 'kind': kind,
        'turns': len(turns), 'agenda': len(re.findall(r'^\d+\.', text, re.M)),
        'spk': len({l[0] for l in turns}),
        'req_tr': len(tr), 'req_kinds': dict(collections.Counter(t['kind'] for t in tr)),
        'dup': len(long_body) - len(set(long_body)),
        'ban': [b for l in body for b in BAN if b in l],
        'paren': sum(1 for l in body if re.search(r'[(（][^)）]{1,12}[)）]', l)),
        'med_len': statistics.median([len(x) for x in body]) if body else 0,
        'in': usage.get('input_tokens', 0), 'out': usage.get('output_tokens', 0)}

def one(mid, cache, cards, total):
    global done
    block, (area, kind) = build(mid, cache, cards, run=RUN)
    note = NOTE[kind]
    full = (prompt_template().replace('{회의 성격}', note)
            .replace('{참가자 설정}', PARTICIPANT[kind])
            .replace('(여기에 재료 블록을 붙여 넣는다)', block)
            + f'\n\n회의 영역: {area}')
    text = usage = None
    for attempt in range(5):
        try:
            text, usage, stop = call(full)
        except Exception as e:
            msg = str(e)
            # 429(한도)·5xx(과부하)는 기다렸다 다시. 그 밖은 바로 포기
            if attempt < 4 and re.search(r'HTTP (429|5\d\d)', msg):
                time.sleep((2 ** attempt) * 3 + random.random() * 2); continue
            with lock:
                done += 1
                print(f'  [{done}/{total}] {mid} 실패: {msg[:80]}', flush=True)
            return None
        # 버리고 다시 받아야 하는 두 경우
        #   (1) 회의록을 두세 번 반복해 씀 (50건 중 2건)
        #   (2) max_tokens에 걸려 문장 중간에서 잘림 (140건 중 1건)
        bad = None
        if text.count('[회의록]') != 1 or text.count('[안건]') != 1:
            bad = f"회의록 블록 {text.count('[회의록]')}개"
        elif stop == 'max_tokens':
            bad = f"상한에 걸려 잘림 (출력 {usage.get('output_tokens')})"
        if bad is None:
            break
        with lock:
            print(f'  (재시도 {attempt+1}) {mid} {bad}', flush=True)
        text = None
    if text is None:
        with lock:
            done += 1
            print(f'  [{done}/{total}] {mid} 실패: 블록 반복이 가시지 않음', flush=True)
        return None
    io.open(f'{OUT}/{mid}.txt', 'w', encoding='utf-8').write(text)
    m = metrics(mid, area, kind, text, usage, cards[mid]['transitions'])
    with lock:
        done += 1
        io.open(LOG, 'a', encoding='utf-8').write(json.dumps(m, ensure_ascii=False) + '\n')
        flag = ''
        if m['ban']:   flag += f" ⚠금지{m['ban']}"
        if m['paren']: flag += f" ⚠괄호{m['paren']}"
        if m['dup']:   flag += f" ⚠중복{m['dup']}"
        print(f"  [{done}/{total}] {mid} {m['kind']} 「{m['area']}」 "
              f"턴{m['turns']} 안건{m['agenda']} 화자{m['spk']}{flag}", flush=True)
    return m

def main():
    cache, cards = load()
    todo = [m for m in sorted(cards) if not os.path.exists(f'{OUT}/{m}.txt')]
    if LIMIT: todo = todo[:LIMIT]
    have = len(cards) - len([m for m in sorted(cards) if not os.path.exists(f'{OUT}/{m}.txt')])
    print(f'재료 {len(cards)}건 / 이미 있음 {have}건 / 이번에 생성 {len(todo)}건 '
          f'(병렬 {WORKERS})', flush=True)
    if not todo: print('생성할 것이 없다'); return
    t0 = time.time()
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        res = [f.result() for f in
               [ex.submit(one, m, cache, cards, len(todo)) for m in todo]]
    ok = [r for r in res if r]
    dt = time.time() - t0
    print(f'\n══ {len(ok)}/{len(todo)} 성공 · {dt/60:.1f}분 ══')
    if not ok: return
    t = [r['turns'] for r in ok]; a = [r['agenda'] for r in ok]
    ti = sum(r['in'] for r in ok); to = sum(r['out'] for r in ok)
    print(f"  턴   중위 {statistics.median(t):.0f} · 범위 {min(t)}~{max(t)}")
    print(f"  안건 중위 {statistics.median(a):.0f} · 범위 {min(a)}~{max(a)}")
    print(f"  화자 {dict(sorted(collections.Counter(r['spk'] for r in ok).items()))}")
    print(f"  금지 {sum(1 for r in ok if r['ban'])}건 · 괄호 {sum(1 for r in ok if r['paren'])}건 "
          f"· 중복 {sum(1 for r in ok if r['dup'])}건")
    print(f"  비용 ${ti/1e6*2 + to/1e6*10:.2f}  (입력 {ti:,} / 출력 {to:,})")
    print(f"  누적 파일 {len([f for f in os.listdir(OUT) if f.endswith('.txt')])}건")

main()
