# -*- coding: utf-8 -*-
"""사교 보충 회의 생성 (D-095). 561건 본생성(run_all.py)과 같은 프롬프트에 사교 지시만 더한다.

  python3 data_pipeline/generation/run_social.py --dry        고른 재료와 프롬프트 하나만 만들어 본다 (API 안 씀, 비용 0)
  python3 data_pipeline/generation/run_social.py --pilot 3    학습용 쪽에서 3건만 생성 → 눈으로 확인
  python3 data_pipeline/generation/run_social.py              나머지 전부 (이미 만든 건 건너뛴다)

프롬프트  문서/13 `## 프롬프트`(561건과 같음)의 `**말투**` 바로 앞에 `## 사교 보충 지시` 인용 부분을 끼운다.
          `## 프롬프트` 자체는 고치지 않는다.
재료      같은 재료 카드에서 나온 회의가 학습과 시험으로 갈리지 않게 고른다.
            label  8건 — 사람 라벨 28건(데이터/라벨링_구간/_표본.json)의 카드에서. 원래 회의와 같은 dev/test로 간다
            train 22건 — 나머지 533장에서. LLM 라벨링을 거쳐 학습에 쓴다
          둘 다 RUN=1 (같은 카드의 다른 변형 — 영역과 OTHER 재료가 달라진다).
출력      데이터/생성회의/사교보충/{카드}_s1.txt, _지표.jsonl (purpose·split 포함 → make_segment_pack.py --extra가 읽는다)
API 키는 환경변수 ANTHROPIC_API_KEY로만 받는다 (generate.call 그대로, 파일에 저장하지 않는다).
"""
import argparse, io, os, re, sys, json, time, random, threading, collections, statistics
import concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_prompt_input import load, build, PARTICIPANT, NOTE
from generate import prompt_template, call, MODEL

DOC = '문서/13_회의데이터_생성프롬프트.md'
OUT = '데이터/생성회의/사교보충'
LOG = f'{OUT}/_지표.jsonl'
PACK = '데이터/라벨링_구간/_표본.json'
RUN = 1
SEED = 20261118
N_LABEL, N_TRAIN = 8, 22
MAX_TOKENS = 16000            # 80턴 안팎으로 늘어나 본생성(12000)보다 넉넉히
WORKERS = int(os.environ.get('WORKERS', '4'))
PRICE_IN, PRICE_OUT = 2.0, 10.0   # claude-sonnet-5-5, 백만 토큰당 달러

# 사교 턴을 대략 세는 표현 (확인용 어림값 — 판정은 사람이 읽고 한다)
SOCIAL = re.compile(r'고생(하셨|했|많)|수고(하셨|했|많)|고마(워|웠|운|와)|감사(해|했|합)|잘하(셨|더라|시던)|멋(지|있)'
                    r'|대단하|축하|죄송|미안|괜찮으세요|나으셨|좀 어때|잘 지내|오랜만|반가워|반갑|ㅋㅋ|하하|웃기|농담')
lock = threading.Lock()
done = 0


def social_section():
    s = io.open(DOC, encoding='utf-8').read()
    body = s.split('## 사교 보충 지시', 1)[1].split('\n## ', 1)[0]
    out = []
    for ln in body.split('\n'):
        if ln.startswith('> '):
            out.append(ln[2:])
        elif ln.strip() == '>':
            out.append('')
    return '\n'.join(out).strip()


def template():
    t, s, key = prompt_template(), social_section(), '**말투**'
    assert t.count(key) == 1, '문서/13 `## 프롬프트`에서 **말투** 절을 찾지 못했다'
    assert s.startswith('**사교'), '문서/13 `## 사교 보충 지시`의 인용 부분을 읽지 못했다'
    return t.replace(key, s + '\n\n' + key)


def pick(cards):
    human = {m['conv']: m['split'] for m in json.load(io.open(PACK, encoding='utf-8'))['meetings']}
    rnd = random.Random(SEED)
    dev = sorted(c for c, sp in human.items() if sp == 'dev')
    test = sorted(c for c, sp in human.items() if sp == 'test')
    n_dev = round(N_LABEL * len(dev) / len(human))
    lab = [(c, 'dev') for c in rnd.sample(dev, n_dev)] + [(c, 'test') for c in rnd.sample(test, N_LABEL - n_dev)]
    rest = sorted(c for c in cards if c not in human)
    tr = [(c, 'train') for c in rnd.sample(rest, N_TRAIN)]
    return [{'src': c, 'id': f'{c}_s{RUN}', 'purpose': 'train' if sp == 'train' else 'label', 'split': sp}
            for c, sp in tr + lab]                        # 학습용을 앞에 — --pilot은 학습용에서 뽑는다


def full_prompt(it, cache, cards, tpl):
    block, (area, kind) = build(it['src'], cache, cards, run=RUN)
    full = (tpl.replace('{회의 성격}', NOTE[kind]).replace('{참가자 설정}', PARTICIPANT[kind])
            .replace('(여기에 재료 블록을 붙여 넣는다)', block) + f'\n\n회의 영역: {area}')
    return full, area, kind


def metrics(it, area, kind, text, usage):
    turns = [l for l in text.split('\n') if re.match(r'^[A-E]: ', l)]
    soc = [l for l in turns if SOCIAL.search(l)]
    late = sum(1 for l in turns if re.search(r'늦어서|늦었', l) and re.search(r'죄송|미안', l))
    return {'conv': it['id'], 'src': it['src'], 'purpose': it['purpose'], 'split': it['split'],
            'area': area, 'kind': kind, 'turns': len(turns),
            'agenda': len(re.findall(r'^\d+\.', text, re.M)), 'spk': len({l[0] for l in turns}),
            'social_turns': len(soc), 'late_apology': late,
            'in': usage.get('input_tokens', 0), 'out': usage.get('output_tokens', 0), 'model': MODEL}


def check(text):
    """본생성과 같은 결함 + 하위 에이전트가 덧붙이기 쉬운 군말을 잡는다. 문제가 없으면 None."""
    if text.count('[회의록]') != 1 or text.count('[안건]') != 1:
        return f"회의록 블록 {text.count('[회의록]')}개 · 안건 블록 {text.count('[안건]')}개"
    body = text.split('[회의록]', 1)[1]
    turns = [l for l in body.split('\n') if re.match(r'^[A-E]: ', l)]
    stray = [l for l in body.split('\n') if l.strip() and not re.match(r'^[A-E]: ', l)]
    n_ag = len(re.findall(r'^\d+\.', text.split('[회의록]', 1)[0], re.M))
    if stray:
        return f'회의록 안에 발언이 아닌 줄 {len(stray)}개 (예: {stray[0][:40]!r})'
    if not 3 <= n_ag <= 5:
        return f'안건 {n_ag}개'
    if len(turns) < 50:
        return f'턴 {len(turns)}개 (너무 짧음)'
    if not re.search(r'[.?!…~)"」요다죠네까]\s*$', turns[-1]):
        return f'마지막 턴이 끊긴 것 같음: {turns[-1][-30:]!r}'
    return None


def ingest(runner):
    """하위 에이전트가 _prompts/<id>.txt를 읽고 <OUT>/<id>.txt에 쓴 회의를 검사해 _지표.jsonl에 올린다."""
    man = {m['id']: m for m in json.load(io.open(f'{OUT}/_prompts/_목록.json', encoding='utf-8'))}
    logged = {json.loads(l)['conv'] for l in io.open(LOG, encoding='utf-8')} if os.path.exists(LOG) else set()
    ok, bad, wait = [], [], []
    for id_, m in man.items():
        p = f'{OUT}/{id_}.txt'
        if id_ in logged:
            continue
        if not os.path.exists(p):
            wait.append(id_); continue
        text = io.open(p, encoding='utf-8').read()
        prob = check(text)
        spk = len({l[0] for l in text.split('\n') if re.match(r'^[A-E]: ', l)})
        want = {'사내': 5, '학생': 4, '교직원': 5, '가정': 4}[m['kind']]
        if not prob and spk != want:                     # 11-19: 앞 회의의 참가자 설정이 섞인 경우를 잡는다
            prob = f"화자 {spk}명 — {m['kind']} 회의는 {want}명이어야 한다 (다른 회의 설정이 섞였는지 확인)"
        if prob:
            bad.append((id_, prob)); continue
        r = metrics(m, m['area'], m['kind'], text, {})
        r['model'] = runner
        io.open(LOG, 'a', encoding='utf-8').write(json.dumps(r, ensure_ascii=False) + '\n')
        ok.append(r)
        print(f"  ✓ {id_} {m['purpose']}/{m['split']} {m['kind']} 「{m['area']}」 턴{r['turns']} 안건{r['agenda']} "
              f"사교표현 {r['social_turns']}턴" + (f" · 지각사과 {r['late_apology']}" if r['late_apology'] > 1 else ''))
    for id_, prob in bad:
        print(f'  ✗ {id_}: {prob} — 지우고 다시 만들어야 한다')
    print(f'올림 {len(ok)} · 문제 {len(bad)} · 아직 없음 {len(wait)} · 이미 올라감 {len(logged & set(man))}')


def one(it, cache, cards, tpl, total):
    global done
    full, area, kind = full_prompt(it, cache, cards, tpl)
    text = None
    for attempt in range(5):
        try:
            text, usage, stop = call(full, max_tokens=MAX_TOKENS)
        except Exception as e:
            if attempt < 4 and re.search(r'HTTP (429|5\d\d)', str(e)):     # 한도·과부하는 기다렸다 다시
                time.sleep((2 ** attempt) * 3 + random.random() * 2); continue
            with lock:
                done += 1; print(f'  [{done}/{total}] {it["id"]} 실패: {str(e)[:80]}', flush=True)
            return None
        bad = None                                                         # 본생성과 같은 두 가지 결함
        if text.count('[회의록]') != 1 or text.count('[안건]') != 1:
            bad = f"회의록 블록 {text.count('[회의록]')}개"
        elif stop == 'max_tokens':
            bad = f"상한에 걸려 잘림 (출력 {usage.get('output_tokens')})"
        if bad is None:
            break
        with lock:
            print(f'  (재시도 {attempt + 1}) {it["id"]} {bad}', flush=True)
        text = None
    if text is None:
        with lock:
            done += 1; print(f'  [{done}/{total}] {it["id"]} 실패: 결함이 가시지 않음', flush=True)
        return None
    io.open(f'{OUT}/{it["id"]}.txt', 'w', encoding='utf-8').write(text)
    m = metrics(it, area, kind, text, usage)
    with lock:
        done += 1
        io.open(LOG, 'a', encoding='utf-8').write(json.dumps(m, ensure_ascii=False) + '\n')
        print(f"  [{done}/{total}] {it['id']} {it['purpose']}/{it['split']} {kind} 「{area}」 턴{m['turns']} "
              f"안건{m['agenda']} 사교표현 {m['social_turns']}턴" + (f" · 지각사과 {m['late_apology']}" if m['late_apology'] > 1 else ''),
              flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true', help='API를 부르지 않고 고른 재료와 프롬프트 하나만 만든다')
    ap.add_argument('--pilot', type=int, help='학습용 쪽에서 이만큼만 생성')
    ap.add_argument('--export', action='store_true',
                    help='API 대신 Claude Code 하위 에이전트로 만들 때: 30건 프롬프트를 _prompts/에 파일로 쓴다')
    ap.add_argument('--ingest', action='store_true',
                    help='하위 에이전트가 쓴 회의 파일을 검사해 통과한 것만 _지표.jsonl에 올린다')
    ap.add_argument('--runner', default='claude-code-subagent:sonnet', help='--ingest 때 _지표.jsonl에 남길 생성 경로')
    a = ap.parse_args()

    if a.ingest:
        return ingest(a.runner)
    cache, cards = load()
    tpl = template()
    items = pick(cards)
    os.makedirs(OUT, exist_ok=True)
    c = collections.Counter((it['purpose'], it['split']) for it in items)
    print(f'모델 {MODEL} · 재료 {len(items)}건 ' + ' · '.join(f'{p}/{s} {n}' for (p, s), n in sorted(c.items())))

    if a.export:
        d = f'{OUT}/_prompts'
        os.makedirs(d, exist_ok=True)
        man = []
        for it in items:
            full, area, kind = full_prompt(it, cache, cards, tpl)
            io.open(f'{d}/{it["id"]}.txt', 'w', encoding='utf-8').write(full)
            man.append({**it, 'area': area, 'kind': kind})
        json.dump(man, io.open(f'{d}/_목록.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(f'프롬프트 {len(man)}건 → {d}/ (학습용 {sum(m["purpose"] == "train" for m in man)} · 라벨링용 {sum(m["purpose"] == "label" for m in man)})')
        return

    if a.dry:
        full, area, kind = full_prompt(items[0], cache, cards, tpl)
        path = f'{OUT}/_프롬프트_예시.txt'
        io.open(path, 'w', encoding='utf-8').write(full)
        base = len(prompt_template())
        print(f'프롬프트 {len(full):,}자 (기본 지시 {base:,}자 + 사교 지시 {len(tpl) - base:,}자 + 재료) · '
              f'{items[0]["id"]} {kind} 「{area}」 → {path}')
        for it in items:
            print(f"   {it['id']:22s} {it['purpose']:5s} {it['split']}")
        return

    todo = [it for it in items if not os.path.exists(f'{OUT}/{it["id"]}.txt')]
    have = len(items) - len(todo)
    if a.pilot:
        todo = [it for it in todo if it['purpose'] == 'train'][:a.pilot]
    print(f'이미 있음 {have}건 · 이번에 {len(todo)}건 (병렬 {WORKERS})', flush=True)
    if not todo:
        print('생성할 것이 없다'); return
    t0 = time.time()
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        res = [f.result() for f in [ex.submit(one, it, cache, cards, tpl, len(todo)) for it in todo]]
    ok = [r for r in res if r]
    print(f'\n══ {len(ok)}/{len(todo)} 성공 · {(time.time() - t0) / 60:.1f}분 ══')
    if not ok:
        return
    ti, to = sum(r['in'] for r in ok), sum(r['out'] for r in ok)
    print(f"  턴 중위 {statistics.median(r['turns'] for r in ok):.0f} · "
          f"사교 표현 턴 중위 {statistics.median(r['social_turns'] for r in ok):.0f} "
          f"(본생성 표본은 회의당 약 1.6턴) · 지각 사과 2번 이상 {sum(r['late_apology'] > 1 for r in ok)}건")
    print(f'  비용 ${ti / 1e6 * PRICE_IN + to / 1e6 * PRICE_OUT:.2f}  (입력 {ti:,} / 출력 {to:,})')


if __name__ == '__main__':
    main()
