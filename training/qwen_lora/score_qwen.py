# -*- coding: utf-8 -*-
"""Qwen v0.1 평가 — 보드로 보낼 입력(정답 없음)을 만들고, 받아 온 출력을 맥에서 정답으로 채점한다.

  python3 training/qwen_lora/score_qwen.py export                 → 데이터/qwen_v01/board/dev_in.jsonl  {id, system, user} (정답 없음)
  python3 training/qwen_lora/score_qwen.py score <pred.jsonl> [...] [--gold dev_ext]  보드 출력 채점 (정답은 데이터/qwen_v01/<이름>.jsonl — 맥에만 있다)
  python3 training/qwen_lora/score_qwen.py export dev_ext          다른 세트의 입력

지표 (문서/16 §6)
  형식: JSON으로 읽히나, 키·값이 스키마에 맞나
  read: 6갈래 정확도와 혼동표 / act: 정확도, 특히 offtopic→return 재현과 "말하지 말아야 할 때 말한" 비율
  other: 안건 번호까지 맞았나 / say: 문서/16 §4 하드 검사 통과율, 길이 / 시간: 전체·첫 토큰 중위·p90, 입력·출력 토큰
"""
import collections, io, json, os, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import say_data as SD

D = 'data'
DQ = '데이터/qwen_v01'
SYSTEM = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'app', 'detection', 'qwen_system_v01.txt')   # 서비스와 같은 프롬프트
READS = ['agenda', 'other', 'task', 'social', 'offtopic', 'proc']


def export(name='dev'):
    system = io.open(SYSTEM, encoding='utf-8').read().strip()
    rows = SD.load(f'{DQ}/{name}.jsonl')
    rows.sort(key=lambda r: (r['conv'], r['turn']))          # 같은 회의끼리 붙여 고정 앞부분 캐시를 살린다
    os.makedirs(f'{DQ}/board', exist_ok=True)
    with io.open(f'{DQ}/board/{name}_in.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps({'id': r['id'], 'system': system, 'user': r['fixed'] + '\n' + r['var']}, ensure_ascii=False) + '\n')
    print(f'{name} 입력 {len(rows)}개 → {DQ}/board/{name}_in.jsonl (정답 없음)')


def parse(raw):
    try:
        o = json.loads(raw)
    except Exception:
        return None, '읽을 수 없음'
    if o.get('read') not in READS or o.get('act') not in ('leave', 'return', 'switch', 'new_agenda'):
        return o, '값이 목록 밖'
    if (o['act'] in ('return', 'new_agenda')) != bool(o.get('say')):
        return o, 'act·say 짝 안 맞음'
    return o, None


def score(path, name='dev'):
    gold = {r['id']: r for r in SD.load(f'{DQ}/{name}.jsonl')}
    pred = [json.loads(l) for l in io.open(path, encoding='utf-8')]
    n = len(pred); bad_fmt = collections.Counter(); conf = collections.Counter(); act_ok = 0; other_ok = [0, 0]
    ret = [0, 0]; spoke_wrong = [0, 0]; says = []; say_bad = 0
    for p in pred:
        g = gold[p['id']]['gold']
        o, e = parse(p['raw'])
        if e:
            bad_fmt[e] += 1
        if not o or o.get('read') not in READS:
            conf[(g['read'], '형식 오류')] += 1; continue
        conf[(g['read'], o['read'])] += 1
        act_ok += o.get('act') == g['act']
        if g['read'] == 'other':
            other_ok[1] += 1; other_ok[0] += o.get('read') == 'other' and o.get('agenda') == g.get('agenda')
        if g['act'] == 'return':
            ret[1] += 1; ret[0] += o.get('act') == 'return'
        else:
            spoke_wrong[1] += 1; spoke_wrong[0] += o.get('act') in ('return', 'new_agenda')
        if o.get('say'):
            says.append(o['say'])
            say_bad += bool([x for x in SD.problems(gold[p['id']], o['say']) if not x.startswith('경고')])
    rd = sum(v for (a, b), v in conf.items() if a == b)
    tot = [p['total_ms'] / 1000 for p in pred if p.get('total_ms')]
    ttft = [p['ttft_ms'] / 1000 for p in pred if p.get('ttft_ms')]
    q = lambda v, x: sorted(v)[min(len(v) - 1, int(len(v) * x))]
    print(f'\n== {os.path.basename(path)} ({pred[0].get("model")}) · {n}개')
    print(f'  형식 오류 {sum(bad_fmt.values())}' + (f' {dict(bad_fmt)}' if bad_fmt else ''))
    print(f'  read 정확도 {rd / n:.0%} · act 정확도 {act_ok / n:.0%} · 이탈→return 재현 {ret[0]}/{ret[1]} · '
          f'말하지 말아야 할 때 말함 {spoke_wrong[0]}/{spoke_wrong[1]} · 다른 안건 번호까지 {other_ok[0]}/{other_ok[1]}')
    if says:
        print(f'  say {len(says)}개 · 하드 검사 탈락 {say_bad} · 길이 중위 {statistics.median(len(s) for s in says)}자 · 예: 「{says[0]}」')
    if tot and ttft:
        print(f'  시간 전체 중위 {statistics.median(tot):.1f}s p90 {q(tot, .9):.1f}s · 첫 토큰 중위 {statistics.median(ttft):.1f}s · '
              f'입력 토큰 중위 {statistics.median([p["prompt_n"] for p in pred if p.get("prompt_n")] or [0])} · 출력 토큰 중위 {statistics.median([p["predicted_n"] for p in pred if p.get("predicted_n")] or [0])}')
    print('  혼동표 (행 정답, 열 Qwen): ' + ' · '.join(f'{a}→{b} {v}' for (a, b), v in sorted(conf.items()) if a != b))


def main():
    args = sys.argv[2:]
    name = 'dev'
    if '--gold' in args:
        i = args.index('--gold'); name = args[i + 1]; args = args[:i] + args[i + 2:]
    if sys.argv[1] == 'export':
        export(args[0] if args else name)
    else:
        for p in args:
            score(p, name)


if __name__ == '__main__':
    main()
