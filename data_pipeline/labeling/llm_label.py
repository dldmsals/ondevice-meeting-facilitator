# -*- coding: utf-8 -*-
"""LLM 구간 라벨링 (E14, D-073) — 사람과 같은 구간 형식으로 학습용 회의를 라벨링한다.

  python3 data_pipeline/labeling/llm_label.py export dev            dev 평가 회의 프롬프트 → 데이터/라벨링_LLM/E14_dev/_prompts/
  python3 data_pipeline/labeling/llm_label.py export train          학습용 555건 프롬프트 → 데이터/라벨링_LLM/train/_prompts/
  python3 data_pipeline/labeling/llm_label.py score dev sonnet      <모델>/<회의>.out.txt 를 읽어 사람 라벨과 비교
  python3 data_pipeline/labeling/llm_label.py score dev sonnet --diff   갈린 곳을 턴 본문과 함께 보여 준다
  python3 data_pipeline/labeling/llm_label.py collect train sonnet  LLM 라벨을 묶음 형식(.md)으로 써서 collect_segments.py --dir 로 창을 만든다

프롬프트 = 문서/15 `## 프롬프트` + 예시 회의 2건(사람 라벨, dev) + 이번 회의.
LLM 답은 <구간> … </구간> 사이의 `턴번호 라벨` 줄. 검사 규칙은 사람 라벨(collect_segments.read)과 같다.

test 회의는 어디에도 넣지 않는다 — export는 dev(예시 제외)와 train만 만든다.
"""
import argparse, collections, glob, io, json, math, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collect_segments as cs
from make_segment_pack import parse as parse_txt, write_meeting

PACK = '데이터/라벨링_구간'
DOC = '문서/15_LLM_라벨링_프롬프트.md'
OUT = '데이터/라벨링_LLM'
GEN = '데이터/생성회의/본생성'
SOCIAL = '데이터/생성회의/사교보충'
EXAMPLES = ['SDSC2300002112', 'SDSC2300001919_s1']        # E14 README §3 — 바꾸면 dev 점수를 다시 잰다
SETDIR = {'dev': f'{OUT}/E14_dev', 'train': f'{OUT}/train'}


# ---------- 프롬프트 ----------

def prompt_head():
    s = io.open(DOC, encoding='utf-8').read()
    body = s.split('\n## 프롬프트', 1)[1].split('\n## 예시 회의 형식', 1)[0]
    out = []
    for ln in body.split('\n'):
        if ln.startswith('> '):
            out.append(ln[2:])
        elif ln.strip() == '>':
            out.append('')
    return '\n'.join(out).strip()


def meeting_block(title, agenda, turns):
    L = [f'제목: {title}', '안건:'] + agenda + ['턴:'] + [f'{i:>3}  {u}' for i, u in enumerate(turns, 1)]
    return '\n'.join(L)


def pack_meeting(conv):
    """묶음 파일에서 (제목, 안건, 턴, 사람 구간)."""
    path = f'{PACK}/{conv}.md'
    t = io.open(path, encoding='utf-8').read()
    title = t.split('\n', 1)[0].split(' — ', 1)[1].strip()
    info, segs, errs, _ = cs.read(path)
    agenda = [l for l in t.split('\n## 회의', 1)[0].split('\n') if re.match(r'^\d+\. ', l)]
    turns = [u for u in info['turns']]
    return title, agenda, turns, (segs if not errs else [])


def seg_lines(segs):
    return '\n'.join(f"{s['start']} {s['raw']}" + (f" # {s['memo']}" if s.get('memo') and s['raw'] == '?' else '') for s in segs)


def prefix():
    """매번 같은 앞부분 (API에서는 여기 끝에 캐시 지점)."""
    parts = [prompt_head()]
    for i, conv in enumerate(EXAMPLES, 1):
        title, agenda, turns, segs = pack_meeting(conv)
        if not segs:
            raise SystemExit(f'예시 회의 {conv}에 사람 라벨이 없다')
        parts.append(f'## 예시 {i}\n{meeting_block(title, agenda, turns)}\n정답:\n<구간>\n{seg_lines(segs)}\n</구간>')
    return '\n\n'.join(parts)


def target(title, agenda, turns):
    return f'## 이번 회의\n{meeting_block(title, agenda, turns)}\n(마지막 턴 번호: {len(turns)})'


# ---------- 대상 회의 ----------

def manifest():
    return {m['conv']: m for m in json.load(io.open(f'{PACK}/_표본.json', encoding='utf-8'))['meetings']}


def dev_set():
    man = manifest()
    return [c for c, m in sorted(man.items()) if m['split'] == 'dev' and c not in EXAMPLES]


def train_set():
    """본생성 중 사람 묶음에 없는 것 + 사교 보충 중 purpose=train."""
    man = manifest()
    out = [(c[:-4], GEN) for c in sorted(os.listdir(GEN)) if c.endswith('.txt') and not c.startswith('_') and c[:-4] not in man]
    for l in io.open(f'{SOCIAL}/_지표.jsonl', encoding='utf-8'):
        r = json.loads(l)
        if r.get('purpose') == 'train' and r['conv'] not in man:
            out.append((r['conv'], SOCIAL))
    return out


def load_target(conv, src):
    if src == PACK:
        title, agenda, turns, _ = pack_meeting(conv)
    else:
        title, agenda, turns = parse_txt(f'{src}/{conv}.txt')
    return title, agenda, turns


def items(which):
    if which == 'dev':
        return [(c, PACK) for c in dev_set()]
    return train_set()


# ---------- LLM 답 읽기 ----------

def parse_answer(text, n_turns, n_agenda):
    """(구간, 오류, 알림). 규칙은 collect_segments.read와 같다."""
    m = re.search(r'<구간>(.*?)</구간>', text, re.S)
    if not m:
        return [], ['<구간> … </구간> 블록이 없다'], []
    segs, errs, notes = [], [], []
    for raw_line in m[1].split('\n'):
        s = raw_line.strip().strip('`')
        if not s or s.startswith('#'):
            continue
        mm = cs.LINE.match(s)
        if not mm:
            errs.append(f'읽을 수 없는 줄 「{s}」'); continue
        start, lab, memo = int(mm[1]), mm[2], (mm[3] or '').strip()
        if not (lab in cs.WORDS or (lab.isdigit() and 1 <= int(lab) <= n_agenda)):
            errs.append(f'{start}번 턴: 라벨 「{lab}」'); continue
        if not 1 <= start <= n_turns:
            errs.append(f'{start}번 턴: 범위 밖 (1~{n_turns})'); continue
        if segs and start <= segs[-1]['start']:
            errs.append(f'{start}번 턴: 앞 줄보다 커야 한다'); continue
        if segs and lab == segs[-1]['raw']:
            notes.append(f'{start}번 턴: 같은 라벨 「{lab}」 연속 — 합쳤다'); continue
        segs.append({'start': start, 'raw': lab, 'memo': memo})
    if segs and segs[0]['start'] != 1:
        errs.append(f'첫 줄이 {segs[0]["start"]}번 턴'); segs = []
    if not segs and not errs:
        errs.append('구간이 비어 있다')
    for i, sg in enumerate(segs):
        sg['end'] = segs[i + 1]['start'] - 1 if i + 1 < len(segs) else n_turns
    return segs, errs, notes


def turn_view(info, segs):
    """턴마다 (원 라벨, 5갈래, ce_gold). 창 라벨 계산(collect_segments.windows)과 같다."""
    raw, pos, ln, agenda_at = cs.per_turn(info, segs)
    out = []
    for end in range(1, info['n_turns'] + 1):
        lab = cs.label4(raw[end], agenda_at[end - 1])
        out.append((raw[end], lab, None if lab is None else int(lab in ('안건 안', '진행'))))
    return out


# ---------- 점수 ----------

def kappa(pairs):
    n = len(pairs)
    if not n:
        return float('nan')
    po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def prf(pairs, pos=0):
    tp = sum(h == pos and l == pos for h, l in pairs)
    fp = sum(h != pos and l == pos for h, l in pairs)
    fn = sum(h == pos and l != pos for h, l in pairs)
    p = tp / (tp + fp) if tp + fp else float('nan')
    r = tp / (tp + fn) if tp + fn else float('nan')
    f = 2 * p * r / (p + r) if p + r and not math.isnan(p) and not math.isnan(r) else float('nan')
    return p, r, f


def bound_match(hs, ls, tol=1):
    """사람 경계 중 LLM이 ±tol 안에 찍은 비율(재현), LLM 경계 중 사람과 맞는 비율(정밀)."""
    hs, ls = [s['start'] for s in hs[1:]], [s['start'] for s in ls[1:]]
    rec = sum(any(abs(h - l) <= tol for l in ls) for h in hs) / len(hs) if hs else float('nan')
    pre = sum(any(abs(h - l) <= tol for h in hs) for l in ls) / len(ls) if ls else float('nan')
    return pre, rec


def score(which, model, diff=False):
    d = f'{SETDIR[which]}/{model}'
    cats = ['안건 안', '다른 안건', '사교·관계', '이탈', '진행']
    allp, allc, rows, conf, dist_h, dist_l, bnd = [], [], [], collections.Counter(), collections.Counter(), collections.Counter(), []
    bad, missing = [], []
    for conv, src in items(which):
        title, agenda, turns, hsegs = pack_meeting(conv)
        f = f'{d}/{conv}.out.txt'
        if not hsegs:
            missing.append(f'{conv[-7:]}(사람 라벨 없음)'); continue
        if not os.path.exists(f):
            missing.append(f'{conv[-7:]}(LLM 답 없음)'); continue
        info = {'conv': conv, 'n_turns': len(turns), 'n_agenda': len(agenda), 'turns': turns}
        lsegs, errs, notes = parse_answer(io.open(f, encoding='utf-8').read(), len(turns), len(agenda))
        if errs:
            bad.append((conv, errs)); continue
        hv, lv = turn_view(info, hsegs), turn_view(info, lsegs)
        pairs = [(h[2], l[2]) for h, l in zip(hv, lv) if h[2] is not None and l[2] is not None]
        cpairs = [(h[1], l[1]) for h, l in zip(hv, lv) if h[1] and l[1]]
        allp += pairs; allc += cpairs
        conf.update(cpairs)
        dist_h.update(h[1] for h in hv); dist_l.update(l[1] for l in lv)
        bp, br = bound_match(hsegs, lsegs)
        bnd.append((bp, br))
        rows.append((conv, len(turns), len(hsegs), len(lsegs), kappa(pairs),
                     sum(a == b for a, b in pairs) / len(pairs), prf(pairs)[1], br, bp, notes))
        if diff:
            print(f'\n=== {conv}  (사람 구간 {len(hsegs)} · LLM {len(lsegs)})')
            for i, (h, l) in enumerate(zip(hv, lv), 1):
                if h[1] != l[1]:
                    mark = '★' if h[2] != l[2] else ' '
                    print(f'{mark} {i:>3} 사람 {h[0]:>3}({h[1]}) · LLM {l[0]:>3}({l[1]})  {turns[i - 1][:70]}')
    print(f'\n[{which} · {model}]  회의 {len(rows)}건' + (f' · 빠짐: {", ".join(missing)}' if missing else ''))
    for conv, errs in bad:
        print(f'  형식 오류 {conv}: {"; ".join(errs[:3])}')
    if not rows:
        return
    print(f"\n{'회의':10s} {'턴':>4s} {'구간 사람·LLM':>12s} {'κ':>6s} {'일치':>6s} {'무관재현':>8s} {'경계재현':>8s} {'경계정밀':>8s}")
    for conv, n, nh, nl, k, acc, rec, br, bp, notes in rows:
        print(f'{conv[-7:]:10s} {n:4d} {nh:6d} · {nl:<4d} {k:6.3f} {acc:6.1%} {rec:8.1%} {br:8.1%} {bp:8.1%}' + (f'  (알림 {len(notes)})' if notes else ''))
    p, r, f1 = prf(allp)
    k = kappa(allp)
    acc = sum(a == b for a, b in allp) / len(allp)
    print(f'\n전체 턴 {len(allp)} · ce_gold κ {k:.3f} · 일치 {acc:.1%} · 무관 정밀 {p:.1%} 재현 {r:.1%} F1 {f1:.3f}')
    print(f'5갈래 일치 {sum(a == b for a, b in allc) / len(allc):.1%} (κ {kappa(allc):.3f}) · '
          f'경계(±1턴) 재현 {sum(b[1] for b in bnd) / len(bnd):.1%} 정밀 {sum(b[0] for b in bnd) / len(bnd):.1%}')
    print('\n혼동표 (행 = 사람, 열 = LLM, 턴 수)')
    print(' ' * 10 + ''.join(f'{c:>8s}' for c in cats))
    for a in cats:
        print(f'{a:10s}' + ''.join(f'{conf[(a, b)]:8d}' for b in cats))
    nt_h, nt_l = sum(dist_h.values()), sum(dist_l.values())
    print('\n턴 비율   ' + ' · '.join(f'{c} 사람 {dist_h[c] / nt_h:.1%} / LLM {dist_l[c] / nt_l:.1%}' for c in cats))
    verdict = ('통과 (κ ≥ 0.75, 무관 F1 ≥ 0.80)' if k >= 0.75 and f1 >= 0.80 else
               '고쳐서 다시 (0.60 ≤ κ < 0.75 또는 F1 미달)' if k >= 0.60 else '방식 재검토 (κ < 0.60)')
    print(f'\n판단 규칙(E14 §2): {verdict}' + (' · 무관 재현 < 0.70 — 짧은 이탈·사교를 놓침' if r < 0.70 else ''))
    json.dump({'set': which, 'model': model, 'n_meetings': len(rows), 'n_turns': len(allp), 'kappa': k, 'acc': acc,
               'unrel_p': p, 'unrel_r': r, 'unrel_f1': f1, 'cat_acc': sum(a == b for a, b in allc) / len(allc),
               'per_meeting': [{'conv': r_[0], 'kappa': r_[4], 'acc': r_[5]} for r_ in rows],
               'confusion': {f'{a}|{b}': v for (a, b), v in conf.items()}},
              io.open(f'{d}/_점수.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


# ---------- 명령 ----------

def export(which):
    d = SETDIR[which]
    os.makedirs(f'{d}/_prompts', exist_ok=True)
    head = prefix()
    lst = []
    for conv, src in items(which):
        title, agenda, turns = load_target(conv, src)
        io.open(f'{d}/_prompts/{conv}.txt', 'w', encoding='utf-8').write(head + '\n\n' + target(title, agenda, turns) + '\n')
        lst.append({'conv': conv, 'src': src, 'turns': len(turns), 'agenda': len(agenda)})
    io.open(f'{d}/_prefix.txt', 'w', encoding='utf-8').write(head + '\n')
    json.dump({'set': which, 'examples': EXAMPLES, 'doc': DOC, 'meetings': lst},
              io.open(f'{d}/_목록.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    chars = len(head)
    print(f'{which}: 프롬프트 {len(lst)}건 → {d}/_prompts/  (고정 앞부분 {chars:,}자, 회의 턴 합 {sum(m["turns"] for m in lst):,})')


def collect(which, model):
    """LLM 라벨을 묶음 형식(.md)으로 써서 collect_segments.py --dir 로 창을 만들 수 있게 한다."""
    d = f'{SETDIR[which]}/{model}'
    man, ok, bad = [], 0, []
    for conv, src in items(which):
        f = f'{d}/{conv}.out.txt'
        if not os.path.exists(f):
            continue
        title, agenda, turns = load_target(conv, src)
        segs, errs, _ = parse_answer(io.open(f, encoding='utf-8').read(), len(turns), len(agenda))
        if errs:
            bad.append((conv, errs)); continue
        path = f'{d}/{conv}.md'
        write_meeting(path, conv, title, agenda, turns)
        io.open(path, 'a', encoding='utf-8').write(seg_lines(segs) + '\n')
        man.append({'conv': conv, 'src': src, 'split': which, 'turns': len(turns), 'agenda': len(agenda)})
        ok += 1
    json.dump({'version': 'llm', 'model': model, 'meetings': man}, io.open(f'{d}/_표본.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(f'{ok}건 → {d}/*.md  (다음: python3 data_pipeline/labeling/collect_segments.py --dir {d})')
    for conv, errs in bad:
        print(f'  형식 오류 {conv}: {"; ".join(errs[:3])}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['export', 'score', 'collect'])
    ap.add_argument('which', choices=['dev', 'train'])
    ap.add_argument('model', nargs='?')
    ap.add_argument('--diff', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'export':
        export(a.which)
    elif a.cmd == 'score':
        score(a.which, a.model, a.diff)
    else:
        collect(a.which, a.model)


if __name__ == '__main__':
    main()
