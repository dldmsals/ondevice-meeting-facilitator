# -*- coding: utf-8 -*-
"""구간 라벨(v1.2)을 읽어 구간 목록과 '매 턴 끝나는 창' 데이터를 만든다 (D-091).

  python3 data_pipeline/labeling/collect_segments.py                 창 8턴
  python3 data_pipeline/labeling/collect_segments.py --win 6 --win 10   여러 크기를 한 번에 (다시 라벨링할 필요 없음)

입력  데이터/라벨링_구간/SDSC*.md — 맨 아래 `구간:` 밑에 `턴번호 라벨 [# 메모]`
      데이터/라벨링_구간/_표본.json — dev / test 나눔
출력  _구간.jsonl        회의마다 {conv, split, n_turns, n_agenda, segments:[{start, end, raw, memo}]}
      _창_W{N}.jsonl     매 턴 끝나는 창 하나씩
                         {conv, split, end, n, utts, raw, label, cur_agenda, ce_gold, seg_pos, seg_len}

창 라벨은 **창 마지막 턴이 속한 구간의 라벨**이다 (지침 §4-1 끝 기준과 같다).
cur_agenda는 **창 마지막 턴 바로 앞 턴에 효력이 있던 안건 번호**다 — 그 턴까지 나온 마지막 '번호' 구간.
  이탈·사교·진행 구간은 안건을 바꾸지 않는다. 회의 시작 전은 1. 실시간 시스템이 이 창을 보기 전에
  들고 있던 안건이고, v1.1의 '직전 창 안건'(D-081)을 매 턴 창으로 옮긴 것이다 — 직전 창 = 한 턴 앞에서
  끝난 창. 그래서 `다른 안건`은 안건이 바뀌는 그 턴(seg_pos 1)과 딴일 구간에서만 나온다.
4라벨   번호 = cur → 안건 안 · 번호 ≠ cur 또는 딴일 → 다른 안건 · 사교 → 사교·관계 · 이탈 → 이탈 · 진행 → 진행
ce_gold 분류기 정답(1 = 관련). 안건 안·진행 → 1, 다른 안건·사교·관계·이탈 → 0, ? → None
seg_pos 창 마지막 턴이 그 구간의 몇 번째 턴인가(1부터). 이탈이 시작되고 몇 턴 만에 알아차리나,
        경계 바로 뒤 턴을 따로 볼 때 쓴다.
회의 앞부분처럼 턴이 창 크기보다 적으면 있는 만큼만 넣는다 (n = 실제 턴 수).
"""
import argparse, io, os, re, json, glob, collections, statistics

SRC = '데이터/라벨링_구간'
WORDS = ('딴일', '사교', '이탈', '진행', '?')
LINE = re.compile(r'^\s*(\d+)\s+([^\s#]+)\s*(?:#\s*(.*))?$')


def read(path):
    """(회의 정보, 구간 목록, 오류 목록, 알림 목록). 구간이 비어 있으면 미기입. 오류가 있으면 이 회의는 빼고 쓴다."""
    t = io.open(path, encoding='utf-8').read()
    conv = os.path.basename(path)[:-3]
    agenda = [l for l in t.split('\n## 회의', 1)[0].split('\n') if re.match(r'^\d+\. ', l)]
    turns = []
    for l in t.split('\n## 회의', 1)[1].split('\n## 구간', 1)[0].split('\n'):
        m = re.match(r'^\s{4}\s*(\d+)  ([A-E]: .*)$', l)
        if m:
            turns.append(m[2])
    info = {'conv': conv, 'n_turns': len(turns), 'n_agenda': len(agenda), 'turns': turns}
    if '\n구간:' not in t:
        return info, [], ['`구간:` 줄이 없다'], []
    segs, errs, notes = [], [], []
    for raw_line in t.split('\n구간:', 1)[1].split('\n'):
        s = raw_line.strip()
        if not s or s.startswith('#'):
            continue
        m = LINE.match(s)
        if not m:
            errs.append(f'읽을 수 없는 줄 「{s}」 (형식: 턴번호 라벨 # 메모)'); continue
        start, lab, memo = int(m[1]), m[2], (m[3] or '').strip()
        if not (lab in WORDS or (lab.isdigit() and 1 <= int(lab) <= len(agenda))):
            errs.append(f'{start}번 턴: 라벨 「{lab}」' + (f' (이 회의 안건은 {len(agenda)}개)' if lab.isdigit() else ''))
            continue
        if not 1 <= start <= len(turns):
            errs.append(f'{start}번 턴: 이 회의는 {len(turns)}턴까지다'); continue
        if segs and start <= segs[-1]['start']:
            errs.append(f'{start}번 턴: 앞 줄({segs[-1]["start"]})보다 커야 한다'); continue
        if segs and lab == segs[-1]['raw'] and not memo:
            notes.append(f'{start}번 턴: 앞 구간과 같은 라벨 「{lab}」 — 합쳤다'); continue
        segs.append({'start': start, 'raw': lab, 'memo': memo})
    if segs and segs[0]['start'] != 1:
        errs.append(f'첫 줄이 {segs[0]["start"]}번 턴이다 — 1번 턴부터 적어야 한다')
        segs = []
    for i, sg in enumerate(segs):
        sg['end'] = segs[i + 1]['start'] - 1 if i + 1 < len(segs) else len(turns)
    return info, segs, errs, notes


def per_turn(info, segs):
    """턴마다 (구간 라벨, 구간 안 위치, 구간 길이, 그 턴까지 효력 있는 안건)."""
    raw, pos, ln, agenda_at = [None], [None], [None], [1]      # 0번 자리는 '회의 시작 전'
    cur = 1
    for sg in segs:
        for k in range(sg['start'], sg['end'] + 1):
            if sg['raw'].isdigit():
                cur = int(sg['raw'])
            raw.append(sg['raw']); pos.append(k - sg['start'] + 1); ln.append(sg['end'] - sg['start'] + 1)
            agenda_at.append(cur)
    return raw, pos, ln, agenda_at


def label4(raw, cur):
    if raw is None or raw == '?':
        return None
    if raw.isdigit():
        return '안건 안' if int(raw) == cur else '다른 안건'
    return {'딴일': '다른 안건', '사교': '사교·관계', '이탈': '이탈', '진행': '진행'}[raw]


def windows(info, segs, win, split):
    raw, pos, ln, agenda_at = per_turn(info, segs)
    out = []
    for end in range(1, info['n_turns'] + 1):
        start = max(1, end - win + 1)
        cur = agenda_at[end - 1]                      # 바로 앞 턴까지 효력 있는 안건 (회의 시작 전은 1)
        lab = label4(raw[end], cur)
        out.append({'conv': info['conv'], 'split': split, 'end': end, 'n': end - start + 1,
                    'utts': info['turns'][start - 1:end], 'raw': raw[end], 'label': lab, 'cur_agenda': cur,
                    'ce_gold': None if lab is None else int(lab in ('안건 안', '진행')),
                    'seg_pos': pos[end], 'seg_len': ln[end]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=SRC)
    ap.add_argument('--win', type=int, action='append', help='창 크기(턴). 여러 번 줄 수 있다. 기본 8')
    a = ap.parse_args()
    wins = a.win or [8]

    split = {m['conv']: m['split'] for m in json.load(io.open(f'{a.dir}/_표본.json', encoding='utf-8'))['meetings']}
    files = sorted(glob.glob(f'{a.dir}/SDSC*.md'))
    if not files:
        raise SystemExit(f'{a.dir}에 라벨링 파일이 없다')
    meets, bad, note, empty = [], [], [], []
    for f in files:
        info, segs, errs, notes = read(f)
        bad += [(info['conv'], e) for e in errs]
        note += [(info['conv'], e) for e in notes]
        if errs and segs:
            continue                                    # 고칠 때까지 뺀다
        if not segs:
            empty.append(info['conv']); continue
        meets.append((info, segs, split.get(info['conv'], '?')))

    with io.open(f'{a.dir}/_구간.jsonl', 'w', encoding='utf-8') as fo:
        for info, segs, sp in meets:
            fo.write(json.dumps({'conv': info['conv'], 'split': sp, 'n_turns': info['n_turns'],
                                 'n_agenda': info['n_agenda'], 'segments': segs}, ensure_ascii=False) + '\n')
    for w in wins:
        rows = [r for info, segs, sp in meets for r in windows(info, segs, w, sp)]
        with io.open(f'{a.dir}/_창_W{w}.jsonl', 'w', encoding='utf-8') as fo:
            fo.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
        g = collections.Counter(r['ce_gold'] for r in rows)
        print(f'창 {w}턴: {len(rows)}개 (관련 {g[1]} · 무관 {g[0]} · 애매 {g[None]})  → {a.dir}/_창_W{w}.jsonl')

    print(f'\n회의 {len(files)}건 중 기입 {len(meets)}건'
          + (f' (dev {sum(sp == "dev" for *_, sp in meets)} / test {sum(sp == "test" for *_, sp in meets)})' if meets else ''))
    if bad:
        print(f'\n[고칠 곳 {len(bad)}건 — 이 회의 {len({c for c, _ in bad})}건은 고칠 때까지 빠진다]')
        for c, e in bad[:30]:
            print(f'   {c}: {e}')
    if note:
        print(f'\n[알림 {len(note)}건]')
        for c, e in note[:30]:
            print(f'   {c}: {e}')
    if not meets:
        return
    segs = [sg for _, ss, _ in meets for sg in ss]
    by = collections.defaultdict(list)
    for sg in segs:
        by['안건' if sg['raw'].isdigit() else sg['raw']].append(sg['end'] - sg['start'] + 1)
    nt = sum(i['n_turns'] for i, _, _ in meets)
    print('\n구간 라벨       구간   턴 비율   길이(턴) 중위·최대')
    for k in ('안건', '진행', '사교', '딴일', '이탈', '?'):
        v = by.get(k, [])
        if v:
            print(f'   {k:6s} {len(v):6d}   {sum(v) / nt * 100:5.1f}%   {statistics.median(v):5.1f} · {max(v)}')
    q = len(by.get('?', []))
    print(f'   애매 {q}구간 ({q / len(segs) * 100:.1f}%)' + ('  ← 10% 넘음. 지침을 고쳐야 한다' if q > len(segs) * 0.1 else ''))
    sw = sum(1 for _, ss, _ in meets for a_, b_ in zip(ss, ss[1:]) if a_['raw'].isdigit() and b_['raw'].isdigit())
    print(f'   안건→안건 바로 전환 {sw}곳 · 회의당 구간 {len(segs) / len(meets):.1f}개')


if __name__ == '__main__':
    main()
