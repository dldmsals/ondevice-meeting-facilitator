# -*- coding: utf-8 -*-
"""rec3 화자 정확도 — 보드 board_live 출력(utt 줄)을 정답 대본(맥 전용, 회의테스트_3인_정답.json)과 맞춘다 (11-30 E25).

  python3 experiments/diarization/E25_camera_speaker/score_spk.py <board_live 출력 jsonl> <정답 json> [<다른 출력 jsonl> …]
받아쓴 발언과 대본 줄을 글자 단위로 맞대(difflib, score_rec3.py와 같은 방법) 발언마다 가장 많이 겹치는 대본 줄의 화자를 정답으로 둔다.
자리 번호 → 대본 화자(A·B·C)는 정답과 가장 많이 맞는 짝을 고른다(자리 등록 순서를 몰라도 되게). 겹침 줄(overlap)은 따로 센다.
"""
import collections, difflib, itertools, json, re, sys

norm = lambda s: re.sub(r'[\s\.,\?!~·]', '', s)


def score(out_path, gold):
    U = [json.loads(l) for l in open(out_path, encoding='utf-8') if l.startswith('{"ev": "utt"')]
    gchars, gidx = [], []
    for g in gold['lines']:
        for ch in norm(g['text']):
            gchars.append(ch); gidx.append(g['no'])
    schars, sidx = [], []
    for k, u in enumerate(U):
        for ch in norm(u['text']):
            schars.append(ch); sidx.append(k)
    sm = difflib.SequenceMatcher(None, ''.join(gchars), ''.join(schars), autojunk=False)
    cover = collections.defaultdict(collections.Counter)
    for a, b, n in sm.get_matching_blocks():
        for j in range(n):
            cover[sidx[b + j]][gidx[a + j]] += 1
    G = {g['no']: g for g in gold['lines']}
    pairs = []                                                      # (자리, 정답 화자, 겹침 줄인가, 글자 수)
    for k, u in enumerate(U):
        if not cover[k] or u['spk'] is None or u['spk'] < 0:
            continue
        no, n = cover[k].most_common(1)[0]
        if n < 4:
            continue
        pairs.append((u['spk'], G[no]['spk'], G[no].get('overlap') in (True, 'True'), n))
    seats = sorted({p[0] for p in pairs}); spk = sorted({g['spk'] for g in gold['lines']})
    best = None
    for perm in itertools.permutations(spk, len(seats)) if len(seats) <= len(spk) else []:
        m = dict(zip(seats, perm))
        ok = sum(1 for s, g, *_ in pairs if m[s] == g)
        if best is None or ok > best[0]:
            best = (ok, m)
    ok, m = best
    ov = [p for p in pairs if p[2]]
    ok_ov = sum(1 for s, g, *_ in ov if m[s] == g)
    print(f'{out_path}: 글자 맞춤 {sm.ratio():.2f} · 발언 {len(pairs)}개 중 화자 맞음 **{ok}** ({ok / max(len(pairs), 1):.0%}) · '
          f'겹침 줄 {ok_ov}/{len(ov)} · 자리→화자 {m}')
    return ok, len(pairs)


if __name__ == '__main__':
    gold = json.load(open(sys.argv[2], encoding='utf-8'))
    for p in [sys.argv[1]] + sys.argv[3:]:
        score(p, gold)
