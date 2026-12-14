# -*- coding: utf-8 -*-
"""발화마다 대본의 몇 사람 말이 들어 있는지 센다 (score_meeting3.py와 같은 글자 맞춤).
usage: python utt_purity.py <장치확인 폴더> <session 폴더> <stt 파일...>"""
import sys, json, collections
here, sess = sys.argv[1], sys.argv[2]
sys.path.insert(0, here)
from score_meeting3 import norm, align_pairs

key = json.load(open(f"{here}/회의테스트_3인_정답.json", encoding="utf-8"))["lines"]
refs = [norm(x["text"]) for x in key]
ref = "".join(refs)
line_of = [i for i, r in enumerate(refs) for _ in r]          # 대본 글자 → 줄 번호
MIN = 3                                                        # 한 줄의 글자가 이만큼 이상 들어가야 '그 줄이 이 발화에 있다'

for stt in sys.argv[3:]:
    utts = [json.loads(l) for l in open(f"{sess}/{stt}", encoding="utf-8") if l.strip()]
    hyp, src = "", []
    for k, u in enumerate(utts):
        t = norm(u["text"]); hyp += t; src += [k] * len(t)
    l1, ln = refs[0], refs[-1]
    s = next((max(0, hyp.find(l1[o:o + 6]) - o) for o in range(len(l1) - 5) if hyp.find(l1[o:o + 6]) >= 0), 0)
    e = next((hyp.rfind(ln[o - 6:o]) + (len(ln) - o) + 6 for o in range(len(ln), 5, -1) if hyp.rfind(ln[o - 6:o]) >= 0), len(hyp))
    hyp, src = hyp[s:e], src[s:e]
    cost, match, total = align_pairs(ref, hyp)
    cnt = collections.defaultdict(collections.Counter)         # 발화 → {줄: 글자 수}
    for i, j in enumerate(match[:len(ref)]):
        if j is not None:
            cnt[src[j]][line_of[i]] += 1
    n1 = n2 = n3 = 0
    split_lines = collections.Counter()
    for k, c in cnt.items():
        lines = [l for l, n in c.items() if n >= MIN]
        spk = {key[l]["spk"] for l in lines}
        if not spk:
            continue
        if len(spk) == 1: n1 += 1
        elif len(spk) == 2: n2 += 1
        else: n3 += 1
        for l in lines: split_lines[l] += 1
    used = n1 + n2 + n3
    cut_mid = sum(1 for l, n in split_lines.items() if n >= 2)
    print(f"{stt}: 대본 구간 발화 {used}개 | 한 사람만 {n1} ({n1 / used:.0%}) · 두 사람 {n2} · 세 사람 {n3} | 두 발화 이상에 걸친 줄 {cut_mid}/46")
