#!/usr/bin/env python3
"""Score a speaker-labelled reading session (stt_session.py output) against STT_읽기_스크립트.txt, on the PC.
Sections A, C, E (sentences 1-5, 9-11, 15-17) are read by speaker "나", B, D, F (6-8, 12-14, 18-20) by "팀원".

1. Text: the utterances are concatenated (normalised as in score_reading.py) and trimmed to the read part
   ("지금부터" ... "올리겠습니다"), then aligned to the whole script at character level. Each recognised character
   remembers which utterance it came from.
2. Speaker per sentence: the utterance that supplied most of the matched characters of that sentence; its seat is the
   predicted speaker. The seat of sentence 1 is taken as "나" (section A is read by 나), the other seat as "팀원".
Reports CER overall / per person / per sentence and speaker accuracy per sentence.

usage: python score_session.py <stt.jsonl> [--start 지금부터] [--end 올리겠습니다]"""
import argparse, collections, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reading import SCRIPT, norm  # noqa: E402

WHO = ["나"] * 5 + ["팀원"] * 3 + ["나"] * 3 + ["팀원"] * 3 + ["나"] * 3 + ["팀원"] * 3


def align_pairs(ref, hyp):
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    cost = [0] * (n + 1); match = [None] * n          # match[i] = hyp index aligned to ref char i (sub or equal)
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            cost[i - 1] += ref[i - 1] != hyp[j - 1]; match[i - 1] = j - 1; i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            cost[i - 1] += 1; i -= 1
        else:
            cost[i if i < n else n] += 1; j -= 1
    return cost, match, d[n][m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stt"); ap.add_argument("--start", default="지금부터"); ap.add_argument("--end", default="올리겠습니다")
    a = ap.parse_args()
    utts = [json.loads(l) for l in open(a.stt, encoding="utf-8") if l.strip()]
    hyp, src = "", []
    for k, u in enumerate(utts):
        t = norm(u["text"]); hyp += t; src += [k] * len(t)
    s, e = hyp.find(norm(a.start)), hyp.rfind(norm(a.end))
    s = max(s, 0); e = e + len(norm(a.end)) if e >= 0 else len(hyp)
    hyp, src = hyp[s:e], src[s:e]
    refs = [norm(x) for x in SCRIPT]
    ref = "".join(refs)
    cost, match, total = align_pairs(ref, hyp)

    rows, k = [], 0
    for idx, r in enumerate(refs):
        c = sum(cost[k:k + len(r)]) + (cost[len(ref)] if idx == len(refs) - 1 else 0)
        us = [src[match[i]] for i in range(k, k + len(r)) if match[i] is not None]
        utt = collections.Counter(us).most_common(1)[0][0] if us else None
        rows.append({"n": idx + 1, "len": len(r), "edits": c, "utt": utt,
                     "seat": utts[utt]["name"] if utt is not None else None,
                     "got": "".join(hyp[match[i]] for i in range(k, k + len(r)) if match[i] is not None)})
        k += len(r)
    me_seat = rows[0]["seat"]
    print(f"{os.path.basename(os.path.dirname(os.path.abspath(a.stt)))}: '나' = {me_seat} (1번 문장 자리)\n")
    print(f"CER 전체 {total / len(ref):.3f} ({total}/{len(ref)})")
    for who in ("나", "팀원"):
        g = [r for r in rows if WHO[r["n"] - 1] == who]
        print(f"CER {who:3s}  {sum(r['edits'] for r in g) / sum(r['len'] for r in g):.3f} ({len(g)}문장)")
    ok = 0
    print("\n번호 읽은사람 CER   화자판정            받아적은글자")
    for r in rows:
        exp = WHO[r["n"] - 1]
        pred = None if r["seat"] is None else ("나" if r["seat"] == me_seat else ("팀원" if r["seat"].startswith("자리 ") else r["seat"]))
        hit = pred == exp; ok += hit
        print(f"{r['n']:3d}  {exp:4s}  {r['edits'] / r['len']:5.2f}  {str(pred):4s} {'O' if hit else 'X'} ({r['seat']})  {r['got'][:40]}")
    print(f"\n화자 정확도 {ok}/{len(rows)} 문장")
    mixed = [u for u in utts if u.get("share", 1) < 0.7]
    print(f"'(섞임?)' 표시 발화 {len(mixed)}개, 전체 발화 {len(utts)}개")


if __name__ == "__main__":
    main()
