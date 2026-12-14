#!/usr/bin/env python3
"""Score a 3-person reading of 회의테스트_3인_스크립트.txt (stt_session.py output) on the PC.
Answer key: 회의테스트_3인_정답.json (PC only).
1. Text: utterances are concatenated (run_stt.norm), trimmed to the read part (first line ... last line) and aligned to
   the whole script at character level. CER overall, per reader (A/B/C), per script line.
2. Speaker per script line: people read without pauses, so one VAD utterance (max 8 s) often holds 2-3 lines of
   different readers. Each recognised character therefore gets a time (linear inside its utterance); a line's time
   span is the span of its matched characters, and its seat is the most frequent seat in diar.jsonl over that span
   (shifted by --diar-lag). Seats are mapped to A/B/C by the permutation with the most hits (reported).
   Also reported: the seat label of the utterance that supplied the line (what the live transcript shows).
usage: python score_meeting3.py <session dir> <stt.jsonl name> [--diar-lag 400]"""
import argparse, collections, itertools, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score_session import align_pairs  # noqa: E402
from score_reading import norm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session"); ap.add_argument("stt"); ap.add_argument("--diar-lag", type=int, default=400)
    a = ap.parse_args()
    key = json.load(open(f"{HERE}/회의테스트_3인_정답.json", encoding="utf-8"))["lines"]
    utts = [json.loads(l) for l in open(f"{a.session}/{a.stt}", encoding="utf-8") if l.strip()]
    seats = json.load(open(f"{a.session}/seats.json", encoding="utf-8"))["names"]
    dt, ds = [], []
    for l in open(f"{a.session}/diar.jsonl"):
        d = json.loads(l); dt.append(d["t_ms"]); ds.append(d["spk"])
    hyp, src, tms = "", [], []
    for k, u in enumerate(utts):
        t = norm(u["text"]); hyp += t; src += [k] * len(t)
        tms += [u["start_ms"] + (u["end_ms"] - u["start_ms"]) * (i + 0.5) / max(1, len(t)) for i in range(len(t))]
    # read part: the first 6-character piece of line 1 that is found (minus its offset) ... the last piece of the last line
    l1, ln = norm(key[0]["text"]), norm(key[-1]["text"])
    s = next((max(0, hyp.find(l1[o:o + 6]) - o) for o in range(len(l1) - 5) if hyp.find(l1[o:o + 6]) >= 0), 0)
    e = next((hyp.rfind(ln[o - 6:o]) + (len(ln) - o) + 6 for o in range(len(ln), 5, -1) if hyp.rfind(ln[o - 6:o]) >= 0), len(hyp))
    hyp, src, tms = hyp[s:e], src[s:e], tms[s:e]
    refs = [norm(x["text"]) for x in key]
    ref = "".join(refs)
    cost, match, total = align_pairs(ref, hyp)

    import bisect
    def seat_of(t0, t1):
        i0, i1 = bisect.bisect_left(dt, t0 + a.diar_lag), bisect.bisect_right(dt, t1 + a.diar_lag)
        v = [x for x in ds[i0:i1] if x is not None and x >= 0]
        return collections.Counter(v).most_common(1)[0][0] if v else None
    rows, k = [], 0
    for idx, r in enumerate(refs):
        c = sum(cost[k:k + len(r)]) + (cost[len(ref)] if idx == len(refs) - 1 else 0)
        js = [match[i] for i in range(k, k + len(r)) if match[i] is not None]
        if js:
            t0, t1 = tms[min(js)], tms[max(js)]
            seat = seat_of(t0, t1)
            u = collections.Counter(src[j] for j in js).most_common(1)[0][0]
            useat = utts[u]["spk"]
        else:
            seat = useat = None
        rows.append({"n": idx + 1, "len": len(r), "edits": c, "seat": seat, "useat": useat, "spk": key[idx]["spk"],
                     "got": "".join(hyp[j] for j in js)})
        k += len(r)
    best = max(itertools.permutations("ABC"), key=lambda p: sum(r["seat"] is not None and p[r["seat"]] == r["spk"] for r in rows))
    who = {i: best[i] for i in range(3)}
    print(f"{a.stt}: 자리→읽은 사람 {', '.join(f'{seats[i]}={who[i]}' for i in range(3))}")
    print(f"CER 전체 {total / len(ref):.3f} ({total}/{len(ref)} 글자)")
    for p in "ABC":
        g = [r for r in rows if r["spk"] == p]
        print(f"CER {p}  {sum(r['edits'] for r in g) / sum(r['len'] for r in g):.3f} ({len(g)}줄)")
    hit = sum(r["seat"] is not None and who[r["seat"]] == r["spk"] for r in rows)
    uhit = sum(r["useat"] is not None and r["useat"] in who and who[r["useat"]] == r["spk"] for r in rows)
    print(f"화자 정확도 (줄 시간 구간 DOA) {hit}/{len(rows)} | (발화 단위 라벨, 실시간 화면) {uhit}/{len(rows)}")
    print("\n줄 읽은 CER   DOA판정 발화라벨 받아 적은 글자")
    for r in rows:
        f = lambda s: "-" if s is None or s not in who else who[s]
        print(f"{r['n']:2d}  {r['spk']}  {r['edits'] / r['len']:5.2f}  {f(r['seat'])} {'O' if f(r['seat']) == r['spk'] else 'X'}    "
              f"{f(r['useat'])} {'O' if f(r['useat']) == r['spk'] else 'X'}   {r['got'][:42]}")


if __name__ == "__main__":
    main()
