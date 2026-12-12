#!/usr/bin/env python3
"""Speaker per script line for the 3-person reading (rec3_1119a) from mic DOA, camera lip motion, and both, on the PC.
Inputs in <session>: stt jsonl (text + utterance times), diar.jsonl (DOA seat per 20 ms, from the chip, speech=1 only),
seats.json (DOA seat centres), cam.jsonl (E13 cam_mouth.py: per frame, faces with camera angle deg and mouth 0-1).
Line time span: as in score_meeting3.py (characters aligned to the script, time linear inside each utterance).
  DOA   : most frequent seat in diar.jsonl over the span (+diar-lag).
  mouth : faces are tied to seats by nearest angle (camera deg vs DOA centre, after removing the median offset);
          the seat whose face has the highest mean mouth over the span (+mouth-lag; mouth looks 0.6 s back).
  fused : score(seat) = w * DOA share + (1-w) * mouth share (mean mouth / sum over seats); argmax.
  rule  : DOA picks the seat; if another seat is within --near deg of it (45), the higher mouth of the two wins.
Seat -> reader (A/B/C) is the permutation with most DOA hits (same mapping for all methods).
usage: python score_fusion3.py <session dir> <stt.jsonl> [--w 0.5] [--diar-lag 400] [--mouth-lag 300]"""
import argparse, bisect, collections, itertools, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score_session import align_pairs  # noqa: E402
from score_reading import norm  # noqa: E402


def circ(a, b):
    return abs((a - b + 180) % 360 - 180)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session"); ap.add_argument("stt"); ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--diar-lag", type=int, default=400); ap.add_argument("--mouth-lag", type=int, default=300)
    ap.add_argument("--detail", action="store_true"); ap.add_argument("--near", type=float, default=45.0)
    a = ap.parse_args()
    key = json.load(open(f"{HERE}/회의테스트_3인_정답.json", encoding="utf-8"))["lines"]
    utts = [json.loads(l) for l in open(f"{a.session}/{a.stt}", encoding="utf-8") if l.strip()]
    cent = json.load(open(f"{a.session}/seats.json", encoding="utf-8"))["centres"]
    dt, ds = [], []
    for l in open(f"{a.session}/diar.jsonl"):
        d = json.loads(l); dt.append(d["t_ms"]); ds.append(d["spk"])
    cam = [json.loads(l) for l in open(f"{a.session}/cam.jsonl")]
    ct = [c["t_ms"] for c in cam]
    # tie camera faces to DOA seats: median offset, then nearest centre
    degs = [f["deg"] for c in cam for f in c["faces"]]
    offs = [((dg - min(cent, key=lambda c: circ(dg, c)) + 180) % 360) - 180 for dg in degs]
    off = sorted(offs)[len(offs) // 2]
    seat_of_deg = lambda dg: min(range(len(cent)), key=lambda i: circ(dg - off, cent[i]))
    print(f"camera-DOA offset {off:+.1f} deg; faces per seat {collections.Counter(seat_of_deg(d) for d in degs)}")

    hyp, tms = "", []
    for u in utts:
        t = norm(u["text"]); hyp += t
        tms += [u["start_ms"] + (u["end_ms"] - u["start_ms"]) * (i + 0.5) / max(1, len(t)) for i in range(len(t))]
    l1, ln = norm(key[0]["text"]), norm(key[-1]["text"])
    s = next((max(0, hyp.find(l1[o:o + 6]) - o) for o in range(len(l1) - 5) if hyp.find(l1[o:o + 6]) >= 0), 0)
    e = next((hyp.rfind(ln[o - 6:o]) + (len(ln) - o) + 6 for o in range(len(ln), 5, -1) if hyp.rfind(ln[o - 6:o]) >= 0), len(hyp))
    hyp, tms = hyp[s:e], tms[s:e]
    refs = [norm(x["text"]) for x in key]
    cost, match, total = align_pairs("".join(refs), hyp)

    def doa_share(t0, t1):
        i0, i1 = bisect.bisect_left(dt, t0 + a.diar_lag), bisect.bisect_right(dt, t1 + a.diar_lag)
        v = [x for x in ds[i0:i1] if x is not None and x >= 0]
        c = collections.Counter(v); n = max(1, len(v))
        return [c[i] / n for i in range(3)]

    def mouth_share(t0, t1):
        i0, i1 = bisect.bisect_left(ct, t0 + a.mouth_lag), bisect.bisect_right(ct, t1 + a.mouth_lag)
        acc = [[] for _ in range(3)]
        for c in cam[i0:i1]:
            for f in c["faces"]:
                if f.get("mouth") is not None:
                    acc[seat_of_deg(f["deg"])].append(f["mouth"])
        m = [sum(x) / len(x) if x else 0.0 for x in acc]
        tot = sum(m)
        return [x / tot for x in m] if tot > 0 else [0.0] * 3

    rows, k = [], 0
    for idx, r in enumerate(refs):
        js = [match[i] for i in range(k, k + len(r)) if match[i] is not None]
        k += len(r)
        if not js:
            rows.append(None); continue
        t0, t1 = tms[min(js)], tms[max(js)]
        dsh, msh = doa_share(t0, t1), mouth_share(t0, t1)
        fu = [a.w * x + (1 - a.w) * y for x, y in zip(dsh, msh)]
        am = lambda v: max(range(3), key=lambda i: v[i]) if max(v) > 0 else None
        # rule (no weight to tune): DOA chooses; if the chosen seat has a neighbour seat closer than --near deg (the mic
        # cannot tell them apart well), the mouth decides between that pair
        rd = am(dsh)
        if rd is not None:
            nb = [i for i in range(3) if i != rd and circ(cent[i], cent[rd]) < a.near]
            if nb:
                pair = [rd] + nb
                rd = max(pair, key=lambda i: msh[i]) if max(msh[i] for i in pair) > 0 else rd
        rows.append({"n": idx + 1, "spk": key[idx]["spk"], "doa": am(dsh), "mouth": am(msh), "fused": am(fu), "rule": rd,
                     "dsh": dsh, "msh": msh, "dur": (t1 - t0) / 1000})
    best = max(itertools.permutations("ABC"), key=lambda p: sum(r and r["doa"] is not None and p[r["doa"]] == r["spk"] for r in rows))
    who = lambda s: "-" if s is None else best[s]
    print(f"{a.stt}: seats {cent} -> {''.join(best)} | w={a.w}")
    for m in ("doa", "mouth", "fused", "rule"):
        tot = sum(1 for r in rows if r); hit = sum(1 for r in rows if r and who(r[m]) == r["spk"])
        per = {p: f"{sum(1 for r in rows if r and r['spk'] == p and who(r[m]) == p)}/{sum(1 for r in rows if r and r['spk'] == p)}" for p in "ABC"}
        print(f"  {m:6s} {hit}/{tot}  A {per['A']}  B {per['B']}  C {per['C']}")
    if a.detail:
        print("\n줄 읽은 DOA 입 합침   DOA비율(A,B,C순 자리)   입비율")
        for r in rows:
            if r:
                f = lambda v: " ".join(f"{x:.2f}" for x in v)
                print(f"{r['n']:2d}  {r['spk']}   {who(r['doa'])}{'O' if who(r['doa']) == r['spk'] else 'X'}  "
                      f"{who(r['mouth'])}{'O' if who(r['mouth']) == r['spk'] else 'X'}  {who(r['fused'])}{'O' if who(r['fused']) == r['spk'] else 'X'}"
                      f"   [{f(r['dsh'])}]   [{f(r['msh'])}]  {r['dur']:.1f}s")


if __name__ == "__main__":
    main()
