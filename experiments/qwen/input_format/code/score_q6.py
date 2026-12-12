#!/usr/bin/env python3
"""Score Q6 full-meeting replays on the PC (keys never on board).
Usage: python score_q6.py <q6.jsonl> <data_dir> <key_dir> <out_dir>
Per condition and split (dev M01/M02, test M07/M08): per-call type accuracy, agenda tracking accuracy, interventions
(unneeded / OFF segments caught / delay in turns and seconds). Also a GOLD-label reference: the same cooldown gate driven
by the gold state at classifier==1 turns (rule-only, NOT a model result)."""
import collections, csv, json, os, sys

raw, DD, KD, OUTD = sys.argv[1:5]; os.makedirs(OUTD, exist_ok=True)
rows = [json.loads(l) for l in open(raw, encoding="utf-8") if l.strip()]
COOL = 120
SPLIT = {"M01": "dev", "M02": "dev", "M07": "test", "M08": "test"}
mids = sorted({r["meeting_id"] for r in rows})
K = {m: {int(k["turn_id"]): k for k in csv.DictReader(open(f"{KD}/meeting_full_{m}_key.csv", encoding="utf-8-sig"))} for m in mids}
MT = {m: json.load(open(f"{DD}/meeting_full_{m}.json", encoding="utf-8")) for m in mids}


def pct(v, q):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * q / 100; lo = int(k); hi = min(lo + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)


def off_segments(k):
    segs, start, ids = [], None, sorted(k)
    for t in ids:
        if k[t]["gold_state"] == "OFF" and start is None:
            start = t
        if k[t]["gold_state"] != "OFF" and start is not None:
            segs.append((start, t - 1)); start = None
    if start is not None:
        segs.append((start, ids[-1]))
    return segs


def evaluate(per_meeting):
    """per_meeting: {mid: {turn_id: {"intervened": bool, "agenda_after": int}}}"""
    unneeded = 0; segs = hit = 0; dt = []; ds = []; tr_ok = tr_n = 0; n_int = 0
    for m, M in per_meeting.items():
        k = K[m]; end = {t["turn_id"]: t["end_sec"] for t in MT[m]["turns"]}
        for t, r in M.items():
            n_int += r["intervened"]
            if r["intervened"] and k[t]["gold_state"] != "OFF":
                unneeded += 1
            if k[t]["gold_state"] == "AGENDA" and r.get("agenda_after") is not None:
                tr_n += 1; tr_ok += (r["agenda_after"] == int(k[t]["gold_agenda_id"]))
        for a, b in off_segments(k):
            segs += 1; h = [t for t in range(a, b + 1) if M.get(t, {}).get("intervened")]
            if h:
                hit += 1; dt.append(h[0] - a); ds.append(round(end[h[0]] - end[a], 1))
    return {"interventions": n_int, "unneeded": unneeded, "OFF_segments_caught": f"{hit}/{segs}", "delay_turns": dt, "delay_sec": ds,
            "agenda_tracking": f"{tr_ok}/{tr_n}" if tr_n else None}


out = []
for cond in sorted({r["condition"] for r in rows}):
    for split in ("dev", "test"):
        ms = [m for m in mids if SPLIT[m] == split]
        if not ms:
            continue
        R = [r for r in rows if r["condition"] == cond and r["meeting_id"] in ms]
        calls = [r for r in R if r["called"]]; conf = collections.Counter(); ok_n = 0
        for r in calls:
            k = K[r["meeting_id"]][r["turn_id"]]
            if k["gold_state"] == "AGENDA":
                g, gid = ("CURRENT", None) if int(k["gold_agenda_id"]) == r["agenda_before"] else ("SHIFT", int(k["gold_agenda_id"]))
            else:
                g, gid = k["gold_state"], None
            ok = r["parse_ok"] and r["pred_label"] == g and (g != "SHIFT" or r["pred_agenda_id"] == gid)
            ok_n += ok; conf[f"{g}->{r['pred_label']}"] += 1
        per = {m: {r["turn_id"]: r for r in R if r["meeting_id"] == m} for m in ms}
        e = evaluate(per)
        lat = [r["total_ms"] for r in calls if r.get("total_ms")]
        out.append({"condition": cond, "split": split, "source": "Qwen 예측(폐루프)", "meetings": ms, "qwen_calls": len(calls),
                    "call_type_acc": f"{ok_n}/{len(calls)}", **e, "latency_p50_ms": pct(lat, 50), "latency_p95_ms": pct(lat, 95),
                    "confusion": dict(sorted(conf.items()))})
    # (gold reference computed once below)

for split in ("dev", "test"):
    ms = [m for m in mids if SPLIT[m] == split]
    if not ms:
        continue
    per = {}
    for m in ms:
        k = K[m]; last = None; cur = MT[m]["initial_agenda_id"]; M = {}
        for t in MT[m]["turns"]:
            g = k[t["turn_id"]]; iv = False
            if g["gold_state"] == "AGENDA":
                cur = int(g["gold_agenda_id"])
            if t["classifier_output"] == 1 and g["gold_state"] == "OFF":
                el = t["end_sec"] - last if last is not None else t["end_sec"]
                if el >= COOL:
                    iv = True; last = t["end_sec"]
            M[t["turn_id"]] = {"intervened": iv, "agenda_after": cur}
        per[m] = M
    out.append({"condition": "정답 라벨 + 같은 쿨다운 게이트(참고)", "split": split, "source": "정답 라벨 기반 규칙(모델 결과 아님)", "meetings": ms,
                **evaluate(per)})

json.dump(out, open(f"{OUTD}/q6_scores.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for o in out:
    print(json.dumps({k: v for k, v in o.items() if k != "confusion"}, ensure_ascii=False))
    if "confusion" in o:
        print("   ", o["confusion"])
