#!/usr/bin/env python3
"""Score v2 Qwen outputs AFTER inference (PC only; answer keys never go to the board).
Usage: python score2.py <raw.jsonl>[,<raw2.jsonl>...] <answer_key.csv> <out_dir> [baseline_condition]
Outputs: summary.csv, per_sample.csv, window.csv, tags.csv, scores.json"""
import collections, csv, json, math, os, statistics, sys

raws, KEY, OUTD = sys.argv[1].split(","), sys.argv[2], sys.argv[3]
BASELINE = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(OUTD, exist_ok=True)
key = {r["sample_id"]: r for r in csv.DictReader(open(KEY, encoding="utf-8-sig"))}
LABELS = ["SHIFT", "OFF", "SOCIAL", "CURRENT"]
rows = [json.loads(l) for p in raws for l in open(p, encoding="utf-8") if l.strip()]
by = collections.defaultdict(list)
for r in rows:
    by[r["condition"]].append(r)
for v in by.values():
    v.sort(key=lambda r: r["sample_id"])


def g(sid):
    k = key[sid]; return k["gold_label"], (int(k["gold_agenda_id"]) if k["gold_agenda_id"] else None)


def correct(r):
    gl, gid = g(r["sample_id"])
    return bool(r["parse_ok"] and r["pred_label"] == gl and (gl != "SHIFT" or r["pred_agenda_id"] == gid))


def gt_int(r):
    return g(r["sample_id"])[0] == "OFF" and r["seconds_used"] >= 120


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q / 100; lo = int(k); hi = min(lo + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)


def mcnemar(a, b):
    b01 = sum(1 for x, y in zip(a, b) if x and not y); b10 = sum(1 for x, y in zip(a, b) if y and not x); n = b01 + b10
    if n == 0:
        return 1.0, 0, 0
    k = min(b01, b10)
    return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), 4), b10, b01


def prf(v, lab):
    tp = sum(1 for r in v if r["pred_label"] == lab and g(r["sample_id"])[0] == lab and correct(r))
    pp = sum(1 for r in v if r["pred_label"] == lab); gp = sum(1 for r in v if g(r["sample_id"])[0] == lab)
    p = tp / pp if pp else 0.0; rc = tp / gp if gp else 0.0
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0), tp, pp, gp


summ = []
for name, v in by.items():
    c = v[0]["config"]; L = c["L"]
    non = [r for r in v if g(r["sample_id"])[0] != "CURRENT"]; cur = [r for r in v if g(r["sample_id"])[0] == "CURRENT"]
    s = {"condition": name, "n": len(v), "O": c["O"], "L": L, "window": "_".join(map(str, c["W"])) if "W" in c else "",
         "parse_ok": sum(r["parse_ok"] for r in v)}
    s["acc_all"] = round(sum(map(correct, v)) / len(v), 3) if L == 4 else None
    s["acc_nonCURRENT"] = round(sum(map(correct, non)) / len(non), 3)
    labs = LABELS if L == 4 else LABELS[:3]
    pool = v if L == 4 else non
    f1s = []
    for lab in labs:
        p, rc, f1, tp, pp, gp = prf(pool, lab); f1s.append(f1)
        s[f"{lab}_P"] = f"{tp}/{pp}"; s[f"{lab}_R"] = f"{tp}/{gp}"; s[f"{lab}_F1"] = round(f1, 3)
    s["macroF1"] = round(sum(f1s) / len(f1s), 3)
    sh = [r for r in v if g(r["sample_id"])[0] == "SHIFT" and r["pred_label"] == "SHIFT"]
    s["shift_id_ok"] = f"{sum(1 for r in sh if r['pred_agenda_id'] == g(r['sample_id'])[1])}/{len(sh)}"
    s["CURRENT_pred_dist"] = dict(collections.Counter(r["pred_label"] for r in cur))
    s["CURRENT_unneeded_int"] = f"{sum(1 for r in cur if r.get('intervene_final'))}/{len(cur)}"
    s["unneeded_int"] = sum(1 for r in v if r.get("intervene_final") and not gt_int(r))
    s["missed_int"] = sum(1 for r in v if gt_int(r) and not r.get("intervene_final"))
    s["gt_int_total"] = sum(1 for r in v if gt_int(r))
    s["in_tok_mean"] = round(statistics.mean(r["prompt_n"] or 0 for r in v), 1)
    s["turns_sent_mean"] = round(statistics.mean(r.get("n_turns_sent", 0) for r in v), 2)
    s["out_tok_mean"] = round(statistics.mean(r["predicted_n"] or 0 for r in v), 1)
    s["ttft_p50"] = pct([r["ttft_ms"] for r in v], 50); s["total_p50"] = pct([r["total_ms"] for r in v], 50)
    s["total_p95"] = pct([r["total_ms"] for r in v], 95); s["total_mean"] = round(statistics.mean(r["total_ms"] for r in v), 1)
    s["gpu_temp_max"] = max((r["gpu_temp_max_c"] or 0) for r in v)
    if c["O"] == "O1":
        s["model_gate_vs_rule_mismatch"] = sum(1 for r in v if r["parse_ok"] and r["intervene_model"] != r["intervene_code_gate"])
    summ.append(s)

if BASELINE and BASELINE in by:
    b = {r["sample_id"]: correct(r) for r in by[BASELINE]}
    for s in summ:
        v = by[s["condition"]]
        ids = [r["sample_id"] for r in v if (s["L"] == 4 or g(r["sample_id"])[0] != "CURRENT")]
        cv = {r["sample_id"]: correct(r) for r in v}
        p, win, lose = mcnemar([b[i] for i in ids], [cv[i] for i in ids])
        s["vs_base_p"] = p; s["vs_base_win/lose"] = f"{win}/{lose}"

fields = list(dict.fromkeys(k for s in summ for k in s))
with open(f"{OUTD}/summary.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summ)

names = list(by)
with open(f"{OUTD}/per_sample.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["sample_id", "gold", "gold_id", "turns_since_change", "min_ctx", "tags"] + names)
    for sid in sorted(key):
        if not any(r["sample_id"] == sid for r in rows):
            continue
        gl, gid = g(sid); k = key[sid]
        row = [sid, gl, gid or "", k["turns_since_change"], k["min_context_turns"], k["difficulty_tags"]]
        for n in names:
            r = next((x for x in by[n] if x["sample_id"] == sid), None)
            row.append("" if not r else f"{r['pred_label']}{r['pred_agenda_id'] or ''}{'' if correct(r) else ' X'}")
        w.writerow(row)

# window analysis: accuracy by turns_since_change, and by whether the window reaches back to the change start
win = []
for name, v in by.items():
    agg = collections.defaultdict(lambda: [0, 0])
    for r in v:
        k = key[r["sample_id"]]
        if k["gold_label"] == "CURRENT":
            agg[("CURRENT", "")][0] += correct(r); agg[("CURRENT", "")][1] += 1; continue
        tsc = int(k["turns_since_change"]); sent = r.get("n_turns_sent", 0)
        cov = "pre-change turn included" if sent >= tsc + 1 else ("change start only" if sent == tsc else "change start cut off")
        for key_ in (("tsc", str(tsc)), ("coverage", cov), ("min_ctx_met", str(sent >= int(k["min_context_turns"])))):
            agg[key_][0] += correct(r); agg[key_][1] += 1
    for (kind, val), (cn, tot) in sorted(agg.items()):
        win.append({"condition": name, "kind": kind, "value": val, "correct": cn, "n": tot, "acc": round(cn / tot, 3)})
with open(f"{OUTD}/window.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["condition", "kind", "value", "correct", "n", "acc"]); w.writeheader(); w.writerows(win)

tagrows = []
for name, v in by.items():
    agg = collections.defaultdict(lambda: [0, 0])
    for r in v:
        for t in key[r["sample_id"]]["difficulty_tags"].split(";") + [f"ambiguous={key[r['sample_id']]['ambiguous']}"]:
            agg[t][0] += correct(r); agg[t][1] += 1
    for t, (cn, tot) in sorted(agg.items()):
        tagrows.append({"condition": name, "tag": t, "correct": cn, "n": tot, "acc": round(cn / tot, 3)})
with open(f"{OUTD}/tags.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["condition", "tag", "correct", "n", "acc"]); w.writeheader(); w.writerows(tagrows)

conf = {n: {f"{a}->{b}": c for (a, b), c in sorted(collections.Counter((g(r["sample_id"])[0], r["pred_label"] or "FAIL") for r in v).items())}
        for n, v in by.items()}
gate = {}
if "Q1_O1_L4" in by:
    o1 = {r["sample_id"]: r["pred_label"] for r in by["Q1_O1_L4"]}
    for t in ("Q1gate_O1_L4_t30", "Q1gate_O1_L4_t300"):
        if t in by:
            gate[t] = sum(1 for r in by[t] if r["pred_label"] != o1.get(r["sample_id"]))
json.dump({"summary": summ, "confusion": conf, "gate_type_changed_vs_original": gate}, open(f"{OUTD}/scores.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
for s in summ:
    print({k: s.get(k) for k in ("condition", "parse_ok", "acc_all", "acc_nonCURRENT", "macroF1", "shift_id_ok", "CURRENT_unneeded_int",
                                  "unneeded_int", "missed_int", "in_tok_mean", "out_tok_mean", "total_p50", "total_p95", "vs_base_p")})
print("gate:", gate)
