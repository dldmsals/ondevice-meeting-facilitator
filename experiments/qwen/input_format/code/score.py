#!/usr/bin/env python3
"""Score Qwen outputs AFTER all inference finished. The answer key is loaded only here (PC side), never sent to the board.
Usage: python score.py <results_dir> <answer_key.csv>   -> <results_dir>/scores/*.csv, scores.json"""
import collections, csv, json, math, os, statistics, sys

RES, KEY = sys.argv[1], sys.argv[2]
OUTD = os.path.join(RES, "scores"); os.makedirs(OUTD, exist_ok=True)
key = {r["표본ID"]: r for r in csv.DictReader(open(KEY, encoding="utf-8-sig"))}
LABELS = ["SHIFT", "OFF", "SOCIAL", "CURRENT"]


def load(name):
    p = os.path.join(RES, "raw", name)
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q / 100; lo = int(k); hi = min(lo + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)


def gt(sid):
    k = key[sid]
    return k["정답4종"], (int(k["전환안건번호"]) if k["전환안건번호"] else None)


def correct(r):
    g, gid = gt(r["sample_id"])
    if not r["parse_ok"] or r["pred_label"] != g:
        return False
    return g != "SHIFT" or r["pred_agenda_id"] == gid


def gt_intervene(r):
    return gt(r["sample_id"])[0] == "OFF" and r["seconds_used"] >= 120


def mcnemar_p(a, b):
    """exact two-sided McNemar on paired booleans"""
    b01 = sum(1 for x, y in zip(a, b) if x and not y); b10 = sum(1 for x, y in zip(a, b) if y and not x); n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), 4)


def summarize(rows, name):
    rows = sorted(rows, key=lambda r: r["sample_id"])
    L = rows[0]["config"]["L"]
    ok = [r for r in rows if r["parse_ok"]]
    non_cur = [r for r in rows if gt(r["sample_id"])[0] != "CURRENT"]
    cur = [r for r in rows if gt(r["sample_id"])[0] == "CURRENT"]
    s = {"condition": name, "n": len(rows), "L": L, "O": rows[0]["config"]["O"], "parse_ok": len(ok),
         "acc24_nonCURRENT": round(sum(map(correct, non_cur)) / len(non_cur), 3)}
    if L == 4:
        s["acc30_all"] = round(sum(map(correct, rows)) / len(rows), 3)
    for lab in LABELS:
        g = [r for r in rows if gt(r["sample_id"])[0] == lab]
        if lab == "CURRENT" and L == 3:
            continue
        s[f"recall_{lab}"] = f"{sum(map(correct, g))}/{len(g)}"
        p = [r for r in rows if r["pred_label"] == lab]
        s[f"precision_{lab}"] = f"{sum(1 for r in p if gt(r['sample_id'])[0] == lab)}/{len(p)}"
    sh = [r for r in rows if gt(r["sample_id"])[0] == "SHIFT" and r["pred_label"] == "SHIFT"]
    s["shift_id_correct"] = f"{sum(1 for r in sh if r['pred_agenda_id'] == gt(r['sample_id'])[1])}/{len(sh)}"
    s["cur_outputs"] = ",".join(f"{r['sample_id']}:{r['pred_label']}" for r in cur)
    fin = [(r.get("intervene_final"), gt_intervene(r)) for r in rows]
    s["unneeded_intervene"] = sum(1 for p, g in fin if p and not g)
    s["missed_intervene"] = sum(1 for p, g in fin if g and not p)
    s["off_false_alarm_ids"] = ",".join(r["sample_id"] for r in rows if r["pred_label"] == "OFF" and gt(r["sample_id"])[0] != "OFF")
    s["off_missed_ids"] = ",".join(r["sample_id"] for r in rows if gt(r["sample_id"])[0] == "OFF" and r["pred_label"] != "OFF")
    for f, lab in (("prompt_n", "in_tok"), ("predicted_n", "out_tok")):
        s[f"{lab}_mean"] = round(statistics.mean(r[f] for r in rows if r[f] is not None), 1)
    s["ttft_p50_ms"] = pct([r["ttft_ms"] for r in rows], 50)
    s["total_p50_ms"] = pct([r["total_ms"] for r in rows], 50)
    s["total_p95_ms"] = pct([r["total_ms"] for r in rows], 95)
    s["gpu_temp_max_c"] = max((r["gpu_temp_max_c"] or 0) for r in rows)
    s["gpu_clk_mhz_mean"] = round(statistics.mean(r["gpu_clk_mhz_avg"] for r in rows if r["gpu_clk_mhz_avg"]), 0)
    s["mem_available_min_mb"] = min(r["mem_available_min_mb"] for r in rows if r["mem_available_min_mb"])
    if rows[0]["config"]["O"] == "O1":
        s["model_gate_vs_rule_mismatch"] = sum(1 for r in rows if r["parse_ok"] and r["intervene_model"] != r["intervene_code_gate"])
    return s


grid = load("grid.jsonl")
by = collections.defaultdict(list)
for r in grid:
    by[r["condition"]].append(r)
summ = [summarize(v, k) for k, v in by.items()]
base = {r["sample_id"]: correct(r) for r in by.get("Q1_O3_L4", [])}
for s in summ:
    rows = sorted(by[s["condition"]], key=lambda r: r["sample_id"])
    if s["L"] == 4 and base:
        s["mcnemar_p_vs_baseline"] = mcnemar_p([base[r["sample_id"]] for r in rows], [correct(r) for r in rows])
fields = list(dict.fromkeys(k for s in summ for k in s))
with open(os.path.join(OUTD, "grid_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summ)

# confusion matrices
conf = {}
for k, v in by.items():
    m = collections.Counter((gt(r["sample_id"])[0], r["pred_label"] or "PARSE_FAIL") for r in v)
    conf[k] = {f"{a}->{b}": c for (a, b), c in sorted(m.items())}

# per-sample table (predictions of every condition vs answer)
with open(os.path.join(OUTD, "per_sample.csv"), "w", newline="", encoding="utf-8-sig") as f:
    names = list(by)
    w = csv.writer(f); w.writerow(["sample_id", "정답", "전환안건", "난도태그", "변화후경과턴"] + names)
    for sid in sorted(key):
        g, gid = gt(sid)
        row = [sid, g, gid or "", key[sid]["난도태그"], key[sid]["마지막턴까지변화후경과_턴수"]]
        for n in names:
            r = next((x for x in by[n] if x["sample_id"] == sid), None)
            row.append("" if not r else (f"{r['pred_label']}{r['pred_agenda_id'] or ''}" + ("" if correct(r) else " ✗")))
        w.writerow(row)

# N analysis: does the window include at least one pre-change turn?
n_an = []
for n in [1, 2, 3, 4, 6, 7]:
    cname = "Q1_O3_L4" if n == 6 else f"Q3_N{n}"
    for r in by.get(cname, []):
        k = key[r["sample_id"]]
        if not k["마지막턴까지변화후경과_턴수"]:
            cov = "CURRENT(no change)"
        else:
            cov = "pre-change turn included" if n >= int(k["마지막턴까지변화후경과_턴수"]) + 1 else "post-change turns only"
        n_an.append({"N": n, "coverage": cov, "label": gt(r["sample_id"])[0], "correct": correct(r)})
agg = collections.defaultdict(lambda: [0, 0])
for x in n_an:
    a = agg[(x["N"], x["coverage"])]; a[0] += x["correct"]; a[1] += 1
n_tab = [{"N": n, "coverage": c, "correct": f"{a[0]}/{a[1]}"} for (n, c), a in sorted(agg.items())]

# tag analysis for baseline and a few conditions
tag = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
for k_, v in by.items():
    for r in v:
        for t in key[r["sample_id"]]["난도태그"].split(";"):
            a = tag[k_][t]; a[0] += correct(r); a[1] += 1

# gate perturbation: does elapsed time change the TYPE judgment?
gate = {}
o1 = {r["sample_id"]: r for r in by.get("Q1_O1_L4", [])}
for t in ("Q1gate_O1_L4_t30", "Q1gate_O1_L4_t300"):
    v = by.get(t, [])
    gate[t] = {"type_changed_vs_original_secs": sum(1 for r in v if o1.get(r["sample_id"]) and r["pred_label"] != o1[r["sample_id"]]["pred_label"]),
               "n": len(v)}
t30 = {r["sample_id"]: r["pred_label"] for r in by.get("Q1gate_O1_L4_t30", [])}
gate["t30_vs_t300_type_changed"] = sum(1 for r in by.get("Q1gate_O1_L4_t300", []) if t30.get(r["sample_id"]) != r["pred_label"])

# cache runs
cache = []
for tagn in ("alone", "load"):
    rows = load(f"cache_{tagn}.jsonl")
    for c in sorted({r["condition"] for r in rows}):
        v = [r for r in rows if r["condition"] == c]
        first = [r for i, r in enumerate(v) if i == 0 or v[i - 1]["meeting_id"] != r["meeting_id"]]
        rest = [r for r in v if r not in first]
        same = sum(1 for r in v if by.get(c) and next(x for x in by[c] if x["sample_id"] == r["sample_id"])["pred_label"] == r["pred_label"])
        cache.append({"run": tagn, "condition": c, "n": len(v), "prompt_tok_processed_mean": round(statistics.mean(r["prompt_n"] for r in v), 1),
                      "prompt_tok_processed_mean_after_first": round(statistics.mean(r["prompt_n"] for r in rest), 1) if rest else None,
                      "ttft_p50_ms": pct([r["ttft_ms"] for r in v], 50), "total_p50_ms": pct([r["total_ms"] for r in v], 50),
                      "total_p95_ms": pct([r["total_ms"] for r in v], 95),
                      "total_p50_ms_after_first": pct([r["total_ms"] for r in rest], 50),
                      "same_label_as_nocache": f"{same}/{len(v)}", "acc_strict": f"{sum(map(correct, v))}/{len(v)}",
                      "mem_available_min_mb": min(r["mem_available_min_mb"] for r in v if r["mem_available_min_mb"]),
                      "gpu_temp_max_c": max((r["gpu_temp_max_c"] or 0) for r in v)})
if cache:
    with open(os.path.join(OUTD, "cache_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(cache[0])); w.writeheader(); w.writerows(cache)

json.dump({"summary": summ, "confusion": conf, "n_coverage": n_tab, "tags": {k: {t: f"{a[0]}/{a[1]}" for t, a in v.items()} for k, v in tag.items()},
           "gate_perturbation": gate, "cache": cache}, open(os.path.join(OUTD, "scores.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for s in summ:
    print({k: s[k] for k in ("condition", "parse_ok", "acc24_nonCURRENT", "acc30_all", "in_tok_mean", "out_tok_mean", "total_p50_ms", "total_p95_ms",
                             "unneeded_intervene", "missed_intervene", "mcnemar_p_vs_baseline") if k in s})
print(json.dumps({"n_coverage": n_tab, "gate": gate, "cache": cache}, ensure_ascii=False, indent=0))
