#!/usr/bin/env python3
"""Score E-series results on the PC (answer keys never on the board).
  cases : python e_score.py cases <raw.jsonl>[,...] <answer_key.csv> <out_dir> [baseline_config]
  gate  : python e_score.py gate <replay.jsonl> <data_dir> <key_dir> <gate_sequences.jsonl> <out_dir> [cooldowns=120,180]
Label map: SHIFT->AGENDA_SHIFT, OFF->OFF_AGENDA, SOCIAL->SOCIAL, CURRENT->ON_AGENDA.
Metrics per plan §5: accuracy, macro-F1, per-class P/R, confusion, wrong agenda update, OFF miss, SOCIAL->OFF,
unneeded intervention (CPU gate OFF & elapsed>=cooldown, or model 'intervene' for combined task), JSON/schema failures,
tokens and wall_ms P50/P95, share finished within 5 s / 10 s."""
import collections, csv, json, math, os, statistics, sys

MAP = {"SHIFT": "AGENDA_SHIFT", "OFF": "OFF_AGENDA", "SOCIAL": "SOCIAL", "CURRENT": "ON_AGENDA"}
T4 = ["AGENDA_SHIFT", "OFF_AGENDA", "SOCIAL", "ON_AGENDA"]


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


def cases(raws, keyf, outd, base=None):
    os.makedirs(outd, exist_ok=True)
    K = {r["sample_id"]: r for r in csv.DictReader(open(keyf, encoding="utf-8-sig"))}
    rows = [json.loads(l) for p in raws.split(",") for l in open(p, encoding="utf-8") if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["config"], r["rep"])].append(r)

    def g(r):
        k = K[r["sample_id"].split("@")[0]]; return MAP[k["gold_label"]], (int(k["gold_agenda_id"]) if k["gold_agenda_id"] else None)

    def ok(r):
        gt, gid = g(r); return r["pred_type"] == gt and (gt != "AGENDA_SHIFT" or r["pred_agenda_id"] == gid)

    def gold_int(r):
        return g(r)[0] == "OFF_AGENDA" and r["elapsed_sec"] is not None and r["elapsed_sec"] >= r["cooldown_sec"]

    def pred_int(r):
        if r["params"]["task"] == "combined":
            return bool(r.get("pred_intervene"))
        return r["pred_type"] == "OFF_AGENDA" and r["elapsed_sec"] is not None and r["elapsed_sec"] >= r["cooldown_sec"]

    out = []
    for (cfg, rep), v in sorted(by.items()):
        v.sort(key=lambda r: r["sample_id"]); p = v[0]["params"]; mode = p["mode"]
        sup = [r for r in v if g(r)[0] in (T4 if mode == "four" else T4[:3])]
        labs = T4 if mode == "four" else T4[:3]
        s = {"config": cfg, "rep": rep, "mode": mode, "task": p["task"], "format": p["format"], "agenda_style": p["agenda_style"],
             "window": p["window"], "time_style": p["time_style"], "response_style": p["response_style"], "n": len(v),
             "valid_json": sum(r["valid_json"] for r in v), "schema_valid": sum(r["schema_valid"] for r in v),
             "acc_all(4종 정답 기준)": round(sum(map(ok, v)) / len(v), 3), "acc_supported": round(sum(map(ok, sup)) / len(sup), 3)}
        f1s = []
        for lab in labs:
            tp = sum(1 for r in sup if r["pred_type"] == lab and g(r)[0] == lab and ok(r)); pp = sum(1 for r in sup if r["pred_type"] == lab)
            gp = sum(1 for r in sup if g(r)[0] == lab); P = tp / pp if pp else 0; Rr = tp / gp if gp else 0
            f1 = 2 * P * Rr / (P + Rr) if P + Rr else 0; f1s.append(f1)
            s[f"{lab}_P"] = f"{tp}/{pp}"; s[f"{lab}_R"] = f"{tp}/{gp}"; s[f"{lab}_F1"] = round(f1, 3)
        s["macroF1"] = round(sum(f1s) / len(f1s), 3)
        sh = [r for r in v if g(r)[0] == "AGENDA_SHIFT"]
        s["shift_id_exact"] = f"{sum(1 for r in sh if ok(r))}/{len(sh)}"
        s["wrong_agenda_update"] = sum(1 for r in v if r["pred_type"] == "AGENDA_SHIFT" and not (g(r)[0] == "AGENDA_SHIFT" and r["pred_agenda_id"] == g(r)[1]))
        s["OFF_miss"] = sum(1 for r in v if g(r)[0] == "OFF_AGENDA" and r["pred_type"] != "OFF_AGENDA")
        s["SOCIAL_to_OFF"] = sum(1 for r in v if g(r)[0] == "SOCIAL" and r["pred_type"] == "OFF_AGENDA")
        s["ON_AGENDA_false_alert"] = sum(1 for r in v if g(r)[0] == "ON_AGENDA" and pred_int(r))
        s["unneeded_intervene"] = sum(1 for r in v if pred_int(r) and not gold_int(r))
        s["missed_intervene"] = sum(1 for r in v if gold_int(r) and not pred_int(r))
        if p["task"] == "combined":
            s["intervene_correct"] = f"{sum(1 for r in v if pred_int(r) == gold_int(r))}/{len(v)}"
        w = [r["wall_ms"] for r in v]
        s["prompt_tok_p50"] = pct([(r["prompt_n"] or 0) + (r["cache_n"] or 0) for r in v], 50)
        s["out_tok_mean"] = round(statistics.mean(r["predicted_n"] or 0 for r in v), 1)
        s["wall_p50"] = pct(w, 50); s["wall_p95"] = pct(w, 95); s["wall_max"] = max(w)
        s["within5s"] = round(sum(x <= 5000 for x in w) / len(w), 3); s["within10s"] = round(sum(x <= 10000 for x in w) / len(w), 3)
        s["hist_turns_mean"] = round(statistics.mean(r["history_turns"] for r in v), 2)
        s["gpu_temp_max"] = max((r.get("gpu_temp_max_c") or 0) for r in v)
        s["confusion"] = dict(sorted(collections.Counter(f"{g(r)[0]}->{r['pred_type']}" for r in v).items()))
        out.append(s)
    if base:
        bmap = {r["sample_id"]: ok(r) for (c, rep), v in by.items() if c == base and rep == 0 for r in v}
        for s in out:
            v = by[(s["config"], s["rep"])]; ids = [r["sample_id"] for r in v if r["sample_id"] in bmap]
            cv = {r["sample_id"]: ok(r) for r in v}
            pv, win, lose = mcnemar([bmap[i] for i in ids], [cv[i] for i in ids]); s["vs_base_p"] = pv; s["vs_base_win/lose"] = f"{win}/{lose}"
    # per-tag and per-sample
    tag = []
    for (cfg, rep), v in by.items():
        agg = collections.defaultdict(lambda: [0, 0])
        for r in v:
            for t in K[r["sample_id"].split("@")[0]]["difficulty_tags"].split(";"):
                agg[t][0] += ok(r); agg[t][1] += 1
        tag += [{"config": cfg, "rep": rep, "tag": t, "correct": a, "n": b} for t, (a, b) in sorted(agg.items())]
    json.dump({"summary": out, "tags": tag}, open(f"{outd}/scores.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    flds = list(dict.fromkeys(k for s in out for k in s if k != "confusion"))
    with open(f"{outd}/summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=flds, extrasaction="ignore"); w.writeheader(); w.writerows(out)
    # reproducibility across repeats (same config, different rep)
    reps = collections.defaultdict(dict)
    for (cfg, rep), v in by.items():
        for r in v:
            reps[cfg].setdefault(r["sample_id"], {})[rep] = (r["pred_type"], r["pred_agenda_id"])
    repro = {cfg: f"{sum(1 for d in m.values() if len(set(d.values())) == 1)}/{len(m)}" for cfg, m in reps.items() if any(len(d) > 1 for d in m.values())}
    for s in out:
        print({k: s[k] for k in ("config", "rep", "valid_json", "schema_valid", "acc_all(4종 정답 기준)", "acc_supported", "macroF1", "shift_id_exact",
                                 "wrong_agenda_update", "OFF_miss", "SOCIAL_to_OFF", "ON_AGENDA_false_alert", "unneeded_intervene", "missed_intervene",
                                 "prompt_tok_p50", "out_tok_mean", "wall_p50", "wall_p95", "vs_base_p") if k in s})
    if repro:
        print("reproducibility (identical across repeats):", repro)
        json.dump(repro, open(f"{outd}/reproducibility.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------- gates (package policies)
def gate_run(turns, policy, cooldown, prior=None):
    """Same logic as package gate_simulator.run; turns: [{'t_sec','type'}]"""
    last_at = None if prior is None else -prior
    streak = 0; start = None; alerted = False; ev = []
    for i, t in enumerate(turns):
        time_, typ = t["t_sec"], t["type"]
        if typ != "OFF_AGENDA":
            streak = 0; start = None; alerted = False; continue
        if streak == 0:
            start = time_
        streak += 1
        cool = last_at is None or time_ - last_at >= cooldown
        ready = policy == "G1" or (policy == "G2" and streak >= 2) or (policy == "G3" and streak >= 2 and time_ - start >= 20)
        if cool and ready and not alerted:
            ev.append(i); last_at = time_; alerted = True
    return ev


def gate(replay, dd, kd, gseq, outd, cools="120,180"):
    os.makedirs(outd, exist_ok=True); rows = [json.loads(l) for l in open(replay, encoding="utf-8") if l.strip()]
    res = []
    for cd in map(int, cools.split(",")):
        # (A) package gate_sequences.jsonl: gold types, rule only
        for pol in ("G1", "G2", "G3"):
            alerts = single = 0
            for l in open(gseq, encoding="utf-8"):
                s = json.loads(l); T = [{"t_sec": t["t_sec"], "type": t["gold_type"]} for t in s["turns"]]
                ev = gate_run(T, pol, cd, s["prior_intervention_elapsed_sec_at_start"])
                singles = [i for i, t in enumerate(T) if t["type"] == "OFF_AGENDA" and (i == 0 or T[i - 1]["type"] != "OFF_AGENDA") and (i == len(T) - 1 or T[i + 1]["type"] != "OFF_AGENDA")]
                alerts += len(ev); single += sum(i in singles for i in ev)
            res.append({"source": "A. gate_sequences(구형 24개, 정답 라벨, 규칙만)", "cooldown": cd, "policy": pol, "alerts": alerts, "single_turn_off_alerts": single})
        # (B)/(C) full meetings: gold-label rule vs Qwen predicted types (closed loop)
        for cfg in sorted({r["config"] for r in rows}):
            for mid in sorted({r["meeting_id"] for r in rows if r["config"] == cfg}):
                K = {int(k["turn_id"]): k for k in csv.DictReader(open(f"{kd}/meeting_full_{mid}_key.csv", encoding="utf-8-sig"))}
                R = sorted([r for r in rows if r["config"] == cfg and r["meeting_id"] == mid], key=lambda r: r["turn_id"])
                gold_T = [{"t_sec": r["end_sec"], "type": ("OFF_AGENDA" if K[r["turn_id"]]["gold_state"] == "OFF" else "SOCIAL" if K[r["turn_id"]]["gold_state"] == "SOCIAL" else "ON_AGENDA")} for r in R]
                pred_T = [{"t_sec": r["end_sec"], "type": (r.get("pred_type") or "INVALID") if r["called"] else "ON_AGENDA"} for r in R]
                segs = []; st = None
                for i, t in enumerate(gold_T):
                    if t["type"] == "OFF_AGENDA" and st is None:
                        st = i
                    if t["type"] != "OFF_AGENDA" and st is not None:
                        segs.append((st, i - 1)); st = None
                if st is not None:
                    segs.append((st, len(gold_T) - 1))
                for src, T in (("B. 연속 회의, 정답 라벨 + 규칙(모델 아님)", gold_T), (f"C. 연속 회의, Qwen 예측({cfg}) + 규칙", pred_T)):
                    for pol in ("G1", "G2", "G3"):
                        ev = gate_run(T, pol, cd)
                        unneeded = sum(1 for i in ev if gold_T[i]["type"] != "OFF_AGENDA")
                        caught = []; dts = []; dss = []
                        for a, b in segs:
                            h = [i for i in ev if a <= i <= b]
                            if h:
                                caught.append(1); dts.append(h[0] - a); dss.append(round(gold_T[h[0]]["t_sec"] - gold_T[a]["t_sec"], 1))
                        res.append({"source": src, "meeting": mid, "cooldown": cd, "policy": pol, "alerts": len(ev), "unneeded": unneeded,
                                    "OFF_segments": len(segs), "caught": len(caught), "missed": len(segs) - len(caught),
                                    "delay_turns": dts, "delay_sec": dss})
    json.dump(res, open(f"{outd}/gate_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(f"{outd}/gate_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in res for k in r))); w.writeheader(); w.writerows(res)
    for r in res:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "cases":
        cases(*sys.argv[2:])
    else:
        gate(*sys.argv[2:])
