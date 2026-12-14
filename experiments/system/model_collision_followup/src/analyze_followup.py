#!/usr/bin/env python3
"""Analyze follow-up pipeline runs (logs/<group>/<run>/). Uses only logged monotonic timestamps and the scenario
ground truth. Writes results/summary/<run>.json and prints a compact line per run.
Usage: analyze_followup.py [run_dir ...]   (default: every run under logs/ except smoke)"""
import csv, difflib, glob, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.expanduser("~/rubik-model-collision")


def jl(d, name):
    p = f"{d}/{name}"
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p, encoding="utf-8", errors="replace"):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def st(v, ms=False):
    v = [x for x in v if x is not None]
    if not v:
        return None
    k = 1000.0 if ms else 1.0
    a = np.array(v, float) * k
    return {"n": len(a), "p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3), "max": round(float(a.max()), 3), "mean": round(float(a.mean()), 3)}


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def slope_per_min(ts, ys):
    if len(ts) < 3:
        return None
    return round(float(np.polyfit((np.array(ts) - ts[0]) / 60, ys, 1)[0]), 4)


class Run:
    def __init__(self, d):
        self.d = d
        self.cfg = json.load(open(f"{d}/config.json"))
        self.meta = json.load(open(f"{d}/run_meta.json")) if os.path.exists(f"{d}/run_meta.json") else {}
        main = jl(d, "main.jsonl")
        self.t0 = next(e["t0"] for e in main if e["ev"] == "t0")
        self.status = next((e for e in main if e["ev"] == "exit"), {})
        sc = json.load(open(self.cfg["scenario_json"]))
        self.loop_s, loops = sc["duration_s"], self.cfg["loops"]
        self.dur = min(loops * self.loop_s, self.cfg.get("duration_s", 1e9))
        ev = []
        for L in range(loops):
            for e in sc["events"]:
                a = self.t0 + L * self.loop_s + e["start"]
                if a - self.t0 < self.dur:
                    ev.append(dict(e, on=a, off=self.t0 + L * self.loop_s + e["end"], uid=e["utterance_id"] + 1000 * L))
        self.events = sorted(ev, key=lambda e: e["on"])
        # speech regions: merge events overlapping or separated by < 0.45 s (VAD end hangover is 0.40 s)
        reg = []
        for e in self.events:
            if reg and e["on"] < reg[-1]["off"] + 0.45:
                reg[-1]["off"] = max(reg[-1]["off"], e["off"]); reg[-1]["uids"].append(e["uid"])
            else:
                reg.append({"on": e["on"], "off": e["off"], "uids": [e["uid"]]})
        self.regions = reg
        self.vad = jl(d, "vad.jsonl")
        self.asr = jl(d, "asr.jsonl")

    def region_of_t(self, t, pre=0.3, post=1.0):
        for r in self.regions:
            if r["on"] - pre <= t <= r["off"] + post:
                return r
        return None


# ------------------------------------------------------------------------------------------------ metrics
def vad_metrics(R):
    rows = list(csv.DictReader(open(f"{R.d}/vad_chunks.csv")))
    t_cap = np.array([float(r["t_cap"]) for r in rows]); t_send = np.array([float(r["t_send"]) for r in rows])
    t_deq = np.array([float(r["t_deq"]) for r in rows]); t_done = np.array([float(r["t_done"]) for r in rows])
    q = np.array([int(r["qsize"]) for r in rows])
    seqs = np.array([int(r["seq"]) for r in rows])
    drops = int(sum(e.get("missing", 0) for e in R.vad if e["ev"] == "drop"))
    gaps = int(np.sum(np.diff(seqs) != 1)) if len(seqs) > 1 else 0
    starts = [e for e in R.vad if e["ev"] == "start"]; ends = [e for e in R.vad if e["ev"] == "end"]
    endmap = {e["utt"]: e["t_det"] for e in ends}
    segs = [(e["t_det"], endmap.get(e["utt"], 1e18)) for e in starts]      # VAD speech segments (detection times)
    st_lat, en_lat, missed, cont = [], [], 0, 0
    for r in R.regions:
        s = [e for e in starts if r["on"] - 0.3 <= e["t_det"] <= r["on"] + 1.5]
        active = any(a < r["on"] - 0.3 and b > r["on"] for a, b in segs)   # VAD still in speech from earlier talk
        if s:
            st_lat.append(s[0]["t_det"] - r["on"])
        elif active:
            cont += 1
        else:
            missed += 1
        en = [e for e in ends if r["off"] - 0.3 <= e["t_det"] <= r["off"] + 2.5]
        if en:
            en_lat.append(en[0]["t_det"] - r["off"])
    false_tr = [e for e in starts if R.region_of_t(e["t_det"]) is None]
    return {"chunks": len(rows), "proc_ms": st(t_done - t_deq, True), "chunk_e2e_ms": st(t_done - t_cap, True),
            "ipc_queue_ms": st(t_deq - t_send, True), "deadline_miss_20ms": int(np.sum((t_done - t_cap) > 0.020)),
            "queue_max": int(q.max()) if len(q) else None, "queue_slope_per_min": slope_per_min(list(t_cap), list(q)),
            "dropped_chunks": drops, "seq_gaps": gaps, "regions": len(R.regions), "start_latency_ms": st(st_lat, True),
            "end_latency_ms": st(en_lat, True), "missed_regions": missed, "continued_regions": cont,
            "false_triggers": len(false_tr), "false_trigger_times_s": [round(e["t_det"] - R.t0, 2) for e in false_tr][:20]}


def asr_metrics(R):
    vs = {e["utt"]: e for e in R.vad if e["ev"] == "start"}
    ve = {e["utt"]: e for e in R.vad if e["ev"] == "end"}
    send = {e["utt"]: e for e in R.vad if e["ev"] == "asr_send_start"}
    ws = {e["utt"]: e for e in R.asr if e.get("type") == "start"}
    parts, fin = {}, {}
    for e in R.asr:
        if e.get("type") == "partial":
            parts.setdefault(e["utt"], []).append(e)
        elif e.get("type") == "final":
            fin[e["utt"]] = e
    v2a, v2send, fp, fl, rtf, rtf_part, wait, loss = [], [], [], [], [], [], [], []
    for u, s in vs.items():
        if u in ws:
            v2a.append(ws[u]["t"] - s["t_det"])
        if u in send:
            v2send.append(send[u]["t"] - s["t_det"])
        if u in parts:
            fp.append(parts[u][0]["t_dec_end"] - s["t_det"])
            rtf_part += [(p["t_dec_end"] - p["t_dec_start"]) / p["audio_sec"] for p in parts[u] if p["audio_sec"] > 0]
        if u in fin and u in ve:
            f = fin[u]
            fl.append(f["t_dec_end"] - ve[u]["t_det"]); wait.append(f["t_dec_start"] - ve[u]["t_det"])
            if f["audio_sec"] > 0:
                rtf.append((f["t_dec_end"] - f["t_dec_start"]) / f["audio_sec"])
            if u in send:
                expected = (ve[u]["seq"] - send[u]["first_seq"] + 1) * 0.02
                loss.append(round(expected - f["audio_sec"], 3))
    # sanity CER: VAD utterances that cover exactly one ground-truth single/rapid utterance
    cer = []
    for u, s in vs.items():
        if u not in fin or u not in ve:
            continue
        cov = [e for e in R.events if e["kind"] in ("single", "rapid") and s["t_det"] - 0.5 <= e["on"] + 0.2 and e["off"] <= ve[u]["t_det"] + 0.1
               and e["on"] >= s["t_det"] - 1.5]
        if len(cov) == 1:
            ref = re.sub(r"[\s\W]", "", cov[0]["text"]); hyp = re.sub(r"[\s\W]", "", fin[u]["text"])
            if ref:
                cer.append(lev(ref, hyp) / len(ref))
    log = open(f"{R.d}/whisper_worker.log", errors="replace").read() if os.path.exists(f"{R.d}/whisper_worker.log") else ""
    loads = re.findall(r'"load_sec":([0-9.]+)', log)
    return {"utterances": len(vs), "finals": len(fin), "vad_to_asr_start_ms": st(v2a, True), "vad_to_send_ms": st(v2send, True),
            "first_partial_ms": st(fp, True), "final_after_vad_end_ms": st(fl, True), "final_queue_wait_ms": st(wait, True),
            "rtf_final": st(rtf), "rtf_partial": st(rtf_part),
            "audio_loss_sec": {"max": max(loss) if loss else None, "n_utts_lossy": sum(1 for x in loss if x > 0.021)},
            "model_loads": len(loads), "model_load_sec": float(loads[0]) if loads else None,
            "sanity_cer": st(cer), "sanity_cer_note": "character error rate vs Zeroth reference text, digits/number words not normalized; sanity only",
            "worker_exit": R.status.get("status", {}).get("whisper_ext")}


def proc_metrics(R, t_from=None, t_to=None):
    p = f"{R.d}/system/process_metrics.csv"
    if not os.path.exists(p):
        return {}
    # monitor timestamps are wall-clock; map via run_meta (start wall) is not needed: use relative order only
    by = {}
    for r in csv.DictReader(open(p)):
        cl = r["cmdline"]
        k = ("whisper_worker" if "whisper_worker" in cl else "odaslive" if "odaslive" in cl else
             "llama-server" if "llama-server" in cl else "pipeline" if "pipeline.py" in cl else "ffmpeg" if r["comm"] == "ffmpeg" else None)
        if not k:
            continue
        by.setdefault((k, r["pid"]), []).append(r)
    out = {}
    for (k, pid), rs in by.items():
        rss = [float(r["rss_mb"]) for r in rs]; cpu = [float(r["cpu_pct"]) for r in rs]
        pss = [float(r["pss_mb"]) for r in rs if r.get("pss_mb")]
        e = out.setdefault(k, {"pids": 0, "cpu_avg_pct": 0.0, "cpu_p95_pct": 0.0, "rss_max_mb": 0.0, "pss_max_mb": 0.0,
                               "rss_first_last_mb": None, "pss_first_last_mb": None})
        e["pids"] += 1
        e["cpu_avg_pct"] = round(e["cpu_avg_pct"] + float(np.mean(cpu)), 1)
        e["cpu_p95_pct"] = round(max(e["cpu_p95_pct"], float(np.percentile(cpu, 95))), 1)
        e["rss_max_mb"] = round(max(e["rss_max_mb"], max(rss)), 1)
        if pss:
            e["pss_max_mb"] = round(max(e["pss_max_mb"], max(pss)), 1)
        if k in ("whisper_worker", "llama-server", "odaslive"):
            e["rss_first_last_mb"] = [rss[min(5, len(rss) - 1)], rss[-1]]
            e["pss_first_last_mb"] = [pss[min(5, len(pss) - 1)], pss[-1]] if pss else None
            e["rss_slope_mb_per_min"] = slope_per_min([float(r["timestamp"]) for r in rs], rss)
    return out


def system_metrics(R):
    p = f"{R.d}/system/system_metrics.csv"
    if not os.path.exists(p):
        return {}
    rows = list(csv.DictReader(open(p)))
    if not rows:
        return {}
    f = lambda c: [float(r[c]) for r in rows if r.get(c) not in (None, "", "not_available")]
    out = {"samples": len(rows), "mem_available_min_mb": round(min(f("mem_available_kb")) / 1024),
           "swap_max_mb": round(max(f("swap_used_kb")) / 1024), "cpu_total": st(f("cpu_total_pct"))}
    cl = {"a55_0-3": range(0, 4), "a78_4-6": range(4, 7), "a78_7": range(7, 8)}
    if "cpu0_util_pct" in rows[0]:
        out["core_util_avg_pct"] = {f"cpu{i}": round(float(np.mean(f(f"cpu{i}_util_pct"))), 1) for i in range(8)}
        out["cluster_util_avg_pct"] = {k: round(float(np.mean([np.mean(f(f"cpu{i}_util_pct")) for i in v])), 1) for k, v in cl.items()}
    out["cluster_freq_avg_mhz"] = {k: round(float(np.mean([np.mean(f(f"cpu{i}_freq_mhz")) for i in v]))) for k, v in cl.items()}
    gb = f("gpu_busy_pct")
    out["gpu_busy_avg"] = round(float(np.mean(gb)), 1) if gb else None
    out["gpu_clk_min"] = min(f("gpu_clk_mhz")) if f("gpu_clk_mhz") else None
    out["gpu_pwrlevel_max"] = max(f("gpu_thermal_pwrlevel")) if f("gpu_thermal_pwrlevel") else None
    tr = list(csv.DictReader(open(f"{R.d}/system/thermal_metrics.csv")))
    grp = {"cpu": r"^cpu\d+-thermal$", "gpu": r"^gpuss", "nsp": r"^nspss", "ddr": r"^ddr"}
    out["temp_max_c"] = {}
    for g, rx in grp.items():
        cols = [c for c in tr[0] if re.search(rx, c)]
        out["temp_max_c"][g] = round(max(float(r[c]) for r in tr for c in cols if r[c]) / 1000, 1)
    gcols = [c for c in tr[0] if re.search(grp["gpu"], c)]
    gpu_t = [max(float(r[c]) for c in gcols) / 1000 for r in tr]
    out["gpu_ge_95c_seconds"] = sum(1 for x in gpu_t if x >= 95.0)
    oom = open(f"{R.d}/system/dmesg_oom.log", errors="replace").read() if os.path.exists(f"{R.d}/system/dmesg_oom.log") else ""
    out["oom_events"] = len(re.findall(r"(?i)out of memory|oom-kill|killed process", oom))
    return out


def odas_metrics(R):
    o = jl(R.d, "odas.jsonl")
    rate = [e for e in o if e["ev"] == "rate"]; feed = [e for e in o if e["ev"] == "feed"]
    prod = [e for e in jl(R.d, "producer.jsonl") if e["ev"] in ("stat", "end")]
    out = {"outputs_total": rate[-1]["outputs"] if rate else 0}
    if len(rate) > 2:
        out["outputs_per_sec"] = round((rate[-1]["outputs"] - rate[0]["outputs"]) / (rate[-1]["t"] - rate[0]["t"]), 2)
        out["latency_p50_of_1s_p50_ms"] = round(float(np.median([e["lat_p50_ms"] for e in rate])), 2)
        out["latency_max_ms"] = round(max(e["lat_max_ms"] for e in rate), 2)
        out["latency_slope_ms_per_min"] = slope_per_min([e["t"] for e in rate], [e["lat_p50_ms"] for e in rate])
        out["active_frac"] = round(sum(1 for e in rate if e["active"]) / len(rate), 3)
    if feed:
        out["feed_queue_max"] = max(e["qsize"] for e in feed)
        out["feed_lag_max_ms"] = max(e["feed_lag_ms"] for e in feed)
        out["write_block_max_ms"] = max(e["write_block_max_ms"] for e in feed)
        out["odas_alive_all"] = all(e["odas_alive"] for e in feed)
    out["odas_input_drops"] = prod[-1].get("odas_drop") if prod else None
    ex = [e for e in o if e["ev"] == "exit"]
    out["exit"] = ex[0] if ex else None
    return out


def tts_metrics(R):
    t = jl(R.d, "tts.jsonl")
    sy = [e for e in t if e["ev"] == "synth"]
    return {"synth": len(sy), "rtf": st([e["rtf"] for e in sy]), "synth_ms": st([e["synth_ms"] for e in sy])}


def qwen_metrics(R):
    q = jl(R.d, "qwen.jsonl")
    res = [e for e in q if e["ev"] == "result"]
    done = [e for e in res if not e["cancelled"] and not e["err"]]
    canc = [e for e in q if e["ev"] == "cancel"]
    srv = open(f"{R.d}/qwen_server.log", errors="replace").read() if os.path.exists(f"{R.d}/qwen_server.log") else ""
    out = {"requests": len(res), "completed": len(done), "cancelled": len([e for e in res if e["cancelled"]]),
           "errors_not_cancel": len([e for e in res if e["err"] and not e["cancelled"]]),
           "ttft_ms": st([e["ttft_ms"] for e in done]), "total_ms": st([e["total_ms"] for e in done]),
           "prompt_n": st([e["prompt_n"] for e in done]), "json_valid": sum(1 for e in done if e["json_valid"]),
           "server_cancel_log_lines": len(re.findall(r"cancel_tasks: cancel task", srv)),
           "server_crash": R.status.get("status", {}).get("llama_ext") not in (0, -15, None)}
    if canc:
        out["cancel_close_to_server_idle_ms"] = st([e["close_to_idle_ms"] for e in canc])
        out["cancel_cmd_to_server_idle_ms"] = st([(e["t_server_idle"] - e["t_cmd"]) * 1000 for e in canc if e["t_server_idle"]])
    return out


def cancel_trials(R):
    dec = jl(R.d, "decision.jsonl"); q = jl(R.d, "qwen.jsonl")
    reqs = {e["rid"]: e for e in dec if e["ev"] == "qwen_req"}
    creq = [e for e in dec if e["ev"] == "qwen_cancel_req"]
    canc = {e["rid"]: e for e in q if e["ev"] == "cancel"}
    res = [e for e in q if e["ev"] == "result"]
    vs = {e["utt"]: e for e in R.vad if e["ev"] == "start"}
    send = {e["utt"]: e for e in R.vad if e["ev"] == "asr_send_start"}
    ws = {e["utt"]: e for e in R.asr if e.get("type") == "start"}
    sysr = list(csv.DictReader(open(f"{R.d}/system/system_metrics.csv"))) if os.path.exists(f"{R.d}/system/system_metrics.csv") else []
    # system_metrics timestamps are wall-clock; convert mono -> wall with run_meta start pair
    off = None
    if R.meta.get("t_start_mono") and R.meta.get("t_start_wall"):
        import datetime
        off = datetime.datetime.strptime(R.meta["t_start_wall"], "%Y-%m-%dT%H:%M:%S").timestamp() - R.meta["t_start_mono"]
    trials = []
    for c in creq:
        u = c["utt"]; v = vs.get(u)
        reg = R.region_of_t(v["t_det"], pre=0.3, post=0) if v else None
        k = canc.get(c["rid"], {})
        tr = {"rid": c["rid"], "utt": u, "speech_to_vad_ms": round((v["t_det"] - reg["on"]) * 1000, 1) if v and reg else None,
              "vad_to_asr_start_ms": round((ws[u]["t"] - v["t_det"]) * 1000, 1) if u in ws and v else None,
              "vad_to_cancel_req_ms": c.get("vad_to_cancel_ms"),
              "cancel_cmd_to_server_idle_ms": round((k["t_server_idle"] - k["t_cmd"]) * 1000, 1) if k.get("t_server_idle") else None,
              "server_idle_confirmed": bool(k.get("t_server_idle")),
              "first_1s_preserved": bool(reg and u in send and R.t0 + send[u]["first_seq"] * 0.02 <= reg["on"] + 0.02)}
        probe = next((e for e in q if e["ev"] == "cancel_probe" and e["rid"] == c["rid"]), None)
        if probe is not None:
            tr["next_request_ok"] = bool(probe.get("ok")); tr["probe_ms"] = probe.get("probe_ms")
        else:
            later = [e for e in res if e["t_send"] > (k.get("t_close") or c["t"]) and not e["cancelled"]]
            tr["next_request_ok"] = bool(later and not later[0]["err"]) if later else None
        if off and sysr and k.get("t_server_idle"):
            def gpu(a, b):
                v_ = [float(r["gpu_busy_pct"]) for r in sysr if a + off <= float(r["timestamp"]) <= b + off]
                return round(float(np.mean(v_)), 1) if v_ else None
            tr["gpu_busy_before"] = gpu(k["t_cmd"] - 2, k["t_cmd"]); tr["gpu_busy_after"] = gpu(k["t_server_idle"] + 0.5, k["t_server_idle"] + 2.5)
        trials.append(tr)
    n = len(trials)
    agg = {"trials": n,
           "vad_to_asr_start_ms": st([t["vad_to_asr_start_ms"] for t in trials]),
           "speech_to_vad_ms": st([t["speech_to_vad_ms"] for t in trials]),
           "cancel_cmd_to_server_idle_ms": st([t["cancel_cmd_to_server_idle_ms"] for t in trials]),
           "server_idle_confirmed": sum(t["server_idle_confirmed"] for t in trials),
           "first_1s_preserved": sum(t["first_1s_preserved"] for t in trials),
           "next_request_ok": sum(1 for t in trials if t["next_request_ok"]),
           "next_request_unknown": sum(1 for t in trials if t["next_request_ok"] is None)}
    return agg, trials


def bargein_trials(R):
    dec = jl(R.d, "decision.jsonl"); t = jl(R.d, "tts.jsonl")
    trials_cmd = [e for e in dec if e["ev"] == "tts_trial"]
    plays = [e for e in t if e["ev"] == "play_start" and e["tag"] == "cached"]
    stops = {e["rid"]: e for e in t if e["ev"] in ("play_stopped", "play_end")}
    vs = [e for e in R.vad if e["ev"] == "start"]
    send = {e["utt"]: e for e in R.vad if e["ev"] == "asr_send_start"}
    ws = {e["utt"]: e for e in R.asr if e.get("type") == "start"}
    fin = {e["utt"]: e for e in R.asr if e.get("type") == "final"}
    sents = [s.strip() for s in open(f"{PARENT}/data/text/tts_sentences.txt", encoding="utf-8") if s.strip()]
    out, false_bi = [], 0
    for p in plays:
        end = stops.get(p["rid"], {})
        t_end = end.get("t", p["t"] + p["dur"])
        # human utterance that starts during this playback
        hum = [r for r in R.regions if p["t"] <= r["on"] <= t_end + 0.2]
        det = [v for v in vs if p["t"] <= v["t_det"] <= t_end + 0.5]
        if not hum:
            false_bi += len([v for v in det if v.get("tts_on")])
            continue
        r = hum[0]
        v = next((v for v in det if v["t_det"] >= r["on"] - 0.3), None)
        tr = {"rid": p["rid"], "human_on_after_play_ms": round((r["on"] - p["t"]) * 1000, 1), "detected": v is not None}
        if v:
            u = v["utt"]
            tr.update(human_to_vad_ms=round((v["t_det"] - r["on"]) * 1000, 1),
                      vad_to_tts_stop_ms=round((end["t"] - v["t_det"]) * 1000, 1) if end.get("ev") == "play_stopped" else None,
                      tts_stopped=end.get("ev") == "play_stopped",
                      vad_to_asr_resume_ms=round((ws[u]["t"] - v["t_det"]) * 1000, 1) if u in ws else None,
                      human_audio_preserved=bool(u in send and R.t0 + send[u]["first_seq"] * 0.02 <= r["on"] + 0.02),
                      tts_text_in_asr=bool(u in fin and max(difflib.SequenceMatcher(None, fin[u]["text"].strip(), s).ratio() for s in sents) > 0.6))
        out.append(tr)
    # ASR utterances started while TTS played without a human region (echo leaking into ASR)
    asr_echo = sum(1 for v in vs if v.get("tts_on") and R.region_of_t(v["t_det"]) is None)
    det_ok = [x for x in out if x["detected"]]
    agg = {"trials_with_human": len(out), "detected": len(det_ok),
           "human_to_vad_ms": st([x["human_to_vad_ms"] for x in det_ok]),
           "vad_to_tts_stop_ms": st([x["vad_to_tts_stop_ms"] for x in det_ok]),
           "vad_to_asr_resume_ms": st([x["vad_to_asr_resume_ms"] for x in det_ok]),
           "human_audio_lost": sum(1 for x in det_ok if not x["human_audio_preserved"]) + (len(out) - len(det_ok)),
           "tts_text_reentered_asr": sum(1 for x in det_ok if x["tts_text_in_asr"]),
           "false_bargein_from_echo": false_bi, "asr_starts_on_echo_only": asr_echo}
    return agg, out


def handoff_metrics(R):
    dec = jl(R.d, "decision.jsonl"); ke = jl(R.d, "ke.jsonl"); q = jl(R.d, "qwen.jsonl"); tts = jl(R.d, "tts.jsonl")
    vis = jl(R.d, "vision.jsonl")
    out = {}
    sp_v = [e for e in dec if e["ev"] == "speaker_update" and e["src"] == "vision"]
    sp_o = [e for e in dec if e["ev"] == "speaker_update" and e["src"] == "odas"]
    out["vision_evidence_to_speaker_update_ms"] = st([e["evidence_to_update_ms"] for e in sp_v])
    out["vision_publish_to_decision_ms"] = st([e["handoff_ms"] for e in sp_v])
    out["odas_evidence_to_speaker_update_ms"] = st([e["evidence_to_update_ms"] for e in sp_o])
    out["odas_publish_to_decision_ms"] = st([e["handoff_ms"] for e in sp_o])
    sd = [e for e in dec if e["ev"] == "stale_discard"]
    out["stale_discards"] = len(sd)
    # vision: equal frame_id = the same frame re-published (duplicate); smaller = an older result arriving late
    out["vision_discard_duplicate_frame"] = sum(1 for e in sd if e.get("src") == "vision" and e["frame_id"] == e["last"])
    out["vision_discard_older_frame"] = sum(1 for e in sd if e.get("src") == "vision" and e["frame_id"] < e["last"])
    out["stale_state_overwrites_applied"] = 0   # by construction: decision never applies a frame_id <= last applied (logged above)
    k = [e for e in ke if e["ev"] == "ke"]
    out["whisper_final_to_ke_result_ms"] = st([e["final_to_result_ms"] for e in k])
    out["ke_inference_ms"] = st([e["inf_ms"] for e in k])
    out["ke_ipc_wait_ms"] = st([(e["t_deq"] - e["t_final"]) * 1000 for e in k])
    out["ke_queue_max"] = max([e["qsize"] for e in k], default=None)
    out["ke_result_to_decision_ms"] = st([e["handoff_ms"] for e in dec if e["ev"] == "ke_rx"])
    qk = [e for e in dec if e["ev"] == "qwen_req" and e.get("path") == "ke"]
    out["ke_result_to_qwen_request_ms"] = st([e["ke_to_qwen_ms"] for e in qk])
    out["qwen_request_handoff_ms"] = st([e["handoff_ms"] for e in q if e["ev"] == "req_recv"])
    # Qwen result -> TTS first audio ready
    qr = {e["tts_rid"]: e for e in dec if e["ev"] == "qwen_result_rx"}
    sy = [e for e in tts if e["ev"] == "synth" and e["rid"] in qr]
    out["qwen_result_to_tts_ready_ms"] = st([(e["t_ready"] - qr[e["rid"]]["t_done"]) * 1000 for e in sy])
    out["qwen_result_to_tts_ready_mode"] = "cached" if any(e.get("cached") for e in sy) else "live"
    out["asr_partial_to_decision_ms"] = st([e["handoff_ms"] for e in dec if e["ev"] == "asr_partial_rx"])
    out["asr_final_to_decision_ms"] = st([e["handoff_ms"] for e in dec if e["ev"] == "asr_final_rx"])
    out["vad_start_to_decision_ms"] = st([e["handoff_ms"] for e in dec if e["ev"] == "vad_start_rx"])
    dets = [e for e in vis if e["ev"] == "det"]; lm = [e for e in vis if e["ev"] == "lmk"]
    if dets:
        t_rel = [e["t"] for e in dets]
        out["vision"] = {"det_count": len(dets), "det_rate_hz": round(len(dets) / (t_rel[-1] - t_rel[0]), 3) if len(dets) > 1 else None,
                         "det_deadline_ok_pct": round(100 * sum(e["deadline_ok"] for e in dets) / len(dets), 2),
                         "det_pre_ms": st([e["pre_ms"] for e in dets]), "det_inf_ms": st([e["inf_ms"] for e in dets]),
                         "det_post_ms": st([e["post_ms"] for e in dets]), "track_ms": st([e["track_ms"] for e in dets]),
                         "det_late_ms": st([e["late_ms"] for e in dets]), "n_tracks": st([e["n_tracks"] for e in dets]),
                         "cand_lmk_cap_to_result_ms": st([e["cap_to_result_ms"] for e in lm if e["candidate"]]),
                         "cand_lmk_inf_ms": st([e["inf_ms"] for e in lm if e["candidate"]]),
                         "other_lmk_inf_ms": st([e["inf_ms"] for e in lm if not e["candidate"]]),
                         "mouth_ms": st([e["mouth_ms"] for e in lm]),
                         "cand_lmk_rate_hz": round(sum(1 for e in lm if e["candidate"]) / (lm[-1]["t"] - lm[0]["t"]), 2) if len(lm) > 1 else None}
    out["latest_value_overwritten"] = {"odas": R.status.get("odas_overwritten"), "vision": R.status.get("vision_overwritten")}
    return out


def analyze(d):
    R = Run(d)
    en = R.cfg["enable"]
    res = {"run": os.path.basename(d), "group": d.split("/")[-2], "duration_s": R.dur, "config": {k: R.cfg.get(k) for k in ("loops", "duration_s", "affinity", "enable", "vision", "qwen", "tts")},
           "meta": {k: R.meta.get(k) for k in ("command", "input_sha256", "start_temps_c", "trial", "exit_code", "process_status")},
           "vad": vad_metrics(R), "system": system_metrics(R), "process": proc_metrics(R)}
    if en.get("whisper"):
        res["asr"] = asr_metrics(R)
    if en.get("odas"):
        res["odas"] = odas_metrics(R)
    if en.get("tts"):
        res["tts"] = tts_metrics(R)
        if R.cfg.get("tts", {}).get("bargein_trials"):
            res["bargein"], res["bargein_trials"] = bargein_trials(R)
    if en.get("qwen"):
        res["qwen"] = qwen_metrics(R)
        if R.cfg.get("qwen", {}).get("cancel_trials"):
            res["cancel"], res["cancel_trials"] = cancel_trials(R)
    res["handoff"] = handoff_metrics(R)
    os.makedirs(f"{ROOT}/results/summary", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/summary/{res['run']}.json", "w"), indent=1, ensure_ascii=False, default=str)
    return res


def short(res):
    a, v = res.get("asr", {}), res["vad"]
    g = lambda x, k="p95": (x or {}).get(k)
    s = (f"{res['run']}: vad e2e p99={g(v['chunk_e2e_ms'], 'p99')}ms miss={v['deadline_miss_20ms']} drop={v['dropped_chunks']} "
         f"start p95={g(v['start_latency_ms'])} end p95={g(v['end_latency_ms'])} false={v['false_triggers']} missed={v['missed_regions']}")
    if a:
        s += (f" | asr start p95={g(a['vad_to_asr_start_ms'])} partial p95={g(a['first_partial_ms'])} final p95={g(a['final_after_vad_end_ms'])}"
              f" rtf p95={g(a['rtf_final'])} loss={a['audio_loss_sec']}")
    if "odas" in res:
        o = res["odas"]; s += f" | odas {o.get('outputs_per_sec')}/s lat p50={o.get('latency_p50_of_1s_p50_ms')} q={o.get('feed_queue_max')} drop={o.get('odas_input_drops')}"
    return s


if __name__ == "__main__":
    dirs = sys.argv[1:] or sorted(d for d in glob.glob(f"{ROOT}/logs/*/*") if "/smoke/" not in d and os.path.exists(f"{d}/main.jsonl"))
    for d in dirs:
        try:
            print(short(analyze(d)))
        except Exception as e:
            print(f"{d}: analysis failed: {e!r}")
