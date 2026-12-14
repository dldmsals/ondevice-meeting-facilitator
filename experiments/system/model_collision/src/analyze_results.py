#!/usr/bin/env python3
"""Analyze benchmark logs (measurement phase only) and write:
  results/summary.json                 all computed metrics per experiment / model / system
  results/analysis.md                  markdown tables used by the report
  report/model_collision_summary.csv   one row per experiment x model with baseline vs concurrent p50/p95
Only measured values are used; anything that cannot be computed is left empty / 'n/a'."""
import csv, glob, json, os, re, statistics as st
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HW_MAX_MHZ = {"policy0": 1958, "policy4": 2400, "policy7": 2707}

# model key -> (csv file, primary latency metric, target rate/s for realistic mode or None)
MODELS = {
    "qwen": ("qwen.csv", "ttft_ms", 1 / 5.0),
    "whisper": ("whisper_base.csv", "rtf", 1 / 30.0),
    "whisper_small": ("whisper_small.csv", "rtf", 1 / 30.0),
    "fd": ("face_detection.csv", "inference_ms", 2.0),
    "fl": ("face_landmark.csv", "inference_ms", 30.0),
    "ke": ("koelectra.csv", "inference_ms", 1 / 5.0),
    "tts": ("tts.csv", "rtf", 1 / 30.0),
    "melo": ("melotts.csv", "rtf", 1 / 30.0),
    "odas": ("odas.csv", "odas_cpu_pct", None),
}
LABEL = {"qwen": "Qwen2.5-1.5B Q4_0", "whisper": "Whisper base q5_1", "whisper_small": "Whisper small q5_1",
         "fd": "Face Detection", "fl": "Face Landmark", "ke": "KoELECTRA-small int8", "tts": "TTS (VITS ko)",
         "melo": "MeloTTS Korean", "odas": "ODAS 4ch (SSL/SST/SSS)"}
BASELINE_EXP = {"qwen": "E1-Qwen", "whisper": "E1-Whisper", "whisper_small": "E1-WhisperSmall",
                "fd": "E1-FaceDetection", "fl": "E1-FaceLandmark", "ke": "E1-KoELECTRA", "tts": "E1-TTS",
                "melo": "E1-MeloTTS", "odas": "E1-ODAS"}
CMD_MATCH = {"qwen": "llama-server", "whisper": "ggml-base-q5_1", "whisper_small": "ggml-small-q5_1",
             "fd": "face_detection_benchmark", "fl": "face_landmark_benchmark", "ke": "koelectra_benchmark",
             "tts": "src/tts_benchmark", "melo": "melotts_benchmark", "odas": "odaslive"}
BACKEND = {"qwen": "GPU (llama.cpp OpenCL, Adreno 643)", "whisper": "CPU", "whisper_small": "CPU",
           "fd": "HTP (QNN TFLite delegate)", "fl": "HTP (QNN TFLite delegate)", "ke": "HTP (QNN TFLite delegate)",
           "tts": "CPU (ONNX Runtime)", "melo": "CPU (PyTorch)", "odas": "CPU"}
ODAS_MAX_LAG_MS = 500  # realistic replay: ODAS keeps real time if the writer never falls >0.5 s behind


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else None


def stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return {}
    return {"n": len(v), "avg": float(np.mean(v)), "p50": pct(v, 50), "p95": pct(v, 95), "p99": pct(v, 99),
            "max": float(np.max(v)), "min": float(np.min(v))}


def read_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []


def exp_meta(d):
    meta = {}
    for line in open(f"{d}/env_snapshot.txt", encoding="utf-8", errors="replace"):
        for k in ("exp_id", "measure_s", "warmup_s", "start_at", "abort_reason", "group"):
            m = re.search(rf"\b{k}=(\S+)", line)
            if m:
                meta[k] = m.group(1)
    return meta


def model_metrics(key, rows, meas_s, mode_realistic):
    ok = [r for r in rows if r.get("success") == "1"]
    out = {"requests": len(rows), "errors": len(rows) - len(ok)}
    if key == "qwen":
        for c in ("ttft_ms", "total_latency_ms", "tokens_per_sec", "input_tokens", "output_tokens"):
            out[c] = stats([f(r[c]) for r in ok])
        out["rss_mb"] = stats([f(r["server_rss_mb"]) for r in ok])
        ts = sorted(f(r["timestamp"]) for r in ok)
        out["mean_interval_s"] = float(np.mean(np.diff(ts))) if len(ts) > 1 else None
    elif key.startswith("whisper"):
        for c in ("rtf", "processing_time_sec", "cpu_util_pct"):
            out[c] = stats([f(r[c]) for r in ok])
        out["rss_mb"] = stats([f(r["process_rss_mb"]) for r in ok])
        out["rtf_over_1"] = sum(1 for r in ok if f(r["rtf"]) >= 1.0)
        out["rtf_over_0_7"] = sum(1 for r in ok if f(r["rtf"]) > 0.7)
    elif key in ("fd", "fl", "ke"):
        cols = ["inference_ms", "queue_wait_ms", "preprocessing_ms"] + (["postprocessing_ms"] if key == "fd" else [])
        for c in cols:
            out[c] = stats([f(r[c]) for r in ok])
        out["rss_mb"] = stats([f(r["process_rss_mb"]) for r in ok if r["process_rss_mb"]])
        out["backend"] = sorted({r["selected_backend"] for r in ok})
        if key == "ke":
            bl = [f(r["backlog"]) for r in ok]
            out["backlog_max"] = max(bl) if bl else None
            out["backlog_last"] = bl[-1] if bl else None
        if key == "fd":
            out["detected_face_count"] = stats([f(r["detected_face_count"]) for r in ok])
    elif key in ("tts", "melo"):
        for c in ("rtf", "processing_time_sec", "first_audio_sec", "generated_audio_sec"):
            out[c] = stats([f(r[c]) for r in ok])
        out["rss_mb"] = stats([f(r["process_rss_mb"]) for r in ok])
        out["rtf_over_1"] = sum(1 for r in ok if f(r["rtf"]) >= 1.0)
    elif key == "odas":
        for c in ("odas_cpu_pct", "lag_ms", "audio_sec_per_sec", "max_write_block_ms"):
            out[c] = stats([f(r[c]) for r in ok])
        out["rss_mb"] = stats([f(r["odas_rss_mb"]) for r in ok])
        out["backend"] = ["CPU"]
        out["max_lag_ms"] = max((f(r["lag_ms"]) for r in ok), default=None)
        out["odas_died"] = any(r.get("odas_alive") == "0" for r in rows)
    # achieved rate vs. target (realistic mode)
    target = MODELS[key][2]
    out["achieved_rate_per_s"] = len(ok) / meas_s if meas_s else None
    if mode_realistic and target:
        out["target_rate_per_s"] = target
        out["rate_achievement_pct"] = 100 * out["achieved_rate_per_s"] / target
        if key in ("fd", "fl", "ke"):
            period_ms = 1000 / target
            out["on_time_pct"] = 100 * sum(1 for r in ok if f(r["queue_wait_ms"]) < period_ms) / len(ok) if ok else None
    return out


def window_split(rows, t_meas0, meas_s, metric, win_s=600):
    """p95 of `metric` in the first and last `win_s` seconds of the measurement window."""
    if meas_s < 2 * win_s:
        return None
    first = [f(r[metric]) for r in rows if r.get("success") == "1" and f(r["timestamp"]) < t_meas0 + win_s]
    last = [f(r[metric]) for r in rows if r.get("success") == "1" and f(r["timestamp"]) >= t_meas0 + meas_s - win_s]
    if not first or not last:
        return None
    a, b = pct(first, 95), pct(last, 95)
    return {"first_p95": a, "last_p95": b, "change_pct": 100 * (b - a) / a if a else None}


def system_metrics(d, t0, t1):
    sysr = [r for r in read_csv(f"{d}/system/system_metrics.csv") if t0 <= f(r["timestamp"]) <= t1]
    thr = [r for r in read_csv(f"{d}/system/thermal_metrics.csv") if t0 <= f(r["timestamp"]) <= t1]
    out = {}
    if sysr:
        total = f(sysr[0]["mem_total_kb"])
        av = [f(r["mem_available_kb"]) for r in sysr]
        out["mem_total_mb"] = total / 1024
        out["min_mem_available_mb"] = min(av) / 1024
        out["median_mem_available_mb"] = st.median(av) / 1024
        out["peak_mem_used_mb"] = (total - min(av)) / 1024
        out["max_swap_used_mb"] = max(f(r["swap_used_kb"]) for r in sysr) / 1024
        cpu = [f(r["cpu_total_pct"]) for r in sysr]
        out["cpu_total_pct"] = {"avg": float(np.mean(cpu)), "p95": pct(cpu, 95), "max": max(cpu)}
        out["cpu_pct_ge_95_seconds"] = sum(1 for c in cpu if c >= 95)
        gb = [f(r["gpu_busy_pct"]) for r in sysr if f(r["gpu_busy_pct"]) is not None]
        out["gpu_busy_pct"] = {"avg": float(np.mean(gb)), "max": max(gb)} if gb else "not_available"
        gc = [f(r["gpu_clk_mhz"]) for r in sysr if f(r["gpu_clk_mhz"]) is not None]
        out["gpu_clk_mhz"] = {"avg": float(np.mean(gc)), "max": max(gc), "min": min(gc)} if gc else "not_available"
        out["gpu_thermal_pwrlevel_max"] = max((f(r["gpu_thermal_pwrlevel"]) or 0) for r in sysr)
        thr_cap = {}
        for p, hw in HW_MAX_MHZ.items():
            col = f"{p}_max_mhz"
            if col in sysr[0]:
                mn = min(f(r[col]) for r in sysr)
                thr_cap[p] = {"min_max_mhz": mn, "hw_max_mhz": hw, "capped": mn < hw}
        out["cpu_freq_cap"] = thr_cap
        # actual average running frequency per cluster (A55: cpu0-3, A78: cpu4-6, A78 prime: cpu7)
        clusters = {"a55_cpu0-3": range(0, 4), "a78_cpu4-6": range(4, 7), "a78_cpu7": range(7, 8)}
        out["cpu_cur_freq_avg_mhz"] = {k: float(np.mean([f(r[f"cpu{i}_freq_mhz"]) for r in sysr for i in v]))
                                       for k, v in clusters.items() if f"cpu{v[0]}_freq_mhz" in sysr[0]}
        out["htp_util"] = "not_available"
        out["samples"] = len(sysr)
    if thr:
        cols = [c for c in thr[0] if c not in ("timestamp", "exp_id")]
        groups = {"cpu": r"^cpu\d+-thermal$|^cpuss", "gpu": r"^gpuss", "nsp(htp)": r"^nspss", "ddr": r"^ddr",
                  "skin": r"sdm-skin"}
        mx = {}
        for g, rx in groups.items():
            gc_ = [c for c in cols if re.search(rx, c)]
            vals = [f(r[c]) for r in thr for c in gc_ if f(r[c]) is not None]
            mx[g] = max(vals) / 1000 if vals else None
        out["max_temp_c"] = mx
        out["max_temp_overall_c"] = max(v for v in mx.values() if v is not None)
        # temperature of the first and last minute (trend)
        def avg_max_temp(rs):
            return float(np.mean([max(f(r[c]) for c in cols if re.search(groups["cpu"], c)) / 1000 for r in rs]))
        out["cpu_temp_first_min_c"] = avg_max_temp(thr[:60])
        out["cpu_temp_last_min_c"] = avg_max_temp(thr[-60:])
    oom = open(f"{d}/system/dmesg_oom.log", errors="replace").read() if os.path.exists(f"{d}/system/dmesg_oom.log") else ""
    out["oom_events"] = len(re.findall(r"(?i)out of memory|oom-kill|killed process", oom))
    out["kernel_log_lines"] = len([l for l in oom.splitlines() if l.strip()])
    return out


def proc_peak_rss(d, t0, t1):
    rows = [r for r in read_csv(f"{d}/system/process_metrics.csv") if t0 <= f(r["timestamp"]) <= t1]
    out = {}
    for k, pat in CMD_MATCH.items():
        v = [f(r["rss_mb"]) for r in rows if pat in r["cmdline"] or pat == r["comm"]]
        c = [f(r["cpu_pct"]) for r in rows if pat in r["cmdline"] or pat == r["comm"]]
        if v:
            out[k] = {"peak_rss_mb": max(v), "avg_cpu_pct": float(np.mean(c)), "max_cpu_pct": max(c)}
    # sum of RSS of all project processes per sample -> peak
    per_ts = {}
    for r in rows:
        if any(p in r["cmdline"] or p == r["comm"] for p in CMD_MATCH.values()) or "ffmpeg" in r["comm"]:
            per_ts[r["timestamp"]] = per_ts.get(r["timestamp"], 0) + f(r["rss_mb"])
    out["_sum_project_rss_peak_mb"] = max(per_ts.values()) if per_ts else None
    return out


def analyze():
    res = {}
    for d in sorted(glob.glob(f"{ROOT}/logs/*/*/env_snapshot.txt")):
        d = os.path.dirname(d)
        if "/dryrun/" in d:
            continue
        meta = exp_meta(d)
        exp = meta.get("exp_id", os.path.basename(d))
        start = f(meta.get("start_at")) or None
        meas, warm = f(meta.get("measure_s")) or 0, f(meta.get("warmup_s")) or 0
        pids = {l.split()[0]: l.split()[2] for l in open(f"{d}/pids.txt") if l.strip()} if os.path.exists(f"{d}/pids.txt") else {}
        status = read_csv(f"{d}/status.csv")
        e = {"dir": os.path.relpath(d, ROOT), "group": d.split("/")[-2], "measure_s": meas, "warmup_s": warm,
             "abort_reason": meta.get("abort_reason"), "models": {}, "status": status}
        if start is None:  # E0 idle: whole monitor window
            sysr = read_csv(f"{d}/system/system_metrics.csv")
            t0, t1 = (f(sysr[0]["timestamp"]), f(sysr[-1]["timestamp"])) if sysr else (0, 0)
        else:
            t0, t1 = start + warm, start + warm + meas
        e["system"] = system_metrics(d, t0, t1)
        e["process"] = proc_peak_rss(d, t0, t1)
        e["crashes"] = [s for s in status if s.get("rc") not in ("0",)]
        for key, (fn, metric, _) in MODELS.items():
            p = f"{d}/{fn}"
            if not os.path.exists(p):
                continue
            rows = [r for r in read_csv(p) if r.get("phase") == "measure"]
            # measured duration actually covered (stress runs may abort early)
            eff = meas
            if rows:
                eff = min(meas, max(1.0, f(rows[-1]["timestamp"]) - t0)) if start else meas
            m = model_metrics(key, rows, eff, pids.get(key, pids.get("whisper" if key.startswith("whisper") else key)) == "realistic")
            m["window_first_last"] = window_split(rows, t0, meas, metric)
            if key == "qwen":
                m["backend"] = open(f"{d}/qwen_backend.txt").read().splitlines()[:2] if os.path.exists(f"{d}/qwen_backend.txt") else []
            elif key.startswith("whisper") or key in ("tts", "melo"):
                m["backend"] = ["CPU"]
            e["models"][key] = m
        res[exp] = e
    return res


def slowdown(base, conc):
    return 100 * (conc - base) / base if base not in (None, 0) and conc is not None else None


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def summary_rows(res):
    rows = []
    for exp, e in res.items():
        sysm = e["system"]
        for key, m in e["models"].items():
            metric = MODELS[key][1]
            base = res.get(BASELINE_EXP[key], {}).get("models", {}).get(key, {})
            b50, b95 = g(base, metric, "p50"), g(base, metric, "p95")
            c50, c95 = g(m, metric, "p50"), g(m, metric, "p95")
            is_base = exp == BASELINE_EXP[key]
            sd = None if is_base else slowdown(b95, c95)
            notes, verdict = [f"metric={metric}"], "baseline" if is_base else ""
            if key == "qwen":
                tps_b, tps_c = g(base, "tokens_per_sec", "p50"), g(m, "tokens_per_sec", "p50")
                tps_drop = None if is_base or not tps_b else 100 * (tps_b - tps_c) / tps_b
                notes.append(f"tok/s p50={tps_c:.2f}" if tps_c else "tok/s n/a")
                if tps_drop is not None:
                    notes.append(f"tok/s drop={tps_drop:.1f}%")
                notes.append(f"total_latency p95={g(m, 'total_latency_ms', 'p95'):.0f}ms" if g(m, "total_latency_ms", "p95") else "")
                notes.append(f"mean interval={m['mean_interval_s']:.2f}s" if m.get("mean_interval_s") else "")
                if not is_base:
                    verdict = "PASS" if sd is not None and sd <= 20 and tps_drop is not None and tps_drop <= 20 else "FAIL"
            elif key.startswith("whisper"):
                notes.append(f"RTF>=1 count={m['rtf_over_1']}, RTF>0.7 count={m['rtf_over_0_7']}")
                if not is_base:
                    verdict = "PASS" if c95 is not None and c95 < 1 and m["rtf_over_1"] == 0 else "FAIL"
                    if verdict == "PASS" and c95 > 0.7:
                        notes.append("RTF p95 above recommended 0.7")
            elif key in ("fd", "fl"):
                notes.append(f"rate achievement={m.get('rate_achievement_pct', 0):.1f}%" if m.get("rate_achievement_pct") else "")
                notes.append(f"queue_wait p95={g(m, 'queue_wait_ms', 'p95'):.2f}ms" if g(m, "queue_wait_ms", "p95") is not None else "")
                if not is_base:
                    verdict = "PASS" if sd is not None and sd <= 30 else "FAIL"
            elif key == "ke":
                notes.append(f"backlog max={m.get('backlog_max')} last={m.get('backlog_last')}")
                notes.append(f"queue_wait p95={g(m, 'queue_wait_ms', 'p95'):.2f}ms" if g(m, "queue_wait_ms", "p95") is not None else "")
                if not is_base:
                    verdict = "PASS" if (m.get("backlog_max") or 0) <= 1 and (m.get("backlog_last") or 0) == 0 else "FAIL"
            elif key in ("tts", "melo"):
                notes.append(f"first_audio p95={g(m, 'first_audio_sec', 'p95'):.3f}s" if g(m, "first_audio_sec", "p95") else "")
                notes.append(f"RTF>=1 count={m.get('rtf_over_1')}")
                if not is_base:
                    verdict = "PASS" if c95 is not None and c95 < 1 else "FAIL"
            elif key == "odas":
                notes.append(f"max lag={m.get('max_lag_ms')}ms; speed p50={g(m, 'audio_sec_per_sec', 'p50')}x; died={m.get('odas_died')}")
                if not is_base:
                    verdict = "PASS" if (m.get("max_lag_ms") or 0) <= ODAS_MAX_LAG_MS and not m.get("odas_died") else "FAIL"
            notes.append("backend=" + ";".join(m.get("backend", [])[:1]) if m.get("backend") else "")
            # stress results are not operating performance; A* runs are affinity diagnostics
            if e["group"] == "stress" and not is_base:
                notes.insert(0, f"criteria-check={verdict}")
                verdict = "stress-only"
            elif exp.startswith("A") and not is_base:
                verdict = "diagnostic"
            rss = g(e, "process", key, "peak_rss_mb") or g(m, "rss_mb", "max")
            rows.append({
                "experiment_id": exp, "model": LABEL[key],
                "backend": BACKEND[key],
                "baseline_p50": r4(b50), "baseline_p95": r4(b95),
                "concurrent_p50": "" if is_base else r4(c50), "concurrent_p95": "" if is_base else r4(c95),
                "slowdown_percent": r4(sd, 1),
                "peak_rss_mb": r4(rss, 1), "min_mem_available_mb": r4(sysm.get("min_mem_available_mb"), 0),
                "max_temperature_c": r4(sysm.get("max_temp_overall_c"), 1),
                "error_count": m["errors"] + sum(1 for s in e["crashes"] if s.get("name") == key),
                "pass_fail": verdict, "notes": "; ".join(n for n in notes if n)})
    return rows


def r4(x, nd=3):
    return "" if x is None else round(x, nd)


def md_tables(res):
    L = []
    for exp, e in res.items():
        s = e["system"]
        L.append(f"### {exp}\n")
        L.append(f"- measure {e['measure_s']:.0f}s, warmup {e['warmup_s']:.0f}s, abort_reason={e['abort_reason']}, "
                 f"process exits={[(x['name'], x['rc']) for x in e['status']]}")
        if s:
            L.append(f"- MemAvailable min {s.get('min_mem_available_mb', 0):.0f} MB (median {s.get('median_mem_available_mb', 0):.0f} MB), "
                     f"peak used {s.get('peak_mem_used_mb', 0):.0f} MB of {s.get('mem_total_mb', 0):.0f} MB, swap max {s.get('max_swap_used_mb', 0):.0f} MB, "
                     f"OOM events {s.get('oom_events')}")
            L.append(f"- CPU total avg {g(s, 'cpu_total_pct', 'avg') or 0:.1f}% / p95 {g(s, 'cpu_total_pct', 'p95') or 0:.1f}% / max {g(s, 'cpu_total_pct', 'max') or 0:.1f}%, "
                     f"seconds >=95%: {s.get('cpu_pct_ge_95_seconds')}; GPU busy {s.get('gpu_busy_pct')}; GPU clk {s.get('gpu_clk_mhz')}; "
                     f"GPU thermal_pwrlevel max {s.get('gpu_thermal_pwrlevel_max')}")
            L.append(f"- Max temp °C {s.get('max_temp_c')}; CPU temp first-min {s.get('cpu_temp_first_min_c', 0):.1f} → last-min {s.get('cpu_temp_last_min_c', 0):.1f}; "
                     f"CPU freq caps {s.get('cpu_freq_cap')}; CPU avg running MHz {s.get('cpu_cur_freq_avg_mhz')}; HTP util {s.get('htp_util')}")
        pr = e["process"]
        L.append(f"- Process peak RSS (monitor): " + ", ".join(f"{k}={v['peak_rss_mb']:.0f}MB (cpu avg {v['avg_cpu_pct']:.0f}%)" for k, v in pr.items() if not k.startswith('_'))
                 + f"; sum of project RSS peak {pr.get('_sum_project_rss_peak_mb')}")
        L.append("")
        L.append("| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for key, m in e["models"].items():
            metric = MODELS[key][1]
            sm = m.get(metric, {})
            extra = []
            for k2 in ("total_latency_ms", "tokens_per_sec", "queue_wait_ms", "preprocessing_ms", "first_audio_sec",
                       "processing_time_sec", "cpu_util_pct", "lag_ms", "audio_sec_per_sec"):
                if isinstance(m.get(k2), dict) and m[k2]:
                    extra.append(f"{k2} p50/p95={m[k2]['p50']:.3g}/{m[k2]['p95']:.3g}")
            for k2 in ("rate_achievement_pct", "on_time_pct", "backlog_max", "backlog_last", "rtf_over_1", "mean_interval_s",
                       "max_lag_ms", "odas_died"):
                if m.get(k2) is not None:
                    extra.append(f"{k2}={m[k2]:.4g}" if isinstance(m[k2], float) else f"{k2}={m[k2]}")
            if m.get("window_first_last"):
                w = m["window_first_last"]; extra.append(f"first10min p95={w['first_p95']:.4g} last10min p95={w['last_p95']:.4g} ({w['change_pct']:+.1f}%)")
            L.append(f"| {LABEL[key]} | {sm.get('n', 0)} | {m['errors']} | {metric} | " +
                     " | ".join(f"{sm[k]:.4g}" if sm.get(k) is not None else "" for k in ("avg", "p50", "p95", "p99", "max")) +
                     f" | {'; '.join(extra)} |")
        L.append("")
    return "\n".join(L)


def main():
    res = analyze()
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/summary.json", "w"), indent=1, default=str)
    open(f"{ROOT}/results/analysis.md", "w", encoding="utf-8").write(md_tables(res))
    rows = summary_rows(res)
    with open(f"{ROOT}/report/model_collision_summary.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["experiment_id", "model", "backend", "baseline_p50", "baseline_p95",
                                           "concurrent_p50", "concurrent_p95", "slowdown_percent", "peak_rss_mb",
                                           "min_mem_available_mb", "max_temperature_c", "error_count", "pass_fail", "notes"])
        w.writeheader(); w.writerows(rows)
    print(f"experiments: {list(res)}")
    print(f"wrote results/summary.json, results/analysis.md, report/model_collision_summary.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
