#!/usr/bin/env python3
"""Per-10-minute trend of a long run (default E7-Soak): MemAvailable, project RSS sum, temperatures, GPU clock and
per-model p95, plus a linear fit of MemAvailable over time (memory-leak check). Writes results/<exp>_trend.md."""
import csv, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
exp = sys.argv[1] if len(sys.argv) > 1 else "E7-Soak"
d = f"{ROOT}/logs/concurrent/{exp}"
env = open(f"{d}/env_snapshot.txt").read()
start = float(re.search(r"start_at=(\S+)", env).group(1))
warm = float(re.search(r"warmup_s=(\S+)", env).group(1)); meas = float(re.search(r"measure_s=(\S+)", env).group(1))
t0, t1, W = start + warm, start + warm + meas, 600


def rows(p):
    return [r for r in csv.DictReader(open(p)) if t0 <= float(r["timestamp"]) <= t1]


sysr, thr, pr = rows(f"{d}/system/system_metrics.csv"), rows(f"{d}/system/thermal_metrics.csv"), rows(f"{d}/system/process_metrics.csv")
pat = ("llama-server", "whisper", "_benchmark.py", "ffmpeg", "odaslive")
rss_ts = {}
for r in pr:
    if any(p in r["cmdline"] or p in r["comm"] for p in pat):
        rss_ts[r["timestamp"]] = rss_ts.get(r["timestamp"], 0) + float(r["rss_mb"])
models = {"Qwen ttft_ms": ("qwen.csv", "ttft_ms"), "Whisper rtf": ("whisper_base.csv", "rtf"),
          "FaceDet inf_ms": ("face_detection.csv", "inference_ms"), "Landmark inf_ms": ("face_landmark.csv", "inference_ms"),
          "KoELECTRA inf_ms": ("koelectra.csv", "inference_ms"), "TTS rtf": ("tts.csv", "rtf"),
          "MeloTTS rtf": ("melotts.csv", "rtf"), "ODAS cpu%": ("odas.csv", "odas_cpu_pct"), "ODAS lag_ms": ("odas.csv", "lag_ms")}
mdata = {k: [(float(r["timestamp"]), float(r[c])) for r in rows(f"{d}/{fn}") if r["success"] == "1" and r[c] != ""]
         for k, (fn, c) in models.items() if os.path.exists(f"{d}/{fn}")}
cpu_cols = [c for c in thr[0] if re.match(r"cpu\d+-thermal", c)] if thr else []
L = [f"# {exp} trend (10-minute windows of the measurement phase)\n",
     "| window | MemAvailable avg MB | MemAvailable min MB | project RSS sum avg MB | CPU max temp avg °C | GPU temp max °C | GPU clk avg MHz | "
     + " | ".join(f"{k} p95" for k in mdata) + " |",
     "|" + "---|" * (7 + len(mdata))]
for i, w0 in enumerate(np.arange(t0, t1, W)):
    w1 = w0 + W
    s = [r for r in sysr if w0 <= float(r["timestamp"]) < w1]
    t = [r for r in thr if w0 <= float(r["timestamp"]) < w1]
    rs = [v for ts, v in rss_ts.items() if w0 <= float(ts) < w1]
    av = [float(r["mem_available_kb"]) / 1024 for r in s]
    cpu_t = [max(float(r[c]) for c in cpu_cols) / 1000 for r in t]
    gpu_t = [max(float(r["gpuss0-thermal"]), float(r["gpuss1-thermal"])) / 1000 for r in t]
    gclk = [float(r["gpu_clk_mhz"]) for r in s]
    cells = [f"{np.percentile([v for ts, v in mdata[k] if w0 <= ts < w1], 95):.4g}" if [v for ts, v in mdata[k] if w0 <= ts < w1] else "" for k in mdata]
    L.append(f"| {i * 10}-{i * 10 + 10} min | {np.mean(av):.0f} | {min(av):.0f} | {np.mean(rs):.0f} | {np.mean(cpu_t):.1f} | {max(gpu_t):.1f} | {np.mean(gclk):.0f} | " + " | ".join(cells) + " |")
x = np.array([float(r["timestamp"]) - t0 for r in sysr]) / 60
y = np.array([float(r["mem_available_kb"]) / 1024 for r in sysr])
slope = np.polyfit(x, y, 1)[0]
xs = np.array(sorted(float(ts) - t0 for ts in rss_ts)) / 60
ys = np.array([rss_ts[ts] for ts in sorted(rss_ts, key=float)])
rslope = np.polyfit(xs, ys, 1)[0] if len(xs) > 2 else float("nan")
L.append(f"\nLinear fit over the whole measurement: MemAvailable {slope:+.3f} MB/min "
         f"({slope * meas / 60:+.0f} MB over {meas / 60:.0f} min); project RSS sum {rslope:+.3f} MB/min.")
out = f"{ROOT}/results/{exp}_trend.md"
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
