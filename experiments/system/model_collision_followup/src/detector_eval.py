#!/usr/bin/env python3
"""Face detector selection: current w8a8 (QNN HTP) vs float (TFLite CPU) on AVA ActiveSpeaker-annotated frames.
Frames: video z-fsLpGHq6o 1460-1520 s (the parent study's 60 s clip, 25 FPS); every annotated timestamp in that range
is matched to the nearest decoded frame (<= 20 ms). Ground truth: AVA ActiveSpeaker val face boxes.
Note: AVA ActiveSpeaker annotates face tracks of interest, not necessarily every visible face, so unannotated real faces
count as false positives (precision is a lower bound for both detectors).
Metrics: IoU 0.5 precision / recall / F1, FP per frame, per-stage time (decode wait, letterbox resize, inference,
decode+NMS) and process CPU utilization. Usage: detector_eval.py <out_dir> [max_frames=300]"""
import csv, glob, json, os, resource, subprocess, sys, time
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC)
PARENT = os.path.expanduser("~/rubik-model-collision")
import tflite_qnn as T
from facedet import letterbox, decode, IN, W, H

VID, T0 = "z-fsLpGHq6o", 1460.0


def gt_frames(max_frames):
    rows = []
    for f in glob.glob(f"{PARENT}/data/raw/ava_as/**/{VID}*.csv", recursive=True):
        rows += [r for r in csv.reader(open(f))]
    by = {}
    for r in rows:
        t = float(r[1])
        if T0 <= t < T0 + 60:
            by.setdefault(t, []).append([float(x) for x in r[2:6]])
    ts = sorted(by)
    if len(ts) > max_frames:
        ts = [ts[int(i * len(ts) / max_frames)] for i in range(max_frames)]
    want = {}
    for t in ts:
        fi = int(round((t - T0) * 25))
        if abs(fi / 25 - (t - T0)) <= 0.02 and fi < 1500:
            want.setdefault(fi, by[t])
    return want


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def match(pred, gt):
    used, tp = set(), 0
    for p in sorted(pred, key=lambda x: -x[4]):
        best, bj = 0.5, None
        for j, g in enumerate(gt):
            if j not in used and iou(p, g) >= best:
                best, bj = iou(p, g), j
        if bj is not None:
            used.add(bj); tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def main():
    out = sys.argv[1]; mx = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    os.makedirs(out, exist_ok=True)
    if len(sys.argv) > 3 and sys.argv[3] == "merge":
        return merge(out, mx)
    want = gt_frames(mx)
    # frame-index batch [lo, hi): each batch runs in its own process (driver below) to bound memory growth
    lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 10 ** 9)
    want = {k: v for k, v in want.items() if lo <= k < hi}
    dets = {"w8a8_htp": T.Model(f"{PARENT}/models/vision/w8a8/mediapipe_face-tflite-w8a8/face_detector.tflite", "htp"),
            "float_cpu": T.Model(f"{PARENT}/models/vision/float/mediapipe_face-tflite-float/face_detector.tflite", "cpu", threads=2)}
    acc = {k: {"tp": 0, "fp": 0, "fn": 0, "pre": [], "inf": [], "post": [], "cpu_s": 0.0, "wall_s": 0.0, "thr": {}} for k in dets}
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", f"{PARENT}/data/video/meeting_faces_60s.mp4", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "pipe:1"], stdout=subprocess.PIPE, bufsize=W * H * 3)
    n, fi, dec_ms = W * H * 3, 0, []
    while True:
        s = time.perf_counter(); b = p.stdout.read(n); d = time.perf_counter() - s
        if len(b) < n:
            break
        if fi in want and fi % 50 == 0:
            print("frame", fi, "maxrss_mb", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
        if fi in want:
            dec_ms.append(d * 1000)
            img = np.frombuffer(b, np.uint8).reshape(H, W, 3)
            gt = [[g[0] * W, g[1] * H, g[2] * W, g[3] * H] for g in want[fi]]
            for k, m in dets.items():
                a = acc[k]; r0 = resource.getrusage(resource.RUSAGE_SELF); w0 = time.perf_counter()
                s0 = time.perf_counter(); x, sc = letterbox(img)
                m.set_input(0, x[None].astype(np.float32) / 255.0 if k == "float_cpu" else x[None]); s1 = time.perf_counter()
                m.invoke(); s2 = time.perf_counter()
                boxes = decode(m, thr=0.3); s3 = time.perf_counter()
                r1 = resource.getrusage(resource.RUSAGE_SELF)
                a["cpu_s"] += (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime); a["wall_s"] += time.perf_counter() - w0
                a["pre"].append((s1 - s0) * 1000); a["inf"].append((s2 - s1) * 1000); a["post"].append((s3 - s2) * 1000)
                px = [[*(b_[:4] * IN / sc), b_[4]] for b_ in boxes]
                for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                    tp, fp, fn = match([q for q in px if q[4] >= thr], gt)
                    t_ = a["thr"].setdefault(thr, [0, 0, 0]); t_[0] += tp; t_[1] += fp; t_[2] += fn
        fi += 1
        if fi >= hi:
            break
    p.kill()
    json.dump({"dec_ms": dec_ms, "gt_faces": sum(len(v) for v in want.values()),
               "backend": {k: T.backend_label(m) for k, m in dets.items()}, "acc": {k: {kk: (vv if kk != "thr" else {str(t): x for t, x in vv.items()}) for kk, vv in a.items()} for k, a in acc.items()}},
              open(f"{out}/partial_{lo}_{hi}.json", "w"))
    print("batch done", lo, hi, len(dec_ms), flush=True)
    os._exit(0)


def merge(out, mx):
    parts = [json.load(open(f)) for f in sorted(glob.glob(f"{out}/partial_*.json"))]
    dec_ms = [x for p in parts for x in p["dec_ms"]]
    acc = {}
    for p in parts:
        for k, a in p["acc"].items():
            m = acc.setdefault(k, {"pre": [], "inf": [], "post": [], "cpu_s": 0.0, "wall_s": 0.0, "thr": {}})
            for kk in ("pre", "inf", "post"):
                m[kk] += a[kk]
            m["cpu_s"] += a["cpu_s"]; m["wall_s"] += a["wall_s"]
            for t, x in a["thr"].items():
                y = m["thr"].setdefault(float(t), [0, 0, 0]); y[0] += x[0]; y[1] += x[1]; y[2] += x[2]
    backend = parts[0]["backend"]
    res = {"frames": len(dec_ms), "gt_faces": sum(p["gt_faces"] for p in parts), "batches": len(parts),
           "decode_ms": {"p50": float(np.median(dec_ms)), "p95": float(np.percentile(dec_ms, 95))},
           "note": "AVA ActiveSpeaker boxes are not exhaustive: precision is a lower bound", "detectors": {}}
    dets = backend
    for k, a in acc.items():
        rows = {}
        for thr, (tp, fp, fn) in sorted(a["thr"].items()):
            P_ = tp / (tp + fp) if tp + fp else 0; R_ = tp / (tp + fn) if tp + fn else 0
            rows[str(thr)] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(P_, 3), "recall": round(R_, 3),
                              "f1": round(2 * P_ * R_ / (P_ + R_), 3) if P_ + R_ else 0.0, "fp_per_frame": round(fp / len(dec_ms), 2)}
        best = max(rows.items(), key=lambda kv: kv[1]["f1"])
        res["detectors"][k] = {"backend": dets[k], "at_thr_0.5": rows["0.5"], "best_thr": best[0], "at_best_thr": best[1],
                               "all_thr": rows, "resize_ms": {"p50": round(float(np.median(a["pre"])), 2), "p95": round(float(np.percentile(a["pre"], 95)), 2)},
                               "inference_ms": {"p50": round(float(np.median(a["inf"])), 2), "p95": round(float(np.percentile(a["inf"], 95)), 2)},
                               "decode_nms_ms": {"p50": round(float(np.median(a["post"])), 2), "p95": round(float(np.percentile(a["post"], 95)), 2)},
                               "process_cpu_util_pct_during_detector": round(100 * a["cpu_s"] / a["wall_s"], 1)}
    json.dump(res, open(f"{out}/detector_eval.json", "w"), indent=1)
    print(json.dumps(res, indent=1)[:3000], flush=True)


if __name__ == "__main__":
    main()
