#!/usr/bin/env python3
"""Face landmark benchmark (Qualcomm AI Hub MediaPipe face_landmark_detector w8a8 TFLite, QNN delegate).
Cycles the 6 saved face crops: 30 inferences/s total (realistic) or back-to-back (stress)."""
import glob, os, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from benchcommon import base_args, wait_barrier, rss_mb, Csv, Clock, log
import tflite_qnn as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = base_args("face landmark benchmark")
    ap.add_argument("--backend", default="htp", choices=["htp", "cpu", "gpu"])
    ap.add_argument("--model", default=f"{ROOT}/models/vision/w8a8/mediapipe_face-tflite-w8a8/face_landmark_detector.tflite")
    ap.add_argument("--faces", default=f"{ROOT}/data/images")
    ap.add_argument("--rate", type=float, default=30.0, help="total inferences per second (realistic)")
    a = ap.parse_args()
    crops = [(os.path.basename(p), Image.open(p).convert("RGB")) for p in sorted(glob.glob(f"{a.faces}/face_*.jpg"))]
    if not crops:
        sys.exit("no face crops")
    m = T.Model(a.model, a.backend)
    be = T.backend_label(m)
    log(f"face_landmark backend={be} faces={len(crops)}")
    out = Csv(a.out, ["face_id", "preprocessing_ms", "queue_wait_ms", "inference_ms", "landmark_score",
                      "selected_backend", "process_rss_mb", "success", "error"])
    t0 = wait_barrier(a.start_at); clk = Clock(t0, a.warmup, a.duration)
    period = 1.0 / a.rate; sched = time.time(); k = 0
    while not clk.done():
        start = time.time()
        qwait = max(0.0, start - sched) if a.mode == "realistic" else 0.0
        fid, img = crops[k % len(crops)]
        try:
            s0 = time.perf_counter()
            x = np.asarray(img.resize((192, 192), Image.BILINEAR), np.uint8)[None]
            s1 = time.perf_counter(); m.set_input(0, x); m.invoke(); s2 = time.perf_counter()
            score = float(m.get_output(0)[0])
            out.row(exp_id=a.exp_id, phase=clk.phase(start), face_id=fid, preprocessing_ms=round((s1 - s0) * 1e3, 3),
                    queue_wait_ms=round(qwait * 1e3, 3), inference_ms=round((s2 - s1) * 1e3, 3),
                    landmark_score=round(score, 3), selected_backend=be,
                    process_rss_mb=rss_mb() if k % 30 == 0 else "", success=1, error="")
        except Exception as e:
            out.row(exp_id=a.exp_id, phase=clk.phase(start), face_id=fid, selected_backend=be, success=0,
                    error=repr(e)[:200])
        k += 1
        if a.mode == "realistic":
            sched += period
            clk.sleep_until(sched)
    out.close(); log("face_landmark done")
    os._exit(0)  # skip QNN delegate teardown (it can crash at interpreter exit); all data is already written


if __name__ == "__main__":
    main()
