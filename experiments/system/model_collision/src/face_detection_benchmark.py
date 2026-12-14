#!/usr/bin/env python3
"""Face detection benchmark (Qualcomm AI Hub MediaPipe-Face-Detection w8a8 TFLite, QNN delegate).
A decoder subprocess (ffmpeg) decodes the meeting video at real-time 25 FPS; the detector runs on the
latest decoded frame at 2 FPS (realistic) or back-to-back (stress)."""
import os, subprocess, sys, threading, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from benchcommon import base_args, wait_barrier, rss_mb, Csv, Clock, log, STOP
import tflite_qnn as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, IN = 1280, 720, 256


def anchors():
    a = []
    for stride, n in ((16, 2), (32, 6)):
        g = IN // stride
        for y in range(g):
            for x in range(g):
                for _ in range(n):
                    a.append(((x + 0.5) / g, (y + 0.5) / g))
    return np.array(a, np.float32)  # 512 + 384 = 896


ANCH = anchors()


def letterbox(frame):
    """Resize HxWx3 uint8 to IN x IN keeping aspect (pad bottom). Returns array and scale."""
    s = IN / max(frame.shape[:2])
    img = Image.fromarray(frame).resize((round(frame.shape[1] * s), round(frame.shape[0] * s)), Image.BILINEAR)
    out = np.zeros((IN, IN, 3), np.uint8)
    out[:img.height, :img.width] = np.asarray(img)
    return out, s


def decode(m, thr=0.5, iou=0.3):
    c = np.concatenate([m.get_output(0)[0], m.get_output(1)[0]])          # (896,16)
    s = np.concatenate([m.get_output(2)[0, :, 0], m.get_output(3)[0, :, 0]])
    score = 1 / (1 + np.exp(-np.clip(s, -80, 80)))
    keep = np.where(score > thr)[0]
    if not len(keep):
        return np.zeros((0, 5), np.float32)
    cx = c[keep, 0] / IN + ANCH[keep, 0]; cy = c[keep, 1] / IN + ANCH[keep, 1]
    w = c[keep, 2] / IN; h = c[keep, 3] / IN
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score[keep]], 1)
    boxes = boxes[np.argsort(-boxes[:, 4])]
    out = []
    while len(boxes):
        b = boxes[0]; out.append(b)
        xx1 = np.maximum(b[0], boxes[:, 0]); yy1 = np.maximum(b[1], boxes[:, 1])
        xx2 = np.minimum(b[2], boxes[:, 2]); yy2 = np.minimum(b[3], boxes[:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = (b[2] - b[0]) * (b[3] - b[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
        boxes = boxes[inter / np.maximum(area, 1e-9) < iou]
    return np.array(out)


class Decoder(threading.Thread):
    """Decodes the looping video at native 25 FPS (-re) and keeps only the latest frame."""

    def __init__(self, path, realtime=True):
        super().__init__(daemon=True)
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-stream_loop", "-1"] + (["-re"] if realtime else []) + \
              ["-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=W * H * 3)
        self.latest = None; self.fid = -1; self.lock = threading.Lock()

    def run(self):
        n = W * H * 3
        while not STOP[0]:
            buf = self.p.stdout.read(n)
            if len(buf) < n:
                break
            with self.lock:
                self.latest = np.frombuffer(buf, np.uint8).reshape(H, W, 3); self.fid += 1

    def get(self):
        with self.lock:
            return self.fid, self.latest

    def stop(self):
        self.p.kill()


def main():
    ap = base_args("face detection benchmark")
    ap.add_argument("--backend", default="htp", choices=["htp", "cpu", "gpu"])
    ap.add_argument("--model", default=f"{ROOT}/models/vision/w8a8/mediapipe_face-tflite-w8a8/face_detector.tflite")
    ap.add_argument("--video", default=f"{ROOT}/data/video/meeting_faces_60s.mp4")
    ap.add_argument("--fps", type=float, default=2.0)
    a = ap.parse_args()
    m = T.Model(a.model, a.backend)
    be = T.backend_label(m)
    log(f"face_detection backend={be}")
    dec = Decoder(a.video); dec.start()
    while dec.get()[1] is None and not STOP[0]:
        time.sleep(0.01)
    out = Csv(a.out, ["frame_id", "preprocessing_ms", "queue_wait_ms", "inference_ms", "postprocessing_ms",
                      "detected_face_count", "selected_backend", "process_rss_mb", "success", "error"])
    t0 = wait_barrier(a.start_at); clk = Clock(t0, a.warmup, a.duration)
    period = 1.0 / a.fps; sched = time.time(); k = 0
    try:
        while not clk.done():
            start = time.time()
            qwait = max(0.0, start - sched) if a.mode == "realistic" else 0.0
            fid, fr = dec.get()
            try:
                s0 = time.perf_counter(); x, _ = letterbox(fr); s1 = time.perf_counter()
                m.set_input(0, x[None]); m.invoke(); s2 = time.perf_counter()
                boxes = decode(m); s3 = time.perf_counter()
                out.row(exp_id=a.exp_id, phase=clk.phase(start), frame_id=fid,
                        preprocessing_ms=round((s1 - s0) * 1e3, 3), queue_wait_ms=round(qwait * 1e3, 3),
                        inference_ms=round((s2 - s1) * 1e3, 3), postprocessing_ms=round((s3 - s2) * 1e3, 3),
                        detected_face_count=len(boxes), selected_backend=be,
                        process_rss_mb=rss_mb() if k % 10 == 0 else "", success=1, error="")
            except Exception as e:
                out.row(exp_id=a.exp_id, phase=clk.phase(start), frame_id=fid, selected_backend=be,
                        success=0, error=repr(e)[:200])
            k += 1
            if a.mode == "realistic":
                sched += period
                clk.sleep_until(sched)
    finally:
        dec.stop(); out.close(); log("face_detection done")
    os._exit(0)  # skip QNN delegate teardown (it can crash at interpreter exit); all data is already written


if __name__ == "__main__":
    main()
