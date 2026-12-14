#!/usr/bin/env python3
"""Extract 6 face crops from the meeting video using the same face detector (CPU or HTP)."""
import os, subprocess, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import tflite_qnn as T
from face_detection_benchmark import letterbox, decode, ROOT, W, H, IN

video = f"{ROOT}/data/video/meeting_faces_60s.mp4"
# float model on CPU: the w8a8 model's quantized scores are not reliable enough for picking crops
m = T.Model(f"{ROOT}/models/vision/float/mediapipe_face-tflite-float/face_detector.tflite", "cpu")
crops = []
for t in range(0, 60, 2):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(t), "-i", video, "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
    x, s = letterbox(fr); m.set_input(0, x[None].astype(np.float32) / 255.0); m.invoke()
    boxes = decode(m, thr=0.4)
    print(f"t={t}s faces={len(boxes)}")
    for b in boxes:
        x1, y1, x2, y2 = (b[:4] * IN / s)
        cx, cy, sz = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.5
        if sz < 48:
            continue
        crops.append((b[4], t, Image.fromarray(fr).crop((int(cx - sz / 2), int(cy - sz / 2), int(cx + sz / 2), int(cy + sz / 2)))))
# pick 6 crops spread across time (distinct timestamps first)
crops.sort(key=lambda c: (-c[0]))
chosen, seen = [], set()
for c in crops:
    if c[1] not in seen:
        chosen.append(c); seen.add(c[1])
    if len(chosen) == 6:
        break
for i, (sc, t, img) in enumerate(chosen, 1):
    img.save(f"{ROOT}/data/images/face_{i:02d}.jpg", quality=92)
    print(f"face_{i:02d}.jpg t={t}s score={sc:.2f} size={img.size}")
os._exit(0)
