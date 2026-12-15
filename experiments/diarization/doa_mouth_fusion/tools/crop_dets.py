#!/usr/bin/env python3
"""Cut example NPU detection boxes (score_facedet3.py --json) out of the rec3 video into one contact sheet per angle
bin, so false detections can be checked by eye. Red = the NPU box, with 1.5x box size of context around it.
usage: python crop_dets.py <video.mjpeg> <examples.json> <out_dir>"""
import json, os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.expanduser("~/meeting_ai/E13"))
from cam_mouth import mjpeg_frames  # noqa: E402

video, exj, out = sys.argv[1:4]
ex = json.load(open(exj, encoding="utf-8"))
want = {}
for b, cs in ex.items():
    for i, c in enumerate(cs):
        want.setdefault(c["k"], []).append((b, i, c))
crops = {}
for k, jpg in enumerate(mjpeg_frames(video)):
    if k not in want:
        continue
    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    s = im.shape[0] / 1080.0
    for b, i, c in want[k]:
        x, y, w, h = [v * s for v in c["box"]]
        cx, cy, r = x + w / 2, y + h / 2, max(w, h) * 1.5 + 10
        x0, y0, x1, y1 = int(max(0, cx - r)), int(max(0, cy - r)), int(min(im.shape[1], cx + r)), int(min(im.shape[0], cy + r))
        crop = im[y0:y1, x0:x1].copy()
        cv2.rectangle(crop, (int(x - x0), int(y - y0)), (int(x + w - x0), int(y + h - y0)), (0, 0, 255), 2)
        crop = cv2.resize(crop, (220, 220))
        cv2.putText(crop, f"k{k} {c['deg']:.0f}d s{c['score']:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        crops.setdefault(b, []).append((i, crop))
os.makedirs(out, exist_ok=True)
for b, cs in crops.items():
    cs = [c for _, c in sorted(cs, key=lambda t: t[0])]
    sheet = np.hstack(cs)
    cv2.imwrite(f"{out}/bin_{int(b):03d}.jpg", sheet)
print("sheets", sorted(crops))
