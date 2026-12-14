"""Face detector helpers (anchors, letterbox, BlazeFace decode + NMS), copied from the parent project
rubik-model-collision/src/face_detection_benchmark.py without modification of the logic."""
import numpy as np
from PIL import Image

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


