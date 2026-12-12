# -*- coding: utf-8 -*-
"""YuNet 얼굴 검출을 NPU(QNN HTP)로 (11-25, 사용자: 카메라도 NPU — YuNet int8 직접 변환, 1번 안).

360° 한 줄(cam_mouth.py Panorama, 540p 재생본에서 2073×267)을 288×2080으로 오른쪽·아래 0 채움(OpenCV FaceDetectorYN도 32 배수로 채운다)
→ YuNet(onnx2tf로 바꾼 TFLite, NHWC BGR 0~255) → 출력 12개(cls/obj/bbox/kps × 보폭 8·16·32)를 OpenCV와 같은 방식으로 풀고 NMS.

  python app/input/yunet_npu.py calib <replay 폴더> <out.npy> [N=48]       보정용 화면 (맥, trial01 — 얼굴 영상은 맥·보드 밖으로 안 나간다)
  python yunet_npu.py eval <replay 폴더> --model X.tflite --backend htp|cpu|tf [--every 4] [--thr 0.6]   E13 §5-9와 같은 지표
  python yunet_npu.py eval <replay 폴더> --backend opencv                    비교 기준(지금 쓰는 OpenCV YuNet ONNX)
지표(E13 §5-9): trial01 두 자리(6.9°, 280.9°) 25° 안에 얼굴이 잡힌 프레임 비율, 그 밖 검출 = 오검출.
"""
import argparse, json, os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cam_mouth import Panorama, mjpeg_frames, circ

PAD_H, PAD_W = 288, 2080
STRIDES = (8, 16, 32)
SEATS = {'seat1': 6.9, 'seat2': 280.9}
TOL, DEDUP = 25.0, 8.0
ONNX = os.path.join(HERE, 'models', 'face_detection_yunet_2023mar.onnx')


def prep(ext):
    h, w = ext.shape[:2]
    out = np.zeros((PAD_H, PAD_W, 3), np.float32)
    out[:min(h, PAD_H), :min(w, PAD_W)] = ext[:PAD_H, :PAD_W]
    return out[None]                                         # NHWC, BGR 0~255 (OpenCV blob과 같은 값)


def decode(outs, thr=0.6, nms=0.3, topk=50):
    """outs: {'cls_8': [N,1], 'obj_8', 'bbox_8': [N,4], 'kps_8': [N,10], ...} → [[x,y,w,h, kx1,ky1,…,kx5,ky5, score], …]"""
    boxes, scores, rows = [], [], []
    for s in STRIDES:
        cols = PAD_W // s
        cls = np.clip(outs[f'cls_{s}'].reshape(-1), 0, 1); obj = np.clip(outs[f'obj_{s}'].reshape(-1), 0, 1)
        sc = np.sqrt(cls * obj)
        idx = np.nonzero(sc >= thr)[0]
        if not len(idx):
            continue
        bb = outs[f'bbox_{s}'].reshape(-1, 4)[idx]; kp = outs[f'kps_{s}'].reshape(-1, 10)[idx]; sc = sc[idx]
        r, c = idx // cols, idx % cols
        cx, cy = (c + bb[:, 0]) * s, (r + bb[:, 1]) * s
        w, h = np.exp(bb[:, 2]) * s, np.exp(bb[:, 3]) * s
        x, y = cx - w / 2, cy - h / 2
        kx = (kp[:, 0::2] + c[:, None]) * s; ky = (kp[:, 1::2] + r[:, None]) * s
        for j in range(len(idx)):
            boxes.append([float(x[j]), float(y[j]), float(w[j]), float(h[j])]); scores.append(float(sc[j]))
            rows.append([x[j], y[j], w[j], h[j]] + [v for pair in zip(kx[j], ky[j]) for v in pair] + [sc[j]])
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, scores, thr, nms, top_k=topk)
    return [rows[i] for i in np.array(keep).reshape(-1)]


class TFLiteYuNet:
    def __init__(self, path, backend='htp', threads=2):
        self.backend = backend
        if backend in ('htp', 'cpu', 'gpu'):
            sys.path.insert(0, os.path.expanduser('~/rubik-model-collision/src'))   # 팀 공용 tflite_qnn.py — 실행만
            import tflite_qnn as T
            self.m = T.Model(path, backend, threads=threads); self.label = T.backend_label(self.m)
            self.out_names = [o['name'] for o in self.m.outputs]
        else:                                                                    # 맥: TensorFlow 인터프리터
            import tensorflow as tf
            self.it = tf.lite.Interpreter(model_path=path, num_threads=threads); self.it.allocate_tensors()
            self.inp = self.it.get_input_details()[0]; self.outd = self.it.get_output_details()
            self.out_names = [o['name'] for o in self.outd]; self.label = 'TF-Lite(맥)'
        self.map = name_map(self.out_names)

    def __call__(self, x):
        if self.backend == 'tf':
            inp = self.inp
            if inp['dtype'] != np.float32:
                s, z = inp['quantization']; x = np.clip(np.round(x / s + z), -128 if inp['dtype'] == np.int8 else 0, 127 if inp['dtype'] == np.int8 else 255).astype(inp['dtype'])
            self.it.set_tensor(inp['index'], x); self.it.invoke()
            raw = []
            for o in self.outd:
                v = self.it.get_tensor(o['index']); s, z = o['quantization']
                raw.append((v.astype(np.float32) - z) * s if o['dtype'] != np.float32 and s else v)
        else:
            inp = self.m.inputs[0]
            if inp['dtype'] in (np.int8, np.uint8):                                # 양자화 입력 (full integer: 눈금 1, 영점 −128)
                lo, hi = (-128, 127) if inp['dtype'] == np.int8 else (0, 255)
                x = np.clip(np.round(x / inp['scale'] + inp['zero_point']), lo, hi).astype(inp['dtype'])
            self.m.set_input(0, x.astype(inp['dtype']))
            self.m.invoke()
            raw = [self.m.get_output(i) for i in range(len(self.out_names))]
        return {key: raw[i] for key, i in self.map.items()}


ONNX_OUT = [f'{k}_{s}' for k in ('cls', 'obj', 'bbox', 'kps') for s in STRIDES]       # 원래 ONNX 출력 순서
ONNX_OUT = ['cls_8', 'cls_16', 'cls_32', 'obj_8', 'obj_16', 'obj_32', 'bbox_8', 'bbox_16', 'bbox_32', 'kps_8', 'kps_16', 'kps_32']
SIGNAME = sorted(f'output_{i}' for i in range(12))                                # onnx2tf 서명 이름(문자 순) → PartitionedCall:j


def name_map(names):
    """onnx2tf TFLite 출력 이름 → cls_8 … kps_32.
    float32: Identity, Identity_1 … Identity_11 = ONNX 출력 순서.  양자화본: PartitionedCall:j = 서명 이름 output_* 을 문자 순으로 늘어놓은 j번째."""
    m = {}
    for i, n in enumerate(names):
        base = n.split(';')[0]
        if base.startswith('Identity'):
            k = 0 if base == 'Identity' else int(base.split('_')[1])
        elif 'PartitionedCall:' in base:
            k = int(SIGNAME[int(base.split(':')[1])].split('_')[1])
        else:
            raise RuntimeError(f'출력 이름을 모름: {names}')
        m[ONNX_OUT[k]] = i
    return m


class OpenCVYuNet:
    def __init__(self, thr):
        self.thr, self.det, self.label = thr, None, 'OpenCV(CPU)'

    def detect(self, ext):
        if self.det is None:
            self.det = cv2.FaceDetectorYN.create(ONNX, '', (ext.shape[1], ext.shape[0]), self.thr, 0.3, 50)
        self.det.setInputSize((ext.shape[1], ext.shape[0]))
        _, raw = self.det.detect(ext)
        return [] if raw is None else [list(r) for r in raw]


def cmd_calib(replay, out, n):
    frames = list(mjpeg_frames(os.path.join(replay, 'video.mjpeg')))
    pick = np.linspace(10, len(frames) - 10, n).astype(int)
    pano, X = None, []
    for k in pick:
        im = cv2.imdecode(np.frombuffer(frames[k], np.uint8), cv2.IMREAD_COLOR)
        pano = pano or Panorama(*im.shape[:2])
        X.append(prep(pano.make(im))[0])
    np.save(out, np.stack(X).astype(np.float32))
    print(f'{len(X)}장 {np.stack(X).shape} → {out}')


def cmd_eval(a):
    det = OpenCVYuNet(a.thr) if a.backend == 'opencv' else None
    if det is None:
        net = TFLiteYuNet(a.model, a.backend, a.threads)
        label = net.label
    else:
        label = det.label
    pano = None; hit = {k: 0 for k in SEATS}; n = fp = 0; T = []
    fo = open(a.out, 'w') if a.out else None
    for k, jpg in enumerate(mjpeg_frames(os.path.join(a.replay, 'video.mjpeg'))):
        if k % a.every:
            continue
        im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        pano = pano or Panorama(*im.shape[:2])
        ext = pano.make(im)
        t0 = time.perf_counter()
        rows = det.detect(ext) if det else decode(net(prep(ext)), a.thr)
        T.append((time.perf_counter() - t0) * 1000)
        dets = sorted(((float(pano.deg(r[0] + r[2] / 2)), float(r[-1]), float(r[2] * r[3])) for r in rows), key=lambda d: -d[1] * d[2])
        keep = []
        for d in dets:
            if all(circ(d[0], q[0]) > DEDUP for q in keep):
                keep.append(d)
        n += 1
        for name, deg in SEATS.items():
            hit[name] += any(circ(d[0], deg) <= TOL for d in keep)
        fp += sum(all(circ(d[0], deg) > TOL for deg in SEATS.values()) for d in keep)
        if fo:
            fo.write(json.dumps({'frame': k, 'dets': [[round(d[0], 1), round(d[1], 3)] for d in keep],
                                 'boxes': [[round(float(v), 1) for v in r[:4]] for r in rows]}) + '\n')
    st = {'backend': label, 'thr': a.thr, 'frames': n, **{f'{k}_검출_%': round(100 * v / max(n, 1), 1) for k, v in hit.items()},
          '오검출_프레임당': round(fp / max(n, 1), 2), '검출_ms_중위': round(float(np.median(T)), 1), '검출_ms_p90': round(float(np.percentile(T, 90)), 1)}
    print(json.dumps(st, ensure_ascii=False), flush=True)
    if fo:
        fo.close()
    if a.backend in ('htp', 'gpu'):
        os._exit(0)                         # QNN delegate 정리 중 오류를 건너뛴다 (팀 공용 코드와 같은 이유)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['calib', 'eval']); ap.add_argument('replay'); ap.add_argument('dst', nargs='?')
    ap.add_argument('--n', type=int, default=48); ap.add_argument('--model'); ap.add_argument('--backend', default='htp')
    ap.add_argument('--every', type=int, default=4); ap.add_argument('--thr', type=float, default=0.6)
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--out')
    a = ap.parse_args()
    cmd_calib(a.replay, a.dst, a.n) if a.cmd == 'calib' else cmd_eval(a)
