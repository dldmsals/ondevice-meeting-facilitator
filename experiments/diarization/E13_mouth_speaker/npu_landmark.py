#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""입 랜드마크만 다른 모델로 바꿔 cam.jsonl을 다시 만든다 (E13, 보드에서).
모델: 팀 공용 NPU 모델(Qualcomm AI Hub MediaPipe face_landmark_detector, 192×192 → 468점) 또는
MediaPipe Face Landmarker 묶음 안의 478점 모델(face_landmarks_detector_478.tflite, 256×256). 입력 크기·형식은 모델에서 읽는다.

  cd ~/meeting_ai/E13 && taskset -c 0-3 .venv/bin/python npu_landmark.py --replay replay --cam 결과/trial01_mac_cam.jsonl \
      --model ~/rubik-model-collision/models/vision/w8a8/mediapipe_face-tflite-w8a8/face_landmark_detector.tflite --backend htp \
      --out 결과/npu_w8a8

얼굴 상자는 맥 cam.jsonl(YuNet)의 것을 그대로 쓴다 → 랜드마크 모델만 다르다. 상자 둘레 1.5배 정사각형(MediaPipe ROI 관례)을 잘라 넣는다.
--rotate: YuNet 눈 두 점(cam_mouth.py --save-kp의 kp)으로 기울기를 바로 세워 자른다 (MediaPipe가 안에서 하는 것과 같은 방식).
`open`·`mouth` 계산과 추적은 cam_mouth.py와 같다. 팀 공용 코드(~/rubik-model-collision/src/tflite_qnn.py)는 가져다 실행만 한다.
"""
import argparse, json, os, sys, time
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'app', 'input'))   # cam_mouth.py는 저장소 app/input/
from cam_mouth import Panorama, Tracker, mjpeg_frames, UP, LO, LC, RC

ROI = 1.5
SCORE_MIN = 0.3            # cam_mouth.py의 min_face_presence_confidence와 같게


def square_crop(img, cx, cy, side, size=192):
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    H, W = img.shape[:2]
    out = np.zeros((s, s, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + s), min(H, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_LINEAR)


def rotated_crop(img, cx, cy, side, angle_deg, size):
    """(cx, cy) 둘레 side 정사각형을 angle만큼 돌려 눈을 수평으로 맞춘 뒤 size×size로."""
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, size / side)
    M[0, 2] += size / 2 - cx
    M[1, 2] += size / 2 - cy
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', required=True)
    ap.add_argument('--cam', required=True, help='얼굴 상자를 가져올 cam.jsonl (맥 YuNet 결과)')
    ap.add_argument('--model', required=True)
    ap.add_argument('--backend', default='htp', choices=['htp', 'cpu', 'gpu'])
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--qnn-src', default=os.path.expanduser('~/rubik-model-collision/src'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-frames', type=int)
    ap.add_argument('--rotate', action='store_true', help='YuNet 눈 두 점으로 기울기 맞춤 (cam.jsonl에 ext·kp 필요)')
    a = ap.parse_args()
    sys.path.insert(0, a.qnn_src)
    import tflite_qnn as T
    os.makedirs(a.out, exist_ok=True)
    m = T.Model(a.model, backend=a.backend, threads=a.threads)
    label = T.backend_label(m) if hasattr(T, 'backend_label') else a.backend
    print(f'[npu] model={os.path.basename(os.path.dirname(a.model))} backend={label}', flush=True)
    S = int(m.inputs[0]['shape'][1])
    quant_in = m.inputs[0]['dtype'] == np.uint8
    names = [o['name'] for o in m.outputs]
    i_lm = next(i for i, o in enumerate(m.outputs) if int(np.prod(o['shape'])) in (468 * 3, 478 * 3))
    i_sc = names.index('scores') if 'scores' in names else names.index('Identity_1')
    print(f'[npu] 입력 {S}×{S} {"uint8" if quant_in else "float"}, 점 출력 {names[i_lm]}, 점수 출력 {names[i_sc]}, 기울기 맞춤 {a.rotate}', flush=True)
    angles = []
    cams = [json.loads(l) for l in open(a.cam)]
    trk, pano = Tracker(), None
    t_lm, n_lm, n_fail, n = 0.0, 0, 0, 0
    with open(os.path.join(a.out, 'cam.jsonl'), 'w') as fo:
        for k, jpg in enumerate(mjpeg_frames(os.path.join(a.replay, 'video.mjpeg'))):
            if k >= len(cams) or (a.max_frames and k >= a.max_frames):
                break
            im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if pano is None:
                pano = Panorama(*im.shape[:2])
            ext = pano.make(im)
            out = []
            for f in cams[k]['faces']:
                x, y, w, h = f['box']
                s = pano.s
                cx = f['deg'] / 360 * pano.pw
                if cx < pano.pad / 2:
                    cx += pano.pw                       # 0° 이음매: 덧붙인 쪽에서 온전한 얼굴
                cy = y * s - (pano.b0 if f['strip'] else 0) + h * s / 2
                if a.rotate:
                    ex, ey, ew, eh = f['ext']
                    kp = f['kp']
                    ang = float(np.degrees(np.arctan2(kp[3] - kp[1], kp[2] - kp[0])))
                    angles.append(ang)
                    rgb = cv2.cvtColor(rotated_crop(ext, ex + ew / 2, ey + eh / 2, ROI * max(ew, eh), ang, S), cv2.COLOR_BGR2RGB)
                else:
                    rgb = cv2.cvtColor(square_crop(ext, cx, cy, ROI * max(w, h) * s, S), cv2.COLOR_BGR2RGB)
                x_in = rgb[None] if quant_in else (rgb.astype(np.float32) / 255.0)[None]
                t0 = time.perf_counter()
                m.set_input(0, x_in); m.invoke()
                t_lm += time.perf_counter() - t0; n_lm += 1
                L = np.asarray(m.get_output(i_lm)).reshape(-1, 3)
                score = float(np.asarray(m.get_output(i_sc)).ravel()[0])
                if not 0.0 <= score <= 1.0:
                    score = float(1 / (1 + np.exp(-score)))          # 478점 모델은 로짓으로 낸다
                op = None
                if score >= SCORE_MIN:
                    width = np.linalg.norm(L[LC, :2] - L[RC, :2])
                    op = float(np.linalg.norm(L[UP, :2] - L[LO, :2]) / width) if width > 1e-6 else None
                else:
                    n_fail += 1
                out.append({'deg': f['deg'], 'open': None if op is None else round(op, 4), 'jaw': None, 'yaw': None,
                            'box': f['box'], 'strip': f['strip'], 'det': f.get('det'), 'lm_score': round(score, 3)})
            trk.assign(cams[k]['t_ms'] / 1000, out)
            order = ['id', 'deg', 'mouth', 'yaw', 'box', 'strip', 'open', 'jaw', 'det', 'lm_score']
            fo.write(json.dumps({'t_ms': cams[k]['t_ms'], 'faces': [{q: o[q] for q in order} for o in out]}) + '\n')
            n += 1
            if n % 500 == 0:
                print(f'[npu] {n}프레임', flush=True)
    st = {'frames': n, 'faces': n_lm, 'landmark_fail(score<0.3)': n_fail, 'backend': label, 'model': a.model,
          'landmark_ms_per_face': round(t_lm / max(n_lm, 1) * 1000, 2), 'roi': ROI, 'rotate': a.rotate, 'input': S,
          'angle_abs_median_deg': round(float(np.median(np.abs(angles))), 1) if angles else None,
          'angle_abs_p95_deg': round(float(np.percentile(np.abs(angles), 95)), 1) if angles else None}
    json.dump(st, open(os.path.join(a.out, 'stats.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(st, ensure_ascii=False), flush=True)
    os._exit(0)                                         # QNN delegate 정리 중에 죽는 일이 있어 건너뛴다 (팀 공용 코드와 같은 이유)


if __name__ == '__main__':
    main()
