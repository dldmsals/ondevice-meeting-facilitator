#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""360° 두 띠 화면에서 얼굴 검출기 비교 (E13, 보드에서). 팀 공용 pipeline의 BlazeFace(float, CPU)를 두 방식으로 돌린다.

  cd ~/meeting_ai/E13 && taskset -c 0-3 .venv/bin/python detector_compare.py --replay replay --mode full --out 결과/det_blaze_full
  모드  full   팀 공용 pipeline 그대로 — 화면 전체를 256×256으로 줄여(비율 유지, 아래 채움) 한 번
        tiles  위·아래 띠를 이어 붙인 360° 한 줄(cam_mouth.py와 같음)을 띠 높이 정사각형 타일로 잘라 여러 번 (얼굴을 거의 안 줄임)

trial01은 두 사람 자리(카메라 6.9°, 280.9°)가 정해져 있어, 자리마다 25° 안에 얼굴이 잡힌 프레임 비율과 그 밖의 검출(오검출)을 센다.
팀 공용 코드(~/rubik-model-collision-followup/src/facedet.py, tflite_qnn.py)와 모델은 가져다 실행만 한다.
"""
import argparse, json, os, sys, time
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'app', 'input'))   # cam_mouth.py는 저장소 app/input/
from cam_mouth import Panorama, mjpeg_frames

SEATS = {'seat1': 6.9, 'seat2': 280.9}
TOL, DEDUP = 25.0, 8.0


def circ(a, b):
    return abs((a - b + 180) % 360 - 180)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', required=True)
    ap.add_argument('--mode', choices=['full', 'tiles'], required=True)
    ap.add_argument('--thr', type=float, default=0.5, help='팀 공용 pipeline 기본값 0.5')
    ap.add_argument('--stride', type=float, default=0.75, help='tiles: 타일 간격 = 띠 높이 × 이 값')
    ap.add_argument('--every', type=int, default=1, help='N프레임마다 한 번 (팀 공용 pipeline은 초당 2회)')
    ap.add_argument('--src', default=os.path.expanduser('~/rubik-model-collision-followup/src'))
    ap.add_argument('--model', default=os.path.expanduser('~/rubik-model-collision/models/vision/float/mediapipe_face-tflite-float/face_detector.tflite'))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import tflite_qnn as T
    from facedet import letterbox, decode, IN
    m = T.Model(a.model, 'cpu', threads=2)                       # 팀 공용 pipeline과 같은 설정 (float CPU 2스레드)
    os.makedirs(a.out, exist_ok=True)
    pano = None
    hit = {k: 0 for k in SEATS}
    n = fp = calls = 0
    t_det = 0.0
    fo = open(os.path.join(a.out, 'det.jsonl'), 'w')
    for k, jpg in enumerate(mjpeg_frames(os.path.join(a.replay, 'video.mjpeg'))):
        if k % a.every:
            continue
        im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if pano is None:
            pano = Panorama(*im.shape[:2])
        H, W = im.shape[:2]
        dets = []                                            # (deg, score)
        t0 = time.perf_counter()
        if a.mode == 'full':
            x, s = letterbox(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            m.set_input(0, (x.astype(np.float32) / 255.0)[None] if m.inputs[0]['dtype'] != np.uint8 else x[None])
            m.invoke(); calls += 1
            for b in decode(m, thr=a.thr):
                cx, cy = (b[0] + b[2]) / 2 * IN / s, (b[1] + b[3]) / 2 * IN / s     # 원본 화면 좌표
                strip = 0 if cy < pano.h0 else 1
                dets.append((float((cx / W) * 180 + 180 * strip), float(b[4])))
        else:
            ext = cv2.cvtColor(pano.make(im), cv2.COLOR_BGR2RGB)
            side = pano.sh
            step = max(1, int(side * a.stride))
            for x0 in range(0, ext.shape[1] - side + 1, step):
                tile = cv2.resize(ext[:, x0:x0 + side], (IN, IN), interpolation=cv2.INTER_LINEAR)
                m.set_input(0, (tile.astype(np.float32) / 255.0)[None] if m.inputs[0]['dtype'] != np.uint8 else tile[None])
                m.invoke(); calls += 1
                for b in decode(m, thr=a.thr):
                    cx = x0 + (b[0] + b[2]) / 2 * side
                    dets.append((float(pano.deg(cx)), float(b[4])))
            dets.sort(key=lambda d: -d[1])
            keep = []
            for d in dets:
                if all(circ(d[0], q[0]) > DEDUP for q in keep):
                    keep.append(d)
            dets = keep
        t_det += time.perf_counter() - t0
        n += 1
        for name, deg in SEATS.items():
            if any(circ(d[0], deg) <= TOL for d in dets):
                hit[name] += 1
        fp += sum(1 for d in dets if all(circ(d[0], deg) > TOL for deg in SEATS.values()))
        fo.write(json.dumps({'frame': k, 'dets': [[round(d[0], 1), round(d[1], 3)] for d in dets]}) + '\n')
    fo.close()
    st = {'mode': a.mode, 'thr': a.thr, 'frames': n, 'every': a.every,
          **{f'{k}_검출_%': round(100 * v / max(n, 1), 1) for k, v in hit.items()},
          '오검출_프레임당': round(fp / max(n, 1), 2), '호출_프레임당': round(calls / max(n, 1), 1),
          '검출_ms_프레임당': round(t_det / max(n, 1) * 1000, 1)}
    json.dump(st, open(os.path.join(a.out, 'stats.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(st, ensure_ascii=False), flush=True)
    os._exit(0)


if __name__ == '__main__':
    main()
