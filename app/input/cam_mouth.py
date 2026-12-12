#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""360° 두 띠 영상에서 얼굴마다 입 움직임을 뽑아 cam.jsonl(문서/14 §4-3)로 쓴다. 화자 분리 2단계 시제품 (E13).

  experiments/diarization/E13_mouth_speaker/.venv/bin/python app/input/cam_mouth.py --replay 데이터/녹화/trial01/replay --out 실험/E13_입모양_화자/결과/trial01
  다른 영상: --mjpeg 파일 --times 시각파일(줄마다 epoch ms)   또는   --mjpeg 파일 --first-s 초 --fps 8

처리 (프레임마다)
  1. 위 띠(0~180°)와 아래 띠(180~360°)를 옆으로 이어 360° 한 줄로 만든다. 끝에 앞쪽을 조금 덧붙여
     0°/360° 이음매에 걸친 얼굴도 한 번에 잡힌다 (180° 이음매는 이어 붙이면서 저절로 이어진다, 문서/14 §3)
  2. YuNet으로 얼굴 → 각도가 8° 안으로 겹치면 하나만 남긴다 (이음매에 걸친 사람이 양쪽에 잡힘)
  3. 얼굴마다 둘레를 정사각형으로 잘라 MediaPipe Face Landmarker → 입 벌림 open, 표정 값 jawOpen, 머리 좌우 yaw
  4. 각도로 같은 사람을 이어 id를 붙이고, 최근 0.6초 open의 표준편차로 입 움직임 mouth(0~1)를 낸다 (지난 프레임만 — 실시간과 같게)

출력
  cam.jsonl   {"t_ms", "faces": [{"id","deg","mouth","yaw","box","strip", + "open","jaw","det"}]}
              앞 6개가 문서/14 §4-3 약속. open(입 벌림 비), jaw(jawOpen 0~1), det(검출 점수)는 덧붙인 필드
  cam_stats.json  프레임 수, 단계별 처리 시간(벽시계·CPU), 설정
"""
import argparse, collections, json, math, os, sys, time
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
YUNET = os.path.join(HERE, 'models', 'face_detection_yunet_2023mar.onnx')
LANDMARKER = os.path.join(HERE, 'models', 'face_landmarker.task')

# 문서/14 §3: 1080 기준 띠 경계 y 534~545 (흰 줄). 위 띠 0~533, 아래 띠 546~1079
TOP_END, BOT_START = 534, 546
WRAP = 0.08          # 360° 줄 끝에 덧붙이는 폭 (약 29°)
DEDUP_DEG = 8.0      # 이 안쪽으로 겹친 검출은 같은 얼굴
CROP = 2.0           # 얼굴 상자의 몇 배로 잘라 랜드마크를 찾나
CROP_PX = 256
# 입 랜드마크 (MediaPipe 478점): 입술 안쪽 위·아래 가운데, 입꼬리 안쪽 왼·오른
UP, LO, LC, RC = 13, 14, 78, 308
MOUTH_WIN = 0.6      # 초. E13 README §2에 먼저 정한 값
MOUTH_SCALE = 0.1    # 표준편차가 이만큼이면 mouth = 1
TRACK_DEG, TRACK_GAP = 20.0, 3.0


def circ(a, b):
    return abs((a - b + 180) % 360 - 180)


def mjpeg_frames(path):
    """MJPEG 이어 붙인 파일에서 JPEG를 하나씩 낸다 (파일 전체를 메모리에 올리지 않음)."""
    with open(path, 'rb') as f:
        buf = b''
        while True:
            chunk = f.read(1 << 20)
            if chunk:
                buf += chunk
            starts = []
            i = 0
            while True:
                j = buf.find(b'\xff\xd8\xff', i)
                if j < 0:
                    break
                starts.append(j); i = j + 3
            # 마지막 시작점 앞까지는 완성된 프레임
            for a, b in zip(starts, starts[1:]):
                yield buf[a:b]
            if not chunk:
                if starts:
                    yield buf[starts[-1]:]
                return
            buf = buf[starts[-1]:] if starts else buf


class Panorama:
    """두 띠 화면 → 360° 한 줄 (+ 끝 덧붙임). 좌표를 각도·원본 상자로 바꾼다."""

    def __init__(self, h, w):
        self.H, self.s = h, h / 1080.0
        self.h0 = int(round(TOP_END * self.s))
        self.b0 = int(round(BOT_START * self.s))
        self.sh = min(self.h0, h - self.b0)          # 띠 높이 (두 띠 같게)
        self.w = w
        self.pw = 2 * w                               # 360° 줄의 폭
        self.pad = int(self.pw * WRAP)

    def make(self, im):
        top = im[:self.sh]
        bot = im[self.b0:self.b0 + self.sh]
        p = np.hstack([top, bot])
        return np.hstack([p, p[:, :self.pad]])

    def deg(self, x):
        return (x % self.pw) / self.pw * 360.0

    def box(self, x, y, w, h):
        """360° 줄 좌표의 상자 → (원본 1920×1080 화면의 [x,y,w,h], strip)."""
        cx = (x + w / 2) % self.pw
        strip = 0 if cx < self.w else 1
        x0 = (x % self.pw) - strip * self.w
        if x0 > self.w:                              # 덧붙인 쪽에서 잡혀 경계를 넘은 경우
            x0 -= self.pw
        x0, x1 = max(0.0, x0), min(float(self.w), x0 + w)
        y0 = y + (self.b0 if strip else 0)
        k = 1 / self.s
        return [int(round(x0 * k)), int(round(y0 * k)), int(round((x1 - x0) * k)), int(round(h * k))], strip


class Tracker:
    """각도로 같은 사람을 잇는다. 자리에 앉은 회의라 프레임 사이 이동이 작다는 가정."""

    def __init__(self):
        self.tracks = {}          # id → {'deg', 't', 'hist': deque[(t, open)]}
        self.next = 0

    def assign(self, t, faces):
        live = {i: tr for i, tr in self.tracks.items() if t - tr['t'] <= TRACK_GAP}
        pairs = sorted((circ(f['deg'], tr['deg']), k, i) for k, f in enumerate(faces) for i, tr in live.items())
        used_f, used_t = set(), set()
        for d, k, i in pairs:
            if d > TRACK_DEG or k in used_f or i in used_t:
                continue
            faces[k]['id'] = i; used_f.add(k); used_t.add(i)
        for k, f in enumerate(faces):
            if k not in used_f:
                f['id'] = self.next
                self.tracks[self.next] = {'deg': f['deg'], 't': t, 'hist': collections.deque()}
                self.next += 1
        for f in faces:
            tr = self.tracks[f['id']]
            tr['deg'], tr['t'] = f['deg'], t
            if f['open'] is not None:
                tr['hist'].append((t, f['open']))
            while tr['hist'] and t - tr['hist'][0][0] > MOUTH_WIN + 1e-6:
                tr['hist'].popleft()
            v = [o for tt, o in tr['hist'] if t - tt < MOUTH_WIN - 1e-6]
            f['mouth'] = round(min(1.0, float(np.std(v)) / MOUTH_SCALE), 3) if len(v) >= 3 and f['open'] is not None else None


def make_landmarker(blend=True):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1,
        output_face_blendshapes=blend, output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    lm = vision.FaceLandmarker.create_from_options(opts)

    def run(crop_bgr):
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))
        if not r.face_landmarks:
            return None
        L = r.face_landmarks[0]
        p = lambda i: np.array([L[i].x, L[i].y])
        width = np.linalg.norm(p(LC) - p(RC))
        op = float(np.linalg.norm(p(UP) - p(LO)) / width) if width > 1e-6 else None
        jaw = next((b.score for b in r.face_blendshapes[0] if b.category_name == 'jawOpen'), None) if r.face_blendshapes else None
        yaw = None
        if r.facial_transformation_matrixes:
            M = np.array(r.facial_transformation_matrixes[0])
            yaw = float(np.degrees(np.arctan2(M[0, 2], M[2, 2])))
        return op, jaw, yaw
    run.close = lm.close        # 끝날 때 명시적으로 닫는다 (안 닫으면 종료 시 경고가 난다)
    return run


def crop(img, x, y, w, h):
    side = int(round(max(w, h) * CROP))
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    H, W = img.shape[:2]
    out = np.zeros((side, side, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + side), min(H, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (CROP_PX, CROP_PX))


def frame_times(a, n_hint=None):
    if a.replay:
        meta = json.load(open(os.path.join(a.replay, 'video.json')))
        first, fps = meta['first_s'], meta['fps']
        return lambda k: int(round((first + k / fps) * 1000))
    if a.times:
        ts = [int(float(l)) for l in open(a.times) if l.strip()]
        return lambda k: ts[k] if k < len(ts) else None
    return lambda k: int(round((a.first_s + k / a.fps) * 1000))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--replay', help='재생 폴더 (video.mjpeg + video.json)')
    ap.add_argument('--mjpeg', help='MJPEG 파일 (--times 또는 --first-s/--fps와 함께)')
    ap.add_argument('--times', help='프레임마다 epoch ms 한 줄')
    ap.add_argument('--first-s', type=float)
    ap.add_argument('--fps', type=float)
    ap.add_argument('--out', required=True, help='결과 폴더')
    ap.add_argument('--det-h', type=int, default=267, help='얼굴 검출에 쓰는 띠 높이(px). 540p 재생 영상의 띠 높이가 267')
    ap.add_argument('--det-thr', type=float, default=0.6)
    ap.add_argument('--threads', type=int, default=1, help='OpenCV 스레드 (보드 작은 코어 추정용으로 1)')
    ap.add_argument('--max-frames', type=int)
    ap.add_argument('--det-every', type=int, default=1, help='얼굴 검출을 N프레임에 한 번만 (사이는 직전 상자 재사용) — 보드 속도 후보')
    ap.add_argument('--no-blend', action='store_true', help='표정 값(jaw)을 끈다 — 보드 속도 후보')
    ap.add_argument('--save-kp', action='store_true', help='360° 한 줄 좌표의 얼굴 상자(ext)와 YuNet 5점(kp)도 쓴다 — 기울기 맞춤 시험용')
    a = ap.parse_args()
    src = os.path.join(a.replay, 'video.mjpeg') if a.replay else a.mjpeg
    if not src:
        sys.exit('--replay 또는 --mjpeg가 필요하다')
    os.makedirs(a.out, exist_ok=True)
    cv2.setNumThreads(a.threads)
    tf = frame_times(a)
    det = None
    lmk = make_landmarker(not a.no_blend)
    faces = []
    trk = Tracker()
    pano = None
    st = collections.defaultdict(float)
    n = nf = 0
    t_all, c_all = time.time(), time.process_time()
    with open(os.path.join(a.out, 'cam.jsonl'), 'w') as fo:
        for k, jpg in enumerate(mjpeg_frames(src)):
            if a.max_frames and k >= a.max_frames:
                break
            t_ms = tf(k)
            if t_ms is None:
                break
            w0, c0 = time.time(), time.process_time()
            im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            if pano is None:
                pano = Panorama(*im.shape[:2])
            ext = pano.make(im)
            w1, c1 = time.time(), time.process_time()
            sc = a.det_h / pano.sh
            small = cv2.resize(ext, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if abs(sc - 1) > 1e-3 else ext
            if k % a.det_every == 0:
                if det is None:
                    det = cv2.FaceDetectorYN.create(YUNET, '', (small.shape[1], small.shape[0]), a.det_thr, 0.3, 50)
                det.setInputSize((small.shape[1], small.shape[0]))
                _, raw = det.detect(small)
                cand = []
                for r in ([] if raw is None else raw):
                    x, y, w, h = (float(v) / sc for v in r[:4])
                    kp = [round(float(v) / sc, 1) for v in r[4:14]]          # 눈 둘·코·입꼬리 둘 (360° 한 줄 좌표)
                    cand.append({'x': x, 'y': y, 'w': w, 'h': h, 'det': float(r[14]), 'deg': pano.deg(x + w / 2), 'kp': kp})
                cand.sort(key=lambda c: -c['det'] * c['w'] * c['h'])    # 크고 확실한 쪽을 남긴다 (이음매에 잘린 쪽은 작다)
                faces = []
                for c in cand:
                    if all(circ(c['deg'], f['deg']) > DEDUP_DEG for f in faces):
                        faces.append(c)
            w2, c2 = time.time(), time.process_time()
            out = []
            for c in faces:
                res = lmk(crop(ext, c['x'], c['y'], c['w'], c['h']))
                box, strip = pano.box(c['x'], c['y'], c['w'], c['h'])
                op, jaw, yaw = res if res else (None, None, None)
                out.append({'deg': round(c['deg'], 1), 'open': None if op is None else round(op, 4),
                            'jaw': None if jaw is None else round(jaw, 3), 'yaw': None if yaw is None else round(yaw, 1),
                            'box': box, 'strip': strip, 'det': round(c['det'], 3),
                            'ext': [round(c['x'], 1), round(c['y'], 1), round(c['w'], 1), round(c['h'], 1)], 'kp': c['kp']})
                nf += 1
            w3, c3 = time.time(), time.process_time()
            trk.assign(t_ms / 1000, out)
            order = ['id', 'deg', 'mouth', 'yaw', 'box', 'strip', 'open', 'jaw', 'det'] + (['ext', 'kp'] if a.save_kp else [])
            fo.write(json.dumps({'t_ms': t_ms, 'faces': [{key: f[key] for key in order} for f in out]}) + '\n')
            for key, dw, dc in (('decode', w1 - w0, c1 - c0), ('detect', w2 - w1, c2 - c1), ('landmark', w3 - w2, c3 - c2)):
                st[key + '_wall'] += dw; st[key + '_cpu'] += dc
            n += 1
            if n % 400 == 0:
                print(f'[cam] {n}프레임, 얼굴 {nf}개, {n / (time.time() - t_all):.1f} fps', flush=True)
    stats = {'frames': n, 'faces': nf, 'source': src, 'frame_hw': None if pano is None else [pano.H, pano.w],
             'det_h': a.det_h, 'det_every': a.det_every, 'blendshapes': not a.no_blend, 'opencv_threads': a.threads, 'mouth_win_s': MOUTH_WIN, 'mouth_scale': MOUTH_SCALE,
             'wall_s': round(time.time() - t_all, 1), 'cpu_s': round(time.process_time() - c_all, 1),
             'per_frame_ms': {k: round(v / max(n, 1) * 1000, 2) for k, v in st.items()},
             'per_face_landmark_ms': {k: round(st[f'landmark_{k}'] / max(nf, 1) * 1000, 2) for k in ('wall', 'cpu')}}
    lmk.close()
    json.dump(stats, open(os.path.join(a.out, 'cam_stats.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
