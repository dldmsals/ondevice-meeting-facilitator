# -*- coding: utf-8 -*-
"""실시간 카메라 입 움직임 (11-30, 사용자 "카메라 실시간 연결 바로 시작해") — board_live.py가 따로 프로세스로 띄운다.

E13(cam_mouth.py)·E20(yunet_npu.py)·npu_landmark.py를 실시간으로 잇는다. 모두 보드 NPU:
  960×540 화면 → 360° 한 줄(2073×267) → YuNet int8(NPU, 288×2080) → 얼굴마다 눈 두 점으로 기울기 맞춰 1.5배 정사각형
  → 입 랜드마크(AI Hub MediaPipe w8a8, NPU, 192×192, 468점) → 입 벌림 비(13·14 ÷ 78·308) → 각도로 사람 잇기 → 지난 0.6초
  표준편차 ÷ 0.1 = mouth(0~1)  (D-098, cam_mouth.py와 같은 계산)

입력  --udp PORT   실시간: viewer의 카메라 ffmpeg가 같은 화면(960×540 MJPEG 8fps)을 127.0.0.1:PORT로도 보낸다. 시각 = 받은 시각 − 지연
      --video F    녹음 재생: 세션의 video.mkv(프레임마다 벽시계 시각)를 직접 읽는다. stdin "clock <t_ms> <wall_s>"
                   (board_live 재생이 시작된 녹음 시각과 그때의 벽시계)를 받으면 그 시각부터 녹음 시각에 맞춰 흘린다
출력  stdout JSON 줄: {"ev":"cam_ready",...} 한 번, 그 뒤 프레임마다 {"t_ms","faces":[{"id","deg","mouth","open","det","lm"}]}
"""
import argparse, json, os, socket, subprocess, sys, threading, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
HOME = os.path.expanduser('~')
from cam_mouth import Panorama, Tracker, UP, LO, LC, RC, circ   # noqa: E402
from yunet_npu import TFLiteYuNet, prep, decode                  # noqa: E402

YUNET = os.path.join(HERE, 'yunet_288x2080_full_integer_quant.tflite')
LMK = f'{HOME}/rubik-model-collision/models/vision/w8a8/mediapipe_face-tflite-w8a8/face_landmark_detector.tflite'
W, H, FPS = 960, 540, 8
ROI, SCORE_MIN, DEDUP = 1.5, 0.3, 8.0
LIVE_LAG_MS = 150            # 카메라 → ffmpeg → UDP 지연 대략값 (실시간 때 받은 시각에서 뺀다)


def out(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + '\n'); sys.stdout.flush()


class Landmark:
    def __init__(self, path, backend='htp'):
        sys.path.insert(0, f'{HOME}/rubik-model-collision/src')        # 팀 공용 tflite_qnn.py — 실행만
        import tflite_qnn as T
        self.m = T.Model(path, backend, threads=1)
        self.S = int(self.m.inputs[0]['shape'][1])
        self.quant = self.m.inputs[0]['dtype'] == np.uint8
        names = [o['name'] for o in self.m.outputs]
        self.i_lm = next(i for i, o in enumerate(self.m.outputs) if int(np.prod(o['shape'])) in (468 * 3, 478 * 3))
        self.i_sc = names.index('scores') if 'scores' in names else names.index('Identity_1')

    def open_ratio(self, ext, x, y, w, h, kp):
        cx, cy, side = x + w / 2, y + h / 2, ROI * max(w, h)
        ang = float(np.degrees(np.arctan2(kp[3] - kp[1], kp[2] - kp[0])))           # 눈 두 점 → 기울기 (npu_landmark.py --rotate)
        M = cv2.getRotationMatrix2D((cx, cy), ang, self.S / side)
        M[0, 2] += self.S / 2 - cx; M[1, 2] += self.S / 2 - cy
        rgb = cv2.cvtColor(cv2.warpAffine(ext, M, (self.S, self.S), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)), cv2.COLOR_BGR2RGB)
        self.m.set_input(0, rgb[None] if self.quant else (rgb.astype(np.float32) / 255.0)[None]); self.m.invoke()
        L = np.asarray(self.m.get_output(self.i_lm)).reshape(-1, 3)
        sc = float(np.asarray(self.m.get_output(self.i_sc)).ravel()[0])
        if not 0.0 <= sc <= 1.0:
            sc = float(1 / (1 + np.exp(-sc)))
        if sc < SCORE_MIN:
            return None, sc
        wid = np.linalg.norm(L[LC, :2] - L[RC, :2])
        return (float(np.linalg.norm(L[UP, :2] - L[LO, :2]) / wid) if wid > 1e-6 else None), sc


class UdpFrames:
    """ffmpeg -f mjpeg udp:// 로 오는 바이트를 JPEG로 잘라 가장 최근 것만 남긴다."""

    def __init__(self, port):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        self.s.bind(('127.0.0.1', port))
        self.latest, self.cv = None, threading.Condition()
        threading.Thread(target=self._rx, daemon=True).start()

    def _rx(self):
        buf = b''
        while True:
            buf += self.s.recv(65536)
            while True:
                a = buf.find(b'\xff\xd8')
                b = buf.find(b'\xff\xd9', a + 2) if a >= 0 else -1
                if a < 0 or b < 0:
                    buf = buf[a:] if a > 0 else buf
                    break
                with self.cv:
                    self.latest = (time.time(), buf[a:b + 2]); self.cv.notify()
                buf = buf[b + 2:]
            if len(buf) > 4 << 20:
                buf = b''

    def get(self):
        with self.cv:
            while self.latest is None:
                self.cv.wait()
            t, jpg = self.latest; self.latest = None
        im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        return int(t * 1000) - LIVE_LAG_MS, im


class VideoFrames:
    """녹음 재생: video.mkv(벽시계 PTS)를 board_live 재생 시각에 맞춰 8fps로 낸다."""

    def __init__(self, path):
        self.path = path
        self.vs = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=start_time', '-of', 'csv=p=0', path]).strip())
        self.clock = None
        threading.Thread(target=self._stdin, daemon=True).start()

    def _stdin(self):
        for line in sys.stdin:
            p = line.split()
            if len(p) == 3 and p[0] == 'clock':
                self.clock = (int(p[1]), float(p[2]))

    def frames(self):
        while self.clock is None:
            time.sleep(0.05)
        t0_ms, wall0 = self.clock
        off = max(0.0, t0_ms / 1000 - self.vs)
        p = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-ss', f'{off:.3f}', '-i', self.path,
                              '-vf', f'fps={FPS},scale={W}:{H}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
        n, k = W * H * 3, 0
        while True:
            raw = p.stdout.read(n)
            if len(raw) < n:
                return
            t_ms = int((self.vs + off) * 1000 + k * 1000 / FPS)
            due = wall0 + (t_ms - t0_ms) / 1000
            k += 1
            dt = due - time.time()
            if dt < -0.2:                                   # 처리가 밀렸으면 이 프레임은 건너뛴다
                continue
            if dt > 0:
                time.sleep(dt)
            yield t_ms, np.frombuffer(raw, np.uint8).reshape(H, W, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--udp', type=int); ap.add_argument('--video')
    ap.add_argument('--thr', type=float, default=0.6, help='YuNet 검출 기준')
    a = ap.parse_args()
    t0 = time.time()
    det = TFLiteYuNet(YUNET, 'htp', threads=1)
    lmk = Landmark(LMK, 'htp')
    out({'ev': 'cam_ready', 'det': det.label, 'load_s': round(time.time() - t0, 1), 'src': 'udp' if a.udp else 'video'})
    if a.udp:
        src = UdpFrames(a.udp)
        gen = iter(src.get, None)
    else:
        gen = VideoFrames(a.video).frames()
    pano, trk, n, T = None, Tracker(), 0, []
    for t_ms, im in gen:
        if im is None:
            continue
        s = time.perf_counter()
        if im.shape[:2] != (H, W):
            im = cv2.resize(im, (W, H))
        pano = pano or Panorama(H, W)
        ext = pano.make(im)
        rows = decode(det(prep(ext)), a.thr)
        cand = sorted(({'x': r[0], 'y': r[1], 'w': r[2], 'h': r[3], 'kp': [float(v) for v in r[4:14]], 'det': float(r[-1]),
                        'deg': pano.deg(r[0] + r[2] / 2)} for r in rows), key=lambda c: -c['det'] * c['w'] * c['h'])
        faces = []
        for c in cand:
            if all(circ(c['deg'], f['deg']) > DEDUP for f in faces):
                faces.append(c)
        res = []
        for c in faces:
            op, sc = lmk.open_ratio(ext, c['x'], c['y'], c['w'], c['h'], c['kp'])
            res.append({'deg': round(c['deg'], 1), 'open': None if op is None else round(op, 4), 'det': round(c['det'], 3), 'lm': round(sc, 3)})
        trk.assign(t_ms / 1000, res)
        T.append((time.perf_counter() - s) * 1000); n += 1
        rec = {'t_ms': t_ms, 'faces': [{k: f.get(k) for k in ('id', 'deg', 'mouth', 'open', 'det', 'lm')} for f in res]}
        if n % 40 == 0:
            rec['ms'] = round(float(np.median(T[-40:])), 1)          # 프레임 처리 시간 (중위, 최근 40장)
        out(rec)
    out({'ev': 'cam_done', 'frames': n})
    os._exit(0)                                                      # QNN 정리 중 오류를 건너뛴다 (팀 공용 코드와 같은 이유)


if __name__ == '__main__':
    main()
