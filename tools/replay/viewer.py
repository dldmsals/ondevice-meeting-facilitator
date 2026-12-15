#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""화자 분리 실시간 데모 (1단계: 소리 크기 + 칩 방향). 맥에서 실행한다.

실시간에서는 화자 판단과 받아쓰기를 모두 보드(board_live.py)가 하고, 맥은 화면만 그린다 (온디바이스, D-090).
재생 모드만 맥이 직접 판단한다 (보드 없이 도는 대비책).

  실시간   python3 tools/replay/viewer.py --host <보드 IPv6>          (맥에서. 보드 영상·신호를 SSH로 받는다)
           python3 viewer.py --local                               (보드에서. HDMI 모니터에 바로 띄운다)
           (회의록용 녹음까지)  --save 세션ID
  재생     python3 tools/replay/viewer.py --replay 데이터/녹화/trial01/replay --seats "사람1:33.5:6.9,사람2:295.2:280.9"
  확인용   위 명령에 --snap 6,12,30 --snap-out 폴더   (창 없이 그 시각의 화면을 그림으로 저장)
  진행 보조 (11-26)  실시간 명령에 --agenda "안건1|안건2|안건3" --kind 학생
           → 왼쪽 위에 현재 안건·안건 밖 시간, 개입할 때 영상 위에 문장(10초)과 보드 스피커 소리. 판단은 보드(facilitator.py)
           키 t: 스피커 시험 (현재 안건의 틀 문장 하나)

처음  2~6  참석자 수 고르기 (이름은 참석자 1, 참석자 2, …)
키   1~6  자리 등록 — 그 사람이 말하는 도중에 누르고, 등록이 뜨면 화면에서 얼굴을 클릭
     0    통계 초기화      +/-  말소리 기준 조절      f  전체 화면      r  다시 연결      q  끝

판단: 소리가 바닥(최근 15초의 하위 10%)보다 기준(기본 12dB) 이상 크면 말소리로 보고,
칩 방향이 가장 가까운 등록 자리(±25° 안)를 화자로 본다. 0.3초 창에서 다수결.
카메라는 자리 위치를 보여 주는 데만 쓴다. 입 움직임으로 확정하는 2단계는 아직 없다 (문서/14).
"""
import argparse, collections, json, math, os, queue, shlex, subprocess, sys, threading, time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

VW, VH, PH = 960, 540, 310            # 영상 영역, 아래 패널 높이 (참석자 6명까지)
STRIP = (0, 267, 272, 540)            # 위 띠 0~266, 아래 띠 272~539 (1080 기준 534~545를 비례로)
CAM_PORT = 5591                       # 11-30: 보드 카메라 입 움직임(cam_live.py)이 같은 화면을 UDP로 받는다
CAM_OFFSET = -20.4                    # trial01: 카메라 각도 = 칩 방향 − 20.4° (문서/14 §3, D-087)
SAY_WAIT = 8.0                  # 12-01: 진행 보조 문장을 화면에 띄우기 전 재생 알림을 기다리는 최대 초 (말 끊김 5초 + 합성 여유)
COLORS = [(0, 140, 255), (230, 170, 0), (210, 90, 210), (90, 200, 90), (60, 60, 230), (200, 200, 60)]   # BGR
CTRL = os.path.expanduser('~/.ssh/cm-rubik')
CAM = '/dev/v4l/by-id/usb-Magic_Control_Technology_Corp._j5create_360_Meeting_Webcam_V1.00.31-video-index0'
FONTS = ['/System/Library/Fonts/AppleSDGothicNeo.ttc',                    # 맥
         '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',         # 우분투 fonts-noto-cjk
         '/usr/share/fonts/truetype/nanum/NanumGothic.ttf']                # 우분투 fonts-nanum
FONT = next((f for f in FONTS if os.path.exists(f)), None)
WIN = 'Speaker diarization demo'


def deg_to_xy(deg):
    deg %= 360
    s = 0 if deg < 180 else 1
    x = (deg - 180 * s) / 180 * VW
    y = (STRIP[0] + STRIP[1]) / 2 if s == 0 else (STRIP[2] + STRIP[3]) / 2
    return int(x), int(y)


def circ_mean(a):
    r = np.deg2rad(a)
    return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)


def dominant(ds, width=20):
    """가장 많이 모인 방향(10° 칸 봉우리) 둘레 ±width°의 원형 평균과 그 개수.
    평균만 내면 다른 사람 말이 섞였을 때 두 방향 사이로 빠진다 (trial01: 33°·295° 섞여 351°)."""
    a = np.asarray(ds, float) % 360
    if len(a) == 0:
        return None, 0
    h = np.bincount((a // 10).astype(int) % 36, minlength=36)
    pk = int(np.argmax(h + np.roll(h, 1) + np.roll(h, -1))) * 10 + 5
    near = a[np.abs((a - pk + 180) % 360 - 180) <= width]
    return circ_mean(near), len(near)


class Diarizer:
    """20ms 신호를 하나씩 받아 지금 화자를 정한다."""

    def __init__(self, n, margin=12.0, tol=25.0):
        self.n, self.margin, self.tol = n, margin, tol
        self.seat_doa = [None] * n
        self.hist = collections.deque(maxlen=750)          # 최근 15초 소리 크기
        self.floor, self.k = -60.0, 0
        self.win = collections.deque(maxlen=15)            # 0.3초
        self.cur, self.last_on = None, -1e9
        self.recent = collections.deque()                  # (t, 방향) 최근 5초의 말소리
        self.reset_stats()
        self.last_doa, self.last_db = None, -100.0

    def reset_stats(self):
        self.total = [0.0] * self.n
        self.timeline = collections.deque()                # (t, 화자) 최근 60초
        self.log = []                                       # (t, 화자) 저장용

    def label(self, db, doa):
        if doa is None or db < self.floor + self.margin:
            return None                                     # 말소리 아님
        best, bd = -1, 1e9
        for i, d in enumerate(self.seat_doa):
            if d is not None:
                dd = abs((doa - d + 180) % 360 - 180)
                if dd < bd:
                    best, bd = i, dd
        return best if bd <= self.tol else -1               # -1: 말소리인데 등록된 자리가 아님

    def push(self, t, db, doa):
        self.hist.append(db)
        self.k += 1
        if self.k % 25 == 0 and len(self.hist) >= 50:
            self.floor = float(np.percentile(self.hist, 10))
        self.last_doa, self.last_db = doa, db
        if doa is not None and db >= self.floor + self.margin:
            self.recent.append((t, doa))
        while self.recent and t - self.recent[0][0] > 5:
            self.recent.popleft()
        self.win.append(self.label(db, doa))
        c = collections.Counter(l for l in self.win if l is not None)
        if c and c.most_common(1)[0][1] >= 6:               # 0.3초 중 0.12초 이상 말소리
            self.cur, self.last_on = c.most_common(1)[0][0], t
        elif t - self.last_on > 0.5:                        # 말 사이 짧은 쉼에 상자가 깜박이지 않게 0.5초 유지
            self.cur = None
        if self.cur is not None and self.cur >= 0:
            self.total[self.cur] += 0.02
        self.timeline.append((t, self.cur))
        while self.timeline and t - self.timeline[0][0] > 60:
            self.timeline.popleft()
        self.log.append((t, self.cur))

    def push_remote(self, t, db, doa, spk, floor):
        """보드가 정한 화자를 그대로 받는다 (실시간). 맥은 통계와 타임라인만 센다."""
        self.last_doa, self.last_db, self.cur = doa, db, spk
        if floor is not None:
            self.floor = floor
        if spk is not None and 0 <= spk < self.n:
            self.total[spk] += 0.02
        self.timeline.append((t, spk))
        while self.timeline and t - self.timeline[0][0] > 60:
            self.timeline.popleft()


class LiveSource:
    """보드 영상과 판단 결과를 SSH 두 개로 받는다. 보드에 서버를 열지 않는다."""

    def __init__(self, host, save=None):
        self.host, self.save = host, save
        self.jpeg, self.sig, self.err = None, queue.Queue(), collections.deque(maxlen=4)
        self.ev = queue.Queue()
        self.last_sig = time.monotonic()
        self.start()

    def ssh(self, cmd):
        return subprocess.Popen(['ssh', '-o', f'ControlPath={CTRL}', '-o', 'BatchMode=yes',
                                 f'ubuntu@{self.host}', cmd],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.PIPE)

    def start(self):
        self._start(self.video_cmd(), 'exec ~/meeting_ai/venv/bin/python -u ~/meeting_ai/데모/board_live.py')

    def video_cmd(self):
        # 카메라는 작은 코어(0~3)에 둔다. 받아쓰기가 큰 코어(4~7)를 쓴다 (팀원 live_stt.py와 같은 배치)
        # 11-30: 실시간에는 맥으로 보내는 같은 화면을 보드 안 UDP로도 보낸다 → board_live의 카메라 입 움직임(cam_live.py)
        #        (onfail=ignore: 받는 쪽이 없어도 맥 화면은 그대로)
        out_live = (f'-map 0:v -vf fps=8,scale={VW}:{VH} -c:v mjpeg -q:v 6 '
                    f'-f tee "[f=mjpeg]pipe:1|[f=mjpeg:onfail=ignore]udp://127.0.0.1:{CAM_PORT}?pkt_size=1316"')
        v = (f'exec taskset -c 0-3 ffmpeg -hide_banner -loglevel error -nostdin -f v4l2 -input_format mjpeg '
             f'-video_size 1280x720 -framerate 10 -i {CAM} {out_live}')
        br = getattr(self, 'board_replay', None)
        out_v = f'-map 0:v -vf fps=8,scale={VW}:{VH} -c:v mjpeg -q:v 6 -f mjpeg -'
        if self.save and getattr(self, 'save_video', False) and not br:
            # 11-26: 카메라를 한 번만 열어 원본(1080p 15fps, 다시 압축 안 함, 프레임마다 벽시계 시각 -copyts)은 세션 폴더에,
            # 줄인 화면은 맥으로 (record_session.sh와 같은 방식). 이미 있으면 video_<시각>.mkv
            d = f'~/meeting_ai/데모/세션/{self.save}'
            v = (f'mkdir -p {d} && V={d}/video.mkv && {{ [ -e $V ] && V={d}/video_$(date +%s).mkv; true; }} && '
                 f'exec taskset -c 0-3 ffmpeg -hide_banner -loglevel error -nostdin -f v4l2 -input_format mjpeg '
                 f'-video_size 1920x1080 -framerate 15 -timestamps mono2abs -thread_queue_size 512 -i {CAM} '
                 f'-map 0:v -c:v copy -copyts -f matroska $V {out_live}')
        elif br:
            # 녹음 재생: 그 폴더에 영상(video.mkv, 벽시계 시각)이 있으면 소리 시작(+건너뛴 초)에 맞춰 영상도 재생, 없으면 지금 카메라
            skip = getattr(self, 'board_replay_skip', 0) or 0
            v = (f'cd {br} && if [ -e video.mkv ]; then '
                 f'VS=$(ffprobe -v error -show_entries format=start_time -of csv=p=0 video.mkv 2>/dev/null); '
                 f'T0=$(head -1 signals.jsonl | python3 -c "import sys,json; print(json.load(sys.stdin)[\'t_ms\'] / 1000)"); '
                 f'OFF=$(python3 -c "print(max(0.0, $T0 + {skip} - $VS))"); '
                 f'exec taskset -c 0-3 ffmpeg -hide_banner -loglevel error -nostdin -re -ss $OFF -i video.mkv {out_v}; '
                 f'else {v}; fi')
        return v

    def _start(self, v, s):
        if self.save:
            s += f' --save {self.save}'
            if getattr(self, 'save_audio', False):
                s += ' --save-audio'
        if getattr(self, 'board_replay', None):
            s += f' --replay {self.board_replay}'
            if getattr(self, 'board_replay_skip', None):
                s += f' --replay-skip {self.board_replay_skip}'
        if getattr(self, 'ac_margin', None) is not None:
            s += f' --ac-margin {self.ac_margin}'
        if getattr(self, 'stt', None):
            s += f' --stt {self.stt}'
        if getattr(self, 'agenda', None):                       # 진행 판단 (11-26, E21)
            s += f' --agenda {shlex.quote(self.agenda)} --kind {shlex.quote(getattr(self, "kind", None) or "회의")}'
            if getattr(self, 'cand_s', None):
                s += f' --cand-s {self.cand_s}'
            if getattr(self, 'no_tts', False):
                s += ' --no-tts'
        self.vp, self.sp = self.ssh(v), self.ssh(s)
        self.last_sig = time.monotonic()
        for f in (self._video, self._signal):
            threading.Thread(target=f, daemon=True).start()
        for p in (self.vp, self.sp):
            threading.Thread(target=self._stderr, args=(p,), daemon=True).start()

    def _video(self):
        buf, p = b'', self.vp
        while True:
            chunk = p.stdout.read(65536)
            if not chunk:
                return
            buf += chunk
            while True:                                     # JPEG 한 장 = FFD8 … FFD9
                a = buf.find(b'\xff\xd8')
                b = buf.find(b'\xff\xd9', a + 2) if a >= 0 else -1
                if a < 0 or b < 0:
                    break
                self.jpeg, buf = buf[a:b + 2], buf[b + 2:]

    def _signal(self):
        for line in self.sp.stdout:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            self.last_sig = time.monotonic()
            if 'ev' in r:
                self.ev.put(r)
            else:
                self.sig.put((r['t_ms'] / 1000, r['db'], r['doa'], r.get('spk'), r.get('floor')))

    def send(self, cmd):
        try:
            self.sp.stdin.write((cmd + '\n').encode()); self.sp.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            pass

    def events(self):
        out = []
        while True:
            try:
                out.append(self.ev.get_nowait())
            except queue.Empty:
                return out

    def finish(self, on_event, timeout=120):
        """보드에 끝을 알리고, 남은 받아쓰기가 끝날 때까지(done) 기다린다."""
        self.send('end')
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end and self.sp.poll() is None:
            for e in self.events():
                if e.get('ev') == 'done':
                    return True
                on_event(e)
            time.sleep(0.1)
        for e in self.events():
            if e.get('ev') == 'done':
                return True
            on_event(e)
        return False

    def _stderr(self, p):
        for line in p.stderr:
            line = line.decode(errors='replace').strip()
            if line and 'OpenCL' not in line:
                self.err.append(line[:160])

    def frame(self):
        j = self.jpeg
        return None if j is None else cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)

    def signals(self):
        out = []
        while True:
            try:
                out.append(self.sig.get_nowait())
            except queue.Empty:
                return out

    def problem(self):
        if self.sp.poll() is not None:
            last = next((e for e in reversed(self.err) if 'Error' in e or 'error' in e), None)   # 보드 프로그램이 오류로 멈춘 것인지 (11-26)
            if last:
                return f'보드 프로그램이 멈췄다: {last[:70]}'
            return '보드 연결이 끊겼다 — r로 다시 연결 (안 되면 보드 연결을 다시 열기)'
        if time.monotonic() - self.last_sig > 2:
            return '신호가 2초 넘게 안 온다'
        if self.vp.poll() is not None:                  # 11-26: 영상만 꺼진 것은 따로 (카메라가 안 꽂혀 있으면 바로 꺼진다)
            return '카메라 영상이 없다 (보드에 카메라가 꽂혀 있는지 확인) — 소리·받아쓰기·진행 보조는 계속 돈다'
        return None

    def stop(self):
        if self.save and getattr(self, 'save_video', False) and not getattr(self, 'board_replay', None) and self.vp.poll() is None:
            subprocess.run(['ssh', '-o', f'ControlPath={CTRL}', '-o', 'BatchMode=yes', f'ubuntu@{self.host}',
                            f"pkill -INT -f 'ffmpeg.*데모/세션/{self.save}/video'"], capture_output=True)   # 영상 파일을 닫게
            try:
                self.vp.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        for p in (self.vp, self.sp):
            if p.poll() is None:
                p.terminate()
        for p in (self.vp, self.sp):
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


class LocalSource(LiveSource):
    """보드에서 직접 띄울 때. 같은 명령을 SSH 없이 보드 안에서 실행한다 (네트워크가 끊겨도 돈다)."""

    def ssh(self, cmd):
        return subprocess.Popen(['bash', '-c', cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                stdin=subprocess.PIPE)

    def problem(self):
        if self.vp.poll() is not None or self.sp.poll() is not None:
            return '카메라나 마이크가 멈췄다 — r로 다시 시작'
        return LiveSource.problem(self)


class ReplaySource:
    """녹화해 둔 회의를 실시간처럼 다시 튼다 (대비책, 그리고 보드 없이 시험)."""

    def __init__(self, d):
        self.sigs = [json.loads(l) for l in open(os.path.join(d, 'signals.jsonl'))]
        self.t0 = self.sigs[0]['t_ms'] / 1000
        self.i, self.err = 0, collections.deque()
        vf = os.path.join(d, 'video.mjpeg')
        self.frames, self.fps, self.vstart = [], 8.0, self.t0
        if os.path.exists(vf):
            b = open(vf, 'rb').read()
            meta = json.load(open(os.path.join(d, 'video.json')))
            self.fps, self.vstart = meta['fps'], meta['first_s']
            p = 0
            while True:
                a = b.find(b'\xff\xd8', p)
                e = b.find(b'\xff\xd9', a + 2) if a >= 0 else -1
                if a < 0 or e < 0:
                    break
                self.frames.append(b[a:e + 2])
                p = e + 2
        self.wall0, self.paused, self.tp = time.monotonic(), False, self.t0

    def now(self):
        if not self.paused:
            self.tp = self.t0 + (time.monotonic() - self.wall0)
        return self.tp

    def toggle(self):
        self.paused = not self.paused
        if not self.paused:
            self.wall0 = time.monotonic() - (self.tp - self.t0)

    def signals(self, upto=None):
        upto = self.now() if upto is None else upto
        out = []
        while self.i < len(self.sigs) and self.sigs[self.i]['t_ms'] / 1000 <= upto:
            r = self.sigs[self.i]
            out.append((r['t_ms'] / 1000, r['db'], r['doa'], None, None))
            self.i += 1
        return out

    def events(self):
        return []

    def frame(self, t=None):
        t = self.now() if t is None else t
        k = int((t - self.vstart) * self.fps)
        if not self.frames or k < 0:
            return None
        return cv2.imdecode(np.frombuffer(self.frames[min(k, len(self.frames) - 1)], np.uint8),
                            cv2.IMREAD_COLOR)

    def done(self):
        return self.i >= len(self.sigs)

    def problem(self):
        return None

    def stop(self):
        pass


class App:
    def __init__(self, names, src, mode, save=None):
        self.src, self.mode, self.save = src, mode, save
        self.remote = mode == 'live'                        # 실시간: 판단은 보드가 한다
        self.captions = collections.deque(maxlen=2)         # (화자, 글, 받은 시각) 방금 받아쓴 발언
        self.utts = []
        self.reg = None                                     # 등록 중: [자리, 끝 시각, 방향 목록] (재생 모드)
        self.reg_ui = None                                  # 등록 중: (자리, 끝 시각) (실시간 — 판단은 보드)
        self.click_target, self.msg, self.msg_until = None, '', 0
        if FONT is None:
            sys.exit('한글 글꼴이 없습니다: ' + ', '.join(FONTS))
        self.font = {s: ImageFont.truetype(FONT, s) for s in (16, 20, 26, 40)}
        self.full = False
        self.fac = {'agendas': [], 'cur': None, 'run_s': 0.0, 'say': '', 'say_until': 0.0, 'ready': False}   # 진행 판단 (11-26)
        self.fac_pending = None                                # 12-01: 화면에 띄울 때를 기다리는 진행 보조 문장 (fac_play·fac_when)
        self.names, self.dz = [], Diarizer(1)               # 참석자 수를 고르기 전에도 소리 바닥은 잰다
        if names:
            self.set_names(names)

    def set_names(self, names):
        old = self.dz
        self.names = list(names)
        self.dz = Diarizer(len(names), old.margin)
        self.dz.hist, self.dz.floor, self.dz.recent = old.hist, old.floor, old.recent
        self.pos = [None] * len(names)                      # 화면 위 얼굴 위치 (클릭 또는 추정)
        self.seat_cam = [None] * len(names)                 # 11-30: 얼굴 카메라 각도 (클릭) → 보드 camseat
        self.pos_guess = [False] * len(names)
        self.reg, self.reg_ui, self.click_target = None, None, None
        if self.remote:
            self.src.send('names ' + ','.join(self.names))

    def resync(self):
        """다시 연결하면 보드 프로그램이 새로 뜨므로 참석자와 등록 자리를 다시 보낸다."""
        if self.names:
            self.src.send('names ' + ','.join(self.names))
            for i, d in enumerate(self.dz.seat_doa):
                if d is not None:
                    self.src.send(f'seat {i} {d}')
            for i, d in enumerate(getattr(self, 'seat_cam', [])):
                if d is not None:
                    self.src.send(f'camseat {i} {d:.1f}')
            self.src.send(f'margin {self.dz.margin}')

    def say(self, m, sec=3):
        self.msg, self.msg_until = m, time.monotonic() + sec
        print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)

    def register(self, i, t_now):
        self.click_target = i
        if self.remote:                                     # 보드가 등록한다 (누르기 2초 전부터 + 3초)
            self.src.send(f'reg {i}')
            self.reg_ui = (i, time.monotonic() + 3.3)
            self.say(f'{self.names[i]} 님, 지금 3초 동안 말씀해 주세요', 3.5)
            return
        # 키를 누르기 2초 전부터 들은 말도 쓴다 — 말하는 도중에 눌러도 된다
        self.reg = [i, t_now + 3.0, [d for t, d in self.dz.recent if t >= t_now - 2.0]]
        self.say(f'{self.names[i]} 님, 지금 3초 동안 말씀해 주세요', 3.5)

    def preset(self, i, doa, cam=None):
        self.dz.seat_doa[i] = doa
        if self.remote:
            self.src.send(f'seat {i} {doa}')
        self.pos[i] = deg_to_xy(cam if cam is not None else doa + CAM_OFFSET)
        self.pos_guess[i] = cam is None
        if cam is not None:
            self.seat_cam[i] = float(cam) % 360
            if self.remote:
                self.src.send(f'camseat {i} {self.seat_cam[i]:.1f}')

    def on_click(self, ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and y < VH and self.click_target is not None:
            self.pos[self.click_target], self.pos_guess[self.click_target] = (x, y), False
            deg = (x / VW * 180 + (180 if y >= (STRIP[1] + STRIP[2]) / 2 else 0)) % 360     # deg_to_xy의 거꾸로
            self.seat_cam[self.click_target] = deg
            if self.remote:
                self.src.send(f'camseat {self.click_target} {deg:.1f}')               # 11-30: 보드가 입 움직임으로 가까운 자리를 가른다
            self.say(f'{self.names[self.click_target]} 위치 저장 (카메라 {deg:.0f}°)', 1.5)

    def on_event(self, e):
        k = e.get('ev')
        if k == 'reg' and e['i'] < len(self.names):
            i, deg = e['i'], e['deg']
            self.dz.seat_doa[i], self.reg_ui = deg, None
            if self.pos[i] is None:
                self.pos[i], self.pos_guess[i] = deg_to_xy(deg + CAM_OFFSET), True
            self.say(f'{self.names[i]} 등록: 칩 방향 {deg:.0f}° ({e["n"]}/{e["of"]}칸) — 이제 화면에서 얼굴을 클릭하세요', 4)
        elif k == 'reg_fail' and e['i'] < len(self.names):
            self.reg_ui = None
            self.say(f'{self.names[e["i"]]}: 말소리를 거의 못 들었어요 ({e["of"]}칸). 다시 눌러 주세요', 3)
        elif k == 'utt':
            s = e['spk']
            name = self.names[s] if 0 <= s < len(self.names) else '?'
            self.captions.append((s, e['text'], time.monotonic(), e['end_ms'] / 1000))
            self.utts.append(e)
            print(f'  {name}: {e["text"]}   (받아쓰기 {e["asr_s"]}초, 대기 {e["wait"]})', flush=True)
        elif k == 'stt_err':
            self.say('받아쓰기 오류: ' + e['msg'], 4)
        elif k == 'cam_ready':
            self.say(f'카메라 입 움직임 준비 끝 ({e.get("det")}, {e.get("load_s")}초)', 3)
        elif k == 'fac_err':
            self.say('진행 보조 오류: ' + e['msg'], 8)
            print(f'[진행 보조] 오류: {e["msg"]}', flush=True)
        elif k == 'fac_tts_ready':
            self.say(f'진행 보조 목소리 준비 끝 ({e["n"]}문장, {e["sec"]:.0f}초)', 3)
        elif k == 'fac_tts':
            print(f'[진행 보조] 소리 냄 {e["dur_s"]}초 (미리 합성 {e["cached"]}, 말 끊김 기다림 {e["waited_s"]}초)', flush=True)
        elif k == 'fac_echo':
            print(f'[진행 보조] 스피커 소리로 보고 뺌: {e["text"]}', flush=True)
        elif k == 'fac_ready':
            self.fac.update(agendas=e['agendas'], cur=1, ready=True)
            self.say(f'진행 보조 준비 끝 (분류기 {e["cls_load_s"]}초 · Qwen {e["server_s"]}초 · 안건 읽기 {e["warm_ms"] / 1000:.0f}초)', 4)
            print(f'[진행 보조] 준비 끝: {e}', flush=True)
        elif k == 'fac_cls':
            self.fac.update(cur=e['cur'], run_s=e['run_s'])
        elif k == 'fac_switch':
            self.fac.update(cur=e['agenda'], run_s=0.0)
            self.say(f'안건 {e["agenda"]}로 넘어갔어요: {e["title"]}', 5)
            by = {'cue': '전환 말', 'cls': '분류기', 'qwen': 'Qwen', 'key': '다음 안건 키'}.get(e.get('by'), e.get('by'))
            print(f'[진행 보조] 안건 {e["agenda"]} {e["title"]} ({by}{" 「" + e["text"] + "」" if e.get("text") else ""})', flush=True)
        elif k == 'fac_call':
            print(f'[진행 보조] Qwen {e["raw"]}  이탈 확신 {e["p_offtopic"]:.2f}  {e["qwen_ms"] / 1000:.1f}초 → {e["decision"]}', flush=True)
        elif k == 'fac_say':
            # 12-01: 화면 글을 목소리와 같이 띄운다 — 먼저 뜨면 사람들이 글을 보고 반응해 말이 안 끊겼다(live_1126b).
            # 진행 보조가 재생을 시작할 때(fac_play) 또는 목소리를 끈 때 말했을 시점(fac_when)에 띄우고, 둘 다 안 오면 SAY_WAIT초 뒤 그냥 띄운다.
            summ = e.get('kind') == 'summary'
            self.fac_pending = {'text': e['text'], 'kind': e.get('kind'), 'secs': 15 if summ else 10,
                                'voice': set(e.get('voice') or [e['text']]), 'deadline': time.monotonic() + SAY_WAIT}
            print(f'[진행 보조] 「{e["text"]}」', flush=True)
        elif k in ('fac_play', 'fac_when'):
            p = getattr(self, 'fac_pending', None)
            if p and e.get('text') in p['voice']:
                self.show_say(p, max(p['secs'], e.get('dur_s', 0) + 3))

    def show_say(self, p, secs):
        self.fac.update(say=p['text'], say_until=time.monotonic() + secs, say_kind=p['kind'])
        self.fac_pending = None

    def feed(self, sigs):
        for e in self.src.events():
            self.on_event(e)
        p = self.fac_pending
        if p and time.monotonic() > p['deadline']:             # 재생 알림이 안 오면(목소리 끔·예전 보드 등) 늦게라도 띄운다
            self.show_say(p, p['secs'])
        for t, db, doa, spk, floor in sigs:
            if self.remote:
                self.dz.push_remote(t, db, doa, spk, floor)
                continue
            self.dz.push(t, db, doa)
            if self.reg and doa is not None and db >= self.dz.floor + self.dz.margin:
                self.reg[2].append(doa)
            if self.reg and t >= self.reg[1]:
                i, _, ds = self.reg
                self.reg = None
                deg, n = dominant(ds)
                if n < 8:
                    self.say(f'{self.names[i]}: 말소리를 거의 못 들었어요 ({len(ds)}칸). 다시 눌러 주세요', 3)
                else:
                    self.dz.seat_doa[i] = deg
                    if self.pos[i] is None:
                        self.pos[i], self.pos_guess[i] = deg_to_xy(deg + CAM_OFFSET), True
                    self.say(f'{self.names[i]} 등록: 칩 방향 {deg:.0f}° ({n}/{len(ds)}칸) — 이제 화면에서 얼굴을 클릭하세요', 4)

    def render(self, frame, t_now):
        cv = np.full((VH + PH, VW, 3), 28, np.uint8)
        if frame is not None:
            cv[:VH] = cv2.resize(frame, (VW, VH)) if frame.shape[:2] != (VH, VW) else frame
        else:
            cv2.putText(cv, 'no video', (VW // 2 - 60, VH // 2), cv2.FONT_HERSHEY_SIMPLEX, 1, (90, 90, 90), 2)
        texts = []
        if not self.names:                                   # 참석자 수 고르기
            cv2.rectangle(cv, (VW // 2 - 300, VH // 2 - 80), (VW // 2 + 300, VH // 2 + 70), (0, 0, 0), -1)
            texts += [((VW // 2 - 200, VH // 2 - 66), '참석자는 몇 명인가요?', 40, (255, 255, 255)),
                      ((VW // 2 - 230, VH // 2 + 6), '창을 클릭한 뒤 숫자 키  2 · 3 · 4 · 5 · 6', 26, (0, 220, 255))]
            im = Image.fromarray(cv2.cvtColor(cv, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(im)
            for (x, y), s, size, bgr in texts:
                dr.text((x, y), s, font=self.font[size], fill=(bgr[2], bgr[1], bgr[0]), stroke_width=2, stroke_fill=(0, 0, 0))
            return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        cur = self.dz.cur
        for i, p in enumerate(self.pos):                     # 자리 상자
            if p is None:
                continue
            x, y = p
            on = cur == i
            color, thick = (COLORS[i] if on else (150, 150, 150)), (6 if on else 1)
            cv2.rectangle(cv, (x - 60, y - 80), (x + 60, y + 80), color, thick)
            # 파노라마 띠 끝에 걸치면 이어지는 반대쪽 띠 끝에도 그린다 (0°·180° 이음매, 문서/14 §3)
            other_y = y + (STRIP[2] - STRIP[0]) if y < STRIP[1] else y - (STRIP[2] - STRIP[0])
            if x - 60 < 0:
                cv2.rectangle(cv, (x + VW - 60, other_y - 80), (x + VW + 60, other_y + 80), color, thick)
            if x + 60 > VW:
                cv2.rectangle(cv, (x - VW - 60, other_y - 80), (x - VW + 60, other_y + 80), color, thick)
            label = self.names[i] + (' (추정)' if self.pos_guess[i] else '')
            texts.append(((min(max(4, x - 58), VW - 150), y - 108), label,
                          26 if on else 20, COLORS[i] if on else (200, 200, 200)))
        # 아래 패널: 최근 60초 타임라인 + 발언 비율
        y0, x0, x1 = VH + 14, 110, VW - 150
        texts.append(((12, y0 - 4), '최근 60초', 16, (170, 170, 170)))
        tot = sum(self.dz.total) or 1
        bins = collections.defaultdict(collections.Counter)
        for t, s in self.dz.timeline:
            if s is not None and s >= 0:
                bins[int((t - (t_now - 60)) / 0.25)][s] += 1
        for i, name in enumerate(self.names):
            ry = y0 + 20 + i * 40
            cv2.rectangle(cv, (x0, ry), (x1, ry + 26), (55, 55, 55), -1)
            for b, c in bins.items():
                if c.most_common(1)[0][0] == i and 0 <= b < 240:
                    bx = x0 + int(b * (x1 - x0) / 240)
                    cv2.rectangle(cv, (bx, ry), (bx + max(2, (x1 - x0) // 240), ry + 26), COLORS[i], -1)
            sd = self.dz.seat_doa[i]
            texts.append(((12, ry + 2), name, 20, COLORS[i] if cur == i else (220, 220, 220)))
            texts.append(((12, ry + 24), f'{sd:.0f}°' if sd is not None else '미등록', 16,
                          (150, 150, 150) if sd is not None else (80, 80, 255)))
            texts.append(((x1 + 12, ry + 2), f'{self.dz.total[i] / tot * 100:4.0f}%  {self.dz.total[i]:4.0f}초',
                          20, (220, 220, 220)))
        if all(d is None for d in self.dz.seat_doa):
            texts.append(((VW - 420, 10), '자리 등록 전 — 창을 클릭한 뒤 1·2… 키', 20, (0, 200, 255)))
        elif cur == -1:
            texts.append(((VW - 260, 10), '말소리 — 등록 안 된 방향', 20, (0, 200, 255)))
        F = self.fac
        if F['ready'] and F['cur']:                          # 진행 보조: 현재 안건과 무관이 쌓인 정도
            title = F['agendas'][F['cur'] - 1] if F['cur'] <= len(F['agendas']) else '?'
            head = f'안건 {F["cur"]}/{len(F["agendas"])}  {title}'
            cv2.rectangle(cv, (0, 0), (min(VW, 24 + 21 * len(head)), 36), (0, 0, 0), -1)
            texts.append(((10, 6), head, 20, (255, 255, 255)))
            if F['run_s'] > 0:
                lim = getattr(self.src, 'cand_s', None) or 30.0
                w = int(min(1.0, F['run_s'] / lim) * 200)
                cv2.rectangle(cv, (10, 40), (210, 50), (60, 60, 60), -1)
                cv2.rectangle(cv, (10, 40), (10 + w, 50), (0, 140, 255) if F['run_s'] < lim else (0, 0, 230), -1)
                texts.append(((218, 34), f'안건 밖 {F["run_s"]:.0f}초', 16, (0, 170, 255)))
        if F['say'] and time.monotonic() < F['say_until']:   # 개입 문장 — 영상 위에 크게
            lines = F['say'].split('\n')                       # 11-30: 중간 정리는 여러 줄
            summ = F.get('say_kind') == 'summary'
            fs = 22 if summ else 26
            y1 = 104 + (fs + 10) * len(lines)
            cv2.rectangle(cv, (30, 70), (VW - 30, y1), (90, 20, 90) if not summ else (100, 60, 10), -1)
            cv2.rectangle(cv, (30, 70), (VW - 30, y1), (230, 120, 230) if not summ else (240, 190, 90), 2)
            texts.append(((46, 76), '진행 보조 · 중간 정리' if summ else '진행 보조', 16, (230, 180, 230)))
            for j, ln in enumerate(lines):
                texts.append(((46, 96 + (fs + 10) * j), ln, fs, (255, 255, 255)))
        caps = [(s, txt, end) for s, txt, at, end in self.captions if time.monotonic() - at < 20]
        if caps:                                             # 방금 받아쓴 발언 (자막)
            cv2.rectangle(cv, (0, VH - 110), (VW, VH - 48), (0, 0, 0), -1)
            for j, (sp, txt, end) in enumerate(caps):
                name = self.names[sp] if 0 <= sp < len(self.names) else '?'
                ago = t_now - end                            # 받아쓰기가 밀리면 몇 초 전 말인지 보여 준다
                line = f'{name}{f" ({ago:.0f}초 전)" if ago > 6 else ""}  {txt}'
                line = line if len(line) <= 44 else line[:43] + '…'
                texts.append(((14, VH - 106 + j * 30), line, 20, COLORS[sp] if 0 <= sp < len(COLORS) else (220, 220, 220)))
        doa = '-' if self.dz.last_doa is None else f'{self.dz.last_doa:.0f}°'
        where = '보드' if self.remote else '맥(재생)'
        status = (f'{"실시간" if self.mode == "live" else "재생"}  ·  말소리 기준 바닥 {self.dz.floor:.0f}dB + {self.dz.margin:.0f}dB'
                  f'  ·  지금 소리 {self.dz.last_db:.0f}dB  ·  칩 방향 {doa}  ·  판단·받아쓰기: {where}')
        texts.append(((12, VH + PH - 26), status, 16, (150, 150, 150)))
        if self.save:
            cv2.circle(cv, (VW - 22, 22), 9, (0, 0, 230), -1)
            texts.append(((VW - 150, 10), '회의록 기록 중', 20, (60, 60, 255)))
        prob = self.src.problem()
        banner = prob or (self.msg if time.monotonic() < self.msg_until else '')
        if self.reg:
            banner = (f'{self.names[self.reg[0]]} 님 말씀하세요… {max(0, self.reg[1] - t_now):.1f}초'
                      f'  ·  들은 말소리 {len(self.reg[2])}칸')
        elif self.reg_ui:
            banner = f'{self.names[self.reg_ui[0]]} 님 말씀하세요… {max(0, self.reg_ui[1] - time.monotonic()):.1f}초'
        if banner:
            cv2.rectangle(cv, (0, VH - 44), (VW, VH), (0, 0, 0), -1)
            texts.append(((14, VH - 38), banner, 26, (0, 230, 255) if not prob else (80, 80, 255)))
        im = Image.fromarray(cv2.cvtColor(cv, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(im)
        for (x, y), s, size, bgr in texts:
            dr.text((x, y), s, font=self.font[size], fill=(bgr[2], bgr[1], bgr[0]),
                    stroke_width=2, stroke_fill=(0, 0, 0))   # 밝은 벽 위에서도 읽히게
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)

    def run(self):
        print('창이 떴습니다. 키는 창을 한 번 클릭해서 선택한 뒤 누르세요 (처음 2~6 참석자 수, 1~6 등록, 0 초기화, n 다음 안건(중간 정리), t 스피커 시험, q 끝).', flush=True)
        last_prob = None
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, VW, VH + PH)
        cv2.setMouseCallback(WIN, self.on_click)
        last_t = None
        while True:
            self.feed(self.src.signals())
            t_now = self.dz.timeline[-1][0] if self.dz.timeline else (last_t or 0)
            last_t = t_now
            cv2.imshow(WIN, self.render(self.src.frame(), t_now))
            prob = self.src.problem()
            if prob != last_prob:
                print(f'[{time.strftime("%H:%M:%S")}] ' + (prob or '연결 정상'), flush=True)
                last_prob = prob
            k = cv2.waitKey(30) & 0xFF
            if k in (ord('q'), 27):
                break
            if not self.names:
                if ord('2') <= k <= ord('6'):
                    n = k - ord('0')
                    self.set_names([f'참석자 {i + 1}' for i in range(n)])
                    self.say(f'참석자 {n}명 — 그 사람이 말하는 도중에 1~{n} 키로 자리 등록', 4)
                continue
            if ord('1') <= k <= ord('6') and k - ord('1') < len(self.names):
                self.register(k - ord('1'), t_now)
            elif k == ord('0'):
                self.dz.reset_stats(); self.utts, self.captions = [], collections.deque(maxlen=2)
                if self.remote:
                    self.src.send('reset')                  # 회의록도 이 뒤부터 쓴다
                self.say('통계 초기화 — 회의록은 지금부터', 2)
            elif k in (ord('+'), ord('='), ord('-')):
                self.dz.margin = self.dz.margin + 1 if k != ord('-') else max(3, self.dz.margin - 1)
                if self.remote:
                    self.src.send(f'margin {self.dz.margin}')
            elif k == ord('f'):
                self.full = not self.full
                cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if self.full else cv2.WINDOW_NORMAL)
            elif k == ord('n') and self.mode == 'live':            # 11-30 E27: 다음 안건 → 진행 보조가 지금 안건을 정리하고 넘긴다
                self.src.send('next_agenda'); self.say('다음 안건 — 중간 정리', 1.5)
            elif k == ord('t') and self.mode == 'live':            # 진행 보조 스피커 시험 (11-26)
                self.src.send('say_test'); self.say('스피커 시험', 1.5)
            elif k == ord('r') and self.mode == 'live':
                self.src.stop(); self.src.start(); self.resync(); self.say('다시 연결', 1.5)
            elif k == ord(' ') and self.mode == 'replay':
                self.src.toggle()
            if self.mode == 'replay' and self.src.done():
                self.say('재생 끝', 5)
        cv2.destroyAllWindows()

    def snap(self, times, out):
        os.makedirs(out, exist_ok=True)
        if self.mode == 'replay':                            # 창 없이 시간을 건너뛰며 그린다
            for s in sorted(times):
                t = self.src.t0 + s
                self.feed(self.src.signals(upto=t))
                cv2.imwrite(os.path.join(out, f'snap_{s:06.1f}.png'), self.render(self.src.frame(t), t))
        else:
            start = time.monotonic()
            for s in sorted(times):
                while time.monotonic() - start < s:
                    self.feed(self.src.signals()); time.sleep(0.02)
                t_now = self.dz.timeline[-1][0] if self.dz.timeline else 0
                cv2.imwrite(os.path.join(out, f'snap_{s:06.1f}.png'), self.render(self.src.frame(), t_now))

    def summary(self):
        tot = sum(self.dz.total) or 1
        if not self.names:
            return
        print('\n발언 시간')
        for n, s in zip(self.names, self.dz.total):
            print(f'  {n:6s} {s:6.1f}초  {s / tot * 100:4.0f}%')

    def save_session(self, sid, root='데이터/데모'):
        d = os.path.join(root, sid)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'diar.jsonl'), 'w') as f:
            for t, s in self.dz.log:
                f.write(json.dumps({'t_ms': int(round(t * 1000)), 'spk': s}) + '\n')
        json.dump({'names': self.names, 'seat_doa': self.dz.seat_doa,
                   'margin_db': self.dz.margin, 'total_s': self.dz.total},
                  open(os.path.join(d, 'seats.json'), 'w'), ensure_ascii=False, indent=1)
        return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', help='보드 IPv6 주소 (실시간)')
    ap.add_argument('--local', action='store_true', help='보드에서 직접 실행 (HDMI 모니터)')
    ap.add_argument('--replay', help='재생 폴더 (signals.jsonl, video.mjpeg)')
    ap.add_argument('--names', help='참석자 이름을 직접 줄 때 "가,나,다". 주지 않으면 창에서 참석자 수를 고른다')
    ap.add_argument('--n', type=int, help='참석자 수 (창에서 고르는 단계를 건너뛴다)')
    ap.add_argument('--seats', help='미리 정한 자리 "이름:칩방향[:카메라각도],…" (재생 시험용)')
    ap.add_argument('--save', help='세션ID — 보드에 발언 텍스트와 화자 기록을 남기고, 끝나면 바로 회의록을 만든다 (소리는 저장 안 함)')
    ap.add_argument('--board-replay', help='시험용: 보드 쪽 폴더의 녹화(signals.jsonl·audio.pcm)를 마이크 대신 흘린다')
    ap.add_argument('--ac-margin', type=float,
                    help='보드 받아쓰기 -ac 여유(초, --stt whisper일 때만). 주지 않으면 보드 기본값(1.0). 0이면 30초 전체 분석(기존 방식)')
    ap.add_argument('--stt', choices=['sensevoice', 'whisper'],
                    help='보드 받아쓰기 엔진. 주지 않으면 보드 기본값(sensevoice, 11-19~). whisper는 이전 방식')
    ap.add_argument('--save-audio', action='store_true', help='--save와 함께: 보드에 마이크 소리 원본·방향도 남긴다 (11-26)')
    ap.add_argument('--save-video', action='store_true', help='--save와 함께: 보드에 카메라 원본(1080p 15fps, video.mkv)도 남긴다 (11-26)')
    ap.add_argument('--board-replay-skip', type=float, help='--board-replay를 이 초만큼 건너뛰고 시작 (예: 회의 시작 전 잡담)')
    ap.add_argument('--agenda', help='진행 보조를 켠다: "안건1|안건2|…" (실시간, 11-26)')
    ap.add_argument('--kind', default='회의', help='모임 종류: 사내·가정·학생·교직원 …')
    ap.add_argument('--cand-s', type=float, help='진행 보조: 안건 밖이 이만큼 이어지면 Qwen (기본 30초, 시연용 20)')
    ap.add_argument('--no-tts', action='store_true', help='진행 보조 목소리를 끈다 — 판단·기록은 그대로 (11-30, 평가 녹화용)')
    ap.add_argument('--snap', help='창 없이 이 시각(초)들의 화면을 그림으로 저장. 예: 6,12,30')
    ap.add_argument('--snap-out', default='snaps')
    a = ap.parse_args()
    if sum(map(bool, (a.host, a.replay, a.local))) != 1:
        sys.exit('--host(맥 실시간), --local(보드 실시간), --replay(재생) 중 하나만 주세요')

    if a.seats:
        names = [s.split(':')[0] for s in a.seats.split(',')]
    elif a.names:
        names = a.names.split(',')
    elif a.n:
        names = [f'참석자 {i + 1}' for i in range(a.n)]
    else:
        names = None                                        # 창에서 고른다
    if a.host:
        if subprocess.run(['ssh', '-O', 'check', '-o', f'ControlPath={CTRL}', f'ubuntu@{a.host}'],
                          capture_output=True).returncode != 0:
            sys.exit('보드 연결이 열려 있지 않습니다. 먼저 실행하세요:\n'
                     f'  ssh -fN -o ControlMaster=yes -o ControlPath={CTRL} -o ControlPersist=4h ubuntu@{a.host}')
        subprocess.run(['ping6', '-c', '1', '-i', '0.2', a.host], capture_output=True)   # 처음 닿을 때 이웃 찾기 (문서/14)
        # 보드에는 시계 배터리가 없어 부팅 직후엔 10월 12일로 시작하고, 인터넷에 붙은 뒤에야 맞춰진다.
        # 맞춰지기 전에 시작하면 도중에 시각이 몇 주씩 건너뛰어 화자 기록과 회의록 시각이 깨진다
        sync = subprocess.run(['ssh', '-o', f'ControlPath={CTRL}', f'ubuntu@{a.host}',
                               'timedatectl show -p NTPSynchronized --value; date -u +%s'],
                              capture_output=True, text=True).stdout.split()
        if sync and sync[0] != 'yes':
            sys.exit('보드 시계가 아직 맞춰지지 않았습니다 (부팅 직후). 1~2분 뒤 다시 실행하세요.')
        if len(sync) > 1 and abs(int(sync[1]) - time.time()) > 5:
            print(f'[주의] 보드 시계가 맥과 {int(sync[1]) - time.time():+.0f}초 다릅니다', flush=True)
        br = a.board_replay
        if br and br.startswith(os.path.expanduser('~') + '/'):    # 맥 터미널이 ~를 맥 경로로 펼친 것 → 보드의 ~로 되돌린다 (11-26)
            br = '~/' + br[len(os.path.expanduser('~')) + 1:]
        LiveSource.board_replay = br
        LiveSource.ac_margin = a.ac_margin
        LiveSource.stt = a.stt
        LiveSource.agenda, LiveSource.kind = a.agenda, a.kind
        LiveSource.save_audio = a.save_audio
        LiveSource.save_video = a.save_video
        LiveSource.board_replay_skip = a.board_replay_skip
        LiveSource.cand_s = a.cand_s
        LiveSource.no_tts = a.no_tts
        src, mode = LiveSource(a.host, a.save), 'live'
    elif a.local:
        src, mode = LocalSource(None, a.save), 'live'
    else:
        src, mode = ReplaySource(a.replay), 'replay'
    app = App(names, src, mode, a.save)
    if a.seats:
        for i, spec in enumerate(a.seats.split(',')):
            p = spec.split(':')
            app.preset(i, float(p[1]), float(p[2]) if len(p) > 2 else None)
    try:
        if a.snap:
            app.snap([float(x) for x in a.snap.split(',')], a.snap_out)
        else:
            app.run()
    finally:
        if mode == 'live':
            print('\n보드가 남은 발언을 마저 받아쓰는 중…', flush=True)
            ok = src.finish(app.on_event)
            print('받아쓰기 끝' if ok else '[주의] 보드가 2분 안에 끝내지 못했습니다', flush=True)
        src.stop()
        app.summary()
        if a.save and a.host:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import minutes
            try:
                out, n = minutes.build(minutes.fetch(a.save, a.host))
                print(f'\n회의록: {out}  (발언 {n}개)')
            except Exception as e:
                print(f'\n[주의] 회의록을 만들지 못했습니다 ({e}). 나중에: python3 tools/replay/minutes.py {a.save} --host {a.host}')
        elif a.save and mode == 'replay':
            print(f'\n화자 기록 저장: {app.save_session(a.save)}')
        for e in list(getattr(src, 'err', [])):
            print('[보드]', e)


if __name__ == '__main__':
    main()
