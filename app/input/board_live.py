#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""데모 보드 프로그램: 마이크 → 화자 판단 → 받아쓰기. 모든 판단을 보드에서 한다 (문서/05 ①-4, D-090).

  ~/eunmin_작업/venv/bin/python -u ~/eunmin_작업/데모/board_live.py [--save 세션ID]
  시험: --replay 폴더   (마이크 대신 그 폴더의 signals.jsonl + audio.pcm/json을 실시간 속도로 흘린다)

맥의 viewer.py가 SSH로 띄우고, 표준입력으로 명령을 보내고, 표준출력의 JSON 줄을 받는다.
  명령   n 3 | names 가,나,다 | reg 0 | seat 0 57.0 | camseat 0 49.0 | reset | margin 12 | end
         (11-30) camseat i 각도 = 그 자리 얼굴의 카메라 각도(viewer에서 얼굴 클릭). 카메라 입 움직임으로 가까운 자리를 가른다
  명령   (11-26) agenda 모임|안건1|안건2|…  → 진행 판단(facilitator.py)을 켠다. 실행할 때 --agenda로 줘도 된다
         (11-26) say_test  → 현재 안건의 틀 문장 하나를 화면·스피커로 (스피커 시험)
         (11-30) next_agenda → 다음 안건으로 넘긴다 (화면 [다음 안건으로] · viewer n 키). 12-08부터 중간 정리 없이 넘기기만
         (12-08) add_agenda 제목 (키워드) — 설명 → 회의 중에 안건 하나를 맨 뒤에 더한다 (서비스 화면 '+ 안건 추가')
  출력   {"t_ms","db","doa","spk","floor"}                       20ms마다 (spk: 화자 번호, null=말 없음, -1=미등록 방향)
         {"ev":"reg","i","deg","n","of"} / {"ev":"reg_fail","i","of"}
         (12-08) {"ev":"seat_fix","i","from","deg","off"} 카메라 얼굴 위치로 자리 방향을 고침 / {"ev":"seat_warn","i":[…],"why"} 고치지 못하고 알리기만
         {"ev":"utt","spk","start_ms","end_ms","text","asr_s","wait"}  발언 하나를 받아쓴 뒤
         {"ev":"done"}                                            end(또는 맥 연결 끊김) 뒤 남은 받아쓰기까지 끝남
         {"ev":"fac_ready"|"fac_cls"|"fac_call"|"fac_say"|"fac_switch"|"fac_done", …}  진행 판단 (facilitator.py 참고)

마이크는 PipeWire(parec)로 연다 — 팀원의 실시간 받아쓰기(live_stt.py)와 같은 방식이라 함께 쓸 수 있다.
받아쓰기 (큰 코어 4~7, 한국어). 팀원 파일·모델은 실행·읽기만 하고 고치지 않는다.
  --stt sensevoice (기본, 11-19~): 팀 받아쓰기 평가 ~/stt_eval의 sherpa-onnx SenseVoice-small int8(2024-07-17)을 이 프로세스 안에서
      4스레드로. 팀원 측정: Zeroth 글자 오류 2.4%/방 2.6%, 문장당 약 0.5초 (whisper base 13.1%/19.2%, 약 5초).
      설정은 팀원 stt_session.py와 같다 (language=ko, use_itn=True). 데모 가상환경에 sherpa-onnx 1.13.8 + numpy 설치.
  --stt whisper: 이전 방식. 팀원과 같은 whisper.cpp. 짧은 조각도 30초로 채워 분석하므로 `-ac`로 조각 길이 + 1초만 분석한다
      (E11). 원래대로는 --ac-margin 0.
원본 소리는 저장하지 않는다. --save일 때만 발언 텍스트와 화자 기록을 ~/eunmin_작업/데모/세션/세션ID/에 남긴다.
--save-audio(11-26, 사용자 요청)를 함께 주면 이 프로그램이 들은 마이크 소리(audio.pcm/json, 16kHz 2채널)와 20ms마다의 소리 크기·칩 방향
(signals.jsonl)도 같은 폴더에 남긴다 — 그대로 --replay 폴더가 된다(나중에 같은 회의로 다시 돌려 보기). 보드에만 둔다.
"""
import argparse, array, collections, json, math, os, queue, re, signal, subprocess, sys, tempfile
import threading, time, wave
sys.path.insert(0, os.path.expanduser('~/eunmin_작업'))
# 저장소(app/)에서 돌릴 때: 옆 폴더(input · detection · intervention · records · server)의 모듈도 찾게 한다.
# 보드에는 이 폴더들이 없어 건너뛴다(보드는 deploy_service.sh가 올린 예전 폴더 배치 그대로).
_APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ('input', 'detection', 'intervention', 'records', 'server'):
    if os.path.isdir(os.path.join(_APP, _d)) and os.path.join(_APP, _d) not in sys.path:
        sys.path.append(os.path.join(_APP, _d))

HOME = os.path.expanduser('~')
WBIN = f'{HOME}/rubik-model-collision/models/whisper.cpp/build/bin/whisper-cli'
WMODELS = {'base': 'ggml-base-q5_1.bin', 'small': 'ggml-small-q5_1.bin'}
WDIR = f'{HOME}/rubik-model-collision/models/whisper_models'
STT_CH = 1                      # 팀원 live_stt.py 기본값과 같은 채널
MIN_STT = 1.0                   # 이보다 짧은 발언(맞장구)은 받아쓰지 않는다. 발언 시간·화자에는 그대로 잡힌다
# 받아쓰기 둘을 큰 코어에 나눠 동시에 돌린다. 하나로는 발언마다 약 3초(모델 올리기 + 30초 창 계산)라
# 짧은 발언이 이어지면 밀렸다 (11-12 보드 재생 시험: 대기열 14개, 자막 최대 40초 지연)
WORKERS = [('4,5', 2), ('6,7', 2)]
# -ac: 인코더를 30초 전체가 아니라 (조각 길이 + 이 초)만큼만 돌린다. 초당 50칸, 최대 1500칸(30초). 0이면 기존대로 30초
# E11(Zeroth 문장 5.5~16초)에서 base 약 1.5배, small 약 2배 빨라지고 글자 오류는 늘지 않았다
AC_MARGIN = 1.0
# SenseVoice: 한 번 올려 두고 계속 쓴다. 발언당 약 0.5초라 하나로 충분하다. 스레드는 큰 코어 4~7에 묶는다
SV_DIR = f'{HOME}/stt_eval/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17'
SV_CORES, SV_THREADS = {4, 5, 6, 7}, 4
# 말 끝남 판단 (12-01 E28): Smart Turn v3.2 int8(pipecat-ai, BSD-2, 한국어 포함). 큰 코어 하나에 약 0.12초, 작은 코어는 0.6초라 큰 코어 7.
# 20ms 칸 기준: 쉼 0.2초(10칸)에서 판단 · 그 앞 1초에 말소리 0.3초(15칸) 이상 · 다시 말함 = 말소리 3칸 이어짐
TURN_MODEL = f'{HOME}/eunmin_작업/모델/smart-turn/smart-turn-v3.2-cpu.onnx'
TURN_DIR = f'{HOME}/eunmin_작업/파이프라인'                  # smart_turn.py (저장소 app/intervention/)
TURN_CORES, TURN_GAP_N, TURN_MIN_N, TURN_ON_N = {7}, 10, 15, 3
HALLU = re.compile(r'^[\s\-\[\(]*(시청해\s*주셔서\s*감사합니다|구독과\s*좋아요|MBC\s*뉴스|감사합니다|자막.*제공'
                   r'|다음\s*영상에서\s*(또\s*)?(만나요|뵙겠습니다)|시청\s*감사합니다)?[\s.!?…\]\)]*$')
TAG = re.compile(r'^\s*[\[\(][^\]\)]*[\]\)]\s*$')   # [BLANK_AUDIO], (박수) 처럼 괄호 하나뿐인 것
OUT_LOCK = threading.Lock()
FAC = None                      # 진행 판단기 (11-26) — 켜져 있으면 받아쓴 발언을 넘긴다
LED = None                      # 마이크 LED 고리 (12-01, mic_led.py) — 실제 마이크로 돌 때만


def emit(obj):
    with OUT_LOCK:
        try:
            sys.stdout.write(json.dumps(obj, ensure_ascii=False) + '\n')
            sys.stdout.flush()
        except (BrokenPipeError, ValueError):
            pass                                    # 맥이 끊겨도 받아쓰기와 저장은 끝까지 한다


CAM_PY = os.path.expanduser('~/eunmin_작업/E13/.venv/bin/python')       # cv2가 있는 E13 환경
CAM_SCRIPT = os.path.expanduser('~/eunmin_작업/E13/cam_live.py')
CAM_PORT, CAM_NEAR, CAM_TOL, CAM_STALE_MS = 5591, 45.0, 25.0, 700
CAM_LAG_MS = 0                                 # 11-30: 입 움직임이 소리보다 약 0.8초 늦어 보였지만(free_goodmeeting 30초 표본 77→86%), 보정하면
                                               # rec3 정답 기준 91% → 86%로 오히려 낮아짐 — 표본이 작아 결론 못 냄. 기본은 보정 없음(지연 0),
                                               # --cam-lag-ms 800이면 판단을 lag+0.2초 늦춰 소리 시각 + lag의 카메라를 본다
CAM_MOVE, CAM_GAP, CAM_OV = 0.35, 0.15, 0.45   # 11-30: NPU 랜드마크는 맥 MediaPipe보다 mouth가 낮게 나와(말하는 사람 0.47~0.81, 듣는 사람 ~0.2)
                                               # 절대 기준 0.6(D-098) 대신: 가장 큰 입이 0.35 이상이고 다음보다 0.15 높으면 그 사람, 둘 다 0.45 이상이면 겹침
CAM_FIX_AGREE, CAM_FIX_OFF, CAM_FIX_FACE = 30.0, 45.0, 0.5
# 12-08 카메라로 자리 방향 바로잡기 (사용자 "마이크 각도가 겹치더라도 카메라로 잡아야지"): 12-07 세 사람 회의 3번 모두 셋째 자리가 앞사람 방향으로
# 잘못 등록됐다(4°·1°·3° 차이). 그 회의들에서 얼굴 '위치'는 세 사람 모두 97% 프레임에서 잡혔지만, 입 '움직임'은 참석자 A·B에서 말할 때와 안 할 때가
# 거의 같았다(AUC 0.51·0.60, 참석자 C 0.72) → 입만으로는 못 가른다. 그래서 얼굴 위치를 쓴다: 마이크 방향과 카메라 각도는 회전 하나(회의마다 다름,
# 같은 회의 안 자리끼리는 8~24° 차이)만큼 어긋나 있으니, 두 자리 이상이 같은 어긋남(±CAM_FIX_AGREE)에 모이면 그 값으로 나머지 자리를 본다.
# 어긋남이 CAM_FIX_OFF 넘게 다르고, 그 자리 카메라 각도에 실제 얼굴이 있고(최근 프레임의 CAM_FIX_FACE 이상), 고친 방향이 다른 자리와 겹치지 않으면
# 마이크 방향을 카메라에서 구한 방향으로 바꾼다. 아니면(두 자리뿐이라 어느 쪽이 틀렸는지 모름 등) 화면에 알리기만 한다.
# 카메라 화자 판단 (11-30, 사용자 "카메라 실시간 연결"): 마이크 우선(D-098). 말소리 방향 45° 안에 등록 자리가 둘 이상이거나(stt_session.py의 --near)
# 어느 자리에도 안 맞으면(-1), 그 자리들 중 입이 가장 움직이는 사람으로 정한다(CAM_MOVE·CAM_GAP). 둘 이상 움직이면 겹침(ov)으로 적는다.


class CamProc:
    """카메라 입 움직임(cam_live.py — YuNet·입 랜드마크 모두 NPU)을 따로 프로세스로 띄워 얼굴별 mouth를 받는다 (11-30).
    실시간: viewer 카메라 ffmpeg가 같은 화면을 UDP로도 보낸다. 재생: 세션의 video.mkv를 녹음 시각에 맞춰 직접 읽는다."""

    def __init__(self, src_args, on_faces, save_path=None):
        def child():
            import ctypes
            ctypes.CDLL('libc.so.6').prctl(1, signal.SIGTERM)                 # PR_SET_PDEATHSIG
            os.sched_setaffinity(0, {0, 1, 2, 3})                              # 작은 코어 (받아쓰기는 큰 코어)
        self.p = subprocess.Popen([CAM_PY, '-u', CAM_SCRIPT] + src_args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, preexec_fn=child)
        self.on_faces, self.f = on_faces, (open(save_path, 'a') if save_path else None)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            if not line.startswith(b'{'):                                     # QNN이 stdout에 찍는 줄은 건너뛴다
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if 'faces' in r:
                self.on_faces(r['t_ms'], r['faces'])
                if self.f:
                    self.f.write(line.decode(errors='replace').rstrip('\n') + '\n')
            else:
                emit(r)                                                       # cam_ready · cam_done

    def clock(self, t_ms, wall):
        try:
            self.p.stdin.write(f'clock {int(t_ms)} {wall:.3f}\n'.encode()); self.p.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    def close(self):
        try:
            self.p.terminate(); self.p.wait(timeout=5)
        except Exception:
            self.p.kill()
        if self.f:
            self.f.close()


def led_on_event(e):
    """진행 보조 이벤트 → 마이크 LED (12-01, 사용자 "원래 LED로 개입하려던 걸 마이크로"). 문서/03 L1 조용한 신호 · 문서/05 틈 기다리기.
    문장 준비(fac_say) = 주황 숨쉬기(손 들기) → 재생(fac_play) = 보라 → 끝나면 평소(칩 기본 방향 표시).
    Qwen '참음'(이탈 같지만 확신 θ 미만, 0.5 이상) = 말없이 주황 숨쉬기 6초. 목소리 끔이면 평소 표시만(mic_led.Led voice=False)."""
    if LED is None:
        return
    k = e.get('ev')
    if k == 'fac_say':
        LED.set('wait', 12)                                    # 재생 알림이 안 오면(최대 5초 + 합성) 12초 뒤 평소로
    elif k == 'fac_play':
        LED.set('speak', float(e.get('dur_s') or 4) + 1.0)     # 중간 정리처럼 문장이 이어지면 사이에 깜빡이지 않게 1초 여유
    elif k == 'fac_when' and getattr(LED, 'led_only', False):  # 12-02 'LED만': 말했을 시점에 주황 숨쉬기 8초로 알린다
        LED.set('nudge', 8)
    elif k == 'fac_call' and str(e.get('decision', '')).startswith('참음') and (e.get('p_offtopic') or 0) >= 0.5:
        LED.set('nudge', 6)
    elif k == 'fac_led':                                       # 12-07 D-136 이른 단계: 딴 얘기가 이어짐(발언 2개 + 빈도별 초) — 말없이 주황 숨쉬기 8초
        LED.set('nudge', 8)


class FacProc:
    """진행 판단(facilitator.py)을 따로 프로세스로 띄우고 말을 주고받는다 (11-26 — 같은 프로세스일 때 끝낼 때 abort로 같이 죽었다).
    이 프로그램이 어떻게 끝나든 같이 꺼지게 부모 종료 신호를 건다."""

    def __init__(self, kind, agendas, log, from_ms=None, tts=True, cand_s=None, cfg=None):
        def die_with_parent():
            import ctypes
            ctypes.CDLL('libc.so.6').prctl(1, signal.SIGTERM)                 # PR_SET_PDEATHSIG
        cmd = [sys.executable, '-u', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'facilitator.py'),
               '--agenda', '|'.join(agendas), '--kind', kind, '--log', log] + (['--from-ms', str(from_ms)] if from_ms else []) \
            + ([] if tts else ['--no-tts']) + (['--cand-s', str(cand_s)] if cand_s else []) \
            + (['--cfg', json.dumps(cfg, ensure_ascii=False)] if cfg else [])                     # 12-02 프리셋
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  preexec_fn=die_with_parent)
        self.lock, self.last_voice = threading.Lock(), 0.0
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._err, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            emit(e)
            led_on_event(e)

    def _err(self):
        for line in self.p.stderr:
            t = line.decode(errors='replace').rstrip()
            if any(k in t for k in ('Error', 'error', 'Traceback', 'Exception')) and 'rpcmem' not in t:
                sys.stderr.write('[진행 보조] ' + t[:200] + '\n'); sys.stderr.flush()

    def _send(self, obj):
        with self.lock:
            try:
                self.p.stdin.write((json.dumps(obj, ensure_ascii=False) + '\n').encode()); self.p.stdin.flush()
            except (BrokenPipeError, ValueError, OSError):
                pass

    def on_utt(self, u):
        self._send({'utt': u})

    def voice(self):
        now = time.time()
        if now - self.last_voice >= 0.2:                      # 20ms마다 보내지 않는다
            self.last_voice = now; self._send({'voice': 1})

    def pause(self, v):                                       # 12-01 E28: Smart Turn 판단
        self._send({'pause': v})

    def onset(self):
        self._send({'onset': 1})

    def test_say(self):
        self._send({'say_test': 1})

    def next_agenda(self):
        self._send({'next': 1})

    def begin(self):                                          # 12-07 D-133: 서비스 '회의 시작'
        self._send({'begin': 1})

    def add_agenda(self, line):                               # 12-08 서비스 '+ 안건 추가'
        self._send({'add_agenda': line})

    def close(self):
        self._send({'stop': 1})
        try:
            self.p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.p.terminate()


def tidy(text):
    """Whisper의 대화 표시(- )를 떼고, 같은 말이 바로 반복되면 하나로 줄인다 ("-오케이. -오케이. -오케이." → "오케이.")."""
    parts = [p.strip() for p in re.split(r'(?:^|\s)-\s*', text) if p.strip()]
    out = []
    for p in parts:
        if not out or p != out[-1]:
            out.append(p)
    return ' '.join(out)


def circ_mean(a):
    s = sum(math.sin(math.radians(x)) for x in a)
    c = sum(math.cos(math.radians(x)) for x in a)
    return math.degrees(math.atan2(s, c)) % 360


def dominant(ds, width=20):
    """가장 많이 모인 방향(10° 칸 봉우리) 둘레 ±width°의 원형 평균과 그 개수 (viewer.py와 같은 규칙)."""
    if not ds:
        return None, 0
    h = [0] * 36
    for d in ds:
        h[int(d % 360 // 10)] += 1
    sm = [h[i - 1] + h[i] + h[(i + 1) % 36] for i in range(36)]
    pk = sm.index(max(sm)) * 10 + 5
    near = [d % 360 for d in ds if abs((d - pk + 180) % 360 - 180) <= width]
    return (circ_mean(near), len(near)) if near else (None, 0)


def cam_check(dz):
    """카메라 얼굴 위치로 마이크 자리 방향을 검사한다 (12-08). 고친 자리는 dz.seat_doa를 바꾸고 이벤트 목록을 돌려준다."""
    have = [i for i in range(dz.n) if dz.seat_doa[i] is not None and dz.seat_cam[i] is not None]
    if len(have) < 2:
        return []
    cd = lambda a, b: abs((a - b + 180) % 360 - 180)
    off = {i: (dz.seat_cam[i] - dz.seat_doa[i]) % 360 for i in have}
    grp = max(([j for j in have if cd(off[j], off[i]) <= CAM_FIX_AGREE] for i in have), key=len)
    bad = [i for i in have if i not in grp]
    if not bad:
        return []
    if len(grp) < 2 or len(grp) <= len(bad):                       # 어느 쪽이 맞는지 모른다 (두 자리뿐 등)
        return [{'ev': 'seat_warn', 'i': sorted(have), 'why': 'cam_mismatch'}]
    base = circ_mean([off[j] for j in grp])
    frames = [f for _, f in list(dz.cam)[-40:]]
    out = []
    for i in bad:
        if cd(off[i], base) <= CAM_FIX_OFF:
            continue
        new = (dz.seat_cam[i] - base) % 360
        face = sum(any(cd(x['deg'], dz.seat_cam[i]) <= CAM_TOL for x in f) for f in frames) / len(frames) if frames else 0.0
        clash = [j for j in range(dz.n) if j != i and dz.seat_doa[j] is not None and cd(dz.seat_doa[j], new) < dz.tol]
        if face < CAM_FIX_FACE or clash:
            out.append({'ev': 'seat_warn', 'i': [i], 'why': 'no_face' if face < CAM_FIX_FACE else 'clash'})
            continue
        out.append({'ev': 'seat_fix', 'i': i, 'from': round(dz.seat_doa[i], 1), 'deg': round(new, 1), 'off': round(base, 1)})
        dz.seat_doa[i] = new
    return out


class Diarizer:
    """20ms마다 지금 화자를 정한다. 판단 규칙은 viewer.py의 Diarizer와 같다 (0.3초 다수결, 0.5초 유지)."""

    def __init__(self, n, margin=12.0, tol=25.0, delay=0.0):
        self.n, self.margin, self.tol, self.delay = n, margin, tol, delay
        self.buf = collections.deque()               # 11-30: 카메라를 쓸 때 판단을 delay초 늦춘다 (t, db, doa)
        self.seat_doa = [None] * n
        self.hist = collections.deque(maxlen=750)
        self.floor, self.k = -60.0, 0
        self.win = collections.deque(maxlen=15)
        self.cur, self.last_on = None, -1e9
        self.recent = collections.deque()
        self.total = [0.0] * n
        self.seat_cam = [None] * n                    # 11-30: 자리별 얼굴 카메라 각도 (camseat)
        self.cam = collections.deque()                # (t_ms, [{'deg','mouth',…}]) 최근 몇 초 카메라
        self.src, self.ov = 'mic', None               # 이번 칸을 무엇으로 정했나 · 겹침(입이 둘 이상 움직임)

    def set_cam(self, t_ms, faces):
        self.cam.append((t_ms, faces))
        while self.cam and t_ms - self.cam[0][0] > 6000:
            self.cam.popleft()

    def mouth_of(self, i, t_ms):
        """소리 시각 t_ms에 대응하는 카메라(t_ms + CAM_LAG_MS에 가장 가까운 프레임, ±250ms)에서 자리 i 얼굴의 mouth."""
        if not self.cam or self.seat_cam[i] is None:
            return None
        want = t_ms + CAM_LAG_MS
        c = min(self.cam, key=lambda x: abs(x[0] - want))
        if abs(c[0] - want) > 250:
            return None
        best = None
        for f in c[1]:
            d = abs((f['deg'] - self.seat_cam[i] + 180) % 360 - 180)
            if d <= CAM_TOL and f.get('mouth') is not None and (best is None or d < best[0]):
                best = (d, f['mouth'])
        return None if best is None else best[1]

    def label(self, db, doa, t_ms=None):
        self.src, self.ov = 'mic', None
        if doa is None or db < self.floor + self.margin:
            return None
        best, bd = -1, 1e9
        for i, d in enumerate(self.seat_doa):
            if d is not None:
                dd = abs((doa - d + 180) % 360 - 180)
                if dd < bd:
                    best, bd = i, dd
        lab = best if bd <= self.tol else -1
        if t_ms is None or not self.cam:
            return lab
        near = [i for i, d in enumerate(self.seat_doa) if d is not None and abs((doa - d + 180) % 360 - 180) <= CAM_NEAR]
        if lab >= 0 and len(near) < 2:                # 마이크로 충분히 갈리면 마이크 그대로 (D-098 마이크 우선)
            return lab
        cands = near if lab >= 0 else [i for i in range(self.n) if self.seat_cam[i] is not None]
        ms = sorted(((m, i) for m, i in ((self.mouth_of(i, t_ms), i) for i in cands) if m is not None), reverse=True)
        if not ms or ms[0][0] < CAM_MOVE:
            return lab
        if len(ms) >= 2 and ms[1][0] >= CAM_OV:
            self.ov = [i for m, i in ms if m >= CAM_OV]                      # 겹침: 입이 둘 이상 움직인다
        if len(ms) >= 2 and ms[0][0] - ms[1][0] < CAM_GAP:
            return lab                                                        # 누가 말하는지 카메라로도 애매 → 마이크
        self.src = 'cam'
        return ms[0][1]

    def push(self, t, db, doa):
        """이 칸을 넣고 (판단한 칸의 시각, 화자)를 낸다. delay가 있으면 delay초 전 칸을 판단한다(그때 카메라가 다 와 있다)."""
        self.hist.append(db)
        self.k += 1
        if self.k % 25 == 0 and len(self.hist) >= 50:
            s = sorted(self.hist)
            self.floor = s[int(len(s) * 0.1)]
        if doa is not None and db >= self.floor + self.margin:
            self.recent.append((t, doa))
        while self.recent and t - self.recent[0][0] > 5:
            self.recent.popleft()
        self.buf.append((t, db, doa))
        if self.buf[0][0] > t - self.delay:
            return None, None                                  # 처음 delay초는 판단할 칸이 없다
        t, db, doa = self.buf.popleft()
        self.win.append(self.label(db, doa, t * 1000))
        c = collections.Counter(l for l in self.win if l is not None)
        if c and c.most_common(1)[0][1] >= 6:
            self.cur, self.last_on = c.most_common(1)[0][0], t
        elif t - self.last_on > 0.5:
            self.cur = None
        if self.cur is not None and self.cur >= 0:
            self.total[self.cur] += 0.02
        return t, self.cur


class Turns:
    """화자 판단으로 발언 구간을 끊는다: 화자가 바뀌거나, 0.8초 넘게 말이 없거나, 8초가 넘으면 끝.
    8초는 팀원 live_stt.py의 --max-seg와 같다 (Whisper가 긴 입력에서 글자를 빠뜨린다)."""

    def __init__(self, on_turn, gap=0.8, max_len=8.0):
        self.on_turn, self.gap, self.max_len = on_turn, gap, max_len
        self.cur = self.start = self.last = None

    def push(self, t, spk):
        s = spk if (spk is not None and spk >= 0) else None
        if s is not None:
            if self.cur is None:
                self.cur, self.start, self.last = s, t, t
            elif s == self.cur:
                self.last = t
                if t - self.start >= self.max_len:
                    self.close(); self.cur, self.start, self.last = s, t, t
            else:
                self.close(); self.cur, self.start, self.last = s, t, t
        elif self.cur is not None and t - self.last > self.gap:
            self.close(); self.cur = None

    def close(self):
        if self.cur is not None:
            self.on_turn(self.cur, self.start, self.last + 0.02)


class Audio:
    """최근 40초의 받아쓰기용 소리(한 채널)를 시각과 함께 들고 있는다."""

    def __init__(self, keep=40.0):
        self.buf, self.keep = collections.deque(), keep
        self.lock = threading.Lock()

    def add(self, t_end, mono):
        with self.lock:
            self.buf.append((t_end, mono))
            while self.buf and t_end - self.buf[0][0] > self.keep:
                self.buf.popleft()

    def cut(self, a, b):
        with self.lock:
            return b''.join(m for t, m in self.buf if a < t <= b + 0.02)


class TurnEnd:
    """말 끝남 판단 (12-01 E28, 사용자 "끊김이 안 오면 끼어드는 건 원래대로, Smart Turn 규칙 넣어줘").
    소리 크기(화자 판단과 같은 바닥+12dB)로 0.2초 쉬면, 그 순간까지 마지막 8초를 Smart Turn v3.2(int8, 큰 코어 7, 약 0.12초)로 판단해
    on_verdict({t_ms, p, ms, still})로 넘긴다. still = 판단이 끝났을 때도 아직 조용(다시 말하기 시작했으면 False).
    쉬다가 다시 말하면(3칸 = 60ms 이어짐) on_onset(). 화자 판단(spk)은 말 끝난 뒤 0.5초 유지되므로 쉼은 소리 크기로 본다."""

    def __init__(self, audio, on_verdict, on_onset, want=lambda: True):
        self.audio, self.on_verdict, self.on_onset, self.want = audio, on_verdict, on_onset, want
        self.q = queue.Queue()
        self.recent = collections.deque(maxlen=50)           # 최근 1초 말소리 칸
        self.quiet_n, self.run_n, self.pause_id, self.last_t = 0, 0, 0, None
        threading.Thread(target=self._work, daemon=True).start()

    def push(self, t, speech):
        self.recent.append(speech)
        if speech:
            self.run_n += 1
            if self.run_n >= TURN_ON_N:
                if self.quiet_n >= TURN_GAP_N:
                    self.on_onset()
                self.quiet_n, self.last_t = 0, t
            return
        self.run_n = 0
        self.quiet_n += 1
        if self.quiet_n == TURN_GAP_N and self.last_t is not None and sum(self.recent) >= TURN_MIN_N and self.want():
            self.pause_id += 1
            self.q.put((self.pause_id, self.last_t))

    def _work(self):
        import numpy as np
        os.sched_setaffinity(0, TURN_CORES)
        sys.path.insert(0, TURN_DIR)
        from smart_turn import SmartTurn
        st = SmartTurn(TURN_MODEL)
        while True:
            pid, t_last = self.q.get()
            x = np.frombuffer(self.audio.cut(t_last + TURN_GAP_N * 0.02 - 8.0, t_last + TURN_GAP_N * 0.02), np.int16).astype(np.float32) / 32768
            t0 = time.perf_counter()
            p = st.prob(x)
            self.on_verdict({'t_ms': int(t_last * 1000), 'p': round(p, 3), 'ms': round((time.perf_counter() - t0) * 1000),
                             'still': pid == self.pause_id and self.quiet_n >= TURN_GAP_N})


def sensevoice():
    """SenseVoice 인식기를 만든다. 부르는 스레드를 큰 코어에 묶은 뒤 만들어서, onnxruntime 스레드도 거기서 돈다."""
    import sherpa_onnx
    os.sched_setaffinity(0, SV_CORES)                 # 리눅스: 0 = 지금 스레드
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=f'{SV_DIR}/model.int8.onnx', tokens=f'{SV_DIR}/tokens.txt', num_threads=SV_THREADS,
        language='ko', use_itn=True)


def stt_worker(q, model, save_f, cores='4-7', threads=4, ac_margin=AC_MARGIN, engine='whisper'):
    tmp = tempfile.mkdtemp(prefix='demo_stt_')
    if engine == 'sensevoice':
        import numpy as np
        try:
            rec = sensevoice()
        except Exception as e:
            emit({'ev': 'stt_err', 'msg': f'SenseVoice를 올리지 못했다: {e}'[:160]}); raise
    while True:
        item = q.get()
        if item is None:
            return
        spk, a, b, pcm = item
        x = array.array('h', pcm)
        if b - a < MIN_STT:
            continue
        db = 10 * math.log10(sum(v * v for v in x) / len(x) / 32768 ** 2 + 1e-12)
        if db < -50:                                  # 조용한 조각에서 Whisper가 "감사합니다"를 지어낸다 (팀원 기준)
            continue
        t0 = time.time()
        ac = None
        try:
            if engine == 'sensevoice':
                s = rec.create_stream()
                s.accept_waveform(16000, np.frombuffer(pcm, np.int16).astype(np.float32) / 32768)
                rec.decode_stream(s)
                text = tidy(s.result.text.strip())
            else:
                f = os.path.join(tmp, 'seg.wav')
                with wave.open(f, 'wb') as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
                ac = min(1500, math.ceil((len(pcm) / 32000 + ac_margin) * 50)) if ac_margin > 0 else 0   # 16kHz × 2바이트
                r = subprocess.run(['taskset', '-c', cores, WBIN, '-m', f'{WDIR}/{WMODELS[model]}', '-l', 'ko', '-t', str(threads),
                                    '-nt', '-np', '-ac', str(ac), '-f', f], capture_output=True, text=True, timeout=120,
                                   env={**os.environ, 'LD_LIBRARY_PATH': os.path.dirname(WBIN)})
                text = tidy(' '.join(l.strip() for l in r.stdout.splitlines() if l.strip()))
        except Exception as e:
            emit({'ev': 'stt_err', 'msg': str(e)[:120]}); continue
        if not text or HALLU.match(text) or TAG.match(text):
            continue
        u = {'ev': 'utt', 'spk': spk, 'start_ms': int(a * 1000), 'end_ms': int(b * 1000), 'text': text,
             'asr_s': round(time.time() - t0, 1), 'wait': q.qsize(), 'ac': ac}
        emit(u)
        if FAC is not None:
            FAC.on_utt(u)
        if save_f:
            with OUT_LOCK:
                save_f.write(json.dumps(u, ensure_ascii=False) + '\n'); save_f.flush()


def find_source():
    try:
        out = subprocess.run(['pactl', 'list', 'short', 'sources'], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None
    for line in out.splitlines():
        p = line.split('\t')
        if len(p) > 1 and 'XVF3800' in p[1] and not p[1].endswith('.monitor'):
            return p[1]
    return None


def mic_frames():
    """(t_ms, 2채널 20ms 바이트)를 낸다. PipeWire로 열어 다른 프로그램과 마이크를 함께 쓴다."""
    import usb.core
    from doa_logger import VID, PID, read
    dev = usb.core.find(idVendor=VID, idProduct=PID)
    if dev is None:
        sys.exit('[보드] XVF3800을 찾지 못했다')
    latest = {'doa': None}
    stop = threading.Event()

    def doa_loop():
        while not stop.is_set():
            try:
                latest['doa'] = read(dev, 'DOA_VALUE')[0]
            except Exception:
                pass
            if LED is not None:                               # 12-01: LED 쓰기도 이 고리에서만 (같은 장치에 제어 요청이 겹치지 않게)
                try:
                    LED.pump(dev)
                except Exception:
                    pass
            time.sleep(0.02)
        if LED is not None:
            LED.restore(dev)                                  # 처음 읽은 LED 설정으로 되돌린다
    th_doa = threading.Thread(target=doa_loop, daemon=True)
    th_doa.start()
    src = find_source()
    cmd = ['parec', '--raw', '--rate=16000', '--channels=2', '--format=s16le', '--latency-msec=20']
    rec = subprocess.Popen(cmd + (['-d', src] if src else []), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while True:
            buf = rec.stdout.read(1280)
            if len(buf) < 1280:
                sys.exit('[보드] 마이크를 읽지 못했다: ' + rec.stderr.read().decode(errors='replace')[:200])
            yield time.time_ns() // 1_000_000, buf, latest['doa']
    finally:
        stop.set()
        th_doa.join(timeout=1.0)
        if rec.poll() is None:
            rec.terminate()


def replay_frames(d, skip_s=0.0, on_start=None):
    """녹화해 둔 세션을 마이크처럼 실시간 속도로 흘린다 (사람 없이 보드 받아쓰기까지 시험)."""
    meta = json.load(open(os.path.join(d, 'audio.json')))
    pcm = open(os.path.join(d, 'audio.pcm'), 'rb').read()
    a0 = meta['start_ms']
    wall0 = None
    t_skip = None
    for line in open(os.path.join(d, 'signals.jsonl')):
        r = json.loads(line)
        if skip_s:                                            # 11-26: 앞부분 건너뛰기 (회의 시작 전 잡담)
            t_skip = r['t_ms'] + skip_s * 1000 if t_skip is None else t_skip
            if r['t_ms'] < t_skip:
                continue
        if wall0 is None:
            wall0, t_first = time.time(), r['t_ms']
            if on_start:
                on_start(t_first, wall0)                       # 11-30: 카메라(video.mkv)도 이 시각에 맞춰 흘린다
        dt = (r['t_ms'] - t_first) / 1000 - (time.time() - wall0)
        if dt > 0:
            time.sleep(dt)
        i = int((r['t_ms'] - 20 - a0) * 16) * 4               # 이 시각까지의 20ms, 2채널 × 2바이트
        if 0 <= i and i + 1280 <= len(pcm):
            yield r['t_ms'], pcm[i:i + 1280], r['doa']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--save', help='세션ID. 주면 발언 텍스트와 화자 기록을 보드에 남긴다 (소리는 남기지 않는다)')
    ap.add_argument('--model', default='base', choices=list(WMODELS))
    ap.add_argument('--replay', help='시험용: signals.jsonl + audio.pcm/json 폴더')
    ap.add_argument('--replay-skip', type=float, default=0.0, help='--replay 앞부분을 이 초만큼 건너뛴다')
    ap.add_argument('--ac-margin', type=float, default=AC_MARGIN,
                    help=f'whisper: 받아쓰기 인코더를 조각 길이 + 이 초만큼만 돌린다 (기본 {AC_MARGIN}). 0이면 30초 전체(기존)')
    ap.add_argument('--stt', default='sensevoice', choices=['sensevoice', 'whisper'],
                    help='받아쓰기 엔진 (기본 sensevoice, 11-19~). whisper는 이전 방식(--model, --ac-margin)')
    ap.add_argument('--agenda', help='진행 판단을 켠다: "안건1|안건2|…" (회의 시작 때 사용자가 넣는 제목)')
    ap.add_argument('--kind', default='회의', help='모임 종류 (사내·가정·학생·교직원 …)')
    ap.add_argument('--no-tts', action='store_true', help='진행 보조 문장을 소리로 내지 않는다 (화면에만)')
    ap.add_argument('--save-audio', action='store_true', help='--save와 함께: 마이크 소리·방향도 세션 폴더에 (재생 폴더 형식)')
    ap.add_argument('--cand-s', type=float, help='진행 보조: 무관이 이만큼 이어지면 Qwen (기본 30초, 데모 20)')
    ap.add_argument('--fac-from-ms', type=int, help='재생 시험용: 이 시각 전 발언은 진행 판단에 넣지 않는다(회의 시작 전 잡담)')
    ap.add_argument('--no-cam', action='store_true', help='카메라 입 움직임을 쓰지 않는다 (11-30 전과 같게 마이크만)')
    ap.add_argument('--cam-lag-ms', type=int, default=0, help='카메라가 소리보다 늦는 만큼 맞춘다(시험용, E25). 0이면 판단을 늦추지 않음')
    ap.add_argument('--no-led', action='store_true', help='마이크 LED 고리를 진행 보조 신호로 쓰지 않는다 (12-01, mic_led.py)')
    ap.add_argument('--fac-cfg', default='', help='12-02 서비스 프리셋 JSON — 진행 보조 설정(facilitator --cfg) + 알림 방식 signal: voice·led·screen')
    ap.add_argument('--no-turn', action='store_true', help='말 끝남 판단(Smart Turn, 12-01 E28)을 쓰지 않는다 — 진행 보조는 0.7초 조용·5초 상한만')
    a = ap.parse_args()
    global FAC, LED
    if not a.replay and not a.no_led:                         # 12-01: 실제 마이크일 때만 (재생 시험은 LED를 안 건드린다)
        try:
            import mic_led
            sig = (json.loads(a.fac_cfg) if a.fac_cfg else {}).get('signal', 'voice')
            LED = mic_led.Led(voice=not a.no_tts, led_only=(sig == 'led'))   # 12-02: 'LED만'이면 목소리 없이 LED로 알림
        except Exception as ex:
            sys.stderr.write(f'[보드] LED 끔: {ex}\n')

    def start_fac(kind, agendas):
        global FAC
        if FAC is None and agendas:
            log = os.path.join(sdir, 'fac.jsonl') if sdir else os.path.expanduser('~/eunmin_작업/데모/fac_last.jsonl')
            FAC = FacProc(kind, agendas, log, a.fac_from_ms, not a.no_tts, a.cand_s, json.loads(a.fac_cfg) if a.fac_cfg else None)
            if st.get('begun'):                                # 이미 '회의 시작'을 누른 뒤에 띄웠으면
                FAC.begin()

    st = {'names': ['참석자 1'], 'reg': None, 'ending': False}
    st['dz'] = Diarizer(1)
    sdir = utt_f = diar_f = None
    if a.save:
        sdir = os.path.expanduser(f'~/eunmin_작업/데모/세션/{a.save}')
        again = os.path.exists(sdir)                      # 연결이 끊겨 다시 띄우면 이어 쓴다
        os.makedirs(sdir, exist_ok=True)
        utt_f = open(os.path.join(sdir, 'utts.jsonl'), 'a', encoding='utf-8')
        diar_f = open(os.path.join(sdir, 'diar.jsonl'), 'a')
        if again:
            utt_f.write(json.dumps({'ev': 'resume', 't_ms': time.time_ns() // 1_000_000}) + '\n')

    if a.agenda:
        start_fac(a.kind, [x.strip() for x in a.agenda.split('|') if x.strip()])
    aud = None
    if a.save_audio and sdir:                               # 소리 원본 (11-26) — 새 세션ID로 쓴다 (이어 쓰면 시각이 어긋난다)
        aud = {'pcm': open(os.path.join(sdir, 'audio.pcm'), 'ab'), 'sig': open(os.path.join(sdir, 'signals.jsonl'), 'a'), 'first': None, 'k': 0}
    q = queue.Queue()
    if a.stt == 'sensevoice':
        workers = [threading.Thread(target=stt_worker, args=(q, a.model, utt_f), kwargs={'engine': 'sensevoice'},
                                    daemon=True)]
    else:
        workers = [threading.Thread(target=stt_worker, args=(q, a.model, utt_f, c, n, a.ac_margin), daemon=True)
                   for c, n in WORKERS]
    for w in workers:
        w.start()
    audio = Audio()
    TURN = None
    if not a.no_turn and os.path.exists(TURN_MODEL):        # 12-01 E28: 진행 보조가 있을 때만 쉼마다 판단한다
        TURN = TurnEnd(audio, lambda v: FAC is not None and FAC.pause(v), lambda: FAC is not None and FAC.onset(),
                       want=lambda: FAC is not None)
    turns = Turns(lambda spk, s, e: q.put((spk, s, e, audio.cut(s - 0.5, e + 0.3))))   # 앞 0.5초·뒤 0.3초 여유

    def set_names(names):
        old = st['dz']
        dz = Diarizer(len(names), old.margin, delay=old.delay)
        dz.hist, dz.floor, dz.recent, dz.cam = old.hist, old.floor, old.recent, old.cam
        st['dz'], st['names'], st['reg'] = dz, names, None

    def mark(obj):
        for f in (utt_f, diar_f):
            if f:
                f.write(json.dumps(obj, ensure_ascii=False) + '\n')

    def commands():
        for line in sys.stdin:
            p = line.strip().split(maxsplit=1)
            if not p:
                continue
            c, arg = p[0], (p[1] if len(p) > 1 else '')
            if c == 'n':
                set_names([f'참석자 {i + 1}' for i in range(int(arg))])
            elif c == 'names':
                set_names(arg.split(','))
            elif c == 'reg':
                st['reg'] = [int(arg), None, None]           # 시작 시각은 다음 신호에서 정한다
            elif c == 'seat':
                i, deg = arg.split(); st['dz'].seat_doa[int(i)] = float(deg)
            elif c == 'camseat':                           # 11-30: 얼굴 카메라 각도
                i, deg = arg.split(); st['dz'].seat_cam[int(i)] = float(deg)
                for e in cam_check(st['dz']):              # 12-08: 얼굴 위치로 마이크 자리 방향 검사
                    emit(e); mark(e | {'t_ms': time.time_ns() // 1_000_000})
            elif c == 'reset':
                st['dz'].total = [0.0] * st['dz'].n
                mark({'ev': 'reset', 't_ms': time.time_ns() // 1_000_000})
                for e in cam_check(st['dz']):              # 12-08: 회의 시작 때 한 번 더 (등록 때 얼굴이 잠깐 안 잡혔을 수 있다)
                    emit(e); mark(e | {'t_ms': time.time_ns() // 1_000_000})
            elif c == 'margin':
                st['dz'].margin = float(arg)
            elif c == 'fac_begin':                         # 12-07 D-133: '회의 시작' 전(자리 등록 중) 발언은 진행 판단에 안 넣는다
                st['begun'] = True
                if FAC is not None:
                    FAC.begin()
            elif c == 'next_agenda':                       # 다음 안건 키 → 넘기기 (12-08 중간 정리 뺌)
                if FAC is not None:
                    FAC.next_agenda()
            elif c == 'fac_mute':                          # 12-02 서비스 화면 '잠시 조용히' (fac_mute 1 / 0)
                if FAC is not None:
                    FAC._send({'mute': arg.strip() == '1'})
            elif c == 'say_test':                          # 스피커 시험 (11-26)
                if FAC is not None:
                    FAC.test_say()
            elif c == 'fac_cand':                          # 12-05 목표 시간 프리셋: 안건 넘길 때 개입 기준 초를 바꾼다 (fac_cand 12)
                if FAC is not None:
                    try:
                        FAC._send({'cand_s': float(arg)})
                    except ValueError:
                        pass
            elif c == 'add_agenda':                        # 12-08 회의 중 안건 추가 (add_agenda 제목 (키워드) — 설명)
                if FAC is not None and arg.strip():
                    FAC.add_agenda(arg.strip())
            elif c == 'agenda':
                parts = arg.split('|')
                start_fac(parts[0] or '회의', [x.strip() for x in parts[1:] if x.strip()])
            elif c == 'end':
                break
        st['ending'] = True                                # end, 또는 맥 연결이 끊겨 입력이 닫힘
    threading.Thread(target=commands, daemon=True).start()
    signal.signal(signal.SIGHUP, lambda *_: st.update(ending=True))
    signal.signal(signal.SIGTERM, lambda *_: st.update(ending=True))

    CAM = None
    if not a.no_cam and os.path.exists(CAM_SCRIPT):
        cam_save = os.path.join(sdir, 'cam.jsonl') if sdir else None
        on_faces = lambda t_ms, faces: st['dz'].set_cam(t_ms, faces)
        if a.replay:
            v = os.path.join(os.path.expanduser(a.replay), 'video.mkv')
            if os.path.exists(v):
                CAM = CamProc(['--video', v], on_faces, cam_save)
        else:
            CAM = CamProc(['--udp', str(CAM_PORT)], on_faces, cam_save)
    global CAM_LAG_MS
    CAM_LAG_MS = a.cam_lag_ms
    if CAM is not None and CAM_LAG_MS > 0:
        st['dz'].delay = CAM_LAG_MS / 1000 + 0.2
    frames = replay_frames(os.path.expanduser(a.replay), a.replay_skip, (CAM.clock if CAM else None)) if a.replay else mic_frames()
    try:
        for t_ms, buf, doa in frames:
            if st['ending']:
                break
            t = t_ms / 1000
            x = array.array('h', buf)
            db = 10 * math.log10(sum(v * v for v in x) / len(x) / 32768 ** 2 + 1e-12)
            audio.add(t, x[STT_CH::2].tobytes())
            if aud is not None:
                if aud['first'] is None:
                    aud['first'] = t_ms
                    json.dump({'start_ms': t_ms - 20, 'rate': 16000, 'channels': 2, 'format': 'S16_LE'},
                              open(os.path.join(sdir, 'audio.json'), 'w'))
                aud['pcm'].write(buf)
                # 재생 때 소리 위치를 t_ms로 계산하므로 소리 칸 기준 시각으로 쓴다(마이크 읽은 시계는 흔들린다). 실제 시계는 wall_ms
                aud['sig'].write(json.dumps({'t_ms': aud['first'] + 20 * aud['k'], 'db': round(db, 1), 'doa': doa, 'wall_ms': t_ms}) + '\n')
                aud['k'] += 1
            dz = st['dz']
            td, spk = dz.push(t, db, doa)                         # td: 판단한 칸 시각 (카메라를 쓰면 1초 전)
            if TURN is not None:
                TURN.push(t, db >= dz.floor + dz.margin)          # 12-01 E28: 쉼은 소리 크기로 (화자 판단은 0.5초 유지)
            reg = st['reg']
            if reg is not None:                               # 자리 등록: 누른 뒤 3.5초, 가장 많이 모인 방향
                if reg[1] is None:                            # 12-08: 예전엔 누르기 2초 전부터 모았다 → 누른 사람 목소리가 들어가
                    reg[1], reg[2] = t + 3.5, []              #        참석자 C 자리가 참석자 A 방향(4° 차이)으로 등록됐다. 화면이 '듣는 중'을 띄운 뒤 말하니 뒤만 본다
                elif doa is not None and db >= dz.floor + dz.margin:
                    reg[2].append(doa)
                if t >= reg[1]:
                    i, ds = reg[0], reg[2]
                    st['reg'] = None
                    deg, n = dominant(ds)
                    if n >= 8 and i < dz.n:
                        dz.seat_doa[i] = deg
                        emit({'ev': 'reg', 'i': i, 'deg': round(deg, 1), 'n': n, 'of': len(ds)})
                        for e in cam_check(dz):               # 12-08: 얼굴 위치로 마이크 자리 방향 검사
                            emit(e); mark(e | {'t_ms': t_ms})
                    else:
                        emit({'ev': 'reg_fail', 'i': i, 'of': len(ds)})
            if td is not None:
                turns.push(td, spk)
            if FAC is not None and spk is not None and spk >= 0:
                FAC.voice()                                   # 진행 보조가 말 끊김을 기다릴 때 쓴다
            extra = ({'cam': 1} if dz.src == 'cam' else {}) | ({'ov': dz.ov} if dz.ov else {})      # 11-30: 카메라로 정함 · 겹침
            emit({'t_ms': t_ms, 'db': round(db, 1), 'doa': doa, 'spk': spk, 'floor': round(dz.floor, 1)} | extra)
            if diar_f:
                if td is not None:
                    diar_f.write(json.dumps({'t_ms': int(round(td * 1000)), 'spk': spk} | extra) + '\n')
    finally:
        turns.close()                                         # 말하던 중이던 구간도 받아쓴다
        for _ in workers:
            q.put(None)
        for w in workers:
            w.join(timeout=180)
        if aud is not None:
            aud['pcm'].close(); aud['sig'].close()
        if FAC is not None:
            FAC.close()                                       # 돌고 있던 Qwen 답까지 기다리고 llama-server를 끈다
        if CAM is not None:
            CAM.close()
        if sdir:
            dz = st['dz']
            json.dump({'names': st['names'], 'seat_doa': dz.seat_doa, 'cam_deg': dz.seat_cam, 'margin_db': dz.margin, 'total_s': dz.total,
                       'stt': a.stt, 'model': a.model if a.stt == 'whisper' else 'sensevoice-small-int8-2024-07-17',
                       'ac_margin': a.ac_margin if a.stt == 'whisper' else None}, open(os.path.join(sdir, 'seats.json'), 'w'), ensure_ascii=False, indent=1)
            for f in (utt_f, diar_f):
                f.close()
        emit({'ev': 'done'})


if __name__ == '__main__':
    main()
