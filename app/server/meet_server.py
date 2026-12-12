# -*- coding: utf-8 -*-
"""회의 비서 서비스 — 보드가 띄우는 웹 서버 (12-02, 사용자 "개발자 viewer 말고 진짜 사용자가 쓸 서비스. 맥 브라우저면 나만 쓴다").

보드(RUBIK Pi)가 이 서버를 띄우면, 같은 와이파이의 누구든 휴대폰·노트북 브라우저로 http://<보드>:8800 에 들어와
① 회의 만들기(모임 종류·참석자·안건·진행 보조 설정·목소리·기록) ② 자리 등록 ③ 회의 중 화면(지금 안건·다음 안건·진행 보조가 한 말·발언 비율)
④ 회의 기록 을 쓴다. 처리는 전부 보드(board_live.py — 받아쓰기·화자·진행 보조·Smart Turn·LED·목소리, D-090). 브라우저는 화면만.
맥 viewer.py가 SSH로 하던 일(카메라 ffmpeg + board_live 명령·이벤트)을 보드 안에서 대신한다. viewer는 개발자 도구로 그대로 둔다.

  보드:  ~/eunmin_작업/venv/bin/python ~/eunmin_작업/데모/meet_server.py [--port 8800]
  맥 시험: python3 app/server/meet_server.py --fake <저장된 세션 폴더> [--fake-speed 4]
          (board_live 대신 그 회의 기록을 실제 시간처럼 흘린다 — 카메라·목소리 없음)
외부 패키지 없이 표준 라이브러리만. 화면은 web/index.html 하나(외부 CDN 없음 — 인터넷 없는 회의실에서도 동작).
회의를 시작·조작하는 요청과 카메라·실시간 내용은 PIN이 있어야 한다(같은 와이파이의 아무나 못 쓰게). PIN은 서비스/settings.json.
"""
import argparse, fcntl, http.server, json, os, queue, random, re, shutil, socketserver, subprocess, sys, threading, time, urllib.parse
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser('~')
W = f'{HOME}/eunmin_작업'
PY = f'{W}/venv/bin/python'
LOCK = '/tmp/stt_board.lock'                       # 보드 작업 잠금(다른 실험과 겹치지 않게)
CAM = '/dev/v4l/by-id/usb-Magic_Control_Technology_Corp._j5create_360_Meeting_Webcam_V1.00.31-video-index0'
CAM_PORT, VW, VH = 5591, 960, 540
TTS_DIR = f'{HOME}/rubik-model-collision/models/tts/vits-mimic3-ko_KO-kss_low'
TC_VOICE = 'tc_5c3c52ca5827e00008dd7f38'                 # 12-07 Typecast 「민상」(facilitator.py와 같은 값, D-124)
for d in (f'{W}/파이프라인',):                                    # mid_summary · decision_cards (보드)
    sys.path.insert(0, d)
# 저장소(app/)에서 돌릴 때: 옆 폴더(input · detection · intervention · records · server)의 모듈도 찾게 한다.
# 보드에는 이 폴더들이 없어 건너뛴다(보드는 deploy_service.sh가 올린 예전 폴더 배치 그대로).
_APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ('input', 'detection', 'intervention', 'records', 'server'):
    if os.path.isdir(os.path.join(_APP, _d)) and os.path.join(_APP, _d) not in sys.path:
        sys.path.append(os.path.join(_APP, _d))
try:
    import decision_cards as DC                    # 결정 후보 카드 (D-131, E38 v2 규칙) — 없으면 카드 없이 돈다
except Exception as _e:                            # noqa: BLE001
    DC = None
    sys.stderr.write(f'[서비스] 결정 후보 카드를 못 올림: {_e}\n')

KINDS = ['가정', '사내', '학생', '교직원']        # Qwen v0.2가 배운 모임 종류
# 개입 빈도 3단계 → 진행 보조 값 (문서/06 프리셋 설계: 시간당 상한 사내 4·가정 6, 같은 종류 쿨다운 5분)
# led_s (12-07 D-136): 목소리보다 먼저 켜는 말없는 LED — 안건 밖 발언 2개 + 이 초. 시점 설문 세 무리 중앙(문서/20 §7-9)
FREQ = {'적게': {'cand_s': 30, 'theta': 0.95, 'min_gap_s': 300, 'max_per_hour': 4, 'led_s': 13.5},
        '보통': {'cand_s': 20, 'theta': 0.90, 'min_gap_s': 180, 'max_per_hour': 6, 'led_s': 7.5},
        '자주': {'cand_s': 15, 'theta': 0.85, 'min_gap_s': 90, 'max_per_hour': 10, 'led_s': 4.0}}
LED_N = 2                                          # 12-07 D-136: 첫마디에는 안 켬(시점 설문 근거 1 — 딴소리 2~3번째 발언에서 눌렀다)
LED_OTHER = 0.8                                    # 12-07 E44 3차: 다른 안건 관련 확률이 이 이상인 발언은 LED 셈에서 뺌(다음 안건 얘기에 켜지지 않게, 분류기 전환 기준 SW_HI)
VOLUME = {'보통': {'tts_drive': 1.5, 'tts_peak': 0.8}, '크게': {'tts_drive': 2.5, 'tts_peak': 0.95}}
# 조용한 사람 화면 표시 (D-129, 문서/06 §3-2 소외 기준 — 말·불빛 없이 화면에만, 3명 이상일 때만)
QUIET_S = {'가정': 300}                            # 이만큼 말이 없으면 "N분째 말이 없어요" (가정 5분, 나머지 7분)
QUIET_S_DEFAULT = 420
LOW_AFTER_S, LOW_FRAC = 480, 0.5                   # 8분 지나서 발언이 고른 몫의 절반 아래면 "적게 말했어요"
SPOKE_S, SPOKE_GAP_S = 1.0, 1.0                    # 1초 넘게 이어 말해야 "말했다"로 친다(화자 판단이 잠깐 튀는 것 무시)
# 목표 시간 프리셋 (12-05): "몇 분 안에 끝내고 싶나요?" → 안건 하나에 남은 시간으로 개입 기준 초(cand_s)를 조이거나 푼다.
#   안건당 남은 시간 = (목표 − 지난 시간) ÷ 남은 안건 수(지금 안건 포함). 시작할 때와 안건이 바뀔 때마다 다시 잰다.
#   목표를 넘기면 끝까지 '빠듯'. 기준 초는 Qwen v0.2가 배우고 평가된 10~30초 안에서만 움직인다.
TARGETS = [15, 30, 45, 60, 90]                    # 분 (정하지 않음 = 지금처럼 빈도 값 그대로)
PACE_TIGHT_S, PACE_LOOSE_S = 300, 600              # 안건당 5분 미만 빠듯 / 10분 이상 여유
# 배수: E34 재생(12-05) — 12초는 짧은 덩어리에서 확신이 낮아 참음·놓침, 30초는 28초에 끝난 이탈을 놓침 → 판단 규칙대로 0.75 / 1.25 (보통 15·20·25초)
PACE_K = {'빠듯': 0.75, '보통': 1.0, '여유': 1.25}
CAND_MIN, CAND_MAX = 10, 30


def pace_of(per_s):
    if per_s is None:
        return None
    return '빠듯' if per_s < PACE_TIGHT_S else ('보통' if per_s < PACE_LOOSE_S else '여유')


def cand_of(base, pace):
    return base if not pace else int(min(CAND_MAX, max(CAND_MIN, base * PACE_K[pace])) + 0.5)   # 반올림(.5 올림, 화면 JS와 같게)
# 모임 종류마다 기본값 (문서/06 §3: 사내는 덜 끼어들고 위계에 조심, 기밀 기본 / 가족은 잡담이 흔해 더 허용)
DEFAULTS = {
    '가정':  {'freq': '보통', 'signal': 'voice', 'wait': 'interrupt', 'privacy': 'normal', 'speed': 1.3, 'volume': '크게'},
    '사내':  {'freq': '적게', 'signal': 'voice', 'wait': 'wait', 'privacy': 'confidential', 'speed': 1.2, 'volume': '보통'},
    '학생':  {'freq': '보통', 'signal': 'voice', 'wait': 'interrupt', 'privacy': 'normal', 'speed': 1.3, 'volume': '크게'},
    '교직원': {'freq': '적게', 'signal': 'voice', 'wait': 'wait', 'privacy': 'confidential', 'speed': 1.2, 'volume': '보통'},
}


def now_ms():
    return int(time.time() * 1000)


# ---- 회의 끝나고 받는 파일 (12-08, 사용자 "녹음 파일 + 텍스트 파일(결정사항 할일 포함) 제공") ----
# 회의록(글): 요청할 때마다 meeting.json + utts.jsonl로 새로 만든다 → 회의 끝 화면에서 카드를 확정·고친 것도 바로 들어간다.
# 녹음: 회의를 만들 때 '녹음 남기기'(record.audio, 참석자 동의)를 켠 회의만. board_live가 남긴 audio.pcm(16kHz 2채널)에서
#   받아쓰기에 쓰는 채널(board_live STT_CH = 1, 잡음 줄인 소리)만 골라 m4a(AAC 48kbps, 1시간 약 21MB)로. ffmpeg가 없으면 wav.
#   회의가 끝나면 뒤에서 만들고, 이 기능 전에 녹음한 회의는 기록을 열 때 만든다(회의 중에는 만들지 않는다).
# 두 파일 모두 이 기기 → 같은 와이파이의 휴대폰으로만 간다(PIN 필요, 바깥 서버로 보내지 않음).
AUDIO_CH = 1
AUDIO_FILES = (('recording.m4a', 'audio/mp4', 'm4a'), ('recording.wav', 'audio/wav', 'wav'))
AUDIO_JOBS, AUDIO_LOCK = set(), threading.Lock()


def hms(s):
    s = max(0, int(s))
    return f'{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}' if s >= 3600 else f'{s // 60:02d}:{s % 60:02d}'


def audio_file(d):
    for f, ctype, ext in AUDIO_FILES:
        p = os.path.join(d, f)
        if os.path.exists(p):
            return p, ctype, ext
    return None


def audio_state(d):
    """None(녹음 안 함) · 'making' · 'ready' · 'raw'(원본만 있고 아직 안 만듦)."""
    if audio_file(d):
        return 'ready'
    with AUDIO_LOCK:
        if d in AUDIO_JOBS:
            return 'making'
    p = os.path.join(d, 'audio.pcm')
    return 'raw' if os.path.exists(p) and os.path.getsize(p) >= 64000 else None     # 1초(16kHz × 2채널 × 2바이트) 미만은 없는 것으로


def make_audio(d):
    with AUDIO_LOCK:
        if d in AUDIO_JOBS or audio_file(d):
            return
        AUDIO_JOBS.add(d)
    src, tmp = os.path.join(d, 'audio.pcm'), os.path.join(d, 'recording.part')
    try:
        if shutil.which('ffmpeg'):
            r = subprocess.run(['nice', '-n', '15', 'ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                                '-f', 's16le', '-ar', '16000', '-ac', '2', '-i', src, '-af', f'pan=mono|c0=c{AUDIO_CH}',
                                '-c:a', 'aac', '-b:a', '48k', '-movflags', '+faststart', '-f', 'mp4', tmp],
                               capture_output=True, timeout=1800)
            if r.returncode == 0 and os.path.getsize(tmp) > 0:
                os.replace(tmp, os.path.join(d, 'recording.m4a'))
                return
            sys.stderr.write(f'[서비스] 녹음 m4a 실패 → wav로: {r.stderr.decode(errors="replace")[-200:]}\n')
        import array, wave
        with open(src, 'rb') as f, wave.open(tmp, 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            while True:
                b = f.read(1 << 20)                                     # 4바이트(2채널 한 칸)의 배수
                if not b:
                    break
                x = array.array('h', b[:len(b) // 4 * 4])
                w.writeframes(x[AUDIO_CH::2].tobytes())
        os.replace(tmp, os.path.join(d, 'recording.wav'))
    except Exception as e:                                              # noqa: BLE001
        sys.stderr.write(f'[서비스] 녹음 파일을 못 만듦: {type(e).__name__}: {e}\n')
    finally:
        with AUDIO_LOCK:
            AUDIO_JOBS.discard(d)


def load_utts(d):
    out, p = [], os.path.join(d, 'utts.jsonl')
    if os.path.exists(p):
        for l in open(p, encoding='utf-8', errors='replace'):
            try:
                u = json.loads(l)
            except ValueError:
                continue
            if u.get('ev') == 'utt' and isinstance(u.get('end_ms'), (int, float)):
                out.append(u)
    return out


def minutes_text(j, utts, d=None):
    """회의록 글. 결정사항 · 할 일은 사람이 확정한 카드만(D-131) — 확인 안 한 후보는 개수만 적는다."""
    s, cfg = j.get('summary') or {}, j.get('cfg') or {}
    names = [x.get('name') for x in s.get('share') or []] or [str(n) for n in cfg.get('participants') or []]
    nm = lambda i: names[i] if isinstance(i, int) and 0 <= i < len(names) else ('등록 안 된 자리' if i == -1 else '누군지 모름')
    who = lambda c: f"{nm(c.get('spk'))} 말 → {nm(c.get('by'))} 동의" if c.get('by') is not None and c.get('by') != c.get('spk') else nm(c.get('spk'))
    L = [f"회의록 — {j.get('title') or '회의'}", '',
         f"날짜: {j.get('start') or ''}",
         f"모임: {cfg.get('kind') or ''} · 참석 {len(names)}명 ({', '.join(names)})"]
    if s.get('minutes') is not None:
        L.append(f"회의 시간: {s['minutes']}분 · 받아쓴 발언 {s.get('utterances', len(utts))}개")
    if j.get('state') != 'done':
        L.append('※ 중간에 끊긴 회의예요. 정리(안건별 시간 · 결정사항)가 없을 수 있어요.')
    L += ['※ 회의 비서가 이 기기에서 받아쓴 기록이에요. 받아쓰기 글자가 틀릴 수 있어요.',
          '※ 받아쓴 회의 내용이 들어 있어요. 참석자 동의 없이 다른 사람에게 보내지 마세요.', '']
    L.append('■ 안건')
    ags = s.get('agendas') or [{'title': a.get('title')} for a in cfg.get('agendas') or []]
    for i, a in enumerate(ags, 1):
        L.append(f"{i}. {a.get('title')}" + (f" — {a['minutes']}분" if a.get('minutes') is not None else '')
                 + (' (회의 중 추가)' if a.get('added_min') is not None else ''))
        if a.get('decision'):
            L.append(f"   정한 것: {a['decision']}")
    cards = s.get('cards')
    if cards is not None:
        ok = sorted([c for c in cards if c.get('state') in ('ok', 'agenda')], key=lambda c: (c.get('agenda') or 0, c.get('id') or 0))
        todo = lambda c: c.get('kind_txt') in ('할 일', '부탁')
        for head, pick, none in (('■ 결정사항', lambda c: not todo(c), '확정한 결정이 없어요'), ('■ 할 일', todo, '확정한 할 일이 없어요')):
            L += ['', head]
            got = [c for c in ok if pick(c)]
            for c in got:
                ag = c.get('title') or f"안건 {c.get('agenda')}"
                body = c.get('text') if c.get('state') == 'ok' and (c.get('text') or '').strip() else f"(정함 — 내용은 안 적었어요) 들린 말: “{c.get('heard') or ''}”"
                L.append(f"- [{ag}] {body}  ({who(c)} · {hms(c.get('el') or 0)})")
            if not got:
                L.append(f'  {none}')
        nc = sum(c.get('state') == 'cand' for c in cards)
        if nc:
            L.append(f'  ※ 확인 안 한 결정 후보 {nc}개는 넣지 않았어요 (회의 기록 화면에서 확정하면 다음에 받을 때 들어가요).')
    if s.get('interventions') is not None:
        L += ['', '■ 진행 보조가 한 말']
        for x in s['interventions']:
            L.append(f"- {x.get('min')}분 · {'중간 정리' if x.get('kind') == 'summary' else '안건 밖 얘기'} · {(x.get('text') or '').replace(chr(10), ' ')}")
        if not s['interventions']:
            L.append('  이번 회의에서는 개입하지 않았어요')
    if s.get('share'):
        L += ['', '■ 발언 비율']
        for x in s['share']:
            L.append(f"- {x.get('name')} {x.get('pct')}% ({hms(x.get('sec') or 0)})")
    base = j.get('el_base_ms')
    before = [u for u in utts if base is not None and u['end_ms'] < base]
    body = [u for u in utts if base is None or u['end_ms'] >= base]
    t0 = base if base is not None else (body[0]['end_ms'] if body else 0)
    L += ['', '■ 받아쓰기 (시각 = 회의 시작부터)']
    if d and base is not None and os.path.exists(os.path.join(d, 'audio.json')):
        try:
            a0 = json.load(open(os.path.join(d, 'audio.json')))['start_ms']
            L.append(f'  녹음 파일에서는 {hms((base - a0) / 1000)} 지점이 회의 시작이에요 (녹음은 자리 등록 때부터).')
        except Exception:                                               # noqa: BLE001
            pass
    if before:
        L.append(f'  회의 시작 전(자리 등록) 발언 {len(before)}개는 뺐어요.')
    for u in body:
        L.append(f"[{hms(((u.get('start_ms') or u['end_ms']) - t0) / 1000)}] {nm(u.get('spk'))}: {(u.get('text') or '').strip()}")
    if not body:
        L.append('  받아쓴 발언이 없어요')
    return '﻿' + '\n'.join(L) + '\n'                              # BOM: 윈도 메모장에서도 한글이 안 깨지게


class Store:
    """세션·프리셋·설정 파일 자리."""

    def __init__(self, root):
        self.sess = os.path.join(root, '세션')
        self.svc = os.path.join(root, '서비스')
        os.makedirs(self.sess, exist_ok=True); os.makedirs(self.svc, exist_ok=True)
        sf = os.path.join(self.svc, 'settings.json')
        if not os.path.exists(sf):
            json.dump({'pin': f'{random.randint(0, 9999):04d}'}, open(sf, 'w'))
            os.chmod(sf, 0o600)
        self.settings = json.load(open(sf))

    def presets(self):
        f = os.path.join(self.svc, 'presets.json')
        return json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {}

    def save_preset(self, name, cfg):
        p = self.presets(); p[name] = cfg
        json.dump(p, open(os.path.join(self.svc, 'presets.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    def delete_preset(self, name):
        p = self.presets(); p.pop(name, None)
        json.dump(p, open(os.path.join(self.svc, 'presets.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    def history(self):
        out = []
        for d in sorted(os.listdir(self.sess), reverse=True):
            m = os.path.join(self.sess, d, 'meeting.json')
            if d.startswith('meet_') and os.path.exists(m):
                j = json.load(open(m, encoding='utf-8'))
                out.append({'id': d, 'title': j.get('title'), 'kind': j['cfg'].get('kind'), 'start': j.get('start'),
                            'minutes': (j.get('summary') or {}).get('minutes'), 'n': len((j.get('cfg') or {}).get('participants') or []),
                            'state': j.get('state')})
        return out[:30]

    def dir_of(self, mid):                                             # 12-08 회의록 · 녹음 받기
        d = os.path.join(self.sess, mid or '')
        return d if re.fullmatch(r'meet_[0-9_]+', mid or '') and os.path.isdir(d) else None

    def meeting(self, mid):
        if not re.fullmatch(r'meet_[0-9_]+', mid or ''):
            return None
        m = os.path.join(self.sess, mid, 'meeting.json')
        return json.load(open(m, encoding='utf-8')) if os.path.exists(m) else None


def agenda_arg(agendas):
    """[{title, kw, desc}] → facilitator 입력 "제목 (키워드, …) — 설명|…" ('|'·줄바꿈은 지운다)."""
    clean = lambda x: re.sub(r'[|\n\r]', ' ', str(x or '')).strip()
    out = []
    for a in agendas:
        t = clean(a.get('title'))
        if not t:
            continue
        kw = [clean(k) for k in (a.get('kw') or []) if clean(k)]
        s = t + (f" ({', '.join(kw)})" if kw else '') + (f" — {clean(a.get('desc'))}" if clean(a.get('desc')) else '')
        out.append(s)
    return '|'.join(out)


MAX_AGENDAS_LIVE = 8                                                    # 12-08 회의 중 추가까지 합친 안건 수 상한 (만들 때 6개 + 2) — 분류기는 안건당 약 13ms


def clean_agenda(arg):
    """12-08 회의 중 안건 추가: 화면 입력 → {title, kw, desc}. facilitator.parse_agenda가 같은 제목으로 읽게
    제목·키워드에서 괄호·'—'·': '를 지운다 (그대로 두면 제목이 키워드·설명으로 잘린다)."""
    c = lambda x, n: re.sub(r'\s+', ' ', re.sub(r'[|\n\r()]|\s[—–-]\s|:\s|:$', ' ', str(x or ''))).strip()[:n]
    kw = arg.get('kw') or []
    if isinstance(kw, str):
        kw = kw.split(',')
    return {'title': c(arg.get('title'), 40), 'kw': [k for k in (c(x, 20).replace(',', ' ') for x in kw) if k][:6],
            'desc': re.sub(r'[|\n\r]', ' ', str(arg.get('desc') or '')).strip()[:80]}


SEAT_TOL, SEAT_NEAR = 25.0, 45.0                    # 12-08 board_live Diarizer tol(이 안이면 그 자리) · CAM_NEAR(이 안의 두 자리는 카메라 입 움직임으로 가름)


def seat_gap(reg, i, deg):
    """자리 i가 deg로 등록될 때 가장 가까운 다른 자리 (j, 각도 차) — 없으면 (None, None)."""
    best = (None, None)
    for j, d in reg.items():
        if int(j) == i or d is None:
            continue
        g = abs((float(deg) - float(d) + 180) % 360 - 180)
        if best[1] is None or g < best[1]:
            best = (int(j), round(g))
    return best


def voice_of(cfg):
    """12-07 (사용자 \"민상 목소리로 바꿔줘\"): 목소리는 Typecast 「민상」. 기밀 회의는 틀 문장(안건 제목)도 밖으로 안 보내고 보드 VITS."""
    return 'vits' if cfg.get('privacy') == 'confidential' else 'minsang'


def fac_cfg(cfg):
    f = FREQ.get(cfg.get('freq'), FREQ['보통'])
    v = VOLUME.get(cfg.get('volume'), VOLUME['크게'])
    return {'theta': f['theta'], 'min_gap_s': f['min_gap_s'], 'max_per_hour': f['max_per_hour'], 'led_s': f['led_s'], 'led_n': LED_N, 'led_other': LED_OTHER,
            'wait': 'wait' if cfg.get('wait') == 'wait' else 'interrupt', 'give_up_s': 15,
            'tts_speed': max(0.8, min(1.6, float(cfg.get('speed') or 1.3))), **v,
            'signal': cfg.get('signal') if cfg.get('signal') in ('voice', 'led', 'screen') else 'voice',
            'privacy': 'confidential' if cfg.get('privacy') == 'confidential' else 'normal', 'freq': cfg.get('freq'),
            'voice': voice_of(cfg), 'wait_begin': True}                 # 12-07 D-133: '회의 시작' 전 발언은 진행 판단 안 함


class Meeting:
    """한 회의: board_live(또는 가짜 보드)를 띄우고 이벤트를 모아 화면들에 보낸다."""

    def __init__(self, store, cfg, fake=None, fake_speed=1.0):
        self.store, self.cfg = store, cfg
        self.names = [re.sub(r'[,\n]', ' ', n).strip() or f'참석자 {i + 1}' for i, n in enumerate(cfg.get('participants') or [])] or ['참석자 1', '참석자 2']
        self.agendas = [a['title'].strip() for a in cfg.get('agendas', []) if a.get('title', '').strip()]
        self.id = 'meet_' + datetime.now().strftime('%Y%m%d_%H%M%S')
        self.dir = os.path.join(store.sess, self.id)
        self.state, self.t0, self.t_end = 'preparing', now_ms(), None
        self.ready = {'fac': False, 'tts': cfg.get('signal', 'voice') != 'voice', 'cam': False}
        self.subs, self.lock = [], threading.Lock()
        self.share = [0.0] * len(self.names)
        self._quiet_reset()
        self.cur_spk, self.agenda, self.run_s, self.last_live = None, 1, 0.0, 0.0
        self.cur_unk, self.cur_doa, self.doa_t = False, None, 0.0      # 12-08 화자 분리 확인: 등록 안 된 방향 · 마지막 말소리 방향
        self.agenda_ms, self.last_cls_end = {}, None
        self.utts, self.cls_at, self.interventions, self.reg = [], [], [], {}
        self.seat_warn, self.seat_fixes = None, []                      # 12-08: 카메라 얼굴 위치로 본 자리 방향 문제 · 고친 기록
        self.leds = []                                                  # 12-07 D-136: 이른 LED를 켠 때(ms)
        self.added = {}                                                 # 12-08 회의 중 추가한 안건 제목 → 추가한 때(분)
        self.pending_say, self.muted, self.errors, self.jpeg = None, False, [], None
        self.cards, self.card_lock = (DC.Cards() if DC else None), threading.Lock()    # 결정 후보 카드 (D-131)
        self.fcfg = fac_cfg(cfg)
        self.base_cand = FREQ.get(cfg.get('freq'), FREQ['보통'])['cand_s']
        self.target = int(cfg['target_min']) * 60 if cfg.get('target_min') else None
        self.pace, self.pace_agenda, self.pace_log = None, 1, []
        self.pace = pace_of(self.target / max(1, len(self.agendas))) if self.target else None
        self.cand_s = cand_of(self.base_cand, self.pace)                # 보드는 이 값으로 띄운다 (안건 1, 아직 0분)
        self.proc = self.vproc = None
        self.lockf = None
        os.makedirs(self.dir, exist_ok=True)
        self.title = cfg.get('title') or (self.agendas[0] if self.agendas else '회의')
        self._save_meta()
        if fake:
            self.board = FakeBoard(self, fake, fake_speed)
        else:
            self._start_board()

    # ---- 시작 ----
    def _start_board(self):
        self.lockf = open(LOCK, 'a')
        try:
            fcntl.flock(self.lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lockf.close(); self.lockf = None
            raise RuntimeError('보드를 다른 작업이 쓰는 중이에요. 잠시 뒤 다시 시도해 주세요.')
        rec = self.cfg.get('record') or {}
        out_live = (f'-map 0:v -vf fps=8,scale={VW}:{VH} -c:v mjpeg -q:v 6 '
                    f'-f tee "[f=mjpeg]pipe:1|[f=mjpeg:onfail=ignore]udp://127.0.0.1:{CAM_PORT}?pkt_size=1316"')
        if rec.get('video'):
            v = (f'exec taskset -c 0-3 ffmpeg -hide_banner -loglevel error -nostdin -f v4l2 -input_format mjpeg '
                 f'-video_size 1920x1080 -framerate 15 -timestamps mono2abs -thread_queue_size 512 -i {CAM} '
                 f'-map 0:v -c:v copy -copyts -f matroska {self.dir}/video.mkv {out_live}')
        else:
            v = (f'exec taskset -c 0-3 ffmpeg -hide_banner -loglevel error -nostdin -f v4l2 -input_format mjpeg '
                 f'-video_size 1280x720 -framerate 10 -i {CAM} {out_live}')
        self.vproc = subprocess.Popen(['bash', '-c', v], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
        threading.Thread(target=self._video, daemon=True).start()
        args = [PY, '-u', os.path.join(HERE, 'board_live.py'), '--save', self.id, '--agenda', agenda_arg(self.cfg['agendas']),
                '--kind', self.cfg.get('kind') or '회의', '--cand-s', str(self.cand_s),
                '--fac-cfg', json.dumps(self.fcfg, ensure_ascii=False)]
        if rec.get('audio'):
            args.append('--save-audio')
        if self.fcfg['signal'] != 'voice':
            args.append('--no-tts')
        self.proc = subprocess.Popen(args, cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     start_new_session=True)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._err, daemon=True).start()
        self.send(f'names {",".join(self.names)}')

    def _video(self):
        buf, p = b'', self.vproc
        while True:
            chunk = p.stdout.read(65536)
            if not chunk:
                return
            buf += chunk
            while True:
                a = buf.find(b'\xff\xd8')
                b = buf.find(b'\xff\xd9', a + 2)
                if a < 0 or b < 0:
                    break
                self.jpeg, buf = buf[a:b + 2], buf[b + 2:]

    def _read(self):
        for line in self.proc.stdout:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            self.on_line(e)
        self.on_line({'ev': 'done'})

    def _err(self):
        for line in self.proc.stderr:
            t = line.decode(errors='replace').strip()
            if any(k in t for k in ('Traceback', 'Error', '[보드]')) and 'rpcmem' not in t:
                self.errors.append(t[:200]); self.errors = self.errors[-20:]

    def send(self, cmd):
        if hasattr(self, 'board'):
            self.board.command(cmd); return
        try:
            self.proc.stdin.write((cmd + '\n').encode()); self.proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError, AttributeError):
            pass

    # ---- 보드 출력 → 상태 ----
    def on_line(self, e):
        k = e.get('ev')
        if k is None:                                                   # 20ms 칸: 누가 말하는지
            s = e.get('spk')
            if isinstance(s, int) and 0 <= s < len(self.share):
                self.share[s] += 0.02
            self.cur_spk = s if isinstance(s, int) and s >= 0 else None
            self.cur_unk = s == -1
            if s is not None and isinstance(e.get('doa'), (int, float)):
                self.cur_doa, self.doa_t = e['doa'], time.monotonic()
            if self.state == 'running':
                self._quiet_tick(s, e.get('t_ms'))
                if self.target and self.pace != '빠듯' and self.el >= self.target:
                    self._pace_check('over')                            # 목표 시간을 넘김 → 끝까지 빠듯
            if time.monotonic() - self.last_live > 0.5:
                self.last_live = time.monotonic()
                doa = round(self.cur_doa) if self.cur_doa is not None and time.monotonic() - self.doa_t < 1.0 and (self.cur_spk is not None or self.cur_unk) else None
                self.push({'type': 'live', 'share': [round(x, 1) for x in self.share], 'cur': self.cur_spk, 'unk': self.cur_unk, 'doa': doa,
                           'run_s': self.run_s, **self._pace_view(), **self._quiet_view()})
            return
        if k == 'utt':
            self.utts.append({'start_ms': e.get('start_ms'), 'end_ms': e['end_ms'], 'spk': e.get('spk'), 'text': e.get('text', '')})
            self.push({'type': 'utt', 'spk': e.get('spk'), 'text': e.get('text', '')[:120]})
            if self.cards is not None and self.state == 'running':     # 회의 시작 뒤 발언만 (자리 등록 때 말은 빼고)
                cur = self._clamp(self.agenda)
                try:
                    with self.card_lock:
                        r = self.cards.add(e.get('text', ''), e.get('spk'), cur, self.el, self.agendas[cur - 1] if self.agendas else '')
                    if r:
                        self.push({'type': 'card', 'card': self._card_view(r[1]), 'merge': r[0] == 'merge'})
                except Exception as ex:                                 # noqa: BLE001 — 카드 때문에 회의가 멈추면 안 된다
                    self.errors.append(f'결정 후보: {type(ex).__name__}: {ex}'[:200])
        elif k == 'reg':
            j, gap = seat_gap(self.reg, e['i'], e['deg'])                # 12-08: 다른 자리와 방향이 겹치면 화면에 알린다
            self.reg[e['i']] = e['deg']
            self.seat_warn = None                                       # 바로 뒤에 보드가 카메라로 다시 본 결과(seat_fix·seat_warn)를 보낸다
            self.push({'type': 'reg', 'i': e['i'], 'ok': True, 'deg': round(e['deg'], 1), 'near': j, 'gap': gap})
        elif k == 'reg_fail':
            self.push({'type': 'reg', 'i': e['i'], 'ok': False})
        elif k == 'seat_fix':                                           # 12-08: 마이크 방향이 카메라 얼굴 위치와 안 맞아 보드가 고침
            self.reg[e['i']] = e['deg']
            self.seat_fixes.append({'i': e['i'], 'from': e.get('from'), 'deg': e['deg'], 'state': self.state})
            self._save_meta()
            self.push({'type': 'seat_fix', 'i': e['i'], 'from': e.get('from'), 'deg': e['deg'], 'state': self.state})
        elif k == 'seat_warn':
            self.seat_warn = {'i': e.get('i', []), 'why': e.get('why')}
            self.push({'type': 'seat_warn', **self.seat_warn})
        elif k == 'fac_ready':
            self.ready['fac'] = True; self._ready_check()
        elif k == 'fac_tts_ready':
            self.ready['tts'] = True; self._ready_check()
        elif k == 'cam_ready':
            self.ready['cam'] = True; self._ready_check()
        elif k == 'fac_cls':
            if self.last_cls_end is not None:
                self.agenda_ms[self.agenda] = self.agenda_ms.get(self.agenda, 0) + min(60000, max(0, e['end_ms'] - self.last_cls_end))
            self.last_cls_end = e['end_ms']
            self.agenda, self.run_s = self._clamp(e['cur']), e.get('run_s', 0.0)
            self.cls_at.append((e['end_ms'], self.agenda))
            if self.state == 'running' and self.agenda != self.pace_agenda:
                self._pace_check('switch')
        elif k == 'fac_switch':
            self.agenda = self._clamp(e['agenda'])
            self.push({'type': 'agenda', 'cur': self.agenda, 'by': e.get('by')})
            if self.state == 'running' and self.agenda != self.pace_agenda:
                self._pace_check('switch')                              # 안건이 바뀜 → 남은 시간·안건으로 다시 잰다
        elif k == 'fac_cand':
            self.cand_ok = e.get('cand_s')                              # 진행 보조가 실제로 받은 값 (확인용)
        elif k == 'fac_agenda':
            self.fac_agendas = e.get('agendas')                         # 12-08 진행 보조가 실제로 받은 안건 목록 (확인용)
        elif k == 'fac_say':
            self.pending_say = {'text': e['text'], 'voice': e.get('voice') or [e['text']], 'kind': e.get('kind') or ('test' if e.get('test') else 'drift'),
                                'at': now_ms(), 'agenda': e.get('agenda'), 'shown': False}
        elif k in ('fac_play', 'fac_when') or (k == 'fac_tts' and e.get('skipped')):
            p = self.pending_say
            if p and not p['shown'] and e.get('text') in p['voice']:
                p['shown'] = True
                how = 'skipped' if k == 'fac_tts' else e.get('how')
                it = {'t': now_ms(), 'text': p['text'], 'kind': p['kind'], 'how': how, 'spoken': k == 'fac_play'}
                if p['kind'] != 'test':
                    self.interventions.append(it)
                self.push({'type': 'say'} | it)
        elif k == 'fac_led':
            self.leds.append(now_ms())                                  # 12-07 D-136: 회의 기록에 이른 LED 때만 남긴다(화면 표시는 없음)
        elif k == 'fac_mute':
            self.muted = bool(e.get('on')); self.push({'type': 'mute', 'on': self.muted})
        elif k in ('fac_err', 'stt_err'):
            self.errors.append(e.get('msg', '')[:200]); self.push({'type': 'error', 'msg': e.get('msg', '')[:200]})
        elif k == 'done':
            self._finish()

    # ---- 조용한 사람 (D-129): 회의 시간은 보드 칸의 시각(t_ms)으로 센다 — 가짜 보드를 빨리 돌리거나
    #      말소리 칸만 흘려도(조용한 구간 칸 없음) 실제 회의 시간과 같게 ----
    def _quiet_reset(self):
        n = len(self.names)
        self.el, self.el_base = 0.0, None                               # 회의 시작 뒤 흐른 시간(초), 첫 칸 시각
        self.run, self.seen = [0.0] * n, [-1e9] * n                     # 이어 말한 길이 / 마지막으로 그 사람 칸이 온 때
        self.last_talk = [0.0] * n                                      # 마지막으로 말한 때(시작 = 0초)
        self.quiet_max = [0.0] * n                                      # 가장 길게 말이 없던 시간
        self.flag_at = [None] * n                                       # 처음 화면에 표시된 때(초)

    def _quiet_tick(self, s, t_ms=None):
        if isinstance(t_ms, (int, float)):
            if self.el_base is None:
                self.el_base = t_ms
            self.el = max(self.el, (t_ms - self.el_base) / 1000)
        else:
            self.el += 0.02
        if isinstance(s, int) and 0 <= s < len(self.names):
            if self.el - self.seen[s] > SPOKE_GAP_S:                    # 1초 넘게 끊겼으면 새로 센다
                self.run[s] = 0.0
            self.run[s] += 0.02; self.seen[s] = self.el
            if self.run[s] >= SPOKE_S:
                self.quiet_max[s] = max(self.quiet_max[s], self.el - self.last_talk[s])
                self.last_talk[s] = self.el

    def _quiet_flags(self):
        n = len(self.names)
        if n < 3 or self.state != 'running':                            # 소외는 3명 이상에서만 (D-125)
            return [''] * n
        lim, tot, out = QUIET_S.get(self.cfg.get('kind'), QUIET_S_DEFAULT), sum(self.share) or 1.0, []
        for i in range(n):
            if self.el - self.last_talk[i] >= lim:
                f = 'quiet'
            elif self.el >= LOW_AFTER_S and self.share[i] / tot < LOW_FRAC / n:
                f = 'low'
            else:
                f = ''
            if f and self.flag_at[i] is None:
                self.flag_at[i] = self.el
            out.append(f)
        return out

    def _quiet_view(self):
        return {'el': round(self.el), 'quiet': [round(self.el - t) for t in self.last_talk], 'flag': self._quiet_flags()}

    # ---- 목표 시간 프리셋 (12-05) ----
    def _pace_view(self):
        if not self.target:
            return {'cand_s': self.cand_s, 'pace': None}
        n_left = max(1, len(self.agendas)) - self._clamp(self.agenda) + 1
        return {'cand_s': self.cand_s, 'pace': self.pace, 'target_s': self.target,
                'left_s': round(self.target - self.el), 'n_left': n_left}

    def _pace_check(self, why):
        """시작·안건 바뀜·목표 넘김 때만 다시 잰다. 기준 초가 바뀌면 진행 보조에 알린다 (다음 판단부터 적용)."""
        if not self.target:
            return
        cur = self._clamp(self.agenda)
        n_left = max(1, len(self.agendas)) - cur + 1
        left = self.target - self.el
        pace = '빠듯' if left <= 0 else pace_of(left / n_left)
        cand = cand_of(self.base_cand, pace)
        self.pace_agenda = cur
        if why != 'begin' and pace == self.pace and cand == self.cand_s:
            return
        if cand != self.cand_s:
            self.send(f'fac_cand {cand}')
        self.pace, self.cand_s = pace, cand
        self.pace_log.append({'min': round(self.el / 60, 1), 'why': why, 'agenda': cur, 'left_min': round(left / 60, 1),
                              'n_left': n_left, 'pace': pace, 'cand_s': cand})
        self.push({'type': 'pace', **self._pace_view(), 'why': why})

    def _clamp(self, k):
        try:
            return min(max(int(k), 1), max(1, len(self.agendas)))
        except (TypeError, ValueError):
            return 1

    def _ready_check(self):
        # 진행 보조(분류기·Qwen)가 준비되면 자리 등록 단계로. 목소리 미리 합성(약 1분)·카메라는 그 사이 마저 준비된다
        if self.state == 'preparing' and self.ready['fac']:
            self.state = 'setup'
        self.push({'type': 'ready', 'ready': self.ready, 'state': self.state})

    # ---- 화면에서 온 명령 ----
    def command(self, cmd, arg=None):
        if cmd == 'reg' and isinstance(arg, int) and 0 <= arg < len(self.names):
            self.send(f'reg {arg}')
        elif cmd == 'camseat' and isinstance(arg, dict):
            i, deg = int(arg['i']), float(arg['deg']) % 360
            if 0 <= i < len(self.names):
                self.seat_warn = None
                self.send(f'camseat {i} {deg:.1f}')
        elif cmd == 'begin':                                            # 자리 등록 끝 → 회의 시작
            self.state = 'running'; self.t_run = now_ms()
            self.send('reset')                                          # 발언 통계는 지금부터
            self.send('fac_begin')                                      # 12-07 D-133: 진행 판단도 지금부터 (자리 등록 중 잡담에 주황 LED가 켜졌다)
            self.share = [0.0] * len(self.names)
            self._quiet_reset()
            self._pace_check('begin')                                   # 목표 시간 ÷ 안건 수로 첫 기준 초 (기록용, 값은 띄울 때와 같다)
            self.push({'type': 'state', 'state': self.state})
        elif cmd == 'next':
            self.send('next_agenda')
        elif cmd == 'add_agenda' and isinstance(arg, dict):            # 12-08 회의 중 안건 추가 (맨 뒤)
            self._add_agenda(arg)
        elif cmd == 'card' and isinstance(arg, dict) and self.cards is not None:   # 결정 후보 확정·안건만·지우기·되돌리기 (회의 끝 화면에서도)
            try:
                cid = int(arg.get('id'))
            except (TypeError, ValueError):
                return
            with self.card_lock:
                c = self.cards.act(cid, str(arg.get('act')), arg.get('text'))
            if c:
                if self.state == 'done' and getattr(self, 'summary', None):
                    self.summary['cards'] = self._cards_out()
                    self._save_meta()
                self.push({'type': 'card', 'card': self._card_view(c), 'act': True})
        elif cmd == 'test':
            self.send('say_test')
        elif cmd == 'mute':
            self.send(f'fac_mute {1 if arg else 0}')
        elif cmd == 'end':
            if self.state in ('ending', 'done'):
                return
            self.state = 'ending'; self.push({'type': 'state', 'state': 'ending'})
            self.send('end')
            threading.Thread(target=self._end_watch, daemon=True).start()

    def _add_agenda(self, arg):
        """12-08 (사용자 "회의진행중에도 새안건을 등록하고 싶을 때 등록할 수 있는 기능"): 맨 뒤에 붙인다.
        지금 안건은 그대로 — '다음 안건' 버튼·전환 말·분류기(안 다룬 안건으로만)로 넘어간다. 틀린 입력은 화면에 글로 알린다."""
        if self.state not in ('preparing', 'setup', 'running'):
            raise RuntimeError('회의가 끝나서 안건을 더할 수 없어요.')
        a = clean_agenda(arg)
        if not a['title']:
            raise RuntimeError('안건 제목을 넣어 주세요.')
        if a['title'] in self.agendas:
            raise RuntimeError('같은 제목의 안건이 이미 있어요.')
        if len(self.agendas) >= MAX_AGENDAS_LIVE:
            raise RuntimeError(f'안건은 {MAX_AGENDAS_LIVE}개까지 넣을 수 있어요.')
        self.cfg['agendas'] = list(self.cfg.get('agendas') or []) + [a]
        self.agendas.append(a['title'])
        self.added[a['title']] = round(self.el / 60, 1) if self.state == 'running' else 0.0
        self._save_meta()
        self.send('add_agenda ' + agenda_arg([a]))
        self.push({'type': 'agendas', 'agendas': self.agendas, 'cur': self._clamp(self.agenda), 'added': a['title']})
        if self.state == 'running':
            self._pace_check('add')                                     # 남은 안건이 늘었다 → 목표 시간이 있으면 기준 초를 다시 잰다

    def _end_watch(self):
        t = time.monotonic()
        while self.state == 'ending' and time.monotonic() - t < 150:   # 남은 받아쓰기가 끝날 때까지(board_live 'done')
            time.sleep(0.5)
        if self.state == 'ending':
            self._finish()

    def _finish(self):
        if self.state == 'done':
            return
        self.state, self.t_end = 'done', now_ms()
        for p in (self.vproc, self.proc):
            try:
                if p and p.poll() is None:
                    p.terminate(); p.wait(10)
            except Exception:
                pass
        if self.lockf:
            try:
                fcntl.flock(self.lockf, fcntl.LOCK_UN); self.lockf.close()
            except Exception:
                pass
            self.lockf = None
        self.summary = self._summary()
        self._save_meta()
        self.push({'type': 'state', 'state': 'done', 'summary': self.summary, 'id': self.id})
        try:                                                            # 12-08 회의록 · 녹음 받기
            up = os.path.join(self.dir, 'utts.jsonl')
            if not os.path.exists(up) and self.utts:                    # 가짜 보드처럼 board_live가 안 남겼으면 서비스가 남긴다(회의록 받아쓰기용)
                with open(up, 'w', encoding='utf-8') as f:
                    for u in self.utts:
                        f.write(json.dumps({'ev': 'utt', **u}, ensure_ascii=False) + '\n')
            if audio_state(self.dir) == 'raw':
                threading.Thread(target=make_audio, args=(self.dir,), daemon=True).start()
        except Exception as e:                                          # noqa: BLE001
            sys.stderr.write(f'[서비스] 회의 끝 파일: {type(e).__name__}: {e}\n')

    def _summary(self):
        t_start = getattr(self, 't_run', self.t0)
        tot = sum(self.share) or 1.0
        dec = {}
        if self.cards is None:                                          # 카드가 없을 때만 예전처럼 규칙으로 고른 결정 (D-131: 보고서엔 사람이 확정한 것만)
            try:
                import mid_summary as MS
                for i, title in enumerate(self.agendas, 1):
                    texts = [u['text'] for u in self.utts if self._agenda_at(u['end_ms']) == i]
                    d = MS.find_decision(texts)
                    if d:
                        dec[i] = d[1]
            except Exception:
                pass
        return {
            'minutes': round(((self.t_end or now_ms()) - t_start) / 60000, 1),
            'agendas': [{'title': t, 'minutes': round(self.agenda_ms.get(i, 0) / 60000, 1), 'decision': dec.get(i), 'added_min': self.added.get(t)}
                        for i, t in enumerate(self.agendas, 1)],          # added_min: 회의 중 추가한 안건 (12-08)
            'share': [{'name': n, 'pct': round(100 * s / tot), 'sec': round(s),
                       'quiet_max_min': round(max(self.quiet_max[i], self.el - self.last_talk[i]) / 60, 1),   # 가장 길게 말이 없던 시간
                       'flag_min': None if self.flag_at[i] is None else round(self.flag_at[i] / 60, 1)}       # 회의 중 화면에 처음 표시된 때
                      for i, (n, s) in enumerate(zip(self.names, self.share))],
            'interventions': [{'min': round((x['t'] - t_start) / 60000, 1), 'text': x['text'], 'kind': x['kind'], 'how': x['how'], 'spoken': x['spoken']}
                              for x in self.interventions],
            'led_min': [round((t - t_start) / 60000, 1) for t in self.leds],   # 12-07 D-136: 이른 LED를 켠 때(분)
            'utterances': len(self.utts),
            'target_min': self.target // 60 if self.target else None,
            'base_cand_s': self.base_cand,
            'pace_log': self.pace_log,                                  # 언제 기준 초가 바뀌었나 (목표 시간 프리셋)
            'cards': self._cards_out(),                                 # 결정 후보 카드 (확정한 것만 결정으로 보여 준다, D-131)
        }

    def _card_view(self, c):
        keys = ('id', 'kind_txt', 'agenda', 'title', 'spk', 'by', 'el', 'heard', 'nums', 'broken', 'state', 'text', 'seen')
        return {k: c.get(k) for k in keys}

    def _cards_out(self):
        if self.cards is None:
            return None
        with self.card_lock:
            return [self._card_view(c) for c in self.cards.cards]

    def _agenda_at(self, end_ms):
        cur = 1
        for t, c in self.cls_at:
            if t <= end_ms:
                cur = c
            else:
                break
        return cur

    def _save_meta(self):
        j = {'id': self.id, 'title': self.title, 'cfg': self.cfg, 'fac_cfg': self.fcfg, 'start': datetime.fromtimestamp(self.t0 / 1000).strftime('%Y-%m-%d %H:%M'),
             'state': self.state, 'summary': getattr(self, 'summary', None), 'seat_fixes': self.seat_fixes,
             'el_base_ms': self.el_base if self.state in ('running', 'ending', 'done') else None}   # 12-08: 회의 시작 시각(소리 시계) — 회의록 받아쓰기 시각의 0
        json.dump(j, open(os.path.join(self.dir, 'meeting.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    # ---- 화면으로 보내기 ----
    def snapshot(self):
        return {'id': self.id, 'state': self.state, 'title': self.title, 'names': self.names, 'agendas': self.agendas, 'cur': self.agenda,
                'ready': self.ready, 'reg': self.reg, 'seat_warn': self.seat_warn, 'share': [round(x, 1) for x in self.share], **self._quiet_view(), 'muted': self.muted,
                'signal': self.fcfg['signal'], **self._pace_view(),
                'last_say': self.interventions[-1] if self.interventions else None, 'run_ms': now_ms() - getattr(self, 't_run', now_ms()),
                'summary': getattr(self, 'summary', None), 'errors': self.errors[-3:], 'cards': self._cards_out()}

    def push(self, obj):
        with self.lock:
            for q in list(self.subs):
                try:
                    q.put_nowait(obj)
                except queue.Full:
                    pass


class FakeBoard:
    """맥 시험용: 저장된 세션(utts·fac·diar)의 이벤트를 실제 시간처럼 흘린다. 명령에는 그럴듯하게 답한다."""

    def __init__(self, m, d, speed):
        self.m, self.d, self.speed = m, d, max(0.1, speed)
        self.stop, self.cands = False, []
        threading.Thread(target=self._run, daemon=True).start()

    def _load(self):
        J = lambda f: [json.loads(l) for l in open(os.path.join(self.d, f), encoding='utf-8') if l.startswith('{')] if os.path.exists(os.path.join(self.d, f)) else []
        ev = []
        for u in J('utts.jsonl'):
            if u.get('ev') == 'utt':
                ev.append((u['end_ms'], u))
        for f in J('fac.jsonl'):
            if f.get('ev') in ('fac_cls', 'fac_switch', 'fac_say', 'fac_play', 'fac_when', 'fac_tts', 'fac_led') and not f.get('test'):
                ev.append((f.get('wall_ms') or f.get('end_ms') or 0, f))
        for i, x in enumerate(J('diar.jsonl')):
            if i % 5 == 0 and 't_ms' in x:                              # 100ms마다만 (20ms 그대로면 너무 많다)
                ev.append((x['t_ms'], {'t_ms': x['t_ms'], 'spk': x.get('spk'), '_w': 5}))
        ev.sort(key=lambda x: x[0])
        return ev

    def _run(self):
        ev = self._load()
        time.sleep(1.5); self.m.on_line({'ev': 'cam_ready'})
        time.sleep(1.5); self.m.on_line({'ev': 'fac_ready'})
        time.sleep(1.0); self.m.on_line({'ev': 'fac_tts_ready'})
        while self.m.state in ('preparing', 'setup') and not self.stop:   # 자리 등록 끝날 때까지 기다린다
            time.sleep(0.2)
        if not ev:
            return
        t_first, w0 = ev[0][0], time.time()
        for t, e in ev:
            if self.stop or self.m.state in ('ending', 'done'):
                break
            dt = (t - t_first) / 1000 / self.speed - (time.time() - w0)
            if dt > 0:
                time.sleep(dt)
            if '_w' in e:                                               # 100ms 칸 하나 = 20ms 칸 5개
                for _ in range(e['_w']):
                    self.m.on_line({'t_ms': e['t_ms'], 'spk': e['spk']})
            else:
                self.m.on_line(dict(e))

    def command(self, cmd):
        c, _, arg = cmd.partition(' ')
        if c == 'reg':
            i = int(arg)
            threading.Timer(3.0, lambda: self.m.on_line({'ev': 'reg', 'i': i, 'deg': 60.0 + 120 * i, 'n': 40, 'of': 50})).start()
        elif c == 'camseat':                                            # 12-08: 보드와 같은 cam_check (얼굴은 표시한 곳에 늘 있다고 친다)
            import types
            from board_live import cam_check
            i, deg = arg.split(); n = len(self.m.names)
            self.cam_deg = getattr(self, 'cam_deg', {}) | {int(i): float(deg)}
            dz = types.SimpleNamespace(n=n, tol=25.0, seat_doa=[self.m.reg.get(j) for j in range(n)], seat_cam=[self.cam_deg.get(j) for j in range(n)])
            dz.cam = [(0, [{'deg': d} for d in self.cam_deg.values()])]
            for e in cam_check(dz):
                self.m.on_line(e)
        elif c == 'next_agenda':                                         # 12-08: 버튼은 넘기기만 (중간 정리 없음, facilitator와 같게)
            n = len(self.m.agendas); cur = self.m._clamp(self.m.agenda); nxt = cur + 1 if cur < n else None
            if nxt:
                self.m.on_line({'ev': 'fac_switch', 'agenda': nxt, 'title': self.m.agendas[nxt - 1], 'by': 'key'})
        elif c == 'say_test':
            text = f'잠깐 얘기가 샜네요. {self.m.agendas[self.m.agenda - 1]} 얘기로 돌아가 볼까요?'
            self.m.on_line({'ev': 'fac_say', 'text': text, 'test': True})
            threading.Timer(1.0, lambda: self.m.on_line({'ev': 'fac_play', 'text': text, 'dur_s': 4.0})).start()
        elif c == 'fac_mute':
            self.m.on_line({'ev': 'fac_mute', 'on': arg.strip() == '1'})
        elif c == 'add_agenda':                                         # 12-08: 진행 보조처럼 받은 목록을 돌려준다
            self.added_lines = getattr(self, 'added_lines', []) + [arg]
            threading.Timer(0.3, lambda: self.m.on_line({'ev': 'fac_agenda', 'agendas': list(self.m.agendas), 'added': len(self.m.agendas), 'input': arg})).start()
        elif c == 'fac_cand':
            self.cands.append(float(arg))                               # 시험에서 확인용
            self.m.on_line({'ev': 'fac_cand', 'cand_s': float(arg)})
        elif c == 'end':
            self.stop = True
            threading.Timer(2.0, lambda: self.m.on_line({'ev': 'done'})).start()


FAKE_CAM = ('<svg xmlns="http://www.w3.org/2000/svg" width="960" height="540" viewBox="0 0 960 540"><rect width="960" height="540" fill="#2b2f36"/>'
            '<rect y="267" width="960" height="5" fill="#111"/><text x="480" y="140" fill="#9aa3ad" font-size="28" text-anchor="middle">카메라 (가짜 보드)</text>'
            '<circle cx="160" cy="150" r="40" fill="#5b6773"/><circle cx="800" cy="410" r="40" fill="#5b6773"/></svg>')


def voice_preview(speed, volume, voice='minsang'):
    """보드 스피커로 시험 문장 하나 (회의 중이 아닐 때만). 민상(Typecast, 12-07) — 안 되면 VITS를 잠깐 올려 합성·재생."""
    v = VOLUME.get(volume, VOLUME['크게'])
    code = f'''
import numpy as np, sherpa_onnx, wave, subprocess, os
os.sched_setaffinity(0, {{0, 1, 2, 3}})
D = {TTS_DIR!r}
t = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
    vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=D + "/ko_KO-kss_low.onnx", tokens=D + "/tokens.txt", data_dir=D + "/espeak-ng-data"), num_threads=2, provider="cpu")))
TXT = "안녕하세요. 오늘 회의 진행을 돕겠습니다. 얘기가 길어지면 이렇게 알려 드릴게요."
x = None
if {voice!r} == "minsang":
    try:
        import sys; sys.path.insert(0, {HERE!r}); sys.path.insert(0, {os.path.join(os.path.dirname(HERE), 'intervention')!r}); import tts_typecast as tc
        p, _, _ = tc.cached(TXT, {TC_VOICE!r}, emotion="normal", intensity=1.0, tempo=round({float(speed)}, 2), timeout=10)
        with wave.open(p) as w:
            sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
    except Exception:
        x = None
if x is None:
    a = t.generate(TXT, sid=0, speed={float(speed)}); x = np.array(a.samples, dtype=np.float64); sr = a.sample_rate
x = x / (np.abs(x).max() + 1e-9)
x = np.tanh({v["tts_drive"]} * x) / np.tanh({v["tts_drive"]}) * {v["tts_peak"]}
f = "/tmp/eunmin_meet_preview.wav"
with wave.open(f, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
subprocess.run(["pw-play", f], timeout=30)
'''
    subprocess.Popen([PY, '-c', code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


class App:
    def __init__(self, store, fake=None, fake_speed=1.0):
        self.store, self.fake, self.fake_speed = store, fake, fake_speed
        self.meeting = None

    def board_busy(self):
        if self.fake:
            return None
        if self.meeting and self.meeting.state not in ('done',):
            return None
        try:
            f = open(LOCK, 'a')
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(f, fcntl.LOCK_UN)
                return None
            except BlockingIOError:
                return '보드를 다른 작업이 쓰는 중이에요'
            finally:
                f.close()
        except OSError:
            return None

    def state(self):
        m = self.meeting
        return {'board_busy': self.board_busy(), 'fake': bool(self.fake),
                'meeting': m.snapshot() if m and m.state != 'done' else None,
                'last': m.snapshot() if m and m.state == 'done' else None,
                'kinds': KINDS, 'defaults': DEFAULTS, 'freq': {k: v['cand_s'] for k, v in FREQ.items()},
                'targets': TARGETS, 'pace_rule': {'tight_s': PACE_TIGHT_S, 'loose_s': PACE_LOOSE_S, 'k': PACE_K, 'min': CAND_MIN, 'max': CAND_MAX},
                'presets': self.store.presets(), 'history': self.store.history()}

    def start(self, cfg):
        if self.meeting and self.meeting.state not in ('done',):
            raise RuntimeError('이미 회의가 진행 중이에요.')
        if not [a for a in cfg.get('agendas', []) if str(a.get('title', '')).strip()]:
            raise RuntimeError('안건을 하나 이상 넣어 주세요.')
        if cfg.get('kind') not in KINDS:
            raise RuntimeError('모임 종류를 골라 주세요.')
        try:
            t = int(cfg.get('target_min') or 0)
        except (TypeError, ValueError):
            t = -1
        if t and not 5 <= t <= 240:
            raise RuntimeError('목표 시간은 5분~4시간 사이로 골라 주세요.')
        cfg['target_min'] = t or None
        rec = cfg.get('record') or {}
        if (rec.get('audio') or rec.get('video')) and not cfg.get('consent'):
            raise RuntimeError('소리·영상을 저장하려면 참석자 모두의 녹화 동의가 필요해요.')
        self.meeting = Meeting(self.store, cfg, self.fake, self.fake_speed)
        return self.meeting.id


def make_handler(app):
    WEB = os.path.join(HERE, 'web')

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype='application/json; charset=utf-8', extra=None):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers(); self.wfile.write(body)

        def _pin_ok(self, q=None):
            want = app.store.settings.get('pin')
            got = self.headers.get('X-PIN') or (q or {}).get('pin', [''])[0]
            return not want or got == want

        def do_GET(self):
            u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
            if u.path in ('/', '/index.html'):
                return self._send(200, open(os.path.join(WEB, 'index.html'), 'rb').read(), 'text/html; charset=utf-8')
            if u.path == '/api/state':
                return self._send(200, app.state())
            if u.path == '/api/meeting':
                if not self._pin_ok(q):
                    return self._send(403, {'error': 'PIN이 필요해요'})
                j = app.store.meeting(q.get('id', [''])[0])
                if j:
                    j['files'] = self._files(j['id'])                      # 12-08 회의록 · 녹음 받기
                return self._send(200 if j else 404, j or {'error': '없는 회의예요'})
            if u.path == '/api/file':                                       # 12-08 ?id=meet_…&f=minutes|audio (PIN은 X-PIN 머리글로)
                if not self._pin_ok(q):
                    return self._send(403, {'error': 'PIN이 필요해요'})
                return self._file(q.get('id', [''])[0], q.get('f', [''])[0])
            if u.path == '/api/camera':
                if not self._pin_ok(q):
                    return self._send(403, b'', 'text/plain')
                if app.fake:
                    return self._send(200, FAKE_CAM, 'image/svg+xml')
                m = app.meeting
                if m and m.jpeg:
                    return self._send(200, m.jpeg, 'image/jpeg')
                return self._send(204, b'', 'text/plain')
            if u.path == '/api/events':
                if not self._pin_ok(q):
                    return self._send(403, {'error': 'PIN이 필요해요'})
                return self._sse()
            return self._send(404, {'error': 'not found'})

        def _live(self, mid):
            m = app.meeting
            return m if m and m.id == mid and m.state != 'done' else None

        def _files(self, mid):
            d = app.store.dir_of(mid)
            if not d:
                return {}
            st = audio_state(d)
            if st == 'raw' and not self._live(mid) and not (app.meeting and app.meeting.state != 'done'):
                threading.Thread(target=make_audio, args=(d,), daemon=True).start()   # 이 기능 전에 녹음한 회의 — 기록을 열면 만든다(회의 중에는 안 함)
                st = 'making'
            out = {'minutes': not self._live(mid), 'audio': st}
            a = audio_file(d) if st == 'ready' else None
            if a:
                out.update(audio_ext=a[2], audio_mb=round(os.path.getsize(a[0]) / 1e6, 1))
            p = os.path.join(d, 'audio.pcm')
            if st and os.path.exists(p):
                out['audio_min'] = round(os.path.getsize(p) / 64000 / 60, 1)
            return out

        def _file(self, mid, kind):
            d = app.store.dir_of(mid)
            j = app.store.meeting(mid) if d else None
            if not j:
                return self._send(404, {'error': '없는 회의예요'})
            if self._live(mid):
                return self._send(409, {'error': '회의가 끝나면 받을 수 있어요'})
            day = (j.get('start') or '').replace('-', '').replace(':', '').replace(' ', '_')
            title = re.sub(r'[\\/:*?"<>|\s]+', ' ', j.get('title') or '회의').strip()[:40] or '회의'
            if kind == 'minutes':
                m = app.meeting
                utts = load_utts(d) or (list(m.utts) if m and m.id == mid else [])
                body = minutes_text(j, utts, d).encode('utf-8')
                return self._send(200, body, 'text/plain; charset=utf-8', self._dl(f'회의록_{title}_{day}.txt', 'txt'))
            if kind == 'audio':
                st = audio_state(d)
                if st is None:
                    return self._send(404, {'error': '이 회의는 녹음하지 않았어요'})
                if st != 'ready':
                    if st == 'raw' and not (app.meeting and app.meeting.state != 'done'):
                        threading.Thread(target=make_audio, args=(d,), daemon=True).start()
                    return self._send(202, {'error': '녹음 파일을 만드는 중이에요. 잠시 뒤 다시 눌러 주세요'})
                path, ctype, ext = audio_file(d)
                size = os.path.getsize(path)
                self.send_response(200)
                self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(size))
                self.send_header('Cache-Control', 'no-store')
                for k, v in self._dl(f'녹음_{title}_{day}.{ext}', ext).items():
                    self.send_header(k, v)
                self.end_headers()
                try:
                    with open(path, 'rb') as f:
                        shutil.copyfileobj(f, self.wfile, 1 << 16)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            return self._send(400, {'error': '받을 파일 종류가 잘못됐어요'})

        def _dl(self, name, ext):                                       # 한글 파일 이름은 filename* (RFC 5987)
            return {'Content-Disposition': f"attachment; filename=\"meeting.{ext}\"; filename*=UTF-8''{urllib.parse.quote(name)}", 'X-Ext': ext}

        def _sse(self):
            m = app.meeting
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8'); self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'keep-alive'); self.end_headers()
            qq = queue.Queue(maxsize=500)
            if m:
                with m.lock:
                    m.subs.append(qq)
                qq.put({'type': 'snapshot', 'meeting': m.snapshot()})
            try:
                while True:
                    try:
                        obj = qq.get(timeout=15)
                        data = f'data: {json.dumps(obj, ensure_ascii=False)}\n\n'
                    except queue.Empty:
                        data = ': ping\n\n'
                    self.wfile.write(data.encode()); self.wfile.flush()
                    if app.meeting is not m:                             # 새 회의가 시작됐다 → 다시 연결하게
                        return
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                if m:
                    with m.lock:
                        if qq in m.subs:
                            m.subs.remove(qq)

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            n = int(self.headers.get('Content-Length') or 0)
            try:
                body = json.loads(self.rfile.read(n) or b'{}')
            except ValueError:
                return self._send(400, {'error': '요청 형식이 잘못됐어요'})
            if u.path == '/api/pin':
                return self._send(200 if self._pin_ok({'pin': [str(body.get('pin', ''))]}) else 403, {'ok': self._pin_ok({'pin': [str(body.get('pin', ''))]})})
            if not self._pin_ok():
                return self._send(403, {'error': 'PIN이 맞지 않아요'})
            try:
                if u.path == '/api/start':
                    return self._send(200, {'id': app.start(body)})
                if u.path == '/api/cmd':
                    if not app.meeting:
                        return self._send(400, {'error': '진행 중인 회의가 없어요'})
                    app.meeting.command(body.get('cmd'), body.get('arg'))
                    return self._send(200, {'ok': True})
                if u.path == '/api/preset':
                    name = str(body.get('name', '')).strip()[:30]
                    if not name:
                        return self._send(400, {'error': '프리셋 이름을 넣어 주세요'})
                    if body.get('delete'):
                        app.store.delete_preset(name)
                    else:
                        app.store.save_preset(name, body.get('cfg') or {})
                    return self._send(200, {'ok': True, 'presets': app.store.presets()})
                if u.path == '/api/voice_preview':
                    if app.meeting and app.meeting.state not in ('done',):
                        return self._send(400, {'error': '회의 중에는 스피커 시험 버튼을 써 주세요'})
                    if not app.fake:
                        voice_preview(body.get('speed', 1.3), body.get('volume', '크게'), voice_of(body))
                    return self._send(200, {'ok': True, 'fake': bool(app.fake)})
            except RuntimeError as e:
                return self._send(400, {'error': str(e)})
            except Exception as e:                                         # 예기치 못한 오류도 연결을 끊지 않고 알린다
                sys.stderr.write(f'[서비스] {u.path}: {type(e).__name__}: {e}\n')
                return self._send(500, {'error': f'기기에서 오류가 났어요 ({type(e).__name__})'})
            return self._send(404, {'error': 'not found'})
    return H


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8800)
    ap.add_argument('--host', default='0.0.0.0', help='맥 시험은 127.0.0.1 (같은 와이파이에 안 열리게)')
    ap.add_argument('--root', default=os.path.join(W, '데모'), help='세션·서비스 폴더가 있는 곳')
    ap.add_argument('--fake', help='맥 시험: 이 세션 폴더의 기록을 흘린다')
    ap.add_argument('--fake-speed', type=float, default=1.0)
    a = ap.parse_args()
    store = Store(a.root)
    app = App(store, os.path.expanduser(a.fake) if a.fake else None, a.fake_speed)
    srv = Server((a.host, a.port), make_handler(app))
    print(f'회의 비서 서비스: http://<이 기기 주소>:{a.port}   PIN {store.settings.get("pin")}' + ('   (가짜 보드)' if a.fake else ''), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        m = app.meeting
        if m and m.state not in ('done',):
            m.command('end')
            time.sleep(1)
            m._finish()


if __name__ == '__main__':
    main()
