# -*- coding: utf-8 -*-
"""실시간 진행 판단 (11-26, 사용자: "1번 실시간 연결부터") — board_live.py가 받아쓴 발언을 받아 개입을 정한다.

  발언(SenseVoice, CPU) → 안건 관련도 분류기(TFLite int8 + 마스크 −15, NPU) → '무관' 30초 → Qwen v0.2(llama.cpp GPU, 따로 스레드)
  → 확신 기준 θ 0.9 → 말하기 직전 검사(Qwen 동안 들어온 발언의 되돌림·회의 마무리) → 틀 문장
  (D-104 · D-108 · D-110 · D-111 · D-112 · D-113 / E18 · E19)

11-26부터 board_live.py와 **따로 프로세스**로 돈다(진행 보조 쪽 오류·정리 중 충돌이 받아쓰기를 죽이지 않게):
  python facilitator.py --agenda "안건1|안건2|…" --kind 학생 [--from-ms N] [--log 파일] [--no-tts]
  표준입력 JSON 줄  {"utt": {...}} · {"voice": 1} · {"pause": {t_ms,p,ms,still}} · {"onset": 1} · {"say_test": 1} · {"stop": 1}   → 표준출력 JSON 줄(아래 이벤트)
  말 꺼낼 때(12-01 E28): board_live가 소리로 0.2초 쉰 곳마다 Smart Turn 끝남 확률(pause)을 보낸다. 개입 문장을 들고 기다리다
    문장이 끝난 쉼이 이어지는 중이면 바로, 아니면 0.7초 조용, 그래도 안 끊기면 5초 뒤 끼어든다(원래대로). fac_tts·fac_when의 "how".
  board_live.py의 FacProc가 이 프로세스를 띄우고 출력 줄을 그대로 맥으로 넘긴다.
내는 이벤트(표준출력 JSON 줄, 맥 viewer로 간다):
  {"ev":"fac_ready", ...}  {"ev":"fac_cls","end_ms","cur","p_rel","run_s","cls_ms"}  발언마다
  {"ev":"fac_call","call_end_ms","raw","p_offtopic","qwen_ms","decision","say"}  Qwen을 부를 때마다 결과
  {"ev":"fac_led","end_ms","run_s","n_off"}  12-07 D-136 이른 단계 — 안건 밖 발언 led_n개 + led_s초(목소리 기준 초 전), 분류기만. 보드는 말없이 주황 숨쉬기
  안건 전환(11-26 E22): 발언마다 **모든 안건**에 분류기를 돌려 다른 안건이 분명하면 Qwen 없이 바꾼다 — fac_switch "by":"cue"|"cls"|"qwen"
  놓침 줄이기(11-30): Qwen이 '두기'·'참음'으로 정해도 같은 안건 밖 덩어리가 기준 시간만큼 더 이어지면 다시 묻는다(fac_call "again"),
    덩어리는 '관련' 발언이 2번 이어져야 끝난다(한 발언만 튀면 이어 감).
  + 전환 말("다음은 X", "X 얘기로 넘어가죠", "X로 돌아갈게요", "X부터 할게요" — agenda_cue.py)이면 그 발언에서 바로 바꾼다("by":"cue"),
    기다리던 Qwen 개입은 취소한다. 마무리 정리·회의 끝 말 발언에서는 분류기 전환을 하지 않는다.
  {"ev":"fac_say","text","agenda","call_end_ms","wall_ms"}  말할 문장 (화면·TTS용)   {"ev":"fac_switch","agenda","title"}
Qwen이 도는 동안에도 발언 판정은 계속한다(Qwen은 따로 스레드, 결과는 같은 대기열로 돌아온다).
소리(11-26, 사용자 "tts도 연결해봐"): sherpa-onnx VITS 한국어(팀원이 보드에 둔 mimic3 ko_KO kss_low, 작은 코어 2스레드)로
  안건이 정해지면 나올 수 있는 틀 문장(안건 수 × 7)을 뒤에서 미리 합성해 두고, fac_say 때 말이 끊기면(0.7초 조용, 최대 5초 기다림)
  기본 출력(pw-play → Dell 사운드바)으로 재생. 재생 중(+0.5초) 마이크로 다시 들어온 발언은 판단에서 뺀다.  {"ev":"fac_tts",...}
llama-server는 이 프로그램이 127.0.0.1:8097에 따로 띄우고 끝날 때 끈다(기존 8080 서버·설정은 안 건드림). 받아쓰기가 큰 코어 4~7을
쓰므로 llama-server는 큰 코어에서 모델을 올린 뒤 작은 코어 0~3으로 옮긴다(-t 2, 연산은 GPU -ngl 99).
"""
import itertools, json, os, queue, re, subprocess, sys, threading, time, http.client

HOME = os.path.expanduser('~')
sys.path.insert(0, f'{HOME}/eunmin_작업/파이프라인')       # qwen_board_run · say_template · speak_gate · qwen_system_v01.txt
sys.path.insert(0, f'{HOME}/eunmin_작업/분류기')           # cls_npu (NPU 분류기)
# 저장소(app/)에서 돌릴 때: 옆 폴더(input · detection · intervention · records · server)의 모듈도 찾게 한다.
# 보드에는 이 폴더들이 없어 건너뛴다(보드는 deploy_service.sh가 올린 예전 폴더 배치 그대로).
_APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ('input', 'detection', 'intervention', 'records', 'server'):
    if os.path.isdir(os.path.join(_APP, _d)) and os.path.join(_APP, _d) not in sys.path:
        sys.path.append(os.path.join(_APP, _d))
import qwen_board_run as Q
import say_template as TPL
import speak_gate as SG
import agenda_cue as AC                                     # 전환 말로 바로 바꾸기 (11-26 E22 2차)
import mid_summary as MS                                    # 11-30 E27 중간 정리 — 12-08부터 버튼에서 안 씀(다른 곳에서 쓰면 다시)

MODEL = f'{HOME}/qwen/lora/qwen2.5-1.5b-eunmin-lora-v02-q4_0.gguf'
CLS_MODEL = f'{HOME}/eunmin_작업/분류기/tflite/cls_seq192_int8_mask-15.tflite'
SYSTEM = f'{HOME}/eunmin_작업/파이프라인/qwen_system_v01.txt'
THETA, CAND_S, TAU, W_CLS, W_QWEN = 0.9, 30.0, 0.30, 4, 8
KEY_HOLD_MS = 60000                     # 11-30 E27: 다음 안건 키로 넘긴 뒤 60초는 분류기 전환을 막는다 (전환 말은 그대로)
SHORT_CH, SHORT_MS = 4, 1000            # 11-30 E26: 글자 4개 미만이거나 1초 미만 발언은 안건 전환(분류기)에 쓰지 않는다 (시작 잡음 "이거."·"아 아."로 안건 3이 됐다)
RESET_N = 2                             # 11-30 놓침 줄이기: '관련' 발언이 이만큼 이어져야 안건 밖 덩어리를 끝낸다 (한 발언만 관련으로 튀어도 이어 감)
SW_HI, SW_LO, SW_N = 0.8, 0.5, 2        # 안건 전환을 분류기로 (11-26 E22): 현재 < LO · 다른 안건 ≥ HI → 후보, 다음 발언도 ≥ HI·현재보다 높으면 바꿈
# 12-07 데모 뒤 (진행기록 12-07):
#  · 분류기·Qwen이 고르는 자동 전환은 아직 안 다룬 안건으로만(앞으로만). 이미 다룬 안건으로 돌아가는 건 제목을 말하거나 키로.
#    데모에서 Qwen이 게시 일정→홍보 채널, 분류기가 광고 예산→홍보 채널로 잘못 되돌렸다.
#  · 이름 없는 전환 말("이제 다음으로 넘어가 볼까요")은 다음 차례 안건으로(agenda_cue.next_cue). 바로 전 전환 NEXT_HOLD_S초 안이면 무시.
#    전환 말로 넘긴 직후 사람이 키를 또 누르면 한 칸 더 가지 않는다(12-08부터 정리 없음).
#  · (12-08 뺌) 같은 안건의 중간 정리를 두 번 하면 두 번째는 "다음은 ~" 한 줄만 — 버튼이 이제 넘기기만 한다.
# D-134 안전망: 같은 덩어리에서 Qwen이 NET_N번 '그대로 둠'·'참음(확신)'을 냈고 덩어리가 개입 기준 초의 NET_X배를 넘었으면 한 번은 말한다.
#   데모 후반 Qwen 9번이 모두 '그대로 둠'(시스템 얘기를 진행·안건·친목으로 읽음) — 분류기는 최대 52초 이탈을 잡고 있었다.
#   12-08 다른 안건 문(E47 §8 B+g): 그 덩어리 발언 중 '다른 안건 점수 최대 ≥ NET_OTH_P'인 발언이 NET_OTH_SHARE 이상이면 안전망을 쓰지 않는다
#   (되짚기·다른 안건 얘기). 12-08 02:42 회의 8분 29초 — Qwen '안건'(이탈 0.02)인데 앞 안건 점수 0.97·0.93으로 안전망이 말했다.
#   E47: 잡은 이탈 17/21 · 오개입 2 그대로, 발언 단위 다른 안건 ≥ 0.7은 이탈 7% · 다른 안건 얘기 62%.
# D-133: 서비스는 cfg wait_begin → 화면의 '회의 시작'(자리 등록 끝)을 누르기 전 발언은 판단하지 않는다(데모: 자리 등록 중 잡담에 주황 LED 두 번).
NEXT_HOLD_S, KEY_AFTER_CUE_S = 20, 15
NET_N, NET_X = 2, 2.0
NET_OTH_P, NET_OTH_SHARE = 0.7, 0.5                     # 12-08 다른 안건 문 (E47 §8, 돌리기 전에 정한 값)
TTS_DIR = f'{HOME}/rubik-model-collision/models/tts/vits-mimic3-ko_KO-kss_low'      # 팀 공용 모델 — 읽기만
QUIET_S, MAX_WAIT_S = 0.7, 5.0
# 12-01 E28 (사용자 "끊김이 안 오면 끼어드는 건 원래대로, Smart Turn 규칙 넣어줘"): 개입 문장을 들고 기다리는 동안 board_live가
# 소리로 0.2초 쉰 곳마다 Smart Turn 끝남 확률을 보내 준다. 문장이 끝난 쉼(ST_THR 초과)이 이어지는 중이면 바로 말한다.
# 아니면 예전대로 0.7초 조용(화자 판단 기준 — 화자 판단이 0.5초 유지돼 실제로는 약 1.2초) 또는 5초 상한에서 말한다.
ST_THR = 0.5
# 12-04 빠른 Qwen (KV 미리 읽기 C + 출력 짧게, E32 — 12-01 미리 묻기를 대신한다): 덩어리가 호출 기준 PF_LEAD초 전에 이르면
# 그때의 최근 8턴으로 입력을 고정하고([후보]의 이탈 확률·초는 그 값으로 고정), 새 턴마다 뒤에 붙여 미리 읽힌다.
# 부를 때는 '{"read":"' 뒤 1토큰만 받아 상위 10개 확률로 read를 정하고 act는 코드가 정한다(dev 130에서 예외 없음).
# 창이 PF_MAX턴을 넘으면(긴 덩어리) 최근 8턴으로 새로 읽는다. 서버 대화 틀이 다르면 예전 방식(chat + 문법)으로.
# 12-04 E32 원인 가르기: 놓친 말하기 2번은 창이 10~11턴이라서였다(8턴이면 0.86→0.99, 0.81→0.97, 고정한 이탈 확률은 영향 없음)
# → 창 시작을 부를 때 8턴쯤 되게 늦추고(n_exp), 그래도 9턴을 넘으면 새로 읽는다(약 5초, 정확도 우선).
PF_LEAD, PF_MAX = 10.0, 9               # 처음 미리 읽기는 약 300토큰(보드 약 7초)이라 기준 10초 전부터
TPL_CLOSE, PRE_READ = '<|im_end|>\n<|im_start|>assistant\n', '{"read":"'
# 12-07 (사용자 "민상 목소리로 바꿔줘"): 목소리를 Typecast 「민상」(D-124 설문과 같은 목소리)으로. 밖으로 보내는 것은 미리 정한
# 틀 문장(안건 제목 포함)뿐이다 — 받아쓰기에서 뽑은 글(중간 정리의 결정 구)은 보내지 않는다(D-123). 기밀 회의 · 키 없음 · 실패면 VITS.
# 같은 문장·설정은 보드 디스크(~/eunmin_작업/tts_cache/typecast)에 남겨 다시 부르지 않는다(크레딧 아낌, 인터넷 끊겨도 씀).
TC_VOICE = 'tc_5c3c52ca5827e00008dd7f38'           # 민상 (ssfm-v31, 감정 normal)
TC_RACE_S = 1.5                         # 12-07: 민상 합성을 시작하고 이만큼 지나도 안 오면 VITS도 같이 만들어 먼저 된 쪽을 쓴다(민상이 먼저면 민상)
DEC_SAY = '정한 내용은 화면에 적어 뒀어요.'          # 민상일 때 중간 정리의 결정 구 대신 말하는 문장(결정 구는 화면에만)
TTS_SPEED, TTS_DRIVE, TTS_PEAK = 1.3, 2.5, 0.95     # 11-26 사용자 "더 빠르게, 더 크게": 1.3배(말소리 약 15% 짧아짐), 부드러운 누름(tanh)으로 평균 크기를 올리고 최대 0.95
READS = ['agenda', 'other', 'task', 'social', 'offtopic', 'proc']
LETTERS = 'ABCDEFGH'


def parse_agenda(s):
    """안건 한 줄 → {title, kw, desc} (11-30, 문서/17 녹화 시나리오 형식).
    "제목 (키워드1, 키워드2) — 설명" / "제목 (키워드): 설명" / "제목" 모두 받는다."""
    s = s.strip()
    desc = ''
    m = re.search(r'\s+[—–-]\s+|:\s+', s)
    if m:
        s, desc = s[:m.start()].strip(), s[m.end():].strip()
    kw = []
    m = re.match(r'^(.*?)\s*\(([^)]*)\)\s*$', s)
    if m:
        s, kw = m[1].strip(), [k.strip() for k in m[2].split(',') if k.strip()]
    return {'title': s, 'kw': kw, 'desc': desc}


def read_p(toks):
    """logprobs 상위 후보에서 read 6갈래 확률 (board_probs.py와 같은 계산)."""
    text = ''
    for tok, tops in toks or []:
        if text.endswith('"read":"'):
            acc = {c: 0.0 for c in READS}
            for t, lp in tops:
                t = (t or '').strip(); hit = [c for c in READS if t and c.startswith(t)]
                for c in hit:
                    acc[c] += 2.718281828 ** lp / len(hit)
            z = sum(acc.values())
            return {c: v / z for c, v in acc.items()} if z else {}
        text += tok or ''
    return {}


def tpl_open(system):
    return f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n'


def p_first(tops):
    """'{"read":"' 뒤 첫 토큰의 상위 후보 → read 6갈래 확률 (kv_short_test.p_read와 같은 계산)."""
    acc = {c: 0.0 for c in READS}
    for t, lp in tops:
        t = (t or '').strip(); hit = [c for c in READS if t and c.startswith(t)]
        for c in hit:
            acc[c] += 2.718281828 ** (lp if lp is not None else -99) / len(hit)
    z = sum(acc.values())
    return {c: v / z for c, v in acc.items()} if z else {}


class QwenFast:
    """12-04 빠른 Qwen (E32): 서버 슬롯이 하나라 요청을 한 스레드에서 차례로 보낸다. 실제 호출이 미리 읽기보다 먼저,
    미리 읽기는 가장 최근 것만(앞 것은 뒤 것의 앞부분이라 건너뛰어도 캐시가 같다)."""

    def __init__(self, port, log=None):
        self.port, self.log = port, log
        self.want, self.done = None, None
        self.calls, self.ev = queue.Queue(), threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _post(self, path, body, timeout=120):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        c.request('POST', path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        r = c.getresponse(); raw = r.read()
        if r.status != 200:
            raise RuntimeError(f'HTTP {r.status} {raw[:120]!r}')
        return json.loads(raw)

    def template_ok(self, system):
        j = self._post('/apply-template', {'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': 'U'}]})
        return j.get('prompt') == tpl_open(system) + 'U' + TPL_CLOSE

    def complete(self, prompt, n_predict, n_probs=0):
        body = {'prompt': prompt, 'n_predict': n_predict, 'temperature': 0.0, 'seed': 42, 'cache_prompt': True}
        if n_probs:
            body['n_probs'] = n_probs
        t0 = time.time(); j = self._post('/completion', body)
        tops = []
        cp = j.get('completion_probabilities') or []
        if cp:
            e = cp[0]
            if 'top_logprobs' in e:
                tops = [[x.get('token'), x.get('logprob')] for x in e['top_logprobs']]
            elif 'probs' in e:                                  # 옛 형식
                import math
                tops = [[x.get('tok_str'), math.log(max(x.get('prob', 0), 1e-30))] for x in e['probs']]
        return j.get('content') or '', tops, round((time.time() - t0) * 1000), (j.get('timings') or {}).get('prompt_n')

    def prefill(self, prompt):
        self.want = prompt; self.ev.set()

    def call(self, prompt, cb):
        self.want = None                                            # 이 덩어리의 미리 읽기는 끝 — 부른 뒤 다시 읽지 않는다
        self.calls.put((prompt, cb, time.time())); self.ev.set()

    def _loop(self):
        while True:
            self.ev.wait(); self.ev.clear()
            while True:
                if not self.calls.empty():
                    prompt, cb, t_req = self.calls.get()
                    if prompt is None:
                        return
                    cb(self._answer(prompt, t_req))
                elif self.want is not None and self.want != self.done:
                    w = self.want
                    try:
                        _, _, ms, pn = self.complete(w, 0)
                        self.done = w
                        if self.log:
                            self.log.write(json.dumps({'ev': 'fac_pf', 'wall_ms': int(time.time() * 1000), 'ms': ms, 'prompt_n': pn}) + '\n'); self.log.flush()
                    except Exception as e:
                        self.done = w
                        if self.log:
                            self.log.write(json.dumps({'ev': 'fac_pf', 'err': str(e)[:120]}, ensure_ascii=False) + '\n'); self.log.flush()
                else:
                    break

    def _answer(self, prompt, t_req):
        full = prompt + TPL_CLOSE + PRE_READ
        t_start = time.time()
        try:
            _, tops, ms, pn = self.complete(full, 1, 10)
            P = p_first(tops)
            read = max(P, key=P.get) if P else None
            o = {'read': read, 'act': {'offtopic': 'return', 'other': 'switch'}.get(read, 'leave')}
            if read == 'other':
                t2, _, ms2, _ = self.complete(full + 'other","agenda":', 1, 10)
                if t2.strip().isdigit():
                    o['agenda'] = int(t2.strip())
            self.done = None                                        # 호출 뒤 캐시는 이 프롬프트 — 다음 미리 읽기는 다시 보낸다
            return {'text': json.dumps(o, ensure_ascii=False), 'P': P, 'err': None, 'total': round((time.time() - t_req) * 1000),
                    'wait_ms': round((t_start - t_req) * 1000), 'prompt_n': pn}
        except Exception as e:
            return {'text': '', 'P': {}, 'err': str(e)[:120], 'total': round((time.time() - t_req) * 1000), 'wait_ms': round((t_start - t_req) * 1000)}

    def stop(self):
        self.calls.put((None, None, 0)); self.ev.set()


class Facilitator:
    def __init__(self, kind, agendas, emit, from_ms=None, log=None, tts=True, cand_s=CAND_S, cfg=None):
        # 12-02 프리셋(서비스 화면에서 고른 설정, meet_server.py): 없으면 예전 값 그대로
        cfg = cfg or {}
        self.cfg = cfg
        self.theta = float(cfg.get('theta', THETA))                       # 말할 확신 기준
        self.min_gap_s = float(cfg.get('min_gap_s', 0))                   # 개입 사이 최소 간격(0 = 없음, E30에서 55초 만에 또 말함)
        self.max_per_hour = int(cfg.get('max_per_hour', 0))               # 시간당 상한(0 = 없음) — 넘으면 말 대신 LED(참음)
        self.wait_mode = cfg.get('wait', 'interrupt')                     # interrupt: 틈이 없으면 5초 뒤 끼어듦 · wait: 틈이 올 때까지만, 넘으면 말 안 함
        self.give_up_s = float(cfg.get('give_up_s', 15))
        self.tts_speed = float(cfg.get('tts_speed', TTS_SPEED))
        self.tts_drive = float(cfg.get('tts_drive', TTS_DRIVE))
        self.tts_peak = float(cfg.get('tts_peak', TTS_PEAK))
        self.voice_name = 'minsang' if cfg.get('voice') == 'minsang' else 'vits'   # 12-07: meet_server가 기밀 회의가 아니면 minsang을 준다 (voice()는 말소리 알림 함수라 이름을 따로)
        self.muted, self.spoken = False, []                               # '잠시 조용히' · 실제로 말하기로 한 시각들
        self.begun = not cfg.get('wait_begin')                            # 12-07 D-133: 서비스는 '회의 시작'을 누른 뒤부터 판단 (재생 시험은 처음부터)
        self.qmode = cfg.get('qwen', 'fast')                              # 12-04 E32: fast = 미리 읽기 + 1토큰 / slow = 예전(chat + 문법, 비교용)
        # 안건 입력 "제목 (키워드) — 설명"을 부품마다 나눠 준다 (11-30): 분류기는 학습 형식 "제목 (키워드): 설명",
        # Qwen은 v0.2 형식 "제목 (키워드)", 목소리·화면·[현재 안건]은 제목, 전환 말은 제목+키워드 낱말
        self.agenda_input = [x.strip() for x in agendas]                  # 입력 그대로 — fac_ready에 남겨 나중에 라벨 달 때 쓴다 (11-30 즉흥 안건)
        self.kind, self.emit, self.from_ms = kind, emit, from_ms
        self.A, self.agendas, self.cls_text, self.qwen_text, self.cue_text = [], [], [], [], []
        for x in agendas:
            self._put_agenda(parse_agenda(x))
        self.allowed = set()                                              # 밖으로 보내도 되는 문장 = 미리 정한 틀 문장뿐(D-123). 12-08: 안건 추가 때 더한다
        self._tts_warm = None                                             # 12-08: VITS 회의면 _tts_loop가 넣는다 — 추가한 안건의 틀 문장을 미리 합성
        self.cand_s = cand_s                                                # 데모: --cand-s 20 (기본 30, D-104)
        # 12-06 E36: 발언 수 기준 — 시점 설문에서 사람들은 초보다 '딴 얘기가 이어지는 발언'에서 눌렀다(문서/20 §7-8).
        # 안건 밖 발언(짧은 발언 빼고)이 cand_n개 이어지고 cand_min_s초가 지나면 기준 초 전이라도 묻는다. 0 = 끔(예전과 같음)
        self.cand_n = int(cfg.get('cand_n', 0))
        self.cand_min_s = float(cfg.get('cand_min_s', 5))
        # 12-07 D-136 (사용자 "때로 나눠서 LED, 목소리 두 방식으로 개입하도록"): 이른 단계 = 말없는 LED, Qwen 없이 분류기만.
        # 안건 밖 덩어리에서 안건 밖 발언(짧은 발언 빼고)이 led_n개 이어지고 덩어리가 led_s초를 넘으면 fac_led 한 번(덩어리마다).
        # 값은 시점 설문 세 무리 중앙(문서/20 §7-9): 자주 4 · 보통 7.5 · 적게 13.5초, 발언 2개(근거 1 — 첫마디에는 안 켬).
        # 목소리 단계(기준 초 → Qwen → θ)는 그대로. Qwen '참음' LED(D-120)도 그대로 둔다(사용자). 0 = 끔(재생 시험·예전과 같음).
        self.led_s = float(cfg.get('led_s', 0))
        self.led_n = int(cfg.get('led_n', 2))
        # 12-07 E44 3차 (사용자 "다른 안건 거르기 시험"): 다른 안건 관련 확률이 led_other 이상인 발언은 LED 셈에서 뺀다 —
        # 재생에서 안건 얘기에 켜진 LED 4개가 모두 다음 안건 얘기를 먼저 꺼낸 것이었다. 0 = 거르지 않음. 값은 분류기 전환 기준 SW_HI(0.8).
        self.led_other = float(cfg.get('led_other', 0))
        self.tts_on, self.last_voice, self.play_from, self.play_until = tts, 0.0, 0.0, 0.0       # last_voice: board_live가 말소리 칸마다 갱신
        self.last_pause, self.last_onset = None, 0.0           # 12-01 E28: 마지막 Smart Turn 판단(아직 조용할 때 끝난 것만) · 쉬다가 다시 말한 시각
        self.tq, self.cache = queue.Queue(), {}
        self.log = open(log, 'a', encoding='utf-8') if log else None
        self.q = queue.Queue()
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def _put_agenda(self, a):
        """안건 하나를 부품마다 붙인다 (처음·회의 중 추가 같게)."""
        self.A.append(a); self.agendas.append(a['title'])
        self.cls_text.append(a['title'] + (f" ({', '.join(a['kw'])})" if a['kw'] else '') + (f": {a['desc']}" if a['desc'] else ''))
        self.qwen_text.append(a['title'] + (f" ({', '.join(a['kw'])})" if a['kw'] else ''))
        self.cue_text.append(' '.join([a['title']] + a['kw']))

    def _agenda_says(self, i, title):
        """안건 i의 틀 문장 (돌아오기). [안건] 줄이 늘어도 문장은 현재 안건 제목에만 달렸다. 12-08: 중간 정리 문장은 뺌(버튼은 넘기기만)."""
        u = self._fixed() + f'\n[현재 안건] {i} {title}'
        return [TPL.make_say(u, 'return', n) for n in range(len(TPL.RETURN))]

    # ---- board_live.py 쪽에서 부른다 ----
    def add_agenda(self, line):
        """12-08 (사용자 "회의진행중에도 새안건을 등록하고 싶을 때 등록할 수 있는 기능"): 서비스 화면 '+ 안건 추가' → 맨 뒤에 붙인다."""
        self.q.put(('add', line, time.time()))

    def on_utt(self, u):
        self.q.put(('utt', u, time.time()))

    def next_agenda(self):
        """진행자가 '다음 안건' 키(viewer n) → 지금 안건을 정리하고 다음 안건으로 (11-30 E27)."""
        self.q.put(('next', None, time.time()))

    def begin(self):
        """서비스 화면 '회의 시작'(12-07 D-133): 이때부터 안건 밖 판단·전환·개입. 그 전 발언(자리 등록 중 잡담)은 버린다."""
        self.q.put(('begin', None, time.time()))

    def test_say(self):
        """스피커 시험 (board_live 'say_test' 명령): 현재 안건의 틀 문장 하나를 화면·소리로."""
        cur = getattr(self, 'cur_agenda', 1)
        text = TPL.make_say(self._fixed() + f'\n[현재 안건] {cur} {self.agendas[cur - 1]}', 'return', 0)
        self._out({'ev': 'fac_say', 'text': text, 'agenda': cur, 'call_end_ms': None, 'test': True})
        self.tq.put(text)                                       # 목소리 끔이면 _mute_loop가 받는다 (12-01)

    def voice(self):
        self.last_voice = time.time()

    def mute(self, on):
        """서비스 화면의 '잠시 조용히' (12-02): 판단·기록은 계속, 소리만 안 낸다."""
        self.muted = bool(on)
        self._out({'ev': 'fac_mute', 'on': self.muted})

    def set_cand(self, s):
        """목표 시간 프리셋 (12-05): 남은 시간·안건에 맞춰 개입 기준 초를 바꾼다.
        Qwen v0.2가 배우고 평가된 범위(10~30초) 밖으로는 안 나간다. 다음 판단부터 적용."""
        try:
            s = min(30.0, max(10.0, float(s)))
        except (TypeError, ValueError):
            return
        old, self.cand_s = self.cand_s, s
        self._out({'ev': 'fac_cand', 'cand_s': s, 'old': old})

    def _limit(self):
        """말하기 전에 빈도 제한(12-02 프리셋): 최소 간격 · 시간당 상한. 걸리면 이유 글, 아니면 None."""
        now = time.time()
        if self.min_gap_s and self.spoken and now - self.spoken[-1] < self.min_gap_s:
            return f'간격 {int(now - self.spoken[-1])}초'
        if self.max_per_hour and sum(1 for t in self.spoken if now - t < 3600) >= self.max_per_hour:
            return '시간당 상한'
        return None

    def pause(self, v):
        """board_live: 소리로 0.2초 쉰 곳의 Smart Turn 판단 {t_ms, p, ms, still} (12-01 E28). still = 판단이 끝났을 때도 아직 조용."""
        v = dict(v, recv=time.time())
        if v.get('still'):
            self.last_pause = v
        if self.log:                                            # 화면으로는 안 보낸다(쉼마다 나와 많다) — 나중 분석용 기록만
            self.log.write(json.dumps({'ev': 'fac_turn', 'wall_ms': int(v['recv'] * 1000)} | {k: v[k] for k in ('t_ms', 'p', 'ms', 'still') if k in v}) + '\n')
            self.log.flush()

    def onset(self):
        """board_live: 0.2초 넘게 쉬다가 다시 말소리가 났다 — 그 전 쉼의 판단은 더 쓰지 않는다."""
        self.last_onset = time.time()

    def _wait_turn(self):
        """말할 때를 기다린다 → (어떻게, 기다린 초, 쓴 Smart Turn 판단). 문장이 끝난 쉼 > 0.7초 조용 > 5초 상한(끼어들기, 원래대로)."""
        t0 = time.time()
        while True:
            lp = self.last_pause
            if lp and lp['p'] > ST_THR and lp['recv'] >= self.last_onset:          # 문장이 끝난 쉼이 아직 이어지는 중
                return 'turn_end', time.time() - t0, lp
            if time.time() - self.last_voice >= QUIET_S:
                return 'quiet', time.time() - t0, None
            if self.wait_mode != 'wait' and time.time() - t0 >= MAX_WAIT_S:        # 끊김이 안 오면 끼어든다 (12-01 사용자 "원래대로")
                return 'max_wait', time.time() - t0, None
            if self.wait_mode == 'wait' and time.time() - t0 >= self.give_up_s:     # 12-02 프리셋 '틈 올 때까지만': 끝내 틈이 없으면 말 안 함
                return 'give_up', time.time() - t0, None
            time.sleep(0.05)

    def _mute_loop(self):
        """--no-tts(평가 녹화·재생 시험)에서도 '언제 말했을지'를 남긴다 (12-01 E28) — 소리는 내지 않는다."""
        while True:
            text = self.tq.get()
            if text is None:
                return
            how, waited, lp = self._wait_turn()
            self._out({'ev': 'fac_when', 'text': text, 'how': how, 'waited_s': round(waited, 2),
                       'st_p': lp['p'] if lp else None, 'st_t_ms': lp['t_ms'] if lp else None})

    def close(self, wait=20):
        self.q.put(('stop', None, time.time())); self.th.join(timeout=wait)

    # ---- 안쪽 ----
    def _out(self, obj):
        obj['wall_ms'] = int(time.time() * 1000)
        self.emit(obj)
        if self.log:
            self.log.write(json.dumps(obj, ensure_ascii=False) + '\n'); self.log.flush()

    def _start_server(self):
        logf = open(f'{HOME}/eunmin_작업/데모/llama-server-fac.log', 'a')
        # 모델 올리기(OpenCL 커널 준비 포함)는 큰 코어에서 하고, 준비되면 모든 스레드를 작은 코어 0~3으로 옮긴다
        # (11-26 E21: 처음부터 작은 코어 2스레드로 묶으니 띄우는 데 55초 — 회의 중엔 받아쓰기가 큰 코어 4~7을 쓴다)
        try:                                                   # 8097에 이미 서버가 있으면(앞 실행이 남긴 것) 새로 띄우지 않는다
            c = http.client.HTTPConnection('127.0.0.1', Q.PORT, timeout=1); c.request('GET', '/health'); c.getresponse()
            raise RuntimeError(f'127.0.0.1:{Q.PORT}에 이미 llama-server가 떠 있다 — 앞 실행이 남긴 것인지 확인 필요')
        except OSError:
            pass
        # 11-26: 이 프로그램이 어떻게 끝나든(맥 연결 끊김, 준비 중 종료) llama-server도 같이 꺼지게 — 부모 종료 신호
        def die_with_parent():
            import ctypes, signal
            ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, signal.SIGTERM)     # PR_SET_PDEATHSIG
        p = subprocess.Popen(['taskset', '-c', '4-7', Q.LLAMA, '-m', MODEL, '--port', str(Q.PORT), '--host', '127.0.0.1',
                              '-ngl', '99', '-c', '4096', '-t', '2'], stdout=logf, stderr=subprocess.STDOUT,
                             preexec_fn=die_with_parent)
        t0 = time.time()
        while True:
            try:
                c = http.client.HTTPConnection('127.0.0.1', Q.PORT, timeout=1); c.request('GET', '/health')
                if c.getresponse().status == 200:
                    subprocess.run(['taskset', '-a', '-p', '-c', '0-3', str(p.pid)], capture_output=True)
                    return p, round(time.time() - t0, 1)
            except OSError:
                pass
            if p.poll() is not None:
                raise RuntimeError('llama-server가 올라오다 멈췄다')
            time.sleep(0.2)

    def _tts_loop(self):
        """작은 코어에서 TTS를 올리고, 말할 문장을 재생한다. VITS 회의는 틀 문장을 미리 합성, 민상(D-132)은 말할 때 바로 합성(12-07)."""
        import numpy as np, sherpa_onnx, wave
        os.sched_setaffinity(0, {0, 1, 2, 3})
        cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=f'{TTS_DIR}/ko_KO-kss_low.onnx', tokens=f'{TTS_DIR}/tokens.txt',
                                                       data_dir=f'{TTS_DIR}/espeak-ng-data'), num_threads=2, provider='cpu'))
        tts = sherpa_onnx.OfflineTts(cfg)
        d = f'/tmp/eunmin_fac_tts_{os.getpid()}'; os.makedirs(d, exist_ok=True)

        tc, n_by = None, {'typecast': 0, 'vits': 0}                         # 12-07 민상(Typecast) — 안 되면 VITS
        if self.voice_name == 'minsang':
            try:
                import tts_typecast as tc                                    # 같은 폴더(데모). 표준 라이브러리만 씀
                if not tc.load_key():
                    raise RuntimeError('키 파일 없음')
            except Exception as e:
                tc = None
                self._out({'ev': 'fac_err', 'msg': f'민상 목소리를 못 씀({str(e)[:60]}) → VITS'})
        allowed = self.allowed                                               # 밖으로 보내도 되는 문장 = 미리 정한 틀 문장뿐(D-123) — 안건 추가 때 _main이 더한다

        seq = itertools.count()                                              # 파일 이름 (민상 합성은 따로 스레드라 len(cache)를 못 쓴다)

        def write(x, sr):
            x = x / (np.abs(x).max() + 1e-9)                                     # 최대를 1로 맞춘 뒤
            x = np.tanh(self.tts_drive * x) / np.tanh(self.tts_drive) * self.tts_peak   # 부드럽게 눌러 평균 크기를 올린다
            f = f'{d}/{next(seq):03d}.wav'
            with wave.open(f, 'wb') as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
            return f

        def synth_tc(text):
            """민상(Typecast) — 성공하면 self.cache에 넣고 돌려준다. 두 번 실패하면 이 회의는 끝까지 VITS."""
            nonlocal tc
            err, t_tc = '', time.time()
            for _ in range(2):                                               # 한 번 다시 해 보고
                if tc is None:
                    return None
                try:
                    p, _, _ = tc.cached(text, TC_VOICE, emotion='normal', intensity=1.0, tempo=round(self.tts_speed, 2), timeout=10)
                    with wave.open(p) as w:
                        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
                        raw = w.readframes(w.getnframes())
                    if sw != 2:
                        raise RuntimeError(f'16비트가 아님({sw})')
                    x = np.frombuffer(raw, dtype='<i2').astype(np.float64)
                    if ch > 1:
                        x = x.reshape(-1, ch).mean(1)
                    self.cache[text] = (write(x, sr), len(x) / sr, 'typecast'); n_by['typecast'] += 1
                    tc_s[text] = round(time.time() - t_tc, 2)
                    return self.cache[text]
                except Exception as e:
                    err = str(e)[:120]
                    time.sleep(1)
            if tc is not None:
                tc = None
                self._out({'ev': 'fac_err', 'msg': f'민상 목소리 실패({err}) → 이 회의는 VITS'})
            return None

        vlock, tc_s = threading.Lock(), {}

        def synth_vits(text, store):
            with vlock:                                                      # VITS는 한 번에 하나(민상 대신 같이 돌 때가 있다)
                if text in store:
                    return store[text]
                a = tts.generate(text.replace('?', '.'), sid=0, speed=self.tts_speed)  # 이 모델은 '?'를 모른다
                store[text] = (write(np.array(a.samples, dtype=np.float64), a.sample_rate), len(a.samples) / a.sample_rate, 'vits')
                n_by['vits'] += 1
                return store[text]

        def synth(text):                                                     # 미리 합성(VITS)·말할 때(VITS 회의)
            if text in self.cache:
                return self.cache[text]
            return synth_vits(text, self.cache)

        jobs, vlate, sem = {}, {}, threading.Semaphore(2)                    # 민상 합성 중인 문장 · 늦어서 VITS로 낸 문장(캐시를 따로 — 다음엔 민상) · 동시 2개(요금제)
        same_vits = set()                                                    # 한 묶음(중간 정리 여러 줄)에서 앞줄이 VITS로 나갔으면 뒷줄도 VITS — 목소리가 섞이지 않게

        def kick(text):
            """12-07 D-132: 말할 문장이 정해지면 바로 민상 합성을 시작한다(틈을 기다리는 동안 같이).
            TC_RACE_S초 안에 안 오면 VITS도 같이 만들기 시작한다 — 12-07 보드 시험: 민상 3초 기다린 뒤 VITS를 시작하니 5.3초."""
            if tc is None or text not in allowed or text in self.cache or text in jobs:
                return
            j = {'t0': time.time()}

            def run():
                with sem:
                    synth_tc(text)

            def race():
                time.sleep(TC_RACE_S)
                if text not in self.cache and j['th'].is_alive():
                    j['v'] = synth_vits(text, vlate)
            j['th'] = threading.Thread(target=run, daemon=True); j['th'].start()
            threading.Thread(target=race, daemon=True).start()
            jobs[text] = j
        pre, t0 = [], time.time()
        for i, title in enumerate(self.agendas, 1):
            u = self._fixed() + f'\n[현재 안건] {i} {title}'
            pre += [TPL.make_say(u, 'return', n) for n in range(len(TPL.RETURN))]
        if self.voice_name == 'minsang':
            pre.append(DEC_SAY)
        allowed.update(pre)
        if tc is None:                                                       # 12-08: 회의 중 추가한 안건의 틀 문장도 VITS로 미리 (말할 문장이 먼저)
            self._tts_warm = lambda texts: threading.Thread(target=lambda: [synth(t) for t in texts], daemon=True).start()
        pending = []
        if tc is None:                                                       # VITS 회의: 예전처럼 틀 문장을 미리 합성(보드 안)
            for k, text in enumerate(pre):
                while not self.tq.empty():                                   # 미리 합성 중에도 말할 문장이 오면 먼저
                    pending.append(self.tq.get())
                if pending:
                    break
                synth(text)
        # 민상은 미리 만들지 않는다(12-07 데모: 37문장 46초 → 사용자 "미리 만들 필요 없는 거 아냐?"). 한 번 만든 문장은 디스크(tts_typecast)에 남는다
        self._out({'ev': 'fac_tts_ready', 'n': len(self.cache), 'of': len(pre), 'sec': round(time.time() - t0, 1), 'voice': self.voice_name, 'by': dict(n_by),
                   'mode': 'pre' if tc is None else 'on_demand'})
        while True:
            item = pending.pop(0) if pending else self.tq.get()
            if item is None:
                return
            while not self.tq.empty():                                       # 뒤따라 온 문장(중간 정리 둘째 줄)도 바로 합성 시작
                pending.append(self.tq.get())
            for x in [item] + pending:
                if x is not None:
                    kick(x)
            text = item
            t1 = time.time(); cached = text in self.cache
            if text in same_vits:                              # 같은 묶음 앞줄이 VITS로 나감
                same_vits.discard(text)
                how, waited, lp = self._wait_turn()
                f, dur, eng = synth_vits(text, vlate)[:2] + ('vits(묶음)',)
            elif text in jobs and text not in self.cache:
                how, waited, lp = self._wait_turn()             # 합성은 kick()에서 돌고 있다
                j = jobs[text]
                while text not in self.cache and not j.get('v') and (j['th'].is_alive() or time.time() - j['t0'] < TC_RACE_S + 0.2):
                    time.sleep(0.03)                            # 민상과 VITS 중 먼저 된 쪽
                if text in self.cache:
                    f, dur, eng = self.cache[text]
                else:
                    f, dur, eng = (j.get('v') or synth_vits(text, vlate))[:2] + ('vits(늦음)',)
                    same_vits.update(x for x in pending if x is not None)
            else:
                f, dur, eng = synth(text) if not (tc and text in allowed) else (self.cache.get(text) or synth_tc(text) or synth_vits(text, vlate))
                how, waited, lp = self._wait_turn()             # 12-01 E28: 문장이 끝난 쉼 > 0.7초 조용 > 5초 상한
            jobs.pop(text, None)
            if how == 'give_up' or self.muted:                 # 12-02: 틈이 끝내 없거나 '잠시 조용히' → 소리 안 냄
                self._out({'ev': 'fac_tts', 'text': text, 'skipped': 'muted' if self.muted else 'give_up', 'waited_s': round(waited, 1), 'how': how})
                continue
            start = time.time()
            self.play_from, self.play_until = start, start + dur + 0.5
            self._out({'ev': 'fac_play', 'text': text, 'dur_s': round(dur, 1), 'how': how})   # 12-01: 화면 글은 이때 띄운다(viewer)
            subprocess.run(['pw-play', f], capture_output=True, timeout=dur + 10)
            self._out({'ev': 'fac_tts', 'text': text, 'cached': cached, 'engine': eng, 'prep_s': round(start - t1 - waited, 2), 'tc_s': tc_s.get(text),
                       'waited_s': round(waited, 1), 'dur_s': round(dur, 1), 'play_wall_ms': int(start * 1000),
                       'how': how, 'st_p': lp['p'] if lp else None, 'st_t_ms': lp['t_ms'] if lp else None})

    def _fixed(self):
        return f'[모임] {self.kind} 회의\n[안건] ' + ' / '.join(f'{i} {t}' for i, t in enumerate(self.qwen_text, 1))

    def _ask(self, var, call):
        """Qwen 호출 — 따로 스레드. 결과를 대기열로 돌려보낸다."""
        text, ttft, total, tm, err = Q.chat(self.system, self._fixed() + '\n' + var, 32, Q.GRAMMAR_NOSAY, 10)
        self.q.put(('qwen', {'call': call, 'text': text, 'total': total, 'err': err, 'P': read_p(Q.TOKS), 'var': var}, time.time()))

    def _ask_fast(self, prompt, var, call):
        """12-04 빠른 Qwen: 대기열에 넣고, 답은 같은 대기열(self.q)로 돌아온다."""
        def cb(r):
            r.update(call=call, var=var)
            self.q.put(('qwen', r, time.time()))
        self.qf.call(prompt, cb)

    def _cand_line(self, pu, dur, since):
        return (f'[후보] 이탈 확률 {pu:.2f} · {dur:.0f}초째 · 직전 개입 ' + ('없음' if since is None else f'후 {since / 60:.0f}분'))

    def _run(self):
        try:
            self._main()
        except Exception as e:
            self._out({'ev': 'fac_err', 'msg': str(e)[:200]})

    def _cls_cpu(self, e):
        # 11-26: 보드 NPU용 연속 메모리(CMA)가 바닥나 분류기(113MB)가 NPU에 안 올라간 일이 있었다(qnn_graph_execute 6001,
        # 커널 'fastrpc … Error Creating map -12'). 그때 진행 보조가 통째로 멈추지 않게 CPU 분류기(ONNX int8, 같은 학습본)로 넘어간다.
        from cls_board import Relevance
        self._out({'ev': 'fac_err', 'msg': f'NPU 분류기 실패({str(e)[:60]}) → CPU 분류기(ONNX int8)로 계속'})
        self.R = Relevance(f'{HOME}/eunmin_작업/분류기', 2); self.cls_backend = 'cpu'

    def _p_all(self, win):
        try:
            return [self.R.p_rel(x, win)[0] for x in self.cls_text]
        except Exception as e:
            if self.cls_backend != 'npu':
                raise
            self._cls_cpu(e)
            return [self.R.p_rel(x, win)[0] for x in self.cls_text]

    def _main(self):
        t0 = time.time()
        try:                                                                                # NPU 분류기 + 첫 계산으로 확인
            from cls_npu import RelevanceNPU
            self.R = RelevanceNPU(CLS_MODEL, 'htp', tok_dir=f'{HOME}/eunmin_작업/분류기/ckpt'); self.R.p_rel(self.cls_text[0], '시작')
            self.cls_backend = 'npu'
        except Exception as e:
            self._cls_cpu(e)
        cls_load = round(time.time() - t0, 1)
        srv, srv_s = self._start_server()
        self.system = open(SYSTEM, encoding='utf-8').read().strip()
        werr = None
        if self.qmode == 'fast':                                                        # 12-04 E32: 서버 대화 틀이 내가 쓰는 것과 같아야 한다
            self.qf = QwenFast(Q.PORT, self.log)
            try:
                if not self.qf.template_ok(self.system):
                    self.qmode, werr = 'slow', '대화 틀이 달라 예전 방식으로'
            except Exception as e:
                self.qmode, werr = 'slow', f'대화 틀 확인 실패({str(e)[:60]}) → 예전 방식'
        if self.qmode == 'fast':
            _, _, warm_ms, _ = self.qf.complete(tpl_open(self.system) + self._fixed(), 0)   # 회의 시작 때 미리 읽기 (D-108)
            self.qf.done = None
        else:
            _, _, warm_ms, _, e2 = Q.chat(self.system, self._fixed(), 1, None)
            werr = werr or e2
        self._out({'ev': 'fac_ready', 'agendas': self.agendas, 'agenda_input': self.agenda_input, 'kind': self.kind, 'cfg': self.cfg, 'cls': self.cls_backend, 'cls_load_s': cls_load, 'server_s': srv_s, 'warm_ms': warm_ms,
                   'qwen': self.qmode, 'err': werr})
        # 12-01 E28: 목소리를 끈 때도 '언제 말했을지'를 남긴다(fac_when) — 평가 녹화·재생 시험에서 말 꺼낼 때 규칙을 볼 수 있게
        threading.Thread(target=self._tts_loop if self.tts_on else self._mute_loop, daemon=True).start()
        cur, run_start, fired, last_speak = 1, None, False, None
        sw_cand, sw_streak = None, 0
        rel_n, next_call = 0, None                                          # 11-30: 연속 '관련' 수 · 다시 물을 시각(같은 덩어리, '두기'·'참음' 뒤)
        n_off, call_n, call_ms = 0, 0, None                                 # 12-06 E36: 덩어리 안 안건 밖 발언 수 · 지난 호출 때의 수 · 지난 호출 시각
        hist, spent, visited, last_end = [], {}, {1}, None                  # 11-30 중간 정리: (안건, 발언) · 안건별 시간(ms) · 다룬 안건
        key_hold = None                                                     # 11-30: 진행자가 키로 넘긴 뒤 이 시각까지는 분류기가 안건을 못 바꾼다
        cue = AC.Cue(self.cue_text, loose=True)                             # 12-07: 받아쓰기가 깨뜨린 제목 + 이름 없는 전환 말
        last_sw = None                                                      # 12-07: 마지막 전환 {from,to,by,wall}
        held_runs, net_runs = {}, set()                                     # 12-07 D-134: 덩어리(run_start)마다 '그대로 둠·참음' 수 · 안전망을 쓴 덩어리
        run_oth = []                                                        # 12-08: 지금 덩어리 발언마다 '다른 안건 점수 최대 ≥ NET_OTH_P' (다른 안건 문)
        led_run, n_led = None, 0                                            # 12-07 D-136: 이른 LED를 켠 덩어리(run_start) — 덩어리마다 한 번 · LED 셈(E44 3차: 다른 안건 같은 발언 뺌)
        turns, ends, pending, n_say = [], [], None, 0
        pf = None                                                   # 12-04 미리 읽기: {k0 창 시작, base, var, run_start, cur, due_ms}
        try:
            while True:
                kind, x, wall = self.q.get()
                if kind == 'stop':
                    break
                if kind == 'begin':
                    if not self.begun:
                        self.begun = True
                        turns, ends, hist, spent, last_end = [], [], [], {}, None
                        run_start, fired, next_call, pf, n_off, led_run, n_led = None, False, None, None, 0, None, 0
                        self._out({'ev': 'fac_begin'})
                    continue
                if kind == 'utt':
                    u = x
                    if self.from_ms and u['end_ms'] <= self.from_ms:
                        continue
                    if not self.begun:                                                       # 12-07 D-133: '회의 시작' 전 — 판단·기록 안 함
                        continue
                    if u['start_ms'] / 1000 < self.play_until and u['end_ms'] / 1000 > self.play_from:   # 재생과 겹침 = 스피커 소리
                        self._out({'ev': 'fac_echo', 'text': u['text'][:40]}); continue                    # (재생 시험은 녹음 시각이라 안 겹친다)
                    spk = u.get('spk')
                    turns.append(f"{LETTERS[spk] if isinstance(spk, int) and 0 <= spk < len(LETTERS) else '?'}: {u['text']}")
                    ends.append(u['end_ms'])
                    if pending:
                        pending['after'].append(turns[-1])
                    t = time.time(); win = '\n'.join(turns[-W_CLS:])
                    p_all = self._p_all(win)                                                 # 안건마다 (NPU 안건당 약 15ms)
                    cls_ms = round((time.time() - t) * 1000, 1)
                    # 안건 전환 (E22 2차): ① 전환 말이면 바로 ② 아니면 분류기 후보 → 다음 발언에서 확인 → Qwen 없이 바꾼다
                    tg, summ = cue.target(u['text'], cur), cue.summary(u['text'])
                    how = 'cue'
                    if tg is None and cue.next_cue(u['text']) and not (last_sw and time.time() - last_sw['wall'] < NEXT_HOLD_S):
                        N = len(self.agendas)                                                # 12-07: 이름 없는 전환 말 → 다음 차례(안 다룬 안건 중 뒤쪽 먼저)
                        tg = next((k for k in range(cur + 1, N + 1) if k not in visited), None) or \
                            next((k for k in range(1, N + 1) if k not in visited and k != cur), None)
                        how = 'next_cue'
                    if tg is not None:
                        last_sw = {'from': cur, 'to': tg, 'by': how, 'wall': time.time()}
                        cur, run_start, fired, self.cur_agenda = tg, None, False, tg
                        self._out({'ev': 'fac_switch', 'agenda': cur, 'title': self.agendas[cur - 1], 'by': how, 'text': u['text'][:40]})
                        sw_cand, sw_streak = None, 0
                        if pending:
                            pending['moved'] = True                                                  # 사람이 안건을 옮겼다 → 기다리던 개입 취소
                    fresh = [i for i in range(len(self.agendas)) if i + 1 != cur and i + 1 not in visited]   # 12-07: 자동 전환은 안 다룬 안건으로만
                    best_p, best = max((p_all[i], i + 1) for i in fresh) if fresh else (0, None)
                    short = len(re.sub(r'[\s\.,\?!~]', '', u['text'])) < SHORT_CH or (u['end_ms'] - u['start_ms']) < SHORT_MS
                    if short and tg is None:
                        pass                                                                         # 11-30: "어.", "이거." 같은 짧은 발언으로는 후보를 만들지도, 확인하지도 않는다
                    elif tg is not None or summ:
                        sw_cand, sw_streak = None, 0                                                 # 전환 말로 바꿨거나 마무리 정리 발언
                    elif sw_cand is not None and p_all[sw_cand - 1] >= SW_HI and p_all[sw_cand - 1] > p_all[cur - 1]:
                        sw_streak += 1
                    elif p_all[cur - 1] < SW_LO and best_p >= SW_HI:
                        sw_cand, sw_streak = best, 1
                    else:
                        sw_cand, sw_streak = None, 0
                    if sw_cand is not None and sw_streak >= SW_N and pending is None and (key_hold is None or u['end_ms'] > key_hold):
                        last_sw = {'from': cur, 'to': sw_cand, 'by': 'cls', 'wall': time.time()}
                        cur, run_start, fired, self.cur_agenda = sw_cand, None, False, sw_cand
                        self._out({'ev': 'fac_switch', 'agenda': cur, 'title': self.agendas[cur - 1], 'by': 'cls'})
                        sw_cand, sw_streak = None, 0
                    hist.append((cur, u['text'])); visited.add(cur)                          # 11-30 중간 정리용
                    if last_end is not None:
                        spent[cur] = spent.get(cur, 0) + min(60000, max(0, u['end_ms'] - last_end))
                    last_end = u['end_ms']
                    p_rel = p_all[cur - 1]
                    pu = 1 - p_rel
                    if pu > TAU:
                        rel_n = 0
                        if run_start is None:
                            run_start, n_off, n_led, run_oth = u['start_ms'], 0, 0, []
                        p_oth = max((p for i, p in enumerate(p_all) if i + 1 != cur), default=0.0)
                        run_oth.append(p_oth >= NET_OTH_P)                                     # 12-08 다른 안건 문 (E47처럼 덩어리 발언 모두)
                        if not short:
                            n_off += 1                                                         # 12-06 E36: "어.", "네." 같은 짧은 발언은 안 센다
                            if not (self.led_other > 0 and p_oth >= self.led_other):
                                n_led += 1                                                     # 12-07 E44 3차: 다른 안건 얘기 같으면 LED 셈에서 뺀다
                    else:
                        rel_n += 1
                        if run_start is None or rel_n >= RESET_N:                          # 11-30: 한 발언만 튄 건 덩어리를 끊지 않는다
                            run_start, fired, next_call = None, False, None
                    if pf and (run_start is None or pf['run_start'] != run_start or pf['cur'] != cur):
                        pf = None                                                              # 덩어리가 끊기거나 안건이 바뀜 → 미리 읽기 버림
                    dur = 0.0 if run_start is None else (u['end_ms'] - run_start) / 1000
                    self._out({'ev': 'fac_cls', 'end_ms': u['end_ms'], 'cur': cur, 'p_rel': round(p_rel, 3), 'p_all': [round(x, 3) for x in p_all], 'run_s': round(dur, 1),
                               'cls_ms': cls_ms, 'arrive_lag_ms': int(wall * 1000) - u['end_ms']})
                    if (self.led_s > 0 and run_start is not None and led_run != run_start and not fired and pending is None
                            and n_led >= self.led_n and self.led_s <= dur < self.cand_s and not self.muted):
                        led_run = run_start                                                    # 12-07 D-136 이른 LED (목소리 단계 전, Qwen 안 부름)
                        self._out({'ev': 'fac_led', 'end_ms': u['end_ms'], 'run_start_ms': run_start, 'run_s': round(dur, 1), 'n_off': n_off, 'n_led': n_led,
                                   'cur': cur, 'p_rel': round(p_rel, 3), 'arrive_lag_ms': int(wall * 1000) - u['end_ms']})
                    by_s = run_start is not None and pending is None and (
                        (not fired and dur >= self.cand_s) or (fired and next_call is not None and u['end_ms'] >= next_call))
                    by_n = (self.cand_n > 0 and run_start is not None and pending is None and (     # 12-06 E36: 발언 수 기준
                        (not fired and n_off >= self.cand_n and dur >= self.cand_min_s) or
                        (fired and next_call is not None and n_off - call_n >= self.cand_n and u['end_ms'] - call_ms >= self.cand_min_s * 1000)))
                    due = by_s or by_n
                    since = None if last_speak is None else (u['end_ms'] - last_speak) / 1000
                    due_ms = None if run_start is None else (run_start + self.cand_s * 1000 if not fired else next_call)
                    early_pf = self.cand_n > 0 and run_start is not None and (not fired or next_call is not None)   # 발언 수 모드: 덩어리 시작부터 미리 읽기
                    if (self.qmode == 'fast' and not due and pending is None and pf is None and due_ms is not None
                            and (u['end_ms'] >= due_ms - PF_LEAD * 1000 or early_pf)):
                        # 12-04 E32: 기준 PF_LEAD초 전 — 지금 최근 8턴으로 창을 고정하고 [후보]는 부를 때 값(기준 초)으로 미리 넣는다
                        # 12-04 재생: 창이 10~12턴이 되자 앞쪽 안건 얘기가 섞여 이탈 확신이 0.99→0.86, 0.97→0.79로 내려갔다(학습은 8턴).
                        # 부를 때까지 들어올 턴 수를 최근 30초 발언 속도로 어림해, 부를 때 창이 8턴쯤 되게 시작을 늦춘다(최소 4턴).
                        rate = sum(1 for e in ends if e > u['end_ms'] - 30000) / 30.0
                        n_exp = max(1, round(rate * (due_ms - u['end_ms']) / 1000))
                        at_ms = due_ms
                        if early_pf:                                                           # 12-06 E36: 발언 수로 부를 때를 어림 — 남은 발언 수 ÷ 발언 속도
                            left = max(0, self.cand_n - (n_off if not fired else n_off - call_n))
                            base = run_start if not fired else call_ms
                            at_ms = min(due_ms, max(base + self.cand_min_s * 1000, u['end_ms'] + left / max(rate, 0.1) * 1000))
                            n_exp = max(1, left)
                        var0 = (f'[현재 안건] {cur} {self.agendas[cur - 1]}\n' + self._cand_line(pu, (at_ms - run_start) / 1000, since)
                                + '\n[최근 대화]\n')
                        pf = {'k0': max(0, len(turns) - max(4, W_QWEN - n_exp)), 'var0': var0, 'run_start': run_start, 'cur': cur, 'steps': 0,
                              'n_exp': n_exp}
                    if pf and not due:
                        self.qf.prefill(tpl_open(self.system) + self._fixed() + '\n' + pf['var0'] + '\n'.join(turns[pf['k0']:])); pf['steps'] += 1
                    if due:
                        again = fired; fired, next_call = True, None                       # again: 같은 덩어리에서 다시 묻기 (11-30)
                        info = None
                        if self.qmode == 'fast' and pf and len(turns) - pf['k0'] <= PF_MAX:
                            var = pf['var0'] + '\n'.join(turns[pf['k0']:])
                            info = {'win': len(turns) - pf['k0'], 'steps': pf['steps'], 'fresh': False, 'n_exp': pf.get('n_exp')}
                        else:                                                                  # 미리 읽기 없음(느린 방식·창이 너무 김·덩어리가 바로 넘김)
                            var = (f'[현재 안건] {cur} {self.agendas[cur - 1]}\n' + self._cand_line(pu, dur, since)
                                   + '\n[최근 대화]\n' + '\n'.join(turns[-W_QWEN:]))
                            if self.qmode == 'fast':
                                info = {'win': min(W_QWEN, len(turns)), 'steps': pf['steps'] if pf else 0, 'fresh': True}
                        pf = None
                        pending = {'call_end_ms': u['end_ms'], 'k': len(turns), 'after': [], 'dur': dur, 'pu': pu, 'cur': cur, 'again': again,
                                   'run_start': run_start, 'pf': info, 'by': 's' if by_s else 'n', 'n_off': n_off}
                        call_n, call_ms = n_off, u['end_ms']                                   # 12-06 E36: 다시 묻기는 이 뒤 발언 수로
                        if self.qmode == 'fast':
                            self._ask_fast(tpl_open(self.system) + self._fixed() + '\n' + var, var, pending)
                        else:
                            threading.Thread(target=self._ask, args=(var, pending), daemon=True).start()
                elif kind == 'add':                                                          # 12-08 회의 중 안건 추가 → 맨 뒤 (안 다룬 안건)
                    a = parse_agenda(x)
                    if not a['title'] or a['title'] in self.agendas:
                        self._out({'ev': 'fac_err', 'msg': f"안건 추가 안 함({'같은 제목이 있음' if a['title'] else '제목 없음'})"})
                        continue
                    self.agenda_input.append(x.strip()); self._put_agenda(a)
                    n = len(self.agendas)
                    cue = AC.Cue(self.cue_text, loose=True)                                     # 안건마다 남의 안건에 없는 낱말로 다시 만든다
                    new = self._agenda_says(n, a['title'])
                    self.allowed.update(new)                                                    # D-123: 새 제목의 틀 문장만 밖(민상)으로
                    if self._tts_warm:
                        self._tts_warm(new)
                    if self.qmode == 'fast':
                        self.qf.prefill(tpl_open(self.system) + self._fixed())                 # [안건] 줄이 바뀜 → 앞부분 다시 미리 읽기 (D-108)
                    self._out({'ev': 'fac_agenda', 'agendas': self.agendas, 'added': n, 'title': a['title'], 'input': x.strip(), 'cur': cur})
                elif kind == 'next':                                                         # 12-08: [다음 안건으로] = 자동 전환이 안 됐을 때 사람이 넘기는 버튼 → 정리 없이 넘기기만
                    self.begun = True                                                        #   (사용자 "제대로 안넘어갔을 때 내가 버튼을 누르는건데? 정리를 할필요가 없어" — 11-30 E27 중간 정리 목소리·화면은 뺌)
                    N = len(self.agendas)
                    after_cue = bool(last_sw and last_sw['by'] in ('cue', 'next_cue') and last_sw['to'] == cur
                                     and time.time() - last_sw['wall'] < KEY_AFTER_CUE_S)
                    nxt = cur + 1 if cur < N else next((k for k in range(1, N + 1) if k not in visited), None)
                    if after_cue:                                                            # 12-07: 말로 막 넘긴 뒤 누른 키 → 한 칸 더 가지 않는다
                        last_sw = dict(last_sw, by='key')                                    # 한 번만 — 또 누르면 평소처럼 넘긴다
                    elif nxt:
                        last_sw = {'from': cur, 'to': nxt, 'by': 'key', 'wall': time.time()}
                        cur, self.cur_agenda = nxt, nxt
                        run_start, fired, next_call, sw_cand, sw_streak = None, False, None, None, 0
                        visited.add(cur)
                        if pending:
                            pending['moved'] = True                                          # 진행자가 안건을 넘겼다 → 기다리던 개입 취소
                        self._out({'ev': 'fac_switch', 'agenda': cur, 'title': self.agendas[cur - 1], 'by': 'key'})
                        key_hold = (last_end or 0) + KEY_HOLD_MS
                elif kind == 'qwen':
                    r, call = x, x['call']
                    pending = None
                    try:
                        o = json.loads(r['text'])
                    except Exception:
                        o = {}
                    P = r['P']; reason = SG.gate(call['after'], turns[:call['k']])
                    decision, say = 'leave', None
                    net, net_oth = False, None
                    if o.get('read') == 'other' and o.get('act') == 'switch' and 1 <= int(o.get('agenda') or 0) <= len(self.agendas):
                        if call['cur'] == cur and int(o['agenda']) in visited:
                            decision = f'전환 막음(이미 다룬 {int(o["agenda"])})'              # 12-07: 자동 전환은 앞으로만
                        elif call['cur'] == cur:
                            last_sw = {'from': cur, 'to': int(o['agenda']), 'by': 'qwen', 'wall': time.time()}
                            cur = int(o['agenda']); run_start, fired = None, False; self.cur_agenda = cur
                            sw_cand, sw_streak = None, 0
                            decision = f'switch→{cur}'
                            self._out({'ev': 'fac_switch', 'agenda': cur, 'title': self.agendas[cur - 1], 'by': 'qwen'})
                    elif o.get('act') == 'return':
                        if call.get('moved'):
                            decision = '취소(안건 전환 말)'
                        elif P.get('offtopic', 0) < self.theta:
                            decision = f'참음(확신 {P.get("offtopic", 0):.2f})'
                        elif reason:
                            decision = f'취소({reason})'
                        elif self._limit():
                            decision = f'참음({self._limit()})'                                 # 12-02 빈도 제한 → 말 대신 참음(LED)
                        else:
                            decision = 'speak'
                            self.spoken.append(time.time())
                            say = TPL.make_say(self._fixed() + '\n' + r['var'], 'return', n_say); n_say += 1
                            last_speak = call['call_end_ms'] + r['total']
                    if (decision == 'leave' or decision.startswith('참음(확신')) and call['run_start'] is not None \
                            and call['run_start'] == run_start and call['cur'] == cur and not call.get('moved'):
                        held_runs[run_start] = held_runs.get(run_start, 0) + 1                   # 12-07 D-134 안전망
                        if held_runs[run_start] >= NET_N and call['dur'] >= NET_X * self.cand_s and run_start not in net_runs:
                            net_oth = round(sum(run_oth) / len(run_oth), 2) if run_oth else 0.0
                            if net_oth >= NET_OTH_SHARE:
                                decision += f' · 안전망 막음(다른 안건 {net_oth:.2f})'                 # 12-08 다른 안건 문 — 다음 호출에서 다시 본다
                            elif reason:
                                decision += f' · 안전망 취소({reason})'
                            elif self._limit():
                                decision += f' · 안전망 참음({self._limit()})'
                            else:
                                decision, net = 'speak', True
                                net_runs.add(run_start)
                                self.spoken.append(time.time())
                                say = TPL.make_say(self._fixed() + '\n' + r['var'], 'return', n_say); n_say += 1
                                last_speak = call['call_end_ms'] + r['total']
                    if decision != 'speak' and not decision.startswith('switch') and run_start is not None and call['cur'] == cur:
                        next_call = call['call_end_ms'] + self.cand_s * 1000                   # 11-30: 같은 덩어리가 기준만큼 더 이어지면 다시 묻는다
                    self._out({'ev': 'fac_call', 'call_end_ms': call['call_end_ms'], 'dur_s': round(call['dur'], 1), 'raw': r['text'], 'again': call.get('again', False),
                               'p_offtopic': round(P.get('offtopic', 0), 4), 'qwen_ms': r['total'], 'after': len(call['after']),
                               'decision': decision, 'say': say, 'err': r['err'], 'qwen': self.qmode, 'pf': call.get('pf'),
                               'wait_ms': r.get('wait_ms'), 'prompt_n': r.get('prompt_n'), 'by': call.get('by'), 'n_off': call.get('n_off'), 'net': net, 'net_oth': net_oth})
                    if say:
                        self._out({'ev': 'fac_say', 'text': say, 'agenda': cur, 'call_end_ms': call['call_end_ms']})
                        self.tq.put(say)
        finally:
            self.tq.put(None)
            if getattr(self, 'qf', None):
                self.qf.stop()
            srv.terminate()
            try:
                srv.wait(10)
            except Exception:
                srv.kill()
            self._out({'ev': 'fac_done'})


def main():
    """따로 프로세스로 돌 때 (board_live.py FacProc가 띄운다)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--agenda', required=True); ap.add_argument('--kind', default='회의')
    ap.add_argument('--from-ms', type=int); ap.add_argument('--log'); ap.add_argument('--no-tts', action='store_true')
    ap.add_argument('--cand-s', type=float, default=CAND_S, help='무관이 이만큼 이어지면 Qwen (기본 30초 D-104, 데모 20)')
    ap.add_argument('--cfg', default='', help='12-02 프리셋 JSON (theta·min_gap_s·max_per_hour·wait·give_up_s·tts_speed·tts_drive·tts_peak)')
    a = ap.parse_args()
    lock = threading.Lock()

    def emit(obj):
        with lock:
            try:
                sys.stdout.write(json.dumps(obj, ensure_ascii=False) + '\n'); sys.stdout.flush()
            except (BrokenPipeError, ValueError):
                pass
    fac = Facilitator(a.kind, [x.strip() for x in a.agenda.split('|') if x.strip()], emit, from_ms=a.from_ms, log=a.log,
                      tts=not a.no_tts, cand_s=a.cand_s, cfg=json.loads(a.cfg) if a.cfg else None)
    for line in sys.stdin:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if 'utt' in m:
            fac.on_utt(m['utt'])
        elif 'voice' in m:
            fac.voice()
        elif 'pause' in m:                                      # 12-01 E28: board_live Smart Turn 판단
            fac.pause(m['pause'])
        elif 'mute' in m:                                       # 12-02 서비스 화면 '잠시 조용히'
            fac.mute(m['mute'])
        elif 'cand_s' in m:                                     # 12-05 목표 시간 프리셋
            fac.set_cand(m['cand_s'])
        elif 'onset' in m:
            fac.onset()
        elif 'say_test' in m:
            fac.test_say()
        elif 'next' in m:
            fac.next_agenda()
        elif 'begin' in m:                                      # 12-07 D-133 서비스 '회의 시작'
            fac.begin()
        elif 'add_agenda' in m:                                 # 12-08 회의 중 안건 추가
            fac.add_agenda(str(m['add_agenda']))
        elif 'stop' in m:
            break
    fac.close(wait=25)
    sys.stdout.flush()
    os._exit(0)                 # QNN delegate·onnxruntime 정리 중 충돌을 건너뛴다 (11-26: 정리하다 abort가 났다)


if __name__ == '__main__':
    main()
