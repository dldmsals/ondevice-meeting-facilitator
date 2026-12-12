# -*- coding: utf-8 -*-
"""진행 보조 목소리를 Typecast API로 (12-04, 사용자 "그냥 TTS만 API로 하자, 한국어 음성 뭐가 자연스러워?" → "Typecast API로 구현하는 방법을 도와줘").
D-123: 밖으로 나가는 것은 진행 보조가 말할 **틀 문장 글자뿐**(안건 제목 포함). 받아쓰기·회의 소리는 보내지 않는다.
  그래서 Smart Emotion(앞뒤 문맥 previous_text/next_text로 말투를 정함)은 쓰지 않는다 — 그 문맥이 곧 회의 내용이다. 말투는 preset으로 고정.
키는 사용자가 직접 넣는다: ~/eunmin_작업/.secrets/typecast_api_key (권한 600). 키는 화면·기록·URL에 넣지 않는다(헤더 X-API-KEY로만).
표준 라이브러리만 쓴다(tts_api.py처럼). 공식 Python SDK(typecast-python)도 있지만 보드 서비스 venv에 새로 깔아야 해서 HTTP로 직접 부른다.

  python3 tts_typecast.py setkey                      키를 붙여 넣으면(화면에 안 보임) 키 파일에 권한 600으로 저장 — 사용자가 직접 친다
  python3 tts_typecast.py check                       키 파일이 있는지·권한만 본다(키 값은 안 찍음)
  python3 tts_typecast.py sub                         요금제·남은 크레딧
  python3 tts_typecast.py voices [--gender female] [--age young_adult] [--out DIR]
        ssfm-v31 목소리 목록 → DIR/voices.json + DIR/index.html(각 목소리 미리듣기 — Typecast가 올려 둔 소리라 크레딧을 안 쓴다)
  python3 tts_typecast.py recommend "밝고 또렷한 한국어 회의 진행자, 젊은 여성" [--count 10]   설명 글만 나간다
  python3 tts_typecast.py try --voices tc_…,tc_… [--emotion normal] [--intensity 1] [--tempo 1.0] [--out DIR]
        E29와 같은 진행 보조 문장 6개를 목소리마다 합성 → wav + results.jsonl (크레딧 = 글자 수만큼)
API: https://api.typecast.ai · POST /v1/text-to-speech (모델 ssfm-v31, language kor) → wav(16비트 모노 44.1kHz). 문서 https://typecast.ai/docs/llms.txt
"""
import argparse, hashlib, html, io, json, os, stat, sys, time, urllib.error, urllib.parse, urllib.request, wave

W = os.path.expanduser('~/eunmin_작업')
KEY_FILE = f'{W}/.secrets/typecast_api_key'
BASE = 'https://api.typecast.ai'
MODEL, LANG = 'ssfm-v31', 'kor'
CACHE = f'{W}/tts_cache/typecast'                                  # 같은 문장·목소리·설정이면 다시 부르지 않는다(크레딧 아낌, 인터넷 끊겨도 씀)
SENT = ['잠깐 얘기가 샜네요. 메뉴랑 가격 얘기로 돌아가 볼까요?',        # tts_api.py(Gemini)·E29와 같은 6문장 — 나란히 비교용
        '그 얘기는 나중에 하고, 당일 역할 분담부터 마저 볼까요?',
        '이 얘기는 새 안건으로 적어 둘까요? 홍보 방법부터 마저 봐요.',
        '지금까지 좋은 회의의 조건 얘기를 했어요.',
        '다음은 나쁜 회의의 신호 차례예요.',
        '다른 얘기는 잠시 접어 두고, 우리 진행 보조에 반영할 점부터 정리해 볼까요?']
HINT = {401: '키가 틀렸거나 없다 — 키 파일을 다시 확인', 402: '크레딧이 모자라거나 API 요금제가 없다(웹 요금제와 API 요금제는 따로)',
        403: '키 종류·계정 상태 문제(예전 Starter 키, 휴면 계정, 키 앞뒤 공백·줄바꿈)', 404: '목소리 ID나 모델이 없다',
        422: '요청 값이 틀렸다(이 목소리가 고른 감정을 지원하는지 voices로 확인)', 429: '너무 자주 불렀다 — 잠시 뒤 다시'}


def load_key():
    if os.environ.get('TYPECAST_API_KEY'):
        return os.environ['TYPECAST_API_KEY'].strip()
    if not os.path.exists(KEY_FILE):
        return None
    return open(KEY_FILE).read().strip() or None


def _call(method, path, body=None, query=None, key=None, timeout=30):
    """→ (content-type, 바이트). 실패하면 RuntimeError(메시지에 키는 안 들어간다)."""
    key = key or load_key()
    if not key:
        raise RuntimeError(f'키 파일이 없다: {KEY_FILE}')
    url = BASE + path + ('?' + urllib.parse.urlencode({k: v for k, v in query.items() if v is not None}) if query else '')
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={'X-API-KEY': key, 'Content-Type': 'application/json', 'Accept': '*/*'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.headers.get('Content-Type', ''), r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code} ({HINT.get(e.code, "")}): {e.read()[:300].decode(errors="replace")}') from None
    except urllib.error.URLError as e:
        raise RuntimeError(f'연결 실패: {e.reason}') from None


def synth(text, voice_id, emotion='normal', intensity=1.0, tempo=1.0, pitch=0, lufs=-16, trim_ms=None, model=MODEL, key=None, timeout=30):
    """문장 → wav 바이트(16비트 모노 44.1kHz). '?'는 그대로 보낸다(VITS와 달리 질문 억양을 낼 수 있음)."""
    output = {'audio_format': 'wav', 'audio_tempo': tempo, 'audio_pitch': pitch}
    if lufs is not None:
        output['target_lufs'] = lufs                                  # volume과 같이 못 쓴다
    if trim_ms is not None:
        output['remove_silence_ms'] = trim_ms                         # 남길 쉼 길이(ms). 0이면 쉼을 다 지운다
    body = {'model': model, 'voice_id': voice_id, 'text': text, 'language': LANG, 'output': output,
            'prompt': {'emotion_type': 'preset', 'emotion_preset': emotion, 'emotion_intensity': intensity}}
    ctype, raw = _call('POST', '/v1/text-to-speech', body, key=key, timeout=timeout)
    if raw[:4] != b'RIFF':
        raise RuntimeError(f'wav가 아닌 응답({ctype}): {raw[:200].decode(errors="replace")}')
    return raw


def wav_dur(data):
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate()


def cached(text, voice_id, cache=CACHE, **opt):
    """디스크에 있으면 그대로, 없으면 합성해 저장 → (경로, 길이초, 새로 불렀나)."""
    k = json.dumps([opt.get('model', MODEL), voice_id, sorted(opt.items()), text], ensure_ascii=False)
    path = f'{cache}/{hashlib.sha1(k.encode()).hexdigest()[:16]}.wav'
    if os.path.exists(path):
        return path, wav_dur(open(path, 'rb').read()), False
    data = synth(text, voice_id, **opt)
    os.makedirs(cache, exist_ok=True)
    open(path + '.part', 'wb').write(data); os.replace(path + '.part', path)
    return path, wav_dur(data), True


def _name(v):
    n = v.get('voice_name')
    return (n.get('kor') or n.get('eng') or next(iter(n.values()), '')) if isinstance(n, dict) else (n or '')


def _emotions(v, model=MODEL):
    for m in v.get('models') or []:
        if m.get('version') == model:
            return m.get('emotions') or []
    return []


def cmd_voices(a):
    _, raw = _call('GET', '/v3/voices', query={'model': MODEL, 'gender': a.gender, 'age': a.age, 'use_cases': a.use_cases})
    vs = json.loads(raw)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vs, open(f'{a.out}/voices.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    rows = []
    for v in vs:
        print(f"{v.get('voice_id')}  {_name(v)}  {v.get('gender')}/{v.get('age')}  {','.join(v.get('use_cases') or [])}  감정 {','.join(_emotions(v))}")
        pv = v.get('preview_url')
        rows.append(f"<tr><td><code>{html.escape(v.get('voice_id') or '')}</code></td><td>{html.escape(_name(v))}</td>"
                    f"<td>{html.escape(str(v.get('gender')))}/{html.escape(str(v.get('age')))}</td><td>{html.escape(', '.join(v.get('use_cases') or []))}</td>"
                    f"<td>{html.escape(', '.join(_emotions(v)))}</td><td>" + (f'<audio controls preload="none" src="{html.escape(pv)}"></audio>' if pv else '-') + '</td></tr>')
    open(f'{a.out}/index.html', 'w', encoding='utf-8').write(
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Typecast 목소리</title>'
        '<style>body{font:14px -apple-system,sans-serif;margin:16px;background:#fff;color:#111}td{padding:4px 8px;border-bottom:1px solid #ddd}'
        '@media (prefers-color-scheme:dark){body{background:#161618;color:#eee}td{border-color:#333}}</style>'
        f'<h1>Typecast {MODEL} 목소리 {len(vs)}개</h1><p>미리듣기는 Typecast가 올려 둔 소리(언어가 한국어가 아닐 수 있음). 목소리 목록에는 지원 언어 칸이 없어 한국어 발음은 try로 들어 봐야 안다.</p>'
        '<table>' + ''.join(rows) + '</table>')
    print(f'{len(vs)}개 → {a.out}/voices.json, {a.out}/index.html')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['setkey', 'check', 'sub', 'voices', 'recommend', 'try'])
    ap.add_argument('query', nargs='?')
    ap.add_argument('--gender'); ap.add_argument('--age'); ap.add_argument('--use-cases', dest='use_cases'); ap.add_argument('--count', type=int, default=10)
    ap.add_argument('--voices', default=''); ap.add_argument('--emotion', default='normal'); ap.add_argument('--intensity', type=float, default=1.0)
    ap.add_argument('--tempo', type=float, default=1.0); ap.add_argument('--pitch', type=int, default=0)
    ap.add_argument('--out', default=f'{W}/실험/E29_TTS/typecast')
    a = ap.parse_args()
    if a.cmd == 'setkey':                                             # 12-04: 셸에서 한글 경로·read 문법으로 헷갈리지 않게
        import getpass
        k = getpass.getpass('Typecast API 키를 붙여 넣고 Enter (화면에 안 보임): ').strip()
        if not k:
            sys.exit('비어 있어 저장하지 않음')
        os.makedirs(os.path.dirname(KEY_FILE), mode=0o700, exist_ok=True)
        fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f:
            f.write(k)
        os.chmod(KEY_FILE, 0o600)
        print(f'저장함: {KEY_FILE} ({len(k)}자, 권한 600)')
        return
    if a.cmd == 'check':
        if not os.path.exists(KEY_FILE):
            print(f'키 파일 없음: {KEY_FILE}'); sys.exit(1)
        m = stat.S_IMODE(os.stat(KEY_FILE).st_mode)
        print(f'키 파일 있음 ({len(open(KEY_FILE).read().strip())}자, 권한 {m:o}{" — 600으로 바꾸세요" if m & 0o077 else ""})')
        return
    if a.cmd == 'sub':
        _, raw = _call('GET', '/v1/users/me/subscription')
        print(json.dumps(json.loads(raw), ensure_ascii=False, indent=1)); return
    if a.cmd == 'voices':
        cmd_voices(a); return
    if a.cmd == 'recommend':
        if not a.query:
            sys.exit('설명 글을 주세요: recommend "밝고 또렷한 한국어 회의 진행자"')
        _, raw = _call('GET', '/v1/voices/recommendations', query={'query': a.query, 'count': a.count})
        for r in json.loads(raw):
            print(f"{r.get('score', 0):.2f}  {r.get('voice_id')}  {r.get('voice_name')}")
        return
    vids = [v for v in a.voices.split(',') if v]
    if not vids:
        sys.exit('--voices tc_…,tc_… 를 주세요 (voices·recommend로 찾기)')
    if not load_key():
        sys.exit(f'키 파일이 없다: {KEY_FILE}')
    os.makedirs(a.out, exist_ok=True)
    opt = dict(emotion=a.emotion, intensity=a.intensity, tempo=a.tempo, pitch=a.pitch)
    with open(f'{a.out}/results.jsonl', 'a') as fo:
        for v in vids:
            tot = dur = 0.0
            for i, s in enumerate(SENT):
                t = time.time()
                try:
                    data = synth(s, v, **opt)
                except RuntimeError as e:
                    print(f'[{v}] {i} 실패: {e}'); fo.write(json.dumps({'voice': v, 'i': i, 'err': str(e)[:300]}, ensure_ascii=False) + '\n')
                    if 'HTTP 4' in str(e) and 'HTTP 429' not in str(e):
                        break                                           # 키·크레딧·목소리 문제면 같은 목소리로 더 부르지 않는다
                    continue
                dt = time.time() - t
                tag = f"{v}_{a.emotion}_{a.tempo:g}"
                open(f'{a.out}/{tag}_{i}.wav', 'wb').write(data)
                d = wav_dur(data); tot += dt; dur += d
                r = {'voice': v, 'i': i, 'text': s, 'model': MODEL, **opt, 'sec': round(dt, 2), 'dur_s': round(d, 2)}
                fo.write(json.dumps(r, ensure_ascii=False) + '\n'); fo.flush()
                print(json.dumps(r, ensure_ascii=False), flush=True)
            if dur:
                print(f'[{v}] 소리 {dur:.1f}초 · 걸린 시간 {tot:.1f}초 · 문장당 {tot / len(SENT):.2f}초', flush=True)


if __name__ == '__main__':
    main()
