# -*- coding: utf-8 -*-
"""E39 M2 — AI Hub 대화 음성(71314 토론 · 71481 인터뷰)을 SenseVoice 미세 학습용 jsonl로 (데이터센터, 12-06).

원천 wav(긴 파일)를 라벨의 start/end로 잘라 16kHz 모노 wav로 쓰고, FunASR SenseVoice 형식 jsonl을 만든다.
  {"key", "source", "source_len", "target", "target_len", "text_language": "<|ko|>", "emo_target": "<|NEUTRAL|>",
   "event_target": "<|Speech|>", "with_or_wo_itn": "<|withitn|>"}
정답 글: 라벨 form의 이중 전사 "(A)/(B)"는 두 종류라 나눠 고른다(12-06 라벨 확인 뒤 고침).
  - 숫자·영문: (이천십칠 년)/(2017년) → B(서비스가 쓰는 ITN 출력과 같은 꼴).
  - 원어 용어: (@4차 산업혁명)/(#四次産業革命) → B가 '#'(한자·원어)로 시작하면 A에서 '@'를 뗀 것(한국어 읽기).
  처음 판은 늘 B를 골라 한자가 정답에 들어갈 뻔했음(그런 발언은 기호 검사에 걸려 버려져 발언의 30~40%가 빠졌음).
익명화(@이름1, &name1&)·소리 태그(@웃음, {laughing})·알아듣지 못함(())·알 수 없는 표기(*, +, /)가 남은 발언은 뺀다(소리와 글이 안 맞음).
  → 고친 규칙으로 빠지는 발언 TL_03 8%, TL_05 7%, VL_토론 12%.
길이 1~20초만. 화면·파일에 글자 견본을 찍지 않는다(숫자만).

  python prep_sv_finetune.py --labels <TL/VL zip 또는 폴더...> --wav-root <원천 풀린 폴더...> --out-dir <폴더> --name train [--max-hours 300] [--seed 1]
"""
import argparse, glob, io, json, os, random, re, sys, wave, zipfile
import numpy as np

DUAL = re.compile(r'\(([^()]*)\)/\(([^()]*)\)')
BAD = re.compile(r'[@&{}*+/()\[\]<>#]')
SPACE = re.compile(r'\s+')


def _pick(m):
    a, b = m.group(1), m.group(2)
    if b.startswith('#'):                                # 원어(한자 등) 표기 → 한국어 읽기
        return a.lstrip('@')
    return b.lstrip('@#')                                # 숫자·영문 → 적는 꼴


def clean(form):
    t = DUAL.sub(_pick, form or '')
    t = SPACE.sub(' ', t).strip()
    if not t or BAD.search(t):
        return None
    return t


def iter_labels(paths):
    for p in paths:
        if p.endswith('.zip'):
            z = zipfile.ZipFile(p)
            for n in z.namelist():
                if n.endswith('.json'):
                    yield n, json.loads(z.read(n).decode('utf-8-sig'))
        else:
            for f in glob.glob(os.path.join(p, '**', '*.json'), recursive=True):
                yield f, json.load(open(f, encoding='utf-8-sig'))


def read_wav(path):
    with wave.open(path) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        x = np.frombuffer(w.readframes(w.getnframes()), {2: np.int16, 4: np.int32}[sw]).astype(np.float32)
        x /= 32768.0 if sw == 2 else 2147483648.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != 16000:                                      # 단순 선형 보간(원천이 16k면 안 씀)
        n = int(len(x) * 16000 / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--wav-root', nargs='+', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--max-hours', type=float, default=0)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    wavs = {os.path.splitext(os.path.basename(f))[0]: f for r in a.wav_root for f in glob.glob(os.path.join(r, '**', '*.wav'), recursive=True)}
    print(f'원천 wav {len(wavs):,}개', flush=True)
    docs = list(iter_labels(a.labels))
    random.Random(a.seed).shuffle(docs)
    seg_dir = os.path.abspath(os.path.join(a.out_dir, 'seg', a.name))   # 12-07: 학습은 다른 폴더에서 돌아 절대 경로로
    os.makedirs(seg_dir, exist_ok=True)
    out = open(os.path.join(a.out_dir, f'{a.name}.jsonl'), 'w', encoding='utf-8')
    st = {'doc': 0, 'no_wav': 0, 'utt': 0, 'kept': 0, 'bad_text': 0, 'bad_len': 0, 'sec': 0.0}
    for name, d in docs:
        if a.max_hours and st['sec'] >= a.max_hours * 3600:
            break
        key = os.path.splitext(os.path.basename(name))[0]
        wp = wavs.get(key)
        st['doc'] += 1
        if not wp:
            st['no_wav'] += 1
            continue
        x = None
        for u in d.get('utterance', []):
            st['utt'] += 1
            t = clean(u.get('form'))
            if t is None:
                st['bad_text'] += 1
                continue
            s, e = float(u['start']), float(u['end'])
            if not (1.0 <= e - s <= 20.0):
                st['bad_len'] += 1
                continue
            if x is None:
                x = read_wav(wp)
            seg = x[int(s * 16000):int(e * 16000)]
            if len(seg) < 16000:
                st['bad_len'] += 1
                continue
            uid = f"{key}_{u['id']}".replace('/', '_')
            sp = os.path.join(seg_dir, uid + '.wav')
            with wave.open(sp, 'wb') as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes())
            out.write(json.dumps({'key': uid, 'source': sp, 'source_len': int(len(seg) / 160), 'target': t, 'target_len': len(t),
                                  'text_language': '<|ko|>', 'emo_target': '<|NEUTRAL|>', 'event_target': '<|Speech|>',
                                  'with_or_wo_itn': '<|withitn|>'}, ensure_ascii=False) + '\n')
            st['kept'] += 1
            st['sec'] += len(seg) / 16000
    out.close()
    st['hours'] = round(st.pop('sec') / 3600, 1)
    print(json.dumps(st, ensure_ascii=False))
    json.dump(st, open(os.path.join(a.out_dir, f'{a.name}_stats.json'), 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
