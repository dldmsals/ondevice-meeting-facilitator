# -*- coding: utf-8 -*-
"""E39 M5 채널 비교 (12-07, README §2-1) — 재생 녹음(e39_play_rec.py)을 문장마다 잘라 ch0(통화용)·ch1(음성인식용)을
B0(sherpa, 지금 서비스) · B1(1등)으로 받아쓰고 정답(Zeroth 낭독)과 글자 오류율을 비교한다. 글자는 안 찍고 숫자만.

  python e39_ch_eval.py --rec 재생녹음/본 --set ~/stt_eval/set --model-dir <SenseVoice> --out dev_m5.json
"""
import argparse, json, os, sys, time, wave
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_decode as D  # noqa: E402
from e39_dev import ed, STRIP  # noqa: E402

SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rec', required=True)
    ap.add_argument('--set', required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--model-file', default='model.int8.onnx')
    ap.add_argument('--pre', type=float, default=0.3)
    ap.add_argument('--post', type=float, default=0.5)
    ap.add_argument('--out', default='dev_m5.json')
    a = ap.parse_args()
    tl = json.load(open(os.path.join(a.rec, 'timeline.json'), encoding='utf-8'))
    lag = tl['lag_ms'] / 1000
    with wave.open(os.path.join(a.rec, 'rec.wav')) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2).astype(np.float32) / 32768
    refs = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(a.set, 'refs.jsonl'), encoding='utf-8') if l.strip()}
    import sherpa_onnx
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(model=os.path.join(a.model_dir, a.model_file), tokens=os.path.join(a.model_dir, 'tokens.txt'),
                                                         num_threads=4, use_itn=True, language='ko')
    sv = D.SenseVoice(a.model_dir, model_file=a.model_file)

    def b0(seg):
        s = rec.create_stream(); s.accept_waveform(SR, seg); rec.decode_stream(s)
        return s.result.text

    res = {}
    for name, fn in (('B0', b0), ('B1', lambda seg: sv.greedy(sv.logits(seg)))):
        for c in (0, 1):
            e = n = 0
            t0 = time.time()
            for it in tl['items']:
                i = max(0, int((it['start_s'] + lag - a.pre) * SR)); j = min(len(x), int((it['end_s'] + lag + a.post) * SR))
                ref = STRIP.sub('', refs[it['id']]['text'])
                e += ed(ref, STRIP.sub('', fn(np.ascontiguousarray(x[i:j, c])))); n += len(ref)
            res[f'{name}_ch{c}'] = {'cer': round(e / n, 4), 'err': e, 'n_char': n, 'sec': round(time.time() - t0)}
            print(f'{name} ch{c}', res[f'{name}_ch{c}'], flush=True)
    d = res['B0_ch1']['cer'] - res['B0_ch0']['cer']
    verdict = 'ch0로 rec3 한 번' if d > 0.01 else 'ch1 그대로'
    print(f'B0 기준 ch1 − ch0 = {d * 100:+.2f}%p → {verdict}', flush=True)
    json.dump({'n_sent': len(tl['items']), 'lag_ms': tl['lag_ms'], 'xcorr_peak': tl.get('xcorr_peak'), 'level': tl.get('level'),
               'res': res, 'ch1_minus_ch0_B0': round(d, 4), 'verdict': verdict}, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
