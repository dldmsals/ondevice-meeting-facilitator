# -*- coding: utf-8 -*-
"""SenseVoice를 sherpa-onnx 없이 직접 돌려 글자 조각 확률(logits)을 꺼낸다 (E39, 12-06).

사용자 "한국어 글로만 학습한 언어 모델이 어느 줄이 자연스러운지 점수를 매기는 방식으로 해보자" →
지금 보드 받아쓰기(sherpa-onnx SenseVoice, 순간마다 1등 조각만 이어 붙임)와 같은 모델·같은 특징으로
logits [T, 25055]를 얻고, 그 위에서 1등 이어 붙이기(greedy)와 언어 모델 빔 탐색을 바꿔 끼운다.

특징은 sherpa-onnx(SenseVoice)와 같게: kaldi fbank 80 (16kHz, 25ms/10ms, hamming, snip_edges, dither 0,
preemph 0.97, DC 빼기, 소리값은 정수 크기), LFR 7/6, CMVN(모델 정보 neg_mean·inv_stddev).
설치 없음 — numpy · onnxruntime(보드 데모 가상환경에 이미 있음)만 쓴다.

  python sv_decode.py --model-dir <SenseVoice 폴더> --check <wav...>   sherpa-onnx 결과와 글자가 같은지
"""
import argparse, os, re, sys, time, wave
import numpy as np

SR = 16000


# ---------- 특징 ----------
def _mel(f):
    return 1127.0 * np.log(1.0 + f / 700.0)


def mel_banks(n_mels=80, n_fft=512, low=20.0, high=0.0):
    nyq = SR / 2
    high = nyq + high if high <= 0 else high
    n_bins = n_fft // 2                                   # kaldi: 나이퀴스트 칸은 안 씀
    w = SR / n_fft
    ml, mh = _mel(low), _mel(high)
    d = (mh - ml) / (n_mels + 1)
    fm = _mel(w * np.arange(n_bins))
    B = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    for m in range(n_mels):
        l, c, r = ml + m * d, ml + (m + 1) * d, ml + (m + 2) * d
        up = (fm - l) / (c - l)
        dn = (r - fm) / (r - c)
        wt = np.where((fm > l) & (fm < r), np.where(fm <= c, up, dn), 0.0)
        B[m, :n_bins] = wt
    return B


_BANKS = None


def fbank(x):
    """x: float 소리(-1~1) → [프레임, 80] log mel (kaldi-native-fbank와 같은 계산)."""
    global _BANKS
    if _BANKS is None:
        _BANKS = mel_banks()
    x = np.asarray(x, np.float64) * 32768.0              # normalize_samples=0
    L, S, N = 400, 160, 512
    if len(x) < L:
        return np.zeros((0, 80), np.float32)
    n = 1 + (len(x) - L) // S                             # snip_edges
    idx = np.arange(L)[None, :] + S * np.arange(n)[:, None]
    fr = x[idx]
    fr = fr - fr.mean(axis=1, keepdims=True)              # DC 빼기
    pre = fr.copy()
    pre[:, 1:] -= 0.97 * fr[:, :-1]
    pre[:, 0] -= 0.97 * fr[:, 0]
    win = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(L) / (L - 1))
    pre *= win
    spec = np.abs(np.fft.rfft(pre, n=N)) ** 2
    mel = spec @ _BANKS.T.astype(np.float64)
    return np.log(np.maximum(mel, np.finfo(np.float32).eps)).astype(np.float32)


def lfr(f, m=7, s=6):
    """앞에 첫 프레임 (m-1)//2개를 덧대고, 끝이 모자라면 마지막 프레임으로 채운다(FunASR·sherpa-onnx와 같음 —
    덧대지 않으면 띄어쓰기 조각이 달라졌다: ko.wav "생각을" → "생각 / 을")."""
    T = len(f)
    if T == 0:
        return np.zeros((0, f.shape[1] * m), np.float32)
    f = np.concatenate([np.repeat(f[:1], (m - 1) // 2, 0), f])
    out = []
    for i in range(int(np.ceil(T / s))):
        seg = f[i * s:i * s + m]
        if len(seg) < m:
            seg = np.concatenate([seg, np.repeat(f[-1:], m - len(seg), 0)])
        out.append(seg.reshape(-1))
    return np.stack(out).astype(np.float32)


# ---------- 모델 ----------
class SenseVoice:
    def __init__(self, model_dir, threads=4, model_file='model.int8.onnx'):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(os.path.join(model_dir, model_file), so, providers=['CPUExecutionProvider'])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.neg_mean = np.array([float(v) for v in meta['neg_mean'].split(',')], np.float32)
        self.inv_std = np.array([float(v) for v in meta['inv_stddev'].split(',')], np.float32)
        self.m, self.s = int(meta['lfr_window_size']), int(meta['lfr_window_shift'])
        self.lang = {k[5:]: int(v) for k, v in meta.items() if k.startswith('lang_')}
        self.itn = int(meta['with_itn']), int(meta['without_itn'])
        self.tok = {}
        for line in open(os.path.join(model_dir, 'tokens.txt'), encoding='utf-8'):
            p = line.rstrip('\n').rsplit(' ', 1)
            if len(p) == 2:
                self.tok[int(p[1])] = p[0]
        self.vocab = [self.tok.get(i, '') for i in range(len(self.tok))]
        self.special = np.array([bool(re.fullmatch(r'<\|.*\|>|<unk>|<s>|</s>|<blank>', t)) for t in self.vocab])

    def logits(self, x, lang='ko', use_itn=True):
        """x: float 소리 → (log 확률 [T, V], 앞 4칸(언어·감정·사건·ITN) 뺀 것)."""
        f = lfr(fbank(x), self.m, self.s)
        if len(f) == 0:
            return np.zeros((0, len(self.vocab)), np.float32)
        f = (f + self.neg_mean) * self.inv_std
        out = self.sess.run(None, {'x': f[None].astype(np.float32), 'x_length': np.array([len(f)], np.int32),
                                   'language': np.array([self.lang[lang]], np.int32),
                                   'text_norm': np.array([self.itn[0] if use_itn else self.itn[1]], np.int32)})[0][0]
        out = out[4:]
        out = out - out.max(axis=1, keepdims=True)
        return out - np.log(np.exp(out).sum(axis=1, keepdims=True))

    def ids_to_text(self, ids):
        t = ''.join(self.vocab[i] for i in ids if not self.special[i])
        return t.replace('▁', ' ').strip()

    def greedy(self, lp):
        a = lp.argmax(axis=1)
        ids, prev = [], -1
        for i in a:
            if i != prev and i != 0:
                ids.append(int(i))
            prev = i
        return self.ids_to_text(ids)


def read_wav(p):
    with wave.open(p) as w:
        assert w.getframerate() == SR and w.getsampwidth() == 2, p
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels())[:, 0]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--check', nargs='*', default=[])
    ap.add_argument('--show', action='store_true')
    a = ap.parse_args()
    sv = SenseVoice(a.model_dir)
    import sherpa_onnx
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(model=os.path.join(a.model_dir, 'model.int8.onnx'),
                                                         tokens=os.path.join(a.model_dir, 'tokens.txt'),
                                                         num_threads=4, use_itn=True, language='ko')
    same = 0
    for p in a.check:
        x = read_wav(p)
        t0 = time.time(); lp = sv.logits(x); mine = sv.greedy(lp); t1 = time.time()
        s = rec.create_stream(); s.accept_waveform(SR, x); rec.decode_stream(s); ref = s.result.text.strip(); t2 = time.time()
        ok = mine == ref
        same += ok
        print(f'{os.path.basename(p)} {"같음" if ok else "다름"} · 직접 {t1 - t0:.2f}초 · sherpa {t2 - t1:.2f}초 · 프레임 {len(lp)}')
        if not ok and a.show:
            print('   직접 :', mine); print('   sherpa:', ref)
    print(f'같음 {same}/{len(a.check)}')


if __name__ == '__main__':
    main()
