# -*- coding: utf-8 -*-
"""Smart Turn v3 (Pipecat, BSD-2) — 말이 끝났는지 소리로 판단 (12-01 E28, 사용자 "Smart Turn부터 보드에서 측정해봐").

말이 멈춘 순간까지의 마지막 8초(16kHz 한 채널)를 넣으면 '말 끝남' 확률(0~1)을 낸다. 0.5 넘으면 끝남.
공식 inference.py는 transformers의 WhisperFeatureExtractor를 쓰는데, 보드에 transformers를 깔지 않으려고 같은 계산을 numpy로 옮겼다
(앞쪽 0 채워 8초 → 전체 평균0·분산1 → 400점 hann, 160점 간격, 80 mel(slaney) → log10 → 최대-8로 자름 → (x+4)/4, 80×800).

  python3 smart_turn.py bench --model smart-turn-v3.2-cpu.onnx [--cores 0] [--threads 1] [--n 50]
  python3 smart_turn.py wav --model … 파일.wav            (16kHz 한 채널 wav의 끝남 확률)
  python3 smart_turn.py check                              (transformers가 있으면 특징값을 맞대 본다)
"""
import argparse, os, time
import numpy as np

SR, N_SEC, N_FFT, HOP, N_MEL = 16000, 8, 400, 160, 80


def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    mel = 3.0 * f / 200.0
    lin = f >= 1000.0
    return np.where(lin, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), mel)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f = 200.0 * m / 3.0
    return np.where(m >= 15.0, 1000.0 * np.exp(np.log(6.4) / 27.0 * (m - 15.0)), f)


def mel_filters():
    """transformers.audio_utils.mel_filter_bank(201, 80, 0, 8000, 16000, norm='slaney', mel_scale='slaney') 와 같은 (201, 80)."""
    mel = np.linspace(_hz_to_mel(0.0), _hz_to_mel(SR / 2), N_MEL + 2)
    ff = _mel_to_hz(mel)
    fft = np.linspace(0, SR // 2, N_FFT // 2 + 1)
    diff = np.diff(ff)
    slopes = ff[None, :] - fft[:, None]
    fb = np.maximum(0.0, np.minimum(-slopes[:, :-2] / diff[:-1], slopes[:, 2:] / diff[1:]))
    return fb * (2.0 / (ff[2:N_MEL + 2] - ff[:N_MEL]))[None, :]


_FB = mel_filters()
_WIN = np.hanning(N_FFT + 1)[:-1]                       # 주기형 hann (transformers window_function 기본)


def features(x):
    """x: float 16kHz 한 채널(−1~1) → (1, 80, 800) float32."""
    n = SR * N_SEC
    x = np.asarray(x, dtype=np.float32)
    x = x[-n:] if len(x) > n else np.pad(x, (n - len(x), 0))          # 앞쪽을 0으로 (공식 audio_utils와 같음)
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    xp = np.pad(x, (N_FFT // 2, N_FFT // 2), mode='reflect')
    fr = np.lib.stride_tricks.sliding_window_view(xp, N_FFT)[::HOP]   # (801, 400)
    spec = np.abs(np.fft.rfft(fr * _WIN, n=N_FFT, axis=1)) ** 2       # (801, 201)
    lm = np.log10(np.maximum(spec @ _FB, 1e-10)).T[:, :-1]            # (80, 800)
    lm = np.maximum(lm, lm.max() - 8.0)
    return ((lm + 4.0) / 4.0).astype(np.float32)[None]


class SmartTurn:
    def __init__(self, model, threads=1):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s = ort.InferenceSession(model, sess_options=so, providers=['CPUExecutionProvider'])
        self.inp = self.s.get_inputs()[0].name

    def prob(self, x, timing=False):
        t0 = time.perf_counter()
        f = features(x)
        t1 = time.perf_counter()
        p = float(np.asarray(self.s.run(None, {self.inp: f})[0]).reshape(-1)[0])
        t2 = time.perf_counter()
        return (p, (t1 - t0) * 1000, (t2 - t1) * 1000) if timing else p


def read_wav(path):
    import wave
    w = wave.open(path)
    assert w.getframerate() == SR and w.getsampwidth() == 2, '16kHz 16bit wav만'
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, w.getnchannels())[:, 0]
    return x.astype(np.float32) / 32768.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['bench', 'wav', 'check'])
    ap.add_argument('path', nargs='?')
    ap.add_argument('--model', default=os.path.expanduser('~/eunmin_작업/모델/smart-turn/smart-turn-v3.2-cpu.onnx'))
    ap.add_argument('--cores', default='')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--n', type=int, default=50)
    a = ap.parse_args()
    if a.cores:
        os.sched_setaffinity(0, {int(c) for c in a.cores.split(',')})
    if a.cmd == 'check':
        from transformers import WhisperFeatureExtractor
        fe = WhisperFeatureExtractor(chunk_length=8)
        rng = np.random.default_rng(0)
        for L in (16000, 50000, 128000, 200000):
            x = (rng.standard_normal(L) * 0.1).astype(np.float32)
            xx = x[-128000:] if L > 128000 else np.pad(x, (128000 - L, 0))
            ref = fe(xx, sampling_rate=SR, return_tensors='np', padding='max_length', max_length=128000,
                     truncation=True, do_normalize=True).input_features.astype(np.float32)
            print(f'{L:6d}점: 최대 차이 {np.abs(ref - features(x)).max():.2e}  모양 {ref.shape}')
        return
    st = SmartTurn(a.model, a.threads)
    if a.cmd == 'wav':
        print(f'끝남 확률 {st.prob(read_wav(a.path)):.3f}')
        return
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(SR * N_SEC) * 0.05).astype(np.float32)
    for _ in range(3):
        st.prob(x)
    tf, tm = [], []
    for _ in range(a.n):
        _, f, m = st.prob(x, timing=True)
        tf.append(f); tm.append(m)
    q = lambda v, k: np.percentile(v, k)
    tot = np.array(tf) + np.array(tm)
    print(f'코어 {a.cores or "전부"} 스레드 {a.threads} × {a.n}번: 특징 {q(tf,50):.1f}ms · 모델 {q(tm,50):.1f}ms · '
          f'합 중앙 {q(tot,50):.1f}ms / 95% {q(tot,95):.1f}ms')


if __name__ == '__main__':
    main()
