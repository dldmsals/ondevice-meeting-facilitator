# -*- coding: utf-8 -*-
"""E39 M5 재생 녹음 (12-07, 사용자 "지금 틀어도 돼", README §2-1).

팀 받아쓰기 평가 세트 낭독(Zeroth, 공개) 문장을 보드 사운드바로 틀고, 같은 동안 XVF3800 두 채널(ch0 통화용 · ch1 음성인식용)을 녹음한다.
문장 순서는 refs.jsonl 그대로, 소리 길이 합이 --minutes 될 때까지(또는 --count개). 문장 사이 1.5초 쉼, 앞 1초 쉼.
녹음 뒤 틀어 준 소리와 ch1을 맞대어 늦어짐(ms)을 찾고, 채널별 말소리 음량만 숫자로 낸다(글자 안 봄).
사운드바 음량 설정은 바꾸지 않는다.

  python e39_play_rec.py --set ~/stt_eval/set --out 재생녹음/시험5 --count 5
  python e39_play_rec.py --set ~/stt_eval/set --out 재생녹음/본 --minutes 8.5
출력: <out>/play.wav(16k 모노) · rec.wav(16k 2채널) · timeline.json({id, start_s, end_s} + lag_ms)
"""
import argparse, json, os, subprocess, time, wave
import numpy as np

SR = 16000
SRC = 'alsa_input.usb-Seeed_Studio_reSpeaker_XVF3800_4-Mic_Array_114993701262800446-00.analog-stereo'
SINK = 'alsa_output.usb-DELL_DELL_Slim_Soundbar_SB522A_0-02.analog-stereo'


def rd(p):
    with wave.open(p) as w:
        assert w.getframerate() == SR and w.getsampwidth() == 2
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        return x.reshape(-1, w.getnchannels())


def wr(p, x, ch):
    with wave.open(p, 'wb') as w:
        w.setnchannels(ch); w.setsampwidth(2); w.setframerate(SR); w.writeframes(x.astype(np.int16).tobytes())


def db(x):
    return round(float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) / 32768 + 1e-12)), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--count', type=int, default=0)
    ap.add_argument('--minutes', type=float, default=8.5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    refs = [json.loads(l) for l in open(os.path.join(a.set, 'refs.jsonl'), encoding='utf-8') if l.strip()]
    refs = [r for r in refs if r['set'] == 'clean']
    pick, tot = [], 0.0
    for r in refs:
        if (a.count and len(pick) >= a.count) or (not a.count and tot + r['dur'] > a.minutes * 60):
            break
        pick.append(r); tot += r['dur']
    parts, tl, t = [np.zeros(SR, np.int16)], [], 1.0
    gap = np.zeros(int(1.5 * SR), np.int16)
    for r in pick:
        x = rd(os.path.join(a.set, r['wav']))[:, 0]
        tl.append({'id': r['id'], 'start_s': round(t, 4), 'end_s': round(t + len(x) / SR, 4)})
        parts += [x, gap]; t += len(x) / SR + 1.5
    play = np.concatenate(parts)
    wr(os.path.join(a.out, 'play.wav'), play, 1)
    print(f'문장 {len(pick)}개 · 소리 {tot / 60:.1f}분 · 틀 길이 {len(play) / SR / 60:.1f}분', flush=True)

    rec_p = os.path.join(a.out, 'rec.wav')
    rec = subprocess.Popen(['pw-record', f'--target={SRC}', '--rate=16000', '--channels=2', '--format=s16', rec_p])
    time.sleep(1.5)
    subprocess.run(['pw-play', f'--target={SINK}', os.path.join(a.out, 'play.wav')], check=True)
    time.sleep(1.5)
    rec.terminate(); rec.wait()

    r2 = rd(rec_p)
    n = min(len(r2), 30 * SR)
    y = r2[:n, 1].astype(np.float64); p = play[:n].astype(np.float64)
    L = 1 << int(np.ceil(np.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(y, L) * np.conj(np.fft.rfft(p, L)), L)
    lag = int(np.argmax(cc[:n]))                     # 녹음이 틀어 준 소리보다 늦은 샘플 수(≥0)
    peak = float(cc[lag] / (np.linalg.norm(y) * np.linalg.norm(p) + 1e-9))
    sp = np.zeros(len(r2), bool)
    for s in tl:
        i, j = int((s['start_s']) * SR) + lag, int(s['end_s'] * SR) + lag
        sp[max(0, i):min(len(r2), j)] = True
    lv = {f'ch{c}': {'말_dBFS': db(r2[sp, c]), '쉼_dBFS': db(r2[~sp, c]), '잘림_%': round(100 * float(np.mean(np.abs(r2[:, c]) >= 32000)), 3)} for c in (0, 1)}
    json.dump({'lag_ms': round(lag / SR * 1000, 1), 'xcorr_peak': round(peak, 3), 'level': lv, 'rec_s': round(len(r2) / SR, 1),
               'items': tl}, open(os.path.join(a.out, 'timeline.json'), 'w'), ensure_ascii=False, indent=1)
    print(f'녹음 {len(r2) / SR:.1f}초 · 늦어짐 {lag / SR * 1000:.0f}ms (상관 {peak:.2f}) · {lv}', flush=True)


if __name__ == '__main__':
    main()
