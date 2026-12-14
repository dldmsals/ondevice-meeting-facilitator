#!/usr/bin/env python3
"""Generate a 4-channel spatialized meeting scenario (simulated_default_geometry) with ground-truth events.
Room simulation with pyroomacoustics (shoebox 6x5x3 m, RT60 0.3 s, image method + diffuse noise), 4 mics on a
35 mm-radius circle (mic0=(r,0,0), mic1=(0,r,0), mic2=(-r,0,0), mic3=(0,-r,0)), talkers 1.2 m away at 0..315 deg.
Speech: Zeroth-Korean test utterances (CC BY 4.0) from the parent project (read-only), silence-trimmed.
Output: data/<name>_4ch.wav (PCM16, 16 kHz, 4 ch), data/<name>.json (events, ground truth), checksum in .json.
This is synthetic data for load / pipeline validation only, not for DoA accuracy."""
import hashlib, io, json, os, subprocess, sys
import numpy as np
import pyarrow.parquet as pq
import pyroomacoustics as pra

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.expanduser("~/rubik-model-collision")
FS = 16000
R = 0.035
CENTER = np.array([3.0, 2.5, 0.8])
ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
rng = np.random.default_rng(11)


def load_utts():
    t = pq.read_table(f"{PARENT}/data/raw/zeroth_test.parquet").to_pylist()
    out = []
    for i, row in enumerate(t[:200]):
        pcm = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000",
                                            "pipe:1"], input=row["audio"]["bytes"], capture_output=True, check=True).stdout,
                            np.int16).astype(np.float32) / 32768
        # trim leading/trailing silence (20 ms frames below -35 dB of the utterance peak frame energy)
        fr = pcm[: len(pcm) // 320 * 320].reshape(-1, 320)
        e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
        act = np.where(e > e.max() - 35)[0]
        pcm = pcm[act[0] * 320:(act[-1] + 1) * 320]
        out.append({"row": i, "text": row["text"], "pcm": pcm / (np.abs(pcm).max() + 1e-9) * 0.5})
    return out


def build(name, total_s):
    utts = load_utts()
    ui = iter(range(10 ** 9))
    nxt = lambda: utts[next(ui) % len(utts)]
    events, t = [], 2.0
    eid = [0]

    def add(u, start, ang, kind, tags=()):
        eid[0] += 1
        events.append({"utterance_id": eid[0], "start": round(start, 3), "end": round(start + len(u["pcm"]) / FS, 3),
                       "angle_deg": ang, "kind": kind, "tags": list(tags), "text": u["text"], "row": u["row"],
                       "pcm": u["pcm"]})
        return start + len(u["pcm"]) / FS

    block = 0
    while t < total_s - 60:
        block += 1
        a = ANGLES[block % 8]
        # single utterances, 1.5-3 s gaps
        for k in range(4):
            t = add(nxt(), t, ANGLES[(block + k) % 8], "single") + rng.uniform(1.5, 3.0)
        # overlap: second talker starts 1-3 s before the first ends
        u1, u2 = nxt(), nxt()
        e1 = add(u1, t, a, "overlap")
        ov = rng.uniform(1.0, 3.0)
        t = max(add(u2, e1 - ov, (a + 135) % 360, "overlap"), e1) + 2.0
        # rapid succession: 3 utterances with 0.3-1.0 s gaps, alternating talkers
        for k in range(3):
            t = add(nxt(), t, ANGLES[(block + 2 * k) % 8], "rapid") + rng.uniform(0.3, 1.0)
        t += 2.0
        # utterances that the orchestrator will start Qwen / TTS before (tags)
        t = add(nxt(), t + 6.0, ANGLES[(block + 3) % 8], "single", ["during_qwen"]) + 3.0
        t = add(nxt(), t + 3.0, ANGLES[(block + 5) % 8], "single", ["during_tts"]) + 3.0
        # long utterance (>= 30 s): same talker, consecutive utterances with 0.15 s joins, every 2nd block
        if block % 2 == 1:
            parts, dur = [], 0.0
            while dur < 31.0:
                p = nxt()["pcm"]; parts += [p, np.zeros(int(0.15 * FS), np.float32)]; dur += len(p) / FS + 0.15
            long_u = {"row": -1, "text": "(long utterance)", "pcm": np.concatenate(parts[:-1])}
            t = add(long_u, t, ANGLES[(block + 6) % 8], "long") + 2.0
        # silence + background noise only
        t += 10.0
    total_s = max(total_s, t + 2)
    n = int(total_s * FS)

    mics = np.array([[R, 0, 0], [0, R, 0], [-R, 0, 0], [0, -R, 0]]).T + CENTER[:, None]
    # one source per simulation, added at its start offset: equivalent to a joint simulation up to rounding each start time to one sample (linear, no simulator noise)
    # but memory stays O(duration) instead of O(sources x duration) (a joint 30-min run needed 115 GiB)
    sig = np.zeros((4, n + FS * 2), np.float32)
    for ev in events:
        room = pra.ShoeBox([6, 5, 3], fs=FS, materials=pra.Material(pra.inverse_sabine(0.3, [6, 5, 3])[0]),
                           max_order=pra.inverse_sabine(0.3, [6, 5, 3])[1])
        room.add_microphone_array(mics)
        th = np.deg2rad(ev["angle_deg"])
        pos = CENTER + np.array([1.2 * np.cos(th), 1.2 * np.sin(th), 0.4])
        room.add_source(pos.tolist(), signal=ev["pcm"], delay=0.0)
        room.simulate()
        y = room.mic_array.signals.astype(np.float32)
        a = int(round(ev["start"] * FS)); b = min(a + y.shape[1], sig.shape[1])
        sig[:, a:b] += y[:, :b - a]
    sig = sig[:, :n]
    # diffuse-ish background noise: independent low-level pink-ish noise per channel (SNR about 25 dB vs speech RMS)
    speech_rms = np.sqrt(np.mean(sig[:, np.abs(sig[0]) > 1e-4] ** 2)) if np.any(np.abs(sig[0]) > 1e-4) else 0.01
    white = rng.standard_normal((4, n)).astype(np.float32)
    pink = np.cumsum(white, axis=1); pink -= np.convolve(pink[0], np.ones(160) / 160, "same")[None, :]
    noise = white * 0.7 + 0.3 * pink / (np.std(pink) + 1e-9)
    sig = sig + noise / np.std(noise) * speech_rms * 10 ** (-25 / 20)
    sig = sig / (np.abs(sig).max() + 1e-9) * 0.8
    pcm = (sig.T * 32767).astype(np.int16)
    wav = f"{ROOT}/data/{name}_4ch.wav"
    import wave
    with wave.open(wav, "wb") as w:
        w.setnchannels(4); w.setsampwidth(2); w.setframerate(FS); w.writeframes(pcm.tobytes())
    sha = hashlib.sha256(open(wav, "rb").read()).hexdigest()
    # per-channel check: inter-channel delay (GCC-PHAT, samples) and RMS for the first single utterance
    ev0 = next(e for e in events if e["kind"] == "single")
    a, b = int(ev0["start"] * FS), int(ev0["end"] * FS)
    seg = pcm[a:b].T.astype(np.float32)
    def gcc(x, y):
        nn = 2 * len(x); X, Y = np.fft.rfft(x, nn), np.fft.rfft(y, nn); G = X * np.conj(Y); G /= np.abs(G) + 1e-12
        cc = np.fft.irfft(G, nn * 16); cc = np.concatenate((cc[-16 * 8:], cc[:16 * 8 + 1])); return (np.argmax(cc) - 16 * 8) / 16
    check = {"angle_deg": ev0["angle_deg"], "delay_samples_vs_mic0": [round(gcc(seg[0], seg[i]), 3) for i in range(1, 4)],
             "rms_per_channel": [round(float(np.sqrt((s ** 2).mean())), 1) for s in seg]}
    meta = {"name": name, "file": os.path.basename(wav), "sha256": sha, "fs": FS, "channels": 4, "duration_s": total_s,
            "geometry": "simulated_default_geometry", "mic_radius_m": R,
            "mic_xyz": [[R, 0, 0], [0, R, 0], [-R, 0, 0], [0, -R, 0]], "room": "shoebox 6x5x3 m, RT60 0.3 s, talkers 1.2 m",
            "noise": "independent per-channel noise, about 25 dB below speech RMS",
            "source": "Zeroth-Korean test split (CC BY 4.0), silence-trimmed", "channel_check": check,
            "events": [{k: v for k, v in e.items() if k != "pcm"} for e in events]}
    json.dump(meta, open(f"{ROOT}/data/{name}.json", "w"), ensure_ascii=False, indent=1)
    kinds = {}
    for e in events:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    print(name, f"{total_s:.0f}s", len(events), "events", kinds, "tags",
          sum("during_qwen" in e["tags"] for e in events), sum("during_tts" in e["tags"] for e in events), check, sha)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "scenario_A", float(sys.argv[2]) if len(sys.argv) > 2 else 300)
