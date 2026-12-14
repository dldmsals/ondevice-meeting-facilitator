#!/usr/bin/env python3
"""Real mic + real speaker test of "ignore the microphone while the assistant is speaking" (TTS playback gating).
Records the default source (reSpeaker) for --dur seconds, plays a TTS wav on the default sink (soundbar) at --play-at,
then runs the same recording through VAD + Whisper twice:
  ungated : every VAD speech segment is transcribed
  gated   : frames from playback start until playback end + --tail are treated as silence, so the assistant's
            own voice never reaches ASR (speech by people during playback is dropped as well; known trade-off)
Timeline = samples read from the recorder, so playback times and VAD frames share one clock.
VAD settings follow ~/rubik-model-collision-followup/configs/base.json (mode 2, start 2 frames, end 15 frames).
Run with ~/rubik-model-collision-followup/.venv/bin/python (webrtcvad).

usage: python live_gate_test.py [--wav qwen_answer.wav] [--dur 25] [--play-at 4] [--tail 0.5] [--ch 0] [--max-seg 8] [--min-db -50]"""
import argparse, os, subprocess, threading, time, wave

import numpy as np
import webrtcvad

FS, FR = 16000, 320                         # 20 ms frames
HOME = os.path.expanduser("~")
WBIN = f"{HOME}/rubik-model-collision/models/whisper.cpp/build/bin/whisper-cli"
WMODEL = f"{HOME}/rubik-model-collision/models/whisper_models/ggml-small-q5_1.bin"
OUT = os.path.dirname(os.path.abspath(__file__))


def segments(speech, start_n=2, end_n=15):
    """Frame flags -> (first_frame, last_frame) utterances, same start/end hysteresis as the pipeline VAD."""
    segs, state, run, sil, s = [], 0, 0, 0, 0
    for i, sp in enumerate(speech):
        if state == 0:
            run = run + 1 if sp else 0
            if run >= start_n:
                state, sil, s = 1, 0, i - start_n + 1
        else:
            sil = 0 if sp else sil + 1
            if sil >= end_n:
                segs.append((s, i - end_n)); state, run = 0, 0
    if state:
        segs.append((s, len(speech) - 1))
    return segs


def transcribe(pcm, tag):
    f = f"{OUT}/seg_{tag}.wav"
    with wave.open(f, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(FS); w.writeframes(pcm.tobytes())
    r = subprocess.run([WBIN, "-m", WMODEL, "-l", "ko", "-t", "4", "-nt", "-f", f], capture_output=True, text=True,
                       env={**os.environ, "LD_LIBRARY_PATH": os.path.dirname(WBIN)}, timeout=180)
    return " ".join(l.strip() for l in r.stdout.splitlines() if l.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default=f"{OUT}/qwen_answer.wav"); ap.add_argument("--dur", type=float, default=25)
    ap.add_argument("--play-at", type=float, default=4); ap.add_argument("--tail", type=float, default=0.5)
    ap.add_argument("--ch", type=int, default=0)
    ap.add_argument("--max-seg", type=float, default=8.0); ap.add_argument("--min-db", type=float, default=-50.0)
    a = ap.parse_args()

    rec = subprocess.Popen(["parec", "--raw", "--rate=16000", "--channels=2", "--format=s16le", "--latency-msec=20"],
                           stdout=subprocess.PIPE, bufsize=0)
    chunks, n = [], 0                          # n = mono samples read so far (the shared clock)
    play = {}

    def player():
        play["start"] = n / FS
        subprocess.run(["paplay", a.wav])
        play["end"] = n / FS

    started = False
    while n < a.dur * FS:
        b = rec.stdout.read(FR * 4)
        if not b:
            break
        x = np.frombuffer(b, np.int16).reshape(-1, 2)[:, a.ch]
        chunks.append(x); n += len(x)
        if not started and n >= a.play_at * FS:
            threading.Thread(target=player, daemon=True).start(); started = True
    rec.terminate()
    while "end" not in play:                   # playback longer than the recording: just wait for it
        time.sleep(0.1)
    sig = np.concatenate(chunks)
    with wave.open(f"{OUT}/gate_test_mic.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(FS); w.writeframes(sig.tobytes())

    vad = webrtcvad.Vad(2)
    nf = len(sig) // FR
    speech = [vad.is_speech(sig[i * FR:(i + 1) * FR].tobytes(), FS) for i in range(nf)]
    g0, g1 = int(play["start"] * FS / FR), int((play["end"] + a.tail) * FS / FR)
    gated = [sp and not (g0 <= i < g1) for i, sp in enumerate(speech)]
    print(f"recorded {len(sig) / FS:.1f}s, playback {play['start']:.2f}-{play['end']:.2f}s, "
          f"ignored {g0 * FR / FS:.2f}-{g1 * FR / FS:.2f}s")
    for name, flags in (("ungated", speech), ("gated", gated)):
        segs = segments(flags)
        print(f"\n== {name}: {len(segs)} utterance(s)")
        for k, (s, e) in enumerate(segs):
            for j, p in enumerate(range(s * FR, (e + 1) * FR, int(a.max_seg * FS))):  # Whisper drops text in long inputs
                piece = sig[p:min(p + int(a.max_seg * FS), (e + 1) * FR)]
                lvl = 20 * np.log10(np.sqrt(np.mean(piece.astype(np.float32) ** 2)) / 32768 + 1e-9)
                # near-silent pieces make Whisper invent text ("감사합니다"), so they are not sent to ASR
                text = transcribe(piece, f"{name}_{k}_{j}") if lvl >= a.min_db else f"(skipped: {lvl:.0f} dBFS)"
                print(f"  {p / FS:6.2f}-{(p + len(piece)) / FS:6.2f}s  {text or '(no text)'}")


if __name__ == "__main__":
    main()
