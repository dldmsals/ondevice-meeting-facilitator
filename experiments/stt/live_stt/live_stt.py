#!/usr/bin/env python3
"""Live speech-to-text test on the board: reSpeaker mic -> VAD -> STT -> transcript lines on screen.
Recording and recognition run in separate threads, so the mic is never paused while the recogniser works.
  - Default engine (2026-11-19, user decision): SenseVoice-small int8 via sherpa-onnx, in this process, 4 threads on the
    big cores 4-7. read01 (own 2-person recording): CER 11.8% vs Whisper small+ac+greedy 22.2%; RTF 0.046 vs 0.52
    (8 s utterance: 0.36 s vs 4 s). --engine whisper keeps the whisper.cpp path described below.
  - VAD: webrtcvad mode 2, 20 ms frames; an utterance starts after --start frames of speech and ends after --end
    frames of silence (0.4 s by default), 0.3 s of audio before the start is kept.
  - Utterances longer than --max-seg seconds are cut (Whisper drops text in long inputs).
  - Pieces quieter than --min-db dBFS or shorter than 0.4 s are not sent to Whisper (it invents "감사합니다" on them).
  - --engine whisper: whisper.cpp pinned to the big CPU cores (4-7), small + -ac + greedy. -ac = ceil((segment s
    + 1) * 50) makes the encoder look only at the segment instead of a padded 30 s window; greedy = -bs 1 -bo 1 (whisper-cli
    default is beam 5). On the 60 E11 sentences: small+ac+greedy CER 7.6%, RTF 0.45 (max 0.50) vs base (beam 5, no -ac)
    CER 12.7%, RTF 0.44. Do NOT use -ac with base: it fell apart (CER 44%, repeated words). --model base turns -ac off.
Transcript is printed and saved to ~/stt_live/transcripts/<start time>.txt. Stop with Ctrl+C.

Note: the teammate's recording script opens the same mic directly (hw:CARD=Array); do not run both at once.
Run with ~/rubik-model-collision-followup/.venv/bin/python (webrtcvad).

usage: python live_stt.py [--engine sensevoice|whisper] [--model small|base] [--beam] [--no-ac] [--ch 1] [--end 20] [--max-seg 8] [--min-db -50]"""
import argparse, collections, datetime, math, os, queue, subprocess, sys, tempfile, threading, time, wave

import numpy as np
import webrtcvad

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stt_clean import clean  # noqa: E402  hallucination lines, word runs, repeated sentences

FS, FR = 16000, 320
HOME = os.path.expanduser("~")
WBIN = f"{HOME}/rubik-model-collision/models/whisper.cpp/build/bin/whisper-cli"
WMODELS = {"small": "ggml-small-q5_1.bin", "base": "ggml-base-q5_1.bin"}
WDIR = f"{HOME}/rubik-model-collision/models/whisper_models"
SVDIR = f"{HOME}/stt_eval/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"


def level_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float32) ** 2)) / 32768 + 1e-9)


def whisper_cmd(wav, n_samples, a):
    cmd = ["taskset", "-c", "4-7", WBIN, "-m", f"{WDIR}/{WMODELS[a.model]}", "-l", "ko", "-t", "4", "-nt", "-np"]
    if not a.beam:
        cmd += ["-bs", "1", "-bo", "1"]
    if a.model != "base" and not a.no_ac:
        cmd += ["-ac", str(min(1500, math.ceil((n_samples / FS + 1.0) * 50)))]
    return cmd + ["-f", wav]


def sensevoice():
    import sherpa_onnx
    try:
        os.sched_setaffinity(0, {4, 5, 6, 7})          # big cores; onnxruntime threads created below inherit it
    except (AttributeError, OSError):
        pass
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(model=f"{SVDIR}/model.int8.onnx", tokens=f"{SVDIR}/tokens.txt",
                                                          num_threads=4, language="ko", use_itn=True)


def recognizer(q, a, log):
    tmp = tempfile.mkdtemp(prefix="stt_live_")
    sv = sensevoice() if a.engine == "sensevoice" else None
    while True:
        item = q.get()
        if item is None:
            return
        t_end, pcm = item
        t0 = time.time()
        if sv:
            st = sv.create_stream(); st.accept_waveform(FS, pcm.astype(np.float32) / 32768); sv.decode_stream(st)
            raw = st.result.text
        else:
            f = f"{tmp}/seg.wav"
            with wave.open(f, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(FS); w.writeframes(pcm.tobytes())
            r = subprocess.run(whisper_cmd(f, len(pcm), a), capture_output=True, text=True, errors="replace", timeout=120,
                               env={**os.environ, "LD_LIBRARY_PATH": os.path.dirname(WBIN)})
            raw = " ".join(l.strip() for l in r.stdout.splitlines() if l.strip())
        text = clean(raw)                                                                   # stt_clean.py
        if not text:
            continue
        stamp = datetime.datetime.fromtimestamp(t_end).strftime("%H:%M:%S")
        delay = time.time() - t_end
        line = f"[{stamp}] {text}"
        print(f"{line}   (발화 {len(pcm) / FS:.1f}초, 인식 {time.time() - t0:.1f}초, 말 끝난 뒤 {delay:.1f}초, 대기 {q.qsize()})",
              flush=True)
        log.write(line + "\n"); log.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="sensevoice", choices=["sensevoice", "whisper"])
    ap.add_argument("--model", default="small", choices=list(WMODELS)); ap.add_argument("--ch", type=int, default=1)
    ap.add_argument("--beam", action="store_true", help="whisper-cli default beam 5 instead of greedy")
    ap.add_argument("--no-ac", action="store_true", help="encode the padded 30 s window (no -ac)")
    ap.add_argument("--start", type=int, default=3); ap.add_argument("--end", type=int, default=20)
    ap.add_argument("--max-seg", type=float, default=8.0); ap.add_argument("--min-db", type=float, default=-50.0)
    a = ap.parse_args()

    os.makedirs(f"{HOME}/stt_live/transcripts", exist_ok=True)
    logf = f"{HOME}/stt_live/transcripts/{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"
    log = open(logf, "w", encoding="utf-8")
    q = queue.Queue()
    worker = threading.Thread(target=recognizer, args=(q, a, log), daemon=True)
    worker.start()
    rec = subprocess.Popen(["parec", "--raw", "--rate=16000", "--channels=2", "--format=s16le", "--latency-msec=20"],
                           stdout=subprocess.PIPE, bufsize=0)
    vad = webrtcvad.Vad(2)
    pre = collections.deque(maxlen=15)          # 0.3 s before the utterance start
    cur, state, run, sil = [], 0, 0, 0
    print(f"듣는 중 (engine {a.engine}{', model ' + a.model if a.engine == 'whisper' else ''}, ch{a.ch}). 말해 보세요. 끝내려면 Ctrl+C. 기록: {logf}", flush=True)

    def flush(frames):
        if not frames:
            return
        pcm = np.concatenate(frames)
        if len(pcm) >= 0.4 * FS and level_db(pcm) >= a.min_db:
            q.put((time.time(), pcm))

    try:
        while True:
            b = rec.stdout.read(FR * 4)
            if len(b) < FR * 4:
                break
            x = np.frombuffer(b, np.int16).reshape(-1, 2)[:, a.ch].copy()
            sp = vad.is_speech(x.tobytes(), FS)
            if state == 0:
                pre.append(x); run = run + 1 if sp else 0
                if run >= a.start:
                    state, sil, cur = 1, 0, list(pre)
            else:
                cur.append(x); sil = 0 if sp else sil + 1
                if sil >= a.end:                                   # end of utterance: drop the trailing silence
                    flush(cur[:len(cur) - sil]); state, run, sil, cur = 0, 0, 0, []; pre.clear()
                elif len(cur) * FR >= a.max_seg * FS:              # too long: cut here, keep listening
                    flush(cur); sil, cur = 0, []
    except KeyboardInterrupt:
        pass
    finally:
        rec.terminate()
        if state and cur:
            flush(cur)
        q.put(None)
        print("\n정리 중... 남은 발화를 마저 받아 적습니다.", flush=True)
        worker.join(timeout=120)
        print(f"끝. 기록 파일: {logf}", flush=True)


if __name__ == "__main__":
    main()
