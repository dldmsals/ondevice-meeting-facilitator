#!/usr/bin/env python3
"""Speaker-labelled transcript from a diarization session (teammate's demo format), on the board.

Session folder (teammate's board_signal/viewer --save, or test_capture.py):
  audio.pcm   16 kHz 2-channel S16_LE raw audio, growing while the session runs
  audio.json  {"start_ms": <board UTC epoch ms of the first sample>}   (or pass --start-ms)
  diar.jsonl  one line per 20 ms: {"t_ms": ..., "spk": 0|1|...|null|-1}  (null = silence, -1 = outside every seat)
  seats.json  {"names": ["참석자 1", ...], ...}   spk 0 -> names[0]

Each VAD utterance gets absolute start/end times (start_ms + sample offset, same board clock as diar.jsonl) and the
speaker that diar.jsonl shows most often inside it. diar boundaries come 0.3-0.5 s late (0.3 s majority smoothing +
0.5 s hold), so diar is shifted by --diar-lag (400 ms) before matching. If the top speaker covers less than --mixed
of the voiced diar lines, the line is marked "(섞임?)": two people may have spoken in one utterance.

  --follow : keep reading audio.pcm as it grows (live). Without it: process the file once and stop.
  Speaker-change cut (2026-11-24, default --cut 15): inside an utterance, when another seat holds 0.3 s in a row the
  utterance is cut where that seat started (pieces >= --min-cut 0.8 s). The seat per moment is the diar line; if
  <session>/cam.jsonl (E13 lip motion) and seats.json "centres" exist, close seats (< --near 45 deg) are told apart
  by the lips, also for the utterance label. People who talk without pauses were otherwise merged into one 8 s
  utterance (rec3_1119a: utterance labels right for 22/46 lines). --cut 0 --cam none = old behaviour.
Writes <session>/stt.jsonl and <session>/transcript.txt and prints the transcript.
Run with ~/rubik-model-collision-followup/.venv/bin/python (webrtcvad, numpy).

Default engine (2026-11-19, user decision): SenseVoice-small int8 (sherpa-onnx). read01 CER 11.8% vs Whisper small 22.2%,
RTF 0.046 vs 0.52. --engine whisper keeps the old whisper.cpp path.

usage: python stt_session.py <session dir> [--follow] [--engine sensevoice|whisper|npu] [--model small|base] [--beam] [--no-ac] [--out name] [--ch 1] [--diar-lag 400] [--start-ms N]"""
import argparse, bisect, collections, datetime, json, math, os, queue, re, subprocess, tempfile, threading, time, wave

import numpy as np
import webrtcvad

FS, FR = 16000, 320
HOME = os.path.expanduser("~")
WBIN = f"{HOME}/rubik-model-collision/models/whisper.cpp/build/bin/whisper-cli"
WMODELS = {"small": "ggml-small-q5_1.bin", "base": "ggml-base-q5_1.bin"}
WDIR = f"{HOME}/rubik-model-collision/models/whisper_models"
HALLUCINATIONS = {"감사합니다", "시청해주셔서감사합니다", "구독과좋아요부탁드립니다"}


def level_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float32) ** 2)) / 32768 + 1e-9)


class Diar:
    """Reads diar.jsonl incrementally (it may still be growing). Used from two threads, so refresh() is locked."""

    def __init__(self, path):
        self.path, self.pos, self.t, self.s = path, 0, [], []
        self.lock = threading.Lock()

    def refresh(self):
        if not os.path.exists(self.path):
            return
        with self.lock, open(self.path, encoding="utf-8") as f:
            f.seek(self.pos)
            for line in f:
                if not line.endswith("\n"):
                    break                                   # half-written last line: read it next time
                self.pos += len(line.encode("utf-8"))
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                self.t.append(d["t_ms"]); self.s.append(d.get("spk"))

    def last_ms(self):
        return self.t[-1] if self.t else 0

    def speaker(self, start_ms, end_ms, lag, mixed):
        i0 = np.searchsorted(self.t, start_ms + lag); i1 = np.searchsorted(self.t, end_ms + lag)
        voiced = [s for s in self.s[i0:i1] if s is not None]
        if not voiced:
            return None, 0.0
        spk, n = collections.Counter(voiced).most_common(1)[0]
        return spk, n / len(voiced)

    def at(self, t_ms):
        """Seat at one moment (the 20 ms diar line at or just before t_ms), None if not covered."""
        i = bisect.bisect_right(self.t, t_ms) - 1
        return self.s[i] if 0 <= i < len(self.t) and t_ms - self.t[i] < 100 else None


def circ(a, b):
    return abs((a - b + 180) % 360 - 180)


class Cam:
    """Lip motion per face from E13 cam_mouth.py (cam.jsonl: {"t_ms", "faces": [{"deg", "mouth", ...}]}), read
    incrementally. Faces are tied to the DOA seat centres (seats.json "centres") by nearest angle after removing the
    median camera-vs-mic angle offset (rec3_1119a: +21 deg), estimated from the first 200 frames."""

    def __init__(self, path, centres):
        self.path, self.pos, self.t, self.f, self.c, self.off = path, 0, [], [], centres, None
        self.lock = threading.Lock()

    def refresh(self):
        if not os.path.exists(self.path):
            return
        with self.lock, open(self.path, encoding="utf-8") as fh:
            fh.seek(self.pos)
            for line in fh:
                if not line.endswith("\n"):
                    break
                self.pos += len(line.encode("utf-8"))
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                self.t.append(d["t_ms"]); self.f.append([(x["deg"], x.get("mouth")) for x in d["faces"]])
            if self.off is None and len(self.t) >= 200:
                o = sorted(((dg - min(self.c, key=lambda c: circ(dg, c)) + 180) % 360) - 180
                           for fr in self.f for dg, _ in fr)
                self.off = o[len(o) // 2] if o else 0.0

    def seat(self, deg):
        return min(range(len(self.c)), key=lambda i: circ(deg - (self.off or 0.0), self.c[i]))

    def shares(self, start_ms, end_ms, lag):
        i0, i1 = bisect.bisect_left(self.t, start_ms + lag), bisect.bisect_right(self.t, end_ms + lag)
        acc = [[] for _ in self.c]
        for fr in self.f[i0:i1]:
            for dg, m in fr:
                if m is not None:
                    acc[self.seat(dg)].append(m)
        m = [sum(x) / len(x) if x else 0.0 for x in acc]
        tot = sum(m)
        return [x / tot for x in m] if tot > 0 else None


def refine(seat, centres, mouth, near):
    """DOA chose `seat`; if another seat is closer than `near` deg (the mic mixes them up), the one with more lip
    motion among them wins (rec3_1119a, per script line: DOA 39/46, lips 40/46, this rule 45/46)."""
    if seat is None or seat < 0 or not centres or mouth is None or seat >= len(centres):
        return seat
    pair = [seat] + [i for i in range(len(centres)) if i != seat and circ(centres[i], centres[seat]) < near]
    return max(pair, key=lambda i: mouth[i]) if len(pair) > 1 else seat


import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stt_clean import clean  # noqa: E402,F401  hallucination lines, word runs, repeated sentences (see stt_clean.py)


_ENGINE = {}


def recognise(pcm, a, tmp):
    """Default (2026-11-19): --engine sensevoice = sherpa-onnx SenseVoice-small int8 (2024-07-17) in this process, 4 threads,
    pinned to the big cores 4-7.
    --engine whisper: whisper.cpp small + -ac (segment + 1 s) + greedy, see live_stt.py. --model base turns -ac off.
    --engine npu: Whisper-Small on the NPU (~/stt_eval/npu_whisper.py); run with ~/npu_venv/bin/python."""
    if a.engine == "sensevoice":
        if "sv" not in _ENGINE:
            import sherpa_onnx
            try:
                os.sched_setaffinity(0, {4, 5, 6, 7})                # big cores, like taskset -c 4-7
            except (AttributeError, OSError):
                pass
            d = f"{HOME}/stt_eval/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
            _ENGINE["sv"] = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=f"{d}/model.int8.onnx", tokens=f"{d}/tokens.txt", num_threads=4, language="ko", use_itn=True)
        rec = _ENGINE["sv"]; st = rec.create_stream()
        st.accept_waveform(FS, pcm.astype(np.float32) / 32768); rec.decode_stream(st)
        return st.result.text
    if a.engine == "npu":
        if "npu" not in _ENGINE:
            sys.path.insert(0, f"{HOME}/stt_eval")
            from npu_whisper import NPUWhisper
            _ENGINE["npu"] = NPUWhisper()
        return _ENGINE["npu"](pcm.astype(np.float32) / 32768)
    f = f"{tmp}/seg.wav"
    with wave.open(f, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(FS); w.writeframes(pcm.tobytes())
    cmd = ["taskset", "-c", "4-7", WBIN, "-m", f"{WDIR}/{WMODELS[a.model]}", "-l", "ko", "-t", "4", "-nt", "-np"]
    if not a.beam:
        cmd += ["-bs", "1", "-bo", "1"]
    if a.model != "base" and not a.no_ac:
        cmd += ["-ac", str(min(1500, math.ceil((len(pcm) / FS + 1.0) * 50)))]
    r = subprocess.run(cmd + ["-f", f], capture_output=True, text=True, errors="replace", timeout=120,
                       env={**os.environ, "LD_LIBRARY_PATH": os.path.dirname(WBIN)})
    return " ".join(l.strip() for l in r.stdout.splitlines() if l.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session"); ap.add_argument("--follow", action="store_true")
    ap.add_argument("--model", default="small", choices=list(WMODELS)); ap.add_argument("--ch", type=int, default=1)
    ap.add_argument("--beam", action="store_true"); ap.add_argument("--no-ac", action="store_true")
    ap.add_argument("--engine", default="sensevoice", choices=["sensevoice", "whisper", "npu"])
    ap.add_argument("--out", default="", help="output name prefix (default stt) -> <prefix>.jsonl / <prefix>_transcript.txt")
    ap.add_argument("--diar-lag", type=int, default=400); ap.add_argument("--mixed", type=float, default=0.7)
    ap.add_argument("--start-ms", type=int, default=0); ap.add_argument("--end", type=int, default=20)
    ap.add_argument("--max-seg", type=float, default=8.0); ap.add_argument("--min-db", type=float, default=-50.0)
    ap.add_argument("--cut", type=int, default=15, help="cut the utterance when another seat holds this many 20 ms "
                    "frames in a row (15 = 0.3 s); 0 = off (old: cut only at silence / --max-seg)")
    ap.add_argument("--min-cut", type=float, default=0.8, help="never leave a piece shorter than this (s)")
    ap.add_argument("--cam", default="auto", help="cam.jsonl with lip motion (auto = <session>/cam.jsonl if it exists, "
                    "none = off)")
    ap.add_argument("--near", type=float, default=45.0, help="seats closer than this (deg) are told apart by the lips")
    ap.add_argument("--mouth-lag", type=int, default=300)
    a = ap.parse_args()
    S = a.session.rstrip("/")
    pcm_path = f"{S}/audio.pcm"
    while not os.path.exists(pcm_path):
        if not a.follow:
            raise SystemExit(f"{pcm_path} 없음")
        time.sleep(0.2)
    start_ms = a.start_ms
    while not start_ms:
        if os.path.exists(f"{S}/audio.json"):
            start_ms = json.load(open(f"{S}/audio.json"))["start_ms"]
        elif not a.follow:
            raise SystemExit("audio.json(start_ms)이 없습니다. --start-ms로 주세요")
        else:
            time.sleep(0.2)
    names = []
    diar = Diar(f"{S}/diar.jsonl")
    centres = []
    if os.path.exists(f"{S}/seats.json"):
        centres = json.load(open(f"{S}/seats.json", encoding="utf-8")).get("centres", [])
    cam_path = f"{S}/cam.jsonl" if a.cam == "auto" else (None if a.cam == "none" else a.cam)
    use_cam = cam_path and centres and (a.cam != "auto" or os.path.exists(cam_path))
    cam = Cam(cam_path, centres) if use_cam else None

    def seat_at(t_ms):
        """Seat speaking at t_ms (sample time): DOA line, refined by the lips for close seats (0.6 s window)."""
        s = diar.at(t_ms + a.diar_lag)
        if cam is not None and s is not None and s >= 0:
            s = refine(s, centres, cam.shares(t_ms - 300, t_ms + 300, a.mouth_lag), a.near)
        return s
    pre_ = a.out or "stt"
    out_j = open(f"{S}/{pre_}.jsonl", "a", encoding="utf-8", buffering=1)
    out_t = open(f"{S}/{pre_ + '_' if a.out else ''}transcript.txt", "a", encoding="utf-8", buffering=1)
    q = queue.Queue()

    def worker():
        tmp = tempfile.mkdtemp(prefix="stt_session_")
        while True:
            item = q.get()
            if item is None:
                return
            s_ms, e_ms, pcm = item
            text = clean(recognise(pcm, a, tmp))
            if not text:
                continue
            # wait (live) until diar covers this utterance, at most 2 s
            t_wait = time.time()
            while True:
                diar.refresh()
                if diar.last_ms() >= e_ms + a.diar_lag or not a.follow or time.time() - t_wait > 2:
                    break
                time.sleep(0.1)
            if not names and os.path.exists(f"{S}/seats.json"):
                names.extend(json.load(open(f"{S}/seats.json", encoding="utf-8")).get("names", []))
            spk, share = diar.speaker(s_ms, e_ms, a.diar_lag, a.mixed)
            if cam is not None and spk is not None and spk >= 0:
                cam.refresh()
                spk = refine(spk, centres, cam.shares(s_ms, e_ms, a.mouth_lag), a.near)
            if spk is None:
                who = "화자 미상"
            elif spk == -1:
                who = "자리 밖"
            else:
                who = names[spk] if spk < len(names) else f"화자 {spk}"
            mark = " (섞임?)" if spk is not None and share < a.mixed else ""
            stamp = datetime.datetime.fromtimestamp(s_ms / 1000).strftime("%H:%M:%S")
            line = f"[{stamp}] {who}: {text}{mark}"
            print(line, flush=True); out_t.write(line + "\n")
            out_j.write(json.dumps({"start_ms": s_ms, "end_ms": e_ms, "spk": spk, "name": who, "share": round(share, 2),
                                    "text": text}, ensure_ascii=False) + "\n")

    th = threading.Thread(target=worker, daemon=True); th.start()
    vad = webrtcvad.Vad(2)
    f = open(pcm_path, "rb")
    n = 0                                   # mono samples consumed = clock offset from start_ms
    pre = collections.deque(maxlen=15); cur, cur_start, state, run, sil = [], 0, 0, 0, 0
    idle = 0.0
    seg_seats, other, other_at = collections.Counter(), 0, 0   # seats so far in this utterance; run of another seat
    if a.cut:
        diar.refresh()
        if cam is not None:
            cam.refresh()

    def seat_now(sample):
        """Seat at this sample; live (--follow): wait up to 1 s for diar/cam to cover it."""
        t_ms = start_ms + sample * 1000 // FS
        t_wait = time.time()
        while a.follow and diar.last_ms() < t_ms + a.diar_lag and time.time() - t_wait < 1.0:
            time.sleep(0.02); diar.refresh()
            if cam is not None:
                cam.refresh()
        return seat_at(t_ms)

    def flush(frames, first_sample):
        if not frames:
            return
        pcm = np.concatenate(frames)
        if len(pcm) >= 0.4 * FS and level_db(pcm) >= a.min_db:
            s_ms = start_ms + first_sample * 1000 // FS
            q.put((s_ms, s_ms + len(pcm) * 1000 // FS, pcm))

    print(f"처리 시작: {S} (engine {a.engine}{', model ' + a.model if a.engine == 'whisper' else ''}, ch{a.ch}, {'실시간 따라 읽기' if a.follow else '파일 한 번'})", flush=True)
    try:
        while True:
            b = f.read(FR * 4)
            if len(b) < FR * 4:
                if not a.follow:
                    break
                f.seek(-len(b), 1) if b else None   # partial frame: wait for the rest
                time.sleep(0.05); idle += 0.05
                if idle > 30:                       # nothing new for 30 s: session ended
                    break
                continue
            idle = 0.0
            x = np.frombuffer(b, np.int16).reshape(-1, 2)[:, a.ch].copy()
            sp = vad.is_speech(x.tobytes(), FS)
            if state == 0:
                pre.append(x); run = run + 1 if sp else 0
                if run >= 3:
                    state, sil, cur = 1, 0, list(pre); cur_start = n - (len(pre) - 1) * FR
                    seg_seats, other = collections.Counter(), 0
            else:
                cur.append(x); sil = 0 if sp else sil + 1
                if a.cut and sp:                                    # speaker change inside the utterance?
                    st = seat_now(n)
                    if st is not None and st >= 0:
                        top = seg_seats.most_common(1)[0][0] if seg_seats else None
                        if top is None or st == top:
                            seg_seats[st] += 1; other = 0
                        else:
                            if other == 0:
                                other_at = len(cur) - 1                 # first frame of the other seat's run
                            other += 1
                            if other >= a.cut and other_at * FR >= a.min_cut * FS:
                                flush(cur[:other_at], cur_start)        # cut where the other seat started
                                cur_start += other_at * FR; cur = cur[other_at:]
                                seg_seats, other = collections.Counter({st: other}), 0
                if sil >= a.end:
                    flush(cur[:len(cur) - sil], cur_start); state, run, sil, cur = 0, 0, 0, []; pre.clear()
                elif len(cur) * FR >= a.max_seg * FS:
                    flush(cur, cur_start); cur_start += len(cur) * FR; sil, cur = 0, []
                    seg_seats, other = collections.Counter(), 0
            n += FR
    except KeyboardInterrupt:
        pass
    finally:
        if state and cur:
            flush(cur, cur_start)
        q.put(None); th.join(timeout=300)
        print(f"끝. {out_j.name}, {out_t.name}", flush=True)


if __name__ == "__main__":
    main()
