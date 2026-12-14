#!/usr/bin/env python3
"""Run one STT configuration over the evaluation set and score it (CER), on the board.
Engines:
  whisper : whisper.cpp whisper-cli (existing build), options --model, --beam, --prompt
  sherpa  : sherpa-onnx offline model directory (SenseVoice / Zipformer transducer), added when downloaded
Each utterance is decoded separately (the real system feeds VAD segments of similar length). Latency is wall time per
utterance including model load for whisper-cli (reported separately as load-free estimate is not possible per call).
Output: ~/stt_eval/results/<tag>.jsonl (per utterance) and one summary line printed + appended to summary.csv.

CER: reference and hypothesis are normalised the same way: Arabic numerals -> Sino-Korean reading, then everything
except Hangul/Latin letters/digits removed (spaces and punctuation ignored). CER = edit distance / reference length.

usage: python run_stt.py --tag small_greedy --engine whisper --model ggml-small-q5_1.bin [--beam 5] [--prompt "..."]
       [--sets clean,room] [--limit N] [--threads 4]"""
import argparse, json, os, re, subprocess, time

HOME = os.path.expanduser("~")
SET = f"{HOME}/stt_eval/set"
RES = f"{HOME}/stt_eval/results"
WBIN = f"{HOME}/rubik-model-collision/models/whisper.cpp/build/bin/whisper-cli"
WDIR = f"{HOME}/rubik-model-collision/models/whisper_models"

DIG = "영일이삼사오육칠팔구"


def sino(n):
    """Integer -> Sino-Korean reading (e.g. 2024 -> 이천이십사, 10 -> 십). Good enough for CER normalisation."""
    if n == 0:
        return "영"
    out, units, big = "", ["", "십", "백", "천"], ["", "만", "억", "조"]
    g = 0
    while n:
        part, n = n % 10000, n // 10000
        s = ""
        for k in range(4):
            d = part // (10 ** k) % 10
            if d:
                s = ("" if d == 1 and k > 0 else DIG[d]) + units[k] + s
        if s:
            out = s + big[g] + out
        g += 1
    return out


def norm(t):
    t = re.sub(r"\d+", lambda m: sino(int(m.group())), t)
    return re.sub(r"[^가-힣A-Za-z]", "", t)


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def whisper(wav, a):
    """Note: whisper-cli's own default is beam 5 / best-of 5, so --beam 1 without --greedy still decodes with beam 5
    (the earlier w_*_greedy runs did). --greedy passes -bs 1 -bo 1. --ac passes -ac = ceil((dur + 1 s) * 50), max 1500
    (as in the teammate's E11). --pin runs on the big cores 4-7 like the live system."""
    cmd = [WBIN, "-m", f"{WDIR}/{a.model}", "-l", "ko", "-t", str(a.threads), "-nt", "-np", "-f", wav]
    if a.pin:
        cmd = ["taskset", "-c", "4-7"] + cmd
    if a.greedy:
        cmd += ["-bs", "1", "-bo", "1"]
    elif a.beam > 1:
        cmd += ["-bs", str(a.beam)]
    if a.ac:
        import math, wave
        w = wave.open(wav); dur = w.getnframes() / w.getframerate(); w.close()
        cmd += ["-ac", str(min(1500, math.ceil((dur + 1.0) * 50)))]
    if a.prompt:
        cmd += ["--prompt", a.prompt]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=600,
                       env={**os.environ, "LD_LIBRARY_PATH": os.path.dirname(WBIN)})
    return " ".join(l.strip() for l in r.stdout.splitlines() if l.strip())


class Sherpa:
    def __init__(self, a):
        import sherpa_onnx
        d = a.model
        if a.engine == "sherpa-online":          # streaming zipformer transducer (OnlineRecognizer)
            f = lambda p: next(os.path.join(d, x) for x in sorted(os.listdir(d), key=lambda x: ("int8" not in x, x))
                               if x.startswith(p) and x.endswith(".onnx"))
            self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(encoder=f("encoder"), decoder=f("decoder"),
                                                                    joiner=f("joiner"), tokens=f"{d}/tokens.txt",
                                                                    num_threads=a.threads, decoding_method="greedy_search")
            self.online = True
            return
        if os.path.exists(f"{d}/model.int8.onnx") and "sense" in d.lower():
            self.rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(model=f"{d}/model.int8.onnx", tokens=f"{d}/tokens.txt",
                                                                       num_threads=a.threads, language="ko", use_itn=True)
        else:
            f = lambda p: next(os.path.join(d, x) for x in sorted(os.listdir(d)) if x.startswith(p) and x.endswith(".onnx"))
            self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f("encoder"), decoder=f("decoder"),
                                                                     joiner=f("joiner"), tokens=f"{d}/tokens.txt",
                                                                     num_threads=a.threads, decoding_method="greedy_search")

    def __call__(self, wav, a):
        import wave, numpy as np
        if getattr(self, "online", False):
            w = wave.open(wav); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
            s = self.rec.create_stream(); s.accept_waveform(16000, x)
            s.accept_waveform(16000, np.zeros(int(0.66 * 16000), np.float32)); s.input_finished()
            while self.rec.is_ready(s):
                self.rec.decode_stream(s)
            return self.rec.get_result(s)
        w = wave.open(wav); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        s = self.rec.create_stream(); s.accept_waveform(16000, x); self.rec.decode_stream(s)
        return s.result.text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--engine", default="whisper")
    ap.add_argument("--model", required=True); ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--prompt", default=""); ap.add_argument("--sets", default="clean,room")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--greedy", action="store_true"); ap.add_argument("--ac", action="store_true")
    ap.add_argument("--pin", action="store_true", help="taskset -c 4-7 (big cores), whisper only")
    ap.add_argument("--resume", action="store_true", help="skip utterances already in results/<tag>.jsonl and append")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    rows = [json.loads(l) for l in open(f"{SET}/refs.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["set"] in a.sets.split(",")]
    if a.limit:
        rows = rows[:a.limit]
    path = f"{RES}/{a.tag}.jsonl"
    done = set()
    if a.resume and os.path.exists(path):
        done = {json.loads(l)["id"] for l in open(path, encoding="utf-8") if l.strip()}
        rows = [r for r in rows if r["id"] not in done]
        print(f"resume: {len(done)} done, {len(rows)} left (summary line below covers only the new ones; use summarize.py)")
    if a.engine == "npu":                       # Whisper-Small on the NPU (npu_whisper.py, run with ~/npu_venv/bin/python)
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from npu_whisper import NPUWhisper, read_wav
        npu = NPUWhisper()
        dec = lambda wav, a: npu(read_wav(wav))
    else:
        dec = whisper if a.engine == "whisper" else Sherpa(a)
    out = open(path, "a" if done else "w", encoding="utf-8", buffering=1)
    agg = {}
    for r in rows:
        t0 = time.time(); hyp = dec(f"{SET}/{r['wav']}", a); dt = time.time() - t0
        ref_n, hyp_n = norm(r["text"]), norm(hyp)
        e = edit(ref_n, hyp_n)
        out.write(json.dumps({**r, "hyp": hyp, "edits": e, "ref_len": len(ref_n), "sec": round(dt, 3)}, ensure_ascii=False) + "\n")
        g = agg.setdefault(r["set"], [0, 0, 0.0, 0.0, 0])
        g[0] += e; g[1] += len(ref_n); g[2] += dt; g[3] += r["dur"]; g[4] += 1
    line = [a.tag]
    for k, (e, n, dt, dur, c) in agg.items():
        line.append(f"{k}: CER {e / n:.3f} (n={c}) RTF {dt / dur:.2f} mean {dt / c:.2f}s")
    print(" | ".join(line))
    with open(f"{RES}/summary.csv", "a", encoding="utf-8") as f:
        for k, (e, n, dt, dur, c) in agg.items():
            f.write(f"{a.tag},{k},{c},{e / n:.4f},{dt / dur:.3f},{dt / c:.3f}\n")


if __name__ == "__main__":
    main()
